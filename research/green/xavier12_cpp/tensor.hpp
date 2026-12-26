#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace x12 {

// ---------------------------------------------------------------------------
// Deterministic PRNG: Xoroshiro128++ + Box-Muller
// ---------------------------------------------------------------------------
struct Rng {
    uint64_t s[2];
    bool has_spare = false;
    double spare = 0.0;

    static inline uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Rng(uint64_t seed = 12345ULL) {
        uint64_t sm = seed;
        s[0] = splitmix64(sm);
        s[1] = splitmix64(sm);
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() {
        const uint64_t s0 = s[0];
        uint64_t s1 = s[1];
        const uint64_t result = rotl(s0 + s1, 17) + s0;
        s1 ^= s0;
        s[0] = rotl(s0, 49) ^ s1 ^ (s1 << 21);
        s[1] = rotl(s1, 28);
        return result;
    }

    inline double uniform01() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline float uniform01_f() {
        return static_cast<float>(uniform01());
    }

    inline float uniform_f(float lo, float hi) {
        return lo + (hi - lo) * uniform01_f();
    }

    inline size_t uniform_idx(size_t n) {
        return static_cast<size_t>(next_u64() % static_cast<uint64_t>(n));
    }

    inline double normal01() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1 = uniform01();
        if (u1 < 1e-15) u1 = 1e-15;
        double u2 = uniform01();
        double mag = std::sqrt(-2.0 * std::log(u1));
        double angle = 2.0 * 3.14159265358979323846 * u2;
        spare = mag * std::sin(angle);
        has_spare = true;
        return mag * std::cos(angle);
    }

    std::vector<size_t> randperm(size_t n) {
        std::vector<size_t> p(n);
        std::iota(p.begin(), p.end(), 0);
        for (size_t i = n; i > 1; --i) {
            size_t j = uniform_idx(i);
            std::swap(p[i - 1], p[j]);
        }
        return p;
    }
};

// ---------------------------------------------------------------------------
// Dense Row-Major Matrix (float32 / float64)
// ---------------------------------------------------------------------------
template <typename T>
struct Mat {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<T> data;

    Mat() = default;
    Mat(size_t r, size_t c, T val = T(0)) : rows(r), cols(c), data(r * c, val) {}

    inline T& operator()(size_t r, size_t c) { return data[r * cols + c]; }
    inline const T& operator()(size_t r, size_t c) const { return data[r * cols + c]; }
    inline T* row(size_t r) { return data.data() + r * cols; }
    inline const T* row(size_t r) const { return data.data() + r * cols; }
    inline bool empty() const { return rows == 0 || cols == 0; }
    inline void zero() { std::fill(data.begin(), data.end(), T(0)); }
    inline void resize_zero(size_t r, size_t c) {
        if (rows != r || cols != c) {
            rows = r;
            cols = c;
            data.assign(r * c, T(0));
        } else {
            zero();
        }
    }

    static Mat eye(size_t n) {
        Mat I(n, n, T(0));
        for (size_t i = 0; i < n; ++i) I(i, i) = T(1);
        return I;
    }

    Mat transpose() const {
        Mat out(cols, rows);
        for (size_t i = 0; i < rows; ++i) {
            const T* ri = row(i);
            for (size_t j = 0; j < cols; ++j) out(j, i) = ri[j];
        }
        return out;
    }

    Mat select_rows(const std::vector<size_t>& idx) const {
        Mat out(idx.size(), cols);
        for (size_t i = 0; i < idx.size(); ++i) {
            std::memcpy(out.row(i), row(idx[i]), cols * sizeof(T));
        }
        return out;
    }

    Mat slice_rows(size_t start, size_t count) const {
        Mat out(count, cols);
        if (count > 0) {
            std::memcpy(out.data.data(), row(start), count * cols * sizeof(T));
        }
        return out;
    }

    T max_abs() const {
        T m = T(0);
        for (T v : data) {
            T a = std::abs(v);
            if (a > m) m = a;
        }
        return m;
    }
};

using MatF = Mat<float>;
using MatD = Mat<double>;

// ---------------------------------------------------------------------------
// Fast AVX2/FMA float32 GEMM kernels (portable scalar fallback)
// ---------------------------------------------------------------------------
#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline __m256 fmadd_ps_compat(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(c, _mm256_mul_ps(a, b));
#endif
}

// Fast AVX2 minimax exp(x) (relative error < 3e-7 for x in [-87, 87])
static inline __m256 fast_exp256_ps(__m256 x) {
    const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x = _mm256_set1_ps(-88.3762626647949f);
    x = _mm256_min_ps(_mm256_max_ps(x, min_x), max_x);

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = fmadd_ps_compat(fx, _mm256_set1_ps(-0.693359375f), x);
    x = fmadd_ps_compat(fx, _mm256_set1_ps(2.12194440e-4f), x);
    (void)ln2_hi;
    (void)ln2_lo;

    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = fmadd_ps_compat(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = fmadd_ps_compat(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = fmadd_ps_compat(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = fmadd_ps_compat(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = fmadd_ps_compat(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = fmadd_ps_compat(y, _mm256_mul_ps(x, x), x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));

    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

static inline __m256 fast_sigmoid256_ps(__m256 x) {
    __m256 neg = _mm256_sub_ps(_mm256_setzero_ps(), x);
    __m256 e = fast_exp256_ps(neg);
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}
#endif

// C[M, N] = A[M, K] @ B[K, N] (scalar/AVX2 FMA)
inline void gemm_nn_f(const MatF& A, const MatF& B, MatF& C, bool accum = false) {
    const size_t M = A.rows, K = A.cols, N = B.cols;
    if (!accum) C.resize_zero(M, N);
    size_t i = 0;
    for (; i + 4 <= M; i += 4) {
        const float* a0 = A.row(i);
        const float* a1 = A.row(i + 1);
        const float* a2 = A.row(i + 2);
        const float* a3 = A.row(i + 3);
        float* c0 = C.row(i);
        float* c1 = C.row(i + 1);
        float* c2 = C.row(i + 2);
        float* c3 = C.row(i + 3);
        for (size_t k = 0; k < K; ++k) {
            const float* b_row = B.row(k);
            size_t j = 0;
#if defined(__AVX2__)
            __m256 va0 = _mm256_set1_ps(a0[k]);
            __m256 va1 = _mm256_set1_ps(a1[k]);
            __m256 va2 = _mm256_set1_ps(a2[k]);
            __m256 va3 = _mm256_set1_ps(a3[k]);
            for (; j + 8 <= N; j += 8) {
                __m256 vb = _mm256_loadu_ps(b_row + j);
                _mm256_storeu_ps(c0 + j, fmadd_ps_compat(va0, vb, _mm256_loadu_ps(c0 + j)));
                _mm256_storeu_ps(c1 + j, fmadd_ps_compat(va1, vb, _mm256_loadu_ps(c1 + j)));
                _mm256_storeu_ps(c2 + j, fmadd_ps_compat(va2, vb, _mm256_loadu_ps(c2 + j)));
                _mm256_storeu_ps(c3 + j, fmadd_ps_compat(va3, vb, _mm256_loadu_ps(c3 + j)));
            }
#endif
            for (; j < N; ++j) {
                float bv = b_row[j];
                c0[j] += a0[k] * bv;
                c1[j] += a1[k] * bv;
                c2[j] += a2[k] * bv;
                c3[j] += a3[k] * bv;
            }
        }
    }
    for (; i < M; ++i) {
        const float* a_row = A.row(i);
        float* c_row = C.row(i);
        for (size_t k = 0; k < K; ++k) {
            const float aik = a_row[k];
            const float* b_row = B.row(k);
            size_t j = 0;
#if defined(__AVX2__)
            __m256 va = _mm256_set1_ps(aik);
            for (; j + 8 <= N; j += 8) {
                _mm256_storeu_ps(c_row + j, fmadd_ps_compat(va, _mm256_loadu_ps(b_row + j), _mm256_loadu_ps(c_row + j)));
            }
#endif
            for (; j < N; ++j) c_row[j] += aik * b_row[j];
        }
    }
}

// 4x2 register-tiled AVX2+FMA C[row_start:row_end, N] = A[row_start:row_end, K] @ B[N, K]^T (+ bias)
inline void gemm_nt_f_range(const MatF& A, const MatF& B, MatF& C, size_t r0, size_t r1, const std::vector<float>* bias) {
    const size_t K = A.cols, N = B.rows;
    size_t i = r0;
    for (; i + 4 <= r1; i += 4) {
        const float* a0 = A.row(i);
        const float* a1 = A.row(i + 1);
        const float* a2 = A.row(i + 2);
        const float* a3 = A.row(i + 3);
        float* c0 = C.row(i);
        float* c1 = C.row(i + 1);
        float* c2 = C.row(i + 2);
        float* c3 = C.row(i + 3);
        size_t j = 0;
        for (; j + 2 <= N; j += 2) {
            const float* b0 = B.row(j);
            const float* b1 = B.row(j + 1);
            float s00 = bias ? (*bias)[j] : 0.0f, s01 = bias ? (*bias)[j + 1] : 0.0f;
            float s10 = s00, s11 = s01, s20 = s00, s21 = s01, s30 = s00, s31 = s01;
            size_t k = 0;
#if defined(__AVX2__)
            __m256 v00 = _mm256_setzero_ps(), v01 = _mm256_setzero_ps();
            __m256 v10 = _mm256_setzero_ps(), v11 = _mm256_setzero_ps();
            __m256 v20 = _mm256_setzero_ps(), v21 = _mm256_setzero_ps();
            __m256 v30 = _mm256_setzero_ps(), v31 = _mm256_setzero_ps();
            for (; k + 8 <= K; k += 8) {
                __m256 vb0 = _mm256_loadu_ps(b0 + k);
                __m256 vb1 = _mm256_loadu_ps(b1 + k);
                __m256 va0 = _mm256_loadu_ps(a0 + k);
                __m256 va1 = _mm256_loadu_ps(a1 + k);
                __m256 va2 = _mm256_loadu_ps(a2 + k);
                __m256 va3 = _mm256_loadu_ps(a3 + k);
                v00 = fmadd_ps_compat(va0, vb0, v00); v01 = fmadd_ps_compat(va0, vb1, v01);
                v10 = fmadd_ps_compat(va1, vb0, v10); v11 = fmadd_ps_compat(va1, vb1, v11);
                v20 = fmadd_ps_compat(va2, vb0, v20); v21 = fmadd_ps_compat(va2, vb1, v21);
                v30 = fmadd_ps_compat(va3, vb0, v30); v31 = fmadd_ps_compat(va3, vb1, v31);
            }
            s00 += hsum256_ps(v00); s01 += hsum256_ps(v01);
            s10 += hsum256_ps(v10); s11 += hsum256_ps(v11);
            s20 += hsum256_ps(v20); s21 += hsum256_ps(v21);
            s30 += hsum256_ps(v30); s31 += hsum256_ps(v31);
#endif
            for (; k < K; ++k) {
                float vb0 = b0[k], vb1 = b1[k];
                s00 += a0[k] * vb0; s01 += a0[k] * vb1;
                s10 += a1[k] * vb0; s11 += a1[k] * vb1;
                s20 += a2[k] * vb0; s21 += a2[k] * vb1;
                s30 += a3[k] * vb0; s31 += a3[k] * vb1;
            }
            c0[j] = s00; c0[j + 1] = s01;
            c1[j] = s10; c1[j + 1] = s11;
            c2[j] = s20; c2[j + 1] = s21;
            c3[j] = s30; c3[j + 1] = s31;
        }
        for (; j < N; ++j) {
            const float* b0 = B.row(j);
            float s0 = bias ? (*bias)[j] : 0.0f, s1 = s0, s2 = s0, s3 = s0;
            for (size_t k = 0; k < K; ++k) {
                float bv = b0[k];
                s0 += a0[k] * bv; s1 += a1[k] * bv; s2 += a2[k] * bv; s3 += a3[k] * bv;
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }
    for (; i < r1; ++i) {
        const float* a_row = A.row(i);
        float* c_row = C.row(i);
        for (size_t j = 0; j < N; ++j) {
            const float* b_row = B.row(j);
            size_t k = 0;
            float sum = bias ? (*bias)[j] : 0.0f;
#if defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (; k + 8 <= K; k += 8) {
                acc = fmadd_ps_compat(_mm256_loadu_ps(a_row + k), _mm256_loadu_ps(b_row + k), acc);
            }
            sum += hsum256_ps(acc);
#endif
            for (; k < K; ++k) sum += a_row[k] * b_row[k];
            c_row[j] = sum;
        }
    }
}

// C[M, N] = A[M, K] @ B[N, K]^T (+ optional row bias b[N])
inline void gemm_nt_f(const MatF& A, const MatF& B, MatF& C, const std::vector<float>* bias = nullptr) {
    const size_t M = A.rows, N = B.rows;
    if (C.rows != M || C.cols != N) C.resize_zero(M, N);
    if (M >= 4096) {
        const size_t nt = std::min<size_t>(8, std::max<size_t>(2, std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        workers.reserve(nt);
        const size_t chunk = (M + nt - 1) / nt;
        for (size_t t = 0; t < nt; ++t) {
            size_t r0 = t * chunk, r1 = std::min(M, r0 + chunk);
            if (r0 >= r1) break;
            workers.emplace_back([&, r0, r1]() { gemm_nt_f_range(A, B, C, r0, r1, bias); });
        }
        for (auto& w : workers) w.join();
    } else {
        gemm_nt_f_range(A, B, C, 0, M, bias);
    }
}

// C[M, N] = A[K, M]^T @ B[K, N]
inline void gemm_tn_f(const MatF& A, const MatF& B, MatF& C, bool accum = false) {
    const size_t K = A.rows, M = A.cols, N = B.cols;
    if (!accum) C.resize_zero(M, N);
    for (size_t k = 0; k < K; ++k) {
        const float* a_row = A.row(k);
        const float* b_row = B.row(k);
        for (size_t i = 0; i < M; ++i) {
            const float aki = a_row[i];
            float* c_row = C.row(i);
            size_t j = 0;
#if defined(__AVX2__)
            __m256 va = _mm256_set1_ps(aki);
            for (; j + 8 <= N; j += 8) {
                _mm256_storeu_ps(c_row + j, fmadd_ps_compat(va, _mm256_loadu_ps(b_row + j), _mm256_loadu_ps(c_row + j)));
            }
#endif
            for (; j < N; ++j) c_row[j] += aki * b_row[j];
        }
    }
}

inline MatF matmul_nn_f(const MatF& A, const MatF& B) {
    MatF C;
    gemm_nn_f(A, B, C, false);
    return C;
}

inline MatD matmul_nn_d(const MatD& A, const MatD& B) {
    MatD C(A.rows, B.cols, 0.0);
    for (size_t i = 0; i < A.rows; ++i) {
        for (size_t k = 0; k < A.cols; ++k) {
            const double aik = A(i, k);
            const double* bk = B.row(k);
            double* ci = C.row(i);
            for (size_t j = 0; j < B.cols; ++j) ci[j] += aik * bk[j];
        }
    }
    return C;
}

inline MatD matmul_tn_d(const MatD& A, const MatD& B) {
    MatD C(A.cols, B.cols, 0.0);
    for (size_t k = 0; k < A.rows; ++k) {
        const double* ak = A.row(k);
        const double* bk = B.row(k);
        for (size_t i = 0; i < A.cols; ++i) {
            const double aki = ak[i];
            double* ci = C.row(i);
            for (size_t j = 0; j < B.cols; ++j) ci[j] += aki * bk[j];
        }
    }
    return C;
}

inline MatD matmul_nt_d(const MatD& A, const MatD& B) {
    MatD C(A.rows, B.rows, 0.0);
    for (size_t i = 0; i < A.rows; ++i) {
        const double* ai = A.row(i);
        for (size_t j = 0; j < B.rows; ++j) {
            const double* bj = B.row(j);
            double s = 0.0;
            for (size_t k = 0; k < A.cols; ++k) s += ai[k] * bj[k];
            C(i, j) = s;
        }
    }
    return C;
}

inline MatD to_double(const MatF& A) {
    MatD out(A.rows, A.cols);
    for (size_t i = 0; i < A.data.size(); ++i) out.data[i] = static_cast<double>(A.data[i]);
    return out;
}

inline MatF to_float(const MatD& A) {
    MatF out(A.rows, A.cols);
    for (size_t i = 0; i < A.data.size(); ++i) out.data[i] = static_cast<float>(A.data[i]);
    return out;
}

// ---------------------------------------------------------------------------
// Activations & Losses (float32)
// ---------------------------------------------------------------------------
inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}

inline void silu_fwd(const MatF& z, MatF& h) {
    if (h.rows != z.rows || h.cols != z.cols) h.resize_zero(z.rows, z.cols);
    const size_t n = z.data.size();
    const float* zp = z.data.data();
    float* hp = h.data.data();
    size_t i = 0;
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(zp + i);
        _mm256_storeu_ps(hp + i, _mm256_mul_ps(v, fast_sigmoid256_ps(v)));
    }
#endif
    for (; i < n; ++i) {
        float v = zp[i];
        hp[i] = v * sigmoid_f(v);
    }
}

inline void silu_bwd(const MatF& z, const MatF& dh, MatF& dz) {
    if (dz.rows != z.rows || dz.cols != z.cols) dz.resize_zero(z.rows, z.cols);
    const size_t n = z.data.size();
    const float* zp = z.data.data();
    const float* dhp = dh.data.data();
    float* dzp = dz.data.data();
    size_t i = 0;
#if defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(zp + i);
        __m256 d = _mm256_loadu_ps(dhp + i);
        __m256 s = fast_sigmoid256_ps(v);
        __m256 g = _mm256_mul_ps(s, fmadd_ps_compat(v, _mm256_sub_ps(one, s), one));
        _mm256_storeu_ps(dzp + i, _mm256_mul_ps(d, g));
    }
#endif
    for (; i < n; ++i) {
        float v = zp[i];
        float sig = sigmoid_f(v);
        dzp[i] = dhp[i] * sig * (1.0f + v * (1.0f - sig));
    }
}

inline float cross_entropy_loss_grad(
    const MatF& logits,
    const std::vector<int64_t>& y,
    MatF& dlogits,
    float label_smoothing = 0.0f,
    std::vector<float>* per_sample_loss = nullptr
) {
    const size_t N = logits.rows, C = logits.cols;
    if (dlogits.rows != N || dlogits.cols != C) dlogits.resize_zero(N, C);
    if (per_sample_loss) per_sample_loss->assign(N, 0.0f);
    const float inv_n = 1.0f / static_cast<float>(N);
    const float off = label_smoothing / static_cast<float>(C);
    const float on = (1.0f - label_smoothing) + off;
    float total_loss = 0.0f;

    for (size_t i = 0; i < N; ++i) {
        const float* lrow = logits.row(i);
        float* drow = dlogits.row(i);
        float mx = lrow[0];
        for (size_t c = 1; c < C; ++c) mx = std::max(mx, lrow[c]);
        float s = 0.0f;
        for (size_t c = 0; c < C; ++c) {
            float e = std::exp(lrow[c] - mx);
            drow[c] = e;
            s += e;
        }
        const float inv_s = 1.0f / s;
        float sample_l = 0.0f;
        const size_t tgt = static_cast<size_t>(y[i]);
        for (size_t c = 0; c < C; ++c) {
            float p = drow[c] * inv_s;
            float t = (c == tgt) ? on : off;
            sample_l -= t * std::log(std::max(p, 1e-12f));
            drow[c] = (p - t) * inv_n;
        }
        if (per_sample_loss) (*per_sample_loss)[i] = sample_l;
        total_loss += sample_l;
    }
    return total_loss * inv_n;
}

inline MatF softmax_rows(const MatF& logits) {
    MatF probs(logits.rows, logits.cols);
    for (size_t i = 0; i < logits.rows; ++i) {
        const float* lrow = logits.row(i);
        float* prow = probs.row(i);
        float mx = lrow[0];
        for (size_t c = 1; c < logits.cols; ++c) mx = std::max(mx, lrow[c]);
        float s = 0.0f;
        for (size_t c = 0; c < logits.cols; ++c) {
            prow[c] = std::exp(lrow[c] - mx);
            s += prow[c];
        }
        const float inv_s = 1.0f / s;
        for (size_t c = 0; c < logits.cols; ++c) prow[c] *= inv_s;
    }
    return probs;
}

inline float mse_loss_grad(const MatF& pred, const MatF& target, MatF& dpred) {
    const size_t n = pred.data.size();
    if (dpred.rows != pred.rows || dpred.cols != pred.cols) dpred.resize_zero(pred.rows, pred.cols);
    const float scale = 2.0f / static_cast<float>(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float diff = pred.data[i] - target.data[i];
        sum += static_cast<double>(diff) * static_cast<double>(diff);
        dpred.data[i] = scale * diff;
    }
    return static_cast<float>(sum / static_cast<double>(n));
}

inline std::vector<int64_t> argmax_rows(const MatF& logits) {
    std::vector<int64_t> out(logits.rows, 0);
    for (size_t i = 0; i < logits.rows; ++i) {
        const float* r = logits.row(i);
        size_t best = 0;
        for (size_t c = 1; c < logits.cols; ++c) {
            if (r[c] > r[best]) best = c;
        }
        out[i] = static_cast<int64_t>(best);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Exact Double-Precision Decompositions (Zero external LAPACK/BLAS!)
// ---------------------------------------------------------------------------

// Reduced QR via Modified Gram-Schmidt with double re-orthogonalization
inline std::pair<MatD, MatD> qr_reduced(const MatD& A) {
    const size_t m = A.rows, n = A.cols;
    const size_t r = std::min(m, n);
    MatD Q(m, r, 0.0);
    MatD R(r, n, 0.0);
    std::vector<double> v(m);

    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < m; ++i) v[i] = A(i, j);
        size_t limit = std::min(j, r);
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t k = 0; k < limit; ++k) {
                double dot = 0.0;
                for (size_t i = 0; i < m; ++i) dot += Q(i, k) * v[i];
                R(k, j) += dot;
                for (size_t i = 0; i < m; ++i) v[i] -= dot * Q(i, k);
            }
        }
        if (j < r) {
            double norm = 0.0;
            for (size_t i = 0; i < m; ++i) norm += v[i] * v[i];
            norm = std::sqrt(norm);
            R(j, j) = norm;
            if (norm > 1e-14) {
                const double inv = 1.0 / norm;
                for (size_t i = 0; i < m; ++i) Q(i, j) = v[i] * inv;
            } else {
                // Find canonical basis vector orthogonal to previous columns
                for (size_t e = 0; e < m; ++e) {
                    std::fill(v.begin(), v.end(), 0.0);
                    v[e] = 1.0;
                    for (int pass = 0; pass < 2; ++pass) {
                        for (size_t k = 0; k < j; ++k) {
                            double dot = 0.0;
                            for (size_t i = 0; i < m; ++i) dot += Q(i, k) * v[i];
                            for (size_t i = 0; i < m; ++i) v[i] -= dot * Q(i, k);
                        }
                    }
                    double nrm = 0.0;
                    for (size_t i = 0; i < m; ++i) nrm += v[i] * v[i];
                    if (nrm > 1e-8) {
                        double inv = 1.0 / std::sqrt(nrm);
                        for (size_t i = 0; i < m; ++i) Q(i, j) = v[i] * inv;
                        break;
                    }
                }
            }
        }
    }
    return {Q, R};
}

// Symmetric eigendecomposition via cyclic Jacobi (returns ascending evals + columns in evecs)
inline std::pair<std::vector<double>, MatD> eigh_sym(const MatD& A_in) {
    const size_t n = A_in.rows;
    MatD A(n, n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) A(i, j) = 0.5 * (A_in(i, j) + A_in(j, i));
    }
    MatD V = MatD::eye(n);
    const int max_sweeps = 100;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        double diag_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            diag_sum += std::abs(A(i, i));
            for (size_t j = i + 1; j < n; ++j) off += A(i, j) * A(i, j);
        }
        if (std::sqrt(off) <= 1e-13 * std::max(1.0, diag_sum)) break;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                double apq = A(p, q);
                if (std::abs(apq) <= 1e-15 * std::max(1.0, std::abs(A(p, p)) + std::abs(A(q, q)))) continue;
                double app = A(p, p), aqq = A(q, q);
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                A(p, p) = app - t * apq;
                A(q, q) = aqq + t * apq;
                A(p, q) = 0.0;
                A(q, p) = 0.0;
                for (size_t k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    double akp = A(k, p), akq = A(k, q);
                    A(k, p) = A(p, k) = c * akp - s * akq;
                    A(k, q) = A(q, k) = s * akp + c * akq;
                }
                for (size_t k = 0; k < n; ++k) {
                    double vkp = V(k, p), vkq = V(k, q);
                    V(k, p) = c * vkp - s * vkq;
                    V(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return A(a, a) < A(b, b); });
    std::vector<double> evals(n);
    MatD evecs(n, n);
    for (size_t j = 0; j < n; ++j) {
        evals[j] = A(order[j], order[j]);
        for (size_t i = 0; i < n; ++i) evecs(i, j) = V(i, order[j]);
    }
    return {evals, evecs};
}

// Thin SVD via symmetric eigen-decomposition of Gram matrix (or one-sided Jacobi fallback)
// Returns U [m, r], S [r] descending, V [n, r] where r = min(m, n)
struct SvdResult {
    MatD U;
    std::vector<double> S;
    MatD V;
};

inline SvdResult svd_thin(const MatD& A) {
    const size_t m = A.rows, n = A.cols;
    const size_t r = std::min(m, n);
    if (m < n) {
        auto sub = svd_thin(A.transpose());
        return {sub.V, sub.S, sub.U};
    }
    // One-sided Jacobi on columns of W = A (exact even for tiny singular values!)
    MatD W = A;
    MatD V = MatD::eye(n);
    const int max_sweeps = 80;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        bool converged = true;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (size_t i = 0; i < m; ++i) {
                    double wp = W(i, p), wq = W(i, q);
                    app += wp * wp;
                    aqq += wq * wq;
                    apq += wp * wq;
                }
                if (std::abs(apq) <= 1e-13 * std::sqrt(app * aqq + 1e-30)) continue;
                converged = false;
                double zeta = (aqq - app) / (2.0 * apq);
                double t = (zeta >= 0.0)
                    ? (1.0 / (zeta + std::sqrt(1.0 + zeta * zeta)))
                    : (-1.0 / (-zeta + std::sqrt(1.0 + zeta * zeta)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                for (size_t i = 0; i < m; ++i) {
                    double wp = W(i, p), wq = W(i, q);
                    W(i, p) = c * wp - s * wq;
                    W(i, q) = s * wp + c * wq;
                }
                for (size_t i = 0; i < n; ++i) {
                    double vp = V(i, p), vq = V(i, q);
                    V(i, p) = c * vp - s * vq;
                    V(i, q) = s * vp + c * vq;
                }
            }
        }
        if (converged) break;
    }

    std::vector<double> sig(n, 0.0);
    for (size_t j = 0; j < n; ++j) {
        double ss = 0.0;
        for (size_t i = 0; i < m; ++i) ss += W(i, j) * W(i, j);
        sig[j] = std::sqrt(ss);
    }
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return sig[a] > sig[b]; });

    SvdResult res;
    res.S.assign(r, 0.0);
    res.U = MatD(m, r, 0.0);
    res.V = MatD(n, r, 0.0);
    for (size_t j = 0; j < r; ++j) {
        size_t idx = order[j];
        res.S[j] = sig[idx];
        for (size_t i = 0; i < n; ++i) res.V(i, j) = V(i, idx);
        if (sig[idx] > 1e-14) {
            double inv = 1.0 / sig[idx];
            for (size_t i = 0; i < m; ++i) res.U(i, j) = W(i, idx) * inv;
        }
    }
    // Re-orthonormalize U columns only if rank-deficient tail exists
    if (r > 0 && res.S[r - 1] <= 1e-12 * std::max(1.0, res.S[0])) {
        auto [Q, _] = qr_reduced(res.U);
        res.U = Q;
    }
    return res;
}

struct CholInvResult {
    bool ok = false;
    MatD inv;
    double logdet = 0.0;
};

inline CholInvResult cholesky_inv_logdet(const MatD& A) {
    const size_t n = A.rows;
    MatD L(n, n, 0.0);
    double logdet = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double sum = 0.5 * (A(i, j) + A(j, i));
            for (size_t k = 0; k < j; ++k) sum -= L(i, k) * L(j, k);
            if (i == j) {
                if (sum <= 1e-14) return {false, {}, 0.0};
                L(i, j) = std::sqrt(sum);
                logdet += 2.0 * std::log(L(i, j));
            } else {
                L(i, j) = sum / L(j, j);
            }
        }
    }
    // Invert L
    MatD Linv(n, n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        Linv(i, i) = 1.0 / L(i, i);
        for (size_t j = 0; j < i; ++j) {
            double sum = 0.0;
            for (size_t k = j; k < i; ++k) sum -= L(i, k) * Linv(k, j);
            Linv(i, j) = sum / L(i, i);
        }
    }
    MatD inv = matmul_tn_d(Linv, Linv);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            double avg = 0.5 * (inv(i, j) + inv(j, i));
            inv(i, j) = inv(j, i) = avg;
        }
    }
    return {true, inv, logdet};
}

// ---------------------------------------------------------------------------
// Binary Dataset Loader (`X12B` v1)
// Format:
//   magic[4] = "X12B", uint32 version = 1, uint32 num_tensors
//   For each tensor:
//     uint32 name_len, name bytes
//     uint32 dtype (0=f32, 1=i64, 2=f64)
//     uint32 rows, uint32 cols
//     raw bytes (rows * cols * elem_size)
// ---------------------------------------------------------------------------
struct X12Dataset {
    std::map<std::string, MatF> f32;
    std::map<std::string, std::pair<size_t, std::vector<int64_t>>> i64;
    std::map<std::string, MatD> f64;

    const MatF& get_f(const std::string& k) const { return f32.at(k); }
    const std::vector<int64_t>& get_i(const std::string& k) const { return i64.at(k).second; }
    const MatD& get_d(const std::string& k) const { return f64.at(k); }
};

inline X12Dataset load_x12bin(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("failed to open dataset: " + path);
    char magic[4];
    in.read(magic, 4);
    if (std::memcmp(magic, "X12B", 4) != 0) throw std::runtime_error("bad X12B magic");
    uint32_t ver = 0, count = 0;
    in.read(reinterpret_cast<char*>(&ver), 4);
    in.read(reinterpret_cast<char*>(&count), 4);
    if (ver != 1) throw std::runtime_error("unsupported X12B version");
    X12Dataset ds;
    for (uint32_t t = 0; t < count; ++t) {
        uint32_t nlen = 0, dtype = 0, r = 0, c = 0;
        in.read(reinterpret_cast<char*>(&nlen), 4);
        std::string name(nlen, '\0');
        in.read(name.data(), nlen);
        in.read(reinterpret_cast<char*>(&dtype), 4);
        in.read(reinterpret_cast<char*>(&r), 4);
        in.read(reinterpret_cast<char*>(&c), 4);
        const size_t elems = static_cast<size_t>(r) * static_cast<size_t>(c);
        if (dtype == 0) {
            MatF m(r, c);
            in.read(reinterpret_cast<char*>(m.data.data()), elems * sizeof(float));
            ds.f32[name] = std::move(m);
        } else if (dtype == 1) {
            std::vector<int64_t> v(elems);
            in.read(reinterpret_cast<char*>(v.data()), elems * sizeof(int64_t));
            ds.i64[name] = {r, std::move(v)};
        } else if (dtype == 2) {
            MatD m(r, c);
            in.read(reinterpret_cast<char*>(m.data.data()), elems * sizeof(double));
            ds.f64[name] = std::move(m);
        } else {
            throw std::runtime_error("unknown X12B dtype");
        }
    }
    return ds;
}

inline double quantile_vec(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double pos = q * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = std::min(lo + 1, v.size() - 1);
    double frac = pos - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

}  // namespace x12
