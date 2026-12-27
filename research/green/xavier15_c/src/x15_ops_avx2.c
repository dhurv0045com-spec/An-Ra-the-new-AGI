/* Xavier 15 — AVX2+FMA register-tiled GEMMs, vectorized attention dot/axpy, norms & AdamW. */
#include "x15_ops.h"

#include <math.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static float avx_dot_f32(const float* a, const float* b, size_t n) {
    size_t i = 0;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float s = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void avx_axpy_f32(float* dst, const float* src, float alpha, size_t n) {
    __m256 va = _mm256_set1_ps(alpha);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 s = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, s, d));
    }
    for (; i < n; ++i) dst[i] += alpha * src[i];
}

/* 4x2 register-tiled C[M,N] = A[M,K] @ B[N,K]^T (+ bias) */
static void avx_gemm_nt(const float* A, const float* B, const float* bias, float* C,
                        size_t M, size_t K, size_t N, int accum) {
    size_t i = 0;
    for (; i + 4 <= M; i += 4) {
        size_t j = 0;
        for (; j + 2 <= N; j += 2) {
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            const float* a0 = A + (i + 0) * K, *a1 = A + (i + 1) * K;
            const float* a2 = A + (i + 2) * K, *a3 = A + (i + 3) * K;
            const float* b0 = B + (j + 0) * K, *b1 = B + (j + 1) * K;
            size_t k = 0;
            for (; k + 8 <= K; k += 8) {
                __m256 vb0 = _mm256_loadu_ps(b0 + k);
                __m256 vb1 = _mm256_loadu_ps(b1 + k);
                __m256 va0 = _mm256_loadu_ps(a0 + k);
                __m256 va1 = _mm256_loadu_ps(a1 + k);
                __m256 va2 = _mm256_loadu_ps(a2 + k);
                __m256 va3 = _mm256_loadu_ps(a3 + k);
                c00 = _mm256_fmadd_ps(va0, vb0, c00); c01 = _mm256_fmadd_ps(va0, vb1, c01);
                c10 = _mm256_fmadd_ps(va1, vb0, c10); c11 = _mm256_fmadd_ps(va1, vb1, c11);
                c20 = _mm256_fmadd_ps(va2, vb0, c20); c21 = _mm256_fmadd_ps(va2, vb1, c21);
                c30 = _mm256_fmadd_ps(va3, vb0, c30); c31 = _mm256_fmadd_ps(va3, vb1, c31);
            }
            float s00 = hsum256(c00), s01 = hsum256(c01);
            float s10 = hsum256(c10), s11 = hsum256(c11);
            float s20 = hsum256(c20), s21 = hsum256(c21);
            float s30 = hsum256(c30), s31 = hsum256(c31);
            for (; k < K; ++k) {
                float vb0 = b0[k], vb1 = b1[k];
                s00 += a0[k] * vb0; s01 += a0[k] * vb1;
                s10 += a1[k] * vb0; s11 += a1[k] * vb1;
                s20 += a2[k] * vb0; s21 += a2[k] * vb1;
                s30 += a3[k] * vb0; s31 += a3[k] * vb1;
            }
            if (bias) {
                float bb0 = bias[j], bb1 = bias[j + 1];
                s00 += bb0; s10 += bb0; s20 += bb0; s30 += bb0;
                s01 += bb1; s11 += bb1; s21 += bb1; s31 += bb1;
            }
            if (accum) {
                C[(i + 0) * N + j] += s00; C[(i + 0) * N + j + 1] += s01;
                C[(i + 1) * N + j] += s10; C[(i + 1) * N + j + 1] += s11;
                C[(i + 2) * N + j] += s20; C[(i + 2) * N + j + 1] += s21;
                C[(i + 3) * N + j] += s30; C[(i + 3) * N + j + 1] += s31;
            } else {
                C[(i + 0) * N + j] = s00; C[(i + 0) * N + j + 1] = s01;
                C[(i + 1) * N + j] = s10; C[(i + 1) * N + j + 1] = s11;
                C[(i + 2) * N + j] = s20; C[(i + 2) * N + j + 1] = s21;
                C[(i + 3) * N + j] = s30; C[(i + 3) * N + j + 1] = s31;
            }
        }
        for (; j < N; ++j) {
            const float* bj = B + j * K;
            float bb = bias ? bias[j] : 0.0f;
            for (size_t r = 0; r < 4; ++r) {
                float s = bb + avx_dot_f32(A + (i + r) * K, bj, K);
                C[(i + r) * N + j] = accum ? (C[(i + r) * N + j] + s) : s;
            }
        }
    }
    for (; i < M; ++i) {
        const float* ai = A + i * K;
        float* ci = C + i * N;
        for (size_t j = 0; j < N; ++j) {
            float s = (bias ? bias[j] : 0.0f) + avx_dot_f32(ai, B + j * K, K);
            ci[j] = accum ? (ci[j] + s) : s;
        }
    }
}

/* 4x16 register-tiled C[M,N] += A[M,K] @ B[K,N] */
static void avx_gemm_nn(const float* A, const float* B, float* C,
                        size_t M, size_t K, size_t N, int accum) {
    if (!accum) memset(C, 0, M * N * sizeof(float));
    for (size_t i = 0; i < M; ++i) {
        const float* ai = A + i * K;
        float* ci = C + i * N;
        size_t j = 0;
        for (; j + 16 <= N; j += 16) {
            __m256 c0 = _mm256_loadu_ps(ci + j);
            __m256 c1 = _mm256_loadu_ps(ci + j + 8);
            for (size_t k = 0; k < K; ++k) {
                __m256 va = _mm256_set1_ps(ai[k]);
                const float* bk = B + k * N + j;
                c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bk), c0);
                c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + 8), c1);
            }
            _mm256_storeu_ps(ci + j, c0);
            _mm256_storeu_ps(ci + j + 8, c1);
        }
        for (; j + 8 <= N; j += 8) {
            __m256 c0 = _mm256_loadu_ps(ci + j);
            for (size_t k = 0; k < K; ++k) {
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(ai[k]), _mm256_loadu_ps(B + k * N + j), c0);
            }
            _mm256_storeu_ps(ci + j, c0);
        }
        for (; j < N; ++j) {
            float s = ci[j];
            for (size_t k = 0; k < K; ++k) s += ai[k] * B[k * N + j];
            ci[j] = s;
        }
    }
}

/* C[M,N] = A[K,M]^T @ B[K,N] (vectorized outer-product accumulation) */
static void avx_gemm_tn(const float* A, const float* B, float* C,
                        size_t K, size_t M, size_t N, int accum) {
    if (!accum) memset(C, 0, M * N * sizeof(float));
    for (size_t k = 0; k < K; ++k) {
        const float* ak = A + k * M;
        const float* bk = B + k * N;
        for (size_t i = 0; i < M; ++i) {
            avx_axpy_f32(C + i * N, bk, ak[i], N);
        }
    }
}

static void avx_rmsnorm_fwd(const float* x, const float* g, float* y, float* inv_rms,
                            size_t rows, size_t dim, float eps) {
    float inv_d = 1.0f / (float)dim;
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * dim;
        float* yr = y + r * dim;
        float ss = avx_dot_f32(xr, xr, dim);
        float ir = 1.0f / sqrtf(ss * inv_d + eps);
        if (inv_rms) inv_rms[r] = ir;
        __m256 vir = _mm256_set1_ps(ir);
        size_t d = 0;
        for (; d + 8 <= dim; d += 8) {
            __m256 vx = _mm256_loadu_ps(xr + d);
            __m256 vg = _mm256_loadu_ps(g + d);
            _mm256_storeu_ps(yr + d, _mm256_mul_ps(_mm256_mul_ps(vx, vir), vg));
        }
        for (; d < dim; ++d) yr[d] = xr[d] * ir * g[d];
    }
}

static void avx_rmsnorm_bwd(const float* x, const float* g, const float* inv_rms,
                            const float* dy, float* dg, float* dx, size_t rows, size_t dim) {
    float inv_d = 1.0f / (float)dim;
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * dim;
        const float* dyr = dy + r * dim;
        float* dxr = dx + r * dim;
        float ir = inv_rms[r];
        __m256 vir = _mm256_set1_ps(ir);
        __m256 vdot = _mm256_setzero_ps();
        size_t d = 0;
        for (; d + 8 <= dim; d += 8) {
            __m256 vx = _mm256_loadu_ps(xr + d);
            __m256 vg = _mm256_loadu_ps(g + d);
            __m256 vdy = _mm256_loadu_ps(dyr + d);
            vdot = _mm256_fmadd_ps(_mm256_mul_ps(vdy, vg), vx, vdot);
            if (dg) {
                __m256 vdg = _mm256_loadu_ps(dg + d);
                _mm256_storeu_ps(dg + d, _mm256_fmadd_ps(_mm256_mul_ps(vdy, vx), vir, vdg));
            }
        }
        float dot = hsum256(vdot);
        for (; d < dim; ++d) {
            dot += (dyr[d] * g[d]) * xr[d];
            if (dg) dg[d] += dyr[d] * xr[d] * ir;
        }
        float c = dot * ir * ir * ir * inv_d;
        __m256 vc = _mm256_set1_ps(c);
        d = 0;
        for (; d + 8 <= dim; d += 8) {
            __m256 vx = _mm256_loadu_ps(xr + d);
            __m256 vg = _mm256_loadu_ps(g + d);
            __m256 vdy = _mm256_loadu_ps(dyr + d);
            __m256 vdx = _mm256_loadu_ps(dxr + d);
            __m256 addv = _mm256_fnmadd_ps(vx, vc, _mm256_mul_ps(_mm256_mul_ps(vdy, vg), vir));
            _mm256_storeu_ps(dxr + d, _mm256_add_ps(vdx, addv));
        }
        for (; d < dim; ++d) dxr[d] += dyr[d] * g[d] * ir - xr[d] * c;
    }
}

static void avx_silu_fwd(const float* x, float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        y[i] = v / (1.0f + expf(-v));
    }
}

static void avx_silu_bwd(const float* x, const float* dy, float* dx, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        float s = 1.0f / (1.0f + expf(-v));
        dx[i] = dy[i] * s * (1.0f + v * (1.0f - s));
    }
}

static void avx_swiglu_fwd(const float* gate, const float* up, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

static void avx_swiglu_bwd(const float* gate, const float* up, const float* dout,
                           float* dg, float* du, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float s = 1.0f / (1.0f + expf(-g));
        du[i] = dout[i] * (g * s);
        dg[i] = dout[i] * up[i] * s * (1.0f + g * (1.0f - s));
    }
}

static void avx_vec_scale(float* x, float s, size_t n) {
    __m256 vs = _mm256_set1_ps(s);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    for (; i < n; ++i) x[i] *= s;
}

static double avx_grad_sq_norm(const float* g, size_t n) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += (double)g[i] * (double)g[i];
    return ss;
}

static void avx_adamw_step(float* p, const float* g, float* m, float* v, size_t n,
                           float lr, float wd, float b1, float b2, float eps,
                           float bc1, float bc2) {
    __m256 vb1 = _mm256_set1_ps(b1), vob1 = _mm256_set1_ps(1.0f - b1);
    __m256 vb2 = _mm256_set1_ps(b2), vob2 = _mm256_set1_ps(1.0f - b2);
    __m256 vlr = _mm256_set1_ps(lr), vws = _mm256_set1_ps(1.0f - lr * wd);
    __m256 vbc1 = _mm256_set1_ps(1.0f / bc1), vbc2 = _mm256_set1_ps(1.0f / bc2);
    __m256 veps = _mm256_set1_ps(eps);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 gi = _mm256_loadu_ps(g + i);
        __m256 mi = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(m + i), _mm256_mul_ps(vob1, gi));
        __m256 vi = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(v + i), _mm256_mul_ps(vob2, _mm256_mul_ps(gi, gi)));
        _mm256_storeu_ps(m + i, mi);
        _mm256_storeu_ps(v + i, vi);
        __m256 mh = _mm256_mul_ps(mi, vbc1);
        __m256 vh = _mm256_sqrt_ps(_mm256_mul_ps(vi, vbc2));
        __m256 pi = _mm256_mul_ps(_mm256_loadu_ps(p + i), vws);
        _mm256_storeu_ps(p + i, _mm256_fnmadd_ps(vlr, _mm256_div_ps(mh, _mm256_add_ps(vh, veps)), pi));
    }
    float wscale = 1.0f - lr * wd, one_m_b1 = 1.0f - b1, one_m_b2 = 1.0f - b2;
    for (; i < n; ++i) {
        float gi = g[i];
        float mi = b1 * m[i] + one_m_b1 * gi;
        float vi = b2 * v[i] + one_m_b2 * gi * gi;
        m[i] = mi; v[i] = vi;
        p[i] = p[i] * wscale - lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps));
    }
}

static const X15Ops kAvxOps = {
    "c17_avx2_fma",
    avx_gemm_nt, avx_gemm_nn, avx_gemm_tn,
    avx_dot_f32, avx_axpy_f32,
    avx_rmsnorm_fwd, avx_rmsnorm_bwd,
    avx_silu_fwd, avx_silu_bwd,
    avx_swiglu_fwd, avx_swiglu_bwd,
    avx_vec_scale, avx_grad_sq_norm, avx_adamw_step
};

const X15Ops* x15_ops_avx2(void) { return &kAvxOps; }

#else
const X15Ops* x15_ops_avx2(void) { return x15_ops_scalar_ref(); }
#endif
