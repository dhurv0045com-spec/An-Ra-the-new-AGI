/* Xavier Musk — Cache-blocked AVX2+FMA SIMD kernels (pure C17, scalar fallback). */
#include "musk_ops.h"

#include <math.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static inline float avx_hsum256(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

/* Fast minimax exp(x) clamped to [-88, 88], accuracy ~1e-6 */
static inline __m256 avx_exp_ps(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-88.0f);
    const __m256 hi = _mm256_set1_ps(88.0f);
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, log2e, _mm256_set1_ps(0.5f)));
    x = _mm256_fnmadd_ps(fx, ln2_hi, x);
    x = _mm256_fnmadd_ps(fx, ln2_lo, x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

static inline __m256 avx_sigmoid_ps(__m256 x) {
    __m256 e = avx_exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x));
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}

/* 4x2 register-tiled GEMM_NT: C[M, N] = A[M, K] @ B[N, K]^T (+ bias) */
static void avx_gemm_nt(const float* A, const float* B, const float* bias, float* C,
                        size_t M, size_t K, size_t N, int accum) {
    const size_t KC = 128;
    const size_t MC = 64;
    const size_t NC = 64;
    if (!accum) {
        if (bias) {
            for (size_t i = 0; i < M; ++i) memcpy(C + i * N, bias, N * sizeof(float));
        } else {
            memset(C, 0, M * N * sizeof(float));
        }
    } else if (bias) {
        for (size_t i = 0; i < M; ++i) {
            float* ci = C + i * N;
            size_t j = 0;
            for (; j + 8 <= N; j += 8) {
                _mm256_storeu_ps(ci + j, _mm256_add_ps(_mm256_loadu_ps(ci + j), _mm256_loadu_ps(bias + j)));
            }
            for (; j < N; ++j) ci[j] += bias[j];
        }
    }

    for (size_t i0 = 0; i0 < M; i0 += MC) {
        size_t i_end = (i0 + MC < M) ? (i0 + MC) : M;
        for (size_t j0 = 0; j0 < N; j0 += NC) {
            size_t j_end = (j0 + NC < N) ? (j0 + NC) : N;
            for (size_t k0 = 0; k0 < K; k0 += KC) {
                size_t k_end = (k0 + KC < K) ? (k0 + KC) : K;
                size_t i = i0;
                for (; i + 4 <= i_end; i += 4) {
                    const float* a0 = A + (i + 0) * K;
                    const float* a1 = A + (i + 1) * K;
                    const float* a2 = A + (i + 2) * K;
                    const float* a3 = A + (i + 3) * K;
                    size_t j = j0;
                    for (; j + 2 <= j_end; j += 2) {
                        const float* b0 = B + (j + 0) * K;
                        const float* b1 = B + (j + 1) * K;
                        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                        size_t k = k0;
                        for (; k + 8 <= k_end; k += 8) {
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
                        float s00 = avx_hsum256(c00), s01 = avx_hsum256(c01);
                        float s10 = avx_hsum256(c10), s11 = avx_hsum256(c11);
                        float s20 = avx_hsum256(c20), s21 = avx_hsum256(c21);
                        float s30 = avx_hsum256(c30), s31 = avx_hsum256(c31);
                        for (; k < k_end; ++k) {
                            float fb0 = b0[k], fb1 = b1[k];
                            s00 += a0[k] * fb0; s01 += a0[k] * fb1;
                            s10 += a1[k] * fb0; s11 += a1[k] * fb1;
                            s20 += a2[k] * fb0; s21 += a2[k] * fb1;
                            s30 += a3[k] * fb0; s31 += a3[k] * fb1;
                        }
                        C[(i + 0) * N + j + 0] += s00; C[(i + 0) * N + j + 1] += s01;
                        C[(i + 1) * N + j + 0] += s10; C[(i + 1) * N + j + 1] += s11;
                        C[(i + 2) * N + j + 0] += s20; C[(i + 2) * N + j + 1] += s21;
                        C[(i + 3) * N + j + 0] += s30; C[(i + 3) * N + j + 1] += s31;
                    }
                    for (; j < j_end; ++j) {
                        const float* bj = B + j * K;
                        for (size_t ii = 0; ii < 4; ++ii) {
                            const float* ai = A + (i + ii) * K;
                            __m256 acc = _mm256_setzero_ps();
                            size_t k = k0;
                            for (; k + 8 <= k_end; k += 8) {
                                acc = _mm256_fmadd_ps(_mm256_loadu_ps(ai + k), _mm256_loadu_ps(bj + k), acc);
                            }
                            float s = avx_hsum256(acc);
                            for (; k < k_end; ++k) s += ai[k] * bj[k];
                            C[(i + ii) * N + j] += s;
                        }
                    }
                }
                for (; i < i_end; ++i) {
                    const float* ai = A + i * K;
                    for (size_t j = j0; j < j_end; ++j) {
                        const float* bj = B + j * K;
                        __m256 acc = _mm256_setzero_ps();
                        size_t k = k0;
                        for (; k + 8 <= k_end; k += 8) {
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(ai + k), _mm256_loadu_ps(bj + k), acc);
                        }
                        float s = avx_hsum256(acc);
                        for (; k < k_end; ++k) s += ai[k] * bj[k];
                        C[i * N + j] += s;
                    }
                }
            }
        }
    }
}

/* Cache-blocked 4x16 AVX2+FMA GEMM_TN: C[M, N] = A[K, M]^T @ B[K, N] */
static void avx_gemm_tn(const float* A, const float* B, float* C,
                        size_t K, size_t M, size_t N, int accum) {
    if (!accum) memset(C, 0, M * N * sizeof(float));
    const size_t KC = 64, MC = 32;
    for (size_t k0 = 0; k0 < K; k0 += KC) {
        size_t k_end = (k0 + KC < K) ? (k0 + KC) : K;
        for (size_t i0 = 0; i0 < M; i0 += MC) {
            size_t i_end = (i0 + MC < M) ? (i0 + MC) : M;
            size_t j = 0;
            for (; j + 16 <= N; j += 16) {
                size_t i = i0;
                for (; i + 4 <= i_end; i += 4) {
                    float* c0 = C + (i + 0) * N + j;
                    float* c1 = C + (i + 1) * N + j;
                    float* c2 = C + (i + 2) * N + j;
                    float* c3 = C + (i + 3) * N + j;
                    __m256 r00 = _mm256_loadu_ps(c0), r01 = _mm256_loadu_ps(c0 + 8);
                    __m256 r10 = _mm256_loadu_ps(c1), r11 = _mm256_loadu_ps(c1 + 8);
                    __m256 r20 = _mm256_loadu_ps(c2), r21 = _mm256_loadu_ps(c2 + 8);
                    __m256 r30 = _mm256_loadu_ps(c3), r31 = _mm256_loadu_ps(c3 + 8);
                    for (size_t k = k0; k < k_end; ++k) {
                        const float* bk = B + k * N + j;
                        __m256 b0 = _mm256_loadu_ps(bk);
                        __m256 b1 = _mm256_loadu_ps(bk + 8);
                        const float* ak = A + k * M + i;
                        __m256 a0 = _mm256_set1_ps(ak[0]);
                        __m256 a1 = _mm256_set1_ps(ak[1]);
                        __m256 a2 = _mm256_set1_ps(ak[2]);
                        __m256 a3 = _mm256_set1_ps(ak[3]);
                        r00 = _mm256_fmadd_ps(a0, b0, r00); r01 = _mm256_fmadd_ps(a0, b1, r01);
                        r10 = _mm256_fmadd_ps(a1, b0, r10); r11 = _mm256_fmadd_ps(a1, b1, r11);
                        r20 = _mm256_fmadd_ps(a2, b0, r20); r21 = _mm256_fmadd_ps(a2, b1, r21);
                        r30 = _mm256_fmadd_ps(a3, b0, r30); r31 = _mm256_fmadd_ps(a3, b1, r31);
                    }
                    _mm256_storeu_ps(c0, r00); _mm256_storeu_ps(c0 + 8, r01);
                    _mm256_storeu_ps(c1, r10); _mm256_storeu_ps(c1 + 8, r11);
                    _mm256_storeu_ps(c2, r20); _mm256_storeu_ps(c2 + 8, r21);
                    _mm256_storeu_ps(c3, r30); _mm256_storeu_ps(c3 + 8, r31);
                }
                for (; i < i_end; ++i) {
                    float* ci = C + i * N + j;
                    __m256 r0 = _mm256_loadu_ps(ci), r1 = _mm256_loadu_ps(ci + 8);
                    for (size_t k = k0; k < k_end; ++k) {
                        __m256 va = _mm256_set1_ps(A[k * M + i]);
                        r0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(B + k * N + j), r0);
                        r1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(B + k * N + j + 8), r1);
                    }
                    _mm256_storeu_ps(ci, r0); _mm256_storeu_ps(ci + 8, r1);
                }
            }
            for (size_t k = k0; k < k_end; ++k) {
                const float* bk = B + k * N;
                const float* ak = A + k * M;
                for (size_t i = i0; i < i_end; ++i) {
                    float a = ak[i];
                    float* ci = C + i * N;
                    for (size_t jj = j; jj < N; ++jj) ci[jj] += a * bk[jj];
                }
            }
        }
    }
}

/* Cache-blocked 4x16 AVX2+FMA GEMM_NN: C[M, N] = A[M, K] @ B[K, N] */
static void avx_gemm_nn(const float* A, const float* B, float* C,
                        size_t M, size_t K, size_t N, int accum) {
    if (!accum) memset(C, 0, M * N * sizeof(float));
    const size_t KC = 64;
    for (size_t k0 = 0; k0 < K; k0 += KC) {
        size_t k_end = (k0 + KC < K) ? (k0 + KC) : K;
        size_t i = 0;
        for (; i + 4 <= M; i += 4) {
            size_t j = 0;
            for (; j + 16 <= N; j += 16) {
                float* c0 = C + (i + 0) * N + j;
                float* c1 = C + (i + 1) * N + j;
                float* c2 = C + (i + 2) * N + j;
                float* c3 = C + (i + 3) * N + j;
                __m256 r00 = _mm256_loadu_ps(c0), r01 = _mm256_loadu_ps(c0 + 8);
                __m256 r10 = _mm256_loadu_ps(c1), r11 = _mm256_loadu_ps(c1 + 8);
                __m256 r20 = _mm256_loadu_ps(c2), r21 = _mm256_loadu_ps(c2 + 8);
                __m256 r30 = _mm256_loadu_ps(c3), r31 = _mm256_loadu_ps(c3 + 8);
                for (size_t k = k0; k < k_end; ++k) {
                    const float* bk = B + k * N + j;
                    __m256 b0 = _mm256_loadu_ps(bk);
                    __m256 b1 = _mm256_loadu_ps(bk + 8);
                    __m256 a0 = _mm256_set1_ps(A[(i + 0) * K + k]);
                    __m256 a1 = _mm256_set1_ps(A[(i + 1) * K + k]);
                    __m256 a2 = _mm256_set1_ps(A[(i + 2) * K + k]);
                    __m256 a3 = _mm256_set1_ps(A[(i + 3) * K + k]);
                    r00 = _mm256_fmadd_ps(a0, b0, r00); r01 = _mm256_fmadd_ps(a0, b1, r01);
                    r10 = _mm256_fmadd_ps(a1, b0, r10); r11 = _mm256_fmadd_ps(a1, b1, r11);
                    r20 = _mm256_fmadd_ps(a2, b0, r20); r21 = _mm256_fmadd_ps(a2, b1, r21);
                    r30 = _mm256_fmadd_ps(a3, b0, r30); r31 = _mm256_fmadd_ps(a3, b1, r31);
                }
                _mm256_storeu_ps(c0, r00); _mm256_storeu_ps(c0 + 8, r01);
                _mm256_storeu_ps(c1, r10); _mm256_storeu_ps(c1 + 8, r11);
                _mm256_storeu_ps(c2, r20); _mm256_storeu_ps(c2 + 8, r21);
                _mm256_storeu_ps(c3, r30); _mm256_storeu_ps(c3 + 8, r31);
            }
            for (; j < N; ++j) {
                for (size_t ii = 0; ii < 4; ++ii) {
                    float s = 0.0f;
                    for (size_t k = k0; k < k_end; ++k) s += A[(i + ii) * K + k] * B[k * N + j];
                    C[(i + ii) * N + j] += s;
                }
            }
        }
        for (; i < M; ++i) {
            float* ci = C + i * N;
            for (size_t k = k0; k < k_end; ++k) {
                float a = A[i * K + k];
                __m256 va = _mm256_set1_ps(a);
                const float* bk = B + k * N;
                size_t j = 0;
                for (; j + 8 <= N; j += 8) {
                    _mm256_storeu_ps(ci + j, _mm256_fmadd_ps(va, _mm256_loadu_ps(bk + j), _mm256_loadu_ps(ci + j)));
                }
                for (; j < N; ++j) ci[j] += a * bk[j];
            }
        }
    }
}

static void avx_rmsnorm_fwd(const float* x, const float* g, float* y, float* inv_rms,
                            size_t T, size_t D, float eps) {
    const float inv_d = 1.0f / (float)D;
    for (size_t t = 0; t < T; ++t) {
        const float* xt = x + t * D;
        float* yt = y + t * D;
        __m256 vss = _mm256_setzero_ps();
        size_t d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256 vx = _mm256_loadu_ps(xt + d);
            vss = _mm256_fmadd_ps(vx, vx, vss);
        }
        float ss = avx_hsum256(vss);
        for (; d < D; ++d) ss += xt[d] * xt[d];
        float ir = 1.0f / sqrtf(ss * inv_d + eps);
        inv_rms[t] = ir;
        __m256 vir = _mm256_set1_ps(ir);
        d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256 vx = _mm256_loadu_ps(xt + d);
            __m256 vg = _mm256_loadu_ps(g + d);
            _mm256_storeu_ps(yt + d, _mm256_mul_ps(_mm256_mul_ps(vx, vir), vg));
        }
        for (; d < D; ++d) yt[d] = xt[d] * ir * g[d];
    }
}

static void avx_rmsnorm_bwd(const float* x, const float* g, const float* inv_rms, const float* dy,
                            float* gg, float* dx, size_t T, size_t D) {
    const float inv_d = 1.0f / (float)D;
    for (size_t t = 0; t < T; ++t) {
        const float* xt = x + t * D;
        const float* dyt = dy + t * D;
        float* dxt = dx + t * D;
        float ir = inv_rms[t];
        __m256 vir = _mm256_set1_ps(ir);
        __m256 vdot = _mm256_setzero_ps();
        size_t d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256 vx = _mm256_loadu_ps(xt + d);
            __m256 vdy = _mm256_loadu_ps(dyt + d);
            __m256 vg = _mm256_loadu_ps(g + d);
            __m256 vxn = _mm256_mul_ps(vx, vir);
            _mm256_storeu_ps(gg + d, _mm256_fmadd_ps(vdy, vxn, _mm256_loadu_ps(gg + d)));
            vdot = _mm256_fmadd_ps(_mm256_mul_ps(vdy, vg), vxn, vdot);
        }
        float dot = avx_hsum256(vdot);
        for (; d < D; ++d) {
            float xn = xt[d] * ir;
            gg[d] += dyt[d] * xn;
            dot += dyt[d] * g[d] * xn;
        }
        float coeff = dot * inv_d;
        __m256 vc = _mm256_set1_ps(coeff);
        d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256 vx = _mm256_loadu_ps(xt + d);
            __m256 vdy = _mm256_loadu_ps(dyt + d);
            __m256 vg = _mm256_loadu_ps(g + d);
            __m256 vxn = _mm256_mul_ps(vx, vir);
            __m256 term = _mm256_fnmadd_ps(vc, vxn, _mm256_mul_ps(vdy, vg));
            _mm256_storeu_ps(dxt + d, _mm256_fmadd_ps(vir, term, _mm256_loadu_ps(dxt + d)));
        }
        for (; d < D; ++d) dxt[d] += ir * (dyt[d] * g[d] - coeff * (xt[d] * ir));
    }
}

static void avx_silu_fwd(const float* x, float* y, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(vx, avx_sigmoid_ps(vx)));
    }
    for (; i < n; ++i) {
        float v = x[i];
        y[i] = v / (1.0f + expf(-v));
    }
}

static void avx_swiglu_fwd(const float* gate, const float* up, float* out, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vg = _mm256_loadu_ps(gate + i);
        __m256 vu = _mm256_loadu_ps(up + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vg, avx_sigmoid_ps(vg)), vu));
    }
    for (; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

static void avx_swiglu_bwd(const float* gate, const float* up, const float* dout,
                           float* dgate, float* dup, size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vg = _mm256_loadu_ps(gate + i);
        __m256 vu = _mm256_loadu_ps(up + i);
        __m256 vdo = _mm256_loadu_ps(dout + i);
        __m256 vs = avx_sigmoid_ps(vg);
        _mm256_storeu_ps(dup + i, _mm256_mul_ps(vdo, _mm256_mul_ps(vg, vs)));
        __m256 dsilu = _mm256_mul_ps(vs, _mm256_fmadd_ps(vg, _mm256_sub_ps(one, vs), one));
        _mm256_storeu_ps(dgate + i, _mm256_mul_ps(_mm256_mul_ps(vdo, vu), dsilu));
    }
    for (; i < n; ++i) {
        float g = gate[i];
        float s = 1.0f / (1.0f + expf(-g));
        dup[i] = dout[i] * (g * s);
        dgate[i] = dout[i] * up[i] * s * (1.0f + g * (1.0f - s));
    }
}

static void avx_adamw_step(float* params, const float* grads, float* m, float* v, size_t n,
                           float lr, float wd, float b1, float b2, float eps, float bc1, float bc2) {
    const __m256 vdecay = _mm256_set1_ps(1.0f - lr * wd);
    const __m256 vb1 = _mm256_set1_ps(b1);
    const __m256 vomb1 = _mm256_set1_ps(1.0f - b1);
    const __m256 vb2 = _mm256_set1_ps(b2);
    const __m256 vomb2 = _mm256_set1_ps(1.0f - b2);
    const __m256 vlr_bc1 = _mm256_set1_ps(lr / bc1);
    const __m256 vinv_s_bc2 = _mm256_set1_ps(1.0f / sqrtf(bc2));
    const __m256 veps = _mm256_set1_ps(eps);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vp = _mm256_loadu_ps(params + i);
        __m256 vg = _mm256_loadu_ps(grads + i);
        __m256 vm = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(m + i), _mm256_mul_ps(vomb1, vg));
        __m256 vv = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(v + i), _mm256_mul_ps(vomb2, _mm256_mul_ps(vg, vg)));
        _mm256_storeu_ps(m + i, vm);
        _mm256_storeu_ps(v + i, vv);
        __m256 denom = _mm256_fmadd_ps(_mm256_sqrt_ps(vv), vinv_s_bc2, veps);
        __m256 upd = _mm256_div_ps(_mm256_mul_ps(vlr_bc1, vm), denom);
        _mm256_storeu_ps(params + i, _mm256_fnmadd_ps(_mm256_set1_ps(1.0f), upd, _mm256_mul_ps(vp, vdecay)));
    }
    const float decay = 1.0f - lr * wd;
    for (; i < n; ++i) {
        float g = grads[i];
        float mi = b1 * m[i] + (1.0f - b1) * g;
        float vi = b2 * v[i] + (1.0f - b2) * g * g;
        m[i] = mi; v[i] = vi;
        params[i] = params[i] * decay - (lr / bc1) * mi / (sqrtf(vi) / sqrtf(bc2) + eps);
    }
}

static double avx_grad_sq_norm(const float* grads, size_t n) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(grads + i));
        __m256d d1 = _mm256_cvtps_pd(_mm_loadu_ps(grads + i + 4));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        acc1 = _mm256_fmadd_pd(d1, d1, acc1);
    }
    __m256d sum = _mm256_add_pd(acc0, acc1);
    double tmp[4];
    _mm256_storeu_pd(tmp, sum);
    double s = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < n; ++i) { double g = (double)grads[i]; s += g * g; }
    return s;
}

static void avx_vec_scale(float* x, float s, size_t n) {
    __m256 vs = _mm256_set1_ps(s);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    for (; i < n; ++i) x[i] *= s;
}

static void avx_vec_axpy(float* y, const float* x, float a, size_t n) {
    __m256 va = _mm256_set1_ps(a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

static const MuskOps g_avx2_ops = {
    MUSK_BACKEND_CPU_AVX2,
    avx_gemm_nt,
    avx_gemm_tn,
    avx_gemm_nn,
    avx_rmsnorm_fwd,
    avx_rmsnorm_bwd,
    avx_silu_fwd,
    avx_swiglu_fwd,
    avx_swiglu_bwd,
    avx_adamw_step,
    avx_grad_sq_norm,
    avx_vec_scale,
    avx_vec_axpy
};

const MuskOps* musk_ops_avx2(void) {
    return &g_avx2_ops;
}

#else
const MuskOps* musk_ops_avx2(void) {
    return musk_ops_scalar_ref();
}
#endif
