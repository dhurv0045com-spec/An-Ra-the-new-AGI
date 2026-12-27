/* Xavier Musk — Clean, readable portable C17 scalar reference operators. */
#include "musk_ops.h"

#include <math.h>
#include <string.h>

static inline float ref_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static void ref_gemm_nt(const float* A, const float* B, const float* bias, float* C,
                        size_t M, size_t K, size_t N, int accum) {
    for (size_t i = 0; i < M; ++i) {
        const float* ai = A + i * K;
        float* ci = C + i * N;
        for (size_t j = 0; j < N; ++j) {
            const float* bj = B + j * K;
            float s = accum ? ci[j] : (bias ? bias[j] : 0.0f);
            if (accum && bias) s += bias[j];
            for (size_t k = 0; k < K; ++k) s += ai[k] * bj[k];
            ci[j] = s;
        }
    }
}

static void ref_gemm_tn(const float* A, const float* B, float* C,
                        size_t K, size_t M, size_t N, int accum) {
    if (!accum) memset(C, 0, M * N * sizeof(float));
    for (size_t k = 0; k < K; ++k) {
        const float* ak = A + k * M;
        const float* bk = B + k * N;
        for (size_t i = 0; i < M; ++i) {
            float a = ak[i];
            float* ci = C + i * N;
            for (size_t j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

static void ref_gemm_nn(const float* A, const float* B, float* C,
                        size_t M, size_t K, size_t N, int accum) {
    if (!accum) memset(C, 0, M * N * sizeof(float));
    for (size_t i = 0; i < M; ++i) {
        const float* ai = A + i * K;
        float* ci = C + i * N;
        for (size_t k = 0; k < K; ++k) {
            float a = ai[k];
            const float* bk = B + k * N;
            for (size_t j = 0; j < N; ++j) ci[j] += a * bk[j];
        }
    }
}

static void ref_rmsnorm_fwd(const float* x, const float* g, float* y, float* inv_rms,
                            size_t T, size_t D, float eps) {
    const float inv_d = 1.0f / (float)D;
    for (size_t t = 0; t < T; ++t) {
        const float* xt = x + t * D;
        float* yt = y + t * D;
        float ss = 0.0f;
        for (size_t d = 0; d < D; ++d) ss += xt[d] * xt[d];
        float ir = 1.0f / sqrtf(ss * inv_d + eps);
        inv_rms[t] = ir;
        for (size_t d = 0; d < D; ++d) yt[d] = xt[d] * ir * g[d];
    }
}

static void ref_rmsnorm_bwd(const float* x, const float* g, const float* inv_rms, const float* dy,
                            float* gg, float* dx, size_t T, size_t D) {
    const float inv_d = 1.0f / (float)D;
    for (size_t t = 0; t < T; ++t) {
        const float* xt = x + t * D;
        const float* dyt = dy + t * D;
        float* dxt = dx + t * D;
        float ir = inv_rms[t];
        float dot = 0.0f;
        for (size_t d = 0; d < D; ++d) {
            float xn = xt[d] * ir;
            gg[d] += dyt[d] * xn;
            dot += dyt[d] * g[d] * xn;
        }
        float coeff = dot * inv_d;
        for (size_t d = 0; d < D; ++d) {
            dxt[d] += ir * (dyt[d] * g[d] - coeff * (xt[d] * ir));
        }
    }
}

static void ref_silu_fwd(const float* x, float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        y[i] = v * ref_sigmoid(v);
    }
}

static void ref_swiglu_fwd(const float* gate, const float* up, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        out[i] = (g * ref_sigmoid(g)) * up[i];
    }
}

static void ref_swiglu_bwd(const float* gate, const float* up, const float* dout,
                           float* dgate, float* dup, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float s = ref_sigmoid(g);
        float do_i = dout[i];
        dup[i] = do_i * (g * s);
        dgate[i] = do_i * up[i] * s * (1.0f + g * (1.0f - s));
    }
}

static void ref_adamw_step(float* params, const float* grads, float* m, float* v, size_t n,
                           float lr, float wd, float b1, float b2, float eps, float bc1, float bc2) {
    const float decay = 1.0f - lr * wd;
    const float omb1 = 1.0f - b1;
    const float omb2 = 1.0f - b2;
    const float inv_bc1 = 1.0f / bc1;
    const float inv_bc2 = 1.0f / bc2;
    for (size_t i = 0; i < n; ++i) {
        float g = grads[i];
        float mi = b1 * m[i] + omb1 * g;
        float vi = b2 * v[i] + omb2 * g * g;
        m[i] = mi;
        v[i] = vi;
        float mhat = mi * inv_bc1;
        float vhat = vi * inv_bc2;
        params[i] = params[i] * decay - lr * mhat / (sqrtf(vhat) + eps);
    }
}

static double ref_grad_sq_norm(const float* grads, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = (double)grads[i];
        s += g * g;
    }
    return s;
}

static void ref_vec_scale(float* x, float s, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] *= s;
}

static void ref_vec_axpy(float* y, const float* x, float a, size_t n) {
    for (size_t i = 0; i < n; ++i) y[i] += a * x[i];
}

static const MuskOps g_scalar_ops = {
    MUSK_BACKEND_SCALAR_REF,
    ref_gemm_nt,
    ref_gemm_tn,
    ref_gemm_nn,
    ref_rmsnorm_fwd,
    ref_rmsnorm_bwd,
    ref_silu_fwd,
    ref_swiglu_fwd,
    ref_swiglu_bwd,
    ref_adamw_step,
    ref_grad_sq_norm,
    ref_vec_scale,
    ref_vec_axpy
};

const MuskOps* musk_ops_scalar_ref(void) {
    return &g_scalar_ops;
}

const MuskOps* musk_ops_select(MuskBackend bk) {
    if (bk == MUSK_BACKEND_SCALAR_REF) return musk_ops_scalar_ref();
    return musk_ops_avx2();
}

void musk_rope_apply(const float* in, float* out, const float* rope_cos, const float* rope_sin,
                     size_t T, size_t D, size_t n_heads, int inv) {
    const size_t hd = D / n_heads;
    const size_t half = hd / 2;
    for (size_t t = 0; t < T; ++t) {
        const float* cs = rope_cos + t * half;
        const float* sn = rope_sin + t * half;
        for (size_t h = 0; h < n_heads; ++h) {
            const float* src = in + t * D + h * hd;
            float* dst = out + t * D + h * hd;
            for (size_t q = 0; q < half; ++q) {
                float a = src[2 * q];
                float b = src[2 * q + 1];
                float c = cs[q];
                float s = sn[q];
                if (!inv) {
                    dst[2 * q] = c * a - s * b;
                    dst[2 * q + 1] = s * a + c * b;
                } else {
                    dst[2 * q] = c * a + s * b;
                    dst[2 * q + 1] = -s * a + c * b;
                }
            }
        }
    }
}

void musk_softmax_row(const float* in, float* out, size_t n) {
    float mx = in[0];
    for (size_t i = 1; i < n; ++i) {
        if (in[i] > mx) mx = in[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float e = expf(in[i] - mx);
        out[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (size_t i = 0; i < n; ++i) out[i] *= inv;
}

float musk_cross_entropy_grad(const float* logits, size_t vocab, int target, float* dlogits, float scale) {
    float mx = logits[0];
    for (size_t i = 1; i < vocab; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < vocab; ++i) sum += expf(logits[i] - mx);
    float lse = mx + logf(sum);
    float loss = lse - logits[target];
    if (dlogits) {
        float inv_s = 1.0f / sum;
        for (size_t i = 0; i < vocab; ++i) {
            float p = expf(logits[i] - mx) * inv_s;
            dlogits[i] += scale * (p - ((int)i == target ? 1.0f : 0.0f));
        }
    }
    return loss * scale;
}

void musk_dgemm_nn(const double* A, const double* B, double* C, size_t M, size_t K, size_t N) {
    memset(C, 0, M * N * sizeof(double));
    for (size_t i = 0; i < M; ++i) {
        for (size_t k = 0; k < K; ++k) {
            double a = A[i * K + k];
            for (size_t j = 0; j < N; ++j) C[i * N + j] += a * B[k * N + j];
        }
    }
}

/* Double-pass Modified Gram-Schmidt QR (machine-precision ~1e-15 orthogonality) */
MuskStatus musk_qr_mgs_f64(double* Q, size_t rows, size_t cols) {
    if (!Q || cols > rows) return MUSK_ERR_SHAPE;
    for (size_t j = 0; j < cols; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i < j; ++i) {
                double dot = 0.0;
                for (size_t r = 0; r < rows; ++r) dot += Q[r * cols + i] * Q[r * cols + j];
                for (size_t r = 0; r < rows; ++r) Q[r * cols + j] -= dot * Q[r * cols + i];
            }
        }
        double n2 = 0.0;
        for (size_t r = 0; r < rows; ++r) n2 += Q[r * cols + j] * Q[r * cols + j];
        double nrm = sqrt(n2);
        if (nrm < 1e-15) return MUSK_ERR_NAN;
        double inv = 1.0 / nrm;
        for (size_t r = 0; r < rows; ++r) Q[r * cols + j] *= inv;
    }
    return MUSK_OK;
}
