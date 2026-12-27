/* Xavier 15 — Readable portable C17 scalar reference operators + causal Conv1d + RoPE + CE. */
#include "x15_ops.h"

#include <math.h>
#include <string.h>

static void ref_gemm_nt(const float* A, const float* B, const float* bias, float* C,
                        size_t M, size_t K, size_t N, int accum) {
    for (size_t i = 0; i < M; ++i) {
        const float* ai = A + i * K;
        float* ci = C + i * N;
        for (size_t j = 0; j < N; ++j) {
            const float* bj = B + j * K;
            float s = bias ? bias[j] : 0.0f;
            for (size_t k = 0; k < K; ++k) s += ai[k] * bj[k];
            ci[j] = accum ? (ci[j] + s) : s;
        }
    }
}

static void ref_gemm_nn(const float* A, const float* B, float* C,
                        size_t M, size_t K, size_t N, int accum) {
    if (!accum) memset(C, 0, M * N * sizeof(float));
    for (size_t i = 0; i < M; ++i) {
        for (size_t k = 0; k < K; ++k) {
            float a = A[i * K + k];
            const float* bk = B + k * N;
            float* ci = C + i * N;
            for (size_t j = 0; j < N; ++j) ci[j] += a * bk[j];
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

static float ref_dot(const float* a, const float* b, size_t n) {
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void ref_axpy(float* dst, const float* src, float alpha, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] += alpha * src[i];
}

static void ref_rmsnorm_fwd(const float* x, const float* g, float* y, float* inv_rms,
                            size_t rows, size_t dim, float eps) {
    float inv_d = 1.0f / (float)dim;
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * dim;
        float* yr = y + r * dim;
        float ss = 0.0f;
        for (size_t d = 0; d < dim; ++d) ss += xr[d] * xr[d];
        float ir = 1.0f / sqrtf(ss * inv_d + eps);
        if (inv_rms) inv_rms[r] = ir;
        for (size_t d = 0; d < dim; ++d) yr[d] = xr[d] * ir * g[d];
    }
}

static void ref_rmsnorm_bwd(const float* x, const float* g, const float* inv_rms,
                            const float* dy, float* dg, float* dx, size_t rows, size_t dim) {
    float inv_d = 1.0f / (float)dim;
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * dim;
        const float* dyr = dy + r * dim;
        float* dxr = dx + r * dim;
        float ir = inv_rms[r];
        float ir3 = ir * ir * ir;
        float dot = 0.0f;
        for (size_t d = 0; d < dim; ++d) {
            float gd = dyr[d] * g[d];
            dot += gd * xr[d];
            if (dg) dg[d] += dyr[d] * xr[d] * ir;
        }
        float c = dot * ir3 * inv_d;
        for (size_t d = 0; d < dim; ++d) dxr[d] += dyr[d] * g[d] * ir - xr[d] * c;
    }
}

static void ref_silu_fwd(const float* x, float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        float s = 1.0f / (1.0f + expf(-v));
        y[i] = v * s;
    }
}

static void ref_silu_bwd(const float* x, const float* dy, float* dx, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        float s = 1.0f / (1.0f + expf(-v));
        dx[i] = dy[i] * s * (1.0f + v * (1.0f - s));
    }
}

static void ref_swiglu_fwd(const float* gate, const float* up, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float s = 1.0f / (1.0f + expf(-g));
        out[i] = (g * s) * up[i];
    }
}

static void ref_swiglu_bwd(const float* gate, const float* up, const float* dout,
                           float* dg, float* du, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        float s = 1.0f / (1.0f + expf(-g));
        float sig_g = g * s;
        float dsig = s * (1.0f + g * (1.0f - s));
        du[i] = dout[i] * sig_g;
        dg[i] = dout[i] * up[i] * dsig;
    }
}

static void ref_vec_scale(float* x, float s, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] *= s;
}

static double ref_grad_sq_norm(const float* g, size_t n) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += (double)g[i] * (double)g[i];
    return ss;
}

static void ref_adamw_step(float* p, const float* g, float* m, float* v, size_t n,
                           float lr, float wd, float b1, float b2, float eps,
                           float bc1, float bc2) {
    float one_m_b1 = 1.0f - b1, one_m_b2 = 1.0f - b2;
    float wscale = 1.0f - lr * wd;
    for (size_t i = 0; i < n; ++i) {
        float gi = g[i];
        float mi = b1 * m[i] + one_m_b1 * gi;
        float vi = b2 * v[i] + one_m_b2 * gi * gi;
        m[i] = mi; v[i] = vi;
        float mh = mi / bc1;
        float vh = vi / bc2;
        p[i] = p[i] * wscale - lr * (mh / (sqrtf(vh) + eps));
    }
}

static const X15Ops kRefOps = {
    "c17_scalar_ref",
    ref_gemm_nt, ref_gemm_nn, ref_gemm_tn,
    ref_dot, ref_axpy,
    ref_rmsnorm_fwd, ref_rmsnorm_bwd,
    ref_silu_fwd, ref_silu_bwd,
    ref_swiglu_fwd, ref_swiglu_bwd,
    ref_vec_scale, ref_grad_sq_norm, ref_adamw_step
};

const X15Ops* x15_ops_scalar_ref(void) { return &kRefOps; }

const X15Ops* x15_ops_select(X15Backend bk) {
    return (bk == X15_BACKEND_SCALAR_REF) ? x15_ops_scalar_ref() : x15_ops_avx2();
}

void x15_rope_apply(const float* in, float* out, const float* rcos, const float* rsin,
                    size_t T, size_t D, size_t H, int inverse) {
    size_t hd = D / H;
    size_t half = hd / 2;
    float sgn = inverse ? -1.0f : 1.0f;
    for (size_t t = 0; t < T; ++t) {
        const float* ct = rcos + t * half;
        const float* st = rsin + t * half;
        for (size_t h = 0; h < H; ++h) {
            const float* src = in + t * D + h * hd;
            float* dst = out + t * D + h * hd;
            for (size_t q = 0; q < half; ++q) {
                float a = src[2 * q], b = src[2 * q + 1];
                float c = ct[q], s = st[q] * sgn;
                dst[2 * q] = c * a - s * b;
                dst[2 * q + 1] = s * a + c * b;
            }
        }
    }
}

float x15_cross_entropy_grad(const float* logits, size_t V, int target,
                             float* dlogits, float scale) {
    float mx = logits[0];
    for (size_t j = 1; j < V; ++j) if (logits[j] > mx) mx = logits[j];
    float sum = 0.0f;
    for (size_t j = 0; j < V; ++j) {
        float e = expf(logits[j] - mx);
        dlogits[j] = e;
        sum += e;
    }
    float inv_s = 1.0f / sum;
    int tgt = (target < 0) ? 0 : ((size_t)target >= V ? (int)V - 1 : target);
    float loss = -((logits[tgt] - mx) - logf(sum)) * scale;
    for (size_t j = 0; j < V; ++j) {
        float p = dlogits[j] * inv_s;
        dlogits[j] = (p - ((int)j == tgt ? 1.0f : 0.0f)) * scale;
    }
    return loss;
}

/* Strictly causal left-padded grouped Conv1d: output[t, o] only depends on x[t-k+1..t] */
void x15_causal_conv1d_fwd(const float* x, const float* w, const float* b, float* y,
                           size_t T, size_t D, size_t kernel, size_t groups, int accum) {
    size_t grp_ch = D / groups;
    for (size_t t = 0; t < T; ++t) {
        for (size_t o = 0; o < D; ++o) {
            size_t g = o / grp_ch;
            size_t c_base = g * grp_ch;
            float s = b ? b[o] : 0.0f;
            const float* wo = w + o * kernel * grp_ch;
            for (size_t k = 0; k < kernel; ++k) {
                /* Left-pad only: tap k maps to position t + k - (kernel - 1) */
                if (t + k < kernel - 1) continue;
                size_t src_t = t + k - (kernel - 1);
                const float* xs = x + src_t * D + c_base;
                const float* wk = wo + k * grp_ch;
                for (size_t c = 0; c < grp_ch; ++c) s += xs[c] * wk[c];
            }
            y[t * D + o] = accum ? (y[t * D + o] + s) : s;
        }
    }
}

void x15_causal_conv1d_bwd(const float* x, const float* w, const float* dy,
                           float* dx, float* dw, float* db,
                           size_t T, size_t D, size_t kernel, size_t groups) {
    size_t grp_ch = D / groups;
    for (size_t t = 0; t < T; ++t) {
        for (size_t o = 0; o < D; ++o) {
            float gval = dy[t * D + o];
            if (db) db[o] += gval;
            size_t g = o / grp_ch;
            size_t c_base = g * grp_ch;
            const float* wo = w + o * kernel * grp_ch;
            float* dwo = dw ? (dw + o * kernel * grp_ch) : NULL;
            for (size_t k = 0; k < kernel; ++k) {
                if (t + k < kernel - 1) continue;
                size_t src_t = t + k - (kernel - 1);
                const float* xs = x + src_t * D + c_base;
                float* dxs = dx + src_t * D + c_base;
                const float* wk = wo + k * grp_ch;
                float* dwk = dwo ? (dwo + k * grp_ch) : NULL;
                for (size_t c = 0; c < grp_ch; ++c) {
                    if (dwk) dwk[c] += gval * xs[c];
                    dxs[c] += gval * wk[c];
                }
            }
        }
    }
}
