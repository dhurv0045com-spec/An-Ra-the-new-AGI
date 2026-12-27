/* Xavier 15 — Operator dispatch table (scalar ref vs AVX2+FMA + vectorized windowed attention). */
#ifndef X15_OPS_H
#define X15_OPS_H

#include "x15_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct X15Ops {
    const char* name;
    /* C[M,N] = A[M,K] @ B[N,K]^T (+ optional bias[N]); if accum==1, C += ... */
    void (*gemm_nt)(const float* A, const float* B, const float* bias, float* C,
                    size_t M, size_t K, size_t N, int accum);
    /* C[M,N] = A[M,K] @ B[K,N] */
    void (*gemm_nn)(const float* A, const float* B, float* C,
                    size_t M, size_t K, size_t N, int accum);
    /* C[M,N] = A[K,M]^T @ B[K,N] */
    void (*gemm_tn)(const float* A, const float* B, float* C,
                    size_t K, size_t M, size_t N, int accum);
    /* Dot product & scaled axpy (vectorized for windowed causal attention!) */
    float (*dot_f32)(const float* a, const float* b, size_t n);
    void (*axpy_f32)(float* dst, const float* src, float alpha, size_t n);
    /* RMSNorm forward/backward */
    void (*rmsnorm_fwd)(const float* x, const float* g, float* y, float* inv_rms,
                        size_t rows, size_t dim, float eps);
    void (*rmsnorm_bwd)(const float* x, const float* g, const float* inv_rms,
                        const float* dy, float* dg, float* dx, size_t rows, size_t dim);
    /* Activations */
    void (*silu_fwd)(const float* x, float* y, size_t n);
    void (*silu_bwd)(const float* x, const float* dy, float* dx, size_t n);
    void (*swiglu_fwd)(const float* gate, const float* up, float* out, size_t n);
    void (*swiglu_bwd)(const float* gate, const float* up, const float* dout,
                       float* dg, float* du, size_t n);
    /* Vector math & AdamW */
    void (*vec_scale)(float* x, float s, size_t n);
    double (*grad_sq_norm)(const float* g, size_t n);
    void (*adamw_step)(float* p, const float* g, float* m, float* v, size_t n,
                       float lr, float wd, float b1, float b2, float eps,
                       float bc1, float bc2);
} X15Ops;

const X15Ops* x15_ops_scalar_ref(void);
const X15Ops* x15_ops_avx2(void);
const X15Ops* x15_ops_select(X15Backend bk);

/* Shared inline helpers */
void x15_rope_apply(const float* in, float* out, const float* rcos, const float* rsin,
                    size_t T, size_t D, size_t H, int inverse);
float x15_cross_entropy_grad(const float* logits, size_t V, int target,
                             float* dlogits, float scale);

/* Strictly causal left-padded grouped Conv1d: W [D, kernel, grp_in] where grp_in = D / groups */
void x15_causal_conv1d_fwd(const float* x, const float* w, const float* b, float* y,
                           size_t T, size_t D, size_t kernel, size_t groups, int accum);
void x15_causal_conv1d_bwd(const float* x, const float* w, const float* dy,
                           float* dx, float* dw, float* db,
                           size_t T, size_t D, size_t kernel, size_t groups);

#ifdef __cplusplus
}
#endif

#endif /* X15_OPS_H */
