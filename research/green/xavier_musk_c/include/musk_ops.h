/* Xavier Musk — Mathematical operator dispatch table (scalar ref vs AVX2+FMA vs CUDA). */
#ifndef MUSK_OPS_H
#define MUSK_OPS_H

#include "musk_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* GEMM conventions (row-major):
 *   gemm_nt: C[M, N] = A[M, K] @ B[N, K]^T (+ optional bias[N])
 *   gemm_tn: C[M, N] = A[K, M]^T @ B[K, N] (if accum != 0, adds into C)
 *   gemm_nn: C[M, N] = A[M, K] @ B[K, N]   (if accum != 0, adds into C)
 */
typedef struct MuskOps {
    MuskBackend backend;
    void (*gemm_nt)(const float* A, const float* B, const float* bias, float* C,
                    size_t M, size_t K, size_t N, int accum);
    void (*gemm_tn)(const float* A, const float* B, float* C,
                    size_t K, size_t M, size_t N, int accum);
    void (*gemm_nn)(const float* A, const float* B, float* C,
                    size_t M, size_t K, size_t N, int accum);
    void (*rmsnorm_fwd)(const float* x, const float* g, float* y, float* inv_rms,
                        size_t T, size_t D, float eps);
    void (*rmsnorm_bwd)(const float* x, const float* g, const float* inv_rms, const float* dy,
                        float* gg, float* dx, size_t T, size_t D);
    void (*silu_fwd)(const float* x, float* y, size_t n);
    void (*swiglu_fwd)(const float* gate, const float* up, float* out, size_t n);
    void (*swiglu_bwd)(const float* gate, const float* up, const float* dout,
                       float* dgate, float* dup, size_t n);
    void (*adamw_step)(float* params, const float* grads, float* m, float* v, size_t n,
                       float lr, float wd, float b1, float b2, float eps, float bc1, float bc2);
    double (*grad_sq_norm)(const float* grads, size_t n);
    void (*vec_scale)(float* x, float s, size_t n);
    void (*vec_axpy)(float* y, const float* x, float a, size_t n);
} MuskOps;

const MuskOps* musk_ops_scalar_ref(void);
const MuskOps* musk_ops_avx2(void);
const MuskOps* musk_ops_select(MuskBackend bk);

/* FP32 helpers shared by all CPU backends */
void musk_rope_apply(const float* in, float* out, const float* rope_cos, const float* rope_sin,
                     size_t T, size_t D, size_t n_heads, int inv);
void musk_softmax_row(const float* in, float* out, size_t n);
float musk_cross_entropy_grad(const float* logits, size_t vocab, int target, float* dlogits, float scale);

/* Exact FP64 linear algebra (Householder/MGS QR, Cholesky, one-sided Jacobi SVD) */
void musk_dgemm_nn(const double* A, const double* B, double* C, size_t M, size_t K, size_t N);
MuskStatus musk_qr_mgs_f64(double* Q, size_t rows, size_t cols);

#ifdef __cplusplus
}
#endif

#endif /* MUSK_OPS_H */
