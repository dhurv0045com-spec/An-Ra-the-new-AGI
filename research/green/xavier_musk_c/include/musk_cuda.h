/* Xavier Musk — Dynamic pure C17 NVIDIA CUDA / cuBLAS / NVRTC GPU backend.
 * Zero nvcc required: dynamically loads cudart + cublas + nvrtc + nvcuda/libcuda at runtime.
 * Honest capability flags (FP32 always, FP16 TensorCore on sm>=7.0, BF16 on sm>=8.0, FP4=false).
 */
#ifndef MUSK_CUDA_H
#define MUSK_CUDA_H

#include "musk_continual.h"
#include "musk_seq.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MuskCudaCaps {
    int available;
    int device_count;
    int sm_major;
    int sm_minor;
    size_t vram_total_bytes;
    size_t vram_free_bytes;
    int supports_fp32;
    int supports_fp16_tc;
    int supports_bf16;
    int supports_fp4;
    char gpu_name[128];
} MuskCudaCaps;

typedef struct MuskCudaCtx MuskCudaCtx;

MuskCudaCtx* musk_cuda_create(int device_id, MuskCudaCaps* out_caps, char* err_buf, size_t err_cap);
void musk_cuda_destroy(MuskCudaCtx* ctx);
const MuskCudaCaps* musk_cuda_caps(const MuskCudaCtx* ctx);

/* Real GPU GEMM parity check via cuBLAS (C[M,N] = A[M,K] @ B[N,K]^T) */
MuskStatus musk_cuda_gemm_nt(MuskCudaCtx* ctx, const float* A_h, const float* B_h, float* C_h,
                             size_t M, size_t K, size_t N, double* out_init_ms, double* out_exec_ms);

/* Warmed steady-state GPU-resident GEMM benchmark + separate H2D / compute / D2H timings */
MuskStatus musk_cuda_bench_gemm_nt(MuskCudaCtx* ctx, const float* A_h, const float* B_h, float* C_h,
                                   size_t M, size_t K, size_t N, int reps,
                                   double* out_h2d_ms, double* out_exec_ms, double* out_d2h_ms);

/* Real GPU-resident NVRTC kernels: RMSNorm + SwiGLU + AdamW + End-to-end Seq Block parity */
MuskStatus musk_cuda_selftest_kernels(MuskCudaCtx* ctx, float* out_max_err,
                                      double* out_compile_ms, double* out_exec_ms,
                                      char* err_buf, size_t err_cap);

/* GPU-resident forward + loss + AdamW step benchmark for Xavier Musk Seq weights */
MuskStatus musk_cuda_bench_seq_forward(MuskCudaCtx* ctx, const MuskSeqWeights* w,
                                       const int32_t* tokens, size_t B, size_t T,
                                       float* out_logits_sample0,
                                       double* out_h2d_ms, double* out_compute_ms,
                                       double* out_d2h_ms, char* err_buf, size_t err_cap);

/* Full GPU-resident ConceptNet training via cuBLAS + NVRTC kernels (zero per-step H2D/D2H) */
MuskStatus musk_cuda_cnet_train_cls(MuskCudaCtx* ctx, MuskConceptNet* net,
                                    const float* x_h, const int64_t* y_h,
                                    size_t n, int steps, float lr, float wd,
                                    double* out_h2d_ms, double* out_train_ms,
                                    double* out_d2h_ms, char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* MUSK_CUDA_H */
