/* Xavier 15 — Dynamic pure C17 CUDA / cuBLAS / NVRTC GPU backend (zero nvcc required). */
#ifndef X15_CUDA_H
#define X15_CUDA_H

#include "x15_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct X15CudaCaps {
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
} X15CudaCaps;

typedef struct X15CudaCtx X15CudaCtx;

X15CudaCtx* x15_cuda_create(int device_id, X15CudaCaps* out_caps, char* err_buf, size_t err_cap);
void x15_cuda_destroy(X15CudaCtx* ctx);
const X15CudaCaps* x15_cuda_caps(const X15CudaCtx* ctx);

X15Status x15_cuda_selftest_kernels(X15CudaCtx* ctx, float* out_max_err,
                                    double* out_compile_ms, double* out_exec_ms,
                                    char* err_buf, size_t err_cap);

X15Status x15_cuda_bench_gemm_nt(X15CudaCtx* ctx, const float* A_h, const float* B_h, float* C_h,
                                 size_t M, size_t K, size_t N, int reps,
                                 double* out_h2d_ms, double* out_exec_ms, double* out_d2h_ms);

#ifdef __cplusplus
}
#endif

#endif /* X15_CUDA_H */
