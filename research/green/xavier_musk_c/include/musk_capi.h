/* Xavier Musk — Minimal C-ABI shared library interface (`xavier_musk.dll` / `.so`). */
#ifndef MUSK_CAPI_H
#define MUSK_CAPI_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define MUSK_API __declspec(dllexport)
#else
#define MUSK_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

MUSK_API const char* musk_api_backend_name(int backend);
MUSK_API int musk_api_cuda_available(void);
MUSK_API int musk_api_cuda_caps(int* out_sm_major, int* out_sm_minor,
                                int* out_fp16_tc, int* out_bf16, int* out_fp4,
                                unsigned long long* out_vram_total, unsigned long long* out_vram_free);

/* Sequence model handle */
MUSK_API void* musk_api_seq_create(int d_model, int n_heads, int d_kv, int d_ff,
                                   int max_k, int max_seq, unsigned long long seed);
MUSK_API void* musk_api_seq_load_x12s(const char* path);
MUSK_API void* musk_api_seq_load_xmsk(const char* path);
MUSK_API int musk_api_seq_save_x12s(void* h, const char* path);
MUSK_API int musk_api_seq_save_xmsk(void* h, const char* path);
MUSK_API void musk_api_seq_destroy(void* h);
MUSK_API int musk_api_seq_param_count(void* h);
MUSK_API unsigned long long musk_api_seq_weight_hash(void* h);
MUSK_API int musk_api_seq_max_k(void* h);
MUSK_API float musk_api_seq_score_candidate(
    void* h,
    const unsigned char* prompt_bytes, int prompt_len,
    const unsigned char* cand_bytes, int cand_len,
    int max_k, float early_exit_thresh, int ablation_mode, int backend,
    int* out_steps_exec, float* out_exp_steps
);

/* ConceptNet handle (matches Xavier 12 numeric 16->96->48->2 + skip) */
MUSK_API void* musk_api_cnet_create(int in_dim, int h1, int h2, int out_dim, int use_skip, unsigned long long seed);
MUSK_API void musk_api_cnet_destroy(void* h);
MUSK_API int musk_api_cnet_param_count(void* h);
MUSK_API int musk_api_cnet_forward(void* h, const float* x, int n, float* out, int backend);
MUSK_API int musk_api_cnet_train_cls(void* h, const float* x, const long long* y, int n,
                                     int steps, float lr, float wd, int backend);
MUSK_API int musk_api_cuda_cnet_train_cls(void* h, const float* x, const long long* y, int n,
                                          int steps, float lr, float wd,
                                          double* out_h2d_ms, double* out_train_ms, double* out_d2h_ms);

#ifdef __cplusplus
}
#endif

#endif /* MUSK_CAPI_H */
