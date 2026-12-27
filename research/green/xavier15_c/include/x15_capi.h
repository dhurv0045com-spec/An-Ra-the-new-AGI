/* Xavier 15 — Minimal C-ABI shared library interface (`xavier15.dll` / `libxavier15.so`). */
#ifndef X15_CAPI_H
#define X15_CAPI_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define X15_API __declspec(dllexport)
#else
#define X15_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

X15_API const char* x15_api_backend_name(int backend);
X15_API int x15_api_cuda_caps(int* out_sm_major, int* out_sm_minor,
                              int* out_fp16_tc, int* out_bf16, int* out_fp4,
                              unsigned long long* out_vram_total, unsigned long long* out_vram_free);

X15_API void* x15_api_create_compact(unsigned long long seed);
X15_API void* x15_api_create(int vocab, int d_model, int n_heads, int window,
                             int n_kv_heads, int d_kv, int n_experts, int d_ff,
                             int conv_groups, int max_k, int max_seq,
                             unsigned long long seed);
X15_API void* x15_api_load_x15m(const char* path);
X15_API int x15_api_save_x15m(void* h, const char* path);
X15_API void x15_api_destroy(void* h);

X15_API int x15_api_param_count(void* h);
X15_API int x15_api_max_k(void* h);
X15_API unsigned long long x15_api_weight_hash(void* h);
X15_API int x15_api_export_params(void* h, float* out_buf, int buf_len);
X15_API int x15_api_import_params(void* h, const float* in_buf, int buf_len);

X15_API int x15_api_forward_logits(
    void* h, const int* tokens, int T, int max_k, int ablation_mode, int backend,
    float* out_logits, float* out_conf, int* out_steps_exec, float* out_exp_steps
);

X15_API float x15_api_score_candidate(
    void* h,
    const unsigned char* prompt_bytes, int prompt_len,
    const unsigned char* cand_bytes, int cand_len,
    int max_k, int ablation_mode, int backend,
    float* out_conf, int* out_steps_exec, float* out_exp_steps
);

X15_API double x15_api_bench_forward_ms(void* h, int T, int reps, int backend);

#ifdef __cplusplus
}
#endif

#endif /* X15_CAPI_H */
