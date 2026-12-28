#ifndef X16C_INFER_H
#define X16C_INFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define X16C_API __declspec(dllexport)
#else
#define X16C_API __attribute__((visibility("default")))
#endif

typedef struct X16CModel X16CModel;

X16C_API X16CModel* x16c_load(const char* path, char* err_buf, size_t err_cap);
X16C_API void x16c_free(X16CModel* m);
X16C_API int32_t x16c_forward(
    const X16CModel* m,
    const int32_t* tokens,
    int32_t seq_len,
    int32_t max_k,
    int32_t ablation_mode,
    float* out_logits,
    float* out_conf,
    float* out_exp_steps
);
X16C_API int32_t x16c_vocab_size(const X16CModel* m);
X16C_API int32_t x16c_d_model(const X16CModel* m);
X16C_API uint64_t x16c_param_count(const X16CModel* m);

#endif
