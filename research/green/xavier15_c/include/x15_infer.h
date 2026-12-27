/* Xavier 15 — Standalone inference-only engine (zero trainer / optimizer / CUDA linked). */
#ifndef X15_INFER_H
#define X15_INFER_H

#include "x15_model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct X15InferEngine {
    X15Weights w;
    X15Arena arena;
    X15Backend backend;
} X15InferEngine;

X15Status x15_infer_load(X15InferEngine* eng, const char* path, X15Backend bk);
void x15_infer_free(X15InferEngine* eng);

X15Status x15_infer_score_bytes(
    X15InferEngine* eng,
    const uint8_t* prompt, size_t prompt_len,
    const uint8_t* cand, size_t cand_len,
    size_t max_k, int ablation_mode, int verify_backtrack,
    float* out_score, float* out_conf, size_t* out_steps_exec, float* out_exp_steps
);

X15Status x15_infer_generate_greedy(
    X15InferEngine* eng,
    const uint8_t* prompt, size_t prompt_len,
    size_t n_tokens, size_t max_k, int ablation_mode,
    uint8_t* out_bytes, size_t* out_len
);

#ifdef __cplusplus
}
#endif

#endif /* X15_INFER_H */
