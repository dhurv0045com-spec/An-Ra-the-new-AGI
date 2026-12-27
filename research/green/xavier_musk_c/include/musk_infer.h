/* Xavier Musk — Standalone inference-only engine (ZERO trainer/optimizer/backward!). */
#ifndef MUSK_INFER_H
#define MUSK_INFER_H

#include "musk_seq.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MuskInferEngine {
    MuskSeqWeights w;
    MuskArena arena;
    MuskBackend backend;
    int initialized;
} MuskInferEngine;

MuskStatus musk_infer_load(MuskInferEngine* eng, const char* ckpt_path, MuskBackend bk);
void musk_infer_free(MuskInferEngine* eng);
MuskStatus musk_infer_score_bytes(
    MuskInferEngine* eng,
    const uint8_t* prompt, size_t prompt_len,
    const uint8_t* cand, size_t cand_len,
    size_t max_k,
    float early_exit_thresh,
    int ablation_mode,
    float* out_score,
    size_t* out_steps_exec,
    float* out_exp_steps
);
MuskStatus musk_infer_generate_greedy(
    MuskInferEngine* eng,
    const uint8_t* prompt, size_t prompt_len,
    size_t max_new_tokens,
    size_t max_k,
    float early_exit_thresh,
    int ablation_mode,
    uint8_t* out_tokens,
    size_t* out_len
);

#ifdef __cplusplus
}
#endif

#endif /* MUSK_INFER_H */
