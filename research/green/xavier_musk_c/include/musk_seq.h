/* Xavier Musk — Flat contiguous byte-level sequence transformer (X12S + XMSK v1). */
#ifndef MUSK_SEQ_H
#define MUSK_SEQ_H

#include "musk_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MuskSeqConfig {
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t d_kv;
    uint32_t d_ff;
    uint32_t max_thought_steps;
    uint32_t max_seq;
    float eps;
} MuskSeqConfig;

typedef struct MuskSpan {
    size_t offset;
    size_t size;
} MuskSpan;

typedef struct MuskBlockLayout {
    MuskSpan norm1, wq, wk, wv, wo;
    MuskSpan mk_q, mk_k, mk_v, mk_g, mk_o;
    MuskSpan norm2, w_gate, w_up, w_down;
} MuskBlockLayout;

typedef struct MuskSeqLayout {
    MuskSpan byte_emb;
    MuskBlockLayout stem;
    MuskBlockLayout thought;
    MuskSpan step_emb;
    MuskSpan halt_w, halt_b;
    MuskSpan final_norm;
    MuskSpan lm_head_w, lm_head_b;
    size_t total_params;
} MuskSeqLayout;

MuskSeqConfig musk_seq_default_cfg(void);
MuskStatus musk_seq_validate_cfg(const MuskSeqConfig* cfg);
MuskSeqLayout musk_seq_build_layout(const MuskSeqConfig* cfg);

/* Lean inference-only forward (allocates strictly from caller's MuskArena; ZERO backward!) */
typedef struct MuskSeqInferOut {
    float* logits;          /* [T, V] inside arena */
    size_t T;
    size_t steps_exec;
    float exp_steps;
} MuskSeqInferOut;

/* Forward-only shared weights handle (used by both infer engine and full model) */
typedef struct MuskSeqWeights {
    MuskSeqConfig cfg;
    MuskSeqLayout layout;
    float* params;
    float* rope_cos;
    float* rope_sin;
} MuskSeqWeights;

MuskStatus musk_seq_weights_init(MuskSeqWeights* w, const MuskSeqConfig* cfg, uint64_t seed);
void musk_seq_weights_free(MuskSeqWeights* w);
uint64_t musk_seq_weights_hash(const MuskSeqWeights* w);
size_t musk_seq_infer_arena_bytes(const MuskSeqConfig* cfg, size_t max_T);
MuskStatus musk_seq_forward_infer(
    const MuskSeqWeights* w,
    const int32_t* tokens,
    size_t T,
    size_t max_k,
    float early_exit_thresh,
    int ablation_mode,
    MuskBackend bk,
    MuskArena* arena,
    MuskSeqInferOut* out
);
MuskStatus musk_seq_score_candidate(
    const MuskSeqWeights* w,
    const int32_t* prompt_ids, size_t prompt_len,
    const int32_t* cand_ids, size_t cand_len,
    size_t max_k,
    float early_exit_thresh,
    int ablation_mode,
    MuskBackend bk,
    MuskArena* arena,
    float* out_score,
    size_t* out_steps_exec,
    float* out_exp_steps
);

/* Full trainable model (weights + AdamW moments + RNG + data cursor) */
typedef struct MuskSeqModel {
    MuskSeqWeights w;
    float* m_opt;
    float* v_opt;
    int64_t opt_step;
    uint64_t data_cursor;
    MuskRng rng;
} MuskSeqModel;

MuskStatus musk_seq_model_init(MuskSeqModel* m, const MuskSeqConfig* cfg, uint64_t seed);
void musk_seq_model_free(MuskSeqModel* m);
size_t musk_seq_train_arena_bytes(const MuskSeqConfig* cfg, size_t max_T);

/* Zero-heap-allocation forward+backward on one sequence using caller's MuskArena */
MuskStatus musk_seq_lm_loss_and_grad(
    const MuskSeqWeights* w,
    const int32_t* tokens,
    size_t T,
    size_t loss_start,      /* compute CE on target tokens[loss_start..T-1] */
    size_t max_k,
    float early_exit_thresh,
    int ablation_mode,
    float kl_weight,
    float loss_scale,
    MuskBackend bk,
    MuskArena* arena,
    float* grad_accum,      /* [total_params], added into */
    float* out_loss,
    float* out_exp_steps,
    MuskProfile* prof
);

/* Explicit versioned binary persistence */
MuskStatus musk_seq_save_x12s(const MuskSeqWeights* w, int64_t opt_step, const char* path);
MuskStatus musk_seq_load_x12s(MuskSeqWeights* w, int64_t* out_opt_step, const char* path);

/* XMSK v1 faithful resumable checkpoint (params + AdamW m/v + opt_step + data_cursor + RNG + FNV-1a64) */
MuskStatus musk_seq_save_xmsk(const MuskSeqModel* m, const char* path);
MuskStatus musk_seq_load_xmsk(MuskSeqModel* m, const char* path);
MuskStatus musk_seq_load_xmsk_weights_only(MuskSeqWeights* w, const char* path);

#ifdef __cplusplus
}
#endif

#endif /* MUSK_SEQ_H */
