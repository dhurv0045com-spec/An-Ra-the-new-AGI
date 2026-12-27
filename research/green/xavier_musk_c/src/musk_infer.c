/* Xavier Musk — Standalone inference-only engine implementation (C17). */
#include "musk_infer.h"

#include <string.h>

MuskStatus musk_infer_load(MuskInferEngine* eng, const char* ckpt_path, MuskBackend bk) {
    if (!eng || !ckpt_path) return MUSK_ERR_NULL;
    memset(eng, 0, sizeof(*eng));
    MuskStatus st = musk_seq_load_xmsk_weights_only(&eng->w, ckpt_path);
    if (st == MUSK_ERR_MAGIC) {
        int64_t dummy = 0;
        st = musk_seq_load_x12s(&eng->w, &dummy, ckpt_path);
    }
    if (st != MUSK_OK) return st;
    size_t arena_bytes = musk_seq_infer_arena_bytes(&eng->w.cfg, eng->w.cfg.max_seq);
    st = musk_arena_init(&eng->arena, arena_bytes);
    if (st != MUSK_OK) {
        musk_seq_weights_free(&eng->w);
        return st;
    }
    eng->backend = bk;
    eng->initialized = 1;
    return MUSK_OK;
}

void musk_infer_free(MuskInferEngine* eng) {
    if (!eng) return;
    musk_seq_weights_free(&eng->w);
    musk_arena_free(&eng->arena);
    memset(eng, 0, sizeof(*eng));
}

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
) {
    if (!eng || !eng->initialized || !prompt || !cand || !out_score) return MUSK_ERR_NULL;
    if (prompt_len == 0 || cand_len == 0) return MUSK_ERR_BOUNDS;
    musk_arena_reset(&eng->arena);
    int32_t* p_ids = musk_arena_alloc_i32(&eng->arena, prompt_len);
    int32_t* c_ids = musk_arena_alloc_i32(&eng->arena, cand_len);
    if (!p_ids || !c_ids) return MUSK_ERR_OOM;
    for (size_t i = 0; i < prompt_len; ++i) p_ids[i] = (int32_t)prompt[i];
    for (size_t i = 0; i < cand_len; ++i) c_ids[i] = (int32_t)cand[i];
    return musk_seq_score_candidate(
        &eng->w, p_ids, prompt_len, c_ids, cand_len,
        max_k, early_exit_thresh, ablation_mode, eng->backend,
        &eng->arena, out_score, out_steps_exec, out_exp_steps
    );
}

MuskStatus musk_infer_generate_greedy(
    MuskInferEngine* eng,
    const uint8_t* prompt, size_t prompt_len,
    size_t max_new_tokens,
    size_t max_k,
    float early_exit_thresh,
    int ablation_mode,
    uint8_t* out_tokens,
    size_t* out_len
) {
    if (!eng || !eng->initialized || !prompt || !out_tokens || !out_len) return MUSK_ERR_NULL;
    if (prompt_len == 0 || max_new_tokens == 0) return MUSK_ERR_BOUNDS;
    size_t generated = 0;
    size_t max_seq = eng->w.cfg.max_seq;
    size_t V = eng->w.cfg.vocab_size;

    musk_arena_reset(&eng->arena);
    int32_t* seq = musk_arena_alloc_i32(&eng->arena, max_seq);
    if (!seq) return MUSK_ERR_OOM;
    size_t p_start = (prompt_len >= max_seq) ? (prompt_len - (max_seq - 1)) : 0;
    size_t cur_len = prompt_len - p_start;
    for (size_t i = 0; i < cur_len; ++i) seq[i] = (int32_t)prompt[p_start + i];
    size_t base_mark = musk_arena_mark(&eng->arena);

    for (size_t g = 0; g < max_new_tokens && cur_len < max_seq; ++g) {
        musk_arena_rewind(&eng->arena, base_mark);
        MuskSeqInferOut io;
        MuskStatus st = musk_seq_forward_infer(
            &eng->w, seq, cur_len, max_k, early_exit_thresh,
            ablation_mode, eng->backend, &eng->arena, &io
        );
        if (st != MUSK_OK) return st;
        const float* lg = io.logits + (cur_len - 1) * V;
        size_t best_id = 0;
        float best_v = lg[0];
        for (size_t j = 1; j < V && j < 256; ++j) {
            if (lg[j] > best_v) { best_v = lg[j]; best_id = j; }
        }
        out_tokens[generated++] = (uint8_t)best_id;
        seq[cur_len++] = (int32_t)best_id;
    }
    *out_len = generated;
    return MUSK_OK;
}
