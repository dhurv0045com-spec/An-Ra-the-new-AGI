/* Xavier 15 — Standalone inference-only runtime (zero trainer/CUDA linked). */
#include "x15_infer.h"

#include <stdlib.h>
#include <string.h>

X15Status x15_infer_load(X15InferEngine* eng, const char* path, X15Backend bk) {
    if (!eng || !path) return X15_ERR_NULL;
    memset(eng, 0, sizeof(*eng));
    X15Status st = x15_load_x15m_weights_only(&eng->w, path);
    if (st != X15_OK) return st;
    st = x15_arena_init(&eng->arena, x15_infer_arena_bytes(&eng->w.cfg, eng->w.cfg.max_seq));
    if (st != X15_OK) { x15_weights_free(&eng->w); return st; }
    eng->backend = bk;
    return X15_OK;
}

void x15_infer_free(X15InferEngine* eng) {
    if (!eng) return;
    x15_weights_free(&eng->w);
    x15_arena_free(&eng->arena);
    memset(eng, 0, sizeof(*eng));
}

X15Status x15_infer_score_bytes(
    X15InferEngine* eng,
    const uint8_t* prompt, size_t prompt_len,
    const uint8_t* cand, size_t cand_len,
    size_t max_k, int ablation_mode, int verify_backtrack,
    float* out_score, float* out_conf, size_t* out_steps_exec, float* out_exp_steps
) {
    if (!eng || !prompt || !cand || !out_score) return X15_ERR_NULL;
    x15_arena_reset(&eng->arena);
    int32_t* p = x15_arena_alloc_i32(&eng->arena, prompt_len > 0 ? prompt_len : 1);
    int32_t* c = x15_arena_alloc_i32(&eng->arena, cand_len > 0 ? cand_len : 1);
    if (!p || !c) return X15_ERR_OOM;
    for (size_t i = 0; i < prompt_len; ++i) p[i] = (int32_t)prompt[i];
    for (size_t i = 0; i < cand_len; ++i) c[i] = (int32_t)cand[i];

    size_t k_use = (max_k == 0) ? eng->w.cfg.max_thought_steps : max_k;
    if (verify_backtrack && eng->w.cfg.max_thought_steps > 1) {
        /* Draft K=1 -> inspect calibrated confidence -> backtrack to full K if uncertain */
        float sc1 = 0.0f, cf1 = 0.0f, ek1 = 0.0f;
        size_t st1 = 0;
        X15Status st = x15_score_candidate(&eng->w, p, prompt_len, c, cand_len, 1, ablation_mode,
                                           eng->backend, &eng->arena, &sc1, &cf1, &st1, &ek1);
        if (st != X15_OK) return st;
        if (cf1 >= 0.85f) {
            *out_score = sc1;
            if (out_conf) *out_conf = cf1;
            if (out_steps_exec) *out_steps_exec = st1;
            if (out_exp_steps) *out_exp_steps = ek1;
            return X15_OK;
        }
        k_use = eng->w.cfg.max_thought_steps;
    }
    return x15_score_candidate(&eng->w, p, prompt_len, c, cand_len, k_use, ablation_mode,
                               eng->backend, &eng->arena, out_score, out_conf, out_steps_exec, out_exp_steps);
}

X15Status x15_infer_generate_greedy(
    X15InferEngine* eng,
    const uint8_t* prompt, size_t prompt_len,
    size_t n_tokens, size_t max_k, int ablation_mode,
    uint8_t* out_bytes, size_t* out_len
) {
    if (!eng || !prompt || !out_bytes || !out_len) return X15_ERR_NULL;
    size_t max_seq = eng->w.cfg.max_seq;
    size_t cur = (prompt_len > max_seq - 1) ? (max_seq - 1) : prompt_len;
    int32_t* buf = (int32_t*)malloc(max_seq * sizeof(int32_t));
    if (!buf) return X15_ERR_OOM;
    for (size_t i = 0; i < cur; ++i) buf[i] = (int32_t)prompt[prompt_len - cur + i];

    size_t gen = 0;
    size_t V = eng->w.cfg.vocab_size;
    for (size_t step = 0; step < n_tokens && cur < max_seq; ++step) {
        x15_arena_reset(&eng->arena);
        X15InferOut io;
        X15Status st = x15_forward_infer(&eng->w, buf, cur, max_k, ablation_mode, eng->backend, &eng->arena, &io);
        if (st != X15_OK) { free(buf); return st; }
        const float* lg = io.logits + (cur - 1) * V;
        int best = 0;
        for (size_t j = 1; j < V && j < 256; ++j) if (lg[j] > lg[best]) best = (int)j;
        buf[cur++] = best;
        out_bytes[gen++] = (uint8_t)best;
    }
    free(buf);
    *out_len = gen;
    return X15_OK;
}
