/* Xavier 15 — Unified flat-contiguous sequence architecture & X15M v1 resumable checkpoint format.
 *
 * Unifies:
 *   - Briareus strictly left-padded causal multi-scale Conv1d stem (k=3, k=5)
 *   - O(T) Windowed Causal RoPE Attention + Q/K RMSNorm (AVX2+FMA vectorized)
 *   - Multi-Head Fast Delta-KV associative state (algebraic write/forget/query)
 *   - Centroid-Routed SwiGLU MoE (uP-safe non-zero init)
 *   - Per-Position Causal PonderNet Halting (prefix_mix: zero future-token leakage!)
 *   - Calibrated Confidence / Verifier Energy Head
 *
 * Parameter layout matches `research/green/xavier15.py:Xavier15Torch` BIT-FOR-BIT!
 */
#ifndef X15_MODEL_H
#define X15_MODEL_H

#include "x15_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct X15Config {
    uint32_t vocab_size;        /* 260 */
    uint32_t d_model;           /* 64 (compact) or 512 (20M) */
    uint32_t n_heads;           /* 4 or 8 */
    uint32_t window;            /* 32 or 64 (O(T) local causal window) */
    uint32_t n_kv_heads;        /* 4 or 8 (multi-head Delta-KV) */
    uint32_t d_kv;              /* 8 or 16 (per-head Delta-KV dim) */
    uint32_t n_experts;         /* 4 or 6 (centroid-routed SwiGLU MoE) */
    uint32_t d_ff;              /* 64 or 384 (per-expert hidden dim) */
    uint32_t conv_groups;       /* d_model / 8 */
    uint32_t max_thought_steps; /* 3 or 4 */
    uint32_t max_seq;           /* 320 or 512 */
    float eps;                  /* 1e-5 */
} X15Config;

typedef struct X15Span {
    size_t offset;
    size_t size;
} X15Span;

typedef struct X15BlockLayout {
    X15Span norm1;      /* [D] */
    X15Span q_norm;     /* [hd] */
    X15Span k_norm;     /* [hd] */
    X15Span wq;         /* [D, D] */
    X15Span wk;         /* [D, D] */
    X15Span wv;         /* [D, D] */
    X15Span wo;         /* [D, D] */
    /* Multi-head Delta-KV: total_kv = n_kv_heads * d_kv */
    X15Span mk_q;       /* [total_kv, D] */
    X15Span mk_k;       /* [total_kv, D] */
    X15Span mk_v;       /* [total_kv, D] */
    X15Span mk_g;       /* [2 * n_kv_heads, D] */
    X15Span mk_o;       /* [D, total_kv] */
    /* Centroid-routed SwiGLU MoE */
    X15Span norm2;      /* [D] */
    X15Span centroids;  /* [E, D] */
    X15Span w_gate;     /* [E, F, D] */
    X15Span w_up;       /* [E, F, D] */
    X15Span w_down;     /* [E, D, F] */
} X15BlockLayout;

typedef struct X15Layout {
    X15Span byte_emb;   /* [V, D] */
    X15Span conv3_w;    /* [D, 3, D/G] */
    X15Span conv3_b;    /* [D] */
    X15Span conv5_w;    /* [D, 5, D/G] */
    X15Span conv5_b;    /* [D] */
    X15BlockLayout stem;
    X15BlockLayout thought;
    X15Span step_emb;   /* [max_k, D] */
    X15Span halt_w;     /* [D] */
    X15Span halt_b;     /* [1] */
    X15Span final_norm; /* [D] */
    X15Span conf_w;     /* [D] */
    X15Span conf_b;     /* [1] */
    X15Span lm_head_w;  /* [V, D] */
    X15Span lm_head_b;  /* [V] */
    size_t total_params;
} X15Layout;

typedef struct X15Weights {
    X15Config cfg;
    X15Layout layout;
    float* params;      /* flat contiguous 64-byte aligned buffer */
    float* rope_cos;    /* [max_seq, hd/2] */
    float* rope_sin;    /* [max_seq, hd/2] */
} X15Weights;

typedef struct X15Model {
    X15Weights w;
    float* m_opt;       /* AdamW first moment */
    float* v_opt;       /* AdamW second moment */
    int64_t opt_step;
    int64_t total_steps;
    uint64_t data_cursor;
    X15Rng rng;
} X15Model;

typedef struct X15InferOut {
    float* logits;      /* [T, V] allocated in caller arena */
    float* conf;        /* [T] sigmoid confidence [0,1] */
    size_t T;
    size_t steps_exec;
    float exp_steps;    /* mean expected thought steps across positions */
} X15InferOut;

X15Config x15_compact_cfg(void);
X15Status x15_validate_cfg(const X15Config* c);
X15Layout x15_build_layout(const X15Config* c);

X15Status x15_weights_init(X15Weights* w, const X15Config* c, uint64_t seed);
void x15_weights_free(X15Weights* w);
uint64_t x15_weights_hash(const X15Weights* w);

X15Status x15_model_init(X15Model* m, const X15Config* c, uint64_t seed);
void x15_model_free(X15Model* m);

size_t x15_infer_arena_bytes(const X15Config* c, size_t max_T);
size_t x15_train_arena_bytes(const X15Config* c, size_t max_T);

/* ablation_mode: 0=clean, 1=mute Delta-KV, 2=norm-preserving channel-roll sham */
X15Status x15_forward_infer(
    const X15Weights* w,
    const int32_t* tokens,
    size_t T,
    size_t max_k,
    int ablation_mode,
    X15Backend bk,
    X15Arena* arena,
    X15InferOut* out
);

X15Status x15_score_candidate(
    const X15Weights* w,
    const int32_t* prompt_ids, size_t prompt_len,
    const int32_t* cand_ids, size_t cand_len,
    size_t max_k,
    int ablation_mode,
    X15Backend bk,
    X15Arena* arena,
    float* out_score,
    float* out_conf,
    size_t* out_steps_exec,
    float* out_exp_steps
);

/* Exact analytic BPTT matching forward objectives (CE + KL halting + confidence calibration) */
X15Status x15_lm_loss_and_grad(
    const X15Weights* w,
    const int32_t* tokens,
    size_t T,
    size_t loss_start,
    size_t max_k,
    int ablation_mode,
    float kl_weight,
    float conf_weight,
    float loss_scale,
    X15Backend bk,
    X15Arena* arena,
    float* grad_accum,
    float* out_loss,
    float* out_exp_steps,
    X15Profile* prof
);

/* X15M v1 resumable checkpoint format with FNV-1a64 integrity checksum */
X15Status x15_save_x15m(const X15Model* m, const char* path);
X15Status x15_load_x15m(X15Model* m, const char* path);
X15Status x15_load_x15m_weights_only(X15Weights* w, const char* path);

#ifdef __cplusplus
}
#endif

#endif /* X15_MODEL_H */
