#ifndef HYPERION_X17_H
#define HYPERION_X17_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(X17_STATIC)
#  define X17_API
#elif defined(_WIN32)
#  if defined(X17_BUILDING_DLL)
#    define X17_API __declspec(dllexport)
#  else
#    define X17_API __declspec(dllimport)
#  endif
#else
#  define X17_API __attribute__((visibility("default")))
#endif

#define X17_MAGIC_STR      "X17H"
#define X17_FORMAT_VERSION 2u
#define X17_VOI_DIM        5

/* Feature and execution flags stored in x17_config_t.flags */
#define X17_FLAG_USE_REL_GATE       (1u << 0)  /* Causal bilinear relational gate in global block */
#define X17_FLAG_USE_TRUST_RESET    (1u << 1)  /* Surprise-gated trust reset in Delta-State */
#define X17_FLAG_USE_MEMORY         (1u << 2)  /* Enable Chunk/Delta-State memory */
#define X17_FLAG_USE_MOE            (1u << 3)  /* Sparse Top-K centroid SwiGLU MoE */
#define X17_FLAG_FIXED_DEPTH        (1u << 4)  /* Uniform 1/K thought weighting (uniform_mix) */
#define X17_FLAG_USE_VERIFIER_STOP  (1u << 5)  /* Verifier energy modulates halting logit */
#define X17_FLAG_USE_WORLD_MODEL    (1u << 6)  /* Latent next-observation prediction head */
#define X17_FLAG_TOKEN_ADAPTIVE     (1u << 7)  /* Per-token adaptive halting (token_adaptive) */
#define X17_FLAG_TRUE_EARLY_EXIT    (1u << 8)  /* Hard early exit (true_early_exit) */
#define X17_FLAG_USE_FILM           (1u << 9)  /* FiLM modulation from (step, hyp_prev) */
#define X17_FLAG_REASONER_ATTN      (1u << 10) /* Causal GQA/MHA attention inside reasoner */
#define X17_FLAG_PERSIST_BELIEF     (1u << 11) /* Persist Multi-Hypothesis (H, log_w) across tokens */
#define X17_FLAG_USE_CONV_STEM      (1u << 12) /* Causal grouped Conv1d stem (k=3, 5) */
#define X17_FLAG_USE_INDUCTION_BIAS (1u << 13) /* Causal induction-head bias on heads < 2 */
#define X17_FLAG_USE_MULTI_HYP      (1u << 14) /* Multi-hypothesis conflict recruit + cosine merge */
#define X17_FLAG_FINAL_STEP         (1u << 15) /* depth_mode == "final_step" */
#define X17_FLAG_DENSE_SHARED_MOE   (1u << 16) /* moe_dispatch_mode == "dense_shared" */
#define X17_FLAG_SOFT_ALL_MOE       (1u << 17) /* moe_dispatch_mode == "soft_all" */

typedef enum {
    X17_OK          = 0,
    X17_ERR_IO      = -1,
    X17_ERR_MAGIC   = -2,
    X17_ERR_VERSION = -3,
    X17_ERR_CRC     = -4,
    X17_ERR_DIM     = -5,
    X17_ERR_OOM     = -6,
    X17_ERR_ARG     = -7
} x17_status_t;

typedef struct {
    int32_t vocab_size;        /* V */
    int32_t d_model;           /* D (even, divisible by n_heads and conv_groups) */
    int32_t n_heads;           /* H_q (query heads; head_dim = D / n_heads must be even) */
    int32_t n_attn_kv_heads;   /* H_akv (GQA KV heads; == n_heads for MHA) */
    int32_t window;            /* Local attention causal rolling window */
    int32_t n_kv_heads;        /* Hkv (Delta-State heads) */
    int32_t d_kv;              /* K (Delta-State matrix dim: S[Hkv, K, K]) */
    int32_t n_experts;         /* E (MoE expert count) */
    int32_t top_k;             /* Active experts per token (e.g. 2) */
    int32_t d_ff;              /* MoE expert SwiGLU hidden dim */
    int32_t d_ff_block;        /* Local/Global block SwiGLU hidden dim */
    int32_t conv_groups;       /* Grouped causal Conv1d groups */
    int32_t rel_rank;          /* Bilinear relational gate rank */
    int32_t n_hypotheses;      /* M (Multi-Hypothesis Belief Bank slot count) */
    int32_t d_hyp;             /* Hypothesis slot embedding dimension */
    int32_t max_thought_steps; /* Default K_max thought budget */
    int32_t max_seq;           /* Max sequence length for KV cache & RoPE table */
    uint32_t flags;            /* Bitmask of X17_FLAG_* */
    float eps;                 /* RMSNorm epsilon */
    float rope_theta;          /* RoPE base theta (e.g. 10000.0) */
    float rare_expert_floor;   /* Rare expert routing floor */
    float moe_grad_eps;        /* Dense floor blend (0.0 for pure sparse top-K) */
    float halt_threshold;      /* Hard early-exit cumulative halt threshold in (0, 1] */
} x17_config_t;

#pragma pack(push, 1)
typedef struct {
    char magic[4];            /* "X17H" */
    uint32_t version;         /* X17_FORMAT_VERSION (1) */
    uint32_t header_size;     /* sizeof(x17_header_t) == 136 */
    uint32_t reserved0;       /* 0 */
    x17_config_t cfg;         /* 92 bytes */
    uint32_t reserved1;       /* 0 */
    uint64_t n_params;        /* Total float32 parameters */
    uint32_t payload_crc32;   /* IEEE 802.3 CRC-32 over float32 payload */
    uint32_t header_crc32;    /* IEEE 802.3 CRC-32 over header bytes [0..124) */
    uint64_t total_fnv1a64;   /* FNV-1a64 over header bytes [0..128) + payload */
} x17_header_t;
#pragma pack(pop)

typedef struct {
    int32_t has_avx2;
    int32_t out_dim;
    int32_t in_dim;
    int32_t iters;
    double scalar_ms;
    double avx2_ms;
    double speedup;
    double scalar_gflops;
    double avx2_gflops;
    float max_abs_diff;
} x17_gemv_bench_t;

typedef struct X17Model X17Model;
typedef struct x17_state_s x17_state_t;

/* Error reporting & model inspection */
X17_API const char* x17_strerror(x17_status_t status);
X17_API int32_t x17_has_avx2(void);
X17_API uint64_t x17_expected_param_count(const x17_config_t* cfg);

/* Model lifecycle */
X17_API x17_status_t x17_load_file(
    const char* path,
    X17Model** out_model,
    char* err_buf,
    size_t err_cap
);
X17_API void x17_free(X17Model* m);
X17_API x17_status_t x17_get_config(const X17Model* m, x17_config_t* out_cfg);
X17_API uint64_t x17_param_count(const X17Model* m);

/* Explicit O(1) streaming state + pre-allocated scratch arena */
X17_API x17_status_t x17_state_create(const X17Model* m, x17_state_t** out_state);
X17_API x17_status_t x17_state_create_ex(
    const X17Model* m,
    int32_t max_seq_cap,
    int32_t max_k_cap,
    x17_state_t** out_state
);
X17_API void x17_state_reset(x17_state_t* state);
X17_API void x17_state_free(x17_state_t* state);
X17_API void x17_state_set_force_scalar(x17_state_t* state, int32_t force_scalar);
X17_API int32_t x17_state_pos(const x17_state_t* state);
X17_API size_t x17_state_scratch_peak_bytes(const x17_state_t* state);
X17_API size_t x17_state_scratch_capacity_bytes(const x17_state_t* state);

/* State inspection (Multi-Hypothesis Belief Bank & Delta-State matrices) */
X17_API x17_status_t x17_state_get_belief(
    const x17_state_t* state,
    float* out_H,      /* [M * d_hyp], optional */
    float* out_log_w   /* [M], optional */
);
X17_API x17_status_t x17_state_get_delta_states(
    const x17_state_t* state,
    float* out_S_glob, /* [Hkv * K * K], optional */
    float* out_S_reas, /* [Hkv * K * K] for step_idx, optional */
    int32_t step_idx
);

/* Core zero-malloc inference entry points */
X17_API x17_status_t x17_forward_seq(
    const X17Model* m,
    x17_state_t* state,
    const int32_t* tokens,
    int32_t seq_len,
    int32_t max_k,
    int32_t ablation_mode,
    float* out_logits,     /* [seq_len * V], required */
    float* out_conf,       /* [seq_len], optional */
    float* out_exp_steps,  /* [seq_len], optional */
    float* out_voi_logits, /* [seq_len * 5], optional */
    float* out_obs_pred    /* [seq_len * D], optional */
);

X17_API x17_status_t x17_step_token(
    const X17Model* m,
    x17_state_t* state,
    int32_t token,
    int32_t max_k,
    int32_t ablation_mode,
    float* out_logits,     /* [V], required */
    float* out_conf,       /* [1], optional */
    float* out_exp_steps,  /* [1], optional */
    float* out_voi_logits, /* [5], optional */
    float* out_obs_pred    /* [D], optional */
);

X17_API x17_status_t x17_generate_greedy(
    const X17Model* m,
    x17_state_t* state,
    const int32_t* prompt_tokens,
    int32_t prompt_len,
    int32_t max_new_tokens,
    int32_t eos_token,
    int32_t max_k,
    int32_t ablation_mode,
    int32_t* out_tokens,
    int32_t* out_n_gen,
    float* out_mean_steps
);

/* Separated portable & SIMD math kernels */
X17_API void x17_matvec_scalar(
    float* out,
    const float* W,
    const float* x,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim
);

X17_API void x17_matvec_avx2(
    float* out,
    const float* W,
    const float* x,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim
);

X17_API void x17_matvec(
    float* out,
    const float* W,
    const float* x,
    const float* bias,
    int32_t out_dim,
    int32_t in_dim,
    int32_t force_scalar
);

X17_API void x17_rmsnorm(
    float* out,
    const float* x,
    const float* weight,
    int32_t dim,
    float eps
);

X17_API void x17_rope_compute_tables(
    float* cos_tbl,
    float* sin_tbl,
    int32_t max_seq,
    int32_t head_dim,
    float theta
);

X17_API void x17_rope(
    float* x,
    int32_t n_heads,
    int32_t head_dim,
    const float* cos_row,
    const float* sin_row
);

X17_API void x17_causal_conv(
    float* out,
    const float* x_seq,
    const float* weight,
    const float* bias,
    int32_t seq_len,
    int32_t d_model,
    int32_t kernel_size,
    int32_t groups
);

X17_API void x17_delta_step(
    float* S,
    float* out_y,
    const float* q_raw,
    const float* k_raw,
    const float* v,
    const float* g_raw,
    const float* r_raw,
    int32_t n_kv_heads,
    int32_t d_kv,
    int32_t use_trust_reset,
    float* scratch_qk
);

X17_API void x17_multi_hyp_step(
    float* H,                /* [M * d_hyp], updated in-place */
    float* log_w,            /* [M], updated in-place */
    float* out_summary,      /* [d_hyp] */
    float* out_conflict,     /* [1], optional */
    const float* n1,         /* [d_model] */
    const float* obs_w,      /* [d_hyp * d_model] */
    const float* cand_w,     /* [d_hyp * d_model] */
    const float* cand_b,     /* [d_hyp] */
    const float* pred_w,     /* [d_hyp * d_hyp] */
    const float* pred_b,     /* [d_hyp] */
    const float* evid_w,     /* [d_hyp * d_hyp] */
    const float* gx_w,       /* [d_hyp * d_model] */
    const float* gx_b,       /* [d_hyp] */
    const float* gh_w,       /* [d_hyp * d_hyp] */
    const float* scalars,    /* [6]: err_weight, log_w_retain, conflict_scale, conflict_thresh, dormant_temp, recruit_boost */
    int32_t n_hypotheses,
    int32_t d_hyp,
    int32_t d_model,
    int32_t force_scalar,
    float* scratch
);

X17_API void x17_sparse_top2_moe(
    float* out,
    const float* x,
    const float* centroids,
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    int32_t d_model,
    int32_t n_experts,
    int32_t top_k,
    int32_t d_ff,
    float rare_expert_floor,
    float moe_grad_eps,
    int32_t use_moe,
    int32_t force_scalar,
    float* scratch,
    float* out_probs
);

/* GEMV scalar vs AVX2 benchmark + parity check */
X17_API x17_status_t x17_benchmark_gemv(
    int32_t out_dim,
    int32_t in_dim,
    int32_t iters,
    x17_gemv_bench_t* out_result
);

#ifdef __cplusplus
}
#endif

#endif /* HYPERION_X17_H */
