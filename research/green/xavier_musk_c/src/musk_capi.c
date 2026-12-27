/* Xavier Musk — Minimal C-ABI shared library implementation (pure C17). */
#include "musk_capi.h"
#include "musk_continual.h"
#include "musk_cuda.h"
#include "musk_seq.h"

#include <stdlib.h>

typedef struct MuskSeqBox {
    MuskSeqModel m;
    MuskArena arena;
} MuskSeqBox;

typedef struct MuskCnetBox {
    MuskConceptNet net;
    MuskArena arena;
} MuskCnetBox;

MUSK_API const char* musk_api_backend_name(int backend) {
    return musk_backend_name((MuskBackend)backend);
}

MUSK_API int musk_api_cuda_available(void) {
    MuskCudaCaps caps;
    char err[128] = {0};
    MuskCudaCtx* ctx = musk_cuda_create(0, &caps, err, sizeof(err));
    if (!ctx) return 0;
    int avail = caps.available;
    musk_cuda_destroy(ctx);
    return avail;
}

MUSK_API int musk_api_cuda_caps(int* out_sm_major, int* out_sm_minor,
                                int* out_fp16_tc, int* out_bf16, int* out_fp4,
                                unsigned long long* out_vram_total, unsigned long long* out_vram_free) {
    MuskCudaCaps caps;
    char err[128] = {0};
    MuskCudaCtx* ctx = musk_cuda_create(0, &caps, err, sizeof(err));
    if (!ctx) return 0;
    if (out_sm_major) *out_sm_major = caps.sm_major;
    if (out_sm_minor) *out_sm_minor = caps.sm_minor;
    if (out_fp16_tc) *out_fp16_tc = caps.supports_fp16_tc;
    if (out_bf16) *out_bf16 = caps.supports_bf16;
    if (out_fp4) *out_fp4 = caps.supports_fp4;
    if (out_vram_total) *out_vram_total = (unsigned long long)caps.vram_total_bytes;
    if (out_vram_free) *out_vram_free = (unsigned long long)caps.vram_free_bytes;
    musk_cuda_destroy(ctx);
    return caps.available;
}

MUSK_API void* musk_api_seq_create(int d_model, int n_heads, int d_kv, int d_ff,
                                   int max_k, int max_seq, unsigned long long seed) {
    MuskSeqBox* b = (MuskSeqBox*)calloc(1, sizeof(MuskSeqBox));
    if (!b) return NULL;
    MuskSeqConfig c = musk_seq_default_cfg();
    c.d_model = (uint32_t)d_model;
    c.n_heads = (uint32_t)n_heads;
    c.d_kv = (uint32_t)d_kv;
    c.d_ff = (uint32_t)d_ff;
    c.max_thought_steps = (uint32_t)max_k;
    c.max_seq = (uint32_t)max_seq;
    if (musk_seq_model_init(&b->m, &c, (uint64_t)seed) != MUSK_OK ||
        musk_arena_init(&b->arena, musk_seq_infer_arena_bytes(&c, c.max_seq)) != MUSK_OK) {
        musk_seq_model_free(&b->m);
        musk_arena_free(&b->arena);
        free(b);
        return NULL;
    }
    return b;
}

MUSK_API void* musk_api_seq_load_x12s(const char* path) {
    MuskSeqBox* b = (MuskSeqBox*)calloc(1, sizeof(MuskSeqBox));
    if (!b) return NULL;
    int64_t step = 0;
    if (musk_seq_load_x12s(&b->m.w, &step, path) != MUSK_OK) { free(b); return NULL; }
    b->m.opt_step = step;
    if (musk_arena_init(&b->arena, musk_seq_infer_arena_bytes(&b->m.w.cfg, b->m.w.cfg.max_seq)) != MUSK_OK) {
        musk_seq_weights_free(&b->m.w);
        free(b);
        return NULL;
    }
    return b;
}

MUSK_API void* musk_api_seq_load_xmsk(const char* path) {
    MuskSeqBox* b = (MuskSeqBox*)calloc(1, sizeof(MuskSeqBox));
    if (!b) return NULL;
    if (musk_seq_load_xmsk(&b->m, path) != MUSK_OK) { free(b); return NULL; }
    if (musk_arena_init(&b->arena, musk_seq_infer_arena_bytes(&b->m.w.cfg, b->m.w.cfg.max_seq)) != MUSK_OK) {
        musk_seq_model_free(&b->m);
        free(b);
        return NULL;
    }
    return b;
}

MUSK_API int musk_api_seq_save_x12s(void* h, const char* path) {
    if (!h) return MUSK_ERR_NULL;
    MuskSeqBox* b = (MuskSeqBox*)h;
    return (int)musk_seq_save_x12s(&b->m.w, b->m.opt_step, path);
}

MUSK_API int musk_api_seq_save_xmsk(void* h, const char* path) {
    if (!h) return MUSK_ERR_NULL;
    MuskSeqBox* b = (MuskSeqBox*)h;
    return (int)musk_seq_save_xmsk(&b->m, path);
}

MUSK_API void musk_api_seq_destroy(void* h) {
    if (!h) return;
    MuskSeqBox* b = (MuskSeqBox*)h;
    musk_seq_model_free(&b->m);
    musk_arena_free(&b->arena);
    free(b);
}

MUSK_API int musk_api_seq_param_count(void* h) {
    return h ? (int)((MuskSeqBox*)h)->m.w.layout.total_params : 0;
}

MUSK_API unsigned long long musk_api_seq_weight_hash(void* h) {
    return h ? (unsigned long long)musk_seq_weights_hash(&((MuskSeqBox*)h)->m.w) : 0ULL;
}

MUSK_API int musk_api_seq_max_k(void* h) {
    return h ? (int)((MuskSeqBox*)h)->m.w.cfg.max_thought_steps : 0;
}

MUSK_API float musk_api_seq_score_candidate(
    void* h,
    const unsigned char* prompt_bytes, int prompt_len,
    const unsigned char* cand_bytes, int cand_len,
    int max_k, float early_exit_thresh, int ablation_mode, int backend,
    int* out_steps_exec, float* out_exp_steps
) {
    if (!h || !prompt_bytes || !cand_bytes || prompt_len <= 0 || cand_len <= 0) return -1e30f;
    MuskSeqBox* b = (MuskSeqBox*)h;
    musk_arena_reset(&b->arena);
    int32_t* p = musk_arena_alloc_i32(&b->arena, (size_t)prompt_len);
    int32_t* c = musk_arena_alloc_i32(&b->arena, (size_t)cand_len);
    if (!p || !c) return -1e30f;
    for (int i = 0; i < prompt_len; ++i) p[i] = (int32_t)prompt_bytes[i];
    for (int i = 0; i < cand_len; ++i) c[i] = (int32_t)cand_bytes[i];
    float sc = -1e30f, ek = 0.0f;
    size_t stp = 0;
    MuskStatus st = musk_seq_score_candidate(
        &b->m.w, p, (size_t)prompt_len, c, (size_t)cand_len,
        (size_t)max_k, early_exit_thresh, ablation_mode, (MuskBackend)backend,
        &b->arena, &sc, &stp, &ek
    );
    if (out_steps_exec) *out_steps_exec = (int)stp;
    if (out_exp_steps) *out_exp_steps = ek;
    return (st == MUSK_OK) ? sc : -1e30f;
}

MUSK_API void* musk_api_cnet_create(int in_dim, int h1, int h2, int out_dim, int use_skip, unsigned long long seed) {
    MuskCnetBox* b = (MuskCnetBox*)calloc(1, sizeof(MuskCnetBox));
    if (!b) return NULL;
    if (musk_cnet_init(&b->net, (size_t)in_dim, (size_t)h1, (size_t)h2, (size_t)out_dim, use_skip, (uint64_t)seed) != MUSK_OK ||
        musk_arena_init(&b->arena, 4u * 1024u * 1024u) != MUSK_OK) {
        musk_cnet_free(&b->net);
        musk_arena_free(&b->arena);
        free(b);
        return NULL;
    }
    return b;
}

MUSK_API void musk_api_cnet_destroy(void* h) {
    if (!h) return;
    MuskCnetBox* b = (MuskCnetBox*)h;
    musk_cnet_free(&b->net);
    musk_arena_free(&b->arena);
    free(b);
}

MUSK_API int musk_api_cnet_param_count(void* h) {
    return h ? (int)((MuskCnetBox*)h)->net.total_params : 0;
}

MUSK_API int musk_api_cnet_forward(void* h, const float* x, int n, float* out, int backend) {
    if (!h || !x || !out || n < 0) return MUSK_ERR_NULL;
    MuskCnetBox* b = (MuskCnetBox*)h;
    return (int)musk_cnet_forward(&b->net, x, (size_t)n, out, (MuskBackend)backend, &b->arena);
}

MUSK_API int musk_api_cnet_train_cls(void* h, const float* x, const long long* y, int n,
                                     int steps, float lr, float wd, int backend) {
    if (!h || !x || !y || n <= 0) return MUSK_ERR_NULL;
    MuskCnetBox* b = (MuskCnetBox*)h;
    size_t req = (size_t)n * (b->net.h1 * 4 + b->net.h2 * 4 + b->net.out_dim * 4 + 64) * sizeof(float) + 65536u;
    if (req > b->arena.capacity) {
        musk_arena_free(&b->arena);
        if (musk_arena_init(&b->arena, req) != MUSK_OK) return MUSK_ERR_OOM;
    }
    return (int)musk_cnet_train_cls(&b->net, x, (const int64_t*)y, (size_t)n, steps, lr, wd, (MuskBackend)backend, &b->arena);
}

MUSK_API int musk_api_cuda_cnet_train_cls(void* h, const float* x, const long long* y, int n,
                                          int steps, float lr, float wd,
                                          double* out_h2d_ms, double* out_train_ms, double* out_d2h_ms) {
    if (!h || !x || !y || n <= 0) return MUSK_ERR_NULL;
    MuskCnetBox* b = (MuskCnetBox*)h;
    MuskCudaCaps caps;
    char err[256] = {0};
    MuskCudaCtx* ctx = musk_cuda_create(0, &caps, err, sizeof(err));
    if (!ctx) return MUSK_ERR_CUDA;
    MuskStatus st = musk_cuda_cnet_train_cls(ctx, &b->net, x, (const int64_t*)y, (size_t)n,
                                             steps, lr, wd, out_h2d_ms, out_train_ms, out_d2h_ms, err, sizeof(err));
    musk_cuda_destroy(ctx);
    return (int)st;
}
