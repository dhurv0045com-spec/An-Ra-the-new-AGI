/* Xavier 15 — Minimal C-ABI shared library implementation (pure C17). */
#include "x15_capi.h"
#include "x15_cuda.h"
#include "x15_model.h"

#include <stdlib.h>
#include <string.h>

typedef struct X15Box {
    X15Model m;
    X15Arena arena;
} X15Box;

X15_API const char* x15_api_backend_name(int backend) {
    return x15_backend_name((X15Backend)backend);
}

X15_API int x15_api_cuda_caps(int* out_sm_major, int* out_sm_minor,
                              int* out_fp16_tc, int* out_bf16, int* out_fp4,
                              unsigned long long* out_vram_total, unsigned long long* out_vram_free) {
    X15CudaCaps caps; memset(&caps, 0, sizeof(caps));
    char err[128] = {0};
    X15CudaCtx* ctx = x15_cuda_create(0, &caps, err, sizeof(err));
    if (!ctx) return 0;
    if (out_sm_major) *out_sm_major = caps.sm_major;
    if (out_sm_minor) *out_sm_minor = caps.sm_minor;
    if (out_fp16_tc) *out_fp16_tc = caps.supports_fp16_tc;
    if (out_bf16) *out_bf16 = caps.supports_bf16;
    if (out_fp4) *out_fp4 = caps.supports_fp4;
    if (out_vram_total) *out_vram_total = (unsigned long long)caps.vram_total_bytes;
    if (out_vram_free) *out_vram_free = (unsigned long long)caps.vram_free_bytes;
    x15_cuda_destroy(ctx);
    return caps.available;
}

X15_API void* x15_api_create_compact(unsigned long long seed) {
    X15Config c = x15_compact_cfg();
    return x15_api_create((int)c.vocab_size, (int)c.d_model, (int)c.n_heads, (int)c.window,
                          (int)c.n_kv_heads, (int)c.d_kv, (int)c.n_experts, (int)c.d_ff,
                          (int)c.conv_groups, (int)c.max_thought_steps, (int)c.max_seq, seed);
}

X15_API void* x15_api_create(int vocab, int d_model, int n_heads, int window,
                             int n_kv_heads, int d_kv, int n_experts, int d_ff,
                             int conv_groups, int max_k, int max_seq,
                             unsigned long long seed) {
    X15Box* b = (X15Box*)calloc(1, sizeof(X15Box));
    if (!b) return NULL;
    X15Config c;
    c.vocab_size = (uint32_t)vocab; c.d_model = (uint32_t)d_model; c.n_heads = (uint32_t)n_heads;
    c.window = (uint32_t)window; c.n_kv_heads = (uint32_t)n_kv_heads; c.d_kv = (uint32_t)d_kv;
    c.n_experts = (uint32_t)n_experts; c.d_ff = (uint32_t)d_ff; c.conv_groups = (uint32_t)conv_groups;
    c.max_thought_steps = (uint32_t)max_k; c.max_seq = (uint32_t)max_seq; c.eps = 1e-5f;
    if (x15_model_init(&b->m, &c, (uint64_t)seed) != X15_OK ||
        x15_arena_init(&b->arena, x15_infer_arena_bytes(&c, c.max_seq)) != X15_OK) {
        x15_model_free(&b->m); x15_arena_free(&b->arena); free(b); return NULL;
    }
    return b;
}

X15_API void* x15_api_load_x15m(const char* path) {
    X15Box* b = (X15Box*)calloc(1, sizeof(X15Box));
    if (!b) return NULL;
    if (x15_load_x15m(&b->m, path) != X15_OK) { free(b); return NULL; }
    if (x15_arena_init(&b->arena, x15_infer_arena_bytes(&b->m.w.cfg, b->m.w.cfg.max_seq)) != X15_OK) {
        x15_model_free(&b->m); free(b); return NULL;
    }
    return b;
}

X15_API int x15_api_save_x15m(void* h, const char* path) {
    return h ? (int)x15_save_x15m(&((X15Box*)h)->m, path) : X15_ERR_NULL;
}

X15_API void x15_api_destroy(void* h) {
    if (!h) return;
    X15Box* b = (X15Box*)h;
    x15_model_free(&b->m); x15_arena_free(&b->arena); free(b);
}

X15_API int x15_api_param_count(void* h) { return h ? (int)((X15Box*)h)->m.w.layout.total_params : 0; }
X15_API int x15_api_max_k(void* h) { return h ? (int)((X15Box*)h)->m.w.cfg.max_thought_steps : 0; }
X15_API unsigned long long x15_api_weight_hash(void* h) { return h ? (unsigned long long)x15_weights_hash(&((X15Box*)h)->m.w) : 0ULL; }

X15_API int x15_api_export_params(void* h, float* out_buf, int buf_len) {
    if (!h || !out_buf) return X15_ERR_NULL;
    X15Box* b = (X15Box*)h;
    if ((size_t)buf_len != b->m.w.layout.total_params) return X15_ERR_SHAPE;
    memcpy(out_buf, b->m.w.params, b->m.w.layout.total_params * sizeof(float));
    return X15_OK;
}

X15_API int x15_api_import_params(void* h, const float* in_buf, int buf_len) {
    if (!h || !in_buf) return X15_ERR_NULL;
    X15Box* b = (X15Box*)h;
    if ((size_t)buf_len != b->m.w.layout.total_params) return X15_ERR_SHAPE;
    memcpy(b->m.w.params, in_buf, b->m.w.layout.total_params * sizeof(float));
    return X15_OK;
}

X15_API int x15_api_forward_logits(
    void* h, const int* tokens, int T, int max_k, int ablation_mode, int backend,
    float* out_logits, float* out_conf, int* out_steps_exec, float* out_exp_steps
) {
    if (!h || !tokens || !out_logits || T <= 0) return X15_ERR_NULL;
    X15Box* b = (X15Box*)h;
    x15_arena_reset(&b->arena);
    X15InferOut io;
    X15Status st = x15_forward_infer(&b->m.w, tokens, (size_t)T, (size_t)max_k, ablation_mode, (X15Backend)backend, &b->arena, &io);
    if (st != X15_OK) return (int)st;
    memcpy(out_logits, io.logits, (size_t)T * b->m.w.cfg.vocab_size * sizeof(float));
    if (out_conf) memcpy(out_conf, io.conf, (size_t)T * sizeof(float));
    if (out_steps_exec) *out_steps_exec = (int)io.steps_exec;
    if (out_exp_steps) *out_exp_steps = io.exp_steps;
    return X15_OK;
}

X15_API float x15_api_score_candidate(
    void* h,
    const unsigned char* prompt_bytes, int prompt_len,
    const unsigned char* cand_bytes, int cand_len,
    int max_k, int ablation_mode, int backend,
    float* out_conf, int* out_steps_exec, float* out_exp_steps
) {
    if (!h || !prompt_bytes || !cand_bytes || prompt_len <= 0 || cand_len <= 0) return -1e30f;
    X15Box* b = (X15Box*)h;
    x15_arena_reset(&b->arena);
    int32_t* p = x15_arena_alloc_i32(&b->arena, (size_t)prompt_len);
    int32_t* c = x15_arena_alloc_i32(&b->arena, (size_t)cand_len);
    if (!p || !c) return -1e30f;
    for (int i = 0; i < prompt_len; ++i) p[i] = (int32_t)prompt_bytes[i];
    for (int i = 0; i < cand_len; ++i) c[i] = (int32_t)cand_bytes[i];
    float sc = -1e30f, cf = 0.0f, ek = 0.0f;
    size_t stp = 0;
    X15Status st = x15_score_candidate(&b->m.w, p, (size_t)prompt_len, c, (size_t)cand_len,
                                       (size_t)max_k, ablation_mode, (X15Backend)backend,
                                       &b->arena, &sc, &cf, &stp, &ek);
    if (out_conf) *out_conf = cf;
    if (out_steps_exec) *out_steps_exec = (int)stp;
    if (out_exp_steps) *out_exp_steps = ek;
    return (st == X15_OK) ? sc : -1e30f;
}

X15_API double x15_api_bench_forward_ms(void* h, int T, int reps, int backend) {
    if (!h || T <= 0 || reps <= 0) return -1.0;
    X15Box* b = (X15Box*)h;
    if ((uint32_t)T > b->m.w.cfg.max_seq) T = (int)b->m.w.cfg.max_seq;
    int32_t* tok = (int32_t*)malloc((size_t)T * sizeof(int32_t));
    if (!tok) return -1.0;
    for (int i = 0; i < T; ++i) tok[i] = 33 + (i % 90);
    X15InferOut io;
    x15_arena_reset(&b->arena);
    x15_forward_infer(&b->m.w, tok, (size_t)T, b->m.w.cfg.max_thought_steps, 0, (X15Backend)backend, &b->arena, &io);
    double t0 = x15_now_ms();
    for (int r = 0; r < reps; ++r) {
        x15_arena_reset(&b->arena);
        x15_forward_infer(&b->m.w, tok, (size_t)T, b->m.w.cfg.max_thought_steps, 0, (X15Backend)backend, &b->arena, &io);
    }
    double ms = (x15_now_ms() - t0) / (double)reps;
    free(tok);
    return ms;
}
