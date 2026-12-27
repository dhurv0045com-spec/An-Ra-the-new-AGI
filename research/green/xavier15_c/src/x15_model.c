/* Xavier 15 — Zero-alloc C17 model: Causal Conv Stem + Windowed AVX2 RoPE Attn
 * + Multi-Head Delta-KV + Centroid SwiGLU MoE + Causal Prefix PonderNet + Confidence Head.
 */
#include "x15_model.h"
#include "x15_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float x15_sigmoid(float x) {
    if (x >= 0.0f) { float e = expf(-x); return 1.0f / (1.0f + e); }
    float e = expf(x);
    return e / (1.0f + e);
}

X15Config x15_compact_cfg(void) {
    X15Config c;
    c.vocab_size = 260;
    c.d_model = 64;
    c.n_heads = 4;
    c.window = 32;
    c.n_kv_heads = 4;
    c.d_kv = 8;
    c.n_experts = 4;
    c.d_ff = 64;
    c.conv_groups = 8;
    c.max_thought_steps = 3;
    c.max_seq = 320;
    c.eps = 1e-5f;
    return c;
}

X15Status x15_validate_cfg(const X15Config* c) {
    if (!c) return X15_ERR_NULL;
    if (c->vocab_size < 2 || c->vocab_size > 262144u) return X15_ERR_SHAPE;
    if (c->d_model < 8 || c->d_model > 16384u) return X15_ERR_SHAPE;
    if (c->n_heads == 0 || (c->d_model % c->n_heads) != 0) return X15_ERR_SHAPE;
    uint32_t hd = c->d_model / c->n_heads;
    if (hd < 2 || (hd % 2) != 0) return X15_ERR_SHAPE;
    if (c->window == 0 || c->window > 16384u) return X15_ERR_SHAPE;
    if (c->n_kv_heads == 0 || c->n_kv_heads > X15_MAX_KV_HEADS) return X15_ERR_SHAPE;
    if (c->d_kv == 0 || c->d_kv > 256u) return X15_ERR_SHAPE;
    if (c->n_experts == 0 || c->n_experts > X15_MAX_EXPERTS) return X15_ERR_SHAPE;
    if (c->d_ff == 0 || c->d_ff > 16384u) return X15_ERR_SHAPE;
    if (c->conv_groups == 0 || (c->d_model % c->conv_groups) != 0) return X15_ERR_SHAPE;
    if (c->max_thought_steps == 0 || c->max_thought_steps > X15_MAX_THOUGHT_STEPS) return X15_ERR_SHAPE;
    if (c->max_seq == 0 || c->max_seq > 16384u) return X15_ERR_SHAPE;
    if (!isfinite(c->eps) || c->eps <= 0.0f) return X15_ERR_NAN;
    return X15_OK;
}

static X15Span mk_span(size_t* off, size_t n) {
    X15Span s; s.offset = *off; s.size = n; *off += n; return s;
}

X15Layout x15_build_layout(const X15Config* c) {
    X15Layout L; memset(&L, 0, sizeof(L));
    size_t off = 0;
    size_t V = c->vocab_size, D = c->d_model, hd = D / c->n_heads;
    size_t Hkv = c->n_kv_heads, K = c->d_kv, TK = Hkv * K;
    size_t E = c->n_experts, F = c->d_ff, grp_ch = D / c->conv_groups;

    L.byte_emb = mk_span(&off, V * D);
    L.conv3_w = mk_span(&off, D * 3 * grp_ch);
    L.conv3_b = mk_span(&off, D);
    L.conv5_w = mk_span(&off, D * 5 * grp_ch);
    L.conv5_b = mk_span(&off, D);

    X15BlockLayout* blks[2] = { &L.stem, &L.thought };
    for (int bi = 0; bi < 2; ++bi) {
        X15BlockLayout* b = blks[bi];
        b->norm1 = mk_span(&off, D);
        b->q_norm = mk_span(&off, hd);
        b->k_norm = mk_span(&off, hd);
        b->wq = mk_span(&off, D * D);
        b->wk = mk_span(&off, D * D);
        b->wv = mk_span(&off, D * D);
        b->wo = mk_span(&off, D * D);
        b->mk_q = mk_span(&off, TK * D);
        b->mk_k = mk_span(&off, TK * D);
        b->mk_v = mk_span(&off, TK * D);
        b->mk_g = mk_span(&off, 2 * Hkv * D);
        b->mk_o = mk_span(&off, D * TK);
        b->norm2 = mk_span(&off, D);
        b->centroids = mk_span(&off, E * D);
        b->w_gate = mk_span(&off, E * F * D);
        b->w_up = mk_span(&off, E * F * D);
        b->w_down = mk_span(&off, E * D * F);
    }
    L.step_emb = mk_span(&off, (size_t)c->max_thought_steps * D);
    L.halt_w = mk_span(&off, D);
    L.halt_b = mk_span(&off, 1);
    L.final_norm = mk_span(&off, D);
    L.conf_w = mk_span(&off, D);
    L.conf_b = mk_span(&off, 1);
    L.lm_head_w = mk_span(&off, V * D);
    L.lm_head_b = mk_span(&off, V);
    L.total_params = off;
    return L;
}

static void init_rope(X15Weights* w) {
    size_t hd = w->cfg.d_model / w->cfg.n_heads;
    size_t half = hd / 2;
    for (size_t pos = 0; pos < w->cfg.max_seq; ++pos) {
        for (size_t p = 0; p < half; ++p) {
            double inv_freq = pow(10000.0, -2.0 * (double)p / (double)hd);
            double ang = (double)pos * inv_freq;
            w->rope_cos[pos * half + p] = (float)cos(ang);
            w->rope_sin[pos * half + p] = (float)sin(ang);
        }
    }
}

static void init_norm(float* p, X15Span s, float sd, X15Rng* rng) {
    for (size_t i = 0; i < s.size; ++i) p[s.offset + i] = (float)x15_rng_normal01(rng) * sd;
}
static void init_ones(float* p, X15Span s) {
    for (size_t i = 0; i < s.size; ++i) p[s.offset + i] = 1.0f;
}

X15Status x15_weights_init(X15Weights* w, const X15Config* c, uint64_t seed) {
    X15Status st = x15_validate_cfg(c);
    if (st != X15_OK || !w) return w ? st : X15_ERR_NULL;
    memset(w, 0, sizeof(*w));
    w->cfg = *c;
    w->layout = x15_build_layout(c);
    size_t hd = c->d_model / c->n_heads;
    size_t half = hd / 2;
    w->params = (float*)x15_aligned_alloc(w->layout.total_params * sizeof(float), X15_ALIGN);
    w->rope_cos = (float*)x15_aligned_alloc((size_t)c->max_seq * half * sizeof(float), X15_ALIGN);
    w->rope_sin = (float*)x15_aligned_alloc((size_t)c->max_seq * half * sizeof(float), X15_ALIGN);
    if (!w->params || !w->rope_cos || !w->rope_sin) { x15_weights_free(w); return X15_ERR_OOM; }
    memset(w->params, 0, w->layout.total_params * sizeof(float));
    init_rope(w);

    if (seed != 0) {
        X15Rng rng; x15_rng_seed(&rng, seed);
        float sd_d = 1.0f / sqrtf((float)c->d_model);
        float sd_k = 1.0f / sqrtf((float)(c->n_kv_heads * c->d_kv));
        float sd_f = 1.0f / sqrtf((float)c->d_ff);
        float sd_c = 1.0f / sqrtf((float)(c->d_model / c->conv_groups));
        init_norm(w->params, w->layout.byte_emb, 0.08f, &rng);
        init_norm(w->params, w->layout.conv3_w, sd_c * 0.25f, &rng);
        init_norm(w->params, w->layout.conv5_w, sd_c * 0.20f, &rng);
        const X15BlockLayout* blks[2] = { &w->layout.stem, &w->layout.thought };
        for (int bi = 0; bi < 2; ++bi) {
            const X15BlockLayout* b = blks[bi];
            init_ones(w->params, b->norm1);
            init_ones(w->params, b->q_norm);
            init_ones(w->params, b->k_norm);
            init_norm(w->params, b->wq, sd_d * 0.7f, &rng);
            init_norm(w->params, b->wk, sd_d * 0.7f, &rng);
            init_norm(w->params, b->wv, sd_d * 0.7f, &rng);
            init_norm(w->params, b->wo, sd_d * 0.35f, &rng);
            init_norm(w->params, b->mk_q, sd_d * 0.7f, &rng);
            init_norm(w->params, b->mk_k, sd_d * 0.7f, &rng);
            init_norm(w->params, b->mk_v, sd_d * 0.7f, &rng);
            init_norm(w->params, b->mk_g, sd_d * 0.5f, &rng);
            init_norm(w->params, b->mk_o, sd_k * 0.35f, &rng);
            init_ones(w->params, b->norm2);
            /* uP-safe non-zero centroid init (prevents step-1 ratio explosion) */
            init_norm(w->params, b->centroids, sd_d * 0.5f, &rng);
            init_norm(w->params, b->w_gate, sd_d * 0.6f, &rng);
            init_norm(w->params, b->w_up, sd_d * 0.6f, &rng);
            init_norm(w->params, b->w_down, sd_f * 0.30f, &rng);
        }
        init_norm(w->params, w->layout.step_emb, 0.05f, &rng);
        init_norm(w->params, w->layout.halt_w, sd_d * 0.5f, &rng);
        w->params[w->layout.halt_b.offset] = -0.6f;
        init_ones(w->params, w->layout.final_norm);
        init_norm(w->params, w->layout.conf_w, sd_d * 0.2f, &rng);
        w->params[w->layout.conf_b.offset] = 0.0f;
        init_norm(w->params, w->layout.lm_head_w, sd_d * 0.5f, &rng);
    }
    return X15_OK;
}

void x15_weights_free(X15Weights* w) {
    if (!w) return;
    x15_aligned_free(w->params);
    x15_aligned_free(w->rope_cos);
    x15_aligned_free(w->rope_sin);
    memset(w, 0, sizeof(*w));
}

uint64_t x15_weights_hash(const X15Weights* w) {
    return (w && w->params) ? x15_hash_f32(w->params, w->layout.total_params) : 0;
}

X15Status x15_model_init(X15Model* m, const X15Config* c, uint64_t seed) {
    if (!m) return X15_ERR_NULL;
    memset(m, 0, sizeof(*m));
    X15Status st = x15_weights_init(&m->w, c, seed);
    if (st != X15_OK) return st;
    size_t n = m->w.layout.total_params;
    m->m_opt = (float*)x15_aligned_alloc(n * sizeof(float), X15_ALIGN);
    m->v_opt = (float*)x15_aligned_alloc(n * sizeof(float), X15_ALIGN);
    if (!m->m_opt || !m->v_opt) { x15_model_free(m); return X15_ERR_OOM; }
    memset(m->m_opt, 0, n * sizeof(float));
    memset(m->v_opt, 0, n * sizeof(float));
    x15_rng_seed(&m->rng, seed ^ 0xA5A55A5A9E3779B9ULL);
    return X15_OK;
}

void x15_model_free(X15Model* m) {
    if (!m) return;
    x15_weights_free(&m->w);
    x15_aligned_free(m->m_opt);
    x15_aligned_free(m->v_opt);
    memset(m, 0, sizeof(*m));
}

size_t x15_infer_arena_bytes(const X15Config* c, size_t max_T) {
    size_t D = c->d_model, H = c->n_heads, TK = c->n_kv_heads * c->d_kv;
    size_t K = c->d_kv, F = c->d_ff, E = c->n_experts, V = c->vocab_size, T = max_T;
    size_t floats = 18 * T * D + 6 * T * TK + 4 * K * K + 4 * T * F + 2 * T * E +
                    2 * T * V + 8 * T * H + 8 * T + 8 * D + 512;
    return floats * sizeof(float) + 131072u;
}

/* ---------------------------------------------------------------------------
 * Fast lean inference forward (zero backward tape!)
 * ------------------------------------------------------------------------- */
static void softmax_row(float* row, size_t n) {
    float mx = row[0];
    for (size_t i = 1; i < n; ++i) if (row[i] > mx) mx = row[i];
    float s = 0.0f;
    for (size_t i = 0; i < n; ++i) { float e = expf(row[i] - mx); row[i] = e; s += e; }
    float inv = 1.0f / s;
    for (size_t i = 0; i < n; ++i) row[i] *= inv;
}

static X15Status block_fwd_infer(
    const X15Weights* w, const X15BlockLayout* bl, const float* x, float* y_out,
    size_t T, int ablation_mode, const X15Ops* ops, X15Arena* arena
) {
    size_t mark = x15_arena_mark(arena);
    size_t D = w->cfg.d_model, H = w->cfg.n_heads, hd = D / H, win = w->cfg.window;
    size_t Hkv = w->cfg.n_kv_heads, K = w->cfg.d_kv, TK = Hkv * K;
    size_t E = w->cfg.n_experts, F = w->cfg.d_ff;
    const float* p = w->params;

    float* n1 = x15_arena_alloc_f32(arena, T * D);
    float* ir = x15_arena_alloc_f32(arena, T * H);
    float* q = x15_arena_alloc_f32(arena, T * D);
    float* k = x15_arena_alloc_f32(arena, T * D);
    float* v = x15_arena_alloc_f32(arena, T * D);
    float* qr = x15_arena_alloc_f32(arena, T * D);
    float* kr = x15_arena_alloc_f32(arena, T * D);
    float* ctx = x15_arena_alloc_f32(arena, T * D);
    float* prow = x15_arena_alloc_f32(arena, T);
    float* attn_out = x15_arena_alloc_f32(arena, T * D);
    float* mk_qr = x15_arena_alloc_f32(arena, T * TK);
    float* mk_kr = x15_arena_alloc_f32(arena, T * TK);
    float* mk_v = x15_arena_alloc_f32(arena, T * TK);
    float* mk_g = x15_arena_alloc_f32(arena, T * 2 * Hkv);
    float* mk_y = x15_arena_alloc_f32(arena, T * TK);
    float* S = x15_arena_alloc_f32(arena, K * K);
    float* qt = x15_arena_alloc_f32(arena, K);
    float* kt = x15_arena_alloc_f32(arena, K);
    float* et = x15_arena_alloc_f32(arena, K);
    float* yr = x15_arena_alloc_f32(arena, K);
    float* mk_out = x15_arena_alloc_f32(arena, T * D);
    float* rprob = x15_arena_alloc_f32(arena, T * E);
    float* fg = x15_arena_alloc_f32(arena, T * F);
    float* fu = x15_arena_alloc_f32(arena, T * F);
    float* fh = x15_arena_alloc_f32(arena, T * F);
    float* fe = x15_arena_alloc_f32(arena, T * D);
    if (!n1 || !ir || !q || !k || !v || !qr || !kr || !ctx || !prow || !attn_out ||
        !mk_qr || !mk_kr || !mk_v || !mk_g || !mk_y || !S || !qt || !kt || !et || !yr ||
        !mk_out || !rprob || !fg || !fu || !fh || !fe) {
        x15_arena_rewind(arena, mark);
        return X15_ERR_OOM;
    }

    ops->rmsnorm_fwd(x, p + bl->norm1.offset, n1, ir, T, D, w->cfg.eps);
    ops->gemm_nt(n1, p + bl->wq.offset, NULL, q, T, D, D, 0);
    ops->gemm_nt(n1, p + bl->wk.offset, NULL, k, T, D, D, 0);
    ops->gemm_nt(n1, p + bl->wv.offset, NULL, v, T, D, D, 0);
    /* Q/K RMSNorm per head */
    ops->rmsnorm_fwd(q, p + bl->q_norm.offset, q, ir, T * H, hd, w->cfg.eps);
    ops->rmsnorm_fwd(k, p + bl->k_norm.offset, k, ir, T * H, hd, w->cfg.eps);
    x15_rope_apply(q, qr, w->rope_cos, w->rope_sin, T, D, H, 0);
    x15_rope_apply(k, kr, w->rope_cos, w->rope_sin, T, D, H, 0);

    /* O(T) Windowed Causal RoPE Attention with AVX2 dot/axpy */
    float scale = 1.0f / sqrtf((float)hd);
    memset(ctx, 0, T * D * sizeof(float));
    for (size_t h = 0; h < H; ++h) {
        for (size_t i = 0; i < T; ++i) {
            size_t j0 = (i + 1 > win) ? (i + 1 - win) : 0;
            size_t wlen = i + 1 - j0;
            const float* qi = qr + i * D + h * hd;
            for (size_t j = j0; j <= i; ++j) {
                prow[j - j0] = ops->dot_f32(qi, kr + j * D + h * hd, hd) * scale;
            }
            softmax_row(prow, wlen);
            float* ci = ctx + i * D + h * hd;
            for (size_t j = j0; j <= i; ++j) {
                ops->axpy_f32(ci, v + j * D + h * hd, prow[j - j0], hd);
            }
        }
    }
    ops->gemm_nt(ctx, p + bl->wo.offset, NULL, attn_out, T, D, D, 0);

    /* Multi-head Fast Delta-KV associative memory */
    ops->gemm_nt(n1, p + bl->mk_q.offset, NULL, mk_qr, T, D, TK, 0);
    ops->gemm_nt(n1, p + bl->mk_k.offset, NULL, mk_kr, T, D, TK, 0);
    ops->gemm_nt(n1, p + bl->mk_v.offset, NULL, mk_v, T, D, TK, 0);
    ops->gemm_nt(n1, p + bl->mk_g.offset, NULL, mk_g, T, D, 2 * Hkv, 0);
    for (size_t kh = 0; kh < Hkv; ++kh) {
        memset(S, 0, K * K * sizeof(float));
        for (size_t t = 0; t < T; ++t) {
            const float* qrt = mk_qr + t * TK + kh * K;
            const float* krt = mk_kr + t * TK + kh * K;
            const float* vt = mk_v + t * TK + kh * K;
            float inv_q = 1.0f / sqrtf(ops->dot_f32(qrt, qrt, K) + 1e-6f);
            float inv_k = 1.0f / sqrtf(ops->dot_f32(krt, krt, K) + 1e-6f);
            for (size_t j = 0; j < K; ++j) { qt[j] = qrt[j] * inv_q; kt[j] = krt[j] * inv_k; }
            float s0 = x15_sigmoid(mk_g[t * 2 * Hkv + 2 * kh + 0]);
            float beta = x15_sigmoid(mk_g[t * 2 * Hkv + 2 * kh + 1]);
            float lam = 0.5f + 0.49f * s0;
            for (size_t i = 0; i < K; ++i) et[i] = vt[i] - ops->dot_f32(S + i * K, kt, K);
            for (size_t i = 0; i < K; ++i) {
                float* Si = S + i * K;
                float bei = beta * et[i];
                for (size_t j = 0; j < K; ++j) Si[j] = lam * Si[j] + bei * kt[j];
            }
            for (size_t i = 0; i < K; ++i) yr[i] = ops->dot_f32(S + i * K, qt, K);
            float* yo = mk_y + t * TK + kh * K;
            if (ablation_mode == 1) memset(yo, 0, K * sizeof(float));
            else if (ablation_mode == 2) {
                for (size_t i = 0; i < K; ++i) yo[i] = yr[(i + 1) % K];
            } else memcpy(yo, yr, K * sizeof(float));
        }
    }
    ops->gemm_nt(mk_y, p + bl->mk_o.offset, NULL, mk_out, T, TK, D, 0);

    float* mid = q;
    for (size_t i = 0; i < T * D; ++i) mid[i] = x[i] + attn_out[i] + mk_out[i];
    ops->rmsnorm_fwd(mid, p + bl->norm2.offset, n1, ir, T, D, w->cfg.eps);

    /* Centroid-routed soft SwiGLU MoE */
    float rscale = 1.0f / sqrtf((float)D);
    ops->gemm_nt(n1, p + bl->centroids.offset, NULL, rprob, T, D, E, 0);
    for (size_t t = 0; t < T; ++t) {
        for (size_t e = 0; e < E; ++e) rprob[t * E + e] *= rscale;
        softmax_row(rprob + t * E, E);
    }
    memcpy(y_out, mid, T * D * sizeof(float));
    for (size_t e = 0; e < E; ++e) {
        ops->gemm_nt(n1, p + bl->w_gate.offset + e * F * D, NULL, fg, T, D, F, 0);
        ops->gemm_nt(n1, p + bl->w_up.offset + e * F * D, NULL, fu, T, D, F, 0);
        ops->swiglu_fwd(fg, fu, fh, T * F);
        ops->gemm_nt(fh, p + bl->w_down.offset + e * D * F, NULL, fe, T, F, D, 0);
        for (size_t t = 0; t < T; ++t) ops->axpy_f32(y_out + t * D, fe + t * D, rprob[t * E + e], D);
    }

    x15_arena_rewind(arena, mark);
    return X15_OK;
}

X15Status x15_forward_infer(
    const X15Weights* w, const int32_t* tokens, size_t T, size_t max_k,
    int ablation_mode, X15Backend bk, X15Arena* arena, X15InferOut* out
) {
    if (!w || !w->params || !tokens || !arena || !out) return X15_ERR_NULL;
    if (T == 0 || T > w->cfg.max_seq) return X15_ERR_BOUNDS;
    const X15Ops* ops = x15_ops_select(bk);
    size_t D = w->cfg.d_model, V = w->cfg.vocab_size;
    size_t K_max = (max_k == 0) ? w->cfg.max_thought_steps : max_k;
    if (K_max > w->cfg.max_thought_steps) K_max = w->cfg.max_thought_steps;

    float* logits = x15_arena_alloc_f32(arena, T * V);
    float* conf = x15_arena_alloc_f32(arena, T);
    if (!logits || !conf) return X15_ERR_OOM;

    size_t mark = x15_arena_mark(arena);
    float* h_emb = x15_arena_alloc_f32(arena, T * D);
    float* h_conv = x15_arena_alloc_f32(arena, T * D);
    float* h0 = x15_arena_alloc_f32(arena, T * D);
    float* h_stem = x15_arena_alloc_f32(arena, T * D);
    float* h_cur = x15_arena_alloc_f32(arena, T * D);
    float* h_in = x15_arena_alloc_f32(arena, T * D);
    float* h_next = x15_arena_alloc_f32(arena, T * D);
    float* h_mix = x15_arena_alloc_f32(arena, T * D);
    float* nf = x15_arena_alloc_f32(arena, T * D);
    float* irf = x15_arena_alloc_f32(arena, T);
    float* pref_sum = x15_arena_alloc_f32(arena, D);
    float* rem = x15_arena_alloc_f32(arena, T);
    if (!h_emb || !h_conv || !h0 || !h_stem || !h_cur || !h_in || !h_next || !h_mix || !nf || !irf || !pref_sum || !rem) {
        x15_arena_rewind(arena, mark);
        return X15_ERR_OOM;
    }

    const float* emb = w->params + w->layout.byte_emb.offset;
    for (size_t t = 0; t < T; ++t) {
        int tok = tokens[t];
        if (tok < 0) tok = 0;
        if ((uint32_t)tok >= V) tok = (int)V - 1;
        memcpy(h_emb + t * D, emb + (size_t)tok * D, D * sizeof(float));
    }
    x15_causal_conv1d_fwd(h_emb, w->params + w->layout.conv3_w.offset, w->params + w->layout.conv3_b.offset,
                          h_conv, T, D, 3, w->cfg.conv_groups, 0);
    x15_causal_conv1d_fwd(h_emb, w->params + w->layout.conv5_w.offset, w->params + w->layout.conv5_b.offset,
                          h_conv, T, D, 5, w->cfg.conv_groups, 1);
    ops->silu_fwd(h_conv, h0, T * D);
    for (size_t i = 0; i < T * D; ++i) h0[i] += h_emb[i];

    X15Status st = block_fwd_infer(w, &w->layout.stem, h0, h_stem, T, ablation_mode, ops, arena);
    if (st != X15_OK) { x15_arena_rewind(arena, mark); return st; }

    /* Per-position causal PonderNet prefix_mix (ZERO future-token leak!) */
    memcpy(h_cur, h_stem, T * D * sizeof(float));
    memset(h_mix, 0, T * D * sizeof(float));
    for (size_t t = 0; t < T; ++t) rem[t] = 1.0f;
    float exp_steps_sum = 0.0f;
    const float* hw = w->params + w->layout.halt_w.offset;
    float hb = w->params[w->layout.halt_b.offset];

    for (size_t k = 0; k < K_max; ++k) {
        const float* semb = w->params + w->layout.step_emb.offset + k * D;
        for (size_t t = 0; t < T; ++t) {
            for (size_t d = 0; d < D; ++d) {
                h_in[t * D + d] = h_cur[t * D + d] + 0.25f * h_stem[t * D + d] + semb[d];
            }
        }
        st = block_fwd_infer(w, &w->layout.thought, h_in, h_next, T, ablation_mode, ops, arena);
        if (st != X15_OK) { x15_arena_rewind(arena, mark); return st; }
        memset(pref_sum, 0, D * sizeof(float));
        int force_stop = (k + 1 == K_max);
        for (size_t t = 0; t < T; ++t) {
            const float* hn_t = h_next + t * D;
            for (size_t d = 0; d < D; ++d) pref_sum[d] += hn_t[d];
            float inv_tp1 = 1.0f / (float)(t + 1);
            float hl = hb;
            for (size_t d = 0; d < D; ++d) hl += (pref_sum[d] * inv_tp1) * hw[d];
            float lam = force_stop ? 1.0f : x15_sigmoid(hl);
            float pk = rem[t] * lam;
            rem[t] *= (1.0f - lam);
            ops->axpy_f32(h_mix + t * D, hn_t, pk, D);
            exp_steps_sum += pk * (float)(k + 1);
        }
        memcpy(h_cur, h_next, T * D * sizeof(float));
    }

    ops->rmsnorm_fwd(h_mix, w->params + w->layout.final_norm.offset, nf, irf, T, D, w->cfg.eps);
    ops->gemm_nt(nf, w->params + w->layout.lm_head_w.offset,
                 w->params + w->layout.lm_head_b.offset, logits, T, D, V, 0);
    const float* cw = w->params + w->layout.conf_w.offset;
    float cb = w->params[w->layout.conf_b.offset];
    for (size_t t = 0; t < T; ++t) {
        float cf = x15_sigmoid(ops->dot_f32(nf + t * D, cw, D) + cb);
        conf[t] = cf;
        float sc = 0.75f + 0.5f * cf;
        ops->vec_scale(logits + t * V, sc, V);
    }

    x15_arena_rewind(arena, mark);
    out->logits = logits;
    out->conf = conf;
    out->T = T;
    out->steps_exec = K_max;
    out->exp_steps = exp_steps_sum / (float)T;
    return X15_OK;
}

X15Status x15_score_candidate(
    const X15Weights* w,
    const int32_t* prompt_ids, size_t prompt_len,
    const int32_t* cand_ids, size_t cand_len,
    size_t max_k, int ablation_mode, X15Backend bk, X15Arena* arena,
    float* out_score, float* out_conf, size_t* out_steps_exec, float* out_exp_steps
) {
    if (!w || !prompt_ids || !cand_ids || !arena || !out_score) return X15_ERR_NULL;
    if (prompt_len == 0 || cand_len == 0) return X15_ERR_BOUNDS;
    size_t max_p = (w->cfg.max_seq > cand_len + 1) ? (w->cfg.max_seq - cand_len - 1) : 1;
    size_t p_start = (prompt_len > max_p) ? (prompt_len - max_p) : 0;
    size_t p_eff = prompt_len - p_start;
    size_t T = p_eff + cand_len;
    if (T > w->cfg.max_seq) return X15_ERR_BOUNDS;

    size_t mark = x15_arena_mark(arena);
    int32_t* seq = x15_arena_alloc_i32(arena, T);
    if (!seq) return X15_ERR_OOM;
    memcpy(seq, prompt_ids + p_start, p_eff * sizeof(int32_t));
    memcpy(seq + p_eff, cand_ids, cand_len * sizeof(int32_t));

    X15InferOut io;
    X15Status st = x15_forward_infer(w, seq, T, max_k, ablation_mode, bk, arena, &io);
    if (st != X15_OK) { x15_arena_rewind(arena, mark); return st; }

    size_t V = w->cfg.vocab_size;
    double sum_lp = 0.0, sum_cf = 0.0;
    for (size_t i = 0; i < cand_len; ++i) {
        size_t pos = p_eff + i - 1;
        const float* lg = io.logits + pos * V;
        float mx = lg[0];
        for (size_t j = 1; j < V; ++j) if (lg[j] > mx) mx = lg[j];
        double s = 0.0;
        for (size_t j = 0; j < V; ++j) s += exp((double)(lg[j] - mx));
        int tgt = cand_ids[i];
        if (tgt < 0) tgt = 0;
        if ((uint32_t)tgt >= V) tgt = (int)V - 1;
        sum_lp += (double)(lg[tgt] - mx) - log(s);
        sum_cf += (double)io.conf[pos];
    }
    x15_arena_rewind(arena, mark);
    *out_score = (float)(sum_lp / (double)cand_len);
    if (out_conf) *out_conf = (float)(sum_cf / (double)cand_len);
    if (out_steps_exec) *out_steps_exec = io.steps_exec;
    if (out_exp_steps) *out_exp_steps = io.exp_steps;
    return X15_OK;
}

/* ---------------------------------------------------------------------------
 * Full exact analytic BPTT tape (zero heap alloc inside hot loop!)
 * ------------------------------------------------------------------------- */
typedef struct X15BlockTape {
    float *x_in, *n1, *ir1;
    float *q_raw, *k_raw, *q_ir, *k_ir, *q_n, *k_n, *v, *qr, *kr;
    float *probs, *ctx, *attn_out;
    float *mk_qr, *mk_kr, *mk_v, *mk_g;
    float *mk_q, *mk_k, *mk_nq, *mk_nk, *mk_lam, *mk_beta, *mk_sig0;
    float *mk_S_prev, *mk_e, *mk_y_raw, *mk_y, *mk_out;
    float *mid, *n2, *ir2, *rprob;
    float *fg, *fu, *fh, *fe;
} X15BlockTape;

static int alloc_block_tape(X15BlockTape* b, const X15Config* c, size_t T, X15Arena* a) {
    size_t D = c->d_model, H = c->n_heads, win = c->window;
    size_t Hkv = c->n_kv_heads, K = c->d_kv, TK = Hkv * K;
    size_t E = c->n_experts, F = c->d_ff;
    size_t eff_w = (win < T) ? win : T;
    b->x_in = x15_arena_alloc_f32(a, T * D);
    b->n1 = x15_arena_alloc_f32(a, T * D);
    b->ir1 = x15_arena_alloc_f32(a, T);
    b->q_raw = x15_arena_alloc_f32(a, T * D);
    b->k_raw = x15_arena_alloc_f32(a, T * D);
    b->q_ir = x15_arena_alloc_f32(a, T * H);
    b->k_ir = x15_arena_alloc_f32(a, T * H);
    b->q_n = x15_arena_alloc_f32(a, T * D);
    b->k_n = x15_arena_alloc_f32(a, T * D);
    b->v = x15_arena_alloc_f32(a, T * D);
    b->qr = x15_arena_alloc_f32(a, T * D);
    b->kr = x15_arena_alloc_f32(a, T * D);
    b->probs = x15_arena_alloc_f32(a, H * T * eff_w);
    b->ctx = x15_arena_alloc_f32(a, T * D);
    b->attn_out = x15_arena_alloc_f32(a, T * D);
    b->mk_qr = x15_arena_alloc_f32(a, T * TK);
    b->mk_kr = x15_arena_alloc_f32(a, T * TK);
    b->mk_v = x15_arena_alloc_f32(a, T * TK);
    b->mk_g = x15_arena_alloc_f32(a, T * 2 * Hkv);
    b->mk_q = x15_arena_alloc_f32(a, T * TK);
    b->mk_k = x15_arena_alloc_f32(a, T * TK);
    b->mk_nq = x15_arena_alloc_f32(a, T * Hkv);
    b->mk_nk = x15_arena_alloc_f32(a, T * Hkv);
    b->mk_lam = x15_arena_alloc_f32(a, T * Hkv);
    b->mk_beta = x15_arena_alloc_f32(a, T * Hkv);
    b->mk_sig0 = x15_arena_alloc_f32(a, T * Hkv);
    b->mk_S_prev = x15_arena_alloc_f32(a, Hkv * T * K * K);
    b->mk_e = x15_arena_alloc_f32(a, T * TK);
    b->mk_y_raw = x15_arena_alloc_f32(a, T * TK);
    b->mk_y = x15_arena_alloc_f32(a, T * TK);
    b->mk_out = x15_arena_alloc_f32(a, T * D);
    b->mid = x15_arena_alloc_f32(a, T * D);
    b->n2 = x15_arena_alloc_f32(a, T * D);
    b->ir2 = x15_arena_alloc_f32(a, T);
    b->rprob = x15_arena_alloc_f32(a, T * E);
    b->fg = x15_arena_alloc_f32(a, E * T * F);
    b->fu = x15_arena_alloc_f32(a, E * T * F);
    b->fh = x15_arena_alloc_f32(a, E * T * F);
    b->fe = x15_arena_alloc_f32(a, E * T * D);
    return b->x_in && b->n1 && b->ir1 && b->q_raw && b->k_raw && b->q_ir && b->k_ir &&
           b->q_n && b->k_n && b->v && b->qr && b->kr && b->probs && b->ctx && b->attn_out &&
           b->mk_qr && b->mk_kr && b->mk_v && b->mk_g && b->mk_q && b->mk_k && b->mk_nq &&
           b->mk_nk && b->mk_lam && b->mk_beta && b->mk_sig0 && b->mk_S_prev && b->mk_e &&
           b->mk_y_raw && b->mk_y && b->mk_out && b->mid && b->n2 && b->ir2 && b->rprob &&
           b->fg && b->fu && b->fh && b->fe;
}

size_t x15_train_arena_bytes(const X15Config* c, size_t max_T) {
    size_t D = c->d_model, H = c->n_heads, win = c->window;
    size_t Hkv = c->n_kv_heads, K = c->d_kv, TK = Hkv * K;
    size_t E = c->n_experts, F = c->d_ff, V = c->vocab_size;
    size_t MK = c->max_thought_steps, T = max_T;
    size_t eff_w = (win < T) ? win : T;
    size_t per_blk = (16 + E) * T * D + H * T * eff_w + 8 * T * TK + Hkv * T * K * K +
                     3 * E * T * F + T * E + 6 * T * Hkv + 4 * T * H + 4 * T;
    size_t extra = (MK + 2) * per_blk + (MK + 12) * 2 * T * D + 4 * T * V +
                   8 * T * F + 8 * T * TK + 8 * K * K + 8 * T * E + 32 * D + 64 * T;
    return extra * sizeof(float) + 512u * 1024u;
}

static void block_fwd_tape(
    const X15Weights* w, const X15BlockLayout* bl, const float* x, float* y_out,
    size_t T, int ablation_mode, const X15Ops* ops, X15BlockTape* c, float* S_tmp, X15Profile* prof
) {
    size_t D = w->cfg.d_model, H = w->cfg.n_heads, hd = D / H, win = w->cfg.window;
    size_t eff_w = (win < T) ? win : T;
    size_t Hkv = w->cfg.n_kv_heads, K = w->cfg.d_kv, TK = Hkv * K;
    size_t E = w->cfg.n_experts, F = w->cfg.d_ff;
    const float* p = w->params;

    memcpy(c->x_in, x, T * D * sizeof(float));
    double t0 = prof ? x15_now_ms() : 0.0;
    ops->rmsnorm_fwd(x, p + bl->norm1.offset, c->n1, c->ir1, T, D, w->cfg.eps);
    if (prof) prof->norm_ms += x15_now_ms() - t0;

    t0 = prof ? x15_now_ms() : 0.0;
    ops->gemm_nt(c->n1, p + bl->wq.offset, NULL, c->q_raw, T, D, D, 0);
    ops->gemm_nt(c->n1, p + bl->wk.offset, NULL, c->k_raw, T, D, D, 0);
    ops->gemm_nt(c->n1, p + bl->wv.offset, NULL, c->v, T, D, D, 0);
    if (prof) prof->gemm_ms += x15_now_ms() - t0;

    t0 = prof ? x15_now_ms() : 0.0;
    ops->rmsnorm_fwd(c->q_raw, p + bl->q_norm.offset, c->q_n, c->q_ir, T * H, hd, w->cfg.eps);
    ops->rmsnorm_fwd(c->k_raw, p + bl->k_norm.offset, c->k_n, c->k_ir, T * H, hd, w->cfg.eps);
    if (prof) prof->norm_ms += x15_now_ms() - t0;

    /* Vectorized O(T) Windowed Causal RoPE Attention */
    t0 = prof ? x15_now_ms() : 0.0;
    x15_rope_apply(c->q_n, c->qr, w->rope_cos, w->rope_sin, T, D, H, 0);
    x15_rope_apply(c->k_n, c->kr, w->rope_cos, w->rope_sin, T, D, H, 0);
    float scale = 1.0f / sqrtf((float)hd);
    memset(c->ctx, 0, T * D * sizeof(float));
    for (size_t h = 0; h < H; ++h) {
        float* ph = c->probs + h * T * eff_w;
        for (size_t i = 0; i < T; ++i) {
            size_t j0 = (i + 1 > eff_w) ? (i + 1 - eff_w) : 0;
            size_t wlen = i + 1 - j0;
            const float* qi = c->qr + i * D + h * hd;
            float* prow = ph + i * eff_w;
            for (size_t j = j0; j <= i; ++j) {
                prow[j - j0] = ops->dot_f32(qi, c->kr + j * D + h * hd, hd) * scale;
            }
            softmax_row(prow, wlen);
            float* ci = c->ctx + i * D + h * hd;
            for (size_t j = j0; j <= i; ++j) {
                ops->axpy_f32(ci, c->v + j * D + h * hd, prow[j - j0], hd);
            }
        }
    }
    if (prof) prof->win_attn_ms += x15_now_ms() - t0;

    t0 = prof ? x15_now_ms() : 0.0;
    ops->gemm_nt(c->ctx, p + bl->wo.offset, NULL, c->attn_out, T, D, D, 0);
    ops->gemm_nt(c->n1, p + bl->mk_q.offset, NULL, c->mk_qr, T, D, TK, 0);
    ops->gemm_nt(c->n1, p + bl->mk_k.offset, NULL, c->mk_kr, T, D, TK, 0);
    ops->gemm_nt(c->n1, p + bl->mk_v.offset, NULL, c->mk_v, T, D, TK, 0);
    ops->gemm_nt(c->n1, p + bl->mk_g.offset, NULL, c->mk_g, T, D, 2 * Hkv, 0);
    if (prof) prof->gemm_ms += x15_now_ms() - t0;

    /* Multi-head Fast Delta-KV */
    t0 = prof ? x15_now_ms() : 0.0;
    for (size_t kh = 0; kh < Hkv; ++kh) {
        memset(S_tmp, 0, K * K * sizeof(float));
        float* Sp_head = c->mk_S_prev + kh * T * K * K;
        for (size_t t = 0; t < T; ++t) {
            const float* qrt = c->mk_qr + t * TK + kh * K;
            const float* krt = c->mk_kr + t * TK + kh * K;
            float* qt = c->mk_q + t * TK + kh * K;
            float* kt = c->mk_k + t * TK + kh * K;
            const float* vt = c->mk_v + t * TK + kh * K;
            float nq = sqrtf(ops->dot_f32(qrt, qrt, K) + 1e-6f);
            float nk = sqrtf(ops->dot_f32(krt, krt, K) + 1e-6f);
            c->mk_nq[kh * T + t] = nq; c->mk_nk[kh * T + t] = nk;
            float inv_q = 1.0f / nq, inv_k = 1.0f / nk;
            for (size_t j = 0; j < K; ++j) { qt[j] = qrt[j] * inv_q; kt[j] = krt[j] * inv_k; }
            float s0 = x15_sigmoid(c->mk_g[t * 2 * Hkv + 2 * kh + 0]);
            float beta = x15_sigmoid(c->mk_g[t * 2 * Hkv + 2 * kh + 1]);
            float lam = 0.5f + 0.49f * s0;
            c->mk_sig0[kh * T + t] = s0;
            c->mk_lam[kh * T + t] = lam;
            c->mk_beta[kh * T + t] = beta;
            memcpy(Sp_head + t * K * K, S_tmp, K * K * sizeof(float));
            float* et = c->mk_e + t * TK + kh * K;
            for (size_t i = 0; i < K; ++i) et[i] = vt[i] - ops->dot_f32(S_tmp + i * K, kt, K);
            for (size_t i = 0; i < K; ++i) {
                float* Si = S_tmp + i * K;
                float bei = beta * et[i];
                for (size_t j = 0; j < K; ++j) Si[j] = lam * Si[j] + bei * kt[j];
            }
            float* yr = c->mk_y_raw + t * TK + kh * K;
            float* ye = c->mk_y + t * TK + kh * K;
            for (size_t i = 0; i < K; ++i) yr[i] = ops->dot_f32(S_tmp + i * K, qt, K);
            if (ablation_mode == 1) memset(ye, 0, K * sizeof(float));
            else if (ablation_mode == 2) {
                for (size_t i = 0; i < K; ++i) ye[i] = yr[(i + 1) % K];
            } else memcpy(ye, yr, K * sizeof(float));
        }
    }
    if (prof) prof->mh_deltakv_ms += x15_now_ms() - t0;

    t0 = prof ? x15_now_ms() : 0.0;
    ops->gemm_nt(c->mk_y, p + bl->mk_o.offset, NULL, c->mk_out, T, TK, D, 0);
    if (prof) prof->gemm_ms += x15_now_ms() - t0;

    for (size_t i = 0; i < T * D; ++i) c->mid[i] = x[i] + c->attn_out[i] + c->mk_out[i];
    t0 = prof ? x15_now_ms() : 0.0;
    ops->rmsnorm_fwd(c->mid, p + bl->norm2.offset, c->n2, c->ir2, T, D, w->cfg.eps);
    if (prof) prof->norm_ms += x15_now_ms() - t0;

    /* Centroid-routed soft SwiGLU MoE */
    t0 = prof ? x15_now_ms() : 0.0;
    float rscale = 1.0f / sqrtf((float)D);
    ops->gemm_nt(c->n2, p + bl->centroids.offset, NULL, c->rprob, T, D, E, 0);
    for (size_t t = 0; t < T; ++t) {
        for (size_t e = 0; e < E; ++e) c->rprob[t * E + e] *= rscale;
        softmax_row(c->rprob + t * E, E);
    }
    memcpy(y_out, c->mid, T * D * sizeof(float));
    for (size_t e = 0; e < E; ++e) {
        float* fge = c->fg + e * T * F;
        float* fue = c->fu + e * T * F;
        float* fhe = c->fh + e * T * F;
        float* fee = c->fe + e * T * D;
        ops->gemm_nt(c->n2, p + bl->w_gate.offset + e * F * D, NULL, fge, T, D, F, 0);
        ops->gemm_nt(c->n2, p + bl->w_up.offset + e * F * D, NULL, fue, T, D, F, 0);
        ops->swiglu_fwd(fge, fue, fhe, T * F);
        ops->gemm_nt(fhe, p + bl->w_down.offset + e * D * F, NULL, fee, T, F, D, 0);
        for (size_t t = 0; t < T; ++t) ops->axpy_f32(y_out + t * D, fee + t * D, c->rprob[t * E + e], D);
    }
    if (prof) prof->moe_ms += x15_now_ms() - t0;
}

static X15Status block_bwd_tape(
    const X15Weights* w, const X15BlockLayout* bl, const X15BlockTape* c,
    const float* dy_out, size_t T, int ablation_mode, const X15Ops* ops,
    float* grad, float* dx_out, X15Arena* scratch, X15Profile* prof
) {
    size_t mark = x15_arena_mark(scratch);
    size_t D = w->cfg.d_model, H = w->cfg.n_heads, hd = D / H, win = w->cfg.window;
    size_t eff_w = (win < T) ? win : T;
    size_t Hkv = w->cfg.n_kv_heads, K = w->cfg.d_kv, TK = Hkv * K;
    size_t E = w->cfg.n_experts, F = w->cfg.d_ff;
    const float* p = w->params;

    float* drprob = x15_arena_alloc_f32(scratch, T * E);
    float* drlog = x15_arena_alloc_f32(scratch, T * E);
    float* dfe = x15_arena_alloc_f32(scratch, T * D);
    float* dfh = x15_arena_alloc_f32(scratch, T * F);
    float* dfg = x15_arena_alloc_f32(scratch, T * F);
    float* dfu = x15_arena_alloc_f32(scratch, T * F);
    float* dn2 = x15_arena_alloc_f32(scratch, T * D);
    float* dmid = x15_arena_alloc_f32(scratch, T * D);
    float* dmk_y = x15_arena_alloc_f32(scratch, T * TK);
    float* dmk_yr = x15_arena_alloc_f32(scratch, T * TK);
    float* dmk_qr = x15_arena_alloc_f32(scratch, T * TK);
    float* dmk_kr = x15_arena_alloc_f32(scratch, T * TK);
    float* dmk_v = x15_arena_alloc_f32(scratch, T * TK);
    float* dmk_g = x15_arena_alloc_f32(scratch, T * 2 * Hkv);
    float* dS = x15_arena_alloc_f32(scratch, K * K);
    float* dS_prev = x15_arena_alloc_f32(scratch, K * K);
    float* S_t = x15_arena_alloc_f32(scratch, K * K);
    float* dq_t = x15_arena_alloc_f32(scratch, K);
    float* dk_t = x15_arena_alloc_f32(scratch, K);
    float* de_t = x15_arena_alloc_f32(scratch, K);
    float* dn1 = x15_arena_alloc_f32(scratch, T * D);
    float* dctx = x15_arena_alloc_f32(scratch, T * D);
    float* dqr = x15_arena_alloc_f32(scratch, T * D);
    float* dkr = x15_arena_alloc_f32(scratch, T * D);
    float* dqn = x15_arena_alloc_f32(scratch, T * D);
    float* dkn = x15_arena_alloc_f32(scratch, T * D);
    float* dq = x15_arena_alloc_f32(scratch, T * D);
    float* dk = x15_arena_alloc_f32(scratch, T * D);
    float* dv = x15_arena_alloc_f32(scratch, T * D);
    float* dprob = x15_arena_alloc_f32(scratch, eff_w);
    float* dscore = x15_arena_alloc_f32(scratch, eff_w);
    if (!drprob || !drlog || !dfe || !dfh || !dfg || !dfu || !dn2 || !dmid || !dmk_y || !dmk_yr ||
        !dmk_qr || !dmk_kr || !dmk_v || !dmk_g || !dS || !dS_prev || !S_t || !dq_t || !dk_t || !de_t ||
        !dn1 || !dctx || !dqr || !dkr || !dqn || !dkn || !dq || !dk || !dv || !dprob || !dscore) {
        x15_arena_rewind(scratch, mark);
        return X15_ERR_OOM;
    }

    /* Centroid-routed MoE backward */
    double t0 = prof ? x15_now_ms() : 0.0;
    memset(dn2, 0, T * D * sizeof(float));
    memset(drprob, 0, T * E * sizeof(float));
    for (size_t e = 0; e < E; ++e) {
        const float* fge = c->fg + e * T * F;
        const float* fue = c->fu + e * T * F;
        const float* fhe = c->fh + e * T * F;
        const float* fee = c->fe + e * T * D;
        for (size_t t = 0; t < T; ++t) {
            float pr = c->rprob[t * E + e];
            drprob[t * E + e] = ops->dot_f32(dy_out + t * D, fee + t * D, D);
            for (size_t d = 0; d < D; ++d) dfe[t * D + d] = pr * dy_out[t * D + d];
        }
        ops->gemm_tn(dfe, fhe, grad + bl->w_down.offset + e * D * F, T, D, F, 1);
        ops->gemm_nn(dfe, p + bl->w_down.offset + e * D * F, dfh, T, D, F, 0);
        ops->swiglu_bwd(fge, fue, dfh, dfg, dfu, T * F);
        ops->gemm_tn(dfg, c->n2, grad + bl->w_gate.offset + e * F * D, T, F, D, 1);
        ops->gemm_tn(dfu, c->n2, grad + bl->w_up.offset + e * F * D, T, F, D, 1);
        ops->gemm_nn(dfg, p + bl->w_gate.offset + e * F * D, dn2, T, F, D, 1);
        ops->gemm_nn(dfu, p + bl->w_up.offset + e * F * D, dn2, T, F, D, 1);
    }
    float rscale = 1.0f / sqrtf((float)D);
    for (size_t t = 0; t < T; ++t) {
        float dot = 0.0f;
        for (size_t e = 0; e < E; ++e) dot += c->rprob[t * E + e] * drprob[t * E + e];
        for (size_t e = 0; e < E; ++e) drlog[t * E + e] = c->rprob[t * E + e] * (drprob[t * E + e] - dot) * rscale;
    }
    ops->gemm_tn(drlog, c->n2, grad + bl->centroids.offset, T, E, D, 1);
    ops->gemm_nn(drlog, p + bl->centroids.offset, dn2, T, E, D, 1);
    if (prof) prof->moe_ms += x15_now_ms() - t0;

    memcpy(dmid, dy_out, T * D * sizeof(float));
    ops->rmsnorm_bwd(c->mid, p + bl->norm2.offset, c->ir2, dn2, grad + bl->norm2.offset, dmid, T, D);

    /* Multi-head Delta-KV backward */
    t0 = prof ? x15_now_ms() : 0.0;
    ops->gemm_tn(dmid, c->mk_y, grad + bl->mk_o.offset, T, D, TK, 1);
    ops->gemm_nn(dmid, p + bl->mk_o.offset, dmk_y, T, D, TK, 0);
    if (ablation_mode == 1) memset(dmk_yr, 0, T * TK * sizeof(float));
    else if (ablation_mode == 2) {
        for (size_t t = 0; t < T; ++t) {
            for (size_t kh = 0; kh < Hkv; ++kh) {
                for (size_t i = 0; i < K; ++i) dmk_yr[t * TK + kh * K + (i + 1) % K] = dmk_y[t * TK + kh * K + i];
            }
        }
    } else memcpy(dmk_yr, dmk_y, T * TK * sizeof(float));

    memset(dmk_qr, 0, T * TK * sizeof(float));
    memset(dmk_kr, 0, T * TK * sizeof(float));
    memset(dmk_v, 0, T * TK * sizeof(float));
    memset(dmk_g, 0, T * 2 * Hkv * sizeof(float));
    for (size_t kh = 0; kh < Hkv; ++kh) {
        memset(dS, 0, K * K * sizeof(float));
        const float* Sp_head = c->mk_S_prev + kh * T * K * K;
        for (size_t tt = T; tt > 0; --tt) {
            size_t t = tt - 1;
            const float* dy = dmk_yr + t * TK + kh * K;
            const float* qt = c->mk_q + t * TK + kh * K;
            const float* kt = c->mk_k + t * TK + kh * K;
            const float* et = c->mk_e + t * TK + kh * K;
            const float* Sp = Sp_head + t * K * K;
            float lam = c->mk_lam[kh * T + t], beta = c->mk_beta[kh * T + t], s0 = c->mk_sig0[kh * T + t];
            for (size_t i = 0; i < K; ++i) {
                for (size_t j = 0; j < K; ++j) {
                    S_t[i * K + j] = lam * Sp[i * K + j] + beta * et[i] * kt[j];
                    dS[i * K + j] += dy[i] * qt[j];
                }
            }
            for (size_t j = 0; j < K; ++j) {
                float s = 0.0f;
                for (size_t i = 0; i < K; ++i) s += S_t[i * K + j] * dy[i];
                dq_t[j] = s;
            }
            double dlam = 0.0, dbeta = 0.0;
            for (size_t i = 0; i < K; ++i) {
                float de_i = 0.0f;
                for (size_t j = 0; j < K; ++j) {
                    float dsij = dS[i * K + j];
                    dlam += (double)dsij * Sp[i * K + j];
                    dbeta += (double)dsij * et[i] * kt[j];
                    de_i += dsij * kt[j];
                }
                de_t[i] = beta * de_i;
            }
            for (size_t j = 0; j < K; ++j) {
                float dk_j = 0.0f;
                for (size_t i = 0; i < K; ++i) dk_j += dS[i * K + j] * et[i];
                dk_t[j] = beta * dk_j;
            }
            for (size_t i = 0; i < K; ++i) dmk_v[t * TK + kh * K + i] = de_t[i];
            for (size_t i = 0; i < K; ++i) {
                float dp_i = -de_t[i];
                for (size_t j = 0; j < K; ++j) dS_prev[i * K + j] = lam * dS[i * K + j] + dp_i * kt[j];
            }
            for (size_t j = 0; j < K; ++j) {
                float s = 0.0f;
                for (size_t i = 0; i < K; ++i) s += Sp[i * K + j] * (-de_t[i]);
                dk_t[j] += s;
            }
            float* sw = dS; dS = dS_prev; dS_prev = sw;
            float dot_q = ops->dot_f32(dq_t, qt, K);
            float dot_k = ops->dot_f32(dk_t, kt, K);
            float inv_nq = 1.0f / c->mk_nq[kh * T + t], inv_nk = 1.0f / c->mk_nk[kh * T + t];
            for (size_t j = 0; j < K; ++j) {
                dmk_qr[t * TK + kh * K + j] = (dq_t[j] - dot_q * qt[j]) * inv_nq;
                dmk_kr[t * TK + kh * K + j] = (dk_t[j] - dot_k * kt[j]) * inv_nk;
            }
            dmk_g[t * 2 * Hkv + 2 * kh + 0] = (float)dlam * 0.49f * s0 * (1.0f - s0);
            dmk_g[t * 2 * Hkv + 2 * kh + 1] = (float)dbeta * beta * (1.0f - beta);
        }
    }
    if (prof) prof->mh_deltakv_ms += x15_now_ms() - t0;

    t0 = prof ? x15_now_ms() : 0.0;
    ops->gemm_tn(dmk_qr, c->n1, grad + bl->mk_q.offset, T, TK, D, 1);
    ops->gemm_tn(dmk_kr, c->n1, grad + bl->mk_k.offset, T, TK, D, 1);
    ops->gemm_tn(dmk_v, c->n1, grad + bl->mk_v.offset, T, TK, D, 1);
    ops->gemm_tn(dmk_g, c->n1, grad + bl->mk_g.offset, T, 2 * Hkv, D, 1);
    ops->gemm_nn(dmk_qr, p + bl->mk_q.offset, dn1, T, TK, D, 0);
    ops->gemm_nn(dmk_kr, p + bl->mk_k.offset, dn1, T, TK, D, 1);
    ops->gemm_nn(dmk_v, p + bl->mk_v.offset, dn1, T, TK, D, 1);
    ops->gemm_nn(dmk_g, p + bl->mk_g.offset, dn1, T, 2 * Hkv, D, 1);
    ops->gemm_tn(dmid, c->ctx, grad + bl->wo.offset, T, D, D, 1);
    ops->gemm_nn(dmid, p + bl->wo.offset, dctx, T, D, D, 0);
    if (prof) prof->gemm_ms += x15_now_ms() - t0;

    /* Vectorized O(T) Windowed Causal RoPE Attention backward */
    t0 = prof ? x15_now_ms() : 0.0;
    memset(dqr, 0, T * D * sizeof(float));
    memset(dkr, 0, T * D * sizeof(float));
    memset(dv, 0, T * D * sizeof(float));
    float scale = 1.0f / sqrtf((float)hd);
    for (size_t h = 0; h < H; ++h) {
        const float* ph = c->probs + h * T * eff_w;
        for (size_t i = 0; i < T; ++i) {
            size_t j0 = (i + 1 > eff_w) ? (i + 1 - eff_w) : 0;
            const float* prow = ph + i * eff_w;
            const float* dc_i = dctx + i * D + h * hd;
            float dot_pd = 0.0f;
            for (size_t j = j0; j <= i; ++j) {
                float wt = prow[j - j0];
                float dp = ops->dot_f32(dc_i, c->v + j * D + h * hd, hd);
                dprob[j - j0] = dp;
                dot_pd += wt * dp;
                ops->axpy_f32(dv + j * D + h * hd, dc_i, wt, hd);
            }
            for (size_t j = j0; j <= i; ++j) dscore[j - j0] = prow[j - j0] * (dprob[j - j0] - dot_pd) * scale;
            float* dqi = dqr + i * D + h * hd;
            const float* qi = c->qr + i * D + h * hd;
            for (size_t j = j0; j <= i; ++j) {
                float ds = dscore[j - j0];
                ops->axpy_f32(dqi, c->kr + j * D + h * hd, ds, hd);
                ops->axpy_f32(dkr + j * D + h * hd, qi, ds, hd);
            }
        }
    }
    x15_rope_apply(dqr, dqn, w->rope_cos, w->rope_sin, T, D, H, 1);
    x15_rope_apply(dkr, dkn, w->rope_cos, w->rope_sin, T, D, H, 1);
    if (prof) prof->win_attn_ms += x15_now_ms() - t0;

    memset(dq, 0, T * D * sizeof(float));
    memset(dk, 0, T * D * sizeof(float));
    ops->rmsnorm_bwd(c->q_raw, p + bl->q_norm.offset, c->q_ir, dqn, grad + bl->q_norm.offset, dq, T * H, hd);
    ops->rmsnorm_bwd(c->k_raw, p + bl->k_norm.offset, c->k_ir, dkn, grad + bl->k_norm.offset, dk, T * H, hd);

    t0 = prof ? x15_now_ms() : 0.0;
    ops->gemm_tn(dq, c->n1, grad + bl->wq.offset, T, D, D, 1);
    ops->gemm_tn(dk, c->n1, grad + bl->wk.offset, T, D, D, 1);
    ops->gemm_tn(dv, c->n1, grad + bl->wv.offset, T, D, D, 1);
    ops->gemm_nn(dq, p + bl->wq.offset, dn1, T, D, D, 1);
    ops->gemm_nn(dk, p + bl->wk.offset, dn1, T, D, D, 1);
    ops->gemm_nn(dv, p + bl->wv.offset, dn1, T, D, D, 1);
    if (prof) prof->gemm_ms += x15_now_ms() - t0;

    memcpy(dx_out, dmid, T * D * sizeof(float));
    ops->rmsnorm_bwd(c->x_in, p + bl->norm1.offset, c->ir1, dn1, grad + bl->norm1.offset, dx_out, T, D);
    x15_arena_rewind(scratch, mark);
    return X15_OK;
}

X15Status x15_lm_loss_and_grad(
    const X15Weights* w, const int32_t* tokens, size_t T, size_t loss_start, size_t max_k,
    int ablation_mode, float kl_weight, float conf_weight, float loss_scale,
    X15Backend bk, X15Arena* arena, float* grad_accum, float* out_loss, float* out_exp_steps,
    X15Profile* prof
) {
    if (!w || !tokens || !arena || !grad_accum || !out_loss) return X15_ERR_NULL;
    if (T < 2 || T > w->cfg.max_seq || loss_start >= T) return X15_ERR_BOUNDS;
    const X15Ops* ops = x15_ops_select(bk);
    size_t D = w->cfg.d_model, K = w->cfg.d_kv, V = w->cfg.vocab_size;
    size_t K_max = (max_k == 0) ? w->cfg.max_thought_steps : max_k;
    if (K_max > w->cfg.max_thought_steps) K_max = w->cfg.max_thought_steps;

    size_t mark = x15_arena_mark(arena);
    float* h_emb = x15_arena_alloc_f32(arena, T * D);
    float* h_conv = x15_arena_alloc_f32(arena, T * D);
    float* h0 = x15_arena_alloc_f32(arena, T * D);
    float* h_stem = x15_arena_alloc_f32(arena, T * D);
    float* h_mix = x15_arena_alloc_f32(arena, T * D);
    float* nf = x15_arena_alloc_f32(arena, T * D);
    float* irf = x15_arena_alloc_f32(arena, T);
    float* raw_logits = x15_arena_alloc_f32(arena, T * V);
    float* logits = x15_arena_alloc_f32(arena, T * V);
    float* dlogits = x15_arena_alloc_f32(arena, T * V);
    float* draw = x15_arena_alloc_f32(arena, T * V);
    float* conf = x15_arena_alloc_f32(arena, T);
    float* dconf = x15_arena_alloc_f32(arena, T);
    float* S_tmp = x15_arena_alloc_f32(arena, K * K);
    X15BlockTape stem_tape;
    if (!h_emb || !h_conv || !h0 || !h_stem || !h_mix || !nf || !irf || !raw_logits || !logits ||
        !dlogits || !draw || !conf || !dconf || !S_tmp || !alloc_block_tape(&stem_tape, &w->cfg, T, arena)) {
        x15_arena_rewind(arena, mark); return X15_ERR_OOM;
    }

    X15BlockTape th_tapes[X15_MAX_THOUGHT_STEPS];
    float *th_in[X15_MAX_THOUGHT_STEPS], *th_next[X15_MAX_THOUGHT_STEPS], *th_pool[X15_MAX_THOUGHT_STEPS];
    float *th_sig[X15_MAX_THOUGHT_STEPS], *th_lam[X15_MAX_THOUGHT_STEPS], *th_ph[X15_MAX_THOUGHT_STEPS], *th_rem[X15_MAX_THOUGHT_STEPS];
    for (size_t k = 0; k < K_max; ++k) {
        th_in[k] = x15_arena_alloc_f32(arena, T * D);
        th_next[k] = x15_arena_alloc_f32(arena, T * D);
        th_pool[k] = x15_arena_alloc_f32(arena, T * D);
        th_sig[k] = x15_arena_alloc_f32(arena, T);
        th_lam[k] = x15_arena_alloc_f32(arena, T);
        th_ph[k] = x15_arena_alloc_f32(arena, T);
        th_rem[k] = x15_arena_alloc_f32(arena, T);
        if (!th_in[k] || !th_next[k] || !th_pool[k] || !th_sig[k] || !th_lam[k] || !th_ph[k] || !th_rem[k] ||
            !alloc_block_tape(&th_tapes[k], &w->cfg, T, arena)) {
            x15_arena_rewind(arena, mark); return X15_ERR_OOM;
        }
    }

    const float* emb = w->params + w->layout.byte_emb.offset;
    for (size_t t = 0; t < T; ++t) {
        int tok = tokens[t];
        if (tok < 0) tok = 0;
        if ((uint32_t)tok >= V) tok = (int)V - 1;
        memcpy(h_emb + t * D, emb + (size_t)tok * D, D * sizeof(float));
    }
    double tc = prof ? x15_now_ms() : 0.0;
    x15_causal_conv1d_fwd(h_emb, w->params + w->layout.conv3_w.offset, w->params + w->layout.conv3_b.offset,
                          h_conv, T, D, 3, w->cfg.conv_groups, 0);
    x15_causal_conv1d_fwd(h_emb, w->params + w->layout.conv5_w.offset, w->params + w->layout.conv5_b.offset,
                          h_conv, T, D, 5, w->cfg.conv_groups, 1);
    ops->silu_fwd(h_conv, h0, T * D);
    for (size_t i = 0; i < T * D; ++i) h0[i] += h_emb[i];
    if (prof) prof->conv_ms += x15_now_ms() - tc;

    block_fwd_tape(w, &w->layout.stem, h0, h_stem, T, ablation_mode, ops, &stem_tape, S_tmp, prof);

    /* Per-position causal PonderNet forward */
    const float* h_cur = h_stem;
    memset(h_mix, 0, T * D * sizeof(float));
    float* rem_cur = x15_arena_alloc_f32(arena, T);
    float* pref_sum = x15_arena_alloc_f32(arena, D);
    if (!rem_cur || !pref_sum) { x15_arena_rewind(arena, mark); return X15_ERR_OOM; }
    for (size_t t = 0; t < T; ++t) rem_cur[t] = 1.0f;
    float exp_steps_sum = 0.0f;
    const float* hw = w->params + w->layout.halt_w.offset;
    float hb = w->params[w->layout.halt_b.offset];

    for (size_t k = 0; k < K_max; ++k) {
        const float* semb = w->params + w->layout.step_emb.offset + k * D;
        for (size_t t = 0; t < T; ++t) {
            for (size_t d = 0; d < D; ++d) {
                th_in[k][t * D + d] = h_cur[t * D + d] + 0.25f * h_stem[t * D + d] + semb[d];
            }
        }
        block_fwd_tape(w, &w->layout.thought, th_in[k], th_next[k], T, ablation_mode, ops, &th_tapes[k], S_tmp, prof);
        double th0 = prof ? x15_now_ms() : 0.0;
        memset(pref_sum, 0, D * sizeof(float));
        int force_stop = (k + 1 == K_max);
        for (size_t t = 0; t < T; ++t) {
            th_rem[k][t] = rem_cur[t];
            const float* hn_t = th_next[k] + t * D;
            float* tp_t = th_pool[k] + t * D;
            float inv_tp1 = 1.0f / (float)(t + 1);
            for (size_t d = 0; d < D; ++d) { pref_sum[d] += hn_t[d]; tp_t[d] = pref_sum[d] * inv_tp1; }
            float hl = hb + ops->dot_f32(tp_t, hw, D);
            th_sig[k][t] = x15_sigmoid(hl);
            th_lam[k][t] = force_stop ? 1.0f : th_sig[k][t];
            th_ph[k][t] = rem_cur[t] * th_lam[k][t];
            rem_cur[t] *= (1.0f - th_lam[k][t]);
            ops->axpy_f32(h_mix + t * D, hn_t, th_ph[k][t], D);
            exp_steps_sum += th_ph[k][t] * (float)(k + 1);
        }
        if (prof) prof->halt_ms += x15_now_ms() - th0;
        h_cur = th_next[k];
    }

    ops->rmsnorm_fwd(h_mix, w->params + w->layout.final_norm.offset, nf, irf, T, D, w->cfg.eps);
    ops->gemm_nt(nf, w->params + w->layout.lm_head_w.offset, w->params + w->layout.lm_head_b.offset, raw_logits, T, D, V, 0);

    const float* cw = w->params + w->layout.conf_w.offset;
    float cb = w->params[w->layout.conf_b.offset];
    for (size_t t = 0; t < T; ++t) {
        float cf = x15_sigmoid(ops->dot_f32(nf + t * D, cw, D) + cb);
        conf[t] = cf;
        float sc = 0.75f + 0.5f * cf;
        for (size_t j = 0; j < V; ++j) logits[t * V + j] = raw_logits[t * V + j] * sc;
    }

    double t0 = prof ? x15_now_ms() : 0.0;
    memset(dlogits, 0, T * V * sizeof(float));
    memset(dconf, 0, T * sizeof(float));
    size_t start_pos = (loss_start > 0) ? (loss_start - 1) : 0;
    size_t n_sup = (T - 1) - start_pos;
    float inv_sup = (n_sup > 0) ? (loss_scale / (float)n_sup) : 0.0f;
    float total_loss = 0.0f;
    for (size_t pos = start_pos; pos < T - 1; ++pos) {
        int tgt = tokens[pos + 1];
        if (tgt < 0) tgt = 0;
        if ((uint32_t)tgt >= V) tgt = (int)V - 1;
        total_loss += x15_cross_entropy_grad(logits + pos * V, V, tgt, dlogits + pos * V, inv_sup);
        if (conf_weight > 0.0f) {
            int argm = 0;
            for (size_t j = 1; j < V; ++j) if (logits[pos * V + j] > logits[pos * V + argm]) argm = (int)j;
            float y_corr = (argm == tgt) ? 1.0f : 0.0f;
            float p_c = conf[pos];
            if (p_c < 1e-6f) p_c = 1e-6f;
            if (p_c > 1.0f - 1e-6f) p_c = 1.0f - 1e-6f;
            float w_c = conf_weight * inv_sup;
            total_loss += -w_c * (y_corr * logf(p_c) + (1.0f - y_corr) * logf(1.0f - p_c));
            dconf[pos] += w_c * (p_c - y_corr) / (p_c * (1.0f - p_c));
        }
    }
    if (prof) prof->loss_ms += x15_now_ms() - t0;

    float* dnf = x15_arena_alloc_f32(arena, T * D);
    float* dh_mix = x15_arena_alloc_f32(arena, T * D);
    float* dh_stem = x15_arena_alloc_f32(arena, T * D);
    float* dh_cur = x15_arena_alloc_f32(arena, T * D);
    float* dh_next = x15_arena_alloc_f32(arena, T * D);
    float* dh_in = x15_arena_alloc_f32(arena, T * D);
    float* dpref_acc = x15_arena_alloc_f32(arena, D);
    float* dh0 = x15_arena_alloc_f32(arena, T * D);
    float* dh_conv = x15_arena_alloc_f32(arena, T * D);
    float* dh_emb = x15_arena_alloc_f32(arena, T * D);
    float* dp_halt[X15_MAX_THOUGHT_STEPS];
    float* drem_next = x15_arena_alloc_f32(arena, T);
    for (size_t k = 0; k < K_max; ++k) {
        dp_halt[k] = x15_arena_alloc_f32(arena, T);
        if (!dp_halt[k]) { x15_arena_rewind(arena, mark); return X15_ERR_OOM; }
    }
    if (!dnf || !dh_mix || !dh_stem || !dh_cur || !dh_next || !dh_in || !dpref_acc ||
        !dh0 || !dh_conv || !dh_emb || !drem_next) {
        x15_arena_rewind(arena, mark); return X15_ERR_OOM;
    }

    /* Confidence temperature scaling backward */
    memset(dnf, 0, T * D * sizeof(float));
    for (size_t t = 0; t < T; ++t) {
        float cf = conf[t];
        float sc = 0.75f + 0.5f * cf;
        float dsc = ops->dot_f32(dlogits + t * V, raw_logits + t * V, V);
        float dcl = (dconf[t] + 0.5f * dsc) * cf * (1.0f - cf);
        grad_accum[w->layout.conf_b.offset] += dcl;
        ops->axpy_f32(grad_accum + w->layout.conf_w.offset, nf + t * D, dcl, D);
        ops->axpy_f32(dnf + t * D, cw, dcl, D);
        for (size_t j = 0; j < V; ++j) draw[t * V + j] = dlogits[t * V + j] * sc;
    }

    ops->gemm_tn(draw, nf, grad_accum + w->layout.lm_head_w.offset, T, V, D, 1);
    float* glmb = grad_accum + w->layout.lm_head_b.offset;
    for (size_t t = 0; t < T; ++t) for (size_t j = 0; j < V; ++j) glmb[j] += draw[t * V + j];
    ops->gemm_nn(draw, w->params + w->layout.lm_head_w.offset, dnf, T, V, D, 1);
    memset(dh_mix, 0, T * D * sizeof(float));
    ops->rmsnorm_bwd(h_mix, w->params + w->layout.final_norm.offset, irf, dnf,
                     grad_accum + w->layout.final_norm.offset, dh_mix, T, D);

    /* Per-position causal PonderNet backward */
    for (size_t k = 0; k < K_max; ++k) {
        for (size_t t = 0; t < T; ++t) {
            dp_halt[k][t] = ops->dot_f32(dh_mix + t * D, th_next[k] + t * D, D);
        }
    }
    if (kl_weight > 0.0f && K_max > 1) {
        float kl_eff = kl_weight * loss_scale / (float)T;
        for (size_t t = 0; t < T; ++t) {
            float pr = 1.0f;
            for (size_t k = 0; k < K_max; ++k) {
                float prior = (k + 1 == K_max) ? pr : (pr * 0.5f);
                if (prior < 1e-6f) prior = 1e-6f;
                pr -= prior;
                float pk = (th_ph[k][t] < 1e-6f) ? 1e-6f : th_ph[k][t];
                total_loss += kl_eff * pk * logf(pk / prior);
                dp_halt[k][t] += kl_eff * (logf(pk / prior) + 1.0f);
            }
        }
    }

    memset(dh_stem, 0, T * D * sizeof(float));
    memset(dh_cur, 0, T * D * sizeof(float));
    memset(drem_next, 0, T * sizeof(float));
    for (size_t kk = K_max; kk > 0; --kk) {
        size_t k = kk - 1;
        for (size_t t = 0; t < T; ++t) {
            for (size_t d = 0; d < D; ++d) {
                dh_next[t * D + d] = dh_cur[t * D + d] + th_ph[k][t] * dh_mix[t * D + d];
            }
        }
        if (k + 1 < K_max) {
            memset(dpref_acc, 0, D * sizeof(float));
            for (size_t tt = T; tt > 0; --tt) {
                size_t t = tt - 1;
                float dlam = th_rem[k][t] * (dp_halt[k][t] - drem_next[t]);
                drem_next[t] = dp_halt[k][t] * th_lam[k][t] + drem_next[t] * (1.0f - th_lam[k][t]);
                float dhl = dlam * th_sig[k][t] * (1.0f - th_sig[k][t]);
                grad_accum[w->layout.halt_b.offset] += dhl;
                ops->axpy_f32(grad_accum + w->layout.halt_w.offset, th_pool[k] + t * D, dhl, D);
                ops->axpy_f32(dpref_acc, hw, dhl / (float)(t + 1), D);
                ops->axpy_f32(dh_next + t * D, dpref_acc, 1.0f, D);
            }
        } else {
            for (size_t t = 0; t < T; ++t) drem_next[t] = dp_halt[k][t];
        }
        X15Status st = block_bwd_tape(w, &w->layout.thought, &th_tapes[k], dh_next, T, ablation_mode,
                                      ops, grad_accum, dh_in, arena, prof);
        if (st != X15_OK) { x15_arena_rewind(arena, mark); return st; }
        float* gse = grad_accum + w->layout.step_emb.offset + k * D;
        for (size_t t = 0; t < T; ++t) {
            ops->axpy_f32(gse, dh_in + t * D, 1.0f, D);
            ops->axpy_f32(dh_stem + t * D, dh_in + t * D, 0.25f, D);
        }
        memcpy(dh_cur, dh_in, T * D * sizeof(float));
    }
    for (size_t i = 0; i < T * D; ++i) dh_stem[i] += dh_cur[i];
    X15Status st = block_bwd_tape(w, &w->layout.stem, &stem_tape, dh_stem, T, ablation_mode,
                                  ops, grad_accum, dh0, arena, prof);
    if (st != X15_OK) { x15_arena_rewind(arena, mark); return st; }

    /* Causal conv stem backward */
    tc = prof ? x15_now_ms() : 0.0;
    memcpy(dh_emb, dh0, T * D * sizeof(float));
    ops->silu_bwd(h_conv, dh0, dh_conv, T * D);
    x15_causal_conv1d_bwd(h_emb, w->params + w->layout.conv3_w.offset, dh_conv,
                          dh_emb, grad_accum + w->layout.conv3_w.offset, grad_accum + w->layout.conv3_b.offset,
                          T, D, 3, w->cfg.conv_groups);
    x15_causal_conv1d_bwd(h_emb, w->params + w->layout.conv5_w.offset, dh_conv,
                          dh_emb, grad_accum + w->layout.conv5_w.offset, grad_accum + w->layout.conv5_b.offset,
                          T, D, 5, w->cfg.conv_groups);
    if (prof) prof->conv_ms += x15_now_ms() - tc;

    float* ge = grad_accum + w->layout.byte_emb.offset;
    for (size_t t = 0; t < T; ++t) {
        int tok = tokens[t];
        if (tok < 0) tok = 0;
        if ((uint32_t)tok >= V) tok = (int)V - 1;
        ops->axpy_f32(ge + (size_t)tok * D, dh_emb + t * D, 1.0f, D);
    }

    x15_arena_rewind(arena, mark);
    *out_loss = total_loss;
    if (out_exp_steps) *out_exp_steps = exp_steps_sum / (float)T;
    if (prof) prof->steps++;
    return X15_OK;
}

/* ---------------------------------------------------------------------------
 * X15M v1 resumable binary format (weights + AdamW m/v + RNG + cursor + FNV-1a64)
 * ------------------------------------------------------------------------- */
typedef struct X15MHeader {
    char magic[4];
    uint32_t version;
    X15Config cfg;
    uint64_t total_params;
    int64_t opt_step;
    int64_t total_steps;
    uint64_t data_cursor;
    uint64_t rng_s0;
    uint64_t rng_s1;
    int32_t rng_has_spare;
    int32_t reserved;
    double rng_spare;
} X15MHeader;

X15Status x15_save_x15m(const X15Model* m, const char* path) {
    if (!m || !m->w.params || !m->m_opt || !m->v_opt || !path) return X15_ERR_NULL;
    FILE* f = fopen(path, "wb");
    if (!f) return X15_ERR_IO;
    X15MHeader hdr; memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "X15M", 4);
    hdr.version = 1;
    hdr.cfg = m->w.cfg;
    hdr.total_params = (uint64_t)m->w.layout.total_params;
    hdr.opt_step = m->opt_step;
    hdr.total_steps = m->total_steps;
    hdr.data_cursor = m->data_cursor;
    hdr.rng_s0 = m->rng.s[0];
    hdr.rng_s1 = m->rng.s[1];
    hdr.rng_has_spare = m->rng.has_spare;
    hdr.rng_spare = m->rng.spare;

    size_t nbytes = m->w.layout.total_params * sizeof(float);
    uint64_t chk = x15_fnv1a64(&hdr, sizeof(hdr), 0);
    chk = x15_fnv1a64(m->w.params, nbytes, chk);
    chk = x15_fnv1a64(m->m_opt, nbytes, chk);
    chk = x15_fnv1a64(m->v_opt, nbytes, chk);

    int ok = fwrite(&hdr, sizeof(hdr), 1, f) == 1 &&
             fwrite(m->w.params, 1, nbytes, f) == nbytes &&
             fwrite(m->m_opt, 1, nbytes, f) == nbytes &&
             fwrite(m->v_opt, 1, nbytes, f) == nbytes &&
             fwrite(&chk, sizeof(chk), 1, f) == 1;
    fclose(f);
    return ok ? X15_OK : X15_ERR_IO;
}

static X15Status read_x15m_impl(X15Model* m, X15Weights* w_only, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return X15_ERR_IO;
    X15MHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, "X15M", 4) != 0) {
        fclose(f); return X15_ERR_MAGIC;
    }
    if (hdr.version != 1) { fclose(f); return X15_ERR_CORRUPT; }
    X15Status st = x15_validate_cfg(&hdr.cfg);
    if (st != X15_OK) { fclose(f); return st; }
    X15Layout lay = x15_build_layout(&hdr.cfg);
    if (hdr.total_params != (uint64_t)lay.total_params) { fclose(f); return X15_ERR_CORRUPT; }
    size_t n = lay.total_params, nbytes = n * sizeof(float);

    float* pbuf = (float*)x15_aligned_alloc(nbytes, X15_ALIGN);
    float* mbuf = (float*)x15_aligned_alloc(nbytes, X15_ALIGN);
    float* vbuf = (float*)x15_aligned_alloc(nbytes, X15_ALIGN);
    uint64_t fchk = 0;
    if (!pbuf || !mbuf || !vbuf) {
        x15_aligned_free(pbuf); x15_aligned_free(mbuf); x15_aligned_free(vbuf);
        fclose(f); return X15_ERR_OOM;
    }
    int rok = fread(pbuf, 1, nbytes, f) == nbytes &&
              fread(mbuf, 1, nbytes, f) == nbytes &&
              fread(vbuf, 1, nbytes, f) == nbytes &&
              fread(&fchk, sizeof(fchk), 1, f) == 1;
    fclose(f);
    if (!rok) {
        x15_aligned_free(pbuf); x15_aligned_free(mbuf); x15_aligned_free(vbuf);
        return X15_ERR_CORRUPT;
    }
    uint64_t chk = x15_fnv1a64(&hdr, sizeof(hdr), 0);
    chk = x15_fnv1a64(pbuf, nbytes, chk);
    chk = x15_fnv1a64(mbuf, nbytes, chk);
    chk = x15_fnv1a64(vbuf, nbytes, chk);
    if (chk != fchk || !x15_all_finite_f32(pbuf, n)) {
        x15_aligned_free(pbuf); x15_aligned_free(mbuf); x15_aligned_free(vbuf);
        return X15_ERR_CORRUPT;
    }
    if (m) {
        st = x15_model_init(m, &hdr.cfg, 0);
        if (st == X15_OK) {
            memcpy(m->w.params, pbuf, nbytes);
            memcpy(m->m_opt, mbuf, nbytes);
            memcpy(m->v_opt, vbuf, nbytes);
            m->opt_step = hdr.opt_step;
            m->total_steps = hdr.total_steps;
            m->data_cursor = hdr.data_cursor;
            m->rng.s[0] = hdr.rng_s0; m->rng.s[1] = hdr.rng_s1;
            m->rng.has_spare = hdr.rng_has_spare; m->rng.spare = hdr.rng_spare;
        }
    } else if (w_only) {
        st = x15_weights_init(w_only, &hdr.cfg, 0);
        if (st == X15_OK) memcpy(w_only->params, pbuf, nbytes);
    }
    x15_aligned_free(pbuf); x15_aligned_free(mbuf); x15_aligned_free(vbuf);
    return st;
}

X15Status x15_load_x15m(X15Model* m, const char* path) { return m && path ? read_x15m_impl(m, NULL, path) : X15_ERR_NULL; }
X15Status x15_load_x15m_weights_only(X15Weights* w, const char* path) { return w && path ? read_x15m_impl(NULL, w, path) : X15_ERR_NULL; }
