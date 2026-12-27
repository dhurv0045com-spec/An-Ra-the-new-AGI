/* Xavier Musk — Zero-alloc C17 sequence transformer (forward, exact BPTT, X12S & XMSK). */
#include "musk_seq.h"
#include "musk_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float mseq_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

MuskSeqConfig musk_seq_default_cfg(void) {
    MuskSeqConfig c;
    c.vocab_size = 260;
    c.d_model = 64;
    c.n_heads = 4;
    c.d_kv = 16;
    c.d_ff = 128;
    c.max_thought_steps = 3;
    c.max_seq = 320;
    c.eps = 1e-5f;
    return c;
}

MuskStatus musk_seq_validate_cfg(const MuskSeqConfig* c) {
    if (!c) return MUSK_ERR_NULL;
    if (c->vocab_size < 2 || c->vocab_size > 262144u) return MUSK_ERR_SHAPE;
    if (c->d_model < 4 || c->d_model > 16384u) return MUSK_ERR_SHAPE;
    if (c->n_heads == 0 || (c->d_model % c->n_heads) != 0) return MUSK_ERR_SHAPE;
    uint32_t hd = c->d_model / c->n_heads;
    if (hd < 2 || (hd % 2) != 0) return MUSK_ERR_SHAPE;
    if (c->d_kv == 0 || c->d_kv > 2048u) return MUSK_ERR_SHAPE;
    if (c->d_ff == 0 || c->d_ff > 65536u) return MUSK_ERR_SHAPE;
    if (c->max_thought_steps == 0 || c->max_thought_steps > 32u) return MUSK_ERR_SHAPE;
    if (c->max_seq == 0 || c->max_seq > 16384u) return MUSK_ERR_SHAPE;
    if (!isfinite(c->eps) || c->eps <= 0.0f) return MUSK_ERR_NAN;
    return MUSK_OK;
}

static MuskSpan alloc_span(size_t* off, size_t n) {
    MuskSpan s;
    s.offset = *off;
    s.size = n;
    *off += n;
    return s;
}

MuskSeqLayout musk_seq_build_layout(const MuskSeqConfig* cfg) {
    MuskSeqLayout L;
    memset(&L, 0, sizeof(L));
    size_t off = 0;
    size_t D = cfg->d_model, K = cfg->d_kv, F = cfg->d_ff, V = cfg->vocab_size;
    L.byte_emb = alloc_span(&off, V * D);
    MuskBlockLayout* blks[2] = { &L.stem, &L.thought };
    for (int bi = 0; bi < 2; ++bi) {
        MuskBlockLayout* b = blks[bi];
        b->norm1 = alloc_span(&off, D);
        b->wq = alloc_span(&off, D * D);
        b->wk = alloc_span(&off, D * D);
        b->wv = alloc_span(&off, D * D);
        b->wo = alloc_span(&off, D * D);
        b->mk_q = alloc_span(&off, K * D);
        b->mk_k = alloc_span(&off, K * D);
        b->mk_v = alloc_span(&off, K * D);
        b->mk_g = alloc_span(&off, 2 * D);
        b->mk_o = alloc_span(&off, D * K);
        b->norm2 = alloc_span(&off, D);
        b->w_gate = alloc_span(&off, F * D);
        b->w_up = alloc_span(&off, F * D);
        b->w_down = alloc_span(&off, D * F);
    }
    L.step_emb = alloc_span(&off, (size_t)cfg->max_thought_steps * D);
    L.halt_w = alloc_span(&off, D);
    L.halt_b = alloc_span(&off, 1);
    L.final_norm = alloc_span(&off, D);
    L.lm_head_w = alloc_span(&off, V * D);
    L.lm_head_b = alloc_span(&off, V);
    L.total_params = off;
    return L;
}

static void init_rope(MuskSeqWeights* w) {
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

static void init_span_normal(float* base, MuskSpan s, float sd, MuskRng* rng) {
    for (size_t i = 0; i < s.size; ++i) base[s.offset + i] = (float)musk_rng_normal01(rng) * sd;
}

static void init_span_ones(float* base, MuskSpan s) {
    for (size_t i = 0; i < s.size; ++i) base[s.offset + i] = 1.0f;
}

MuskStatus musk_seq_weights_init(MuskSeqWeights* w, const MuskSeqConfig* cfg, uint64_t seed) {
    MuskStatus st = musk_seq_validate_cfg(cfg);
    if (st != MUSK_OK || !w) return w ? st : MUSK_ERR_NULL;
    memset(w, 0, sizeof(*w));
    w->cfg = *cfg;
    w->layout = musk_seq_build_layout(cfg);
    size_t hd = cfg->d_model / cfg->n_heads;
    size_t half = hd / 2;
    w->params = (float*)musk_aligned_alloc(w->layout.total_params * sizeof(float), MUSK_ALIGN);
    w->rope_cos = (float*)musk_aligned_alloc((size_t)cfg->max_seq * half * sizeof(float), MUSK_ALIGN);
    w->rope_sin = (float*)musk_aligned_alloc((size_t)cfg->max_seq * half * sizeof(float), MUSK_ALIGN);
    if (!w->params || !w->rope_cos || !w->rope_sin) {
        musk_seq_weights_free(w);
        return MUSK_ERR_OOM;
    }
    memset(w->params, 0, w->layout.total_params * sizeof(float));
    init_rope(w);
    if (seed != 0) {
        MuskRng rng;
        musk_rng_seed(&rng, seed);
        float sd_d = 1.0f / sqrtf((float)cfg->d_model);
        float sd_k = 1.0f / sqrtf((float)cfg->d_kv);
        float sd_f = 1.0f / sqrtf((float)cfg->d_ff);
        init_span_normal(w->params, w->layout.byte_emb, 0.08f, &rng);
        const MuskBlockLayout* blks[2] = { &w->layout.stem, &w->layout.thought };
        for (int bi = 0; bi < 2; ++bi) {
            const MuskBlockLayout* b = blks[bi];
            init_span_ones(w->params, b->norm1);
            init_span_normal(w->params, b->wq, sd_d * 0.7f, &rng);
            init_span_normal(w->params, b->wk, sd_d * 0.7f, &rng);
            init_span_normal(w->params, b->wv, sd_d * 0.7f, &rng);
            init_span_normal(w->params, b->wo, sd_d * 0.35f, &rng);
            init_span_normal(w->params, b->mk_q, sd_d * 0.7f, &rng);
            init_span_normal(w->params, b->mk_k, sd_d * 0.7f, &rng);
            init_span_normal(w->params, b->mk_v, sd_d * 0.7f, &rng);
            init_span_normal(w->params, b->mk_g, sd_d * 0.5f, &rng);
            init_span_normal(w->params, b->mk_o, sd_k * 0.35f, &rng);
            init_span_ones(w->params, b->norm2);
            init_span_normal(w->params, b->w_gate, sd_d * 0.7f, &rng);
            init_span_normal(w->params, b->w_up, sd_d * 0.7f, &rng);
            init_span_normal(w->params, b->w_down, sd_f * 0.35f, &rng);
        }
        init_span_normal(w->params, w->layout.step_emb, 0.05f, &rng);
        init_span_normal(w->params, w->layout.halt_w, sd_d * 0.5f, &rng);
        w->params[w->layout.halt_b.offset] = -0.8f;
        init_span_ones(w->params, w->layout.final_norm);
        init_span_normal(w->params, w->layout.lm_head_w, sd_d * 0.5f, &rng);
    }
    return MUSK_OK;
}

void musk_seq_weights_free(MuskSeqWeights* w) {
    if (!w) return;
    musk_aligned_free(w->params);
    musk_aligned_free(w->rope_cos);
    musk_aligned_free(w->rope_sin);
    memset(w, 0, sizeof(*w));
}

uint64_t musk_seq_weights_hash(const MuskSeqWeights* w) {
    if (!w || !w->params) return 0;
    return musk_hash_f32(w->params, w->layout.total_params);
}

/* ---------------------------------------------------------------------------
 * Lean forward-only inference (zero backward cache!)
 * ------------------------------------------------------------------------- */
size_t musk_seq_infer_arena_bytes(const MuskSeqConfig* c, size_t max_T) {
    size_t D = c->d_model, K = c->d_kv, F = c->d_ff, V = c->vocab_size, T = max_T;
    size_t floats = 12 * T * D + 6 * T * K + 3 * K * K + 3 * T * F + 2 * T * V + 4 * T + 4 * D + 256;
    return floats * sizeof(float) + 65536u;
}

static MuskStatus block_fwd_infer(
    const MuskSeqWeights* w,
    const MuskBlockLayout* bl,
    const float* x,
    float* y_out,
    size_t T,
    int ablation_mode,
    const MuskOps* ops,
    MuskArena* arena
) {
    size_t mark = musk_arena_mark(arena);
    size_t D = w->cfg.d_model, H = w->cfg.n_heads, hd = D / H, K = w->cfg.d_kv, F = w->cfg.d_ff;
    const float* p = w->params;

    float* n1 = musk_arena_alloc_f32(arena, T * D);
    float* ir1 = musk_arena_alloc_f32(arena, T);
    float* q = musk_arena_alloc_f32(arena, T * D);
    float* k = musk_arena_alloc_f32(arena, T * D);
    float* v = musk_arena_alloc_f32(arena, T * D);
    float* qr = musk_arena_alloc_f32(arena, T * D);
    float* kr = musk_arena_alloc_f32(arena, T * D);
    float* ctx = musk_arena_alloc_f32(arena, T * D);
    float* prow = musk_arena_alloc_f32(arena, T);
    float* attn_out = musk_arena_alloc_f32(arena, T * D);
    float* mk_qr = musk_arena_alloc_f32(arena, T * K);
    float* mk_kr = musk_arena_alloc_f32(arena, T * K);
    float* mk_v = musk_arena_alloc_f32(arena, T * K);
    float* mk_g = musk_arena_alloc_f32(arena, T * 2);
    float* mk_y = musk_arena_alloc_f32(arena, T * K);
    float* S = musk_arena_alloc_f32(arena, K * K);
    float* qt = musk_arena_alloc_f32(arena, K);
    float* kt = musk_arena_alloc_f32(arena, K);
    float* et = musk_arena_alloc_f32(arena, K);
    float* yr = musk_arena_alloc_f32(arena, K);
    float* mk_out = musk_arena_alloc_f32(arena, T * D);
    float* fg = musk_arena_alloc_f32(arena, T * F);
    float* fu = musk_arena_alloc_f32(arena, T * F);
    float* fh = musk_arena_alloc_f32(arena, T * F);
    if (!n1 || !ir1 || !q || !k || !v || !qr || !kr || !ctx || !prow || !attn_out ||
        !mk_qr || !mk_kr || !mk_v || !mk_g || !mk_y || !S || !qt || !kt || !et || !yr ||
        !mk_out || !fg || !fu || !fh) {
        musk_arena_rewind(arena, mark);
        return MUSK_ERR_OOM;
    }

    ops->rmsnorm_fwd(x, p + bl->norm1.offset, n1, ir1, T, D, w->cfg.eps);
    ops->gemm_nt(n1, p + bl->wq.offset, NULL, q, T, D, D, 0);
    ops->gemm_nt(n1, p + bl->wk.offset, NULL, k, T, D, D, 0);
    ops->gemm_nt(n1, p + bl->wv.offset, NULL, v, T, D, D, 0);
    musk_rope_apply(q, qr, w->rope_cos, w->rope_sin, T, D, H, 0);
    musk_rope_apply(k, kr, w->rope_cos, w->rope_sin, T, D, H, 0);

    float scale = 1.0f / sqrtf((float)hd);
    memset(ctx, 0, T * D * sizeof(float));
    for (size_t h = 0; h < H; ++h) {
        for (size_t i = 0; i < T; ++i) {
            const float* qi = qr + i * D + h * hd;
            float mx = -1e30f;
            for (size_t j = 0; j <= i; ++j) {
                const float* kj = kr + j * D + h * hd;
                float dot = 0.0f;
                for (size_t u = 0; u < hd; ++u) dot += qi[u] * kj[u];
                float sc = dot * scale;
                prow[j] = sc;
                if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (size_t j = 0; j <= i; ++j) {
                float e = expf(prow[j] - mx);
                prow[j] = e;
                sum += e;
            }
            float inv_s = 1.0f / sum;
            float* ci = ctx + i * D + h * hd;
            for (size_t j = 0; j <= i; ++j) {
                float wt = prow[j] * inv_s;
                const float* vj = v + j * D + h * hd;
                for (size_t u = 0; u < hd; ++u) ci[u] += wt * vj[u];
            }
        }
    }
    ops->gemm_nt(ctx, p + bl->wo.offset, NULL, attn_out, T, D, D, 0);

    /* Delta-KV associative memory (single KxK state matrix reused across T) */
    ops->gemm_nt(n1, p + bl->mk_q.offset, NULL, mk_qr, T, D, K, 0);
    ops->gemm_nt(n1, p + bl->mk_k.offset, NULL, mk_kr, T, D, K, 0);
    ops->gemm_nt(n1, p + bl->mk_v.offset, NULL, mk_v, T, D, K, 0);
    ops->gemm_nt(n1, p + bl->mk_g.offset, NULL, mk_g, T, D, 2, 0);
    memset(S, 0, K * K * sizeof(float));
    for (size_t t = 0; t < T; ++t) {
        const float* qr_t = mk_qr + t * K;
        const float* kr_t = mk_kr + t * K;
        const float* vt = mk_v + t * K;
        float sq = 1e-6f, sk = 1e-6f;
        for (size_t j = 0; j < K; ++j) { sq += qr_t[j] * qr_t[j]; sk += kr_t[j] * kr_t[j]; }
        float inv_q = 1.0f / sqrtf(sq), inv_k = 1.0f / sqrtf(sk);
        for (size_t j = 0; j < K; ++j) { qt[j] = qr_t[j] * inv_q; kt[j] = kr_t[j] * inv_k; }
        float s0 = mseq_sigmoid(mk_g[t * 2 + 0]);
        float beta = mseq_sigmoid(mk_g[t * 2 + 1]);
        float lam = 0.5f + 0.49f * s0;
        for (size_t i = 0; i < K; ++i) {
            float pi = 0.0f;
            const float* Si = S + i * K;
            for (size_t j = 0; j < K; ++j) pi += Si[j] * kt[j];
            et[i] = vt[i] - pi;
        }
        for (size_t i = 0; i < K; ++i) {
            float* Si = S + i * K;
            float bei = beta * et[i];
            for (size_t j = 0; j < K; ++j) Si[j] = lam * Si[j] + bei * kt[j];
        }
        for (size_t i = 0; i < K; ++i) {
            float s = 0.0f;
            const float* Si = S + i * K;
            for (size_t j = 0; j < K; ++j) s += Si[j] * qt[j];
            yr[i] = s;
        }
        float* yo = mk_y + t * K;
        if (ablation_mode == 1) memset(yo, 0, K * sizeof(float));
        else if (ablation_mode == 2) {
            for (size_t i = 0; i < K; ++i) yo[i] = yr[(i + 1) % K];
        } else {
            memcpy(yo, yr, K * sizeof(float));
        }
    }
    ops->gemm_nt(mk_y, p + bl->mk_o.offset, NULL, mk_out, T, K, D, 0);

    float* mid = q; /* reuse buffer */
    for (size_t i = 0; i < T * D; ++i) mid[i] = x[i] + attn_out[i] + mk_out[i];
    ops->rmsnorm_fwd(mid, p + bl->norm2.offset, n1, ir1, T, D, w->cfg.eps);
    ops->gemm_nt(n1, p + bl->w_gate.offset, NULL, fg, T, D, F, 0);
    ops->gemm_nt(n1, p + bl->w_up.offset, NULL, fu, T, D, F, 0);
    ops->swiglu_fwd(fg, fu, fh, T * F);
    ops->gemm_nt(fh, p + bl->w_down.offset, NULL, y_out, T, F, D, 0);
    for (size_t i = 0; i < T * D; ++i) y_out[i] += mid[i];

    musk_arena_rewind(arena, mark);
    return MUSK_OK;
}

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
) {
    if (!w || !w->params || !tokens || !arena || !out) return MUSK_ERR_NULL;
    if (T == 0 || T > w->cfg.max_seq) return MUSK_ERR_BOUNDS;
    const MuskOps* ops = musk_ops_select(bk);
    size_t D = w->cfg.d_model, V = w->cfg.vocab_size;
    size_t K_max = (max_k == 0) ? w->cfg.max_thought_steps : max_k;
    if (K_max > w->cfg.max_thought_steps) K_max = w->cfg.max_thought_steps;

    float* logits = musk_arena_alloc_f32(arena, T * V);
    if (!logits) return MUSK_ERR_OOM;
    size_t mark = musk_arena_mark(arena);
    float* h0 = musk_arena_alloc_f32(arena, T * D);
    float* h_stem = musk_arena_alloc_f32(arena, T * D);
    float* h_cur = musk_arena_alloc_f32(arena, T * D);
    float* h_in = musk_arena_alloc_f32(arena, T * D);
    float* h_next = musk_arena_alloc_f32(arena, T * D);
    float* h_mix = musk_arena_alloc_f32(arena, T * D);
    float* nf = musk_arena_alloc_f32(arena, T * D);
    float* irf = musk_arena_alloc_f32(arena, T);
    float* h_pool = musk_arena_alloc_f32(arena, D);
    if (!h0 || !h_stem || !h_cur || !h_in || !h_next || !h_mix || !nf || !irf || !h_pool) {
        musk_arena_rewind(arena, mark);
        return MUSK_ERR_OOM;
    }

    const float* emb = w->params + w->layout.byte_emb.offset;
    for (size_t t = 0; t < T; ++t) {
        int tok = tokens[t];
        if (tok < 0) tok = 0;
        if ((uint32_t)tok >= V) tok = (int)V - 1;
        memcpy(h0 + t * D, emb + (size_t)tok * D, D * sizeof(float));
    }
    MuskStatus st = block_fwd_infer(w, &w->layout.stem, h0, h_stem, T, ablation_mode, ops, arena);
    if (st != MUSK_OK) { musk_arena_rewind(arena, mark); return st; }

    memcpy(h_cur, h_stem, T * D * sizeof(float));
    memset(h_mix, 0, T * D * sizeof(float));
    float rem = 1.0f, cum = 0.0f, exp_steps = 0.0f;
    size_t k_run = 0;
    const float* hw = w->params + w->layout.halt_w.offset;
    float hb = w->params[w->layout.halt_b.offset];
    float inv_t = 1.0f / (float)T;

    for (size_t k = 0; k < K_max; ++k) {
        const float* semb = w->params + w->layout.step_emb.offset + k * D;
        for (size_t t = 0; t < T; ++t) {
            for (size_t d = 0; d < D; ++d) {
                h_in[t * D + d] = h_cur[t * D + d] + 0.25f * h_stem[t * D + d] + semb[d];
            }
        }
        st = block_fwd_infer(w, &w->layout.thought, h_in, h_next, T, ablation_mode, ops, arena);
        if (st != MUSK_OK) { musk_arena_rewind(arena, mark); return st; }
        memset(h_pool, 0, D * sizeof(float));
        for (size_t t = 0; t < T; ++t) {
            for (size_t d = 0; d < D; ++d) h_pool[d] += h_next[t * D + d];
        }
        float hl = hb;
        for (size_t d = 0; d < D; ++d) hl += (h_pool[d] * inv_t) * hw[d];
        float sig = mseq_sigmoid(hl);
        int force_stop = (k + 1 == K_max);
        float lam = force_stop ? 1.0f : sig;
        k_run++;
        if (early_exit_thresh > 0.0f && !force_stop && (cum + rem * lam >= early_exit_thresh)) {
            float pk = rem;
            for (size_t i = 0; i < T * D; ++i) h_mix[i] += pk * h_next[i];
            exp_steps += pk * (float)(k + 1);
            break;
        }
        float pk = rem * lam;
        rem *= (1.0f - lam);
        cum += pk;
        for (size_t i = 0; i < T * D; ++i) h_mix[i] += pk * h_next[i];
        exp_steps += pk * (float)(k + 1);
        memcpy(h_cur, h_next, T * D * sizeof(float));
    }

    ops->rmsnorm_fwd(h_mix, w->params + w->layout.final_norm.offset, nf, irf, T, D, w->cfg.eps);
    ops->gemm_nt(nf, w->params + w->layout.lm_head_w.offset,
                 w->params + w->layout.lm_head_b.offset, logits, T, D, V, 0);
    musk_arena_rewind(arena, mark);
    out->logits = logits;
    out->T = T;
    out->steps_exec = k_run;
    out->exp_steps = exp_steps;
    return MUSK_OK;
}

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
) {
    if (!w || !prompt_ids || !cand_ids || !arena || !out_score) return MUSK_ERR_NULL;
    if (prompt_len == 0 || cand_len == 0) return MUSK_ERR_BOUNDS;
    size_t max_p = (w->cfg.max_seq > cand_len + 1) ? (w->cfg.max_seq - cand_len - 1) : 1;
    size_t p_start = (prompt_len > max_p) ? (prompt_len - max_p) : 0;
    size_t p_eff = prompt_len - p_start;
    size_t T = p_eff + cand_len;
    if (T > w->cfg.max_seq) return MUSK_ERR_BOUNDS;

    size_t mark = musk_arena_mark(arena);
    int32_t* seq = musk_arena_alloc_i32(arena, T);
    if (!seq) return MUSK_ERR_OOM;
    memcpy(seq, prompt_ids + p_start, p_eff * sizeof(int32_t));
    memcpy(seq + p_eff, cand_ids, cand_len * sizeof(int32_t));

    MuskSeqInferOut io;
    MuskStatus st = musk_seq_forward_infer(w, seq, T, max_k, early_exit_thresh, ablation_mode, bk, arena, &io);
    if (st != MUSK_OK) { musk_arena_rewind(arena, mark); return st; }

    size_t V = w->cfg.vocab_size;
    double sum_lp = 0.0;
    for (size_t i = 0; i < cand_len; ++i) {
        size_t pos = p_eff + i - 1;
        const float* lg = io.logits + pos * V;
        float mx = lg[0];
        for (size_t j = 1; j < V; ++j) if (lg[j] > mx) mx = lg[j];
        double sum = 0.0;
        for (size_t j = 0; j < V; ++j) sum += exp((double)(lg[j] - mx));
        int tgt = cand_ids[i];
        if (tgt < 0) tgt = 0;
        if ((uint32_t)tgt >= V) tgt = (int)V - 1;
        sum_lp += (double)(lg[tgt] - mx) - log(sum);
    }
    musk_arena_rewind(arena, mark);
    *out_score = (float)(sum_lp / (double)cand_len);
    if (out_steps_exec) *out_steps_exec = io.steps_exec;
    if (out_exp_steps) *out_exp_steps = io.exp_steps;
    return MUSK_OK;
}

/* ---------------------------------------------------------------------------
 * Full trainable model + zero-alloc exact analytic BPTT
 * ------------------------------------------------------------------------- */
MuskStatus musk_seq_model_init(MuskSeqModel* m, const MuskSeqConfig* cfg, uint64_t seed) {
    if (!m) return MUSK_ERR_NULL;
    memset(m, 0, sizeof(*m));
    MuskStatus st = musk_seq_weights_init(&m->w, cfg, seed);
    if (st != MUSK_OK) return st;
    size_t n = m->w.layout.total_params;
    m->m_opt = (float*)musk_aligned_alloc(n * sizeof(float), MUSK_ALIGN);
    m->v_opt = (float*)musk_aligned_alloc(n * sizeof(float), MUSK_ALIGN);
    if (!m->m_opt || !m->v_opt) {
        musk_seq_model_free(m);
        return MUSK_ERR_OOM;
    }
    memset(m->m_opt, 0, n * sizeof(float));
    memset(m->v_opt, 0, n * sizeof(float));
    musk_rng_seed(&m->rng, seed ^ 0xA5A5A5A55A5A5A5AULL);
    return MUSK_OK;
}

void musk_seq_model_free(MuskSeqModel* m) {
    if (!m) return;
    musk_seq_weights_free(&m->w);
    musk_aligned_free(m->m_opt);
    musk_aligned_free(m->v_opt);
    memset(m, 0, sizeof(*m));
}

typedef struct BlockTape {
    float *x_in, *n1, *ir1;
    float *q, *k, *v, *qr, *kr, *probs, *ctx, *attn_out;
    float *mk_qr, *mk_kr, *mk_v, *mk_g;
    float *mk_q, *mk_k, *mk_nq, *mk_nk, *mk_lam, *mk_beta, *mk_sig0;
    float *mk_S_prev, *mk_e, *mk_y_raw, *mk_y, *mk_out;
    float *mid, *n2, *ir2, *fg, *fu, *fh, *f_out;
} BlockTape;

static int alloc_block_tape(BlockTape* b, const MuskSeqConfig* c, size_t T, MuskArena* a) {
    size_t D = c->d_model, H = c->n_heads, K = c->d_kv, F = c->d_ff;
    b->x_in = musk_arena_alloc_f32(a, T * D);
    b->n1 = musk_arena_alloc_f32(a, T * D);
    b->ir1 = musk_arena_alloc_f32(a, T);
    b->q = musk_arena_alloc_f32(a, T * D);
    b->k = musk_arena_alloc_f32(a, T * D);
    b->v = musk_arena_alloc_f32(a, T * D);
    b->qr = musk_arena_alloc_f32(a, T * D);
    b->kr = musk_arena_alloc_f32(a, T * D);
    b->probs = musk_arena_alloc_f32(a, H * T * T);
    b->ctx = musk_arena_alloc_f32(a, T * D);
    b->attn_out = musk_arena_alloc_f32(a, T * D);
    b->mk_qr = musk_arena_alloc_f32(a, T * K);
    b->mk_kr = musk_arena_alloc_f32(a, T * K);
    b->mk_v = musk_arena_alloc_f32(a, T * K);
    b->mk_g = musk_arena_alloc_f32(a, T * 2);
    b->mk_q = musk_arena_alloc_f32(a, T * K);
    b->mk_k = musk_arena_alloc_f32(a, T * K);
    b->mk_nq = musk_arena_alloc_f32(a, T);
    b->mk_nk = musk_arena_alloc_f32(a, T);
    b->mk_lam = musk_arena_alloc_f32(a, T);
    b->mk_beta = musk_arena_alloc_f32(a, T);
    b->mk_sig0 = musk_arena_alloc_f32(a, T);
    b->mk_S_prev = musk_arena_alloc_f32(a, T * K * K);
    b->mk_e = musk_arena_alloc_f32(a, T * K);
    b->mk_y_raw = musk_arena_alloc_f32(a, T * K);
    b->mk_y = musk_arena_alloc_f32(a, T * K);
    b->mk_out = musk_arena_alloc_f32(a, T * D);
    b->mid = musk_arena_alloc_f32(a, T * D);
    b->n2 = musk_arena_alloc_f32(a, T * D);
    b->ir2 = musk_arena_alloc_f32(a, T);
    b->fg = musk_arena_alloc_f32(a, T * F);
    b->fu = musk_arena_alloc_f32(a, T * F);
    b->fh = musk_arena_alloc_f32(a, T * F);
    b->f_out = musk_arena_alloc_f32(a, T * D);
    return b->x_in && b->n1 && b->ir1 && b->q && b->k && b->v && b->qr && b->kr &&
           b->probs && b->ctx && b->attn_out && b->mk_qr && b->mk_kr && b->mk_v &&
           b->mk_g && b->mk_q && b->mk_k && b->mk_nq && b->mk_nk && b->mk_lam &&
           b->mk_beta && b->mk_sig0 && b->mk_S_prev && b->mk_e && b->mk_y_raw &&
           b->mk_y && b->mk_out && b->mid && b->n2 && b->ir2 && b->fg && b->fu &&
           b->fh && b->f_out;
}

size_t musk_seq_train_arena_bytes(const MuskSeqConfig* c, size_t max_T) {
    size_t D = c->d_model, H = c->n_heads, K = c->d_kv, F = c->d_ff, V = c->vocab_size;
    size_t MK = c->max_thought_steps, T = max_T;
    size_t per_blk = 14 * T * D + H * T * T + 8 * T * K + T * K * K + 3 * T * F + 8 * T;
    size_t extra = (MK + 2) * per_blk + (MK + 6) * 2 * T * D + 4 * T * V + 8 * T * F + 8 * K * K + 16 * D;
    return extra * sizeof(float) + 256u * 1024u;
}

static void block_fwd_tape(
    const MuskSeqWeights* w, const MuskBlockLayout* bl, const float* x, float* y_out,
    size_t T, int ablation_mode, const MuskOps* ops, BlockTape* c, float* S_tmp, float* pred_tmp, MuskProfile* prof
) {
    size_t D = w->cfg.d_model, H = w->cfg.n_heads, hd = D / H, K = w->cfg.d_kv, F = w->cfg.d_ff;
    const float* p = w->params;
    memcpy(c->x_in, x, T * D * sizeof(float));
    double t0 = prof ? musk_now_ms() : 0.0;
    ops->rmsnorm_fwd(x, p + bl->norm1.offset, c->n1, c->ir1, T, D, w->cfg.eps);
    if (prof) prof->norm_ms += musk_now_ms() - t0;

    t0 = prof ? musk_now_ms() : 0.0;
    ops->gemm_nt(c->n1, p + bl->wq.offset, NULL, c->q, T, D, D, 0);
    ops->gemm_nt(c->n1, p + bl->wk.offset, NULL, c->k, T, D, D, 0);
    ops->gemm_nt(c->n1, p + bl->wv.offset, NULL, c->v, T, D, D, 0);
    if (prof) prof->gemm_ms += musk_now_ms() - t0;

    t0 = prof ? musk_now_ms() : 0.0;
    musk_rope_apply(c->q, c->qr, w->rope_cos, w->rope_sin, T, D, H, 0);
    musk_rope_apply(c->k, c->kr, w->rope_cos, w->rope_sin, T, D, H, 0);
    float scale = 1.0f / sqrtf((float)hd);
    memset(c->probs, 0, H * T * T * sizeof(float));
    memset(c->ctx, 0, T * D * sizeof(float));
    for (size_t h = 0; h < H; ++h) {
        float* ph = c->probs + h * T * T;
        for (size_t i = 0; i < T; ++i) {
            const float* qi = c->qr + i * D + h * hd;
            float* prow = ph + i * T;
            float mx = -1e30f;
            for (size_t j = 0; j <= i; ++j) {
                const float* kj = c->kr + j * D + h * hd;
                float dot = 0.0f;
                for (size_t u = 0; u < hd; ++u) dot += qi[u] * kj[u];
                float sc = dot * scale;
                prow[j] = sc;
                if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (size_t j = 0; j <= i; ++j) {
                float e = expf(prow[j] - mx);
                prow[j] = e;
                sum += e;
            }
            float inv_s = 1.0f / sum;
            float* ci = c->ctx + i * D + h * hd;
            for (size_t j = 0; j <= i; ++j) {
                float wt = prow[j] * inv_s;
                prow[j] = wt;
                const float* vj = c->v + j * D + h * hd;
                for (size_t u = 0; u < hd; ++u) ci[u] += wt * vj[u];
            }
        }
    }
    if (prof) prof->attn_ms += musk_now_ms() - t0;

    t0 = prof ? musk_now_ms() : 0.0;
    ops->gemm_nt(c->ctx, p + bl->wo.offset, NULL, c->attn_out, T, D, D, 0);
    ops->gemm_nt(c->n1, p + bl->mk_q.offset, NULL, c->mk_qr, T, D, K, 0);
    ops->gemm_nt(c->n1, p + bl->mk_k.offset, NULL, c->mk_kr, T, D, K, 0);
    ops->gemm_nt(c->n1, p + bl->mk_v.offset, NULL, c->mk_v, T, D, K, 0);
    ops->gemm_nt(c->n1, p + bl->mk_g.offset, NULL, c->mk_g, T, D, 2, 0);
    if (prof) prof->gemm_ms += musk_now_ms() - t0;

    t0 = prof ? musk_now_ms() : 0.0;
    memset(S_tmp, 0, K * K * sizeof(float));
    for (size_t t = 0; t < T; ++t) {
        const float* qr = c->mk_qr + t * K;
        const float* kr = c->mk_kr + t * K;
        float* qt = c->mk_q + t * K;
        float* kt = c->mk_k + t * K;
        const float* vt = c->mk_v + t * K;
        float sq = 1e-6f, sk = 1e-6f;
        for (size_t j = 0; j < K; ++j) { sq += qr[j] * qr[j]; sk += kr[j] * kr[j]; }
        float nq = sqrtf(sq), nk = sqrtf(sk);
        c->mk_nq[t] = nq; c->mk_nk[t] = nk;
        for (size_t j = 0; j < K; ++j) { qt[j] = qr[j] / nq; kt[j] = kr[j] / nk; }
        float s0 = mseq_sigmoid(c->mk_g[t * 2 + 0]);
        float beta = mseq_sigmoid(c->mk_g[t * 2 + 1]);
        float lam = 0.5f + 0.49f * s0;
        c->mk_sig0[t] = s0; c->mk_lam[t] = lam; c->mk_beta[t] = beta;
        memcpy(c->mk_S_prev + t * K * K, S_tmp, K * K * sizeof(float));
        float* et = c->mk_e + t * K;
        for (size_t i = 0; i < K; ++i) {
            float pi = 0.0f;
            const float* Si = S_tmp + i * K;
            for (size_t j = 0; j < K; ++j) pi += Si[j] * kt[j];
            pred_tmp[i] = pi;
            et[i] = vt[i] - pi;
        }
        for (size_t i = 0; i < K; ++i) {
            float* Si = S_tmp + i * K;
            float bei = beta * et[i];
            for (size_t j = 0; j < K; ++j) Si[j] = lam * Si[j] + bei * kt[j];
        }
        float* yr = c->mk_y_raw + t * K;
        float* ye = c->mk_y + t * K;
        for (size_t i = 0; i < K; ++i) {
            float s = 0.0f;
            const float* Si = S_tmp + i * K;
            for (size_t j = 0; j < K; ++j) s += Si[j] * qt[j];
            yr[i] = s;
        }
        if (ablation_mode == 1) memset(ye, 0, K * sizeof(float));
        else if (ablation_mode == 2) {
            for (size_t i = 0; i < K; ++i) ye[i] = yr[(i + 1) % K];
        } else memcpy(ye, yr, K * sizeof(float));
    }
    if (prof) prof->deltakv_ms += musk_now_ms() - t0;

    t0 = prof ? musk_now_ms() : 0.0;
    ops->gemm_nt(c->mk_y, p + bl->mk_o.offset, NULL, c->mk_out, T, K, D, 0);
    if (prof) prof->gemm_ms += musk_now_ms() - t0;
    for (size_t i = 0; i < T * D; ++i) c->mid[i] = x[i] + c->attn_out[i] + c->mk_out[i];

    t0 = prof ? musk_now_ms() : 0.0;
    ops->rmsnorm_fwd(c->mid, p + bl->norm2.offset, c->n2, c->ir2, T, D, w->cfg.eps);
    if (prof) prof->norm_ms += musk_now_ms() - t0;
    t0 = prof ? musk_now_ms() : 0.0;
    ops->gemm_nt(c->n2, p + bl->w_gate.offset, NULL, c->fg, T, D, F, 0);
    ops->gemm_nt(c->n2, p + bl->w_up.offset, NULL, c->fu, T, D, F, 0);
    ops->swiglu_fwd(c->fg, c->fu, c->fh, T * F);
    ops->gemm_nt(c->fh, p + bl->w_down.offset, NULL, c->f_out, T, F, D, 0);
    if (prof) prof->swiglu_ms += musk_now_ms() - t0;
    for (size_t i = 0; i < T * D; ++i) y_out[i] = c->mid[i] + c->f_out[i];
}

static MuskStatus block_bwd_tape(
    const MuskSeqWeights* w, const MuskBlockLayout* bl, const BlockTape* c,
    const float* dy_out, size_t T, int ablation_mode, const MuskOps* ops,
    float* grad, float* dx_out, MuskArena* scratch, MuskProfile* prof
) {
    size_t mark = musk_arena_mark(scratch);
    size_t D = w->cfg.d_model, H = w->cfg.n_heads, hd = D / H, K = w->cfg.d_kv, F = w->cfg.d_ff;
    const float* p = w->params;

    float* dfh = musk_arena_alloc_f32(scratch, T * F);
    float* dfg = musk_arena_alloc_f32(scratch, T * F);
    float* dfu = musk_arena_alloc_f32(scratch, T * F);
    float* dn2 = musk_arena_alloc_f32(scratch, T * D);
    float* dmid = musk_arena_alloc_f32(scratch, T * D);
    float* dmk_y = musk_arena_alloc_f32(scratch, T * K);
    float* dmk_yr = musk_arena_alloc_f32(scratch, T * K);
    float* dmk_qr = musk_arena_alloc_f32(scratch, T * K);
    float* dmk_kr = musk_arena_alloc_f32(scratch, T * K);
    float* dmk_v = musk_arena_alloc_f32(scratch, T * K);
    float* dmk_g = musk_arena_alloc_f32(scratch, T * 2);
    float* dS = musk_arena_alloc_f32(scratch, K * K);
    float* dS_prev = musk_arena_alloc_f32(scratch, K * K);
    float* S_t = musk_arena_alloc_f32(scratch, K * K);
    float* dq_t = musk_arena_alloc_f32(scratch, K);
    float* dk_t = musk_arena_alloc_f32(scratch, K);
    float* de_t = musk_arena_alloc_f32(scratch, K);
    float* dn1 = musk_arena_alloc_f32(scratch, T * D);
    float* dctx = musk_arena_alloc_f32(scratch, T * D);
    float* dqr = musk_arena_alloc_f32(scratch, T * D);
    float* dkr = musk_arena_alloc_f32(scratch, T * D);
    float* dq = musk_arena_alloc_f32(scratch, T * D);
    float* dk = musk_arena_alloc_f32(scratch, T * D);
    float* dv = musk_arena_alloc_f32(scratch, T * D);
    float* dprob = musk_arena_alloc_f32(scratch, T);
    float* dscore = musk_arena_alloc_f32(scratch, T);
    if (!dfh || !dfg || !dfu || !dn2 || !dmid || !dmk_y || !dmk_yr || !dmk_qr || !dmk_kr ||
        !dmk_v || !dmk_g || !dS || !dS_prev || !S_t || !dq_t || !dk_t || !de_t ||
        !dn1 || !dctx || !dqr || !dkr || !dq || !dk || !dv || !dprob || !dscore) {
        musk_arena_rewind(scratch, mark);
        return MUSK_ERR_OOM;
    }

    double t0 = prof ? musk_now_ms() : 0.0;
    ops->gemm_tn(dy_out, c->fh, grad + bl->w_down.offset, T, D, F, 1);
    ops->gemm_nn(dy_out, p + bl->w_down.offset, dfh, T, D, F, 0);
    ops->swiglu_bwd(c->fg, c->fu, dfh, dfg, dfu, T * F);
    ops->gemm_tn(dfg, c->n2, grad + bl->w_gate.offset, T, F, D, 1);
    ops->gemm_tn(dfu, c->n2, grad + bl->w_up.offset, T, F, D, 1);
    ops->gemm_nn(dfg, p + bl->w_gate.offset, dn2, T, F, D, 0);
    ops->gemm_nn(dfu, p + bl->w_up.offset, dn2, T, F, D, 1);
    if (prof) prof->swiglu_ms += musk_now_ms() - t0;

    memcpy(dmid, dy_out, T * D * sizeof(float));
    ops->rmsnorm_bwd(c->mid, p + bl->norm2.offset, c->ir2, dn2, grad + bl->norm2.offset, dmid, T, D);

    t0 = prof ? musk_now_ms() : 0.0;
    ops->gemm_tn(dmid, c->mk_y, grad + bl->mk_o.offset, T, D, K, 1);
    ops->gemm_nn(dmid, p + bl->mk_o.offset, dmk_y, T, D, K, 0);
    if (ablation_mode == 1) {
        memset(dmk_yr, 0, T * K * sizeof(float));
    } else if (ablation_mode == 2) {
        for (size_t t = 0; t < T; ++t) {
            for (size_t i = 0; i < K; ++i) dmk_yr[t * K + (i + 1) % K] = dmk_y[t * K + i];
        }
    } else {
        memcpy(dmk_yr, dmk_y, T * K * sizeof(float));
    }
    memset(dS, 0, K * K * sizeof(float));
    memset(dmk_qr, 0, T * K * sizeof(float));
    memset(dmk_kr, 0, T * K * sizeof(float));
    memset(dmk_v, 0, T * K * sizeof(float));
    memset(dmk_g, 0, T * 2 * sizeof(float));
    for (size_t tt = T; tt > 0; --tt) {
        size_t t = tt - 1;
        const float* dy = dmk_yr + t * K;
        const float* qt = c->mk_q + t * K;
        const float* kt = c->mk_k + t * K;
        const float* et = c->mk_e + t * K;
        const float* Sp = c->mk_S_prev + t * K * K;
        float lam = c->mk_lam[t], beta = c->mk_beta[t], s0 = c->mk_sig0[t];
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
        for (size_t i = 0; i < K; ++i) dmk_v[t * K + i] = de_t[i];
        for (size_t i = 0; i < K; ++i) {
            float dp_i = -de_t[i];
            for (size_t j = 0; j < K; ++j) dS_prev[i * K + j] = lam * dS[i * K + j] + dp_i * kt[j];
        }
        for (size_t j = 0; j < K; ++j) {
            float s = 0.0f;
            for (size_t i = 0; i < K; ++i) s += Sp[i * K + j] * (-de_t[i]);
            dk_t[j] += s;
        }
        float* tmp_sw = dS; dS = dS_prev; dS_prev = tmp_sw;
        float dot_q = 0.0f, dot_k = 0.0f;
        for (size_t j = 0; j < K; ++j) { dot_q += dq_t[j] * qt[j]; dot_k += dk_t[j] * kt[j]; }
        float inv_nq = 1.0f / c->mk_nq[t], inv_nk = 1.0f / c->mk_nk[t];
        for (size_t j = 0; j < K; ++j) {
            dmk_qr[t * K + j] = (dq_t[j] - dot_q * qt[j]) * inv_nq;
            dmk_kr[t * K + j] = (dk_t[j] - dot_k * kt[j]) * inv_nk;
        }
        dmk_g[t * 2 + 0] = (float)dlam * 0.49f * s0 * (1.0f - s0);
        dmk_g[t * 2 + 1] = (float)dbeta * beta * (1.0f - beta);
    }
    if (prof) prof->deltakv_ms += musk_now_ms() - t0;

    t0 = prof ? musk_now_ms() : 0.0;
    ops->gemm_tn(dmk_qr, c->n1, grad + bl->mk_q.offset, T, K, D, 1);
    ops->gemm_tn(dmk_kr, c->n1, grad + bl->mk_k.offset, T, K, D, 1);
    ops->gemm_tn(dmk_v, c->n1, grad + bl->mk_v.offset, T, K, D, 1);
    ops->gemm_tn(dmk_g, c->n1, grad + bl->mk_g.offset, T, 2, D, 1);
    ops->gemm_nn(dmk_qr, p + bl->mk_q.offset, dn1, T, K, D, 0);
    ops->gemm_nn(dmk_kr, p + bl->mk_k.offset, dn1, T, K, D, 1);
    ops->gemm_nn(dmk_v, p + bl->mk_v.offset, dn1, T, K, D, 1);
    ops->gemm_nn(dmk_g, p + bl->mk_g.offset, dn1, T, 2, D, 1);

    ops->gemm_tn(dmid, c->ctx, grad + bl->wo.offset, T, D, D, 1);
    ops->gemm_nn(dmid, p + bl->wo.offset, dctx, T, D, D, 0);
    if (prof) prof->gemm_ms += musk_now_ms() - t0;

    t0 = prof ? musk_now_ms() : 0.0;
    memset(dqr, 0, T * D * sizeof(float));
    memset(dkr, 0, T * D * sizeof(float));
    memset(dv, 0, T * D * sizeof(float));
    float scale = 1.0f / sqrtf((float)hd);
    for (size_t h = 0; h < H; ++h) {
        const float* ph = c->probs + h * T * T;
        for (size_t i = 0; i < T; ++i) {
            const float* prow = ph + i * T;
            const float* dc_i = dctx + i * D + h * hd;
            float dot_pd = 0.0f;
            for (size_t j = 0; j <= i; ++j) {
                const float* vj = c->v + j * D + h * hd;
                float dp = 0.0f;
                for (size_t u = 0; u < hd; ++u) dp += dc_i[u] * vj[u];
                dprob[j] = dp;
                dot_pd += prow[j] * dp;
                float* dvj = dv + j * D + h * hd;
                for (size_t u = 0; u < hd; ++u) dvj[u] += prow[j] * dc_i[u];
            }
            for (size_t j = 0; j <= i; ++j) dscore[j] = prow[j] * (dprob[j] - dot_pd) * scale;
            float* dqi = dqr + i * D + h * hd;
            const float* qi = c->qr + i * D + h * hd;
            for (size_t j = 0; j <= i; ++j) {
                float ds = dscore[j];
                const float* kj = c->kr + j * D + h * hd;
                float* dkj = dkr + j * D + h * hd;
                for (size_t u = 0; u < hd; ++u) {
                    dqi[u] += ds * kj[u];
                    dkj[u] += ds * qi[u];
                }
            }
        }
    }
    musk_rope_apply(dqr, dq, w->rope_cos, w->rope_sin, T, D, H, 1);
    musk_rope_apply(dkr, dk, w->rope_cos, w->rope_sin, T, D, H, 1);
    if (prof) prof->attn_ms += musk_now_ms() - t0;

    t0 = prof ? musk_now_ms() : 0.0;
    ops->gemm_tn(dq, c->n1, grad + bl->wq.offset, T, D, D, 1);
    ops->gemm_tn(dk, c->n1, grad + bl->wk.offset, T, D, D, 1);
    ops->gemm_tn(dv, c->n1, grad + bl->wv.offset, T, D, D, 1);
    ops->gemm_nn(dq, p + bl->wq.offset, dn1, T, D, D, 1);
    ops->gemm_nn(dk, p + bl->wk.offset, dn1, T, D, D, 1);
    ops->gemm_nn(dv, p + bl->wv.offset, dn1, T, D, D, 1);
    if (prof) prof->gemm_ms += musk_now_ms() - t0;

    memcpy(dx_out, dmid, T * D * sizeof(float));
    ops->rmsnorm_bwd(c->x_in, p + bl->norm1.offset, c->ir1, dn1, grad + bl->norm1.offset, dx_out, T, D);
    musk_arena_rewind(scratch, mark);
    return MUSK_OK;
}

MuskStatus musk_seq_lm_loss_and_grad(
    const MuskSeqWeights* w,
    const int32_t* tokens,
    size_t T,
    size_t loss_start,
    size_t max_k,
    float early_exit_thresh,
    int ablation_mode,
    float kl_weight,
    float loss_scale,
    MuskBackend bk,
    MuskArena* arena,
    float* grad_accum,
    float* out_loss,
    float* out_exp_steps,
    MuskProfile* prof
) {
    if (!w || !tokens || !arena || !grad_accum || !out_loss) return MUSK_ERR_NULL;
    if (T < 2 || T > w->cfg.max_seq || loss_start >= T) return MUSK_ERR_BOUNDS;
    const MuskOps* ops = musk_ops_select(bk);
    size_t D = w->cfg.d_model, K = w->cfg.d_kv, V = w->cfg.vocab_size;
    size_t K_max = (max_k == 0) ? w->cfg.max_thought_steps : max_k;
    if (K_max > w->cfg.max_thought_steps) K_max = w->cfg.max_thought_steps;

    size_t mark = musk_arena_mark(arena);
    float* h0 = musk_arena_alloc_f32(arena, T * D);
    float* h_stem = musk_arena_alloc_f32(arena, T * D);
    float* h_mix = musk_arena_alloc_f32(arena, T * D);
    float* nf = musk_arena_alloc_f32(arena, T * D);
    float* irf = musk_arena_alloc_f32(arena, T);
    float* logits = musk_arena_alloc_f32(arena, T * V);
    float* dlogits = musk_arena_alloc_f32(arena, T * V);
    float* S_tmp = musk_arena_alloc_f32(arena, K * K);
    float* pred_tmp = musk_arena_alloc_f32(arena, K);
    BlockTape stem_tape;
    if (!h0 || !h_stem || !h_mix || !nf || !irf || !logits || !dlogits || !S_tmp || !pred_tmp ||
        !alloc_block_tape(&stem_tape, &w->cfg, T, arena)) {
        musk_arena_rewind(arena, mark);
        return MUSK_ERR_OOM;
    }

    BlockTape th_tapes[32];
    float *th_in[32], *th_next[32], *th_pool[32];
    float th_sig[32], th_lam[32], th_ph[32], th_rem[32];
    for (size_t k = 0; k < K_max; ++k) {
        th_in[k] = musk_arena_alloc_f32(arena, T * D);
        th_next[k] = musk_arena_alloc_f32(arena, T * D);
        th_pool[k] = musk_arena_alloc_f32(arena, D);
        if (!th_in[k] || !th_next[k] || !th_pool[k] || !alloc_block_tape(&th_tapes[k], &w->cfg, T, arena)) {
            musk_arena_rewind(arena, mark);
            return MUSK_ERR_OOM;
        }
    }

    const float* emb = w->params + w->layout.byte_emb.offset;
    for (size_t t = 0; t < T; ++t) {
        int tok = tokens[t];
        if (tok < 0) tok = 0;
        if ((uint32_t)tok >= V) tok = (int)V - 1;
        memcpy(h0 + t * D, emb + (size_t)tok * D, D * sizeof(float));
    }
    block_fwd_tape(w, &w->layout.stem, h0, h_stem, T, ablation_mode, ops, &stem_tape, S_tmp, pred_tmp, prof);

    const float* h_cur = h_stem;
    memset(h_mix, 0, T * D * sizeof(float));
    float rem = 1.0f, cum = 0.0f, exp_steps = 0.0f;
    size_t K_run = 0;
    const float* hw = w->params + w->layout.halt_w.offset;
    float hb = w->params[w->layout.halt_b.offset];
    float inv_t = 1.0f / (float)T;

    for (size_t k = 0; k < K_max; ++k) {
        th_rem[k] = rem;
        const float* semb = w->params + w->layout.step_emb.offset + k * D;
        for (size_t t = 0; t < T; ++t) {
            for (size_t d = 0; d < D; ++d) {
                th_in[k][t * D + d] = h_cur[t * D + d] + 0.25f * h_stem[t * D + d] + semb[d];
            }
        }
        block_fwd_tape(w, &w->layout.thought, th_in[k], th_next[k], T, ablation_mode, ops, &th_tapes[k], S_tmp, pred_tmp, prof);
        memset(th_pool[k], 0, D * sizeof(float));
        for (size_t t = 0; t < T; ++t) for (size_t d = 0; d < D; ++d) th_pool[k][d] += th_next[k][t * D + d];
        float hl = hb;
        for (size_t d = 0; d < D; ++d) { th_pool[k][d] *= inv_t; hl += th_pool[k][d] * hw[d]; }
        th_sig[k] = mseq_sigmoid(hl);
        int force_stop = (k + 1 == K_max);
        th_lam[k] = force_stop ? 1.0f : th_sig[k];
        K_run++;
        if (early_exit_thresh > 0.0f && !force_stop && (cum + rem * th_lam[k] >= early_exit_thresh)) {
            th_ph[k] = rem;
            for (size_t i = 0; i < T * D; ++i) h_mix[i] += th_ph[k] * th_next[k][i];
            exp_steps += th_ph[k] * (float)(k + 1);
            break;
        }
        th_ph[k] = rem * th_lam[k];
        rem *= (1.0f - th_lam[k]);
        cum += th_ph[k];
        for (size_t i = 0; i < T * D; ++i) h_mix[i] += th_ph[k] * th_next[k][i];
        exp_steps += th_ph[k] * (float)(k + 1);
        h_cur = th_next[k];
    }

    ops->rmsnorm_fwd(h_mix, w->params + w->layout.final_norm.offset, nf, irf, T, D, w->cfg.eps);
    ops->gemm_nt(nf, w->params + w->layout.lm_head_w.offset, w->params + w->layout.lm_head_b.offset, logits, T, D, V, 0);

    double t0 = prof ? musk_now_ms() : 0.0;
    memset(dlogits, 0, T * V * sizeof(float));
    size_t start_pos = (loss_start > 0) ? (loss_start - 1) : 0;
    size_t n_sup = (T - 1) - start_pos;
    float inv_sup = (n_sup > 0) ? (loss_scale / (float)n_sup) : 0.0f;
    float total_loss = 0.0f;
    for (size_t pos = start_pos; pos < T - 1; ++pos) {
        int tgt = tokens[pos + 1];
        if (tgt < 0) tgt = 0;
        if ((uint32_t)tgt >= V) tgt = (int)V - 1;
        total_loss += musk_cross_entropy_grad(logits + pos * V, V, tgt, dlogits + pos * V, inv_sup);
    }
    if (prof) prof->loss_ms += musk_now_ms() - t0;

    float* dnf = musk_arena_alloc_f32(arena, T * D);
    float* dh_mix = musk_arena_alloc_f32(arena, T * D);
    float* dh_stem = musk_arena_alloc_f32(arena, T * D);
    float* dh_cur = musk_arena_alloc_f32(arena, T * D);
    float* dh_next = musk_arena_alloc_f32(arena, T * D);
    float* dh_in = musk_arena_alloc_f32(arena, T * D);
    float* dh0 = musk_arena_alloc_f32(arena, T * D);
    if (!dnf || !dh_mix || !dh_stem || !dh_cur || !dh_next || !dh_in || !dh0) {
        musk_arena_rewind(arena, mark);
        return MUSK_ERR_OOM;
    }

    ops->gemm_tn(dlogits, nf, grad_accum + w->layout.lm_head_w.offset, T, V, D, 1);
    float* glmb = grad_accum + w->layout.lm_head_b.offset;
    for (size_t t = 0; t < T; ++t) {
        for (size_t j = 0; j < V; ++j) glmb[j] += dlogits[t * V + j];
    }
    ops->gemm_nn(dlogits, w->params + w->layout.lm_head_w.offset, dnf, T, V, D, 0);
    memset(dh_mix, 0, T * D * sizeof(float));
    ops->rmsnorm_bwd(h_mix, w->params + w->layout.final_norm.offset, irf, dnf,
                     grad_accum + w->layout.final_norm.offset, dh_mix, T, D);

    float dp_halt[32];
    memset(dp_halt, 0, sizeof(dp_halt));
    memset(dh_stem, 0, T * D * sizeof(float));
    memset(dh_cur, 0, T * D * sizeof(float));
    for (size_t k = 0; k < K_run; ++k) {
        float dp = 0.0f;
        for (size_t i = 0; i < T * D; ++i) dp += dh_mix[i] * th_next[k][i];
        dp_halt[k] += dp;
    }
    if (kl_weight > 0.0f && K_run > 1) {
        float pr = 1.0f;
        float kl_eff = kl_weight * loss_scale;
        for (size_t k = 0; k < K_run; ++k) {
            float prior = (k + 1 == K_run) ? pr : (pr * 0.5f);
            if (prior < 1e-6f) prior = 1e-6f;
            pr -= prior;
            float pk = (th_ph[k] < 1e-6f) ? 1e-6f : th_ph[k];
            total_loss += kl_eff * pk * logf(pk / prior);
            dp_halt[k] += kl_eff * (logf(pk / prior) + 1.0f);
        }
    }
    float drem_next = 0.0f;
    for (size_t kk = K_run; kk > 0; --kk) {
        size_t k = kk - 1;
        for (size_t i = 0; i < T * D; ++i) dh_next[i] = dh_cur[i] + th_ph[k] * dh_mix[i];
        if (k + 1 < K_run) {
            float dlam = th_rem[k] * (dp_halt[k] - drem_next);
            float drem = dp_halt[k] * th_lam[k] + drem_next * (1.0f - th_lam[k]);
            drem_next = drem;
            float dhl = dlam * th_sig[k] * (1.0f - th_sig[k]);
            grad_accum[w->layout.halt_b.offset] += dhl;
            for (size_t d = 0; d < D; ++d) grad_accum[w->layout.halt_w.offset + d] += dhl * th_pool[k][d];
            for (size_t t = 0; t < T; ++t) {
                for (size_t d = 0; d < D; ++d) dh_next[t * D + d] += dhl * hw[d] * inv_t;
            }
        } else {
            drem_next = dp_halt[k];
        }
        MuskStatus st = block_bwd_tape(w, &w->layout.thought, &th_tapes[k], dh_next, T, ablation_mode,
                                       ops, grad_accum, dh_in, arena, prof);
        if (st != MUSK_OK) { musk_arena_rewind(arena, mark); return st; }
        float* gse = grad_accum + w->layout.step_emb.offset + k * D;
        for (size_t t = 0; t < T; ++t) {
            for (size_t d = 0; d < D; ++d) {
                gse[d] += dh_in[t * D + d];
                dh_stem[t * D + d] += 0.25f * dh_in[t * D + d];
            }
        }
        memcpy(dh_cur, dh_in, T * D * sizeof(float));
    }
    for (size_t i = 0; i < T * D; ++i) dh_stem[i] += dh_cur[i];
    MuskStatus st = block_bwd_tape(w, &w->layout.stem, &stem_tape, dh_stem, T, ablation_mode,
                                   ops, grad_accum, dh0, arena, prof);
    if (st != MUSK_OK) { musk_arena_rewind(arena, mark); return st; }
    float* ge = grad_accum + w->layout.byte_emb.offset;
    for (size_t t = 0; t < T; ++t) {
        int tok = tokens[t];
        if (tok < 0) tok = 0;
        if ((uint32_t)tok >= V) tok = (int)V - 1;
        for (size_t d = 0; d < D; ++d) ge[(size_t)tok * D + d] += dh0[t * D + d];
    }

    musk_arena_rewind(arena, mark);
    *out_loss = total_loss;
    if (out_exp_steps) *out_exp_steps = exp_steps;
    if (prof) prof->steps++;
    return MUSK_OK;
}

/* ---------------------------------------------------------------------------
 * X12S v1 (C++20 / PyTorch compatible) & XMSK v1 (faithful resumable + CRC64)
 * ------------------------------------------------------------------------- */
MuskStatus musk_seq_save_x12s(const MuskSeqWeights* w, int64_t opt_step, const char* path) {
    if (!w || !w->params || !path) return MUSK_ERR_NULL;
    FILE* f = fopen(path, "wb");
    if (!f) return MUSK_ERR_IO;
    uint32_t ver = 1;
    uint32_t meta[7] = {
        w->cfg.vocab_size, w->cfg.d_model, w->cfg.n_heads, w->cfg.d_kv,
        w->cfg.d_ff, w->cfg.max_thought_steps, w->cfg.max_seq
    };
    int ok = fwrite("X12S", 1, 4, f) == 4 &&
             fwrite(&ver, 4, 1, f) == 1 &&
             fwrite(meta, 4, 7, f) == 7 &&
             fwrite(&w->cfg.eps, 4, 1, f) == 1 &&
             fwrite(&opt_step, 8, 1, f) == 1 &&
             fwrite(w->params, sizeof(float), w->layout.total_params, f) == w->layout.total_params;
    fclose(f);
    return ok ? MUSK_OK : MUSK_ERR_IO;
}

MuskStatus musk_seq_load_x12s(MuskSeqWeights* w, int64_t* out_opt_step, const char* path) {
    if (!w || !path) return MUSK_ERR_NULL;
    FILE* f = fopen(path, "rb");
    if (!f) return MUSK_ERR_IO;
    char magic[4] = {0};
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "X12S", 4) != 0) {
        fclose(f); return MUSK_ERR_MAGIC;
    }
    uint32_t ver = 0, meta[7] = {0};
    float eps = 0.0f;
    int64_t step = 0;
    if (fread(&ver, 4, 1, f) != 1 || ver != 1 ||
        fread(meta, 4, 7, f) != 7 ||
        fread(&eps, 4, 1, f) != 1 ||
        fread(&step, 8, 1, f) != 1) {
        fclose(f); return MUSK_ERR_CORRUPT;
    }
    MuskSeqConfig cfg;
    cfg.vocab_size = meta[0]; cfg.d_model = meta[1]; cfg.n_heads = meta[2];
    cfg.d_kv = meta[3]; cfg.d_ff = meta[4]; cfg.max_thought_steps = meta[5];
    cfg.max_seq = meta[6]; cfg.eps = eps;
    MuskStatus st = musk_seq_weights_init(w, &cfg, 0);
    if (st != MUSK_OK) { fclose(f); return st; }
    if (fread(w->params, sizeof(float), w->layout.total_params, f) != w->layout.total_params ||
        !musk_all_finite_f32(w->params, w->layout.total_params)) {
        musk_seq_weights_free(w);
        fclose(f);
        return MUSK_ERR_CORRUPT;
    }
    fclose(f);
    if (out_opt_step) *out_opt_step = step;
    return MUSK_OK;
}

typedef struct XmskHeader {
    char magic[4];
    uint32_t version;
    MuskSeqConfig cfg;
    uint64_t total_params;
    int64_t opt_step;
    uint64_t data_cursor;
    uint64_t rng_s0;
    uint64_t rng_s1;
    int32_t rng_has_spare;
    int32_t reserved;
    double rng_spare;
} XmskHeader;

MuskStatus musk_seq_save_xmsk(const MuskSeqModel* m, const char* path) {
    if (!m || !m->w.params || !m->m_opt || !m->v_opt || !path) return MUSK_ERR_NULL;
    FILE* f = fopen(path, "wb");
    if (!f) return MUSK_ERR_IO;
    XmskHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "XMSK", 4);
    hdr.version = 1;
    hdr.cfg = m->w.cfg;
    hdr.total_params = (uint64_t)m->w.layout.total_params;
    hdr.opt_step = m->opt_step;
    hdr.data_cursor = m->data_cursor;
    hdr.rng_s0 = m->rng.s[0];
    hdr.rng_s1 = m->rng.s[1];
    hdr.rng_has_spare = m->rng.has_spare;
    hdr.rng_spare = m->rng.spare;

    uint64_t chk = musk_fnv1a64(&hdr, sizeof(hdr), 0);
    size_t nbytes = m->w.layout.total_params * sizeof(float);
    chk = musk_fnv1a64(m->w.params, nbytes, chk);
    chk = musk_fnv1a64(m->m_opt, nbytes, chk);
    chk = musk_fnv1a64(m->v_opt, nbytes, chk);

    int ok = fwrite(&hdr, sizeof(hdr), 1, f) == 1 &&
             fwrite(m->w.params, 1, nbytes, f) == nbytes &&
             fwrite(m->m_opt, 1, nbytes, f) == nbytes &&
             fwrite(m->v_opt, 1, nbytes, f) == nbytes &&
             fwrite(&chk, sizeof(chk), 1, f) == 1;
    fclose(f);
    return ok ? MUSK_OK : MUSK_ERR_IO;
}

static MuskStatus read_xmsk_impl(MuskSeqModel* m, MuskSeqWeights* w_only, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return MUSK_ERR_IO;
    XmskHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, "XMSK", 4) != 0) {
        fclose(f); return MUSK_ERR_MAGIC;
    }
    if (hdr.version != 1) { fclose(f); return MUSK_ERR_CORRUPT; }
    MuskStatus st = musk_seq_validate_cfg(&hdr.cfg);
    if (st != MUSK_OK) { fclose(f); return st; }
    MuskSeqLayout lay = musk_seq_build_layout(&hdr.cfg);
    if (hdr.total_params != (uint64_t)lay.total_params) { fclose(f); return MUSK_ERR_CORRUPT; }
    size_t n = lay.total_params;
    size_t nbytes = n * sizeof(float);

    float* pbuf = (float*)musk_aligned_alloc(nbytes, MUSK_ALIGN);
    float* mbuf = (float*)musk_aligned_alloc(nbytes, MUSK_ALIGN);
    float* vbuf = (float*)musk_aligned_alloc(nbytes, MUSK_ALIGN);
    uint64_t file_chk = 0;
    if (!pbuf || !mbuf || !vbuf) {
        musk_aligned_free(pbuf); musk_aligned_free(mbuf); musk_aligned_free(vbuf);
        fclose(f); return MUSK_ERR_OOM;
    }
    int read_ok = fread(pbuf, 1, nbytes, f) == nbytes &&
                  fread(mbuf, 1, nbytes, f) == nbytes &&
                  fread(vbuf, 1, nbytes, f) == nbytes &&
                  fread(&file_chk, sizeof(file_chk), 1, f) == 1;
    fclose(f);
    if (!read_ok) {
        musk_aligned_free(pbuf); musk_aligned_free(mbuf); musk_aligned_free(vbuf);
        return MUSK_ERR_CORRUPT;
    }
    uint64_t chk = musk_fnv1a64(&hdr, sizeof(hdr), 0);
    chk = musk_fnv1a64(pbuf, nbytes, chk);
    chk = musk_fnv1a64(mbuf, nbytes, chk);
    chk = musk_fnv1a64(vbuf, nbytes, chk);
    if (chk != file_chk || !musk_all_finite_f32(pbuf, n)) {
        musk_aligned_free(pbuf); musk_aligned_free(mbuf); musk_aligned_free(vbuf);
        return MUSK_ERR_CORRUPT;
    }

    if (m) {
        st = musk_seq_model_init(m, &hdr.cfg, 0);
        if (st != MUSK_OK) {
            musk_aligned_free(pbuf); musk_aligned_free(mbuf); musk_aligned_free(vbuf);
            return st;
        }
        memcpy(m->w.params, pbuf, nbytes);
        memcpy(m->m_opt, mbuf, nbytes);
        memcpy(m->v_opt, vbuf, nbytes);
        m->opt_step = hdr.opt_step;
        m->data_cursor = hdr.data_cursor;
        m->rng.s[0] = hdr.rng_s0;
        m->rng.s[1] = hdr.rng_s1;
        m->rng.has_spare = hdr.rng_has_spare;
        m->rng.spare = hdr.rng_spare;
    } else if (w_only) {
        st = musk_seq_weights_init(w_only, &hdr.cfg, 0);
        if (st != MUSK_OK) {
            musk_aligned_free(pbuf); musk_aligned_free(mbuf); musk_aligned_free(vbuf);
            return st;
        }
        memcpy(w_only->params, pbuf, nbytes);
    }
    musk_aligned_free(pbuf); musk_aligned_free(mbuf); musk_aligned_free(vbuf);
    return MUSK_OK;
}

MuskStatus musk_seq_load_xmsk(MuskSeqModel* m, const char* path) {
    if (!m || !path) return MUSK_ERR_NULL;
    return read_xmsk_impl(m, NULL, path);
}

MuskStatus musk_seq_load_xmsk_weights_only(MuskSeqWeights* w, const char* path) {
    if (!w || !path) return MUSK_ERR_NULL;
    return read_xmsk_impl(NULL, w, path);
}
