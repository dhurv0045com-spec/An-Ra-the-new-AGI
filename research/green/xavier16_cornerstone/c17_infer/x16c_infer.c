#define _POSIX_C_SOURCE 200809L
#include "x16c_infer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a64(const void* data, size_t n, uint64_t seed) {
    uint64_t h = (seed == 0) ? 14695981039346656037ULL : seed;
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sig_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

#pragma pack(push, 1)
typedef struct {
    char magic[4];
    uint32_t version;
    int32_t vocab_size, d_model, n_heads, window, n_kv_heads, d_kv;
    int32_t n_experts, top_k, d_ff, d_ff_block, conv_groups, rel_rank;
    int32_t d_belief, max_thought_steps;
    float rare_expert_floor;
    uint64_t n_params;
} X16CHdr;

typedef struct {
    uint32_t max_seq;
    uint32_t flags;
    float eps;
    float moe_grad_eps;
} X16CExtra;
#pragma pack(pop)

struct X16CModel {
    X16CHdr h;
    X16CExtra e;
    float* data;
    /* Pointers into data */
    const float *byte_emb, *conv3_w, *conv3_b, *conv5_w, *conv5_b;
    /* Local block */
    const float *l_n1, *l_qn, *l_kn, *l_wq, *l_wk, *l_wv, *l_wo;
    const float *l_n2, *l_wg, *l_wu, *l_wd;
    /* Global block */
    const float *g_n1, *g_qn, *g_kn, *g_wq, *g_wk, *g_wv, *g_wo;
    const float *g_rela, *g_relb, *g_relo;
    const float *g_mkq, *g_mkk, *g_mkv, *g_mkg, *g_mkrw, *g_mkrb, *g_mko;
    const float *g_n2, *g_wg, *g_wu, *g_wd;
    /* Reasoner block */
    const float *r_n1, *r_qn, *r_kn, *r_wq, *r_wk, *r_wv, *r_wo;
    const float *r_mkq, *r_mkk, *r_mkv, *r_mkg, *r_mkrw, *r_mkrb, *r_mko;
    const float *r_bin_w, *r_bin_b, *r_bg_w, *r_bg_b, *r_bo;
    const float *r_n2, *r_cent, *r_wg, *r_wu, *r_wd;
    /* Heads */
    const float *step_emb, *halt_w, *halt_b, *verif_w, *verif_b, *halt_vw;
    const float *final_norm, *lm_w, *lm_b, *logit_scale;
    const float *conf_w, *conf_b, *voi_w, *voi_b, *obs0, *obs2;
};

static void set_err(char* buf, size_t cap, const char* msg) {
    if (buf && cap > 0) {
        snprintf(buf, cap, "%s", msg);
    }
}

X16C_API X16CModel* x16c_load(const char* path, char* err_buf, size_t err_cap) {
    FILE* f = fopen(path, "rb");
    if (!f) { set_err(err_buf, err_cap, "fopen failed"); return NULL; }
    X16CHdr hdr;
    X16CExtra ext;
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr) ||
        fread(&ext, 1, sizeof(ext), f) != sizeof(ext)) {
        fclose(f); set_err(err_buf, err_cap, "short header"); return NULL;
    }
    if (memcmp(hdr.magic, "X16C", 4) != 0 || hdr.version != 1) {
        fclose(f); set_err(err_buf, err_cap, "bad magic or version"); return NULL;
    }
    size_t nbytes = (size_t)hdr.n_params * sizeof(float);
    float* data = (float*)malloc(nbytes);
    if (!data) { fclose(f); set_err(err_buf, err_cap, "oom"); return NULL; }
    if (fread(data, 1, nbytes, f) != nbytes) {
        free(data); fclose(f); set_err(err_buf, err_cap, "short payload"); return NULL;
    }
    uint64_t fchk = 0;
    if (fread(&fchk, 1, sizeof(fchk), f) != sizeof(fchk)) {
        free(data); fclose(f); set_err(err_buf, err_cap, "missing checksum"); return NULL;
    }
    fclose(f);
    uint64_t chk = fnv1a64(&hdr, sizeof(hdr), 0);
    chk = fnv1a64(&ext, sizeof(ext), chk);
    chk = fnv1a64(data, nbytes, chk);
    if (chk != fchk) {
        free(data); set_err(err_buf, err_cap, "checksum mismatch"); return NULL;
    }

    X16CModel* m = (X16CModel*)calloc(1, sizeof(X16CModel));
    m->h = hdr;
    m->e = ext;
    m->data = data;

    int D = hdr.d_model, V = hdr.vocab_size, H = hdr.n_heads, hd = D / H;
    int TK = hdr.n_kv_heads * hdr.d_kv, Hkv = hdr.n_kv_heads;
    int E = hdr.n_experts, df = hdr.d_ff, dfb = hdr.d_ff_block;
    int gi = D / hdr.conv_groups, rr = hdr.rel_rank, Db = hdr.d_belief;
    int MK = hdr.max_thought_steps;
    const float* p = data;
#define TAKE(field, cnt) do { m->field = p; p += (size_t)(cnt); } while (0)
    TAKE(byte_emb, V * D);
    TAKE(conv3_w, D * 3 * gi); TAKE(conv3_b, D);
    TAKE(conv5_w, D * 5 * gi); TAKE(conv5_b, D);
    /* Local */
    TAKE(l_n1, D); TAKE(l_qn, hd); TAKE(l_kn, hd);
    TAKE(l_wq, D * D); TAKE(l_wk, D * D); TAKE(l_wv, D * D); TAKE(l_wo, D * D);
    TAKE(l_n2, D); TAKE(l_wg, dfb * D); TAKE(l_wu, dfb * D); TAKE(l_wd, D * dfb);
    /* Global */
    TAKE(g_n1, D); TAKE(g_qn, hd); TAKE(g_kn, hd);
    TAKE(g_wq, D * D); TAKE(g_wk, D * D); TAKE(g_wv, D * D); TAKE(g_wo, D * D);
    TAKE(g_rela, rr * D); TAKE(g_relb, rr * D); TAKE(g_relo, D * rr);
    TAKE(g_mkq, TK * D); TAKE(g_mkk, TK * D); TAKE(g_mkv, TK * D);
    TAKE(g_mkg, 2 * Hkv * D); TAKE(g_mkrw, Hkv * D); TAKE(g_mkrb, Hkv); TAKE(g_mko, D * TK);
    TAKE(g_n2, D); TAKE(g_wg, dfb * D); TAKE(g_wu, dfb * D); TAKE(g_wd, D * dfb);
    /* Reasoner */
    TAKE(r_n1, D); TAKE(r_qn, hd); TAKE(r_kn, hd);
    TAKE(r_wq, D * D); TAKE(r_wk, D * D); TAKE(r_wv, D * D); TAKE(r_wo, D * D);
    TAKE(r_mkq, TK * D); TAKE(r_mkk, TK * D); TAKE(r_mkv, TK * D);
    TAKE(r_mkg, 2 * Hkv * D); TAKE(r_mkrw, Hkv * D); TAKE(r_mkrb, Hkv); TAKE(r_mko, D * TK);
    TAKE(r_bin_w, Db * D); TAKE(r_bin_b, Db);
    TAKE(r_bg_w, Db * (Db + D)); TAKE(r_bg_b, Db);
    TAKE(r_bo, D * Db);
    TAKE(r_n2, D); TAKE(r_cent, E * D);
    TAKE(r_wg, E * df * D); TAKE(r_wu, E * df * D); TAKE(r_wd, E * D * df);
    /* Heads */
    TAKE(step_emb, MK * D); TAKE(halt_w, D); TAKE(halt_b, 1);
    TAKE(verif_w, D); TAKE(verif_b, 1); TAKE(halt_vw, 1);
    TAKE(final_norm, D); TAKE(lm_w, V * D); TAKE(lm_b, V); TAKE(logit_scale, 1);
    TAKE(conf_w, D); TAKE(conf_b, 1);
    TAKE(voi_w, 5 * D); TAKE(voi_b, 5);
    TAKE(obs0, (D / 2) * D); TAKE(obs2, D * (D / 2));
#undef TAKE
    if ((size_t)(p - data) != (size_t)hdr.n_params) {
        free(data); free(m); set_err(err_buf, err_cap, "param layout mismatch"); return NULL;
    }
    return m;
}

X16C_API void x16c_free(X16CModel* m) {
    if (!m) return;
    free(m->data);
    free(m);
}

X16C_API int32_t x16c_vocab_size(const X16CModel* m) { return m ? m->h.vocab_size : 0; }
X16C_API int32_t x16c_d_model(const X16CModel* m) { return m ? m->h.d_model : 0; }
X16C_API uint64_t x16c_param_count(const X16CModel* m) { return m ? m->h.n_params : 0; }

static void rmsnorm_vec(float* out, const float* x, const float* g, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float ir = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * ir * g[i];
}

static void matvec(float* out, const float* W, const float* x, const float* b, int O, int I) {
    for (int o = 0; o < O; ++o) {
        const float* row = W + (size_t)o * I;
        float acc = b ? b[o] : 0.0f;
        for (int i = 0; i < I; ++i) acc += row[i] * x[i];
        out[o] = acc;
    }
}

static void rope_vec(float* x, int t, int H, int hd) {
    int half = hd / 2;
    for (int h = 0; h < H; ++h) {
        float* v = x + h * hd;
        for (int j = 0; j < half; ++j) {
            double inv = pow(10000.0, -2.0 * (double)j / (double)hd);
            double ang = (double)t * inv;
            float c = (float)cos(ang), s = (float)sin(ang);
            float a = v[2 * j], b = v[2 * j + 1];
            v[2 * j] = c * a - s * b;
            v[2 * j + 1] = s * a + c * b;
        }
    }
}

static void run_causal_attn(
    float* out_ctx, const float* n1_all, int T, int D, int H, int window, float eps,
    const float* qn, const float* kn, const float* wq, const float* wk, const float* wv, const float* wo
) {
    int hd = D / H;
    float* Q = (float*)calloc((size_t)T * D, sizeof(float));
    float* K = (float*)calloc((size_t)T * D, sizeof(float));
    float* V = (float*)calloc((size_t)T * D, sizeof(float));
    for (int t = 0; t < T; ++t) {
        const float* nt = n1_all + (size_t)t * D;
        float* qt = Q + (size_t)t * D;
        float* kt = K + (size_t)t * D;
        float* vt = V + (size_t)t * D;
        matvec(qt, wq, nt, NULL, D, D);
        matvec(kt, wk, nt, NULL, D, D);
        matvec(vt, wv, nt, NULL, D, D);
        for (int h = 0; h < H; ++h) {
            rmsnorm_vec(qt + h * hd, qt + h * hd, qn, hd, eps);
            rmsnorm_vec(kt + h * hd, kt + h * hd, kn, hd, eps);
        }
        rope_vec(qt, t, H, hd);
        rope_vec(kt, t, H, hd);
    }
    float scale = 1.0f / sqrtf((float)hd);
    float* scores = (float*)malloc((size_t)T * sizeof(float));
    float* ctx = (float*)malloc((size_t)D * sizeof(float));
    for (int t = 0; t < T; ++t) {
        int s0 = (window >= T) ? 0 : ((t - window + 1 > 0) ? (t - window + 1) : 0);
        for (int h = 0; h < H; ++h) {
            const float* qt = Q + (size_t)t * D + h * hd;
            float mx = -1e30f;
            for (int s = s0; s <= t; ++s) {
                const float* ks = K + (size_t)s * D + h * hd;
                float dot = 0.0f;
                for (int j = 0; j < hd; ++j) dot += qt[j] * ks[j];
                scores[s] = dot * scale;
                if (scores[s] > mx) mx = scores[s];
            }
            float denom = 0.0f;
            for (int s = s0; s <= t; ++s) { scores[s] = expf(scores[s] - mx); denom += scores[s]; }
            for (int j = 0; j < hd; ++j) ctx[h * hd + j] = 0.0f;
            for (int s = s0; s <= t; ++s) {
                float w = scores[s] / denom;
                const float* vs = V + (size_t)s * D + h * hd;
                for (int j = 0; j < hd; ++j) ctx[h * hd + j] += w * vs[j];
            }
        }
        matvec(out_ctx + (size_t)t * D, wo, ctx, NULL, D, D);
    }
    free(Q); free(K); free(V); free(scores); free(ctx);
}

static void run_deltakv(
    float* out_mk, const float* n1_all, int T, int D, int Hkv, int K,
    int use_trust_reset, int use_memory, int ablation_mode,
    const float* mq, const float* mk, const float* mv, const float* mg,
    const float* mrw, const float* mrb, const float* mo
) {
    int TK = Hkv * K;
    float* S = (float*)calloc((size_t)Hkv * K * K, sizeof(float));
    float* qr = (float*)malloc((size_t)TK * sizeof(float));
    float* kr = (float*)malloc((size_t)TK * sizeof(float));
    float* vr = (float*)malloc((size_t)TK * sizeof(float));
    float* gr = (float*)malloc((size_t)2 * Hkv * sizeof(float));
    float* rr = (float*)malloc((size_t)Hkv * sizeof(float));
    float* y = (float*)malloc((size_t)TK * sizeof(float));
    float* y_eff = (float*)malloc((size_t)TK * sizeof(float));

    for (int t = 0; t < T; ++t) {
        const float* nt = n1_all + (size_t)t * D;
        matvec(qr, mq, nt, NULL, TK, D);
        matvec(kr, mk, nt, NULL, TK, D);
        matvec(vr, mv, nt, NULL, TK, D);
        matvec(gr, mg, nt, NULL, 2 * Hkv, D);
        if (use_trust_reset) matvec(rr, mrw, nt, mrb, Hkv, D);
        for (int h = 0; h < Hkv; ++h) {
            float* qh = qr + h * K;
            float* kh = kr + h * K;
            float* vh = vr + h * K;
            float* yh = y + h * K;
            float qn = 0.0f, kn = 0.0f;
            for (int j = 0; j < K; ++j) { qn += qh[j] * qh[j]; kn += kh[j] * kh[j]; }
            qn = 1.0f / sqrtf(qn + 1e-6f);
            kn = 1.0f / sqrtf(kn + 1e-6f);
            for (int j = 0; j < K; ++j) { qh[j] *= qn; kh[j] *= kn; }
            float lam = 0.5f + 0.49f * sig_f(gr[2 * h]);
            if (use_trust_reset) lam *= sig_f(rr[h]);
            float beta = sig_f(gr[2 * h + 1]);
            float* Sh = S + (size_t)h * K * K;
            for (int i = 0; i < K; ++i) {
                float pred = 0.0f;
                for (int j = 0; j < K; ++j) pred += Sh[i * K + j] * kh[j];
                float err = beta * (vh[i] - pred);
                for (int j = 0; j < K; ++j) Sh[i * K + j] = lam * Sh[i * K + j] + err * kh[j];
            }
            for (int i = 0; i < K; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < K; ++j) acc += Sh[i * K + j] * qh[j];
                yh[i] = acc;
            }
        }
        if (!use_memory || ablation_mode == 1) {
            memset(y_eff, 0, (size_t)TK * sizeof(float));
        } else if (ablation_mode == 2) {
            for (int h = 0; h < Hkv; ++h)
                for (int j = 0; j < K; ++j)
                    y_eff[h * K + j] = y[h * K + (j + 1) % K];
        } else {
            memcpy(y_eff, y, (size_t)TK * sizeof(float));
        }
        matvec(out_mk + (size_t)t * D, mo, y_eff, NULL, D, TK);
    }
    free(S); free(qr); free(kr); free(vr); free(gr); free(rr); free(y); free(y_eff);
}

static void run_swiglu(float* out, const float* x, const float* wg, const float* wu, const float* wd, int D, int Fdim) {
    float* h = (float*)malloc((size_t)Fdim * sizeof(float));
    float* u = (float*)malloc((size_t)Fdim * sizeof(float));
    matvec(h, wg, x, NULL, Fdim, D);
    matvec(u, wu, x, NULL, Fdim, D);
    for (int i = 0; i < Fdim; ++i) h[i] = silu_f(h[i]) * u[i];
    matvec(out, wd, h, NULL, D, Fdim);
    free(h); free(u);
}

X16C_API int32_t x16c_forward(
    const X16CModel* m,
    const int32_t* tokens,
    int32_t seq_len,
    int32_t max_k,
    int32_t ablation_mode,
    float* out_logits,
    float* out_conf,
    float* out_exp_steps
) {
    if (!m || !tokens || seq_len <= 0 || seq_len > (int32_t)m->e.max_seq || !out_logits) return -1;
    int T = seq_len, D = m->h.d_model, V = m->h.vocab_size, H = m->h.n_heads;
    int Hkv = m->h.n_kv_heads, K = m->h.d_kv, E = m->h.n_experts, df = m->h.d_ff;
    int dfb = m->h.d_ff_block, G = m->h.conv_groups, gi = D / G;
    int rr = m->h.rel_rank, Db = m->h.d_belief;
    int use_rel = (m->e.flags & 1) != 0;
    int use_tr  = (m->e.flags & 2) != 0;
    int use_mem = (m->e.flags & 4) != 0;
    int use_moe = (m->e.flags & 8) != 0;
    int fix_d   = (m->e.flags & 16) != 0;
    int use_vs  = (m->e.flags & 32) != 0;
    float eps = m->e.eps;
    int K_max = (max_k > 0) ? max_k : m->h.max_thought_steps;

    float* emb = (float*)calloc((size_t)T * D, sizeof(float));
    float* h0  = (float*)calloc((size_t)T * D, sizeof(float));
    float* n1  = (float*)calloc((size_t)T * D, sizeof(float));
    float* a1  = (float*)calloc((size_t)T * D, sizeof(float));
    float* mk1 = (float*)calloc((size_t)T * D, sizeof(float));
    float* tmp = (float*)calloc((size_t)D, sizeof(float));
    float* tmp2 = (float*)calloc((size_t)D, sizeof(float));

    for (int t = 0; t < T; ++t) {
        int tok = tokens[t];
        if (tok < 0) tok = 0;
        if (tok >= V) tok = V - 1;
        memcpy(emb + (size_t)t * D, m->byte_emb + (size_t)tok * D, (size_t)D * sizeof(float));
    }
    /* Causal Conv1d k=3 + k=5 */
    int ch_per_g = D / G;
    for (int t = 0; t < T; ++t) {
        for (int o = 0; o < D; ++o) {
            int g = o / ch_per_g;
            int c0 = g * gi;
            float s3 = m->conv3_b[o], s5 = m->conv5_b[o];
            const float* w3 = m->conv3_w + (size_t)o * 3 * gi;
            const float* w5 = m->conv5_w + (size_t)o * 5 * gi;
            for (int tap = 0; tap < 3; ++tap) {
                int st = t - (2 - tap);
                if (st >= 0) {
                    const float* es = emb + (size_t)st * D + c0;
                    for (int ic = 0; ic < gi; ++ic) s3 += w3[tap * gi + ic] * es[ic];
                }
            }
            for (int tap = 0; tap < 5; ++tap) {
                int st = t - (4 - tap);
                if (st >= 0) {
                    const float* es = emb + (size_t)st * D + c0;
                    for (int ic = 0; ic < gi; ++ic) s5 += w5[tap * gi + ic] * es[ic];
                }
            }
            h0[(size_t)t * D + o] = emb[(size_t)t * D + o] + silu_f(s3 + s5);
        }
    }

    /* Local block */
    for (int t = 0; t < T; ++t) rmsnorm_vec(n1 + (size_t)t * D, h0 + (size_t)t * D, m->l_n1, D, eps);
    run_causal_attn(a1, n1, T, D, H, m->h.window, eps, m->l_qn, m->l_kn, m->l_wq, m->l_wk, m->l_wv, m->l_wo);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < D; ++i) h0[(size_t)t * D + i] += a1[(size_t)t * D + i];
        rmsnorm_vec(tmp, h0 + (size_t)t * D, m->l_n2, D, eps);
        run_swiglu(tmp2, tmp, m->l_wg, m->l_wu, m->l_wd, D, dfb);
        for (int i = 0; i < D; ++i) h0[(size_t)t * D + i] += tmp2[i];
    }

    /* Global block */
    for (int t = 0; t < T; ++t) rmsnorm_vec(n1 + (size_t)t * D, h0 + (size_t)t * D, m->g_n1, D, eps);
    run_causal_attn(a1, n1, T, D, H, T, eps, m->g_qn, m->g_kn, m->g_wq, m->g_wk, m->g_wv, m->g_wo);
    run_deltakv(mk1, n1, T, D, Hkv, K, use_tr, use_mem, ablation_mode,
                m->g_mkq, m->g_mkk, m->g_mkv, m->g_mkg, m->g_mkrw, m->g_mkrb, m->g_mko);
    float* ra = (float*)malloc((size_t)rr * sizeof(float));
    float* rb = (float*)malloc((size_t)rr * sizeof(float));
    float* h_glob = (float*)calloc((size_t)T * D, sizeof(float));
    for (int t = 0; t < T; ++t) {
        const float* nt = n1 + (size_t)t * D;
        if (use_rel) {
            matvec(ra, m->g_rela, nt, NULL, rr, D);
            matvec(rb, m->g_relb, nt, NULL, rr, D);
            for (int j = 0; j < rr; ++j) ra[j] = silu_f(ra[j]) * rb[j];
            matvec(tmp, m->g_relo, ra, NULL, D, rr);
        } else {
            memset(tmp, 0, (size_t)D * sizeof(float));
        }
        for (int i = 0; i < D; ++i)
            h_glob[(size_t)t * D + i] = h0[(size_t)t * D + i] + a1[(size_t)t * D + i] + tmp[i] + mk1[(size_t)t * D + i];
        rmsnorm_vec(tmp, h_glob + (size_t)t * D, m->g_n2, D, eps);
        run_swiglu(tmp2, tmp, m->g_wg, m->g_wu, m->g_wd, D, dfb);
        for (int i = 0; i < D; ++i) h_glob[(size_t)t * D + i] += tmp2[i];
    }
    free(ra); free(rb);

    /* Shared-weight recurrent reasoner */
    float* h_cur = (float*)malloc((size_t)T * D * sizeof(float));
    memcpy(h_cur, h_glob, (size_t)T * D * sizeof(float));
    float* belief = (float*)calloc((size_t)T * Db, sizeof(float));
    float* h_mix = (float*)calloc((size_t)T * D, sizeof(float));
    float* rem = (float*)malloc((size_t)T * sizeof(float));
    float* exps = (float*)calloc((size_t)T, sizeof(float));
    for (int t = 0; t < T; ++t) rem[t] = 1.0f;

    float* h_in = (float*)malloc((size_t)T * D * sizeof(float));
    float* b_cat = (float*)malloc((size_t)(Db + D) * sizeof(float));
    float* b_c = (float*)malloc((size_t)Db * sizeof(float));
    float* b_g = (float*)malloc((size_t)Db * sizeof(float));
    float* b_eff = (float*)malloc((size_t)Db * sizeof(float));
    float* pool_acc = (float*)malloc((size_t)D * sizeof(float));
    float* rlog = (float*)malloc((size_t)E * sizeof(float));
    float* praw = (float*)malloc((size_t)E * sizeof(float));
    float* pfl = (float*)malloc((size_t)E * sizeof(float));
    float* rprob = (float*)malloc((size_t)E * sizeof(float));
    int* chosen = (int*)malloc((size_t)E * sizeof(int));
    float* fe = (float*)malloc((size_t)D * sizeof(float));
    float* fsum = (float*)malloc((size_t)D * sizeof(float));
    int top_k = (m->h.top_k < E) ? m->h.top_k : E;
    float fl = m->h.rare_expert_floor;
    float ge = m->e.moe_grad_eps;
    int half_d = D / 2;

    for (int step = 0; step < K_max; ++step) {
        const float* se_base = (step < m->h.max_thought_steps) ? (m->step_emb + (size_t)step * D) : (m->step_emb + (size_t)(m->h.max_thought_steps - 1) * D);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < D; ++i) {
                float sin_v = 0.0f;
                if (i < half_d) {
                    float freq = expf(-(float)log(10000.0) * (float)i / (float)(half_d > 0 ? half_d : 1));
                    sin_v = sinf((float)(step + 1) * freq) * 0.05f;
                } else if (i < 2 * half_d) {
                    int ii = i - half_d;
                    float freq = expf(-(float)log(10000.0) * (float)ii / (float)(half_d > 0 ? half_d : 1));
                    sin_v = cosf((float)(step + 1) * freq) * 0.05f;
                }
                h_in[(size_t)t * D + i] = h_cur[(size_t)t * D + i] + 0.25f * h_glob[(size_t)t * D + i] + se_base[i] + sin_v;
            }
            rmsnorm_vec(n1 + (size_t)t * D, h_in + (size_t)t * D, m->r_n1, D, eps);
        }
        run_causal_attn(a1, n1, T, D, H, T, eps, m->r_qn, m->r_kn, m->r_wq, m->r_wk, m->r_wv, m->r_wo);
        run_deltakv(mk1, n1, T, D, Hkv, K, use_tr, use_mem, ablation_mode,
                    m->r_mkq, m->r_mkk, m->r_mkv, m->r_mkg, m->r_mkrw, m->r_mkrb, m->r_mko);

        memset(pool_acc, 0, (size_t)D * sizeof(float));
        for (int t = 0; t < T; ++t) {
            const float* nt = n1 + (size_t)t * D;
            float* bt = belief + (size_t)t * Db;
            matvec(b_c, m->r_bin_w, nt, m->r_bin_b, Db, D);
            memcpy(b_cat, bt, (size_t)Db * sizeof(float));
            memcpy(b_cat + Db, nt, (size_t)D * sizeof(float));
            matvec(b_g, m->r_bg_w, b_cat, m->r_bg_b, Db, Db + D);
            for (int j = 0; j < Db; ++j) {
                float gv = sig_f(b_g[j]);
                bt[j] = (1.0f - gv) * bt[j] + gv * tanhf(b_c[j]);
            }
            if (!use_mem || ablation_mode == 1) memset(b_eff, 0, (size_t)Db * sizeof(float));
            else if (ablation_mode == 2) { for (int j = 0; j < Db; ++j) b_eff[j] = bt[(j + 1) % Db]; }
            else memcpy(b_eff, bt, (size_t)Db * sizeof(float));
            matvec(tmp, m->r_bo, b_eff, NULL, D, Db);

            float* mid = h_cur + (size_t)t * D;
            for (int i = 0; i < D; ++i)
                mid[i] = h_in[(size_t)t * D + i] + a1[(size_t)t * D + i] + mk1[(size_t)t * D + i] + tmp[i];
            rmsnorm_vec(tmp, mid, m->r_n2, D, eps);

            /* DIA-11 Top-2 MoE */
            float mx = -1e30f;
            float inv_sd = 1.0f / sqrtf((float)D);
            for (int e = 0; e < E; ++e) {
                float acc = 0.0f;
                const float* ce = m->r_cent + (size_t)e * D;
                for (int i = 0; i < D; ++i) acc += ce[i] * tmp[i];
                rlog[e] = acc * inv_sd;
                if (rlog[e] > mx) mx = rlog[e];
            }
            float ds = 0.0f;
            for (int e = 0; e < E; ++e) { praw[e] = expf(rlog[e] - mx); ds += praw[e]; }
            for (int e = 0; e < E; ++e) { praw[e] /= ds; pfl[e] = (1.0f - fl) * praw[e] + fl / (float)E; }
            if (use_moe) {
                memset(chosen, 0, (size_t)E * sizeof(int));
                float tsum = 0.0f;
                for (int tk = 0; tk < top_k; ++tk) {
                    int bi = 0; float bv = -1.0f;
                    for (int e = 0; e < E; ++e) if (!chosen[e] && pfl[e] > bv) { bv = pfl[e]; bi = e; }
                    chosen[bi] = 1; tsum += bv;
                }
                if (tsum < 1e-6f) tsum = 1e-6f;
                for (int e = 0; e < E; ++e) {
                    float sw = chosen[e] ? (pfl[e] / tsum) : 0.0f;
                    rprob[e] = (1.0f - ge) * sw + ge * pfl[e];
                }
            } else {
                for (int e = 0; e < E; ++e) rprob[e] = 1.0f / (float)E;
            }
            memset(fsum, 0, (size_t)D * sizeof(float));
            for (int e = 0; e < E; ++e) {
                run_swiglu(fe, tmp, m->r_wg + (size_t)e * df * D, m->r_wu + (size_t)e * df * D, m->r_wd + (size_t)e * D * df, D, df);
                float w = rprob[e];
                for (int i = 0; i < D; ++i) fsum[i] += w * fe[i];
            }
            for (int i = 0; i < D; ++i) mid[i] += fsum[i];

            /* Verifier-driven causal prefix_mix halting */
            float ve_dot = m->verif_b[0];
            for (int i = 0; i < D; ++i) { ve_dot += m->verif_w[i] * mid[i]; pool_acc[i] += mid[i]; }
            float ve = sig_f(ve_dot);
            float pk;
            if (fix_d) {
                pk = 1.0f / (float)K_max;
            } else {
                float hl = m->halt_b[0];
                float invt = 1.0f / (float)(t + 1);
                for (int i = 0; i < D; ++i) hl += m->halt_w[i] * (pool_acc[i] * invt);
                if (use_vs) hl += m->halt_vw[0] * (ve - 0.5f);
                float lam = (step + 1 == K_max) ? 1.0f : sig_f(hl);
                pk = rem[t] * lam;
                rem[t] *= (1.0f - lam);
            }
            for (int i = 0; i < D; ++i) h_mix[(size_t)t * D + i] += pk * mid[i];
            exps[t] += pk * (float)(step + 1);
        }
    }

    float lscale = m->logit_scale[0];
    if (lscale < 0.25f) lscale = 0.25f;
    if (lscale > 8.0f) lscale = 8.0f;
    for (int t = 0; t < T; ++t) {
        rmsnorm_vec(tmp, h_mix + (size_t)t * D, m->final_norm, D, eps);
        matvec(out_logits + (size_t)t * V, m->lm_w, tmp, m->lm_b, V, D);
        for (int v = 0; v < V; ++v) out_logits[(size_t)t * V + v] *= lscale;
        if (out_conf) {
            float cdot = m->conf_b[0];
            for (int i = 0; i < D; ++i) cdot += m->conf_w[i] * tmp[i];
            out_conf[t] = sig_f(cdot);
        }
        if (out_exp_steps) out_exp_steps[t] = exps[t];
    }

    free(emb); free(h0); free(n1); free(a1); free(mk1); free(tmp); free(tmp2);
    free(h_glob); free(h_cur); free(belief); free(h_mix); free(rem); free(exps);
    free(h_in); free(b_cat); free(b_c); free(b_g); free(b_eff); free(pool_acc);
    free(rlog); free(praw); free(pfl); free(rprob); free(chosen); free(fe); free(fsum);
    return 0;
}
