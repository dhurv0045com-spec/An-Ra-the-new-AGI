#pragma once

#include "tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace x12seq {

using x12::MatF;
using x12::Rng;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
struct SeqConfig {
    size_t vocab_size = 260;
    size_t d_model = 64;
    size_t n_heads = 4;
    size_t d_kv = 16;
    size_t d_ff = 128;
    size_t max_thought_steps = 4;
    size_t max_seq = 256;
    float eps = 1e-5f;
};

// Lightweight flat parameter/gradient view into one contiguous buffer
struct SpanRef {
    size_t offset = 0;
    size_t size = 0;
};

struct SeqBlockLayout {
    SpanRef norm1, wq, wk, wv, wo;
    SpanRef mk_q, mk_k, mk_v, mk_g, mk_o;
    SpanRef norm2, w_gate, w_up, w_down;
};

struct SeqLayout {
    SpanRef byte_emb;      // [vocab, D]
    SeqBlockLayout stem;
    SeqBlockLayout thought;
    SpanRef step_emb;      // [max_K, D]
    SpanRef halt_w;        // [D]
    SpanRef halt_b;        // [1]
    SpanRef final_norm;    // [D]
    SpanRef lm_head_w;     // [vocab, D]
    SpanRef lm_head_b;     // [vocab]
    size_t total_params = 0;

    static SeqLayout build(const SeqConfig& cfg) {
        SeqLayout L;
        size_t off = 0;
        auto alloc = [&](size_t n) -> SpanRef {
            SpanRef s{off, n};
            off += n;
            return s;
        };
        const size_t D = cfg.d_model, K = cfg.d_kv, F = cfg.d_ff, V = cfg.vocab_size;
        L.byte_emb = alloc(V * D);
        auto alloc_blk = [&](SeqBlockLayout& b) {
            b.norm1 = alloc(D);
            b.wq = alloc(D * D);
            b.wk = alloc(D * D);
            b.wv = alloc(D * D);
            b.wo = alloc(D * D);
            b.mk_q = alloc(K * D);
            b.mk_k = alloc(K * D);
            b.mk_v = alloc(K * D);
            b.mk_g = alloc(2 * D);
            b.mk_o = alloc(D * K);
            b.norm2 = alloc(D);
            b.w_gate = alloc(F * D);
            b.w_up = alloc(F * D);
            b.w_down = alloc(D * F);
        };
        alloc_blk(L.stem);
        alloc_blk(L.thought);
        L.step_emb = alloc(cfg.max_thought_steps * D);
        L.halt_w = alloc(D);
        L.halt_b = alloc(1);
        L.final_norm = alloc(D);
        L.lm_head_w = alloc(V * D);
        L.lm_head_b = alloc(V);
        L.total_params = off;
        return L;
    }
};

// ---------------------------------------------------------------------------
// Fast inline float helpers
// ---------------------------------------------------------------------------
static inline float seq_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}

static inline float seq_silu(float x) { return x * seq_sigmoid(x); }

// y[T, O] = x[T, I] @ w[O, I]^T (+ optional bias b[O])
static inline void lin_fwd(const float* x, const float* w, const float* b, float* y, size_t T, size_t I, size_t O) {
    for (size_t t = 0; t < T; ++t) {
        const float* xt = x + t * I;
        float* yt = y + t * O;
        for (size_t o = 0; o < O; ++o) {
            const float* wo = w + o * I;
            float s = b ? b[o] : 0.0f;
            size_t i = 0;
#if defined(__AVX2__)
            __m256 acc = _mm256_setzero_ps();
            for (; i + 8 <= I; i += 8) {
                acc = x12::fmadd_ps_compat(_mm256_loadu_ps(xt + i), _mm256_loadu_ps(wo + i), acc);
            }
            s += x12::hsum256_ps(acc);
#endif
            for (; i < I; ++i) s += xt[i] * wo[i];
            yt[o] = s;
        }
    }
}

// Accumulates into gw[O, I], gb[O], dx[T, I]
static inline void lin_bwd(const float* x, const float* w, const float* dy, float* gw, float* gb, float* dx, size_t T, size_t I, size_t O) {
    for (size_t t = 0; t < T; ++t) {
        const float* xt = x + t * I;
        const float* dyt = dy + t * O;
        float* dxt = dx ? (dx + t * I) : nullptr;
        for (size_t o = 0; o < O; ++o) {
            const float d = dyt[o];
            if (gb) gb[o] += d;
            float* gwo = gw + o * I;
            const float* wo = w + o * I;
            size_t i = 0;
#if defined(__AVX2__)
            __m256 vd = _mm256_set1_ps(d);
            for (; i + 8 <= I; i += 8) {
                _mm256_storeu_ps(gwo + i, x12::fmadd_ps_compat(vd, _mm256_loadu_ps(xt + i), _mm256_loadu_ps(gwo + i)));
                if (dxt) _mm256_storeu_ps(dxt + i, x12::fmadd_ps_compat(vd, _mm256_loadu_ps(wo + i), _mm256_loadu_ps(dxt + i)));
            }
#endif
            for (; i < I; ++i) {
                gwo[i] += d * xt[i];
                if (dxt) dxt[i] += d * wo[i];
            }
        }
    }
}

static inline void rmsnorm_fwd(const float* x, const float* g, float* y, float* inv_rms, size_t T, size_t D, float eps) {
    const float inv_d = 1.0f / static_cast<float>(D);
    for (size_t t = 0; t < T; ++t) {
        const float* xt = x + t * D;
        float* yt = y + t * D;
        float ss = 0.0f;
        for (size_t d = 0; d < D; ++d) ss += xt[d] * xt[d];
        float ir = 1.0f / std::sqrt(ss * inv_d + eps);
        inv_rms[t] = ir;
        for (size_t d = 0; d < D; ++d) yt[d] = xt[d] * ir * g[d];
    }
}

static inline void rmsnorm_bwd(const float* x, const float* g, const float* inv_rms, const float* dy, float* gg, float* dx, size_t T, size_t D) {
    const float inv_d = 1.0f / static_cast<float>(D);
    for (size_t t = 0; t < T; ++t) {
        const float* xt = x + t * D;
        const float* dyt = dy + t * D;
        float* dxt = dx + t * D;
        const float ir = inv_rms[t];
        float dot = 0.0f;
        for (size_t d = 0; d < D; ++d) {
            float xn = xt[d] * ir;
            gg[d] += dyt[d] * xn;
            dot += dyt[d] * g[d] * xn;
        }
        const float coeff = dot * inv_d;
        for (size_t d = 0; d < D; ++d) {
            dxt[d] += ir * (dyt[d] * g[d] - coeff * (xt[d] * ir));
        }
    }
}

// ---------------------------------------------------------------------------
// Per-block forward cache (for exact analytic backward & BPTT)
// ---------------------------------------------------------------------------
struct BlockCache {
    size_t T = 0;
    std::vector<float> x_in, n1, ir1;
    std::vector<float> q, k, v, q_r, k_r, attn_probs, attn_ctx, attn_out;
    // Delta-KV cache
    std::vector<float> mk_qr, mk_kr, mk_v, mk_g;
    std::vector<float> mk_q, mk_k, mk_nq, mk_nk;
    std::vector<float> mk_lam, mk_beta, mk_sig0;
    std::vector<float> mk_S_prev;   // [T, K*K]
    std::vector<float> mk_e;        // [T, K]
    std::vector<float> mk_y_raw, mk_y, mk_out;
    std::vector<float> mid, n2, ir2;
    std::vector<float> fg, fu, fh, f_out;
};

struct ThoughtCache {
    std::vector<float> h_in, h_next;
    std::vector<float> h_pool;
    float halt_logit = 0.0f;
    float sig = 0.0f;
    float lam = 0.0f;
    float p_halt = 0.0f;
    float rem_before = 1.0f;
    BlockCache blk;
};

struct ForwardCache {
    size_t T = 0;
    size_t K_run = 0;
    int ablation_mode = 0;
    std::vector<int> tokens;
    std::vector<float> h0;
    BlockCache stem;
    std::vector<ThoughtCache> thoughts;
    std::vector<float> h_mix;
    std::vector<float> n_final, ir_final;
    std::vector<float> logits;
    float expected_steps = 1.0f;
};

// ---------------------------------------------------------------------------
// Xavier12SeqModel: Pure C++20 Byte-Level Sequence Reasoning Transformer
// ---------------------------------------------------------------------------
struct Xavier12SeqModel {
    SeqConfig cfg;
    SeqLayout layout;
    std::vector<float> params;
    std::vector<float> m_opt;
    std::vector<float> v_opt;
    int64_t opt_step = 0;

    // Precomputed RoPE cos/sin [max_seq, head_dim/2]
    std::vector<float> rope_cos, rope_sin;

    Xavier12SeqModel() = default;
    explicit Xavier12SeqModel(const SeqConfig& c, uint64_t seed = 12801ULL) : cfg(c) {
        layout = SeqLayout::build(cfg);
        params.assign(layout.total_params, 0.0f);
        m_opt.assign(layout.total_params, 0.0f);
        v_opt.assign(layout.total_params, 0.0f);
        init_rope();
        init_weights(seed);
    }

    void init_rope() {
        const size_t hd = cfg.d_model / cfg.n_heads;
        const size_t half = hd / 2;
        rope_cos.assign(cfg.max_seq * half, 1.0f);
        rope_sin.assign(cfg.max_seq * half, 0.0f);
        for (size_t pos = 0; pos < cfg.max_seq; ++pos) {
            for (size_t p = 0; p < half; ++p) {
                double inv_freq = std::pow(10000.0, -2.0 * static_cast<double>(p) / static_cast<double>(hd));
                double angle = static_cast<double>(pos) * inv_freq;
                rope_cos[pos * half + p] = static_cast<float>(std::cos(angle));
                rope_sin[pos * half + p] = static_cast<float>(std::sin(angle));
            }
        }
    }

    void init_weights(uint64_t seed) {
        Rng rng(seed);
        auto init_mat = [&](SpanRef sp, float std) {
            for (size_t i = 0; i < sp.size; ++i) params[sp.offset + i] = static_cast<float>(rng.normal01()) * std;
        };
        auto init_ones = [&](SpanRef sp) {
            for (size_t i = 0; i < sp.size; ++i) params[sp.offset + i] = 1.0f;
        };
        const float sd_d = 1.0f / std::sqrt(static_cast<float>(cfg.d_model));
        const float sd_k = 1.0f / std::sqrt(static_cast<float>(cfg.d_kv));
        const float sd_f = 1.0f / std::sqrt(static_cast<float>(cfg.d_ff));
        init_mat(layout.byte_emb, 0.08f);
        auto init_blk = [&](const SeqBlockLayout& b) {
            init_ones(b.norm1);
            init_mat(b.wq, sd_d * 0.7f);
            init_mat(b.wk, sd_d * 0.7f);
            init_mat(b.wv, sd_d * 0.7f);
            init_mat(b.wo, sd_d * 0.35f);
            init_mat(b.mk_q, sd_d * 0.7f);
            init_mat(b.mk_k, sd_d * 0.7f);
            init_mat(b.mk_v, sd_d * 0.7f);
            init_mat(b.mk_g, sd_d * 0.5f);
            init_mat(b.mk_o, sd_k * 0.35f);
            init_ones(b.norm2);
            init_mat(b.w_gate, sd_d * 0.7f);
            init_mat(b.w_up, sd_d * 0.7f);
            init_mat(b.w_down, sd_f * 0.35f);
        };
        init_blk(layout.stem);
        init_blk(layout.thought);
        init_mat(layout.step_emb, 0.05f);
        init_mat(layout.halt_w, sd_d * 0.5f);
        params[layout.halt_b.offset] = -0.8f;
        init_ones(layout.final_norm);
        init_mat(layout.lm_head_w, sd_d * 0.5f);
    }

    inline const float* p(SpanRef s) const { return params.data() + s.offset; }
    inline float* pm(SpanRef s) { return params.data() + s.offset; }

    uint64_t weight_hash() const {
        uint64_t h = 14695981039346656037ULL;
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(params.data());
        const size_t n = params.size() * sizeof(float);
        for (size_t i = 0; i < n; ++i) {
            h ^= bytes[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    // Apply RoPE in-place (or backward with inv=true)
    void apply_rope(const float* in, float* out, size_t T, bool inv) const {
        const size_t D = cfg.d_model, H = cfg.n_heads, hd = D / H, half = hd / 2;
        for (size_t t = 0; t < T; ++t) {
            const float* cs = rope_cos.data() + t * half;
            const float* sn = rope_sin.data() + t * half;
            for (size_t h = 0; h < H; ++h) {
                const float* src = in + t * D + h * hd;
                float* dst = out + t * D + h * hd;
                for (size_t q = 0; q < half; ++q) {
                    float a = src[2 * q], b = src[2 * q + 1];
                    float c = cs[q], s = sn[q];
                    if (!inv) {
                        dst[2 * q] = c * a - s * b;
                        dst[2 * q + 1] = s * a + c * b;
                    } else {
                        dst[2 * q] = c * a + s * b;
                        dst[2 * q + 1] = -s * a + c * b;
                    }
                }
            }
        }
    }

    // Block forward (ablation_mode: 0=clean, 1=mute Delta-KV, 2=sham norm-matched Delta-KV)
    void block_fwd(const SeqBlockLayout& bl, const float* x, float* y_out, size_t T, int ablation_mode, BlockCache& c) const {
        const size_t D = cfg.d_model, H = cfg.n_heads, hd = D / H, K = cfg.d_kv, F = cfg.d_ff;
        c.T = T;
        c.x_in.assign(x, x + T * D);
        c.n1.resize(T * D);
        c.ir1.resize(T);
        rmsnorm_fwd(x, p(bl.norm1), c.n1.data(), c.ir1.data(), T, D, cfg.eps);

        // 1) Multi-head Causal RoPE Self-Attention
        c.q.resize(T * D); c.k.resize(T * D); c.v.resize(T * D);
        c.q_r.resize(T * D); c.k_r.resize(T * D);
        lin_fwd(c.n1.data(), p(bl.wq), nullptr, c.q.data(), T, D, D);
        lin_fwd(c.n1.data(), p(bl.wk), nullptr, c.k.data(), T, D, D);
        lin_fwd(c.n1.data(), p(bl.wv), nullptr, c.v.data(), T, D, D);
        apply_rope(c.q.data(), c.q_r.data(), T, false);
        apply_rope(c.k.data(), c.k_r.data(), T, false);

        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        c.attn_probs.assign(H * T * T, 0.0f);
        c.attn_ctx.assign(T * D, 0.0f);
        for (size_t h = 0; h < H; ++h) {
            float* ph = c.attn_probs.data() + h * T * T;
            for (size_t i = 0; i < T; ++i) {
                const float* qi = c.q_r.data() + i * D + h * hd;
                float* prow = ph + i * T;
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j <= i; ++j) {
                    const float* kj = c.k_r.data() + j * D + h * hd;
                    float dot = 0.0f;
                    for (size_t u = 0; u < hd; ++u) dot += qi[u] * kj[u];
                    float sc = dot * scale;
                    prow[j] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (size_t j = 0; j <= i; ++j) {
                    float e = std::exp(prow[j] - mx);
                    prow[j] = e;
                    sum += e;
                }
                const float inv_s = 1.0f / sum;
                float* ctx_i = c.attn_ctx.data() + i * D + h * hd;
                for (size_t j = 0; j <= i; ++j) {
                    float w = prow[j] * inv_s;
                    prow[j] = w;
                    const float* vj = c.v.data() + j * D + h * hd;
                    for (size_t u = 0; u < hd; ++u) ctx_i[u] += w * vj[u];
                }
            }
        }
        c.attn_out.resize(T * D);
        lin_fwd(c.attn_ctx.data(), p(bl.wo), nullptr, c.attn_out.data(), T, D, D);

        // 2) Associative Fast Delta-KV Working Memory
        c.mk_qr.resize(T * K); c.mk_kr.resize(T * K); c.mk_v.resize(T * K); c.mk_g.resize(T * 2);
        lin_fwd(c.n1.data(), p(bl.mk_q), nullptr, c.mk_qr.data(), T, D, K);
        lin_fwd(c.n1.data(), p(bl.mk_k), nullptr, c.mk_kr.data(), T, D, K);
        lin_fwd(c.n1.data(), p(bl.mk_v), nullptr, c.mk_v.data(), T, D, K);
        lin_fwd(c.n1.data(), p(bl.mk_g), nullptr, c.mk_g.data(), T, D, 2);

        c.mk_q.resize(T * K); c.mk_k.resize(T * K);
        c.mk_nq.resize(T); c.mk_nk.resize(T);
        c.mk_lam.resize(T); c.mk_beta.resize(T); c.mk_sig0.resize(T);
        c.mk_S_prev.assign(T * K * K, 0.0f);
        c.mk_e.assign(T * K, 0.0f);
        c.mk_y_raw.assign(T * K, 0.0f);
        c.mk_y.assign(T * K, 0.0f);

        std::vector<float> S(K * K, 0.0f);
        std::vector<float> pred(K, 0.0f);
        for (size_t t = 0; t < T; ++t) {
            float* qr = c.mk_qr.data() + t * K;
            float* kr = c.mk_kr.data() + t * K;
            float* qt = c.mk_q.data() + t * K;
            float* kt = c.mk_k.data() + t * K;
            const float* vt = c.mk_v.data() + t * K;
            float sq = 1e-6f, sk = 1e-6f;
            for (size_t j = 0; j < K; ++j) { sq += qr[j] * qr[j]; sk += kr[j] * kr[j]; }
            float nq = std::sqrt(sq), nk = std::sqrt(sk);
            c.mk_nq[t] = nq; c.mk_nk[t] = nk;
            for (size_t j = 0; j < K; ++j) { qt[j] = qr[j] / nq; kt[j] = kr[j] / nk; }
            float s0 = seq_sigmoid(c.mk_g[t * 2 + 0]);
            float beta = seq_sigmoid(c.mk_g[t * 2 + 1]);
            float lam = 0.5f + 0.49f * s0;
            c.mk_sig0[t] = s0; c.mk_lam[t] = lam; c.mk_beta[t] = beta;

            std::memcpy(c.mk_S_prev.data() + t * K * K, S.data(), K * K * sizeof(float));
            float* et = c.mk_e.data() + t * K;
            for (size_t i = 0; i < K; ++i) {
                float p_i = 0.0f;
                const float* Si = S.data() + i * K;
                for (size_t j = 0; j < K; ++j) p_i += Si[j] * kt[j];
                pred[i] = p_i;
                et[i] = vt[i] - p_i;
            }
            for (size_t i = 0; i < K; ++i) {
                float* Si = S.data() + i * K;
                const float bei = beta * et[i];
                for (size_t j = 0; j < K; ++j) Si[j] = lam * Si[j] + bei * kt[j];
            }
            float* yr = c.mk_y_raw.data() + t * K;
            float* y_eff = c.mk_y.data() + t * K;
            for (size_t i = 0; i < K; ++i) {
                float s = 0.0f;
                const float* Si = S.data() + i * K;
                for (size_t j = 0; j < K; ++j) s += Si[j] * qt[j];
                yr[i] = s;
            }
            if (ablation_mode == 1) {
                // Mute: zero memory output
                std::memset(y_eff, 0, K * sizeof(float));
            } else if (ablation_mode == 2) {
                // Norm-matched sham: circular channel roll preserving exact L2 norm
                for (size_t i = 0; i < K; ++i) y_eff[i] = yr[(i + 1) % K];
            } else {
                std::memcpy(y_eff, yr, K * sizeof(float));
            }
        }
        c.mk_out.resize(T * D);
        lin_fwd(c.mk_y.data(), p(bl.mk_o), nullptr, c.mk_out.data(), T, K, D);

        // Residual 1
        c.mid.resize(T * D);
        for (size_t i = 0; i < T * D; ++i) c.mid[i] = x[i] + c.attn_out[i] + c.mk_out[i];

        // 3) Pre-RMSNorm + SwiGLU FFN
        c.n2.resize(T * D);
        c.ir2.resize(T);
        rmsnorm_fwd(c.mid.data(), p(bl.norm2), c.n2.data(), c.ir2.data(), T, D, cfg.eps);
        c.fg.resize(T * F); c.fu.resize(T * F); c.fh.resize(T * F);
        lin_fwd(c.n2.data(), p(bl.w_gate), nullptr, c.fg.data(), T, D, F);
        lin_fwd(c.n2.data(), p(bl.w_up), nullptr, c.fu.data(), T, D, F);
        for (size_t i = 0; i < T * F; ++i) c.fh[i] = seq_silu(c.fg[i]) * c.fu[i];
        c.f_out.resize(T * D);
        lin_fwd(c.fh.data(), p(bl.w_down), nullptr, c.f_out.data(), T, F, D);
        for (size_t i = 0; i < T * D; ++i) y_out[i] = c.mid[i] + c.f_out[i];
    }

    // Exact analytic block backward (accumulates into `grad`, writes `dx_out`)
    void block_bwd(const SeqBlockLayout& bl, const BlockCache& c, const float* dy_out, float* grad, float* dx_out) const {
        const size_t T = c.T, D = cfg.d_model, H = cfg.n_heads, hd = D / H, K = cfg.d_kv, F = cfg.d_ff;
        auto gm = [&](SpanRef s) { return grad + s.offset; };

        // 3) SwiGLU FFN backward
        std::vector<float> dfh(T * F, 0.0f);
        lin_bwd(c.fh.data(), p(bl.w_down), dy_out, gm(bl.w_down), nullptr, dfh.data(), T, F, D);
        std::vector<float> dfg(T * F), dfu(T * F);
        for (size_t i = 0; i < T * F; ++i) {
            float g = c.fg[i];
            float s = seq_sigmoid(g);
            dfu[i] = dfh[i] * (g * s);
            dfg[i] = dfh[i] * c.fu[i] * s * (1.0f + g * (1.0f - s));
        }
        std::vector<float> dn2(T * D, 0.0f);
        lin_bwd(c.n2.data(), p(bl.w_gate), dfg.data(), gm(bl.w_gate), nullptr, dn2.data(), T, D, F);
        lin_bwd(c.n2.data(), p(bl.w_up), dfu.data(), gm(bl.w_up), nullptr, dn2.data(), T, D, F);
        std::vector<float> dmid(dy_out, dy_out + T * D);
        rmsnorm_bwd(c.mid.data(), p(bl.norm2), c.ir2.data(), dn2.data(), gm(bl.norm2), dmid.data(), T, D);

        // 2) Delta-KV Working Memory exact BPTT
        std::vector<float> dmk_y(T * K, 0.0f);
        lin_bwd(c.mk_y.data(), p(bl.mk_o), dmid.data(), gm(bl.mk_o), nullptr, dmk_y.data(), T, K, D);
        std::vector<float> dmk_qr(T * K, 0.0f), dmk_kr(T * K, 0.0f), dmk_v(T * K, 0.0f), dmk_g(T * 2, 0.0f);
        std::vector<float> dS(K * K, 0.0f), dS_prev(K * K, 0.0f), S_t(K * K, 0.0f);
        std::vector<float> dq_t(K), dk_t(K), de_t(K);
        for (size_t tt = T; tt > 0; --tt) {
            const size_t t = tt - 1;
            const float* dy = dmk_y.data() + t * K;
            const float* qt = c.mk_q.data() + t * K;
            const float* kt = c.mk_k.data() + t * K;
            const float* et = c.mk_e.data() + t * K;
            const float* Sp = c.mk_S_prev.data() + t * K * K;
            const float lam = c.mk_lam[t], beta = c.mk_beta[t], s0 = c.mk_sig0[t];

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
                    const float dsij = dS[i * K + j];
                    dlam += dsij * Sp[i * K + j];
                    dbeta += dsij * et[i] * kt[j];
                    de_i += dsij * kt[j];
                }
                de_t[i] = beta * de_i;
            }
            for (size_t j = 0; j < K; ++j) {
                float dk_j = 0.0f;
                for (size_t i = 0; i < K; ++i) dk_j += dS[i * K + j] * et[i];
                dk_t[j] = beta * dk_j;
            }
            // dp = -de_t; dS_prev = lam*dS + outer(dp, k); dk += Sp^T @ dp
            for (size_t i = 0; i < K; ++i) dmk_v[t * K + i] = de_t[i];
            for (size_t i = 0; i < K; ++i) {
                const float dp_i = -de_t[i];
                for (size_t j = 0; j < K; ++j) {
                    dS_prev[i * K + j] = lam * dS[i * K + j] + dp_i * kt[j];
                }
            }
            for (size_t j = 0; j < K; ++j) {
                float s = 0.0f;
                for (size_t i = 0; i < K; ++i) s += Sp[i * K + j] * (-de_t[i]);
                dk_t[j] += s;
            }
            dS.swap(dS_prev);

            // L2 norm backward for q, k
            float dot_q = 0.0f, dot_k = 0.0f;
            for (size_t j = 0; j < K; ++j) { dot_q += dq_t[j] * qt[j]; dot_k += dk_t[j] * kt[j]; }
            const float inv_nq = 1.0f / c.mk_nq[t], inv_nk = 1.0f / c.mk_nk[t];
            for (size_t j = 0; j < K; ++j) {
                dmk_qr[t * K + j] = (dq_t[j] - dot_q * qt[j]) * inv_nq;
                dmk_kr[t * K + j] = (dk_t[j] - dot_k * kt[j]) * inv_nk;
            }
            dmk_g[t * 2 + 0] = static_cast<float>(dlam) * 0.49f * s0 * (1.0f - s0);
            dmk_g[t * 2 + 1] = static_cast<float>(dbeta) * beta * (1.0f - beta);
        }

        std::vector<float> dn1(T * D, 0.0f);
        lin_bwd(c.n1.data(), p(bl.mk_q), dmk_qr.data(), gm(bl.mk_q), nullptr, dn1.data(), T, D, K);
        lin_bwd(c.n1.data(), p(bl.mk_k), dmk_kr.data(), gm(bl.mk_k), nullptr, dn1.data(), T, D, K);
        lin_bwd(c.n1.data(), p(bl.mk_v), dmk_v.data(), gm(bl.mk_v), nullptr, dn1.data(), T, D, K);
        lin_bwd(c.n1.data(), p(bl.mk_g), dmk_g.data(), gm(bl.mk_g), nullptr, dn1.data(), T, D, 2);

        // 1) Multi-head Causal RoPE Attention backward
        std::vector<float> dctx(T * D, 0.0f);
        lin_bwd(c.attn_ctx.data(), p(bl.wo), dmid.data(), gm(bl.wo), nullptr, dctx.data(), T, D, D);
        std::vector<float> dq_r(T * D, 0.0f), dk_r(T * D, 0.0f), dv(T * D, 0.0f);
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> dprob(T, 0.0f), dscore(T, 0.0f);
        for (size_t h = 0; h < H; ++h) {
            const float* ph = c.attn_probs.data() + h * T * T;
            for (size_t i = 0; i < T; ++i) {
                const float* prow = ph + i * T;
                const float* dc_i = dctx.data() + i * D + h * hd;
                float dot_pd = 0.0f;
                for (size_t j = 0; j <= i; ++j) {
                    const float* vj = c.v.data() + j * D + h * hd;
                    float dp = 0.0f;
                    for (size_t u = 0; u < hd; ++u) dp += dc_i[u] * vj[u];
                    dprob[j] = dp;
                    dot_pd += prow[j] * dp;
                    float* dvj = dv.data() + j * D + h * hd;
                    for (size_t u = 0; u < hd; ++u) dvj[u] += prow[j] * dc_i[u];
                }
                for (size_t j = 0; j <= i; ++j) dscore[j] = prow[j] * (dprob[j] - dot_pd) * scale;
                float* dqi = dq_r.data() + i * D + h * hd;
                const float* qi = c.q_r.data() + i * D + h * hd;
                for (size_t j = 0; j <= i; ++j) {
                    const float ds = dscore[j];
                    const float* kj = c.k_r.data() + j * D + h * hd;
                    float* dkj = dk_r.data() + j * D + h * hd;
                    for (size_t u = 0; u < hd; ++u) {
                        dqi[u] += ds * kj[u];
                        dkj[u] += ds * qi[u];
                    }
                }
            }
        }
        std::vector<float> dq(T * D), dk(T * D);
        apply_rope(dq_r.data(), dq.data(), T, true);
        apply_rope(dk_r.data(), dk.data(), T, true);
        lin_bwd(c.n1.data(), p(bl.wq), dq.data(), gm(bl.wq), nullptr, dn1.data(), T, D, D);
        lin_bwd(c.n1.data(), p(bl.wk), dk.data(), gm(bl.wk), nullptr, dn1.data(), T, D, D);
        lin_bwd(c.n1.data(), p(bl.wv), dv.data(), gm(bl.wv), nullptr, dn1.data(), T, D, D);

        for (size_t i = 0; i < T * D; ++i) dx_out[i] += dmid[i];
        rmsnorm_bwd(c.x_in.data(), p(bl.norm1), c.ir1.data(), dn1.data(), gm(bl.norm1), dx_out, T, D);
    }

    void forward(
        const std::vector<int>& tokens,
        size_t max_k,
        float early_exit_thresh,
        int ablation_mode,
        ForwardCache& fc
    ) const {
        const size_t T = tokens.size(), D = cfg.d_model, V = cfg.vocab_size;
        const size_t K = std::max<size_t>(1, std::min(max_k, cfg.max_thought_steps));
        fc.T = T;
        fc.ablation_mode = ablation_mode;
        fc.tokens = tokens;
        fc.h0.resize(T * D);
        for (size_t t = 0; t < T; ++t) {
            int tok = std::max(0, std::min(static_cast<int>(V) - 1, tokens[t]));
            std::memcpy(fc.h0.data() + t * D, p(layout.byte_emb) + static_cast<size_t>(tok) * D, D * sizeof(float));
        }
        std::vector<float> h_stem(T * D);
        block_fwd(layout.stem, fc.h0.data(), h_stem.data(), T, ablation_mode, fc.stem);

        fc.thoughts.clear();
        fc.h_mix.assign(T * D, 0.0f);
        std::vector<float> h_cur = h_stem;
        float rem = 1.0f;
        float cum_halt = 0.0f;
        float exp_steps = 0.0f;
        const float* hw = p(layout.halt_w);
        const float hb = params[layout.halt_b.offset];

        for (size_t k = 0; k < K; ++k) {
            ThoughtCache tc;
            tc.rem_before = rem;
            tc.h_in.resize(T * D);
            tc.h_next.resize(T * D);
            const float* semb = p(layout.step_emb) + k * D;
            for (size_t t = 0; t < T; ++t) {
                for (size_t d = 0; d < D; ++d) {
                    tc.h_in[t * D + d] = h_cur[t * D + d] + 0.25f * h_stem[t * D + d] + semb[d];
                }
            }
            block_fwd(layout.thought, tc.h_in.data(), tc.h_next.data(), T, ablation_mode, tc.blk);
            tc.h_pool.assign(D, 0.0f);
            for (size_t t = 0; t < T; ++t) for (size_t d = 0; d < D; ++d) tc.h_pool[d] += tc.h_next[t * D + d];
            const float inv_t = 1.0f / static_cast<float>(T);
            float hl = hb;
            for (size_t d = 0; d < D; ++d) { tc.h_pool[d] *= inv_t; hl += tc.h_pool[d] * hw[d]; }
            tc.halt_logit = hl;
            tc.sig = seq_sigmoid(hl);
            bool force_stop = (k == K - 1);
            tc.lam = force_stop ? 1.0f : tc.sig;
            if (early_exit_thresh > 0.0f && !force_stop && (cum_halt + rem * tc.lam >= early_exit_thresh)) {
                tc.p_halt = rem;
                rem = 0.0f;
                for (size_t i = 0; i < T * D; ++i) fc.h_mix[i] += tc.p_halt * tc.h_next[i];
                exp_steps += tc.p_halt * static_cast<float>(k + 1);
                fc.thoughts.push_back(std::move(tc));
                break;
            }
            tc.p_halt = rem * tc.lam;
            rem *= (1.0f - tc.lam);
            cum_halt += tc.p_halt;
            for (size_t i = 0; i < T * D; ++i) fc.h_mix[i] += tc.p_halt * tc.h_next[i];
            exp_steps += tc.p_halt * static_cast<float>(k + 1);
            h_cur = tc.h_next;
            fc.thoughts.push_back(std::move(tc));
        }
        fc.K_run = fc.thoughts.size();
        fc.expected_steps = exp_steps;

        fc.n_final.resize(T * D);
        fc.ir_final.resize(T);
        rmsnorm_fwd(fc.h_mix.data(), p(layout.final_norm), fc.n_final.data(), fc.ir_final.data(), T, D, cfg.eps);
        fc.logits.resize(T * V);
        lin_fwd(fc.n_final.data(), p(layout.lm_head_w), p(layout.lm_head_b), fc.logits.data(), T, D, V);
    }

    // Backprop `dlogits[T, V]` into `grad` (adds into existing `grad`)
    void backward(const ForwardCache& fc, const std::vector<float>& dlogits, float* grad, float kl_weight = 0.0f) const {
        const size_t T = fc.T, D = cfg.d_model, V = cfg.vocab_size;
        auto gm = [&](SpanRef s) { return grad + s.offset; };

        std::vector<float> dn_final(T * D, 0.0f);
        lin_bwd(fc.n_final.data(), p(layout.lm_head_w), dlogits.data(), gm(layout.lm_head_w), gm(layout.lm_head_b), dn_final.data(), T, D, V);
        std::vector<float> dh_mix(T * D, 0.0f);
        rmsnorm_bwd(fc.h_mix.data(), p(layout.final_norm), fc.ir_final.data(), dn_final.data(), gm(layout.final_norm), dh_mix.data(), T, D);

        const size_t K = fc.K_run;
        std::vector<float> dp_halt(K, 0.0f);
        std::vector<float> dh_stem(T * D, 0.0f);
        std::vector<float> dh_cur(T * D, 0.0f);

        for (size_t kk = K; kk > 0; --kk) {
            const size_t k = kk - 1;
            const auto& tc = fc.thoughts[k];
            float dp = 0.0f;
            for (size_t i = 0; i < T * D; ++i) dp += dh_mix[i] * tc.h_next[i];
            dp_halt[k] += dp;
        }
        // PonderNet KL prior: sum_k p_k * log(p_k / prior_k)
        if (kl_weight > 0.0f && K > 1) {
            std::vector<float> prior(K, 0.0f);
            float pr = 1.0f;
            for (size_t k = 0; k < K; ++k) {
                float pk = (k == K - 1) ? pr : (pr * 0.5f);
                prior[k] = std::max(1e-6f, pk);
                pr -= pk;
            }
            for (size_t k = 0; k < K; ++k) {
                float pk = std::max(1e-6f, fc.thoughts[k].p_halt);
                dp_halt[k] += kl_weight * (std::log(pk / prior[k]) + 1.0f);
            }
        }
        // Exact reverse mode through p_halt[k] = rem[k] * lam[k], rem[k+1] = rem[k] * (1 - lam[k])
        float drem_next = 0.0f;
        const float* hw = p(layout.halt_w);
        const float inv_t = 1.0f / static_cast<float>(T);
        for (size_t kk = K; kk > 0; --kk) {
            const size_t k = kk - 1;
            const auto& tc = fc.thoughts[k];
            std::vector<float> dh_next = dh_cur;
            for (size_t i = 0; i < T * D; ++i) dh_next[i] += tc.p_halt * dh_mix[i];

            if (k < K - 1) {
                float dlam = tc.rem_before * (dp_halt[k] - drem_next);
                float drem = dp_halt[k] * tc.lam + drem_next * (1.0f - tc.lam);
                drem_next = drem;
                float dhl = dlam * tc.sig * (1.0f - tc.sig);
                gm(layout.halt_b)[0] += dhl;
                for (size_t d = 0; d < D; ++d) gm(layout.halt_w)[d] += dhl * tc.h_pool[d];
                for (size_t t = 0; t < T; ++t) {
                    for (size_t d = 0; d < D; ++d) dh_next[t * D + d] += dhl * hw[d] * inv_t;
                }
            } else {
                drem_next = dp_halt[k];
            }

            std::vector<float> dh_in(T * D, 0.0f);
            block_bwd(layout.thought, tc.blk, dh_next.data(), grad, dh_in.data());
            float* g_semb = gm(layout.step_emb) + k * D;
            for (size_t t = 0; t < T; ++t) {
                for (size_t d = 0; d < D; ++d) {
                    g_semb[d] += dh_in[t * D + d];
                    dh_stem[t * D + d] += 0.25f * dh_in[t * D + d];
                }
            }
            dh_cur = std::move(dh_in);
        }
        for (size_t i = 0; i < T * D; ++i) dh_stem[i] += dh_cur[i];

        std::vector<float> dh0(T * D, 0.0f);
        block_bwd(layout.stem, fc.stem, dh_stem.data(), grad, dh0.data());
        float* ge = gm(layout.byte_emb);
        for (size_t t = 0; t < T; ++t) {
            int tok = std::max(0, std::min(static_cast<int>(V) - 1, fc.tokens[t]));
            float* dst = ge + static_cast<size_t>(tok) * D;
            for (size_t d = 0; d < D; ++d) dst[d] += dh0[t * D + d];
        }
    }

    // Exact teacher-forced mean log-prob of candidate bytes given prompt bytes
    float score_candidate(
        const std::vector<int>& prompt_ids,
        const std::vector<int>& cand_ids,
        size_t max_k,
        float early_exit_thresh,
        int ablation_mode,
        int* out_steps_exec = nullptr,
        float* out_exp_steps = nullptr
    ) const {
        const size_t max_p = (cfg.max_seq > cand_ids.size() + 1) ? (cfg.max_seq - cand_ids.size() - 1) : 1;
        size_t p_start = (prompt_ids.size() > max_p) ? (prompt_ids.size() - max_p) : 0;
        std::vector<int> seq;
        seq.reserve((prompt_ids.size() - p_start) + cand_ids.size());
        for (size_t i = p_start; i < prompt_ids.size(); ++i) seq.push_back(prompt_ids[i]);
        const size_t p_len = seq.size();
        for (int c : cand_ids) seq.push_back(c);
        if (p_len == 0 || cand_ids.empty()) return -1e6f;

        ForwardCache fc;
        forward(seq, max_k, early_exit_thresh, ablation_mode, fc);
        if (out_steps_exec) *out_steps_exec = static_cast<int>(fc.K_run);
        if (out_exp_steps) *out_exp_steps = fc.expected_steps;

        double sum_lp = 0.0;
        const size_t V = cfg.vocab_size;
        for (size_t j = 0; j < cand_ids.size(); ++j) {
            const size_t pos = p_len - 1 + j;
            const float* lr = fc.logits.data() + pos * V;
            float mx = lr[0];
            for (size_t c = 1; c < V; ++c) if (lr[c] > mx) mx = lr[c];
            double s = 0.0;
            for (size_t c = 0; c < V; ++c) s += std::exp(static_cast<double>(lr[c] - mx));
            int tgt = std::max(0, std::min(static_cast<int>(V) - 1, cand_ids[j]));
            sum_lp += static_cast<double>(lr[tgt] - mx) - std::log(s);
        }
        return static_cast<float>(sum_lp / static_cast<double>(cand_ids.size()));
    }

    // Teacher-forced LM step on (prompt, gold_answer) with suffix upweighting
    // so constant prefixes like "ANSWER:" don't drown out the deciding bytes!
    float train_example_lm(
        const std::vector<int>& prompt_ids,
        const std::vector<int>& answer_ids,
        float* grad,
        float kl_weight = 0.001f,
        float weight = 1.0f,
        size_t focus_start = 0,
        float focus_mult = 1.0f
    ) const {
        if (prompt_ids.empty() || answer_ids.empty()) return 0.0f;
        const size_t max_p = (cfg.max_seq > answer_ids.size() + 1) ? (cfg.max_seq - answer_ids.size() - 1) : 1;
        size_t p_start = (prompt_ids.size() > max_p) ? (prompt_ids.size() - max_p) : 0;
        std::vector<int> seq;
        for (size_t i = p_start; i < prompt_ids.size(); ++i) seq.push_back(prompt_ids[i]);
        const size_t p_len = seq.size();
        for (int a : answer_ids) seq.push_back(a);

        ForwardCache fc;
        forward(seq, cfg.max_thought_steps, 0.0f, 0, fc);
        const size_t T = fc.T, V = cfg.vocab_size;
        std::vector<float> dlogits(T * V, 0.0f);
        double loss = 0.0;
        double w_sum = 0.0;
        for (size_t j = 0; j < answer_ids.size(); ++j) w_sum += (j >= focus_start ? focus_mult : 1.0f);
        const float norm_w = weight / static_cast<float>(std::max(1.0, w_sum));
        for (size_t j = 0; j < answer_ids.size(); ++j) {
            const float jw = (j >= focus_start ? focus_mult : 1.0f);
            const size_t pos = p_len - 1 + j;
            const float* lr = fc.logits.data() + pos * V;
            float* dr = dlogits.data() + pos * V;
            float mx = lr[0];
            for (size_t c = 1; c < V; ++c) if (lr[c] > mx) mx = lr[c];
            float s = 0.0f;
            for (size_t c = 0; c < V; ++c) { float e = std::exp(lr[c] - mx); dr[c] = e; s += e; }
            const float inv_s = 1.0f / s;
            int tgt = std::max(0, std::min(static_cast<int>(V) - 1, answer_ids[j]));
            loss -= static_cast<double>(jw) * std::log(std::max(1e-12f, dr[tgt] * inv_s));
            for (size_t c = 0; c < V; ++c) dr[c] = (dr[c] * inv_s - (static_cast<int>(c) == tgt ? 1.0f : 0.0f)) * (norm_w * jw);
        }
        backward(fc, dlogits, grad, kl_weight * weight);
        return static_cast<float>(loss / std::max(1.0, w_sum));
    }

    // Contrastive pairwise ranking step: push gold candidate mean log-prob ABOVE distractor!
    float train_example_pairwise(
        const std::vector<int>& prompt_ids,
        const std::vector<int>& gold_ids,
        const std::vector<int>& neg_ids,
        float* grad,
        float kl_weight = 0.001f,
        float weight = 1.0f,
        float temp = 3.0f
    ) const {
        if (prompt_ids.empty() || gold_ids.empty() || neg_ids.empty()) return 0.0f;
        auto prep = [&](const std::vector<int>& ans) {
            const size_t max_p = (cfg.max_seq > ans.size() + 1) ? (cfg.max_seq - ans.size() - 1) : 1;
            size_t ps = (prompt_ids.size() > max_p) ? (prompt_ids.size() - max_p) : 0;
            std::vector<int> seq;
            seq.reserve((prompt_ids.size() - ps) + ans.size());
            for (size_t i = ps; i < prompt_ids.size(); ++i) seq.push_back(prompt_ids[i]);
            size_t pl = seq.size();
            for (int a : ans) seq.push_back(a);
            return std::pair<std::vector<int>, size_t>{std::move(seq), pl};
        };
        auto [sg, pg] = prep(gold_ids);
        auto [sn, pn] = prep(neg_ids);
        ForwardCache fcg, fcn;
        forward(sg, cfg.max_thought_steps, 0.0f, 0, fcg);
        forward(sn, cfg.max_thought_steps, 0.0f, 0, fcn);

        const size_t V = cfg.vocab_size;
        auto score_from_cache = [&](const ForwardCache& fc, size_t pl, const std::vector<int>& ans) -> double {
            double sum_lp = 0.0;
            for (size_t j = 0; j < ans.size(); ++j) {
                const float* lr = fc.logits.data() + (pl - 1 + j) * V;
                float mx = lr[0];
                for (size_t c = 1; c < V; ++c) if (lr[c] > mx) mx = lr[c];
                double s = 0.0;
                for (size_t c = 0; c < V; ++c) s += std::exp(static_cast<double>(lr[c] - mx));
                int tgt = std::max(0, std::min(static_cast<int>(V) - 1, ans[j]));
                sum_lp += static_cast<double>(lr[tgt] - mx) - std::log(s);
            }
            return sum_lp / static_cast<double>(ans.size());
        };
        double sc_g = score_from_cache(fcg, pg, gold_ids);
        double sc_n = score_from_cache(fcn, pn, neg_ids);
        double diff = temp * (sc_g - sc_n);
        // L = softplus(-diff) = log(1 + exp(-diff))
        double loss = (diff > 20.0) ? 0.0 : ((diff < -20.0) ? -diff : std::log1p(std::exp(-diff)));
        double sig_neg = 1.0 / (1.0 + std::exp(std::max(-20.0, std::min(20.0, diff))));  // -dL/ddiff

        auto fill_dlog = [&](const ForwardCache& fc, size_t pl, const std::vector<int>& ans, float sign_scale) {
            std::vector<float> dl(fc.T * V, 0.0f);
            const float inv_n = sign_scale / static_cast<float>(ans.size());
            for (size_t j = 0; j < ans.size(); ++j) {
                const size_t pos = pl - 1 + j;
                const float* lr = fc.logits.data() + pos * V;
                float* dr = dl.data() + pos * V;
                float mx = lr[0];
                for (size_t c = 1; c < V; ++c) if (lr[c] > mx) mx = lr[c];
                float s = 0.0f;
                for (size_t c = 0; c < V; ++c) { float e = std::exp(lr[c] - mx); dr[c] = e; s += e; }
                const float inv_s = 1.0f / s;
                int tgt = std::max(0, std::min(static_cast<int>(V) - 1, ans[j]));
                for (size_t c = 0; c < V; ++c) dr[c] = (dr[c] * inv_s - (static_cast<int>(c) == tgt ? 1.0f : 0.0f)) * inv_n;
            }
            return dl;
        };
        float coeff = weight * temp * static_cast<float>(sig_neg);
        // Minimize -sc_g + sc_n => gold gets +coeff (standard NLL sign), neg gets -coeff
        auto dlg = fill_dlog(fcg, pg, gold_ids, +coeff);
        auto dln = fill_dlog(fcn, pn, neg_ids, -coeff);
        backward(fcg, dlg, grad, kl_weight * weight);
        backward(fcn, dln, grad, 0.0f);
        return static_cast<float>(loss);
    }

    void adamw_step(const std::vector<float>& grad, float lr, float wd = 0.01f, float clip_norm = 1.0f) {
        double sq = 0.0;
        for (float g : grad) {
            if (!std::isfinite(g)) throw std::runtime_error("non-finite seq grad");
            sq += static_cast<double>(g) * g;
        }
        double nrm = std::sqrt(sq);
        float sc = (clip_norm > 0.0f && nrm > clip_norm) ? static_cast<float>(clip_norm / (nrm + 1e-6)) : 1.0f;
        opt_step += 1;
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1 = 1.0f - std::pow(b1, static_cast<float>(opt_step));
        const float bc2 = 1.0f - std::pow(b2, static_cast<float>(opt_step));
        const float decay = 1.0f - lr * wd;
        for (size_t i = 0; i < params.size(); ++i) {
            float g = grad[i] * sc;
            float m = m_opt[i] = b1 * m_opt[i] + (1.0f - b1) * g;
            float v = v_opt[i] = b2 * v_opt[i] + (1.0f - b2) * g * g;
            params[i] = params[i] * decay - lr * (m / bc1) / (std::sqrt(v / bc2) + eps);
        }
    }

    void save_bin(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write seq checkpoint: " + path);
        out.write("X12S", 4);
        uint32_t ver = 1;
        uint32_t meta[7] = {
            static_cast<uint32_t>(cfg.vocab_size),
            static_cast<uint32_t>(cfg.d_model),
            static_cast<uint32_t>(cfg.n_heads),
            static_cast<uint32_t>(cfg.d_kv),
            static_cast<uint32_t>(cfg.d_ff),
            static_cast<uint32_t>(cfg.max_thought_steps),
            static_cast<uint32_t>(cfg.max_seq),
        };
        out.write(reinterpret_cast<const char*>(&ver), 4);
        out.write(reinterpret_cast<const char*>(meta), sizeof(meta));
        out.write(reinterpret_cast<const char*>(&cfg.eps), sizeof(float));
        out.write(reinterpret_cast<const char*>(&opt_step), 8);
        out.write(reinterpret_cast<const char*>(params.data()), params.size() * sizeof(float));
    }

    static Xavier12SeqModel load_bin(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read seq checkpoint: " + path);
        char magic[4];
        in.read(magic, 4);
        if (std::memcmp(magic, "X12S", 4) != 0) throw std::runtime_error("bad X12S magic");
        uint32_t ver = 0, meta[7] = {0};
        in.read(reinterpret_cast<char*>(&ver), 4);
        in.read(reinterpret_cast<char*>(meta), sizeof(meta));
        SeqConfig c;
        c.vocab_size = meta[0]; c.d_model = meta[1]; c.n_heads = meta[2];
        c.d_kv = meta[3]; c.d_ff = meta[4]; c.max_thought_steps = meta[5]; c.max_seq = meta[6];
        in.read(reinterpret_cast<char*>(&c.eps), sizeof(float));
        Xavier12SeqModel m(c, 0ULL);
        in.read(reinterpret_cast<char*>(&m.opt_step), 8);
        in.read(reinterpret_cast<char*>(m.params.data()), m.params.size() * sizeof(float));
        return m;
    }
};

// Binary sequence training corpus (`X12Q` v1)
struct SeqExample {
    std::vector<int> prompt;
    std::vector<int> gold;
    std::vector<std::vector<int>> distractors;
};

inline std::vector<SeqExample> load_seq_corpus(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open seq corpus: " + path);
    char magic[4];
    in.read(magic, 4);
    if (std::memcmp(magic, "X12Q", 4) != 0) throw std::runtime_error("bad X12Q magic");
    uint32_t ver = 0, count = 0;
    in.read(reinterpret_cast<char*>(&ver), 4);
    in.read(reinterpret_cast<char*>(&count), 4);
    auto read_seq = [&]() {
        uint32_t len = 0;
        in.read(reinterpret_cast<char*>(&len), 4);
        std::vector<uint8_t> raw(len);
        in.read(reinterpret_cast<char*>(raw.data()), len);
        std::vector<int> out(len);
        for (uint32_t i = 0; i < len; ++i) out[i] = static_cast<int>(raw[i]);
        return out;
    };
    std::vector<SeqExample> out;
    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        SeqExample ex;
        ex.prompt = read_seq();
        ex.gold = read_seq();
        uint32_t nd = 0;
        in.read(reinterpret_cast<char*>(&nd), 4);
        ex.distractors.reserve(nd);
        for (uint32_t j = 0; j < nd; ++j) ex.distractors.push_back(read_seq());
        out.push_back(std::move(ex));
    }
    return out;
}

}  // namespace x12seq
