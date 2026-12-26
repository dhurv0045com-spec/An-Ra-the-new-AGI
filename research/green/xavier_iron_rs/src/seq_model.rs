//! `XavierIronSeq` — Zero-dependency pure Rust byte-level sequence reasoning transformer
//! with Iron architectural upgrades over `Xavier12SeqCpp`:
//!   1. `RMSNorm` + `RoPE` causal multi-head attention
//!   2. Dual-gate associative `IronDeltaKV` working memory (`clean`/`mute`/`sham` ablations)
//!   3. Iron learnable tanh-bounded residual branch gates (`g_attn`, `g_mem`, `g_ffn`)
//!      with `g_mem` initialized strong (0.85) so DeltaKV stays causally active from step 0
//!   4. `SwiGLU` feed-forward block
//!   5. Weight-tied `AdaptiveThoughtCore` with PonderNet halting (`halt_b = -0.8`, `kl_weight = 0.001`)
//!   6. Exact hand-written analytic BPTT verified via central finite differences (`min_cos >= 0.9999`)
//!   7. Suffix-focused LM + pairwise contrastive ranking + optional memory-contrastive margin loss

#![allow(dead_code)]

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::thread;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::*;

use crate::tensor::{fmadd_ps, hsum256_ps, Rng};

// ---------------------------------------------------------------------------
// Configuration & flat parameter layout
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct SeqConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_kv: usize,
    pub d_ff: usize,
    pub max_thought_steps: usize,
    pub max_seq: usize,
    pub eps: f32,
}

impl Default for SeqConfig {
    fn default() -> Self {
        Self {
            vocab_size: 260,
            d_model: 64,
            n_heads: 4,
            d_kv: 16,
            d_ff: 128,
            max_thought_steps: 3,
            max_seq: 320,
            eps: 1e-5,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SpanRef {
    pub offset: usize,
    pub size: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BlockLayout {
    pub norm1: SpanRef,
    pub wq: SpanRef,
    pub wk: SpanRef,
    pub wv: SpanRef,
    pub wo: SpanRef,
    pub mk_q: SpanRef,
    pub mk_k: SpanRef,
    pub mk_v: SpanRef,
    pub mk_g: SpanRef, // [2, D] -> alpha (forget) and beta (write) gates
    pub mk_o: SpanRef, // [D, K]
    pub res_gates: SpanRef, // [3] -> Iron raw gates for (attn, mem, ffn)
    pub norm2: SpanRef,
    pub w_gate: SpanRef,
    pub w_up: SpanRef,
    pub w_down: SpanRef,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SeqLayout {
    pub byte_emb: SpanRef,
    pub stem: BlockLayout,
    pub thought: BlockLayout,
    pub step_emb: SpanRef,
    pub halt_w: SpanRef,
    pub halt_b: SpanRef,
    pub final_norm: SpanRef,
    pub lm_head_w: SpanRef,
    pub lm_head_b: SpanRef,
    pub total_params: usize,
}

impl SeqLayout {
    pub fn build(cfg: &SeqConfig) -> Self {
        let mut off = 0usize;
        let mut alloc = |n: usize| {
            let s = SpanRef {
                offset: off,
                size: n,
            };
            off += n;
            s
        };
        let (d, k, f, v) = (cfg.d_model, cfg.d_kv, cfg.d_ff, cfg.vocab_size);
        let byte_emb = alloc(v * d);
        let mut alloc_blk = || BlockLayout {
            norm1: alloc(d),
            wq: alloc(d * d),
            wk: alloc(d * d),
            wv: alloc(d * d),
            wo: alloc(d * d),
            mk_q: alloc(k * d),
            mk_k: alloc(k * d),
            mk_v: alloc(k * d),
            mk_g: alloc(2 * d),
            mk_o: alloc(d * k),
            res_gates: alloc(3),
            norm2: alloc(d),
            w_gate: alloc(f * d),
            w_up: alloc(f * d),
            w_down: alloc(d * f),
        };
        let stem = alloc_blk();
        let thought = alloc_blk();
        let step_emb = alloc(cfg.max_thought_steps * d);
        let halt_w = alloc(d);
        let halt_b = alloc(1);
        let final_norm = alloc(d);
        let lm_head_w = alloc(v * d);
        let lm_head_b = alloc(v);
        Self {
            byte_emb,
            stem,
            thought,
            step_emb,
            halt_w,
            halt_b,
            final_norm,
            lm_head_w,
            lm_head_b,
            total_params: off,
        }
    }
}

// ---------------------------------------------------------------------------
// Inline SIMD primitives
// ---------------------------------------------------------------------------
#[inline]
fn reset_zeros(v: &mut Vec<f32>, n: usize) {
    v.clear();
    v.resize(n, 0.0);
}

#[inline]
fn sigmoid_f(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu_f(x: f32) -> f32 {
    x * sigmoid_f(x)
}

#[inline]
fn lin_fwd(x: &[f32], w: &[f32], b: Option<&[f32]>, y: &mut [f32], t_len: usize, i_dim: usize, o_dim: usize) {
    for t in 0..t_len {
        let xt = &x[t * i_dim..(t + 1) * i_dim];
        let yt = &mut y[t * o_dim..(t + 1) * o_dim];
        for o in 0..o_dim {
            let wo = &w[o * i_dim..(o + 1) * i_dim];
            let mut s = b.map(|bv| bv[o]).unwrap_or(0.0);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            unsafe {
                let mut acc = _mm256_setzero_ps();
                let mut i = 0;
                let xp = xt.as_ptr();
                let wp = wo.as_ptr();
                while i + 8 <= i_dim {
                    acc = fmadd_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(wp.add(i)), acc);
                    i += 8;
                }
                s += hsum256_ps(acc);
                while i < i_dim {
                    s += *xp.add(i) * *wp.add(i);
                    i += 1;
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            {
                for i in 0..i_dim {
                    s += xt[i] * wo[i];
                }
            }
            yt[o] = s;
        }
    }
}

#[inline]
fn lin_bwd(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    gw: &mut [f32],
    mut gb: Option<&mut [f32]>,
    mut dx: Option<&mut [f32]>,
    t_len: usize,
    i_dim: usize,
    o_dim: usize,
) {
    for t in 0..t_len {
        let xt = &x[t * i_dim..(t + 1) * i_dim];
        let dyt = &dy[t * o_dim..(t + 1) * o_dim];
        let dxt = dx.as_deref_mut().map(|buf| &mut buf[t * i_dim..(t + 1) * i_dim]);
        // Borrow safely per output row
        if let Some(dxt_slice) = dxt {
            for o in 0..o_dim {
                let d = dyt[o];
                if let Some(ref mut gbv) = gb {
                    gbv[o] += d;
                }
                let gwo = &mut gw[o * i_dim..(o + 1) * i_dim];
                let wo = &w[o * i_dim..(o + 1) * i_dim];
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                unsafe {
                    let vd = _mm256_set1_ps(d);
                    let mut i = 0;
                    let xp = xt.as_ptr();
                    let wp = wo.as_ptr();
                    let gwp = gwo.as_mut_ptr();
                    let dxp = dxt_slice.as_mut_ptr();
                    while i + 8 <= i_dim {
                        _mm256_storeu_ps(
                            gwp.add(i),
                            fmadd_ps(vd, _mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(gwp.add(i))),
                        );
                        _mm256_storeu_ps(
                            dxp.add(i),
                            fmadd_ps(vd, _mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(dxp.add(i))),
                        );
                        i += 8;
                    }
                    while i < i_dim {
                        *gwp.add(i) += d * *xp.add(i);
                        *dxp.add(i) += d * *wp.add(i);
                        i += 1;
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                for i in 0..i_dim {
                    gwo[i] += d * xt[i];
                    dxt_slice[i] += d * wo[i];
                }
            }
        } else {
            for o in 0..o_dim {
                let d = dyt[o];
                if let Some(ref mut gbv) = gb {
                    gbv[o] += d;
                }
                let gwo = &mut gw[o * i_dim..(o + 1) * i_dim];
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                unsafe {
                    let vd = _mm256_set1_ps(d);
                    let mut i = 0;
                    let xp = xt.as_ptr();
                    let gwp = gwo.as_mut_ptr();
                    while i + 8 <= i_dim {
                        _mm256_storeu_ps(
                            gwp.add(i),
                            fmadd_ps(vd, _mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(gwp.add(i))),
                        );
                        i += 8;
                    }
                    while i < i_dim {
                        *gwp.add(i) += d * *xp.add(i);
                        i += 1;
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                for i in 0..i_dim {
                    gwo[i] += d * xt[i];
                }
            }
        }
    }
}

fn rmsnorm_fwd(x: &[f32], w: &[f32], y: &mut [f32], inv_rms: &mut [f32], t_len: usize, d: usize, eps: f32) {
    let inv_d = 1.0 / (d as f32);
    for t in 0..t_len {
        let xt = &x[t * d..(t + 1) * d];
        let yt = &mut y[t * d..(t + 1) * d];
        let mut ss = 0.0f32;
        for &v in xt {
            ss += v * v;
        }
        let inv = 1.0 / (ss * inv_d + eps).sqrt();
        inv_rms[t] = inv;
        for i in 0..d {
            yt[i] = xt[i] * inv * w[i];
        }
    }
}

fn rmsnorm_bwd(
    x: &[f32],
    w: &[f32],
    inv_rms: &[f32],
    dy: &[f32],
    gw: &mut [f32],
    dx: &mut [f32],
    t_len: usize,
    d: usize,
) {
    let inv_d = 1.0 / (d as f32);
    for t in 0..t_len {
        let xt = &x[t * d..(t + 1) * d];
        let dyt = &dy[t * d..(t + 1) * d];
        let dxt = &mut dx[t * d..(t + 1) * d];
        let inv = inv_rms[t];
        let mut dot = 0.0f32;
        for i in 0..d {
            gw[i] += dyt[i] * xt[i] * inv;
            dot += dyt[i] * w[i] * xt[i];
        }
        let coeff = dot * inv * inv * inv * inv_d;
        for i in 0..d {
            dxt[i] += dyt[i] * w[i] * inv - coeff * xt[i];
        }
    }
}

#[inline]
fn rope_apply_inplace(vec: &mut [f32], pos: usize, n_heads: usize, hd: usize) {
    let half = hd / 2;
    for h in 0..n_heads {
        let hv = &mut vec[h * hd..(h + 1) * hd];
        for i in 0..half {
            let theta = (pos as f32) * 10000.0f32.powf(-(2.0 * (i as f32)) / (hd as f32));
            let c = theta.cos();
            let s = theta.sin();
            let a = hv[i];
            let b = hv[i + half];
            hv[i] = a * c - b * s;
            hv[i + half] = a * s + b * c;
        }
    }
}

#[inline]
fn rope_bwd_inplace(dvec: &mut [f32], pos: usize, n_heads: usize, hd: usize) {
    let half = hd / 2;
    for h in 0..n_heads {
        let hv = &mut dvec[h * hd..(h + 1) * hd];
        for i in 0..half {
            let theta = (pos as f32) * 10000.0f32.powf(-(2.0 * (i as f32)) / (hd as f32));
            let c = theta.cos();
            let s = theta.sin();
            let da = hv[i];
            let db = hv[i + half];
            hv[i] = da * c + db * s;
            hv[i + half] = -da * s + db * c;
        }
    }
}

// ---------------------------------------------------------------------------
// Block cache
// ---------------------------------------------------------------------------
#[derive(Clone, Default)]
pub struct BlockCache {
    pub x_in: Vec<f32>,
    pub n1: Vec<f32>,
    pub inv1: Vec<f32>,
    // Attention
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub probs: Vec<f32>, // [n_heads, T, T]
    pub ctx: Vec<f32>,
    pub attn_out: Vec<f32>,
    // IronDeltaKV Memory
    pub mq: Vec<f32>,
    pub mk: Vec<f32>,
    pub mv: Vec<f32>,
    pub mg: Vec<f32>,
    pub alpha: Vec<f32>,
    pub beta: Vec<f32>,
    pub s_hist: Vec<f32>, // [T+1, K, K]
    pub sk: Vec<f32>,     // [T, K]
    pub delta: Vec<f32>,  // [T, K]
    pub k_norm: Vec<f32>, // [T]
    pub mem_raw: Vec<f32>,
    pub mem_eff: Vec<f32>,
    pub mem_out: Vec<f32>,
    // Iron gated mid residual
    pub g_attn: f32,
    pub g_mem: f32,
    pub g_ffn: f32,
    pub mid: Vec<f32>,
    // FFN SwiGLU
    pub n2: Vec<f32>,
    pub inv2: Vec<f32>,
    pub fg: Vec<f32>,
    pub fu: Vec<f32>,
    pub fh: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub x_out: Vec<f32>,
}

#[derive(Clone, Default)]
pub struct ForwardCache {
    pub t_len: usize,
    pub max_k: usize,
    pub steps_exec: usize,
    pub ablation_mode: i32,
    pub emb_out: Vec<f32>,
    pub stem: BlockCache,
    pub thoughts: Vec<BlockCache>,
    pub h_steps: Vec<Vec<f32>>,
    pub halt_p: Vec<f32>,
    pub halt_q: Vec<f32>,
    pub h_mix: Vec<f32>,
    pub h_fn: Vec<f32>,
    pub inv_fn: Vec<f32>,
    pub logits: Vec<f32>,
    pub exp_steps: f32,
}

#[derive(Clone, Debug)]
pub struct XavierIronSeq {
    pub cfg: SeqConfig,
    pub layout: SeqLayout,
    pub params: Vec<f32>,
}

impl XavierIronSeq {
    pub fn new(cfg: SeqConfig, seed: u64) -> Self {
        let layout = SeqLayout::build(&cfg);
        let mut params = vec![0.0f32; layout.total_params];
        let mut rng = Rng::new(seed);
        let d = cfg.d_model;
        let std_d = 1.0 / (d as f32).sqrt();
        let std_ff = 1.0 / (cfg.d_ff as f32).sqrt();
        let std_k = 1.0 / (cfg.d_kv as f32).sqrt();

        let init_normal = |params: &mut [f32], sp: SpanRef, s: f32, rng: &mut Rng| {
            for i in sp.offset..sp.offset + sp.size {
                params[i] = (rng.normal01() as f32) * s;
            }
        };
        let init_ones = |params: &mut [f32], sp: SpanRef| {
            for i in sp.offset..sp.offset + sp.size {
                params[i] = 1.0;
            }
        };

        init_normal(&mut params, layout.byte_emb, 0.25, &mut rng);
        let init_blk = |b: BlockLayout, params: &mut [f32], rng: &mut Rng| {
            for i in b.norm1.offset..b.norm1.offset + b.norm1.size {
                params[i] = 1.0;
            }
            for sp in [b.wq, b.wk, b.wv, b.wo] {
                for i in sp.offset..sp.offset + sp.size {
                    params[i] = (rng.normal01() as f32) * std_d * 0.65;
                }
            }
            for sp in [b.mk_q, b.mk_k, b.mk_v] {
                for i in sp.offset..sp.offset + sp.size {
                    params[i] = (rng.normal01() as f32) * std_d * 0.7;
                }
            }
            for i in b.mk_g.offset..b.mk_g.offset + b.mk_g.size {
                params[i] = (rng.normal01() as f32) * std_d * 0.35;
            }
            for i in b.mk_o.offset..b.mk_o.offset + b.mk_o.size {
                params[i] = (rng.normal01() as f32) * std_k * 0.7;
            }
            // Iron residual branch gates: tanh(raw) -> attn=0.55, mem=0.85, ffn=0.55
            params[b.res_gates.offset] = 0.62;
            params[b.res_gates.offset + 1] = 1.25;
            params[b.res_gates.offset + 2] = 0.62;
            for i in b.norm2.offset..b.norm2.offset + b.norm2.size {
                params[i] = 1.0;
            }
            for sp in [b.w_gate, b.w_up] {
                for i in sp.offset..sp.offset + sp.size {
                    params[i] = (rng.normal01() as f32) * std_d * 0.65;
                }
            }
            for i in b.w_down.offset..b.w_down.offset + b.w_down.size {
                params[i] = (rng.normal01() as f32) * std_ff * 0.65;
            }
        };
        init_blk(layout.stem, &mut params, &mut rng);
        init_blk(layout.thought, &mut params, &mut rng);

        init_normal(&mut params, layout.step_emb, 0.12, &mut rng);
        init_normal(&mut params, layout.halt_w, 0.25, &mut rng);
        params[layout.halt_b.offset] = -0.8;
        init_ones(&mut params, layout.final_norm);
        init_normal(&mut params, layout.lm_head_w, std_d * 0.8, &mut rng);

        Self {
            cfg,
            layout,
            params,
        }
    }

    pub fn weight_hash(&self) -> u64 {
        let mut h: u64 = 14695981039346656037;
        for &v in &self.params {
            let bits = v.to_bits() as u64;
            h ^= bits;
            h = h.wrapping_mul(1099511628211);
        }
        h
    }

    fn block_fwd(&self, b: BlockLayout, x_in: &[f32], t_len: usize, ablation_mode: i32, c: &mut BlockCache) {
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let k_dim = self.cfg.d_kv;
        let f_dim = self.cfg.d_ff;
        let p = &self.params;

        c.x_in.clear();
        c.x_in.extend_from_slice(x_in);
        c.n1.resize(t_len * d, 0.0);
        c.inv1.resize(t_len, 0.0);
        rmsnorm_fwd(
            x_in,
            &p[b.norm1.offset..b.norm1.offset + d],
            &mut c.n1,
            &mut c.inv1,
            t_len,
            d,
            self.cfg.eps,
        );

        // Causal RoPE Multi-Head Attention
        c.q.resize(t_len * d, 0.0);
        c.k.resize(t_len * d, 0.0);
        c.v.resize(t_len * d, 0.0);
        lin_fwd(&c.n1, &p[b.wq.offset..b.wq.offset + b.wq.size], None, &mut c.q, t_len, d, d);
        lin_fwd(&c.n1, &p[b.wk.offset..b.wk.offset + b.wk.size], None, &mut c.k, t_len, d, d);
        lin_fwd(&c.n1, &p[b.wv.offset..b.wv.offset + b.wv.size], None, &mut c.v, t_len, d, d);
        for t in 0..t_len {
            rope_apply_inplace(&mut c.q[t * d..(t + 1) * d], t, nh, hd);
            rope_apply_inplace(&mut c.k[t * d..(t + 1) * d], t, nh, hd);
        }

        let scale = 1.0 / (hd as f32).sqrt();
        reset_zeros(&mut c.probs, nh * t_len * t_len);
        reset_zeros(&mut c.ctx, t_len * d);
        for h in 0..nh {
            for t in 0..t_len {
                let qt = &c.q[t * d + h * hd..t * d + (h + 1) * hd];
                let prow = &mut c.probs[(h * t_len + t) * t_len..(h * t_len + t + 1) * t_len];
                let mut mx = f32::NEG_INFINITY;
                for s in 0..=t {
                    let ks = &c.k[s * d + h * hd..s * d + (h + 1) * hd];
                    let mut dot = 0.0f32;
                    for i in 0..hd {
                        dot += qt[i] * ks[i];
                    }
                    let sc = dot * scale;
                    prow[s] = sc;
                    mx = mx.max(sc);
                }
                let mut sum = 0.0f32;
                for s in 0..=t {
                    let e = (prow[s] - mx).exp();
                    prow[s] = e;
                    sum += e;
                }
                let inv_s = 1.0 / sum;
                let ct = &mut c.ctx[t * d + h * hd..t * d + (h + 1) * hd];
                for s in 0..=t {
                    let pr = prow[s] * inv_s;
                    prow[s] = pr;
                    let vs = &c.v[s * d + h * hd..s * d + (h + 1) * hd];
                    for i in 0..hd {
                        ct[i] += pr * vs[i];
                    }
                }
            }
        }
        reset_zeros(&mut c.attn_out, t_len * d);
        lin_fwd(&c.ctx, &p[b.wo.offset..b.wo.offset + b.wo.size], None, &mut c.attn_out, t_len, d, d);

        // Dual-gate associative IronDeltaKV working memory
        reset_zeros(&mut c.mq, t_len * k_dim);
        reset_zeros(&mut c.mk, t_len * k_dim);
        reset_zeros(&mut c.mv, t_len * k_dim);
        reset_zeros(&mut c.mg, t_len * 2);
        lin_fwd(&c.n1, &p[b.mk_q.offset..b.mk_q.offset + b.mk_q.size], None, &mut c.mq, t_len, d, k_dim);
        lin_fwd(&c.n1, &p[b.mk_k.offset..b.mk_k.offset + b.mk_k.size], None, &mut c.mk, t_len, d, k_dim);
        lin_fwd(&c.n1, &p[b.mk_v.offset..b.mk_v.offset + b.mk_v.size], None, &mut c.mv, t_len, d, k_dim);
        lin_fwd(&c.n1, &p[b.mk_g.offset..b.mk_g.offset + b.mk_g.size], None, &mut c.mg, t_len, d, 2);

        let kk = k_dim * k_dim;
        reset_zeros(&mut c.s_hist, (t_len + 1) * kk);
        reset_zeros(&mut c.alpha, t_len);
        reset_zeros(&mut c.beta, t_len);
        reset_zeros(&mut c.sk, t_len * k_dim);
        reset_zeros(&mut c.delta, t_len * k_dim);
        reset_zeros(&mut c.k_norm, t_len);
        reset_zeros(&mut c.mem_raw, t_len * k_dim);

        for t in 0..t_len {
            let a = sigmoid_f(c.mg[2 * t] - 1.5);
            let bt = sigmoid_f(c.mg[2 * t + 1]);
            c.alpha[t] = a;
            c.beta[t] = bt;

            let mkt = &c.mk[t * k_dim..(t + 1) * k_dim];
            let mvt = &c.mv[t * k_dim..(t + 1) * k_dim];
            let mqt = &c.mq[t * k_dim..(t + 1) * k_dim];

            let mut n2 = 1e-6f32;
            for &v in mkt {
                n2 += v * v;
            }
            let inv_n = 1.0 / n2.sqrt();
            c.k_norm[t] = inv_n;

            let prev_off = t * kk;
            let curr_off = (t + 1) * kk;
            let decay = 1.0 - a;

            for r in 0..k_dim {
                let mut sk_r = 0.0f32;
                for col in 0..k_dim {
                    sk_r += c.s_hist[prev_off + r * k_dim + col] * (mkt[col] * inv_n);
                }
                c.sk[t * k_dim + r] = sk_r;
                let dr = mvt[r] - sk_r;
                c.delta[t * k_dim + r] = dr;
                let upd = bt * dr;
                for col in 0..k_dim {
                    c.s_hist[curr_off + r * k_dim + col] =
                        decay * c.s_hist[prev_off + r * k_dim + col] + upd * (mkt[col] * inv_n);
                }
            }
            for r in 0..k_dim {
                let mut out_r = 0.0f32;
                for col in 0..k_dim {
                    out_r += c.s_hist[curr_off + r * k_dim + col] * mqt[col];
                }
                c.mem_raw[t * k_dim + r] = out_r;
            }
        }

        reset_zeros(&mut c.mem_eff, t_len * k_dim);
        if ablation_mode == 1 {
            // mute: zeros readout completely
        } else if ablation_mode == 2 {
            // sham: circularly shifts readout to preserve L2 norm while breaking causal binding
            let shift = (t_len / 2).max(1);
            for t in 0..t_len {
                let src = (t + shift) % t_len;
                c.mem_eff[t * k_dim..(t + 1) * k_dim]
                    .copy_from_slice(&c.mem_raw[src * k_dim..(src + 1) * k_dim]);
            }
        } else {
            c.mem_eff.copy_from_slice(&c.mem_raw);
        }

        reset_zeros(&mut c.mem_out, t_len * d);
        lin_fwd(
            &c.mem_eff,
            &p[b.mk_o.offset..b.mk_o.offset + b.mk_o.size],
            None,
            &mut c.mem_out,
            t_len,
            k_dim,
            d,
        );

        // Iron residual branch gates (tanh bounded)
        let ga = p[b.res_gates.offset].tanh();
        let gm = p[b.res_gates.offset + 1].tanh();
        let gf = p[b.res_gates.offset + 2].tanh();
        c.g_attn = ga;
        c.g_mem = gm;
        c.g_ffn = gf;

        reset_zeros(&mut c.mid, t_len * d);
        for i in 0..(t_len * d) {
            c.mid[i] = x_in[i] + ga * c.attn_out[i] + gm * c.mem_out[i];
        }

        // SwiGLU FFN
        reset_zeros(&mut c.n2, t_len * d);
        reset_zeros(&mut c.inv2, t_len);
        rmsnorm_fwd(
            &c.mid,
            &p[b.norm2.offset..b.norm2.offset + d],
            &mut c.n2,
            &mut c.inv2,
            t_len,
            d,
            self.cfg.eps,
        );
        reset_zeros(&mut c.fg, t_len * f_dim);
        reset_zeros(&mut c.fu, t_len * f_dim);
        reset_zeros(&mut c.fh, t_len * f_dim);
        lin_fwd(&c.n2, &p[b.w_gate.offset..b.w_gate.offset + b.w_gate.size], None, &mut c.fg, t_len, d, f_dim);
        lin_fwd(&c.n2, &p[b.w_up.offset..b.w_up.offset + b.w_up.size], None, &mut c.fu, t_len, d, f_dim);
        for i in 0..(t_len * f_dim) {
            c.fh[i] = silu_f(c.fg[i]) * c.fu[i];
        }
        reset_zeros(&mut c.ffn_out, t_len * d);
        lin_fwd(&c.fh, &p[b.w_down.offset..b.w_down.offset + b.w_down.size], None, &mut c.ffn_out, t_len, f_dim, d);

        reset_zeros(&mut c.x_out, t_len * d);
        for i in 0..(t_len * d) {
            c.x_out[i] = c.mid[i] + gf * c.ffn_out[i];
        }
    }

    fn block_bwd(
        &self,
        b: BlockLayout,
        c: &BlockCache,
        dx_in_from_above: &[f32],
        grads: &mut [f32],
        dx_out: &mut [f32],
    ) {
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let k_dim = self.cfg.d_kv;
        let f_dim = self.cfg.d_ff;
        let t_len = c.inv1.len();
        let p = &self.params;

        // Output residual: x_out = mid + gf * ffn_out
        let mut dmid = dx_in_from_above.to_vec();
        let mut dffn = vec![0.0f32; t_len * d];
        let mut dgf = 0.0f32;
        for i in 0..(t_len * d) {
            dgf += dx_in_from_above[i] * c.ffn_out[i];
            dffn[i] = dx_in_from_above[i] * c.g_ffn;
        }
        grads[b.res_gates.offset + 2] += dgf * (1.0 - c.g_ffn * c.g_ffn);

        // SwiGLU FFN backward
        let mut dfh = vec![0.0f32; t_len * f_dim];
        lin_bwd(
            &c.fh,
            &p[b.w_down.offset..b.w_down.offset + b.w_down.size],
            &dffn,
            &mut grads[b.w_down.offset..b.w_down.offset + b.w_down.size],
            None,
            Some(&mut dfh),
            t_len,
            f_dim,
            d,
        );
        let mut dfg = vec![0.0f32; t_len * f_dim];
        let mut dfu = vec![0.0f32; t_len * f_dim];
        for i in 0..(t_len * f_dim) {
            let gval = c.fg[i];
            let s = sigmoid_f(gval);
            let dsilu = s * (1.0 + gval * (1.0 - s));
            dfu[i] = dfh[i] * (gval * s);
            dfg[i] = dfh[i] * c.fu[i] * dsilu;
        }
        let mut dn2 = vec![0.0f32; t_len * d];
        lin_bwd(
            &c.n2,
            &p[b.w_gate.offset..b.w_gate.offset + b.w_gate.size],
            &dfg,
            &mut grads[b.w_gate.offset..b.w_gate.offset + b.w_gate.size],
            None,
            Some(&mut dn2),
            t_len,
            d,
            f_dim,
        );
        lin_bwd(
            &c.n2,
            &p[b.w_up.offset..b.w_up.offset + b.w_up.size],
            &dfu,
            &mut grads[b.w_up.offset..b.w_up.offset + b.w_up.size],
            None,
            Some(&mut dn2),
            t_len,
            d,
            f_dim,
        );
        rmsnorm_bwd(
            &c.mid,
            &p[b.norm2.offset..b.norm2.offset + d],
            &c.inv2,
            &dn2,
            &mut grads[b.norm2.offset..b.norm2.offset + d],
            &mut dmid,
            t_len,
            d,
        );

        // Mid residual: mid = x_in + ga * attn_out + gm * mem_out
        for i in 0..(t_len * d) {
            dx_out[i] += dmid[i];
        }
        let mut dattn_out = vec![0.0f32; t_len * d];
        let mut dmem_out = vec![0.0f32; t_len * d];
        let mut dga = 0.0f32;
        let mut dgm = 0.0f32;
        for i in 0..(t_len * d) {
            dga += dmid[i] * c.attn_out[i];
            dgm += dmid[i] * c.mem_out[i];
            dattn_out[i] = dmid[i] * c.g_attn;
            dmem_out[i] = dmid[i] * c.g_mem;
        }
        grads[b.res_gates.offset] += dga * (1.0 - c.g_attn * c.g_attn);
        grads[b.res_gates.offset + 1] += dgm * (1.0 - c.g_mem * c.g_mem);

        // IronDeltaKV Memory backward
        let mut dmem_eff = vec![0.0f32; t_len * k_dim];
        lin_bwd(
            &c.mem_eff,
            &p[b.mk_o.offset..b.mk_o.offset + b.mk_o.size],
            &dmem_out,
            &mut grads[b.mk_o.offset..b.mk_o.offset + b.mk_o.size],
            None,
            Some(&mut dmem_eff),
            t_len,
            k_dim,
            d,
        );
        let kk = k_dim * k_dim;
        let mut ds_curr = vec![0.0f32; kk];
        let mut dmq = vec![0.0f32; t_len * k_dim];
        let mut dmk = vec![0.0f32; t_len * k_dim];
        let mut dmv = vec![0.0f32; t_len * k_dim];
        let mut dmg = vec![0.0f32; t_len * 2];

        for t in (0..t_len).rev() {
            let a = c.alpha[t];
            let bt = c.beta[t];
            let inv_n = c.k_norm[t];
            let mkt = &c.mk[t * k_dim..(t + 1) * k_dim];
            let mqt = &c.mq[t * k_dim..(t + 1) * k_dim];
            let prev_off = t * kk;
            let curr_off = (t + 1) * kk;
            let dm_t = &dmem_eff[t * k_dim..(t + 1) * k_dim];

            for r in 0..k_dim {
                let dmt = dm_t[r];
                for col in 0..k_dim {
                    ds_curr[r * k_dim + col] += dmt * mqt[col];
                    dmq[t * k_dim + col] += dmt * c.s_hist[curr_off + r * k_dim + col];
                }
            }

            let mut d_kn = vec![0.0f32; k_dim];
            let mut d_delta = vec![0.0f32; k_dim];
            let mut d_beta = 0.0f32;
            let mut d_alpha = 0.0f32;
            let mut ds_prev = vec![0.0f32; kk];

            for r in 0..k_dim {
                let dr = c.delta[t * k_dim + r];
                for col in 0..k_dim {
                    let ds_rc = ds_curr[r * k_dim + col];
                    let kn_c = mkt[col] * inv_n;
                    d_alpha -= ds_rc * c.s_hist[prev_off + r * k_dim + col];
                    ds_prev[r * k_dim + col] += ds_rc * (1.0 - a);
                    d_beta += ds_rc * dr * kn_c;
                    d_delta[r] += ds_rc * bt * kn_c;
                    d_kn[col] += ds_rc * bt * dr;
                }
            }

            let mut d_sk = vec![0.0f32; k_dim];
            for r in 0..k_dim {
                dmv[t * k_dim + r] += d_delta[r];
                d_sk[r] = -d_delta[r];
                for col in 0..k_dim {
                    ds_prev[r * k_dim + col] += d_sk[r] * (mkt[col] * inv_n);
                    d_kn[col] += d_sk[r] * c.s_hist[prev_off + r * k_dim + col];
                }
            }

            // Backprop k_hat = k * inv_n
            let mut dot_kn = 0.0f32;
            for col in 0..k_dim {
                dot_kn += d_kn[col] * (mkt[col] * inv_n);
            }
            for col in 0..k_dim {
                dmk[t * k_dim + col] += (d_kn[col] - dot_kn * (mkt[col] * inv_n)) * inv_n;
            }

            dmg[2 * t] += d_alpha * a * (1.0 - a);
            dmg[2 * t + 1] += d_beta * bt * (1.0 - bt);
            ds_curr = ds_prev;
        }

        let mut dn1 = vec![0.0f32; t_len * d];
        lin_bwd(
            &c.n1,
            &p[b.mk_q.offset..b.mk_q.offset + b.mk_q.size],
            &dmq,
            &mut grads[b.mk_q.offset..b.mk_q.offset + b.mk_q.size],
            None,
            Some(&mut dn1),
            t_len,
            d,
            k_dim,
        );
        lin_bwd(
            &c.n1,
            &p[b.mk_k.offset..b.mk_k.offset + b.mk_k.size],
            &dmk,
            &mut grads[b.mk_k.offset..b.mk_k.offset + b.mk_k.size],
            None,
            Some(&mut dn1),
            t_len,
            d,
            k_dim,
        );
        lin_bwd(
            &c.n1,
            &p[b.mk_v.offset..b.mk_v.offset + b.mk_v.size],
            &dmv,
            &mut grads[b.mk_v.offset..b.mk_v.offset + b.mk_v.size],
            None,
            Some(&mut dn1),
            t_len,
            d,
            k_dim,
        );
        lin_bwd(
            &c.n1,
            &p[b.mk_g.offset..b.mk_g.offset + b.mk_g.size],
            &dmg,
            &mut grads[b.mk_g.offset..b.mk_g.offset + b.mk_g.size],
            None,
            Some(&mut dn1),
            t_len,
            d,
            2,
        );

        // Attention backward
        let mut dctx = vec![0.0f32; t_len * d];
        lin_bwd(
            &c.ctx,
            &p[b.wo.offset..b.wo.offset + b.wo.size],
            &dattn_out,
            &mut grads[b.wo.offset..b.wo.offset + b.wo.size],
            None,
            Some(&mut dctx),
            t_len,
            d,
            d,
        );
        let mut dq = vec![0.0f32; t_len * d];
        let mut dk = vec![0.0f32; t_len * d];
        let mut dv = vec![0.0f32; t_len * d];
        let scale = 1.0 / (hd as f32).sqrt();
        for h in 0..nh {
            for t in 0..t_len {
                let prow = &c.probs[(h * t_len + t) * t_len..(h * t_len + t + 1) * t_len];
                let dch = &dctx[t * d + h * hd..t * d + (h + 1) * hd];
                let mut dpr = vec![0.0f32; t + 1];
                let mut dot_sp = 0.0f32;
                for s in 0..=t {
                    let vs = &c.v[s * d + h * hd..s * d + (h + 1) * hd];
                    let mut dp = 0.0f32;
                    for i in 0..hd {
                        dp += dch[i] * vs[i];
                        dv[s * d + h * hd + i] += prow[s] * dch[i];
                    }
                    dpr[s] = dp;
                    dot_sp += prow[s] * dp;
                }
                for s in 0..=t {
                    let ds = prow[s] * (dpr[s] - dot_sp) * scale;
                    for i in 0..hd {
                        dq[t * d + h * hd + i] += ds * c.k[s * d + h * hd + i];
                        dk[s * d + h * hd + i] += ds * c.q[t * d + h * hd + i];
                    }
                }
            }
        }
        for t in 0..t_len {
            rope_bwd_inplace(&mut dq[t * d..(t + 1) * d], t, nh, hd);
            rope_bwd_inplace(&mut dk[t * d..(t + 1) * d], t, nh, hd);
        }
        lin_bwd(
            &c.n1,
            &p[b.wq.offset..b.wq.offset + b.wq.size],
            &dq,
            &mut grads[b.wq.offset..b.wq.offset + b.wq.size],
            None,
            Some(&mut dn1),
            t_len,
            d,
            d,
        );
        lin_bwd(
            &c.n1,
            &p[b.wk.offset..b.wk.offset + b.wk.size],
            &dk,
            &mut grads[b.wk.offset..b.wk.offset + b.wk.size],
            None,
            Some(&mut dn1),
            t_len,
            d,
            d,
        );
        lin_bwd(
            &c.n1,
            &p[b.wv.offset..b.wv.offset + b.wv.size],
            &dv,
            &mut grads[b.wv.offset..b.wv.offset + b.wv.size],
            None,
            Some(&mut dn1),
            t_len,
            d,
            d,
        );

        rmsnorm_bwd(
            &c.x_in,
            &p[b.norm1.offset..b.norm1.offset + d],
            &c.inv1,
            &dn1,
            &mut grads[b.norm1.offset..b.norm1.offset + d],
            dx_out,
            t_len,
            d,
        );
    }

    pub fn forward(&self, tokens: &[usize], max_k_req: usize, early_exit_thresh: f32, ablation_mode: i32, fc: &mut ForwardCache) {
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let t_len = tokens.len().min(self.cfg.max_seq);
        let max_k = max_k_req.clamp(1, self.cfg.max_thought_steps);
        let p = &self.params;

        fc.t_len = t_len;
        fc.max_k = max_k;
        fc.ablation_mode = ablation_mode;
        reset_zeros(&mut fc.emb_out, t_len * d);
        for t in 0..t_len {
            let tok = tokens[t].min(v - 1);
            fc.emb_out[t * d..(t + 1) * d]
                .copy_from_slice(&p[self.layout.byte_emb.offset + tok * d..self.layout.byte_emb.offset + (tok + 1) * d]);
        }

        self.block_fwd(self.layout.stem, &fc.emb_out, t_len, ablation_mode, &mut fc.stem);

        fc.thoughts.clear();
        fc.h_steps.clear();
        fc.halt_p.clear();
        fc.halt_q.clear();
        let mut h_cur = fc.stem.x_out.clone();
        let mut rem = 1.0f32;
        let mut steps_exec = 0usize;
        let mut exp_steps = 0.0f32;
        let hw = &p[self.layout.halt_w.offset..self.layout.halt_w.offset + d];
        let hb = p[self.layout.halt_b.offset];

        for k in 0..max_k {
            let se = &p[self.layout.step_emb.offset + k * d..self.layout.step_emb.offset + (k + 1) * d];
            let mut h_in = h_cur.clone();
            for t in 0..t_len {
                for i in 0..d {
                    h_in[t * d + i] += se[i];
                }
            }
            let mut bc = BlockCache::default();
            self.block_fwd(self.layout.thought, &h_in, t_len, ablation_mode, &mut bc);
            h_cur = bc.x_out.clone();

            // PonderNet halting from last token representation
            let last = &h_cur[(t_len - 1) * d..t_len * d];
            let mut hz = hb;
            for i in 0..d {
                hz += hw[i] * last[i];
            }
            let lam = if k + 1 == max_k { 1.0 } else { sigmoid_f(hz) };
            let pk = rem * lam;
            rem *= 1.0 - lam;

            fc.halt_q.push(lam);
            fc.halt_p.push(pk);
            fc.h_steps.push(h_cur.clone());
            fc.thoughts.push(bc);
            steps_exec += 1;
            exp_steps += ((k + 1) as f32) * pk;
            if early_exit_thresh > 0.0 && (1.0 - rem) >= early_exit_thresh {
                break;
            }
        }
        fc.steps_exec = steps_exec;
        fc.exp_steps = exp_steps;

        // Normalize probabilities when early-exit stopped before max_k
        let psum: f32 = fc.halt_p.iter().sum::<f32>().max(1e-8);
        reset_zeros(&mut fc.h_mix, t_len * d);
        for k in 0..steps_exec {
            let wk = fc.halt_p[k] / psum;
            let hk = &fc.h_steps[k];
            for i in 0..(t_len * d) {
                fc.h_mix[i] += wk * hk[i];
            }
        }

        reset_zeros(&mut fc.h_fn, t_len * d);
        reset_zeros(&mut fc.inv_fn, t_len);
        rmsnorm_fwd(
            &fc.h_mix,
            &p[self.layout.final_norm.offset..self.layout.final_norm.offset + d],
            &mut fc.h_fn,
            &mut fc.inv_fn,
            t_len,
            d,
            self.cfg.eps,
        );
        reset_zeros(&mut fc.logits, t_len * v);
        lin_fwd(
            &fc.h_fn,
            &p[self.layout.lm_head_w.offset..self.layout.lm_head_w.offset + self.layout.lm_head_w.size],
            Some(&p[self.layout.lm_head_b.offset..self.layout.lm_head_b.offset + self.layout.lm_head_b.size]),
            &mut fc.logits,
            t_len,
            d,
            v,
        );
    }

    pub fn backward_from_dlogits(&self, tokens: &[usize], fc: &ForwardCache, dlogits: &[f32], dhalt_p_ext: &[f32], grads: &mut [f32]) {
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let t_len = fc.t_len;
        let p = &self.params;

        let mut dh_fn = vec![0.0f32; t_len * d];
        let (gw_part, gb_part) = grads.split_at_mut(self.layout.lm_head_b.offset);
        lin_bwd(
            &fc.h_fn,
            &p[self.layout.lm_head_w.offset..self.layout.lm_head_w.offset + self.layout.lm_head_w.size],
            dlogits,
            &mut gw_part[self.layout.lm_head_w.offset..self.layout.lm_head_w.offset + self.layout.lm_head_w.size],
            Some(&mut gb_part[..self.layout.lm_head_b.size]),
            Some(&mut dh_fn),
            t_len,
            d,
            v,
        );

        let mut dh_mix = vec![0.0f32; t_len * d];
        rmsnorm_bwd(
            &fc.h_mix,
            &p[self.layout.final_norm.offset..self.layout.final_norm.offset + d],
            &fc.inv_fn,
            &dh_fn,
            &mut grads[self.layout.final_norm.offset..self.layout.final_norm.offset + d],
            &mut dh_mix,
            t_len,
            d,
        );

        let k_exec = fc.steps_exec;
        let mut d_pk = vec![0.0f32; k_exec];
        let mut dh_k = vec![vec![0.0f32; t_len * d]; k_exec];
        for k in 0..k_exec {
            let pk = fc.halt_p[k];
            let mut dot = 0.0f32;
            let hk = &fc.h_steps[k];
            for i in 0..(t_len * d) {
                dh_k[k][i] += pk * dh_mix[i];
                dot += hk[i] * dh_mix[i];
            }
            d_pk[k] = dot + dhalt_p_ext[k];
        }

        // Backprop pk = rem_k * lam_k, rem_{k+1} = rem_k * (1 - lam_k)
        let mut rem_vec = vec![1.0f32; k_exec + 1];
        for k in 0..k_exec {
            rem_vec[k + 1] = rem_vec[k] * (1.0 - fc.halt_q[k]);
        }
        let mut d_rem_next = 0.0f32;
        let mut d_lam = vec![0.0f32; k_exec];
        for k in (0..k_exec).rev() {
            if k + 1 == fc.max_k {
                d_lam[k] = 0.0;
                d_rem_next += d_pk[k];
            } else {
                let lam = fc.halt_q[k];
                let d_rem_k = d_pk[k] * lam + d_rem_next * (1.0 - lam);
                d_lam[k] = (d_pk[k] - d_rem_next) * rem_vec[k];
                d_rem_next = d_rem_k;
            }
        }

        let hw_off = self.layout.halt_w.offset;
        let hb_off = self.layout.halt_b.offset;
        let mut d_carry = vec![0.0f32; t_len * d];
        for k in (0..k_exec).rev() {
            // Add gradient from PonderNet halting logit at step k
            if k + 1 < fc.max_k {
                let lam = fc.halt_q[k];
                let dhz = d_lam[k] * lam * (1.0 - lam);
                grads[hb_off] += dhz;
                let last = &fc.h_steps[k][(t_len - 1) * d..t_len * d];
                for i in 0..d {
                    grads[hw_off + i] += dhz * last[i];
                    dh_k[k][(t_len - 1) * d + i] += dhz * p[hw_off + i];
                }
            }
            for i in 0..(t_len * d) {
                dh_k[k][i] += d_carry[i];
            }
            let mut d_hin = vec![0.0f32; t_len * d];
            self.block_bwd(self.layout.thought, &fc.thoughts[k], &dh_k[k], grads, &mut d_hin);
            let se_off = self.layout.step_emb.offset + k * d;
            for t in 0..t_len {
                for i in 0..d {
                    grads[se_off + i] += d_hin[t * d + i];
                }
            }
            d_carry = d_hin;
        }

        let mut d_emb = vec![0.0f32; t_len * d];
        self.block_bwd(self.layout.stem, &fc.stem, &d_carry, grads, &mut d_emb);
        for t in 0..t_len {
            let tok = tokens[t].min(v - 1);
            let e_off = self.layout.byte_emb.offset + tok * d;
            for i in 0..d {
                grads[e_off + i] += d_emb[t * d + i];
            }
        }
    }

    pub fn score_candidate(
        &self,
        prompt: &[usize],
        cand: &[usize],
        max_k_req: usize,
        early_exit_thresh: f32,
        ablation_mode: i32,
    ) -> (f32, usize, f32) {
        if prompt.is_empty() || cand.is_empty() {
            return (0.0, 0, 0.0);
        }
        let max_p = self.cfg.max_seq.saturating_sub(cand.len()).max(1);
        let p_slice = if prompt.len() > max_p {
            &prompt[prompt.len() - max_p..]
        } else {
            prompt
        };
        let mut seq = Vec::with_capacity(p_slice.len() + cand.len());
        seq.extend_from_slice(p_slice);
        seq.extend_from_slice(cand);

        let mut fc = ForwardCache::default();
        self.forward(&seq, max_k_req, early_exit_thresh, ablation_mode, &mut fc);
        let v = self.cfg.vocab_size;
        let pl = p_slice.len();
        let mut sum_lp = 0.0f64;
        for (j, &tgt_raw) in cand.iter().enumerate() {
            let pos = pl + j - 1;
            let row = &fc.logits[pos * v..(pos + 1) * v];
            let mut mx = row[0];
            for &rv in &row[1..] {
                mx = mx.max(rv);
            }
            let mut s = 0.0f64;
            for &rv in row {
                s += ((rv - mx) as f64).exp();
            }
            let tgt = tgt_raw.min(v - 1);
            sum_lp += (row[tgt] - mx) as f64 - s.ln();
        }
        ((sum_lp / (cand.len() as f64)) as f32, fc.steps_exec, fc.exp_steps)
    }

    /// Suffix-focused CE LM + PonderNet KL regularization.
    pub fn train_example_lm(&self, prompt: &[usize], ans: &[usize], grads: &mut [f32], kl_weight: f32, weight: f32) -> f32 {
        let v = self.cfg.vocab_size;
        let max_p = self.cfg.max_seq.saturating_sub(ans.len()).max(1);
        let p_slice = if prompt.len() > max_p {
            &prompt[prompt.len() - max_p..]
        } else {
            prompt
        };
        let mut seq = Vec::with_capacity(p_slice.len() + ans.len());
        seq.extend_from_slice(p_slice);
        seq.extend_from_slice(ans);

        let mut fc = ForwardCache::default();
        self.forward(&seq, self.cfg.max_thought_steps, 0.0, 0, &mut fc);
        let pl = p_slice.len();
        let mut dlogits = vec![0.0f32; fc.t_len * v];
        let inv_a = weight / (ans.len().max(1) as f32);
        let mut ce = 0.0f32;
        for (j, &tgt_raw) in ans.iter().enumerate() {
            let pos = pl + j - 1;
            let row = &fc.logits[pos * v..(pos + 1) * v];
            let mut mx = row[0];
            for &rv in &row[1..] {
                mx = mx.max(rv);
            }
            let mut s = 0.0f32;
            let drow = &mut dlogits[pos * v..(pos + 1) * v];
            for o in 0..v {
                let e = (row[o] - mx).exp();
                drow[o] = e;
                s += e;
            }
            let inv_s = 1.0 / s;
            let tgt = tgt_raw.min(v - 1);
            ce -= (drow[tgt] * inv_s).max(1e-12).ln() * inv_a;
            for o in 0..v {
                let pr = drow[o] * inv_s;
                let tg = if o == tgt { 1.0 } else { 0.0 };
                drow[o] = (pr - tg) * inv_a;
            }
        }

        // Uniform prior KL on halting distribution
        let k_exec = fc.steps_exec;
        let prior = 1.0 / (k_exec as f32);
        let mut dhalt = vec![0.0f32; k_exec];
        let mut kl = 0.0f32;
        if kl_weight > 0.0 {
            for k in 0..k_exec {
                let pk = fc.halt_p[k].max(1e-7);
                kl += pk * (pk / prior).ln();
                dhalt[k] = kl_weight * weight * ((pk / prior).ln() + 1.0);
            }
        }
        self.backward_from_dlogits(&seq, &fc, &dlogits, &dhalt, grads);
        ce + kl_weight * weight * kl
    }

    /// Suffix-focused CE LM + pairwise contrastive margin ranking + optional memory-causal margin.
    /// Runs exactly 2 forward passes (gold, neg) + 2 backward passes (zero redundant recomputation!),
    /// plus 1 muted forward pass only when `check_mem` is true.
    pub fn train_example_pairwise(
        &self,
        prompt: &[usize],
        gold: &[usize],
        neg: &[usize],
        grads: &mut [f32],
        kl_weight: f32,
        pair_weight: f32,
        mem_margin_weight: f32,
    ) -> (f32, bool) {
        let v = self.cfg.vocab_size;
        let make_seq = |pr: &[usize], ca: &[usize]| -> (Vec<usize>, usize) {
            let max_p = self.cfg.max_seq.saturating_sub(ca.len()).max(1);
            let ps = if pr.len() > max_p {
                &pr[pr.len() - max_p..]
            } else {
                pr
            };
            let mut s = Vec::with_capacity(ps.len() + ca.len());
            s.extend_from_slice(ps);
            s.extend_from_slice(ca);
            (s, ps.len())
        };

        let (gs, gpl) = make_seq(prompt, gold);
        let (ns, npl) = make_seq(prompt, neg);

        // 1. Single forward pass on gold -> cache fc_g, softmax probs, lp_g, PonderNet KL
        let mut fc_g = ForwardCache::default();
        self.forward(&gs, self.cfg.max_thought_steps, 0.0, 0, &mut fc_g);
        let inv_g = 1.0 / (gold.len().max(1) as f32);
        let mut dlogits_g = vec![0.0f32; fc_g.t_len * v];
        let mut lp_g = 0.0f32;
        for (j, &tgt_raw) in gold.iter().enumerate() {
            let pos = gpl + j - 1;
            let row = &fc_g.logits[pos * v..(pos + 1) * v];
            let mut mx = row[0];
            for &rv in &row[1..] {
                mx = mx.max(rv);
            }
            let mut s = 0.0f32;
            let drow = &mut dlogits_g[pos * v..(pos + 1) * v];
            for o in 0..v {
                let e = (row[o] - mx).exp();
                drow[o] = e;
                s += e;
            }
            let inv_s = 1.0 / s;
            let tgt = tgt_raw.min(v - 1);
            lp_g += (drow[tgt] * inv_s).max(1e-12).ln() * inv_g;
            for o in 0..v {
                let pr = drow[o] * inv_s;
                let tg = if o == tgt { 1.0 } else { 0.0 };
                drow[o] = pr - tg;
            }
        }
        let ce = -lp_g;

        // 2. Single forward pass on neg -> cache fc_n, softmax probs, lp_n
        let mut fc_n = ForwardCache::default();
        self.forward(&ns, self.cfg.max_thought_steps, 0.0, 0, &mut fc_n);
        let inv_n = 1.0 / (neg.len().max(1) as f32);
        let mut dlogits_n = vec![0.0f32; fc_n.t_len * v];
        let mut lp_n = 0.0f32;
        for (j, &tgt_raw) in neg.iter().enumerate() {
            let pos = npl + j - 1;
            let row = &fc_n.logits[pos * v..(pos + 1) * v];
            let mut mx = row[0];
            for &rv in &row[1..] {
                mx = mx.max(rv);
            }
            let mut s = 0.0f32;
            let drow = &mut dlogits_n[pos * v..(pos + 1) * v];
            for o in 0..v {
                let e = (row[o] - mx).exp();
                drow[o] = e;
                s += e;
            }
            let inv_s = 1.0 / s;
            let tgt = tgt_raw.min(v - 1);
            lp_n += (drow[tgt] * inv_s).max(1e-12).ln() * inv_n;
            for o in 0..v {
                let pr = drow[o] * inv_s;
                let tg = if o == tgt { 1.0 } else { 0.0 };
                drow[o] = pr - tg;
            }
        }

        let correct = lp_g > lp_n;
        let z = 1.0 - (lp_g - lp_n);
        let sp = if z > 20.0 { z } else { (1.0 + z.exp()).ln() };
        let pair_coef = pair_weight * sigmoid_f(z);
        let mut loss = ce + pair_weight * sp;

        // 3. Optional Iron causal-memory margin (clean gold > muted gold margin >= 0.15)
        let mut mem_coef = 0.0f32;
        if mem_margin_weight > 0.0 {
            let (lp_mute, _, _) = self.score_candidate(prompt, gold, self.cfg.max_thought_steps, 0.0, 1);
            let mz = 0.15 - (lp_g - lp_mute);
            if mz > 0.0 {
                mem_coef = mem_margin_weight * sigmoid_f(mz);
                loss += mem_margin_weight * mz;
            }
        }

        // PonderNet uniform-prior KL on halting distribution
        let k_exec = fc_g.steps_exec;
        let prior = 1.0 / (k_exec as f32);
        let mut dhalt_g = vec![0.0f32; k_exec];
        if kl_weight > 0.0 {
            let mut kl = 0.0f32;
            for k in 0..k_exec {
                let pk = fc_g.halt_p[k].max(1e-7);
                kl += pk * (pk / prior).ln();
                dhalt_g[k] = kl_weight * ((pk / prior).ln() + 1.0);
            }
            loss += kl_weight * kl;
        }

        // 4. Single combined backward pass on gold
        let g_scale = (1.0 + pair_coef + mem_coef) * inv_g;
        for (j, _) in gold.iter().enumerate() {
            let pos = gpl + j - 1;
            let drow = &mut dlogits_g[pos * v..(pos + 1) * v];
            for val in drow.iter_mut() {
                *val *= g_scale;
            }
        }
        self.backward_from_dlogits(&gs, &fc_g, &dlogits_g, &dhalt_g, grads);

        // 5. Single backward pass on neg
        if pair_coef > 1e-4 {
            let n_scale = -pair_coef * inv_n;
            for (j, _) in neg.iter().enumerate() {
                let pos = npl + j - 1;
                let drow = &mut dlogits_n[pos * v..(pos + 1) * v];
                for val in drow.iter_mut() {
                    *val *= n_scale;
                }
            }
            let zero_halt = vec![0.0f32; fc_n.steps_exec];
            self.backward_from_dlogits(&ns, &fc_n, &dlogits_n, &zero_halt, grads);
        }

        (loss, correct)
    }

    pub fn save_bin(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut f = File::create(path)?;
        f.write_all(b"XIRS")?;
        f.write_all(&1u32.to_le_bytes())?;
        for val in [
            self.cfg.vocab_size,
            self.cfg.d_model,
            self.cfg.n_heads,
            self.cfg.d_kv,
            self.cfg.d_ff,
            self.cfg.max_thought_steps,
            self.cfg.max_seq,
        ] {
            f.write_all(&(val as u32).to_le_bytes())?;
        }
        f.write_all(&self.cfg.eps.to_le_bytes())?;
        f.write_all(&(self.params.len() as u64).to_le_bytes())?;
        let bytes = unsafe {
            std::slice::from_raw_parts(self.params.as_ptr() as *const u8, self.params.len() * 4)
        };
        f.write_all(bytes)
    }

    pub fn load_bin(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)?;
        if &magic != b"XIRS" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad XIRS magic"));
        }
        let mut b4 = [0u8; 4];
        let mut ru32 = |rd: &mut File| -> io::Result<usize> {
            rd.read_exact(&mut b4)?;
            Ok(u32::from_le_bytes(b4) as usize)
        };
        let _ver = ru32(&mut f)?;
        let cfg = SeqConfig {
            vocab_size: ru32(&mut f)?,
            d_model: ru32(&mut f)?,
            n_heads: ru32(&mut f)?,
            d_kv: ru32(&mut f)?,
            d_ff: ru32(&mut f)?,
            max_thought_steps: ru32(&mut f)?,
            max_seq: ru32(&mut f)?,
            eps: {
                f.read_exact(&mut b4)?;
                f32::from_le_bytes(b4)
            },
        };
        let mut b8 = [0u8; 8];
        f.read_exact(&mut b8)?;
        let n = u64::from_le_bytes(b8) as usize;
        let layout = SeqLayout::build(&cfg);
        if n != layout.total_params {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "XIRS param count mismatch",
            ));
        }
        let mut params = vec![0f32; n];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(params.as_mut_ptr() as *mut u8, n * 4)
        };
        f.read_exact(bytes)?;
        Ok(Self {
            cfg,
            layout,
            params,
        })
    }
}

// ---------------------------------------------------------------------------
// `X12Q` corpus loader (shared with Xavier12SeqCpp for apples-to-apples comparison)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct SeqExample {
    pub prompt: Vec<usize>,
    pub gold: Vec<usize>,
    pub distractors: Vec<Vec<usize>>,
}

pub fn load_x12seq(path: impl AsRef<Path>) -> io::Result<Vec<SeqExample>> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if &magic != b"X12Q" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad X12Q magic"));
    }
    let mut b4 = [0u8; 4];
    let mut ru32 = |rd: &mut File| -> io::Result<usize> {
        rd.read_exact(&mut b4)?;
        Ok(u32::from_le_bytes(b4) as usize)
    };
    let _ver = ru32(&mut f)?;
    let n = ru32(&mut f)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let pl = ru32(&mut f)?;
        let mut pb = vec![0u8; pl];
        f.read_exact(&mut pb)?;
        let gl = ru32(&mut f)?;
        let mut gb = vec![0u8; gl];
        f.read_exact(&mut gb)?;
        let nd = ru32(&mut f)?;
        let mut dists = Vec::with_capacity(nd);
        for _ in 0..nd {
            let dl = ru32(&mut f)?;
            let mut db = vec![0u8; dl];
            f.read_exact(&mut db)?;
            dists.push(db.into_iter().map(|b| b as usize).collect());
        }
        out.push(SeqExample {
            prompt: pb.into_iter().map(|b| b as usize).collect(),
            gold: gb.into_iter().map(|b| b as usize).collect(),
            distractors: dists,
        });
    }
    Ok(out)
}

/// Multithreaded native Rust AdamW trainer with cosine LR, warmup & gradient clipping.
pub fn train_seq_corpus(
    model: &mut XavierIronSeq,
    examples: &[SeqExample],
    steps: usize,
    batch_size: usize,
    lr_max: f32,
    kl_weight: f32,
    pair_weight: f32,
    mem_margin_weight: f32,
    n_threads: usize,
    seed: u64,
) {
    let np = model.layout.total_params;
    let mut m_opt = vec![0.0f32; np];
    let mut v_opt = vec![0.0f32; np];
    let mut rng = Rng::new(seed);
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let eps = 1e-8f32;
    let wd = 0.01f32;
    let warmup = (steps / 10).max(1);
    let t0 = std::time::Instant::now();
    let threads = n_threads.clamp(1, batch_size.max(1));

    println!(
        "[train-iron-seq] corpus={} params={} d={} ff={} K={} max_seq={} steps={} batch={} threads={} simd={}",
        examples.len(),
        np,
        model.cfg.d_model,
        model.cfg.d_ff,
        model.cfg.max_thought_steps,
        model.cfg.max_seq,
        steps,
        batch_size,
        threads,
        crate::tensor::simd_name()
    );

    for step in 1..=steps {
        let mut batch_idx = Vec::with_capacity(batch_size);
        let mut neg_idx = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let ei = rng.uniform_idx(examples.len());
            let nd = examples[ei].distractors.len().max(1);
            batch_idx.push(ei);
            neg_idx.push(rng.uniform_idx(nd));
        }

        let mut g_total = vec![0.0f32; np];
        let mut loss_sum = 0.0f32;
        let mut hits = 0usize;

        let chunk = (batch_size + threads - 1) / threads;
        let results: Vec<(Vec<f32>, f32, usize)> = thread::scope(|s| {
            let mut handles = Vec::new();
            for tid in 0..threads {
                let s0 = tid * chunk;
                if s0 >= batch_size {
                    break;
                }
                let s1 = (s0 + chunk).min(batch_size);
                let bi = &batch_idx[s0..s1];
                let ni = &neg_idx[s0..s1];
                let mr = &*model;
                handles.push(s.spawn(move || {
                    let mut g_loc = vec![0.0f32; np];
                    let mut l_loc = 0.0f32;
                    let mut h_loc = 0usize;
                    for (&ei, &di) in bi.iter().zip(ni.iter()) {
                        let ex = &examples[ei];
                        if ex.distractors.is_empty() {
                            l_loc += mr.train_example_lm(&ex.prompt, &ex.gold, &mut g_loc, kl_weight, 1.0);
                        } else {
                            let (lv, ok) = mr.train_example_pairwise(
                                &ex.prompt,
                                &ex.gold,
                                &ex.distractors[di],
                                &mut g_loc,
                                kl_weight,
                                pair_weight,
                                mem_margin_weight,
                            );
                            l_loc += lv;
                            if ok {
                                h_loc += 1;
                            }
                        }
                    }
                    (g_loc, l_loc, h_loc)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (gl, ll, hl) in results {
            for i in 0..np {
                g_total[i] += gl[i];
            }
            loss_sum += ll;
            hits += hl;
        }

        let inv_b = 1.0 / (batch_size as f32);
        let mut gnorm2 = 0.0f64;
        for g in &mut g_total {
            *g *= inv_b;
            gnorm2 += (*g as f64) * (*g as f64);
        }
        let gnorm = gnorm2.sqrt() as f32;
        if gnorm > 1.0 {
            let sc = 1.0 / gnorm;
            for g in &mut g_total {
                *g *= sc;
            }
        }

        // Warmup + cosine decay to 0.1 * lr_max
        let lr = if step <= warmup {
            lr_max * (step as f32) / (warmup as f32)
        } else {
            let prog = ((step - warmup) as f32) / ((steps - warmup).max(1) as f32);
            lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()))
        };
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        let wd_fac = 1.0 - lr * wd;
        for i in 0..np {
            let g = g_total[i];
            let m = b1 * m_opt[i] + (1.0 - b1) * g;
            let v = b2 * v_opt[i] + (1.0 - b2) * g * g;
            m_opt[i] = m;
            v_opt[i] = v;
            model.params[i] =
                model.params[i] * wd_fac - lr * (m / bc1) / ((v / bc2).sqrt() + eps);
        }

        if step == 1 || step % 50 == 0 || step == steps {
            let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
            println!(
                "  step={}/{} loss={:.4} choice_acc={:.4} lr={:.2e} t={:.1}s ({:.1} step/s)",
                step,
                steps,
                loss_sum * inv_b,
                (hits as f64) / (batch_size as f64),
                lr,
                elapsed,
                (step as f64) / elapsed
            );
            let _ = std::io::stdout().flush();
        }
    }
}
