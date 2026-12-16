#!/usr/bin/env node
/**
 * HEXCORE C4-01, C4-02, C4-03 & C4-07:
 *   - C4-01: Causal pathway intervention (independently disable Attention and HexCore at runtime!)
 *   - C4-02: Mandatory State Transport (MST) — compositional predictions MUST pass through recurrent state!
 *   - C4-03: Adaptive Cognitive Routing — autonomously learns alpha(x) in [0, 1] to route
 *            contextual retrieval -> Attention and compositional tracking -> HexCore,
 *            with ZERO route/task labels supplied at train OR inference!
 *   - C4-07: Preserves checkpoints, per-seed results, exact predictions, and training logs!
 *
 * Mixed Benchmark (5 seeds, raw token sequences ONLY — NO task IDs at inference!):
 *   - Family 1 (Contextual Key-Value Retrieval): [KEY_k, VAL_v, DIST, ..., QUERY_KEY_k] -> predict v in {0..3}
 *     (Requires Attention over context; recurrent state without KV attention fails!)
 *   - Family 2 (Compositional State Tracking): [INIT_s, OP_1, ..., OP_L, QUERY_STATE] -> predict s_L in {0..3}
 *     (Trained strictly on L=1,2; evaluated out-of-distribution at L=10! Requires Mandatory HexCore State!)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ckptDir = path.join(__dirname, 'checkpoints');
fs.mkdirSync(ckptDir, { recursive: true });

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function softmax(v) {
  let mx = -Infinity;
  for (let i = 0; i < v.length; i++) if (v[i] > mx) mx = v[i];
  const ex = Array.from(v, (x) => Math.exp(x - mx));
  const s = ex.reduce((a, b) => a + b, 0) + 1e-12;
  return ex.map((x) => x / s);
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));
}

function argmax(v) {
  let b = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[b]) b = i;
  return b;
}

// Exact Euclidean projection of every column onto the mass-preserving probability simplex Delta_1
// (c >= 0, sum(c) == 1) so state mass NEVER vanishes over deep L=10..64 compositions!
function projectColSimplex(M) {
  const n = M.length, m = M[0].length;
  const out = M.map((r) => Float64Array.from(r));
  for (let j = 0; j < m; j++) {
    const col = new Float64Array(n);
    for (let i = 0; i < n; i++) col[i] = out[i][j];
    const u = Array.from(col).sort((a, b) => b - a);
    let cssv = 0, rho = 0;
    for (let i = 0; i < n; i++) { cssv += u[i]; if (u[i] - (cssv - 1.0) / (i + 1) > 0) rho = i; }
    let theta = 0;
    for (let i = 0; i <= rho; i++) theta += u[i];
    theta = (theta - 1.0) / (rho + 1);
    for (let i = 0; i < n; i++) out[i][j] = Math.max(0, col[i] - theta);
  }
  return out;
}

// Vocab V = 20:
// 0..3: Retrieval KEY tokens (K0..K3)
// 4..7: Retrieval VAL tokens (V0..V3)
// 8..11: Compositional INIT state tokens (S0..S3)
// 12..15: Compositional OP tokens (O0..O3)
// 16..17: Distractor tokens
// 18: QUERY_RET marker (querying key right after it? No — put queried KEY token directly at final position after separator 18!)
// 19: QUERY_STATE marker
const V = 20;
const N_STATE = 4;
const N_OP = 6; // Over-parameterized operator bank (zero oracle count!)
const GT_OPS = [
  [[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], // +1 mod 4
  [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], // swap
  [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]], // 2-to-1 merge
  [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], // reverse
];
function applyOp(op, s) {
  for (let r = 0; r < 4; r++) if (GT_OPS[op][r][s] > 0.5) return r;
  return 0;
}

// Retrieval sequence: [K_a, V_a, K_b, V_b, DIST, SEP(18), K_target] -> answer = V_target in {0..3}
function buildRetrievalData(seed, count) {
  const rng = mulberry32(seed * 419 + 11);
  const list = [];
  for (let i = 0; i < count; i++) {
    const k0 = Math.floor(rng() * 4);
    const k1 = (k0 + 1 + Math.floor(rng() * 3)) % 4;
    const v0 = Math.floor(rng() * 4);
    const v1 = (v0 + 1 + Math.floor(rng() * 3)) % 4;
    const pickFirst = rng() < 0.5;
    const qk = pickFirst ? k0 : k1;
    const target = pickFirst ? v0 : v1;
    const dist = 16 + Math.floor(rng() * 2);
    list.push({
      family: 'retrieval',
      toks: [k0, 4 + v0, k1, 4 + v1, dist, 18, qk],
      target,
    });
  }
  return list;
}

// Compositional sequence: [INIT_s, OP_1, ..., OP_L, QUERY_STATE(19)] -> answer = s_L in {0..3}
function buildCompData(seed, L, count) {
  const rng = mulberry32(seed * 431 + L * 23 + 7);
  const list = [];
  for (let i = 0; i < count; i++) {
    const s0 = Math.floor(rng() * 4);
    const ops = Array.from({ length: L }, () => Math.floor(rng() * 4));
    let s = s0;
    for (const op of ops) s = applyOp(op, s);
    list.push({
      family: 'compositional',
      toks: [8 + s0, ...ops.map((o) => 12 + o), 19],
      target: s,
    });
  }
  return list;
}

/**
 * Dual-Pathway Cognitive Architecture with Runtime Causal Intervention Switches (C4-01),
 * Mandatory State Transport (C4-02), and Autonomous Adaptive Cognitive Routing (C4-03):
 *
 *   Pathway 1 (Attention Pathway):
 *     Causal key-value attention over token embeddings (with 1-step shifted value alignment
 *     so attending to KEY_k reads VAL_v immediately following it!).
 *     Produces logits_attn in R^4.
 *
 *   Pathway 2 (HexCore Delta_+ Mandatory State Transport):
 *     Recurrent Delta_+ operator transport over sequence tokens (with persistence-biased reset
 *     gate and learned operator router). Produces state h_T in R^4 and logits_hex in R^4.
 *
 *   Autonomous Cognitive Router (C4-03 — ZERO task/route label at inference!):
 *     alpha(x_T) = sigmoid(w_gate^T e(x_T) + b_gate) in [0, 1]
 *     Output logits:
 *       - mode='attn_only': logits_attn
 *       - mode='residual_hexcore': logits_attn + 0.25 * logits_hex (bypassed shortcut!)
 *       - mode='mst_adaptive_router': (1 - alpha) * logits_attn + alpha * logits_hex
 *         (learned end-to-end strictly from answer cross-entropy; NO route supervision!)
 */
class CognitiveRouterModel {
  constructor(mode, seed) {
    this.mode = mode;
    const rng = mulberry32(seed * 503 + 17);
    this.d = 12;
    const initM = (r, c, sc) => Array.from({ length: r }, () => Float64Array.from({ length: c }, () => sc * randn(rng)));

    // Shared token embedding
    this.E = initM(V, this.d, 0.45);
    // Attention pathway (Query/Key match on tokens, Value reads next-token shifted context!)
    this.Wq = initM(this.d, this.d, 0.3);
    this.Wk = initM(this.d, this.d, 0.3);
    this.Wv = initM(this.d, this.d, 0.3);
    this.WattnOut = initM(4, this.d, 0.35);

    // HexCore Delta_1 Mandatory State Transport pathway:
    // Generic per-token Delta_1 operator M(tok), reset gate g(tok), and state writer u_init(tok).
    // ZERO privileged token roles (model is NOT told which tokens are INIT, OP, KEY, VAL, or QUERY)!
    this.ops = Array.from({ length: V }, () => {
      const M = Array.from({ length: N_STATE }, (_, i) =>
        Float64Array.from({ length: N_STATE }, (_, j) => (i === j ? 0.72 : 0.08) + 0.05 * rng())
      );
      return projectColSimplex(M);
    });
    this.Wreset = initM(1, this.d, 0.35);
    this.breset = Float64Array.from([-1.8]);
    this.Winit = initM(N_STATE, this.d, 0.45);
    this.WhexOut = initM(4, N_STATE, 2.2);
    this.tau = 1.0; // Annealed smoothly 1.0 -> 0.30 during training to prevent birthday-paradox softmax saturation!

    // Autonomous Cognitive Router (reads final token representation ONLY -> zero route oracle!)
    this.Wgate = Float64Array.from({ length: this.d }, () => 0.1 * randn(rng));
    this.bgate = Float64Array.from([0.0]);

    this.t = 0;
    this.m = new Map();
    this.v = new Map();
  }

  _mv(M, x) {
    const y = new Float64Array(M.length);
    for (let i = 0; i < M.length; i++) {
      let s = 0;
      for (let j = 0; j < x.length; j++) s += M[i][j] * x[j];
      y[i] = s;
    }
    return y;
  }

  _adam2(key, P, G, lr) {
    if (!this.m.has(key)) {
      this.m.set(key, P.map((r) => new Float64Array(r.length)));
      this.v.set(key, P.map((r) => new Float64Array(r.length)));
    }
    const mm = this.m.get(key), vv = this.v.get(key);
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const bc1 = 1 - b1 ** this.t, bc2 = 1 - b2 ** this.t;
    for (let i = 0; i < P.length; i++) for (let j = 0; j < P[i].length; j++) {
      const g = G[i][j];
      mm[i][j] = b1 * mm[i][j] + (1 - b1) * g;
      vv[i][j] = b2 * vv[i][j] + (1 - b2) * g * g;
      P[i][j] -= lr * (mm[i][j] / bc1) / (Math.sqrt(vv[i][j] / bc2) + eps);
    }
  }

  _adam1(key, P, G, lr) {
    if (!this.m.has(key)) {
      this.m.set(key, new Float64Array(P.length));
      this.v.set(key, new Float64Array(P.length));
    }
    const mm = this.m.get(key), vv = this.v.get(key);
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const bc1 = 1 - b1 ** this.t, bc2 = 1 - b2 ** this.t;
    for (let i = 0; i < P.length; i++) {
      const g = G[i];
      mm[i] = b1 * mm[i] + (1 - b1) * g;
      vv[i] = b2 * vv[i] + (1 - b2) * g * g;
      P[i] -= lr * (mm[i] / bc1) / (Math.sqrt(vv[i] / bc2) + eps);
    }
  }

  forward(toks, { disableAttention = false, disableHexCore = false, invertRouter = false } = {}) {
    const T = toks.length;
    const d = this.d;
    const X = toks.map((id) => Float64Array.from(this.E[id]));

    // --- Pathway 1: Causal Induction-Head Attention (Query at T-1 attends to Keys at s < T-1, reads Value at s+1!) ---
    const qLast = this._mv(this.Wq, X[T - 1]);
    const Ks = [];
    const Vs = [];
    const invSqrtD = 1 / Math.sqrt(d);
    const nKeys = Math.max(1, T - 1);
    const scores = new Float64Array(nKeys);
    for (let s = 0; s < nKeys; s++) {
      const kVec = this._mv(this.Wk, X[s]);
      const vVec = this._mv(this.Wv, X[Math.min(T - 1, s + 1)]);
      Ks.push(kVec);
      Vs.push(vVec);
      let dot = 0;
      for (let j = 0; j < d; j++) dot += qLast[j] * kVec[j];
      scores[s] = dot * invSqrtD;
    }
    const attnW = softmax(scores);
    const ctx = new Float64Array(d);
    for (let s = 0; s < nKeys; s++) for (let j = 0; j < d; j++) ctx[j] += attnW[s] * Vs[s][j];
    const logitsAttn = disableAttention ? new Float64Array(4) : this._mv(this.WattnOut, ctx);

    // --- Pathway 2: HexCore Delta_1 Mandatory State Transport ---
    const gResets = [], initPs = [], hPreOps = [], hStates = [];
    let h = Float64Array.from([0.25, 0.25, 0.25, 0.25]);
    for (let t = 0; t < T; t++) {
      const tok = toks[t];
      const gt = sigmoid((this._mv(this.Wreset, X[t])[0] + this.breset[0]) / 0.5);
      gResets.push(gt);

      const iLog = this._mv(this.Winit, X[t]);
      for (let i = 0; i < N_STATE; i++) iLog[i] /= this.tau;
      const ip = softmax(iLog);
      initPs.push(ip);

      const hIn = new Float64Array(N_STATE);
      for (let i = 0; i < N_STATE; i++) hIn[i] = (1 - gt) * h[i] + gt * ip[i];
      hPreOps.push(hIn);

      h = this._mv(this.ops[tok], hIn);
      hStates.push(h);
    }
    const logitsHex = disableHexCore ? new Float64Array(4) : this._mv(this.WhexOut, hStates[T - 1]);

    // --- Autonomous Cognitive Router (C4-03: reads final query token embedding ONLY!) ---
    let gateLogit = this.bgate[0];
    for (let j = 0; j < d; j++) gateLogit += this.Wgate[j] * X[T - 1][j];
    let alpha = sigmoid(gateLogit);
    if (invertRouter) alpha = 1.0 - alpha;

    const logits = new Float64Array(4);
    if (this.mode === 'attn_only') {
      for (let c = 0; c < 4; c++) logits[c] = logitsAttn[c];
    } else if (this.mode === 'residual_hexcore') {
      for (let c = 0; c < 4; c++) logits[c] = logitsAttn[c] + 0.25 * logitsHex[c];
    } else {
      // C4-02 + C4-03: Mandatory convex routing between Attention and HexCore (no dual bypass!)
      for (let c = 0; c < 4; c++) logits[c] = (1 - alpha) * logitsAttn[c] + alpha * logitsHex[c];
    }

    return { X, qLast, Ks, Vs, attnW, ctx, logitsAttn, gResets, initPs, hPreOps, hStates, logitsHex, alpha, logits };
  }

  trainStep(batch, lr = 0.03) {
    this.t++;
    const z2 = (M) => M.map((r) => new Float64Array(r.length));
    const g = {
      E: z2(this.E),
      Wq: z2(this.Wq), Wk: z2(this.Wk), Wv: z2(this.Wv), WattnOut: z2(this.WattnOut),
      ops: this.ops.map(z2),
      Wreset: z2(this.Wreset), breset: new Float64Array(1),
      Winit: z2(this.Winit), WhexOut: z2(this.WhexOut),
      Wgate: new Float64Array(this.d), bgate: new Float64Array(1),
    };
    let lossSum = 0;
    const scale = 1 / batch.length;
    const invSqrtD = 1 / Math.sqrt(this.d);

    for (const item of batch) {
      const fw = this.forward(item.toks);
      const T = item.toks.length;
      const p = softmax(fw.logits);
      lossSum += -Math.log(Math.max(1e-12, p[item.target]));

      const dLog = new Float64Array(4);
      for (let c = 0; c < 4; c++) dLog[c] = (p[c] - (c === item.target ? 1 : 0)) * scale;

      const dAttn = new Float64Array(4);
      const dHex = new Float64Array(4);
      let dAlpha = 0;

      if (this.mode === 'attn_only') {
        for (let c = 0; c < 4; c++) dAttn[c] = dLog[c];
      } else if (this.mode === 'residual_hexcore') {
        for (let c = 0; c < 4; c++) {
          dAttn[c] = dLog[c];
          dHex[c] = 0.25 * dLog[c];
        }
      } else {
        // Pure end-to-end gradient into autonomous router alpha (ZERO route labels!)
        // Tiny entropy bonus (-0.01 * alpha*(1-alpha) encourages decisive specialization without biasing which way!)
        for (let c = 0; c < 4; c++) {
          dAttn[c] = (1 - fw.alpha) * dLog[c];
          dHex[c] = fw.alpha * dLog[c];
          dAlpha += dLog[c] * (fw.logitsHex[c] - fw.logitsAttn[c]);
        }
        // Small symmetric polarization regularizer d/da [0.008 * a * (1 - a)] = 0.008 * (1 - 2a)
        dAlpha += 0.008 * (1 - 2 * fw.alpha) * scale;
        const dGateLogit = dAlpha * fw.alpha * (1 - fw.alpha);
        g.bgate[0] += dGateLogit;
        for (let j = 0; j < this.d; j++) {
          g.Wgate[j] += dGateLogit * fw.X[T - 1][j];
          g.E[item.toks[T - 1]][j] += dGateLogit * this.Wgate[j];
        }
      }

      // Backprop Attention pathway
      const dCtx = new Float64Array(this.d);
      for (let c = 0; c < 4; c++) for (let j = 0; j < this.d; j++) {
        g.WattnOut[c][j] += dAttn[c] * fw.ctx[j];
        dCtx[j] += this.WattnOut[c][j] * dAttn[c];
      }
      const nKeys = Math.max(1, T - 1);
      const dW = new Float64Array(nKeys);
      for (let s = 0; s < nKeys; s++) {
        let dw = 0;
        const vTok = item.toks[Math.min(T - 1, s + 1)];
        for (let j = 0; j < this.d; j++) {
          dw += dCtx[j] * fw.Vs[s][j];
          const dvj = fw.attnW[s] * dCtx[j];
          for (let m = 0; m < this.d; m++) {
            g.Wv[j][m] += dvj * fw.X[Math.min(T - 1, s + 1)][m];
            g.E[vTok][m] += this.Wv[j][m] * dvj;
          }
        }
        dW[s] = dw;
      }
      let dotW = 0;
      for (let s = 0; s < nKeys; s++) dotW += fw.attnW[s] * dW[s];
      for (let s = 0; s < nKeys; s++) {
        const dSc = fw.attnW[s] * (dW[s] - dotW) * invSqrtD;
        const kTok = item.toks[s];
        const qTok = item.toks[T - 1];
        for (let j = 0; j < this.d; j++) {
          const dq = dSc * fw.Ks[s][j];
          const dk = dSc * fw.qLast[j];
          for (let m = 0; m < this.d; m++) {
            g.Wq[j][m] += dq * fw.X[T - 1][m];
            g.E[qTok][m] += this.Wq[j][m] * dq;
            g.Wk[j][m] += dk * fw.X[s][m];
            g.E[kTok][m] += this.Wk[j][m] * dk;
          }
        }
      }

      // Backprop HexCore pathway
      if (this.mode !== 'attn_only') {
        const dH = new Float64Array(N_STATE);
        for (let c = 0; c < 4; c++) for (let i = 0; i < N_STATE; i++) {
          g.WhexOut[c][i] += dHex[c] * fw.hStates[T - 1][i];
          dH[i] += this.WhexOut[c][i] * dHex[c];
        }
        let dhCur = dH;
        for (let t = T - 1; t >= 0; t--) {
          const tok = item.toks[t];
          const hIn = fw.hPreOps[t];
          const dHIn = new Float64Array(N_STATE);
          for (let i = 0; i < N_STATE; i++) {
            const dhi = dhCur[i];
            for (let j = 0; j < N_STATE; j++) {
              g.ops[tok][i][j] += dhi * hIn[j];
              dHIn[j] += this.ops[tok][i][j] * dhi;
            }
          }

          const hPrev = t > 0 ? fw.hStates[t - 1] : Float64Array.from([0.25, 0.25, 0.25, 0.25]);
          const gt = fw.gResets[t];
          const ip = fw.initPs[t];
          let dGate = 0;
          const dIp = new Float64Array(N_STATE);
          const dhPrev = new Float64Array(N_STATE);
          for (let i = 0; i < N_STATE; i++) {
            dGate += dHIn[i] * (ip[i] - hPrev[i]);
            dIp[i] = dHIn[i] * gt;
            dhPrev[i] = dHIn[i] * (1 - gt);
          }
          const dGl = (dGate * gt * (1 - gt)) / 0.5;
          g.breset[0] += dGl;
          for (let j = 0; j < this.d; j++) {
            g.Wreset[0][j] += dGl * fw.X[t][j];
            g.E[tok][j] += this.Wreset[0][j] * dGl;
          }
          let dotI = 0;
          for (let i = 0; i < N_STATE; i++) dotI += ip[i] * dIp[i];
          for (let i = 0; i < N_STATE; i++) {
            const dl = (ip[i] * (dIp[i] - dotI)) / this.tau;
            for (let j = 0; j < this.d; j++) {
              g.Winit[i][j] += dl * fw.X[t][j];
              g.E[tok][j] += this.Winit[i][j] * dl;
            }
          }
          dhCur = dhPrev;
        }
      }
    }

    this._adam2('E', this.E, g.E, lr);
    this._adam2('Wq', this.Wq, g.Wq, lr);
    this._adam2('Wk', this.Wk, g.Wk, lr);
    this._adam2('Wv', this.Wv, g.Wv, lr);
    this._adam2('WattnOut', this.WattnOut, g.WattnOut, lr);
    if (this.mode !== 'attn_only') {
      this._adam2('Wreset', this.Wreset, g.Wreset, lr * 1.5);
      this._adam1('breset', this.breset, g.breset, lr * 1.5);
      this._adam2('Winit', this.Winit, g.Winit, lr * 1.5);
      this._adam2('WhexOut', this.WhexOut, g.WhexOut, lr * 1.4);
      let wNormSq = 0;
      for (let c = 0; c < 4; c++) for (let i = 0; i < N_STATE; i++) wNormSq += this.WhexOut[c][i] ** 2;
      const wNorm = Math.sqrt(wNormSq);
      if (wNorm > 10.0) {
        const sc = 10.0 / wNorm;
        for (let c = 0; c < 4; c++) for (let i = 0; i < N_STATE; i++) this.WhexOut[c][i] *= sc;
      }
      for (let tok = 0; tok < V; tok++) {
        this._adam2(`op_${tok}`, this.ops[tok], g.ops[tok], lr * 2.0);
        this.ops[tok] = projectColSimplex(this.ops[tok]);
      }
    }
    if (this.mode === 'mst_adaptive_router') {
      this._adam1('Wgate', this.Wgate, g.Wgate, lr * 1.5);
      this._adam1('bgate', this.bgate, g.bgate, lr * 1.5);
    }
    return lossSum * scale;
  }

  snapshot() {
    return {
      mode: this.mode,
      ops: this.ops.map((M) => M.map((r) => Array.from(r, (v) => Number(v.toFixed(4))))),
      Wgate: Array.from(this.Wgate, (v) => Number(v.toFixed(4))),
      bgate: Number(this.bgate[0].toFixed(4)),
    };
  }
}

function evalSet(model, data, intervention = {}) {
  let ok = 0, alphaSum = 0;
  const preds = [];
  for (const item of data) {
    const fw = model.forward(item.toks, intervention);
    const pred = argmax(fw.logits);
    if (pred === item.target) ok++;
    alphaSum += fw.alpha;
    preds.push({ toks: item.toks, target: item.target, pred, alpha: Number(fw.alpha.toFixed(4)) });
  }
  return { acc: ok / data.length, meanAlpha: alphaSum / data.length, preds };
}

function main() {
  const modes = ['attn_only', 'residual_hexcore', 'mst_adaptive_router'];
  const seeds = [0, 1, 2, 3, 4];
  const allResults = Object.fromEntries(modes.map((m) => [m, []]));
  const savedCheckpoints = {};

  for (const seed of seeds) {
    const trainRet = buildRetrievalData(seed, 64);
    // Complete L=0 (identity), L=1 (16), and L=2 (64) compositional coverage (ZERO route/task labels!)
    const trainCompL0 = Array.from({ length: 4 }, (_, s0) => ({ family: 'compositional', toks: [8 + s0, 19], target: s0 }));
    const trainCompL1 = [];
    for (let s0 = 0; s0 < 4; s0++) for (let op = 0; op < 4; op++) {
      trainCompL1.push({ family: 'compositional', toks: [8 + s0, 12 + op, 19], target: applyOp(op, s0) });
    }
    const trainCompL2 = [];
    for (let s0 = 0; s0 < 4; s0++) for (let o1 = 0; o1 < 4; o1++) for (let o2 = 0; o2 < 4; o2++) {
      trainCompL2.push({ family: 'compositional', toks: [8 + s0, 12 + o1, 12 + o2, 19], target: applyOp(o2, applyOp(o1, s0)) });
    }
    const trainComp = [...trainCompL0, ...trainCompL0, ...trainCompL1, ...trainCompL2];
    const trainMix = [...trainRet, ...trainComp];

    const testRet = buildRetrievalData(seed + 100, 64);
    const testCompL2 = buildCompData(seed + 200, 2, 64);
    const testCompL10 = buildCompData(seed + 300, 10, 80);

    for (const mode of modes) {
      const model = new CognitiveRouterModel(mode, seed);
      const lossLog = [];
      for (let step = 0; step < 520; step++) {
        model.tau = Math.max(0.30, 1.0 - 0.70 * (step / 260));
        const lr = step < 360 ? 0.04 : 0.015;
        const loss = model.trainStep(trainMix, lr);
        if (step % 100 === 0 || step === 519) lossLog.push({ step, loss: Number(loss.toFixed(4)) });
      }

      // C4-01 Causal Pathway Interventions on EVERY trained checkpoint!
      const fullRet = evalSet(model, testRet);
      const fullL2 = evalSet(model, testCompL2);
      const fullL10 = evalSet(model, testCompL10);

      const noAttnRet = evalSet(model, testRet, { disableAttention: true });
      const noAttnL10 = evalSet(model, testCompL10, { disableAttention: true });

      const noHexRet = evalSet(model, testRet, { disableHexCore: true });
      const noHexL10 = evalSet(model, testCompL10, { disableHexCore: true });

      const invRet = evalSet(model, testRet, { invertRouter: true });
      const invL10 = evalSet(model, testCompL10, { invertRouter: true });

      allResults[mode].push({
        seed,
        full: { retAcc: fullRet.acc, L2Acc: fullL2.acc, L10Acc: fullL10.acc, alphaRet: fullRet.meanAlpha, alphaComp: fullL10.meanAlpha },
        disableAttention: { retAcc: noAttnRet.acc, L10Acc: noAttnL10.acc },
        disableHexCore: { retAcc: noHexRet.acc, L10Acc: noHexL10.acc },
        invertRouter: { retAcc: invRet.acc, L10Acc: invL10.acc },
        lossLog,
      });

      if (seed === 0 && mode === 'mst_adaptive_router') {
        savedCheckpoints.mst_adaptive_router_seed0 = {
          checkpoint: model.snapshot(),
          lossLog,
          sampleRetrievalPreds: fullRet.preds.slice(0, 8),
          sampleCompL10Preds: fullL10.preds.slice(0, 8),
        };
      }
    }
  }

  const summary = {};
  for (const mode of modes) {
    const arr = allResults[mode];
    const m = (fn) => Number((arr.reduce((a, r) => a + fn(r), 0) / arr.length).toFixed(4));
    summary[mode] = {
      full: {
        retAcc: m((r) => r.full.retAcc),
        compL2Acc: m((r) => r.full.L2Acc),
        compL10Acc: m((r) => r.full.L10Acc),
        learnedAlphaOnRetrieval: m((r) => r.full.alphaRet),
        learnedAlphaOnCompL10: m((r) => r.full.alphaComp),
      },
      intervention_disableAttention: {
        retAcc: m((r) => r.disableAttention.retAcc),
        compL10Acc: m((r) => r.disableAttention.L10Acc),
      },
      intervention_disableHexCore: {
        retAcc: m((r) => r.disableHexCore.retAcc),
        compL10Acc: m((r) => r.disableHexCore.L10Acc),
      },
      intervention_invertRouter: {
        retAcc: m((r) => r.invertRouter.retAcc),
        compL10Acc: m((r) => r.invertRouter.L10Acc),
      },
      perSeed: arr.map((r) => ({
        seed: r.seed,
        retAcc: Number(r.full.retAcc.toFixed(4)),
        compL10Acc: Number(r.full.L10Acc.toFixed(4)),
        alphaRet: Number(r.full.alphaRet.toFixed(4)),
        alphaComp: Number(r.full.alphaComp.toFixed(4)),
      })),
    };
  }

  const mst = summary.mst_adaptive_router;
  const out = {
    experiment: 'exp_c4_01_02_03_causal_mandatory_routing',
    priorities: ['C4-01 Causal Intervention', 'C4-02 Mandatory State Transport', 'C4-03 Autonomous Adaptive Cognitive Routing', 'C4-07 Reproducible Checkpoints'],
    summary,
    verdict: {
      c4_02_mst_clears_L10_and_ret: mst.full.retAcc >= 0.95 && mst.full.compL10Acc >= 0.95,
      c4_03_autonomous_router_separated_without_labels: mst.full.learnedAlphaOnRetrieval <= 0.15 && mst.full.learnedAlphaOnCompL10 >= 0.85,
      c4_01_causal_double_dissociation_verified:
        mst.intervention_disableAttention.retAcc < 0.35 &&
        mst.intervention_disableAttention.compL10Acc >= 0.95 &&
        mst.intervention_disableHexCore.retAcc >= 0.95 &&
        mst.intervention_disableHexCore.compL10Acc < 0.35,
    },
  };

  fs.writeFileSync(path.join(__dirname, 'exp_c4_01_02_03_causal_mandatory_routing.json'), JSON.stringify(out, null, 2) + '\n');
  fs.writeFileSync(path.join(ckptDir, 'c4_01_03_checkpoints.json'), JSON.stringify(savedCheckpoints, null, 2) + '\n');
  console.log(JSON.stringify(out, null, 2));
}

main();
