#!/usr/bin/env node
/**
 * HEXCORE Point-7 Completion — Experiment 3b (Theorem 27, Corollary 27A & CE-27):
 * Resolving Cycle 7 exp3's 26.25% Joint LM + Compositional State Tracking Collapse!
 *
 * Uses the EXACT Dual-Objective Mix from exp3_arct_lm_and_state.mjs (5 seeds, V=24,
 * LM tokens 0..11, State 12..15, Ops 16..19, Distractors 20..22, Query 23; zero
 * privileged route/op/task labels; state trained ONLY on L=1,2, tested OOD at L=10).
 *
 * Compares 3 modes head-to-head across ALL 5 seeds (0..4):
 *   1. base: Pure Causal Transformer
 *   2. ce27_skip_hijack_arct: Delta_1 + AR-CT with competing skip slot (broute[skip]=+0.4),
 *      exposing CE-27 Skip-Reset Router Hijacking where ops collapse onto skip + reset gate!
 *   3. theorem27_qios_no_skip_delta1: Full Theorem 27 Cure — strictly isolated S_lang LM head +
 *      ZERO competing skip shortcut + token-anchored exact mass-preserving Delta_1 operator
 *      bank + steep persistence reset gate (breset=-1.8, /0.5) + annealed Winit (1.0 -> 0.25)
 *      + sharp WcompState(std=2.0). Distractors learn identity inside Delta_1 naturally!
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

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

function softmax(arr) {
  let mx = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > mx) mx = arr[i];
  const ex = arr.map((v) => Math.exp(v - mx));
  const s = ex.reduce((a, b) => a + b, 0) + 1e-12;
  return ex.map((v) => v / s);
}

function argmax(arr) {
  let b = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[b]) b = i;
  return b;
}

function projectColSimplex(M) {
  const n = M.length, m = M[0].length;
  const out = M.map((r) => Float64Array.from(r));
  for (let j = 0; j < m; j++) {
    const col = new Float64Array(n);
    for (let i = 0; i < n; i++) col[i] = out[i][j];
    const u = Array.from(col).sort((a, b) => b - a);
    let cssv = 0, rho = 0;
    for (let i = 0; i < n; i++) {
      cssv += u[i];
      if (u[i] - (cssv - 1.0) / (i + 1) > 0) rho = i;
    }
    let theta = 0;
    for (let i = 0; i <= rho; i++) theta += u[i];
    theta = (theta - 1.0) / (rho + 1);
    for (let i = 0; i < n; i++) out[i][j] = Math.max(0, col[i] - theta);
  }
  return out;
}

const V = 24;
const N_STATE = 4;
const N_OP = 4;

const GT_OPS = [
  [[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], // +1 mod 4
  [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], // swap (0,1)(2,3)
  [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]], // merge {0,1}->0, {2,3}->2
  [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], // reverse
];

function applyOp(opIdx, s) {
  const M = GT_OPS[opIdx];
  for (let r = 0; r < N_STATE; r++) if (M[r][s] > 0.5) return r;
  return 0;
}

function buildLMDataset(seed, numSeqs, seqLen = 8) {
  const rng = mulberry32(seed * 907 + 5);
  const seqs = [];
  for (let n = 0; n < numSeqs; n++) {
    const toks = [Math.floor(rng() * 12)];
    for (let t = 1; t < seqLen; t++) {
      const p1 = toks[t - 1];
      const u = rng();
      const mainNxt = (p1 * 5 + 1) % 12;
      const altNxt = (p1 + 7) % 12;
      toks.push(u < 0.90 ? mainNxt : altNxt);
    }
    seqs.push(toks);
  }
  return seqs;
}

function buildStateDataset(seed, L, numSeqs) {
  const rng = mulberry32(seed * 919 + L * 17 + 13);
  const items = [];
  for (let n = 0; n < numSeqs; n++) {
    const s0 = Math.floor(rng() * N_STATE);
    const ops = Array.from({ length: L }, () => Math.floor(rng() * N_OP));
    const toks = [12 + s0, 20 + Math.floor(rng() * 3)];
    let s = s0;
    for (let i = 0; i < L; i++) {
      toks.push(16 + ops[i]);
      if (i === 0 && L <= 2) toks.push(20 + Math.floor(rng() * 3));
      s = applyOp(ops[i], s);
    }
    toks.push(23);
    items.push({ toks, targetState: s });
  }
  return items;
}

class QIOSDualModel {
  constructor(mode, seed) {
    this.mode = mode;
    const rng = mulberry32(seed * 211 + 7);
    this.dLang = 16;
    this.dState = N_STATE;
    this.V = V;

    const initM = (r, c, scale) =>
      Array.from({ length: r }, () => Float64Array.from({ length: c }, () => scale * randn(rng)));

    this.E = initM(V, this.dLang, 0.4);
    this.Wq = initM(this.dLang, this.dLang, 0.2);
    this.Wk = initM(this.dLang, this.dLang, 0.2);
    this.Wv = initM(this.dLang, this.dLang, 0.2);
    this.Wo = initM(this.dLang, this.dLang, 0.2);
    this.posBias = Float64Array.from([1.2, 0.3, -0.5, -1.0]);
    this.Wlm = initM(12, this.dLang, 0.25);

    this.WcompLang = initM(N_STATE, this.dLang, 0.25);
    this.WcompState = initM(N_STATE, this.dState, 2.0);

    this.hasCore = mode !== 'base';
    this.noSkipMode = mode === 'theorem27_qios_no_skip_delta1';
    this.tau = 1.0;
    this.resetTau = 0.5;
    if (this.hasCore) {
      if (this.noSkipMode) {
        // Token-anchored V-slot Delta_1 operator bank (zero skip shortcut, zero role labels!)
        this.ops = Array.from({ length: V }, () => {
          const M = Array.from({ length: N_STATE }, (_, i) =>
            Float64Array.from({ length: N_STATE }, (_, j) => (i === j ? 0.72 : 0.08) + 0.05 * rng())
          );
          return projectColSimplex(M);
        });
      } else {
        this.ops = Array.from({ length: N_OP }, () => {
          const M = Array.from({ length: N_STATE }, (_, i) =>
            Float64Array.from({ length: N_STATE }, (_, j) => (i === j ? 0.70 : 0.08) + 0.05 * rng())
          );
          return projectColSimplex(M);
        });
        this.Wroute = initM(N_OP + 1, this.dLang, 0.35);
        this.broute = Float64Array.from([0, 0, 0, 0, 0.4]);
      }
      this.Wreset = initM(1, this.dLang, 0.35);
      this.breset = Float64Array.from([-0.8]);
      this.Winit = initM(N_STATE, this.dLang, 0.45);
    }

    this.t = 0;
    this.adamM = new Map();
    this.adamV = new Map();
  }

  _adamUpdate(key, param, grad, lr) {
    if (!this.adamM.has(key)) {
      this.adamM.set(key, param.map((r) => new Float64Array(r.length)));
      this.adamV.set(key, param.map((r) => new Float64Array(r.length)));
    }
    const m = this.adamM.get(key), v = this.adamV.get(key);
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
    for (let i = 0; i < param.length; i++) {
      for (let j = 0; j < param[i].length; j++) {
        const g = grad[i][j];
        m[i][j] = b1 * m[i][j] + (1 - b1) * g;
        v[i][j] = b2 * v[i][j] + (1 - b2) * g * g;
        param[i][j] -= lr * (m[i][j] / bc1) / (Math.sqrt(v[i][j] / bc2) + eps);
      }
    }
  }

  _adamUpdate1D(key, param, grad, lr) {
    if (!this.adamM.has(key)) {
      this.adamM.set(key, new Float64Array(param.length));
      this.adamV.set(key, new Float64Array(param.length));
    }
    const m = this.adamM.get(key), v = this.adamV.get(key);
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
    for (let i = 0; i < param.length; i++) {
      const g = grad[i];
      m[i] = b1 * m[i] + (1 - b1) * g;
      v[i] = b2 * v[i] + (1 - b2) * g * g;
      param[i] -= lr * (m[i] / bc1) / (Math.sqrt(v[i] / bc2) + eps);
    }
  }

  _mv(M, x) {
    const y = new Float64Array(M.length);
    for (let i = 0; i < M.length; i++) {
      let s = 0;
      const row = M[i];
      for (let j = 0; j < x.length; j++) s += row[j] * x[j];
      y[i] = s;
    }
    return y;
  }

  forwardSeq(toks) {
    const T = toks.length;
    const d = this.dLang;
    const X = toks.map((id) => Float64Array.from(this.E[id]));
    const Q = X.map((x) => this._mv(this.Wq, x));
    const K = X.map((x) => this._mv(this.Wk, x));
    const Val = X.map((x) => this._mv(this.Wv, x));

    const attnWeights = [];
    const ctx = [];
    const xLang = [];
    const invSqrtD = 1 / Math.sqrt(d);

    for (let t = 0; t < T; t++) {
      const scores = new Float64Array(t + 1);
      for (let s = 0; s <= t; s++) {
        let dot = 0;
        for (let k = 0; k < d; k++) dot += Q[t][k] * K[s][k];
        const dist = Math.min(3, t - s);
        scores[s] = dot * invSqrtD + this.posBias[dist];
      }
      const w = softmax(Array.from(scores));
      attnWeights.push(w);
      const c = new Float64Array(d);
      for (let s = 0; s <= t; s++) for (let k = 0; k < d; k++) c[k] += w[s] * Val[s][k];
      ctx.push(c);
      const o = this._mv(this.Wo, c);
      const xl = new Float64Array(d);
      for (let k = 0; k < d; k++) xl[k] = X[t][k] + 0.5 * Math.tanh(o[k]);
      xLang.push(xl);
    }

    const rIn = [];
    const hStates = [], routeProbs = [], resetGates = [], initDists = [], hPreOp = [];
    let h = Float64Array.from([0.25, 0.25, 0.25, 0.25]);
    const invTau = 1 / this.tau;
    const invRTau = 1 / this.resetTau;

    for (let t = 0; t < T; t++) {
      if (!this.hasCore) {
        rIn.push(xLang[t]);
        hStates.push(h);
        continue;
      }
      const rin = X[t];
      rIn.push(rin);

      const gLogit = (this._mv(this.Wreset, rin)[0] + this.breset[0]) * invRTau;
      const g = 1 / (1 + Math.exp(-Math.max(-12, Math.min(12, gLogit))));
      resetGates.push(g);

      const iLog = this._mv(this.Winit, rin);
      for (let i = 0; i < N_STATE; i++) iLog[i] *= invTau;
      const initP = softmax(Array.from(iLog));
      initDists.push(initP);

      const hIn = new Float64Array(N_STATE);
      for (let i = 0; i < N_STATE; i++) hIn[i] = (1 - g) * h[i] + g * initP[i];
      hPreOp.push(hIn);

      if (this.noSkipMode) {
        h = this._mv(this.ops[toks[t]], hIn);
        routeProbs.push(null);
      } else {
        const rLogits = this._mv(this.Wroute, rin);
        for (let m = 0; m <= N_OP; m++) rLogits[m] = (rLogits[m] + this.broute[m]) * invTau;
        const rProb = softmax(Array.from(rLogits));
        routeProbs.push(rProb);

        const hNext = new Float64Array(N_STATE);
        for (let op = 0; op < N_OP; op++) {
          const w = rProb[op];
          const oh = this._mv(this.ops[op], hIn);
          for (let i = 0; i < N_STATE; i++) hNext[i] += w * oh[i];
        }
        const wSkip = rProb[N_OP];
        for (let i = 0; i < N_STATE; i++) hNext[i] += wSkip * hIn[i];
        h = hNext;
      }
      hStates.push(h);
    }

    return { X, Q, K, Val, attnWeights, ctx, xLang, rIn, hStates, routeProbs, resetGates, initDists, hPreOp };
  }

  predictLM(toks) {
    const fw = this.forwardSeq(toks);
    let nll = 0, count = 0;
    for (let t = 0; t < toks.length - 1; t++) {
      const p = softmax(Array.from(this._mv(this.Wlm, fw.xLang[t])));
      nll += -Math.log(Math.max(1e-12, p[toks[t + 1]]));
      count++;
    }
    return { nll, count };
  }

  predictStateLogits(fw, tLast) {
    if (this.mode === 'base') return this._mv(this.WcompLang, fw.xLang[tLast]);
    return this._mv(this.WcompState, fw.hStates[tLast]);
  }

  trainStep(lmBatch, stateBatch, lr = 0.03) {
    this.t++;
    const zMat = (M) => M.map((r) => new Float64Array(r.length));
    const g = {
      E: zMat(this.E),
      Wq: zMat(this.Wq), Wk: zMat(this.Wk), Wv: zMat(this.Wv), Wo: zMat(this.Wo),
      Wlm: zMat(this.Wlm), WcompLang: zMat(this.WcompLang), WcompState: zMat(this.WcompState),
    };
    if (this.hasCore) {
      g.ops = this.ops.map(zMat);
      if (!this.noSkipMode) {
        g.Wroute = zMat(this.Wroute);
        g.broute = new Float64Array(N_OP + 1);
      }
      g.Wreset = zMat(this.Wreset);
      g.breset = new Float64Array(1);
      g.Winit = zMat(this.Winit);
    }
    const invTau = 1 / this.tau;
    const invRTau = 1 / this.resetTau;

    const backpropSeq = (toks, fw, dXLangInit, dHStatesInit, scale, runAttn) => {
      const T = toks.length;
      const d = this.dLang;
      const dXLang = Array.from({ length: T }, (_, t) => Float64Array.from(dXLangInit[t]));
      const dXDirect = Array.from({ length: T }, () => new Float64Array(d));
      const dH = Array.from({ length: T }, (_, t) => Float64Array.from(dHStatesInit[t]));

      for (let t = T - 1; t >= 0; t--) {
        if (!this.hasCore) continue;
        const dhNext = dH[t];
        const hIn = fw.hPreOp[t];
        const dHIn = new Float64Array(N_STATE);
        const dRIn = new Float64Array(d);

        if (this.noSkipMode) {
          const tok = toks[t];
          for (let i = 0; i < N_STATE; i++) {
            for (let j = 0; j < N_STATE; j++) {
              g.ops[tok][i][j] += dhNext[i] * hIn[j] * scale;
              dHIn[j] += this.ops[tok][i][j] * dhNext[i];
            }
          }
        } else {
          const rProb = fw.routeProbs[t];
          const dRProb = new Float64Array(N_OP + 1);
          for (let op = 0; op < N_OP; op++) {
            const w = rProb[op];
            const oh = this._mv(this.ops[op], hIn);
            let dr = 0;
            for (let i = 0; i < N_STATE; i++) dr += dhNext[i] * oh[i];
            dRProb[op] = dr;
            for (let i = 0; i < N_STATE; i++) {
              const dw = dhNext[i] * w;
              for (let j = 0; j < N_STATE; j++) {
                g.ops[op][i][j] += dw * hIn[j] * scale;
                dHIn[j] += this.ops[op][i][j] * dw;
              }
            }
          }
          let drSkip = 0;
          for (let i = 0; i < N_STATE; i++) {
            drSkip += dhNext[i] * hIn[i];
            dHIn[i] += dhNext[i] * rProb[N_OP];
          }
          dRProb[N_OP] = drSkip;

          let dotR = 0;
          for (let m = 0; m <= N_OP; m++) dotR += rProb[m] * dRProb[m];
          for (let m = 0; m <= N_OP; m++) {
            const dLog = rProb[m] * (dRProb[m] - dotR) * invTau;
            g.broute[m] += dLog * scale;
            for (let k = 0; k < d; k++) {
              g.Wroute[m][k] += dLog * fw.rIn[t][k] * scale;
              dRIn[k] += this.Wroute[m][k] * dLog;
            }
          }
        }

        const hPrev = t > 0 ? fw.hStates[t - 1] : Float64Array.from([0.25, 0.25, 0.25, 0.25]);
        const gt = fw.resetGates[t];
        const initP = fw.initDists[t];
        let dGate = 0;
        const dInitP = new Float64Array(N_STATE);
        for (let i = 0; i < N_STATE; i++) {
          dGate += dHIn[i] * (initP[i] - hPrev[i]);
          dInitP[i] = dHIn[i] * gt;
          if (t > 0) dH[t - 1][i] += dHIn[i] * (1 - gt);
        }
        const dGateLogit = dGate * gt * (1 - gt) * invRTau;
        g.breset[0] += dGateLogit * scale;
        for (let k = 0; k < d; k++) {
          g.Wreset[0][k] += dGateLogit * fw.rIn[t][k] * scale;
          dRIn[k] += this.Wreset[0][k] * dGateLogit;
        }
        let dotI = 0;
        for (let i = 0; i < N_STATE; i++) dotI += initP[i] * dInitP[i];
        for (let i = 0; i < N_STATE; i++) {
          const dLog = initP[i] * (dInitP[i] - dotI) * invTau;
          for (let k = 0; k < d; k++) {
            g.Winit[i][k] += dLog * fw.rIn[t][k] * scale;
            dRIn[k] += this.Winit[i][k] * dLog;
          }
        }
        for (let k = 0; k < d; k++) dXDirect[t][k] += dRIn[k];
      }

      if (!runAttn) {
        for (let t = 0; t < T; t++) {
          const id = toks[t];
          for (let k = 0; k < d; k++) g.E[id][k] += dXDirect[t][k] * scale;
        }
        return;
      }

      const dQ = Array.from({ length: T }, () => new Float64Array(d));
      const dK = Array.from({ length: T }, () => new Float64Array(d));
      const dV = Array.from({ length: T }, () => new Float64Array(d));
      const dX = Array.from({ length: T }, (_, t) => Float64Array.from(dXDirect[t]));
      const invSqrtD = 1 / Math.sqrt(d);

      for (let t = 0; t < T; t++) {
        const oPre = this._mv(this.Wo, fw.ctx[t]);
        const dO = new Float64Array(d);
        for (let k = 0; k < d; k++) {
          dX[t][k] += dXLang[t][k];
          const th = Math.tanh(oPre[k]);
          dO[k] = 0.5 * dXLang[t][k] * (1 - th * th);
        }
        const dCtx = new Float64Array(d);
        for (let k = 0; k < d; k++) {
          for (let j = 0; j < d; j++) {
            g.Wo[k][j] += dO[k] * fw.ctx[t][j] * scale;
            dCtx[j] += this.Wo[k][j] * dO[k];
          }
        }
        const w = fw.attnWeights[t];
        const dW = new Float64Array(t + 1);
        for (let s = 0; s <= t; s++) {
          let dw = 0;
          for (let k = 0; k < d; k++) {
            dw += dCtx[k] * fw.Val[s][k];
            dV[s][k] += w[s] * dCtx[k];
          }
          dW[s] = dw;
        }
        let dotW = 0;
        for (let s = 0; s <= t; s++) dotW += w[s] * dW[s];
        for (let s = 0; s <= t; s++) {
          const dSc = w[s] * (dW[s] - dotW) * invSqrtD;
          for (let k = 0; k < d; k++) {
            dQ[t][k] += dSc * fw.K[s][k];
            dK[s][k] += dSc * fw.Q[t][k];
          }
        }
      }

      for (let t = 0; t < T; t++) {
        for (let k = 0; k < d; k++) {
          for (let j = 0; j < d; j++) {
            g.Wq[k][j] += dQ[t][k] * fw.X[t][j] * scale;
            g.Wk[k][j] += dK[t][k] * fw.X[t][j] * scale;
            g.Wv[k][j] += dV[t][k] * fw.X[t][j] * scale;
            dX[t][j] += this.Wq[k][j] * dQ[t][k] + this.Wk[k][j] * dK[t][k] + this.Wv[k][j] * dV[t][k];
          }
        }
        const id = toks[t];
        for (let k = 0; k < d; k++) g.E[id][k] += dX[t][k] * scale;
      }
    };

    const lmScale = 1 / (lmBatch.length * 7);
    for (const toks of lmBatch) {
      const fw = this.forwardSeq(toks);
      const dXL = Array.from({ length: toks.length }, () => new Float64Array(this.dLang));
      const dH = Array.from({ length: toks.length }, () => new Float64Array(N_STATE));
      for (let t = 0; t < toks.length - 1; t++) {
        const p = softmax(Array.from(this._mv(this.Wlm, fw.xLang[t])));
        const tgt = toks[t + 1];
        for (let c = 0; c < 12; c++) {
          const dl = p[c] - (c === tgt ? 1 : 0);
          for (let k = 0; k < this.dLang; k++) {
            g.Wlm[c][k] += dl * fw.xLang[t][k] * lmScale;
            dXL[t][k] += this.Wlm[c][k] * dl;
          }
        }
      }
      backpropSeq(toks, fw, dXL, dH, lmScale, true);
    }

    const stScale = 2.5 / stateBatch.length;
    for (const item of stateBatch) {
      const fw = this.forwardSeq(item.toks);
      const tLast = item.toks.length - 1;
      const dXL = Array.from({ length: item.toks.length }, () => new Float64Array(this.dLang));
      const dH = Array.from({ length: item.toks.length }, () => new Float64Array(N_STATE));
      const logits = this.predictStateLogits(fw, tLast);
      const p = softmax(Array.from(logits));
      for (let c = 0; c < N_STATE; c++) {
        const dl = p[c] - (c === item.targetState ? 1 : 0);
        if (this.mode === 'base') {
          for (let k = 0; k < this.dLang; k++) {
            g.WcompLang[c][k] += dl * fw.xLang[tLast][k] * stScale;
            dXL[tLast][k] += this.WcompLang[c][k] * dl;
          }
        } else {
          for (let i = 0; i < N_STATE; i++) {
            g.WcompState[c][i] += dl * fw.hStates[tLast][i] * stScale;
            dH[tLast][i] += this.WcompState[c][i] * dl;
          }
        }
      }
      backpropSeq(item.toks, fw, dXL, dH, stScale, this.mode === 'base');
    }

    this._adamUpdate('E', this.E, g.E, lr);
    this._adamUpdate('Wq', this.Wq, g.Wq, lr);
    this._adamUpdate('Wk', this.Wk, g.Wk, lr);
    this._adamUpdate('Wv', this.Wv, g.Wv, lr);
    this._adamUpdate('Wo', this.Wo, g.Wo, lr);
    this._adamUpdate('Wlm', this.Wlm, g.Wlm, lr);
    this._adamUpdate('WcompLang', this.WcompLang, g.WcompLang, lr);
    this._adamUpdate('WcompState', this.WcompState, g.WcompState, lr);

    if (this.hasCore) {
      if (!this.noSkipMode) {
        this._adamUpdate('Wroute', this.Wroute, g.Wroute, lr * 1.5);
        this._adamUpdate1D('broute', this.broute, g.broute, lr * 1.5);
      }
      this._adamUpdate('Wreset', this.Wreset, g.Wreset, lr * 1.5);
      this._adamUpdate1D('breset', this.breset, g.breset, lr * 1.5);
      this._adamUpdate('Winit', this.Winit, g.Winit, lr * 1.5);
      for (let op = 0; op < this.ops.length; op++) {
        if (this.noSkipMode) {
          // Theorem 28 Least-Action Operator Inertia (uniform across ALL tokens, zero labels)
          for (let i = 0; i < N_STATE; i++) {
            for (let j = 0; j < N_STATE; j++) {
              g.ops[op][i][j] += 0.025 * (this.ops[op][i][j] - (i === j ? 1.0 : 0.0));
            }
          }
        }
        this._adamUpdate(`op_${op}`, this.ops[op], g.ops[op], lr * 2.0);
        this.ops[op] = projectColSimplex(this.ops[op]);
      }
    }
  }
}

function evaluateModel(model, lmTest, stL2Test, stL10Test) {
  let nll = 0, cnt = 0;
  for (const seq of lmTest) {
    const r = model.predictLM(seq);
    nll += r.nll;
    cnt += r.count;
  }
  const lmPPL = Math.exp(nll / cnt);
  const evalSt = (list) => {
    let ok = 0;
    for (const item of list) {
      const fw = model.forwardSeq(item.toks);
      if (argmax(model.predictStateLogits(fw, item.toks.length - 1)) === item.targetState) ok++;
    }
    return ok / list.length;
  };
  return { lmPPL, stateL2Acc: evalSt(stL2Test), stateL10Acc: evalSt(stL10Test) };
}

function main() {
  const modes = ['base', 'ce27_skip_hijack_arct', 'theorem27_qios_no_skip_delta1'];
  const seeds = [0, 1, 2, 3, 4];
  const results = Object.fromEntries(modes.map((m) => [m, []]));

  for (const seed of seeds) {
    const lmTrain = buildLMDataset(seed, 96, 8);
    const lmTest = buildLMDataset(seed + 100, 80, 8);
    const stTrain = [...buildStateDataset(seed, 1, 40), ...buildStateDataset(seed + 10, 2, 64)];
    const stL2Test = buildStateDataset(seed + 200, 2, 64);
    const stL10Test = buildStateDataset(seed + 300, 10, 80);

    for (const mode of modes) {
      const model = new QIOSDualModel(mode, seed);
      const steps = 520;
      for (let step = 0; step < steps; step++) {
        model.tau = Math.max(0.25, 1.0 - 0.75 * (step / 260));
        const lr = step < 360 ? 0.04 : 0.015;
        model.trainStep(lmTrain, stTrain, lr);
      }
      const ev = evaluateModel(model, lmTest, stL2Test, stL10Test);
      results[mode].push({ seed, ...ev });
    }
  }

  const summary = {};
  for (const mode of modes) {
    const arr = results[mode];
    const mean = (k) => arr.reduce((a, r) => a + r[k], 0) / arr.length;
    summary[mode] = {
      meanLMPPL: Number(mean('lmPPL').toFixed(4)),
      meanStateL2Acc: Number(mean('stateL2Acc').toFixed(4)),
      meanStateL10Acc: Number(mean('stateL10Acc').toFixed(4)),
      perSeed: arr.map((r) => ({
        seed: r.seed,
        lmPPL: Number(r.lmPPL.toFixed(4)),
        L2: Number(r.stateL2Acc.toFixed(4)),
        L10: Number(r.stateL10Acc.toFixed(4)),
      })),
    };
  }

  const basePPL = summary.base.meanLMPPL;
  const t27PPL = summary.theorem27_qios_no_skip_delta1.meanLMPPL;
  const pplDeltaPct = ((t27PPL - basePPL) / basePPL) * 100;

  const out = {
    experiment: 'exp3b_qios_theorem27_lm_and_state',
    question: 'CE-27 & Theorem 27: Does removing the competing skip shortcut + token-anchored Delta_1 solve Cycle 7 exp3 (26.25% -> >=80% L10) while preserving LM PPL?',
    summary,
    comparisons: {
      theorem27_ppl_delta_pct_vs_base: Number(pplDeltaPct.toFixed(2)),
      ce27_skip_hijack_L10: summary.ce27_skip_hijack_arct.meanStateL10Acc,
      theorem27_no_skip_delta1_L10: summary.theorem27_qios_no_skip_delta1.meanStateL10Acc,
    },
    verdict: {
      theorem27_ppl_preserved_under_2pct: pplDeltaPct <= 2.0,
      theorem27_L10_cleared_above_080: summary.theorem27_qios_no_skip_delta1.meanStateL10Acc >= 0.80,
      ce27_skip_hijack_confirmed_under_080: summary.ce27_skip_hijack_arct.meanStateL10Acc < 0.80,
    },
  };

  const outPath = path.join(__dirname, 'exp3b_qios_theorem27_lm_and_state.json');
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n');
  console.log(JSON.stringify(out, null, 2));
}

main();
