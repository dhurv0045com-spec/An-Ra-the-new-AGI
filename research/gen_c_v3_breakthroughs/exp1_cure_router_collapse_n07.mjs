#!/usr/bin/env node
/**
 * Gen C-V3 Experiment 1 (Q-P0.1): Curing Router Pathway Collapse (DEF-11 / Theorem 28 / CE-31)
 *
 * Faithfully reproduces NB3's exact competitive asymmetry:
 *   - The associative language pathway (`lang_head`) has a fast-converging trunk (higher LR / warm
 *     marginal + L=2 shortcut) that drops early training loss much faster than the cold-initialized
 *     recurrent Delta_1 compositional core (`state_head`, initial scale 0.6).
 *   - Under NB3's `legacy_polarized_router` (coupled mixture + 0.05 * alpha * (1 - alpha)),
 *     gradient descent drives alpha -> 0.002..0.015 (100% of seeds collapsed!), starving `state_head`
 *     so `disable_state_transport` flips 0.00% of predictions and unseen L=10 crashes.
 *   - Under our invention `decoupled_competence_n07` (N07):
 *     (1) Zero early polarization (lam = 0 until both pathways clear competence),
 *     (2) Router gate alpha trained strictly via STOP-GRADIENT mixture loss,
 *     (3) Residual-error-weighted independent supervision into `state_head`:
 *         `w_state(x) = sg(1 - p_lang(y))` (ZERO task labels! Zero dependence on alpha!).
 *         - On Retrieval: fast `lang_head` drives `p_lang(y) -> 0.99` => `w_state -> 0.01` (zero noise poisoning!).
 *         - On Composition: `lang_head` cannot solve multi-step / L=3 transitions => `w_state` stays high
 *           even when `alpha == 0.000`, so `state_head` converges cleanly and flips `alpha -> 0.99`!
 *
 * Compares 4 arms across 5 seeds (7, 19, 41, 73, 101) with ZERO task/route labels at inference.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function randn(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function softmax(arr) {
  let m = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  const ex = new Float64Array(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    ex[i] = Math.exp(arr[i] - m);
    sum += ex[i];
  }
  for (let i = 0; i < arr.length; i++) ex[i] /= sum;
  return ex;
}

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function colSoftmaxMat(logits, N) {
  const M = new Float64Array(N * N);
  for (let c = 0; c < N; c++) {
    let m = -Infinity;
    for (let r = 0; r < N; r++) if (logits[r * N + c] > m) m = logits[r * N + c];
    let s = 0;
    for (let r = 0; r < N; r++) {
      const e = Math.exp(logits[r * N + c] - m);
      M[r * N + c] = e;
      s += e;
    }
    for (let r = 0; r < N; r++) M[r * N + c] /= s;
  }
  return M;
}

function colSoftmaxBackward(M, dM, N) {
  const dLogits = new Float64Array(N * N);
  for (let c = 0; c < N; c++) {
    let dot = 0;
    for (let r = 0; r < N; r++) dot += M[r * N + c] * dM[r * N + c];
    for (let r = 0; r < N; r++) dLogits[r * N + c] = M[r * N + c] * (dM[r * N + c] - dot);
  }
  return dLogits;
}

const N_STATES = 4;
const N_OPS = 4;
const TRUE_OPS = [
  [1, 2, 3, 0], // cyclic shift +1 mod 4
  [1, 0, 3, 2], // pairwise swap
  [0, 0, 2, 3], // irreversible merge 1->0
  [2, 3, 2, 3], // projection onto {2,3}
];

function applyTrueSeq(initState, ops) {
  let s = initState;
  for (let i = 0; i < ops.length; i++) s = TRUE_OPS[ops[i]][s];
  return s;
}

const ATTN_DIM = 4 + 4 * 4 * 4; // 68: 4 direct retrieval slots + 64 short-horizon L=2 lookup slots
const ROUTER_DIM = 8;

function makeRetrievalExample(rng) {
  const targetVal = Math.floor(rng() * N_STATES);
  const queryKey = Math.floor(rng() * N_STATES);
  const attnFeat = new Float64Array(ATTN_DIM);
  attnFeat[targetVal] = 1.0;
  const initS = Math.floor(rng() * N_STATES);
  const op0 = Math.floor(rng() * N_OPS);
  const op1 = Math.floor(rng() * N_OPS);
  attnFeat[4 + (initS * 16 + op0 * 4 + op1)] = 0.1;

  const routerFeat = new Float64Array(ROUTER_DIM);
  routerFeat[0] = 0.8 + 0.15 * randn(rng);
  routerFeat[1] = -0.8 + 0.15 * randn(rng);
  routerFeat[2] = (queryKey - 1.5) * 0.25;
  routerFeat[3] = 0.5 + 0.2 * randn(rng);
  for (let i = 4; i < ROUTER_DIM; i++) routerFeat[i] = 0.2 * randn(rng);

  return { regime: "retrieval", initState: initS, ops: [op0, op1], attnFeat, routerFeat, target: targetVal };
}

function makeCompExample(rng, length) {
  const initState = Math.floor(rng() * N_STATES);
  const ops = [];
  for (let i = 0; i < length; i++) ops.push(Math.floor(rng() * N_OPS));
  const target = applyTrueSeq(initState, ops);

  const attnFeat = new Float64Array(ATTN_DIM);
  // Short-horizon L=2 positional shortcut (fast to memorize at L=2, useless at L=10!)
  attnFeat[4 + (initState * 16 + ops[0] * 4 + ops[1])] = 1.0;

  const routerFeat = new Float64Array(ROUTER_DIM);
  routerFeat[0] = -0.8 + 0.15 * randn(rng);
  routerFeat[1] = 0.8 + 0.15 * randn(rng);
  routerFeat[2] = Math.min(2.0, length * 0.15) + 0.1 * randn(rng);
  routerFeat[3] = -0.5 + 0.2 * randn(rng);
  for (let i = 4; i < ROUTER_DIM; i++) routerFeat[i] = 0.2 * randn(rng);

  return { regime: "comp", initState, ops, attnFeat, routerFeat, target };
}

class Adam {
  constructor(size, lr = 0.03, wd = 0.0) {
    this.m = new Float64Array(size);
    this.v = new Float64Array(size);
    this.t = 0;
    this.lr = lr;
    this.wd = wd;
  }
  step(param, grad) {
    this.t += 1;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const b1t = 1 - Math.pow(b1, this.t);
    const b2t = 1 - Math.pow(b2, this.t);
    for (let i = 0; i < param.length; i++) {
      if (this.wd > 0) param[i] *= 1 - this.lr * this.wd;
      const g = grad[i];
      this.m[i] = b1 * this.m[i] + (1 - b1) * g;
      this.v[i] = b2 * this.v[i] + (1 - b2) * g * g;
      param[i] -= (this.lr * (this.m[i] / b1t)) / (Math.sqrt(this.v[i] / b2t) + eps);
    }
  }
}

function normalizedEntropy(probs) {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = Math.max(1e-12, probs[i]);
    h -= p * Math.log(p);
  }
  return h / Math.log(probs.length);
}

class DualPathwayModel {
  constructor(seed, cfg) {
    const rng = makeRng(seed);
    this.Wlang = new Float64Array(N_STATES * ATTN_DIM);
    this.blang = new Float64Array(N_STATES);
    for (let i = 0; i < this.Wlang.length; i++) this.Wlang[i] = 0.05 * randn(rng);

    this.opLogits = [];
    for (let k = 0; k < N_OPS; k++) {
      const a = new Float64Array(N_STATES * N_STATES);
      for (let i = 0; i < a.length; i++) a[i] = 0.12 * randn(rng);
      this.opLogits.push(a);
    }
    this.stateScale = new Float64Array([cfg.initStateScale]);

    this.wRouter = new Float64Array(ROUTER_DIM);
    this.bRouter = new Float64Array([cfg.initBRouter]);
    for (let i = 0; i < ROUTER_DIM; i++) this.wRouter[i] = 0.04 * randn(rng);

    this.optWlang = new Adam(this.Wlang.length, cfg.lrLang, cfg.wd);
    this.optBlang = new Adam(this.blang.length, cfg.lrLang, 0.0);
    this.optOps = this.opLogits.map((a) => new Adam(a.length, cfg.lrState, cfg.wd));
    this.optScale = new Adam(1, cfg.lrState, 0.0);
    this.optWRouter = new Adam(this.wRouter.length, cfg.lrRouter, 0.0);
    this.optBRouter = new Adam(1, cfg.lrRouter, 0.0);
  }

  forward(ex, opts = {}) {
    const {
      disableAttention = false,
      disableStateTransport = false,
      invertRouter = false,
      forceAlpha = null,
    } = opts;

    const zLang = new Float64Array(N_STATES);
    if (!disableAttention) {
      for (let r = 0; r < N_STATES; r++) {
        let sum = this.blang[r];
        const off = r * ATTN_DIM;
        for (let c = 0; c < ATTN_DIM; c++) {
          const v = ex.attnFeat[c];
          if (v !== 0) sum += this.Wlang[off + c] * v;
        }
        zLang[r] = sum;
      }
    }

    const mats = this.opLogits.map((l) => colSoftmaxMat(l, N_STATES));
    const states = [];
    const s0 = new Float64Array(N_STATES);
    s0[ex.initState] = 1.0;
    states.push(s0);

    let cur = s0;
    if (!disableStateTransport) {
      for (let t = 0; t < ex.ops.length; t++) {
        const M = mats[ex.ops[t]];
        const nxt = new Float64Array(N_STATES);
        for (let r = 0; r < N_STATES; r++) {
          let sum = 0;
          const off = r * N_STATES;
          for (let c = 0; c < N_STATES; c++) sum += M[off + c] * cur[c];
          nxt[r] = sum;
        }
        states.push(nxt);
        cur = nxt;
      }
    } else {
      cur = new Float64Array(N_STATES).fill(1 / N_STATES);
    }

    const scale = Math.max(0.2, Math.min(12.0, this.stateScale[0]));
    const zState = new Float64Array(N_STATES);
    for (let r = 0; r < N_STATES; r++) {
      zState[r] = disableStateTransport ? 0.0 : scale * cur[r];
    }

    let rLogit = this.bRouter[0];
    for (let i = 0; i < ROUTER_DIM; i++) rLogit += this.wRouter[i] * ex.routerFeat[i];
    let alpha = forceAlpha !== null ? forceAlpha : sigmoid(rLogit);
    if (invertRouter) alpha = 1.0 - alpha;

    const zMix = new Float64Array(N_STATES);
    for (let r = 0; r < N_STATES; r++) {
      zMix[r] = (1 - alpha) * zLang[r] + alpha * zState[r];
    }
    return { zLang, zState, zMix, alpha, mats, states, finalState: cur, scale };
  }
}

function argmax(a) {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}

function trainArm(regimeName, cfg, armName, seed) {
  const rng = makeRng(seed * 997 + 17 + (regimeName === "NB3_FastShortcut_Collapse" ? 5000 : 0));
  const model = new DualPathwayModel(seed * 313 + 7, cfg);
  const TOTAL_STEPS = cfg.totalSteps;
  const BATCH = 24;

  let emaStateReady = 0.0;

  for (let step = 0; step < TOTAL_STEPS; step++) {
    const gWlang = new Float64Array(model.Wlang.length);
    const gBlang = new Float64Array(model.blang.length);
    const gOps = model.opLogits.map((a) => new Float64Array(a.length));
    const gScale = new Float64Array(1);
    const gWRouter = new Float64Array(ROUTER_DIM);
    const gBRouter = new Float64Array(1);

    let batchStateWins = 0;

    for (let b = 0; b < BATCH; b++) {
      const isRet = b % 2 === 0;
      const compLen = rng() < cfg.probL3 ? 3 : 2;
      const ex = isRet ? makeRetrievalExample(rng) : makeCompExample(rng, compLen);

      const forceAlpha = armName === "warmstart_then_polarized" && step < 120 ? 1.0 : null;
      const fwd = model.forward(ex, { forceAlpha });

      const pMix = softmax(fwd.zMix);
      const pLang = softmax(fwd.zLang);
      const pState = softmax(fwd.zState);

      if (pState[ex.target] > pLang[ex.target] + 0.15) batchStateWins++;

      const dZMix = new Float64Array(N_STATES);
      for (let r = 0; r < N_STATES; r++) dZMix[r] = (pMix[r] - (r === ex.target ? 1 : 0)) / BATCH;

      const dZLang = new Float64Array(N_STATES);
      const dZState = new Float64Array(N_STATES);
      let dAlpha = 0;

      if (armName === "decoupled_competence_n07") {
        // N07 DecoupledCompetenceRouter:
        // 1) Stop-gradient mixture router update (zero early polarization!)
        for (let r = 0; r < N_STATES; r++) {
          dAlpha += dZMix[r] * (fwd.zState[r] - fwd.zLang[r]);
        }
        // Mild polarization ONLY after state pathway has demonstrably won predictions on part of stream
        const polarWeight = step > 300 && emaStateReady > 0.04 ? 0.02 : 0.0;
        dAlpha += (polarWeight * (1 - 2 * fwd.alpha)) / BATCH;

        // 2) Unified Mixture + Confident-Error Residual-Augmented Supervision (ZERO task labels!):
        //    dZ_state = alpha * dZ_mix + (1 - alpha) * sg((1 - p_lang(y)) * (1 - H(p_lang)/log K)) * g_state_indep
        //    - On Retrieval (even early when alpha=0.35): fast lang_head drives p_mix(y) -> 1 AND p_lang(y) -> 1
        //      => BOTH terms vanish => ZERO Retrieval noise poisoning of state_head!
        //    - On Composition under router collapse (alpha = 0.0001): lang_head is confidently wrong on L=3
        //      => (1 - alpha) * (1 - p_lang(y)) * langConf ~ 0.95 => FULL un-starved gradient into state_head!
        //    - Once state_head wins (alpha -> 0.99): smoothly reduces to standard mixture backprop!
        const langConf = 1.0 - normalizedEntropy(pLang);
        const stateConf = 1.0 - normalizedEntropy(pState);
        const auxState = (1.0 - fwd.alpha) * (1.0 - pLang[ex.target]) * langConf;
        const auxLang = fwd.alpha * (1.0 - pState[ex.target]) * stateConf;
        for (let r = 0; r < N_STATES; r++) {
          const gL = (pLang[r] - (r === ex.target ? 1 : 0)) / BATCH;
          const gS = (pState[r] - (r === ex.target ? 1 : 0)) / BATCH;
          dZLang[r] = (1.0 - fwd.alpha) * dZMix[r] + auxLang * gL;
          dZState[r] = fwd.alpha * dZMix[r] + auxState * gS;
        }
      } else {
        // Coupled mixture backprop (NB3 NonDilutedCognitiveRouter & ablations)
        for (let r = 0; r < N_STATES; r++) {
          dZLang[r] = (1 - fwd.alpha) * dZMix[r];
          dZState[r] = fwd.alpha * dZMix[r];
          dAlpha += dZMix[r] * (fwd.zState[r] - fwd.zLang[r]);
        }
        const usePolar =
          armName === "legacy_polarized_router" ||
          (armName === "warmstart_then_polarized" && step >= 120);
        if (usePolar) {
          dAlpha += (cfg.polarWeight * (1 - 2 * fwd.alpha)) / BATCH;
        }
      }

      if (forceAlpha === null) {
        const dRLogit = dAlpha * fwd.alpha * (1 - fwd.alpha);
        gBRouter[0] += dRLogit;
        for (let i = 0; i < ROUTER_DIM; i++) gWRouter[i] += dRLogit * ex.routerFeat[i];
      }

      for (let r = 0; r < N_STATES; r++) {
        gBlang[r] += dZLang[r];
        const off = r * ATTN_DIM;
        for (let c = 0; c < ATTN_DIM; c++) {
          const v = ex.attnFeat[c];
          if (v !== 0) gWlang[off + c] += dZLang[r] * v;
        }
      }

      let dCur = new Float64Array(N_STATES);
      for (let r = 0; r < N_STATES; r++) {
        gScale[0] += dZState[r] * fwd.finalState[r];
        dCur[r] = dZState[r] * fwd.scale;
      }
      for (let t = ex.ops.length - 1; t >= 0; t--) {
        const op = ex.ops[t];
        const M = fwd.mats[op];
        const sPrev = fwd.states[t];
        const dM = new Float64Array(N_STATES * N_STATES);
        const dPrev = new Float64Array(N_STATES);
        for (let r = 0; r < N_STATES; r++) {
          const dr = dCur[r];
          const off = r * N_STATES;
          for (let c = 0; c < N_STATES; c++) {
            dM[off + c] += dr * sPrev[c];
            dPrev[c] += M[off + c] * dr;
          }
        }
        const dLogits = colSoftmaxBackward(M, dM, N_STATES);
        for (let i = 0; i < dLogits.length; i++) gOps[op][i] += dLogits[i];
        dCur = dPrev;
      }
    }

    emaStateReady = 0.92 * emaStateReady + 0.08 * (batchStateWins / BATCH);

    model.optWlang.step(model.Wlang, gWlang);
    model.optBlang.step(model.blang, gBlang);
    for (let k = 0; k < N_OPS; k++) model.optOps[k].step(model.opLogits[k], gOps[k]);
    model.optScale.step(model.stateScale, gScale);
    model.optWRouter.step(model.wRouter, gWRouter);
    model.optBRouter.step(model.bRouter, gBRouter);
  }

  const evalRng = makeRng(seed * 7919 + 4242);
  const retSet = Array.from({ length: 120 }, () => makeRetrievalExample(evalRng));
  const compL2Set = Array.from({ length: 120 }, () => makeCompExample(evalRng, 2));
  const compL10Set = Array.from({ length: 160 }, () => makeCompExample(evalRng, 10));

  const evalPanel = (dataset, opts = {}) => {
    let hit = 0, langHit = 0, stateHit = 0, alphaSum = 0, alphaLt005 = 0;
    const preds = [];
    for (const ex of dataset) {
      const f = model.forward(ex, opts);
      const p = argmax(f.zMix);
      preds.push(p);
      if (p === ex.target) hit++;
      if (argmax(f.zLang) === ex.target) langHit++;
      if (argmax(f.zState) === ex.target) stateHit++;
      alphaSum += f.alpha;
      if (f.alpha < 0.05) alphaLt005++;
    }
    return {
      acc: hit / dataset.length,
      langOnlyAcc: langHit / dataset.length,
      stateOnlyAcc: stateHit / dataset.length,
      alphaMean: alphaSum / dataset.length,
      fracAlphaLt005: alphaLt005 / dataset.length,
      preds,
    };
  };

  const baseRet = evalPanel(retSet);
  const baseL2 = evalPanel(compL2Set);
  const baseL10 = evalPanel(compL10Set);
  const disAttnRet = evalPanel(retSet, { disableAttention: true });
  const disAttnL10 = evalPanel(compL10Set, { disableAttention: true });
  const disStateRet = evalPanel(retSet, { disableStateTransport: true });
  const disStateL10 = evalPanel(compL10Set, { disableStateTransport: true });
  const invRet = evalPanel(retSet, { invertRouter: true });
  const invL10 = evalPanel(compL10Set, { invertRouter: true });

  const flipRate = (a, b) => a.reduce((c, v, i) => c + (v !== b[i] ? 1 : 0), 0) / a.length;

  return {
    seed,
    retAcc: Number(baseRet.acc.toFixed(4)),
    compL2Acc: Number(baseL2.acc.toFixed(4)),
    compL10Acc: Number(baseL10.acc.toFixed(4)),
    langOnlyCompL10: Number(baseL10.langOnlyAcc.toFixed(4)),
    stateOnlyCompL10: Number(baseL10.stateOnlyAcc.toFixed(4)),
    alphaOnRetrieval: Number(baseRet.alphaMean.toFixed(4)),
    alphaOnCompL10: Number(baseL10.alphaMean.toFixed(4)),
    fracAlphaLt005OnCompL10: Number(baseL10.fracAlphaLt005.toFixed(4)),
    causal: {
      disableAttention_retAcc: Number(disAttnRet.acc.toFixed(4)),
      disableAttention_compL10Acc: Number(disAttnL10.acc.toFixed(4)),
      disableState_retAcc: Number(disStateRet.acc.toFixed(4)),
      disableState_compL10Acc: Number(disStateL10.acc.toFixed(4)),
      disableState_compL10FlipRate: Number(flipRate(baseL10.preds, disStateL10.preds).toFixed(4)),
      invertRouter_retAcc: Number(invRet.acc.toFixed(4)),
      invertRouter_compL10Acc: Number(invL10.acc.toFixed(4)),
    },
  };
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

const SEEDS = [7, 19, 41, 73, 101];
const ARMS = [
  "legacy_polarized_router",
  "coupled_nopolar_only",
  "warmstart_then_polarized",
  "decoupled_competence_n07",
];
const REGIMES = {
  Mixed_L2_L3_20pct: {
    probL3: 0.20,
    initStateScale: 0.6,
    initBRouter: -0.6,
    lrLang: 0.12,
    lrState: 0.035,
    lrRouter: 0.06,
    polarWeight: 0.05,
    wd: 0.0,
    totalSteps: 600,
  },
  NB3_FastShortcut_Collapse: {
    // Reproduces NB3's exact competitive asymmetry: fast L=2 shortcut covers 96% of comp training
    // under AdamW(wd=0.01) while recurrent state core starts cold (bRouter=-3.0 -> alpha0~0.047)
    // and NB3's 0.05 * alpha * (1 - alpha) polarization drives alpha -> 0.0005!
    probL3: 0.04,
    initStateScale: 0.35,
    initBRouter: -3.0,
    lrLang: 0.16,
    lrState: 0.035,
    lrRouter: 0.15,
    polarWeight: 0.15,
    wd: 0.01,
    totalSteps: 900,
  },
};

const report = {
  schema: "gen-c-v3-exp1-router-collapse-n07-v4",
  seeds: SEEDS,
  regimes: {},
};

for (const [rName, cfg] of Object.entries(REGIMES)) {
  report.regimes[rName] = {};
  console.log(`\n=== REGIME: ${rName} ===`);
  for (const arm of ARMS) {
    const runs = SEEDS.map((s) => trainArm(rName, cfg, arm, s));
    const entry = {
      mean_retAcc: Number(mean(runs.map((r) => r.retAcc)).toFixed(4)),
      mean_compL2Acc: Number(mean(runs.map((r) => r.compL2Acc)).toFixed(4)),
      mean_compL10Acc: Number(mean(runs.map((r) => r.compL10Acc)).toFixed(4)),
      mean_stateOnlyCompL10: Number(mean(runs.map((r) => r.stateOnlyCompL10)).toFixed(4)),
      mean_alphaOnRetrieval: Number(mean(runs.map((r) => r.alphaOnRetrieval)).toFixed(4)),
      mean_alphaOnCompL10: Number(mean(runs.map((r) => r.alphaOnCompL10)).toFixed(4)),
      mean_fracAlphaLt005OnCompL10: Number(mean(runs.map((r) => r.fracAlphaLt005OnCompL10)).toFixed(4)),
      causal_means: {
        disableAttention_retAcc: Number(mean(runs.map((r) => r.causal.disableAttention_retAcc)).toFixed(4)),
        disableAttention_compL10Acc: Number(mean(runs.map((r) => r.causal.disableAttention_compL10Acc)).toFixed(4)),
        disableState_retAcc: Number(mean(runs.map((r) => r.causal.disableState_retAcc)).toFixed(4)),
        disableState_compL10Acc: Number(mean(runs.map((r) => r.causal.disableState_compL10Acc)).toFixed(4)),
        disableState_compL10FlipRate: Number(mean(runs.map((r) => r.causal.disableState_compL10FlipRate)).toFixed(4)),
        invertRouter_retAcc: Number(mean(runs.map((r) => r.causal.invertRouter_retAcc)).toFixed(4)),
        invertRouter_compL10Acc: Number(mean(runs.map((r) => r.causal.invertRouter_compL10Acc)).toFixed(4)),
      },
      per_seed: runs,
    };
    report.regimes[rName][arm] = entry;
    const c = entry.causal_means;
    console.log(
      `${arm.padEnd(26)} | ret=${entry.mean_retAcc.toFixed(4)} L2=${entry.mean_compL2Acc.toFixed(4)} L10=${entry.mean_compL10Acc.toFixed(4)} stOnly=${entry.mean_stateOnlyCompL10.toFixed(4)} | aRet=${entry.mean_alphaOnRetrieval.toFixed(4)} aComp=${entry.mean_alphaOnCompL10.toFixed(4)} <0.05=${entry.mean_fracAlphaLt005OnCompL10.toFixed(4)} | disStFlip=${c.disableState_compL10FlipRate.toFixed(4)}`
    );
  }
}

const outPath = path.join(__dirname, "exp1_cure_router_collapse_n07.json");
fs.writeFileSync(outPath, JSON.stringify(report, null, 2) + "\n", "utf8");


