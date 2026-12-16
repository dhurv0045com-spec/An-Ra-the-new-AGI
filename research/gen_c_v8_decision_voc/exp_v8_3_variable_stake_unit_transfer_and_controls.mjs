#!/usr/bin/env node
/**
 * HEXCORE Gen C-V8 — Experiment V8-3 (5 seeds):
 * Variable-Stake Unit Acquisition, Neural Transfer Bridge (Unseen Stakes & Multipliers,
 * Distractor Invariance, Convention Reversal), and Causal Negative Controls.
 *
 * Directly tests & upgrades Theorem 54 & CE-57 from `research/v9/DECISION_IDENTIFIABILITY.md`:
 *   - Hidden unit u in {0..200} in buyer rule g_u(w, f) = u * w + f cents (abstain = 10c).
 *   - Fixed-prize R=100c active offers hit exact CE-57 ceiling (<= 90/201 unique rules).
 *   - Variable-stake active bisection identifies 201/201 in <= 8 offers.
 *   - Neural Transfer Bridge: neural convention encoder consumes observed variable-stake
 *     offers (with irrelevant price distractors!) and predicts decisions on UNSEEN stakes
 *     R in [150..450] and UNSEEN weights w in {2, 3, 4}, PLUS adapts after mid-episode
 *     convention reversal (u_1 -> u_2), contrasted with shuffled-outcome & no-context controls!
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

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

function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
}

const ABSTAIN = 10;
const U_MAX = 200;

function buyerBuys(u, R, w, f) {
  return u * w + f < R - ABSTAIN;
}

// Compute posterior interval [lo, hi] from a history of (R, w, f, bought), handling reversals
function inferInterval(history) {
  let lo = 0;
  let hi = U_MAX;
  let reversals = 0;
  for (const h of history) {
    const rhs = h.R - ABSTAIN - h.f;
    let newLo = lo;
    let newHi = hi;
    if (h.bought) newHi = Math.floor((rhs - 1) / h.w);
    else newLo = Math.ceil(rhs / h.w);
    const cLo = Math.max(lo, newLo);
    const cHi = Math.min(hi, newHi);
    if (cLo > cHi) {
      reversals++;
      lo = 0;
      hi = U_MAX;
      if (h.bought) hi = Math.max(0, Math.min(U_MAX, Math.floor((rhs - 1) / h.w)));
      else lo = Math.max(0, Math.min(U_MAX, Math.ceil(rhs / h.w)));
    } else {
      lo = cLo;
      hi = cHi;
    }
  }
  return { lo, hi, mid: 0.5 * (lo + hi), width: hi - lo, reversals };
}

function generateActiveVariableOffers(u, k, rng, distractorStd = 80) {
  const hist = [];
  let lo = 0;
  let hi = U_MAX;
  for (let i = 0; i < k; i++) {
    const mid = lo < hi ? Math.floor((lo + hi + 1) / 2) : lo;
    const R = mid + ABSTAIN;
    const w = 1;
    const f = 0;
    const bought = buyerBuys(u, R, w, f);
    // Irrelevant distractor price token that should NOT corrupt inference
    const distractor = Math.round(rng() * distractorStd);
    hist.push({ R, w, f, bought, distractor });
    if (bought) hi = Math.min(hi, mid - 1);
    else lo = Math.max(lo, mid);
  }
  return hist;
}

function generateRandomOfferSchedule(k, rng) {
  const sched = [];
  for (let i = 0; i < k; i++) {
    sched.push({ R: 15 + Math.floor(rng() * 205), w: 1, f: 0 });
  }
  return sched;
}

function applyFixedSchedule(u, sched, rng) {
  return sched.map((o) => ({
    R: o.R,
    w: o.w,
    f: o.f,
    bought: buyerBuys(u, o.R, o.w, o.f),
    distractor: Math.floor(rng() * 80),
  }));
}

function generateFixedPrizeOffers(u, k, rng) {
  // CE-57: Fixed prize R = 100 -> can only query u + f < 90!
  const hist = [];
  let lo = 0;
  let hi = 89;
  for (let i = 0; i < k; i++) {
    const mid = lo < hi ? Math.floor((lo + hi + 1) / 2) : lo;
    const f = Math.max(0, 90 - mid);
    const bought = buyerBuys(u, 100, 1, f);
    hist.push({ R: 100, w: 1, f, bought, distractor: Math.floor(rng() * 80) });
    if (bought) hi = Math.min(hi, mid - 1);
    else lo = Math.max(lo, mid);
  }
  return hist;
}

// Neural Convention-Transfer VoC Model:
// Encodes summary of observed offers (including distractor channel to test distractor invariance!)
// into a learned unit estimate u_hat(context), then applies a factored VoC decision head:
//    logit = alpha * ((R - ABSTAIN - f) - u_hat * w) + bias
// so it transfers to UNSEEN stakes R and UNSEEN multipliers w in {2, 3, 4}!
class NeuralUnitTransferModel {
  constructor(seed, useDistractorInvariance = false) {
    const rng = mulberry32(seed);
    this.useDistractorInvariance = useDistractorInvariance;
    // Context features: [lo/200, hi/200, mid/200, width/200, fracBought, meanDistractor/200, hasCtx]
    this.ctxDim = 7;
    this.hid = 20;
    this.W1 = Array.from({ length: this.hid }, () =>
      Array.from({ length: this.ctxDim }, () => (rng() - 0.5) * 0.4)
    );
    this.b1 = new Float64Array(this.hid);
    this.Wu = new Float64Array(this.hid);
    this.bu = 0.5;
    this.alpha = 0.12;
    this.bias = 0.0;
  }

  encodeContext(history, overrideDistractor = null) {
    if (history.length === 0) return [0.0, 1.0, 0.5, 1.0, 0.5, 0.0, 0.0];
    const inf = inferInterval(history);
    const fracB = history.filter((h) => h.bought).length / history.length;
    const meanDist =
      overrideDistractor !== null
        ? overrideDistractor / 200.0
        : mean(history.map((h) => h.distractor || 0)) / 200.0;
    return [inf.lo / 200, inf.hi / 200, inf.mid / 200, inf.width / 200, fracB, meanDist, 1.0];
  }

  forward(history, R, w, f, overrideDistractor = null) {
    const x = this.encodeContext(history, overrideDistractor);
    const h = new Float64Array(this.hid);
    let uNorm = this.bu;
    for (let i = 0; i < this.hid; i++) {
      let acc = this.b1[i];
      for (let j = 0; j < this.ctxDim; j++) acc += this.W1[i][j] * x[j];
      h[i] = Math.tanh(acc);
      uNorm += this.Wu[i] * h[i];
    }
    const uHat = 200.0 * uNorm;
    const margin = R - ABSTAIN - f - uHat * w;
    const logit = this.alpha * margin + this.bias;
    return { x, h, uNorm, uHat, margin, prob: sigmoid(logit) };
  }

  trainStep(batch, lr, rng) {
    const gW1 = Array.from({ length: this.hid }, () => new Float64Array(this.ctxDim));
    const gb1 = new Float64Array(this.hid);
    const gWu = new Float64Array(this.hid);
    let gbu = 0.0;
    let gAlpha = 0.0;
    let gBias = 0.0;
    const invN = 1.0 / batch.length;

    for (const ex of batch) {
      const { x, h, uNorm, margin, prob } = this.forward(ex.hist, ex.R, ex.w, ex.f);
      // Decision BCE loss (purely outcome-supervised transfer, no oracle u label!)
      const dLogit = (prob - (ex.y ? 1 : 0)) * invN;
      gAlpha += dLogit * Math.max(-50, Math.min(50, margin)) * 0.02;
      gBias += dLogit;
      const duNorm = -dLogit * this.alpha * ex.w * 20.0;
      gbu += duNorm;
      for (let i = 0; i < this.hid; i++) {
        gWu[i] += duNorm * h[i];
        const dh = duNorm * this.Wu[i] * (1 - h[i] * h[i]);
        gb1[i] += dh;
        for (let j = 0; j < this.ctxDim; j++) gW1[i][j] += dh * x[j];
      }

      // Counterfactual distractor-invariance penalty: ||uNorm(d) - uNorm(d')||^2
      if (this.useDistractorInvariance) {
        const altDist = rng() * 350.0;
        const alt = this.forward(ex.hist, ex.R, ex.w, ex.f, altDist);
        const diff = (uNorm - alt.uNorm) * 4.0 * invN;
        for (let i = 0; i < this.hid; i++) {
          gWu[i] += diff * (h[i] - alt.h[i]);
          const dh1 = diff * this.Wu[i] * (1 - h[i] * h[i]);
          const dh2 = -diff * this.Wu[i] * (1 - alt.h[i] * alt.h[i]);
          gb1[i] += dh1 + dh2;
          for (let j = 0; j < this.ctxDim; j++) {
            gW1[i][j] += dh1 * x[j] + dh2 * alt.x[j];
          }
        }
      }
    }
    this.bu -= lr * gbu;
    this.bias -= lr * gBias;
    this.alpha = Math.max(0.04, Math.min(0.4, this.alpha - lr * gAlpha));
    for (let i = 0; i < this.hid; i++) {
      this.Wu[i] -= lr * (gWu[i] + 1e-4 * this.Wu[i]);
      this.b1[i] -= lr * gb1[i];
      for (let j = 0; j < this.ctxDim; j++) {
        this.W1[i][j] -= lr * (gW1[i][j] + 1e-4 * this.W1[i][j]);
      }
    }
  }
}

const SEEDS = [41, 73, 109, 151, 197];
const OFFER_COUNTS = [0, 1, 2, 4, 8];

// Part 1: Exact unit identifiability curve across all 201 rules u in {0..200}
function measureIdentifiability(mode, k, seed) {
  const rng = mulberry32(seed * 313 + k * 29);
  // Shared pre-drawn random offer schedule for all 201 rules (fair non-adaptive random baseline!)
  const sharedRandomSchedule = mode === 'variable_stake_random' ? generateRandomOfferSchedule(k, rng) : null;
  const sigMap = new Map();
  let maeSum = 0;
  for (let u = 0; u <= U_MAX; u++) {
    let hist;
    if (mode === 'fixed_prize_active') hist = generateFixedPrizeOffers(u, k, rng);
    else if (mode === 'variable_stake_random') hist = applyFixedSchedule(u, sharedRandomSchedule, rng);
    else hist = generateActiveVariableOffers(u, k, rng);
    const sig = hist.map((h) => `${h.R}:${h.f}:${h.bought ? 1 : 0}`).join('|');
    sigMap.set(sig, (sigMap.get(sig) || 0) + 1);
    maeSum += Math.abs(inferInterval(hist).mid - u);
  }
  let uniqueCount = 0;
  for (const cnt of sigMap.values()) if (cnt === 1) uniqueCount++;
  return { unique_rules_out_of_201: uniqueCount, unit_mae_cents: +(maeSum / 201).toFixed(2) };
}

const identCurves = {};
for (const mode of ['fixed_prize_active', 'variable_stake_random', 'variable_stake_active_bisection']) {
  identCurves[mode] = {};
  for (const k of OFFER_COUNTS) {
    const runs = SEEDS.map((s) => measureIdentifiability(mode, k, s));
    identCurves[mode][`offers_${k}`] = {
      unique_rules: +mean(runs.map((r) => r.unique_rules_out_of_201)).toFixed(1),
      unit_mae_cents: +mean(runs.map((r) => r.unit_mae_cents)).toFixed(2),
    };
  }
}

// Part 2: Neural Transfer Bridge (Unseen stakes R in [150..450], unseen w in {2,3,4},
//         distractor invariance, convention reversal, & negative controls)
const transferRuns = {
  no_context_control: [],
  shuffled_outcome_control: [],
  fixed_prize_transfer: [],
  neural_unreg_distractor_shift: [],
  neural_invariant_variable_stake: [],
  neural_invariant_distractor_shift: [],
  neural_invariant_conv_reversal: [],
  exact_bisection_ceiling: [],
};

for (const seed of SEEDS) {
  const rng = mulberry32(seed * 881);
  const modelUnreg = new NeuralUnitTransferModel(seed, false);
  const modelInv = new NeuralUnitTransferModel(seed, true);

  // Train ONLY on seen single-weight w=1 stakes R in [20..240] (with random distractors!)
  const trainBatchAll = [];
  for (let i = 0; i < 600; i++) {
    const u = Math.floor(rng() * 201);
    const k = OFFER_COUNTS[1 + Math.floor(rng() * 4)]; // 1,2,4,8 offers
    const hist = generateActiveVariableOffers(u, k, rng, 80);
    const w = 1;
    const f = Math.floor(rng() * 30);
    const offset = Math.round((rng() - 0.5) * 60);
    const R = Math.max(15, u * w + f + ABSTAIN + offset);
    trainBatchAll.push({ hist, R, w, f, y: buyerBuys(u, R, w, f) });
  }

  for (let ep = 0; ep < 140; ep++) {
    for (let i = trainBatchAll.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = trainBatchAll[i];
      trainBatchAll[i] = trainBatchAll[j];
      trainBatchAll[j] = tmp;
    }
    const lr = 0.14 * (0.25 + 0.75 * (1 - ep / 140));
    for (let off = 0; off < trainBatchAll.length; off += 24) {
      const sl = trainBatchAll.slice(off, off + 24);
      modelUnreg.trainStep(sl, lr, rng);
      modelInv.trainStep(sl, lr, rng);
    }
  }

  // Evaluate transfer on 250 UNSEEN multi-weight (w in {2, 3, 4}) & UNSEEN high-stake queries!
  const evalTransfer = (mode) => {
    let hits = 0;
    let uErrSum = 0;
    const N = 250;
    for (let i = 0; i < N; i++) {
      const u = Math.floor(rng() * 201);
      const w = 2 + Math.floor(rng() * 3); // UNSEEN weights {2, 3, 4}!
      const f = Math.floor(rng() * 45);
      const delta = (rng() < 0.5 ? -1 : 1) * (6 + Math.floor(rng() * 35));
      const R = Math.max(20, u * w + f + ABSTAIN + delta);
      const truth = buyerBuys(u, R, w, f);

      let hist;
      if (mode === 'no_context_control') {
        hist = [];
      } else if (mode === 'shuffled_outcome_control') {
        hist = generateActiveVariableOffers(u, 8, rng, 80).map((h) => ({
          ...h,
          bought: rng() < 0.5,
        }));
      } else if (mode === 'fixed_prize_transfer') {
        hist = generateFixedPrizeOffers(u, 8, rng);
      } else if (
        mode === 'neural_unreg_distractor_shift' ||
        mode === 'neural_invariant_distractor_shift'
      ) {
        // 5x stronger out-of-distribution irrelevant price distractors!
        hist = generateActiveVariableOffers(u, 8, rng, 400);
      } else if (mode === 'neural_invariant_conv_reversal') {
        // First 4 offers under old convention u1, then abrupt reversal to u2 (8 offers)!
        const uOld = (u + 85) % 201;
        const histOld = generateActiveVariableOffers(uOld, 4, rng, 80);
        const histNew = generateActiveVariableOffers(u, 8, rng, 80);
        hist = [...histOld, ...histNew];
      } else {
        hist = generateActiveVariableOffers(u, 8, rng, 80);
      }

      if (mode === 'exact_bisection_ceiling') {
        const inf = inferInterval(hist);
        const pred = inf.mid * w + f < R - ABSTAIN;
        if (pred === truth) hits++;
        uErrSum += Math.abs(inf.mid - u);
      } else {
        const activeModel = mode === 'neural_unreg_distractor_shift' ? modelUnreg : modelInv;
        const out = activeModel.forward(hist, R, w, f);
        const pred = out.prob >= 0.5;
        if (pred === truth) hits++;
        uErrSum += Math.abs(out.uHat - u);
      }
    }
    return { acc: hits / N, unit_mae_cents: uErrSum / N };
  };

  for (const key of Object.keys(transferRuns)) {
    transferRuns[key].push(evalTransfer(key));
  }
}

const transferSummary = {};
for (const [k, arr] of Object.entries(transferRuns)) {
  transferSummary[k] = {
    unseen_transfer_acc: +mean(arr.map((r) => r.acc)).toFixed(4),
    inferred_unit_mae_cents: +mean(arr.map((r) => r.unit_mae_cents)).toFixed(2),
  };
}

const out = {
  experiment: 'exp_v8_3_variable_stake_unit_transfer_and_controls',
  seeds: SEEDS,
  offer_counts: OFFER_COUNTS,
  identifiability_curves: identCurves,
  neural_transfer_bridge: transferSummary,
};

const outPath = path.join(__dirname, 'exp_v8_3_variable_stake_unit_transfer_and_controls.json');
fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n', 'utf8');

console.log('=== EXP V8-3 PART A: UNIT IDENTIFIABILITY CURVES (OUT OF 201 RULES, 5 SEEDS) ===');
for (const [mode, curve] of Object.entries(identCurves)) {
  const row = OFFER_COUNTS.map((k) => `k=${k}:${curve[`offers_${k}`].unique_rules}/201`).join(' | ');
  console.log(`${mode.padEnd(32)} | ${row}`);
}
console.log('=== EXP V8-3 PART B: NEURAL TRANSFER BRIDGE (UNSEEN STAKES & w in {2,3,4}, 5 SEEDS) ===');
for (const [k, v] of Object.entries(transferSummary)) {
  console.log(
    `${k.padEnd(32)} | unseenTransferAcc=${v.unseen_transfer_acc.toFixed(3)} | unitMAE(c)=${v.inferred_unit_mae_cents.toFixed(2)}`
  );
}
console.log(`Saved -> ${outPath}`);
