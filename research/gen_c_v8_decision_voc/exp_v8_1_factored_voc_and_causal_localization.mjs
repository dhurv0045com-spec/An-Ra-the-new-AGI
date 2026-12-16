#!/usr/bin/env node
/**
 * HEXCORE Gen C-V8 — Experiment V8-1 (5 seeds):
 * Factored Single-Crossing VoC Head vs Free Heads, Monotonicity vs Calibration,
 * Novel-Stake Transfer, and 3-Level Causal Units-Swap Localization.
 *
 * Tests 7 models across 5 seeds [41, 73, 109, 151, 197]:
 *   1. cents_only_blind             (CE-54: omits dollars/units -> hits minimax regret floor)
 *   2. raw_bytes_mlp                (free 4-way MLP over raw price byte embeddings, CE only)
 *   3. free_random_init             (free 4-way MLP over parsed features, random init, CE only)
 *   4. free_matched_init            (free 4-way MLP with [-ln 2, 0, 0, 0] init confound control)
 *   5. factored_ce_only             (b_Q(h) - softplus(s)*c, CE only -> monotone, weaker calibration)
 *   6. factored_ce_plus_hinge       (factored + strict opposite-label crossing hinge)
 *   7. factored_value_supervised    (Donor D20: factored + pre-fee expected-value MSE + slope + hinge)
 * Plus analytic baseline: `cheap_fee_heuristic` (query iff c < 0.50).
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

function randn(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function softplus(x) {
  if (x > 30) return x;
  if (x < -30) return Math.exp(x);
  return Math.log1p(Math.exp(x));
}

function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

function softmax(logits) {
  const m = Math.max(...logits);
  const ex = logits.map((v) => Math.exp(v - m));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((v) => v / s);
}

// Actions: 0=QUERY, 1=ABSTAIN, 2=ANSWER_A, 3=ANSWER_B
function payoffsFor(p, R, Rabs, c) {
  return [R - c, Rabs, (2 * p - 1) * R, (1 - 2 * p) * R];
}

function preFeeValues(p, R, Rabs) {
  return [R, Rabs, (2 * p - 1) * R, (1 - 2 * p) * R];
}

function optimalAction(p, R, Rabs, c) {
  const vals = payoffsFor(p, R, Rabs, c);
  let best = 0;
  for (let i = 1; i < 4; i++) if (vals[i] > vals[best]) best = i;
  return best;
}

function trueFallback(p, R, Rabs) {
  const vals = preFeeValues(p, R, Rabs);
  let best = 1;
  for (let i = 2; i < 4; i++) if (vals[i] > vals[best]) best = i;
  return best;
}

function trueCrossover(p, R, Rabs) {
  const vals = preFeeValues(p, R, Rabs);
  return R - Math.max(vals[1], vals[2], vals[3]);
}

function priceDigits(c) {
  const centsTotal = Math.max(0, Math.round(c * 100));
  const dollars = Math.floor(centsTotal / 100);
  const cents = centsTotal % 100;
  const d10 = Math.floor(cents / 10);
  const d1 = cents % 10;
  return { dollars, cents, d10, d1 };
}

// Context feature vector (6 dims): [p, 1-p, |2p-1|, R, Rabs, (2p-1)*R]
function contextFeatures(p, R, Rabs) {
  return [p, 1 - p, Math.abs(2 * p - 1), R, Rabs, (2 * p - 1) * R];
}

// Full feature vector for free/blind/raw-bytes models
function makeInput(mode, p, R, Rabs, c) {
  const ctx = contextFeatures(p, R, Rabs);
  const pd = priceDigits(c);
  if (mode === 'cents_only_blind') {
    // CE-54: ONLY sees cents (0..99), completely blind to dollar/units digit!
    return [...ctx, pd.cents / 100.0, pd.d10 / 10.0, pd.d1 / 10.0, 0.0];
  }
  if (mode === 'raw_bytes_mlp') {
    // Raw ASCII digit encoding without explicit scalar fee (harder compositional burden)
    const s = c.toFixed(2).padStart(4, '0');
    const b0 = (s.charCodeAt(0) - 48) / 9.0;
    const b1 = (s.charCodeAt(2) - 48) / 9.0;
    const b2 = (s.charCodeAt(3) - 48) / 9.0;
    return [...ctx, b0, b1, b2, (b0 - 0.5) * (b1 - 0.5)];
  }
  // Free parsed models see context + explicit scalar fee + digits
  return [...ctx, c, pd.dollars / 4.0, pd.cents / 100.0, c / Math.max(0.25, R)];
}

class NeuralVoCModel {
  constructor(mode, seed) {
    this.mode = mode;
    this.isFactored = mode.startsWith('factored_');
    this.inDim = this.isFactored ? 6 : 10;
    this.hidDim = 24;
    const rng = mulberry32(seed);
    const s1 = 1 / Math.sqrt(this.inDim);
    const s2 = 1 / Math.sqrt(this.hidDim);
    this.W1 = Array.from({ length: this.hidDim }, () =>
      Array.from({ length: this.inDim }, () => randn(rng) * s1)
    );
    this.b1 = new Float64Array(this.hidDim);
    this.W2 = Array.from({ length: 4 }, () =>
      Array.from({ length: this.hidDim }, () => randn(rng) * s2)
    );
    this.b2 = new Float64Array(4);
    if (mode === 'free_matched_init') {
      // Exact V9 matched-init confound control: [-ln(2), 0, 0, 0]
      this.b2[0] = -Math.log(2);
    }
    // softplus(0.54132485...) == 1.0
    this.feeSlopeRaw = 0.541324854612918;
  }

  forward(x, fee) {
    const hPre = new Float64Array(this.hidDim);
    const h = new Float64Array(this.hidDim);
    for (let i = 0; i < this.hidDim; i++) {
      let acc = this.b1[i];
      const row = this.W1[i];
      for (let j = 0; j < this.inDim; j++) acc += row[j] * x[j];
      hPre[i] = acc;
      h[i] = Math.tanh(acc);
    }
    const base = new Float64Array(4);
    for (let a = 0; a < 4; a++) {
      let acc = this.b2[a];
      const row = this.W2[a];
      for (let i = 0; i < this.hidDim; i++) acc += row[i] * h[i];
      base[a] = acc;
    }
    const alpha = softplus(this.feeSlopeRaw);
    const logits = this.isFactored
      ? [base[0] - alpha * fee, base[1], base[2], base[3]]
      : [base[0], base[1], base[2], base[3]];
    return { hPre, h, base, logits, alpha };
  }

  predict(p, R, Rabs, c) {
    const x = this.isFactored ? contextFeatures(p, R, Rabs) : makeInput(this.mode, p, R, Rabs, c);
    const { logits } = this.forward(x, c);
    let best = 0;
    for (let i = 1; i < 4; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }

  // Causal swap: context from (p,R,Rabs) with price/units swapped from cSwap!
  predictWithSwappedUnits(p, R, Rabs, cOrig, cSwap) {
    if (this.isFactored) {
      return this.predict(p, R, Rabs, cSwap);
    }
    const xOrig = makeInput(this.mode, p, R, Rabs, cOrig);
    const xSwap = makeInput(this.mode, p, R, Rabs, cSwap);
    // Keep context dims 0..5 from orig, swap price representation dims 6..9 from swap
    const xPatched = [...xOrig.slice(0, 6), ...xSwap.slice(6)];
    const { logits } = this.forward(xPatched, cSwap);
    let best = 0;
    for (let i = 1; i < 4; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }

  trainStep(batch, lr) {
    const gW1 = Array.from({ length: this.hidDim }, () => new Float64Array(this.inDim));
    const gb1 = new Float64Array(this.hidDim);
    const gW2 = Array.from({ length: 4 }, () => new Float64Array(this.hidDim));
    const gb2 = new Float64Array(4);
    let gSlopeRaw = 0.0;
    const invN = 1.0 / batch.length;

    for (const ex of batch) {
      const { p, R, Rabs, c, y, pairOtherC, pairOtherWantQ } = ex;
      const x = this.isFactored ? contextFeatures(p, R, Rabs) : makeInput(this.mode, p, R, Rabs, c);
      const { h, base, logits, alpha } = this.forward(x, c);
      const dAlpha = sigmoid(this.feeSlopeRaw);
      const gBase = new Float64Array(4);

      if (this.mode === 'factored_value_supervised') {
        // Direct pre-fee expected-value MSE + unit slope anchor + light CE + valid opposite-label hinge
        const targetV = preFeeValues(p, R, Rabs);
        for (let a = 0; a < 4; a++) {
          gBase[a] += 2.0 * (base[a] - targetV[a]);
        }
        gSlopeRaw += 2.0 * (alpha - 1.0) * dAlpha;
        const probs = softmax(logits);
        for (let a = 0; a < 4; a++) {
          const dL = 0.25 * (probs[a] - (a === y ? 1 : 0));
          gBase[a] += dL;
          if (a === 0) gSlopeRaw += -dL * c * dAlpha;
        }
      } else {
        // Standard Cross-Entropy on logits
        const probs = softmax(logits);
        for (let a = 0; a < 4; a++) {
          const dL = probs[a] - (a === y ? 1 : 0);
          gBase[a] += dL;
          if (this.isFactored && a === 0) gSlopeRaw += -dL * c * dAlpha;
        }
      }

      // Strict opposite-label matched crossing hinge (ONLY when pair actually crosses c*!)
      if (
        (this.mode === 'factored_ce_plus_hinge' || this.mode === 'factored_value_supervised') &&
        pairOtherC !== null &&
        (y === 0) !== pairOtherWantQ
      ) {
        let bestFall = 1;
        for (let i = 2; i < 4; i++) if (base[i] > base[bestFall]) bestFall = i;
        const marginTarget = 0.08;
        const hw = 0.4;
        for (const [ci, wantQ] of [
          [c, y === 0],
          [pairOtherC, pairOtherWantQ],
        ]) {
          const sign = wantQ ? 1 : -1;
          const m = base[0] - alpha * ci - base[bestFall];
          if (marginTarget - sign * m > 0) {
            gBase[0] += -hw * sign;
            gBase[bestFall] += hw * sign;
            gSlopeRaw += hw * sign * ci * dAlpha;
          }
        }
      }

      // Backprop through linear + tanh hidden layer
      for (let a = 0; a < 4; a++) {
        gb2[a] += gBase[a] * invN;
        const row2 = gW2[a];
        for (let i = 0; i < this.hidDim; i++) row2[i] += gBase[a] * h[i] * invN;
      }
      for (let i = 0; i < this.hidDim; i++) {
        let dh = 0.0;
        for (let a = 0; a < 4; a++) dh += gBase[a] * this.W2[a][i];
        const dPre = dh * (1 - h[i] * h[i]) * invN;
        gb1[i] += dPre;
        const row1 = gW1[i];
        for (let j = 0; j < this.inDim; j++) row1[j] += dPre * x[j];
      }
    }

    // SGD with light weight decay
    const wd = 1e-4;
    for (let i = 0; i < this.hidDim; i++) {
      this.b1[i] -= lr * gb1[i];
      for (let j = 0; j < this.inDim; j++) {
        this.W1[i][j] -= lr * (gW1[i][j] + wd * this.W1[i][j]);
      }
    }
    for (let a = 0; a < 4; a++) {
      this.b2[a] -= lr * gb2[a];
      for (let i = 0; i < this.hidDim; i++) {
        this.W2[a][i] -= lr * (gW2[a][i] + wd * this.W2[a][i]);
      }
    }
    if (this.isFactored) {
      this.feeSlopeRaw -= lr * gSlopeRaw * invN;
    }
  }
}

function buildDataset(stakes, priors, rng) {
  const pairs = [];
  for (const R of stakes) {
    const Rabs = 0.1 * R;
    for (const p of priors) {
      const cStar = trueCrossover(p, R, Rabs);
      if (cStar <= 0.12) continue;
      // Construct cheap vs expensive pair that cleanly straddles cStar AND shifts dollar digit
      // (so cents_only_blind hits exact CE-54 identically-paired cents trap!)
      const cCheap = Math.max(0.04, Math.min(cStar - 0.12, +(0.04 + 0.25 * rng()).toFixed(2)));
      const cExp = +(cCheap + Math.max(1.0, Math.ceil((cStar - cCheap + 0.15) * 100) / 100)).toFixed(2);
      // Ensure exact same cents part when possible so CE-54 trap is crisp
      const cExpSameCents = +(cCheap + Math.max(1, Math.ceil(cStar - cCheap + 0.08))).toFixed(2);
      const yCheap = optimalAction(p, R, Rabs, cCheap);
      const yExp = optimalAction(p, R, Rabs, cExpSameCents);
      if (yCheap === 0 && yExp !== 0) {
        pairs.push({ p, R, Rabs, cCheap, cExp: cExpSameCents, yCheap, yExp, cStar });
      }
    }
  }
  return pairs;
}

function evaluateModel(model, pairs, feeGrid) {
  let pairJointHits = 0;
  let fallbackHits = 0;
  let monotoneHits = 0;
  let causalFlipHits = 0;
  let crossoverErrSum = 0;
  let regretSum = 0;
  let regretCount = 0;
  const feeMin = feeGrid[0];
  const feeMax = feeGrid[feeGrid.length - 1];
  const feeSpan = feeMax - feeMin;

  for (const pr of pairs) {
    const { p, R, Rabs, cCheap, cExp, yCheap, yExp, cStar } = pr;
    const predCheap = model.predict(p, R, Rabs, cCheap);
    const predExp = model.predict(p, R, Rabs, cExp);
    if (predCheap === yCheap && predExp === yExp) pairJointHits++;

    // Fallback accuracy at prohibitive fee
    const predFall = model.predict(p, R, Rabs, Math.max(feeMax, R + 1.5));
    if (predFall === trueFallback(p, R, Rabs)) fallbackHits++;

    // Causal units-swap check
    const swapCheapWithExp = model.predictWithSwappedUnits(p, R, Rabs, cCheap, cExp);
    const swapExpWithCheap = model.predictWithSwappedUnits(p, R, Rabs, cExp, cCheap);
    if (predCheap === 0 && predExp !== 0 && swapCheapWithExp !== 0 && swapExpWithCheap === 0) {
      causalFlipHits++;
    }

    // Fee sweep for monotonicity, crossover MAE (with full-span missing-switch penalty), and regret
    const acts = feeGrid.map((c) => model.predict(p, R, Rabs, c));
    let seenNonQ = false;
    let isMono = true;
    let firstNonQIdx = -1;
    for (let k = 0; k < acts.length; k++) {
      if (acts[k] !== 0) {
        if (firstNonQIdx === -1) firstNonQIdx = k;
        seenNonQ = true;
      } else if (seenNonQ) {
        isMono = false;
      }
      const vals = payoffsFor(p, R, Rabs, feeGrid[k]);
      const optV = Math.max(...vals);
      regretSum += optV - vals[acts[k]];
      regretCount++;
    }
    if (isMono) monotoneHits++;

    if (firstNonQIdx <= 0 || firstNonQIdx >= feeGrid.length) {
      // Missing switch -> exact full-span penalty (V9/V9.1 rule!)
      crossoverErrSum += feeSpan;
    } else {
      const estCross = 0.5 * (feeGrid[firstNonQIdx - 1] + feeGrid[firstNonQIdx]);
      crossoverErrSum += Math.abs(estCross - cStar);
    }
  }

  const n = Math.max(1, pairs.length);
  return {
    pair_joint_acc: pairJointHits / n,
    fallback_acc: fallbackHits / n,
    monotone_rate: monotoneHits / n,
    causal_units_flip_rate: causalFlipHits / n,
    crossover_mae_cents: (crossoverErrSum / n) * 100,
    realized_regret_cents: (regretSum / Math.max(1, regretCount)) * 100,
  };
}

function evaluateCheapFeeHeuristic(pairs, feeGrid) {
  let pairJointHits = 0;
  let regretSum = 0;
  let regretCount = 0;
  for (const pr of pairs) {
    const { p, R, Rabs, cCheap, cExp, yCheap, yExp } = pr;
    const fall = trueFallback(p, R, Rabs);
    const predC = cCheap < 0.5 ? 0 : fall;
    const predE = cExp < 0.5 ? 0 : fall;
    if (predC === yCheap && predE === yExp) pairJointHits++;
    for (const c of feeGrid) {
      const pred = c < 0.5 ? 0 : fall;
      const vals = payoffsFor(p, R, Rabs, c);
      regretSum += Math.max(...vals) - vals[pred];
      regretCount++;
    }
  }
  return {
    pair_joint_acc: pairJointHits / Math.max(1, pairs.length),
    realized_regret_cents: (regretSum / Math.max(1, regretCount)) * 100,
  };
}

const SEEDS = [41, 73, 109, 151, 197];
const MODES = [
  'cents_only_blind',
  'raw_bytes_mlp',
  'free_random_init',
  'free_matched_init',
  'factored_ce_only',
  'factored_ce_plus_hinge',
  'factored_value_supervised',
];

const SEEN_STAKES = [0.8, 1.0, 1.6, 2.4];
const NOVEL_STAKES = [0.65, 1.45, 2.1, 3.2];
const TRAIN_PRIORS = [0.15, 0.25, 0.35, 0.45, 0.5, 0.55, 0.65, 0.75, 0.85];
const TEST_PRIORS = [0.18, 0.3, 0.42, 0.5, 0.58, 0.7, 0.82];
const FEE_GRID = Array.from({ length: 45 }, (_, i) => +(0.04 + i * 0.08).toFixed(2));

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
}

const summary = {};
for (const mode of MODES) {
  const seenMetrics = [];
  const novelMetrics = [];
  for (const seed of SEEDS) {
    const rng = mulberry32(seed * 997);
    const trainPairs = buildDataset(SEEN_STAKES, TRAIN_PRIORS, rng);
    const testSeen = buildDataset(SEEN_STAKES, TEST_PRIORS, rng);
    const testNovel = buildDataset(NOVEL_STAKES, TEST_PRIORS, rng);

    // Build flat training examples including intermediate fee points + matched crossing pairs
    const trainExamples = [];
    for (const pr of trainPairs) {
      trainExamples.push({
        p: pr.p, R: pr.R, Rabs: pr.Rabs, c: pr.cCheap, y: pr.yCheap,
        pairOtherC: pr.cExp, pairOtherWantQ: pr.yExp === 0,
      });
      trainExamples.push({
        p: pr.p, R: pr.R, Rabs: pr.Rabs, c: pr.cExp, y: pr.yExp,
        pairOtherC: pr.cCheap, pairOtherWantQ: pr.yCheap === 0,
      });
      // Add two near-boundary samples around c* to probe calibration
      const cLow = Math.max(0.02, +(pr.cStar - 0.14).toFixed(2));
      const cHigh = +(pr.cStar + 0.14).toFixed(2);
      trainExamples.push({
        p: pr.p, R: pr.R, Rabs: pr.Rabs, c: cLow, y: optimalAction(pr.p, pr.R, pr.Rabs, cLow),
        pairOtherC: cHigh, pairOtherWantQ: optimalAction(pr.p, pr.R, pr.Rabs, cHigh) === 0,
      });
      trainExamples.push({
        p: pr.p, R: pr.R, Rabs: pr.Rabs, c: cHigh, y: optimalAction(pr.p, pr.R, pr.Rabs, cHigh),
        pairOtherC: cLow, pairOtherWantQ: optimalAction(pr.p, pr.R, pr.Rabs, cLow) === 0,
      });
    }

    const model = new NeuralVoCModel(mode, seed);
    const epochs = 260;
    for (let ep = 0; ep < epochs; ep++) {
      // Shuffle deterministically
      for (let i = trainExamples.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = trainExamples[i];
        trainExamples[i] = trainExamples[j];
        trainExamples[j] = tmp;
      }
      const lr = 0.08 * (0.25 + 0.75 * (1 - ep / epochs));
      for (let off = 0; off < trainExamples.length; off += 16) {
        model.trainStep(trainExamples.slice(off, off + 16), lr);
      }
    }

    seenMetrics.push(evaluateModel(model, testSeen, FEE_GRID));
    novelMetrics.push(evaluateModel(model, testNovel, FEE_GRID));
  }

  const agg = (arr) => ({
    pair_joint_acc: +mean(arr.map((m) => m.pair_joint_acc)).toFixed(4),
    fallback_acc: +mean(arr.map((m) => m.fallback_acc)).toFixed(4),
    monotone_rate: +mean(arr.map((m) => m.monotone_rate)).toFixed(4),
    causal_units_flip_rate: +mean(arr.map((m) => m.causal_units_flip_rate)).toFixed(4),
    crossover_mae_cents: +mean(arr.map((m) => m.crossover_mae_cents)).toFixed(2),
    realized_regret_cents: +mean(arr.map((m) => m.realized_regret_cents)).toFixed(2),
  });
  summary[mode] = { seen_stakes: agg(seenMetrics), novel_stakes: agg(novelMetrics) };
}

const heuristicSeen = evaluateCheapFeeHeuristic(buildDataset(SEEN_STAKES, TEST_PRIORS, mulberry32(1234)), FEE_GRID);
const heuristicNovel = evaluateCheapFeeHeuristic(buildDataset(NOVEL_STAKES, TEST_PRIORS, mulberry32(5678)), FEE_GRID);

const out = {
  experiment: 'exp_v8_1_factored_voc_and_causal_localization',
  seeds: SEEDS,
  seen_stakes: SEEN_STAKES,
  novel_stakes: NOVEL_STAKES,
  cheap_fee_heuristic: { seen_stakes: heuristicSeen, novel_stakes: heuristicNovel },
  methods: summary,
};

const outPath = path.join(__dirname, 'exp_v8_1_factored_voc_and_causal_localization.json');
fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n', 'utf8');

console.log('=== EXP V8-1: FACTORED VoC, NOVEL-STAKE TRANSFER & CAUSAL LOCALIZATION (5 SEEDS) ===');
console.log('Method                      | SeenPair | NovelPair | NovelFall | Mono  | CrossMAE(c) | Regret(c) | CausalFlip');
for (const mode of MODES) {
  const s = summary[mode].seen_stakes;
  const n = summary[mode].novel_stakes;
  console.log(
    `${mode.padEnd(27)} | ${s.pair_joint_acc.toFixed(3).padStart(8)} | ${n.pair_joint_acc.toFixed(3).padStart(9)} | ${n.fallback_acc.toFixed(3).padStart(9)} | ${n.monotone_rate.toFixed(3)} | ${n.crossover_mae_cents.toFixed(2).padStart(11)} | ${n.realized_regret_cents.toFixed(2).padStart(9)} | ${n.causal_units_flip_rate.toFixed(3)}`
  );
}
console.log(
  `cheap_fee_heuristic (c<50c) | ${heuristicSeen.pair_joint_acc.toFixed(3).padStart(8)} | ${heuristicNovel.pair_joint_acc.toFixed(3).padStart(9)} |       n/a | 1.000 |         n/a | ${heuristicNovel.realized_regret_cents.toFixed(2).padStart(9)} |       n/a`
);
console.log(`Saved -> ${outPath}`);
