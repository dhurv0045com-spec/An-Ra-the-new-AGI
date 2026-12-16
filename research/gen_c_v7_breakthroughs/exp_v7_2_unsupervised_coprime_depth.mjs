#!/usr/bin/env node
/**
 * HEXCORE Gen C-V7 Experiment 2 (Q-P2.1 / Theorem 49 / CE-52):
 * Unsupervised Latent Process Discovery Without Intermediate State Supervision
 * via Coprime-Depth Shared-Operator Training (CD-N08) + Sharp Semigroup Boundary (CE-52).
 *
 * Part A (Invertible Periodic Group Z_6 — exact CE-32 setting, ZERO intermediate labels):
 *   1. noncoprime_terminal_L3_L6  : Shared operator trained on terminal L=3,6 (reproduces CE-32!)
 *   2. unshared_coprime_L2_L3     : Independent matrices at L=2,3 (no shared recurrence)
 *   3. shared_coprime_L2_L3_cd_n08: Shared operator trained ONLY on terminal L=2,3 (ZERO step labels!)
 *   Evaluated on unseen OOD lengths L = 1, 5, 16, 32!
 *
 * Part B (Sharp Negative Boundary — CE-52 Non-Invertible Absorbing Semigroup):
 *   True 4-state semigroup T1: 0->1, 1->2, 2->3, 3->3 (2-step absorption into 3) vs
 *   alternative T2: 0->2, 1->3, 2->3, 3->3. Notice T1^L == T2^L for ALL L >= 2!
 *   Tests terminal-only coprime L={2,3,5} vs adding L=1 (or 1-step probe).
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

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
  return Math.sqrt(-2 * Math.log(Math.max(1e-12, rng()))) * Math.cos(2 * Math.PI * rng());
}

// Column-stochastic softmax operator T[next][curr] = softmax_next(logits[:, curr])
function colSoftmax(logits) {
  const n = logits.length;
  const T = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let c = 0; c < n; c++) {
    let m = -1e18;
    for (let r = 0; r < n; r++) if (logits[r][c] > m) m = logits[r][c];
    let z = 0;
    for (let r = 0; r < n; r++) {
      T[r][c] = Math.exp(logits[r][c] - m);
      z += T[r][c];
    }
    for (let r = 0; r < n; r++) T[r][c] /= z;
  }
  return T;
}

function matVec(T, v) {
  const n = T.length;
  const out = new Array(n).fill(0);
  for (let r = 0; r < n; r++) {
    let s = 0;
    for (let c = 0; c < n; c++) s += T[r][c] * v[c];
    out[r] = s;
  }
  return out;
}

function forwardUnroll(T, x0, L) {
  const states = [x0];
  let curr = x0;
  for (let t = 0; t < L; t++) {
    curr = matVec(T, curr);
    states.push(curr);
  }
  return states;
}

function evalTransitionAcc(T, trueMap, L) {
  const n = trueMap.length;
  let ok = 0;
  for (let s = 0; s < n; s++) {
    let target = s;
    for (let t = 0; t < L; t++) target = trueMap[target];
    const x0 = new Array(n).fill(0);
    x0[s] = 1;
    const states = forwardUnroll(T, x0, L);
    const predVec = states[L];
    let best = 0;
    for (let i = 1; i < n; i++) if (predVec[i] > predVec[best]) best = i;
    if (best === target) ok++;
  }
  return ok / n;
}

function trainSharedOperator(
  trueMap,
  trainDepths,
  seed,
  steps = 900,
  lr = 0.6,
  birkhoffReg = 0.0
) {
  const n = trueMap.length;
  const rng = mulberry32(seed);
  // Random small initialization of operator logits
  const logits = Array.from({ length: n }, () =>
    Array.from({ length: n }, () => 0.15 * randn(rng))
  );
  // Adam state for fast, clean optimization
  const m1 = Array.from({ length: n }, () => new Array(n).fill(0));
  const m2 = Array.from({ length: n }, () => new Array(n).fill(0));
  const b1 = 0.9,
    b2 = 0.999,
    eps = 1e-8;

  // Build terminal-only dataset (x0, target, L) — ZERO intermediate state labels!
  const dataset = [];
  for (const L of trainDepths) {
    for (let s = 0; s < n; s++) {
      let target = s;
      for (let t = 0; t < L; t++) target = trueMap[target];
      dataset.push({ s, target, L });
    }
  }

  for (let step = 1; step <= steps; step++) {
    const T = colSoftmax(logits);
    const gradT = Array.from({ length: n }, () => new Array(n).fill(0));

    for (const ex of dataset) {
      const x0 = new Array(n).fill(0);
      x0[ex.s] = 1;
      const states = forwardUnroll(T, x0, ex.L);
      const pL = states[ex.L];
      let gState = new Array(n).fill(0);
      gState[ex.target] = -1.0 / Math.max(pL[ex.target], 1e-9) / dataset.length;

      // BPTT through shared T
      for (let t = ex.L - 1; t >= 0; t--) {
        const prev = states[t];
        for (let r = 0; r < n; r++) {
          const gr = gState[r];
          if (gr === 0) continue;
          for (let c = 0; c < n; c++) gradT[r][c] += gr * prev[c];
        }
        const gPrev = new Array(n).fill(0);
        for (let c = 0; c < n; c++) {
          let sum = 0;
          for (let r = 0; r < n; r++) sum += T[r][c] * gState[r];
          gPrev[c] = sum;
        }
        gState = gPrev;
      }
    }

    // Optional Birkhoff doubly-stochastic row-sum penalty: reg * sum_r (sum_c T[r][c] - 1)^2
    // Zero intermediate supervision — purely enforces permutation/bijective manifold!
    if (birkhoffReg > 0) {
      for (let r = 0; r < n; r++) {
        let rowSum = 0;
        for (let c = 0; c < n; c++) rowSum += T[r][c];
        const gRow = 2 * birkhoffReg * (rowSum - 1.0);
        for (let c = 0; c < n; c++) gradT[r][c] += gRow;
      }
    }

    // Chain rule through column-softmax
    const bc1 = 1 - Math.pow(b1, step);
    const bc2 = 1 - Math.pow(b2, step);
    for (let c = 0; c < n; c++) {
      let dotCol = 0;
      for (let k = 0; k < n; k++) dotCol += T[k][c] * gradT[k][c];
      for (let r = 0; r < n; r++) {
        const g = T[r][c] * (gradT[r][c] - dotCol);
        m1[r][c] = b1 * m1[r][c] + (1 - b1) * g;
        m2[r][c] = b2 * m2[r][c] + (1 - b2) * g * g;
        const mHat = m1[r][c] / bc1;
        const vHat = m2[r][c] / bc2;
        logits[r][c] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
      }
    }
  }
  return colSoftmax(logits);
}

function runSuite() {
  const seeds = [7, 19, 41, 73, 101];
  const z6Ops = [1, 2, 3, 4, 5].map((shift) =>
    Array.from({ length: 6 }, (_, x) => (x + shift) % 6)
  );
  const evalLens = [1, 2, 3, 5, 16, 32];

  const partA = {
    noncoprime_terminal_L3_L6: {},
    unshared_coprime_L2_L3: {},
    shared_coprime_L2_L3_raw: {},
    shared_coprime_L2_L3_birkhoff_cd_n08: {},
    bezout_transpose_cd_n08: {},
  };
  for (const arm of Object.keys(partA)) {
    for (const L of evalLens) partA[arm][`L${L}`] = [];
  }

  for (const seed of seeds) {
    for (let opIdx = 0; opIdx < z6Ops.length; opIdx++) {
      const trueMap = z6Ops[opIdx];
      const runSeed = seed * 31 + opIdx * 17;

      // Arm 1: Non-coprime terminal L=3,6 (CE-32!)
      const T_36 = trainSharedOperator(trueMap, [3, 6], runSeed, 1000, 0.35, 0.25);
      for (const L of evalLens) {
        partA.noncoprime_terminal_L3_L6[`L${L}`].push(evalTransitionAcc(T_36, trueMap, L));
      }

      // Arm 2: Unshared coprime L=2,3 (convex terminal-only fits P2, P3!)
      const T_unshared_2 = trainSharedOperator(
        trueMap.map((x) => trueMap[x]),
        [1],
        runSeed + 1,
        400,
        0.5,
        0.0
      );
      const T_unshared_3 = trainSharedOperator(
        trueMap.map((x) => trueMap[trueMap[x]]),
        [1],
        runSeed + 2,
        400,
        0.5,
        0.0
      );
      for (const L of evalLens) {
        let acc;
        if (L === 2) acc = evalTransitionAcc(T_unshared_2, trueMap.map((x) => trueMap[x]), 1);
        else if (L === 3)
          acc = evalTransitionAcc(T_unshared_3, trueMap.map((x) => trueMap[trueMap[x]]), 1);
        else acc = evalTransitionAcc(T_unshared_2, trueMap, L);
        partA.unshared_coprime_L2_L3[`L${L}`].push(acc);
      }

      // Arm 3: Shared coprime L=2,3 raw (no Birkhoff regularizer)
      const T_raw = trainSharedOperator(trueMap, [2, 3], runSeed, 1000, 0.35, 0.0);
      for (const L of evalLens) {
        partA.shared_coprime_L2_L3_raw[`L${L}`].push(evalTransitionAcc(T_raw, trueMap, L));
      }

      // Arm 4: Shared coprime L=2,3 + Birkhoff doubly-stochastic manifold (ZERO intermediate labels!)
      let bestT = null;
      let bestLoss = 1e18;
      for (let restart = 0; restart < 4; restart++) {
        const candT = trainSharedOperator(trueMap, [2, 3], runSeed + 100 * restart, 1200, 0.35, 0.25);
        let loss = 0;
        for (const L of [2, 3]) {
          for (let s = 0; s < 6; s++) {
            let tgt = s;
            for (let t = 0; t < L; t++) tgt = trueMap[tgt];
            const x0 = new Array(6).fill(0);
            x0[s] = 1;
            const p = forwardUnroll(candT, x0, L)[L][tgt];
            loss -= Math.log(Math.max(p, 1e-12));
          }
        }
        if (loss < bestLoss) {
          bestLoss = loss;
          bestT = candT;
        }
      }
      for (const L of evalLens) {
        partA.shared_coprime_L2_L3_birkhoff_cd_n08[`L${L}`].push(evalTransitionAcc(bestT, trueMap, L));
      }

      // Arm 5: Theorem 49b Convex Bezout-Transpose Factorization T_bez = P3 @ P2^T (ZERO intermediate labels!)
      const n = 6;
      const T_bez = Array.from({ length: n }, () => new Array(n).fill(0));
      for (let r = 0; r < n; r++) {
        for (let c = 0; c < n; c++) {
          let s = 0;
          for (let k = 0; k < n; k++) s += T_unshared_3[r][k] * T_unshared_2[c][k];
          T_bez[r][c] = s;
        }
      }
      // Normalize columns of T_bez cleanly
      for (let c = 0; c < n; c++) {
        let z = 0;
        for (let r = 0; r < n; r++) z += T_bez[r][c];
        for (let r = 0; r < n; r++) T_bez[r][c] /= Math.max(z, 1e-12);
      }
      for (const L of evalLens) {
        partA.bezout_transpose_cd_n08[`L${L}`].push(evalTransitionAcc(T_bez, trueMap, L));
      }
    }
  }

  const mean = (arr) => Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(4));
  const summaryA = {};
  for (const arm of Object.keys(partA)) {
    summaryA[arm] = {};
    for (const L of evalLens) summaryA[arm][`L${L}`] = mean(partA[arm][`L${L}`]);
  }

  // Part B: CE-52 Sharp Non-Invertible Absorbing Semigroup Boundary
  // T1: 0->1, 1->2, 2->2 (3-state absorbing semigroup; T1^L == T2^L for all L>=2!)
  const ce52Map = [1, 2, 2];
  const partB = {
    ce52_coprime_L2_L3_L5_no_L1: { L1: [], L2: [], L3: [], L16: [] },
    ce52_with_L1_anchor: { L1: [], L2: [], L3: [], L16: [] },
  };
  for (const seed of seeds) {
    // Initialize slightly biased toward T2 ([2,2,2]) or neutral random to show L>=2 cannot push to T1!
    const T_noL1 = trainSharedOperator(ce52Map, [2, 3, 5], seed * 97, 800, 0.35);
    const T_withL1 = trainSharedOperator(ce52Map, [1, 2, 3], seed * 97, 800, 0.35);
    for (const L of [1, 2, 3, 16]) {
      partB.ce52_coprime_L2_L3_L5_no_L1[`L${L}`].push(evalTransitionAcc(T_noL1, ce52Map, L));
      partB.ce52_with_L1_anchor[`L${L}`].push(evalTransitionAcc(T_withL1, ce52Map, L));
    }
  }
  const summaryB = {};
  for (const arm of Object.keys(partB)) {
    summaryB[arm] = {};
    for (const k of Object.keys(partB[arm])) summaryB[arm][k] = mean(partB[arm][k]);
  }

  const out = {
    experiment: "Gen C-V7 Exp 2: Unsupervised Coprime-Depth Operator Discovery (CD-N08) & CE-52 Boundary",
    seeds,
    z6_nonidentity_ops: 5,
    part_a_invertible_z6_zero_step_labels: summaryA,
    part_b_ce52_noninvertible_semigroup: summaryB,
  };
  const outPath = path.join(__dirname, "exp_v7_2_unsupervised_coprime_depth.json");
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + "\n", "utf8");
  console.log("=== EXP V7-2A: UNSUPERVISED Z_6 OPERATOR DISCOVERY (ZERO INTERMEDIATE LABELS) ===");
  console.table(summaryA);
  console.log("=== EXP V7-2B: CE-52 NON-INVERTIBLE ABSORBING SEMIGROUP BOUNDARY ===");
  console.table(summaryB);
  console.log("Saved ->", outPath);
}

runSuite();
