#!/usr/bin/env node
/**
 * HEXCORE Gen C-V9 — Experiment 1: Group-Catalyzed Semigroup Recovery (Theorem 55 & CE-58)
 *
 * Tests whether non-invertible absorbing/merge transformation semigroups (which suffer
 * exact CE-52 non-identifiability under monogenic L>=2 words alone) become 100% uniquely
 * recoverable from ZERO L=1 and ZERO step labels when observed alongside an invertible
 * permutation catalyst G at coprime depths (e.g., G^2, G^3, and G*T).
 *
 * Also verifies:
 *  1) Exact CE-52 monogenic collision (0% unique L=1 recovery on colliding pairs).
 *  2) Exact CE-58 purely-singular collision (when both generators are singular with
 *     shared image, even ALL L>=2 words fail to identify L=1; barrier detector flags 100%).
 *  3) Gradient-descent baseline on L>=2 without catalyst (gets trapped in CE-52 fiber).
 *  4) Group-Catalyzed Bezout-Left-Cancellation (Donor D22a) across:
 *     - Exact observations (sigma = 0.0) on coprime pairs (2,3), (3,4), (3,5)
 *     - Noisy observations (sigma = 0.05, 0.15) with SVD orthogonal projection + snapping.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SEEDS = [41, 73, 109, 151, 197];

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

// Column-stochastic / deterministic state transition matrix M[next][curr]
function makeTransformMatrix(d, mapping) {
  const M = Array.from({ length: d }, () => new Array(d).fill(0));
  for (let j = 0; j < d; j++) {
    M[mapping[j]][j] = 1;
  }
  return M;
}

function matMul(A, B) {
  const n = A.length;
  const C = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < n; k++) {
      const aik = A[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < n; j++) {
        C[i][j] += aik * B[k][j];
      }
    }
  }
  return C;
}

function matPow(A, p) {
  const n = A.length;
  let R = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
  );
  let B = A.map((row) => row.slice());
  let exp = p;
  while (exp > 0) {
    if (exp & 1) R = matMul(R, B);
    B = matMul(B, B);
    exp >>= 1;
  }
  return R;
}

function matTranspose(A) {
  const n = A.length;
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => A[j][i])
  );
}

function matInv(A) {
  const n = A.length;
  const aug = A.map((row, i) => [
    ...row.map((v) => v),
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(aug[r][col]) > Math.abs(aug[pivot][col])) pivot = r;
    }
    if (Math.abs(aug[pivot][col]) < 1e-10) {
      throw new Error("Singular matrix in matInv");
    }
    if (pivot !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivot];
      aug[pivot] = tmp;
    }
    const pv = aug[col][col];
    for (let j = 0; j < 2 * n; j++) aug[col][j] /= pv;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = aug[r][col];
      if (f === 0) continue;
      for (let j = 0; j < 2 * n; j++) aug[r][j] -= f * aug[col][j];
    }
  }
  return aug.map((row) => row.slice(n));
}

function frobNormDiff(A, B) {
  let s = 0;
  for (let i = 0; i < A.length; i++) {
    for (let j = 0; j < A[0].length; j++) {
      const d = A[i][j] - B[i][j];
      s += d * d;
    }
  }
  return Math.sqrt(s);
}

function matrixRank(A, tol = 1e-7) {
  const m = A.length;
  const n = A[0].length;
  const M = A.map((row) => row.slice());
  let rank = 0;
  for (let col = 0; col < n && rank < m; col++) {
    let pivot = rank;
    for (let r = rank + 1; r < m; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) <= tol) continue;
    const tmp = M[rank];
    M[rank] = M[pivot];
    M[pivot] = tmp;
    const pv = M[rank][col];
    for (let j = col; j < n; j++) M[rank][j] /= pv;
    for (let r = 0; r < m; r++) {
      if (r === rank) continue;
      const f = M[r][col];
      for (let j = col; j < n; j++) M[r][j] -= f * M[rank][j];
    }
    rank++;
  }
  return rank;
}

function snapColumnOneHot(M) {
  const n = M.length;
  const out = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let j = 0; j < n; j++) {
    let bestI = 0;
    let bestV = -Infinity;
    for (let i = 0; i < n; i++) {
      if (M[i][j] > bestV) {
        bestV = M[i][j];
        bestI = i;
      }
    }
    out[bestI][j] = 1;
  }
  return out;
}

function snapPermutationGreedy(M) {
  // Exact Hungarian-free greedy/optimal assignment for small n<=6 by checking best column assignment
  // For n <= 6, n! <= 720, so exact maximum-trace permutation projection is instantaneous and exact!
  const n = M.length;
  const used = new Array(n).fill(false);
  let bestScore = -Infinity;
  let bestPerm = null;
  const cur = new Array(n);

  function dfs(col, score) {
    if (col === n) {
      if (score > bestScore) {
        bestScore = score;
        bestPerm = cur.slice();
      }
      return;
    }
    for (let r = 0; r < n; r++) {
      if (!used[r]) {
        used[r] = true;
        cur[col] = r;
        dfs(col + 1, score + M[r][col]);
        used[r] = false;
      }
    }
  }
  dfs(0, 0);
  return makeTransformMatrix(n, bestPerm);
}

function extendedGcd(a, b) {
  if (b === 0) return [a, 1, 0];
  const [g, x1, y1] = extendedGcd(b, a % b);
  return [g, y1, x1 - Math.floor(a / b) * y1];
}

function matPowSigned(A, exp) {
  if (exp >= 0) return matPow(A, exp);
  return matPow(matInv(A), -exp);
}

function addNoise(M, sigma, rng) {
  if (sigma <= 0) return M.map((row) => row.slice());
  return M.map((row) => row.map((v) => v + sigma * randn(rng)));
}

function exactEqual(A, B) {
  for (let i = 0; i < A.length; i++) {
    for (let j = 0; j < A[0].length; j++) {
      if (Math.round(A[i][j]) !== Math.round(B[i][j])) return false;
    }
  }
  return true;
}

function columnAccuracy(A, B) {
  let ok = 0;
  for (let j = 0; j < A[0].length; j++) {
    let match = true;
    for (let i = 0; i < A.length; i++) {
      if (Math.round(A[i][j]) !== Math.round(B[i][j])) {
        match = false;
        break;
      }
    }
    if (match) ok++;
  }
  return ok / A[0].length;
}

// Generate a CE-52-type non-invertible absorbing/merge semigroup pair (T1, T2)
// that has T1 != T2 yet T1^k === T2^k for ALL k >= 2!
function sampleCE52Pair(d, rng) {
  // Absorbing state 0; state 1 maps to 0; remaining states either map to 0 or 1.
  // Specifically: T1(0)=0, T1(1)=0; for s>=2, T1(s)=0, T2(s)=1 (at least two states differ,
  // and some other states map randomly to 0 or 1 in both).
  // Wait: if every state maps to {0, 1} and both 0->0 and 1->0, then T^2 maps EVERY state to 0!
  // So ANY two maps whose image is in {0, 1} with 0->0, 1->0 satisfy T1^k = T2^k for ALL k>=2!
  const map1 = new Array(d).fill(0);
  const map2 = new Array(d).fill(0);
  // Also allow richer rank-2 absorbing trees for d=6: image {0, 1, 2} where 0->0, 1->0, 2->0
  const sinkParentCount = d >= 6 ? 2 : 1;
  for (let s = 1 + sinkParentCount; s < d; s++) {
    const t1 = Math.floor(rng() * (1 + sinkParentCount));
    let t2 = Math.floor(rng() * (1 + sinkParentCount));
    if (s === d - 1 && map1.every((v, idx) => v === map2[idx])) {
      t2 = (t1 + 1) % (1 + sinkParentCount);
    }
    map1[s] = t1;
    map2[s] = t2;
  }
  // Ensure T1 != T2
  if (map1.every((v, i) => v === map2[i])) {
    map2[d - 1] = (map1[d - 1] + 1) % (1 + sinkParentCount);
  }
  return [makeTransformMatrix(d, map1), makeTransformMatrix(d, map2)];
}

// Generate a random invertible permutation catalyst G on d states
function sampleCatalyst(d, rng) {
  const perm = Array.from({ length: d }, (_, i) => i);
  for (let i = d - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [perm[i], perm[j]] = [perm[j], perm[i]];
  }
  return makeTransformMatrix(d, perm);
}

// Generate a CE-58 purely singular pair: {A1, B} and {A2, B} where ALL generators are singular
// with identical image {0, ..., sinkParentCount}, and every state in that image maps to 0
// under BOTH A and B! Then ANY word of length L>=2 over {A, B} collapses every state to 0,
// so ALL L>=2 words fail to distinguish A1 vs A2.
function sampleCE58PurelySingular(d, rng) {
  const [A1, A2] = sampleCE52Pair(d, rng);
  const sinkParentCount = d >= 6 ? 2 : 1;
  const mapB = new Array(d).fill(0);
  for (let s = 1 + sinkParentCount; s < d; s++) {
    mapB[s] = Math.floor(rng() * (1 + sinkParentCount));
  }
  const B = makeTransformMatrix(d, mapB);
  return { A1, A2, B };
}

function detectPurelySingularBarrier(observedLength2Words) {
  const d = observedLength2Words[0].length;
  const maxRank = Math.max(...observedLength2Words.map((W) => matrixRank(W)));
  return maxRank < d;
}

// Donor D22a: Group-Catalyzed Bezout-Left-Cancellation Recovery
function groupCatalyzedRecover(M_a, M_b, W_gt, a, b, denoise = false) {
  const [g, u, v] = extendedGcd(a, b);
  if (g !== 1) throw new Error(`Expected coprime depths, got (${a}, ${b})`);

  let Ga = M_a;
  let Gb = M_b;
  if (denoise) {
    // Since G is a permutation group element, G^a and G^b are also permutations!
    // Projecting noisy observed powers onto the permutation polytope (exact assignment)
    // eliminates observation noise before Bezout inversion!
    Ga = snapPermutationGreedy(M_a);
    Gb = snapPermutationGreedy(M_b);
  }
  const G_hat_raw = matMul(matPowSigned(Ga, u), matPowSigned(Gb, v));
  const G_hat = denoise ? snapPermutationGreedy(G_hat_raw) : G_hat_raw;
  const G_inv = matTranspose(G_hat); // Orthogonal permutation inverse is exact transpose
  const T_hat_raw = matMul(G_inv, W_gt);
  const T_hat = snapColumnOneHot(T_hat_raw);
  return { G_hat, T_hat, T_hat_raw };
}

// Baseline: Gradient Descent on L in {2, 3, 4} words of T alone (no catalyst)
// Softmax column-stochastic parameterization T_hat(W) trained with finite-diff / analytic GD
function trainGDMonogenicNoCatalyst(T_true, rng, steps = 250, lr = 0.25) {
  const d = T_true.length;
  const targets = [2, 3, 4].map((p) => matPow(T_true, p));
  const W = Array.from({ length: d }, () =>
    Array.from({ length: d }, () => 0.3 * randn(rng))
  );

  function softmaxCols(L) {
    const P = Array.from({ length: d }, () => new Array(d).fill(0));
    for (let j = 0; j < d; j++) {
      let mx = -Infinity;
      for (let i = 0; i < d; i++) if (L[i][j] > mx) mx = L[i][j];
      let s = 0;
      for (let i = 0; i < d; i++) {
        P[i][j] = Math.exp(L[i][j] - mx);
        s += P[i][j];
      }
      for (let i = 0; i < d; i++) P[i][j] /= s;
    }
    return P;
  }

  function lossFn(L) {
    const P = softmaxCols(L);
    let loss = 0;
    let Pk = P;
    for (let k = 2; k <= 4; k++) {
      Pk = matMul(Pk, P);
      const tgt = targets[k - 2];
      for (let i = 0; i < d; i++) {
        for (let j = 0; j < d; j++) {
          const diff = Pk[i][j] - tgt[i][j];
          loss += diff * diff;
        }
      }
    }
    return loss;
  }

  const eps = 1e-4;
  for (let step = 0; step < steps; step++) {
    const base = lossFn(W);
    if (base < 1e-8) break;
    const grad = Array.from({ length: d }, () => new Array(d).fill(0));
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < d; j++) {
        W[i][j] += eps;
        const lp = lossFn(W);
        W[i][j] -= eps;
        grad[i][j] = (lp - base) / eps;
      }
    }
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < d; j++) {
        W[i][j] -= lr * grad[i][j];
      }
    }
  }
  const P = softmaxCols(W);
  return { T_hat_soft: P, T_hat: snapColumnOneHot(P) };
}

function runSeed(seed) {
  const rng = mulberry32(seed);
  const dims = [4, 6];
  const trialsPerDim = 10;
  const coprimePairs = [
    [2, 3],
    [3, 4],
    [3, 5],
  ];

  let ce52Total = 0;
  let ce52Identifiable = 0;
  let ce58Total = 0;
  let ce58BarrierDetected = 0;
  let ce58WordCollision = 0;

  let gdExactL1 = 0;
  let gdColAccSum = 0;
  let gdFrobSum = 0;
  let gdL16Exact = 0;
  let gdCrossCompExact = 0;
  let gdTotal = 0;

  const catalystByNoise = {
    "0.00": { exactL1: 0, colAccSum: 0, frobSum: 0, l16Exact: 0, crossCompExact: 0, total: 0 },
    "0.05": { exactL1: 0, colAccSum: 0, frobSum: 0, l16Exact: 0, crossCompExact: 0, total: 0 },
    "0.15": { exactL1: 0, colAccSum: 0, frobSum: 0, l16Exact: 0, crossCompExact: 0, total: 0 },
  };
  const coprimeExactByPair = { "2_3": 0, "3_4": 0, "3_5": 0 };
  const coprimeTotalByPair = { "2_3": 0, "3_4": 0, "3_5": 0 };

  for (const d of dims) {
    for (let t = 0; t < trialsPerDim; t++) {
      // 1. CE-52 monogenic collision verification
      const [T1, T2] = sampleCE52Pair(d, rng);
      ce52Total++;
      let allMatchL2to8 = true;
      for (let L = 2; L <= 8; L++) {
        if (!exactEqual(matPow(T1, L), matPow(T2, L))) {
          allMatchL2to8 = false;
          break;
        }
      }
      if (!allMatchL2to8) ce52Identifiable++;

      // 2. CE-58 purely-singular boundary verification
      const { A1, A2, B } = sampleCE58PurelySingular(d, rng);
      ce58Total++;
      const l2Words1 = [matMul(A1, A1), matMul(A1, B), matMul(B, A1), matMul(B, B)];
      const l2Words2 = [matMul(A2, A2), matMul(A2, B), matMul(B, A2), matMul(B, B)];
      const allL2Collide = l2Words1.every((W, idx) => exactEqual(W, l2Words2[idx]));
      if (allL2Collide) ce58WordCollision++;
      if (detectPurelySingularBarrier(l2Words1)) ce58BarrierDetected++;

      // Fresh held-out permutation H to test cross-operator compositional rollout (H * T)^4
      const H_fresh = sampleCatalyst(d, rng);
      const trueHT4 = matPow(matMul(H_fresh, T1), 4);

      // 3. GD baseline without catalyst on T1 (first 4 trials per dim)
      if (t < 4) {
        const gdRes = trainGDMonogenicNoCatalyst(T1, rng, 200, 0.35);
        gdTotal++;
        if (exactEqual(gdRes.T_hat, T1)) gdExactL1++;
        gdColAccSum += columnAccuracy(gdRes.T_hat, T1);
        gdFrobSum += frobNormDiff(gdRes.T_hat_soft, T1);
        if (exactEqual(matPow(gdRes.T_hat, 16), matPow(T1, 16))) gdL16Exact++;
        if (exactEqual(matPow(matMul(H_fresh, gdRes.T_hat), 4), trueHT4)) {
          gdCrossCompExact++;
        }
      }

      // 4. Group-Catalyzed Bezout-Left-Cancellation (Theorem 55 / Donor D22a)
      const G = sampleCatalyst(d, rng);
      const [a, b] = coprimePairs[t % coprimePairs.length];
      const pairKey = `${a}_${b}`;
      const Ma = matPow(G, a);
      const Mb = matPow(G, b);
      const Wgt = matMul(G, T1);

      for (const sigmaStr of ["0.00", "0.05", "0.15"]) {
        const sigma = parseFloat(sigmaStr);
        const obsMa = addNoise(Ma, sigma, rng);
        const obsMb = addNoise(Mb, sigma, rng);
        const obsWgt = addNoise(Wgt, sigma, rng);

        const rec = groupCatalyzedRecover(obsMa, obsMb, obsWgt, a, b, sigma > 0);
        const bucket = catalystByNoise[sigmaStr];
        bucket.total++;
        const isExact = exactEqual(rec.T_hat, T1);
        if (isExact) bucket.exactL1++;
        bucket.colAccSum += columnAccuracy(rec.T_hat, T1);
        bucket.frobSum += frobNormDiff(rec.T_hat_raw, T1);
        if (exactEqual(matPow(rec.T_hat, 16), matPow(T1, 16))) bucket.l16Exact++;
        if (exactEqual(matPow(matMul(H_fresh, rec.T_hat), 4), trueHT4)) {
          bucket.crossCompExact++;
        }

        if (sigmaStr === "0.00") {
          coprimeTotalByPair[pairKey]++;
          if (isExact) coprimeExactByPair[pairKey]++;
        }
      }
    }
  }

  return {
    seed,
    ce52_monogenic_identifiable_rate: ce52Identifiable / ce52Total,
    ce58_word_collision_rate: ce58WordCollision / ce58Total,
    ce58_barrier_detection_rate: ce58BarrierDetected / ce58Total,
    gd_no_catalyst: {
      l1_exact_acc: gdExactL1 / gdTotal,
      l1_col_acc: gdColAccSum / gdTotal,
      frob_err: gdFrobSum / gdTotal,
      l16_rollout_acc: gdL16Exact / gdTotal,
      cross_comp_HT4_acc: gdCrossCompExact / gdTotal,
    },
    group_catalyzed_d22a: Object.fromEntries(
      Object.entries(catalystByNoise).map(([k, v]) => [
        `sigma_${k}`,
        {
          l1_exact_acc: v.exactL1 / v.total,
          l1_col_acc: v.colAccSum / v.total,
          frob_err: v.frobSum / v.total,
          l16_rollout_acc: v.l16Exact / v.total,
          cross_comp_HT4_acc: v.crossCompExact / v.total,
        },
      ])
    ),
    coprime_pair_exact_acc: Object.fromEntries(
      Object.keys(coprimeExactByPair).map((k) => [
        k,
        coprimeExactByPair[k] / coprimeTotalByPair[k],
      ])
    ),
  };
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}
function std(arr) {
  const m = mean(arr);
  return Math.sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / arr.length);
}

const perSeed = SEEDS.map(runSeed);

const summary = {
  experiment: "exp_v9_1_group_catalyzed_semigroup_recovery",
  theorem: "Theorem 55 & CE-58",
  seeds: SEEDS,
  ce52_monogenic_identifiable_mean: mean(
    perSeed.map((r) => r.ce52_monogenic_identifiable_rate)
  ),
  ce58_word_collision_mean: mean(perSeed.map((r) => r.ce58_word_collision_rate)),
  ce58_barrier_detection_mean: mean(
    perSeed.map((r) => r.ce58_barrier_detection_rate)
  ),
  gd_no_catalyst: {
    l1_exact_acc_mean: mean(perSeed.map((r) => r.gd_no_catalyst.l1_exact_acc)),
    l1_exact_acc_std: std(perSeed.map((r) => r.gd_no_catalyst.l1_exact_acc)),
    l1_col_acc_mean: mean(perSeed.map((r) => r.gd_no_catalyst.l1_col_acc)),
    frob_err_mean: mean(perSeed.map((r) => r.gd_no_catalyst.frob_err)),
    l16_rollout_acc_mean: mean(perSeed.map((r) => r.gd_no_catalyst.l16_rollout_acc)),
    cross_comp_HT4_acc_mean: mean(
      perSeed.map((r) => r.gd_no_catalyst.cross_comp_HT4_acc)
    ),
  },
  group_catalyzed_d22a: Object.fromEntries(
    ["sigma_0.00", "sigma_0.05", "sigma_0.15"].map((k) => [
      k,
      {
        l1_exact_acc_mean: mean(
          perSeed.map((r) => r.group_catalyzed_d22a[k].l1_exact_acc)
        ),
        l1_exact_acc_std: std(
          perSeed.map((r) => r.group_catalyzed_d22a[k].l1_exact_acc)
        ),
        l1_col_acc_mean: mean(
          perSeed.map((r) => r.group_catalyzed_d22a[k].l1_col_acc)
        ),
        frob_err_mean: mean(perSeed.map((r) => r.group_catalyzed_d22a[k].frob_err)),
        l16_rollout_acc_mean: mean(
          perSeed.map((r) => r.group_catalyzed_d22a[k].l16_rollout_acc)
        ),
        cross_comp_HT4_acc_mean: mean(
          perSeed.map((r) => r.group_catalyzed_d22a[k].cross_comp_HT4_acc)
        ),
      },
    ])
  ),
  coprime_pair_exact_acc_mean: {
    "2_3": mean(perSeed.map((r) => r.coprime_pair_exact_acc["2_3"])),
    "3_4": mean(perSeed.map((r) => r.coprime_pair_exact_acc["3_4"])),
    "3_5": mean(perSeed.map((r) => r.coprime_pair_exact_acc["3_5"])),
  },
  per_seed: perSeed,
};

const outPath = path.join(__dirname, "exp_v9_1_results.json");
fs.writeFileSync(outPath, JSON.stringify(summary, null, 2));
console.log(JSON.stringify(summary, null, 2));
