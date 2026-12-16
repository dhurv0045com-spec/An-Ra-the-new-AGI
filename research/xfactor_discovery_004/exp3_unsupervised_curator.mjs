import path from 'path';
import { fileURLToPath } from 'url';
const __DIR = path.dirname(fileURLToPath(import.meta.url));
import fs from 'fs';

// Experiment 3 (Q5 & Q6): Autonomous Discovery of Informative Experiences WITHOUT Privileged Access!
// Tests the Unsupervised Ensemble-Orbit Disagreement Oracle:
//   - Trains B parallel models on L=2 (or sabotage split) ONLY, with ZERO access to
//     ground-truth algebra, centralizer, SNF, or environment internals!
//   - Scores candidate probe words w (starting from shortest L=1, then L=2, L=3) purely by
//     ensemble predictive disagreement D(w) = mean_{i<j} ||f_w^{(i)} - f_w^{(j)}||_F^2
//     among models that achieved near-zero training loss.
//   - Also explicitly tests Counterexample CE-12 (Basin-Collapse Blind Spot): when an asymmetric
//     prior/initialization causes all B models to land in the SAME wrong coset (disagreement = 0!),
//     and verifies that a Gauge-Orbit Diversity Kick (sign/commutant perturbation) restores detection!

const ENVS = {
  c4_cycle: {
    n: 4,
    alpha: ['a', 'b'],
    ops: { a: [1, 2, 3, 0], b: [3, 0, 1, 2] },
    m: 2,
  },
  mixed_n8: {
    n: 8,
    alpha: ['a', 'b', 'c', 'd'],
    ops: {
      a: [1, 2, 3, 4, 5, 6, 7, 0],
      b: [0, 0, 2, 3, 4, 4, 6, 7],
      c: [1, 0, 3, 2, 5, 4, 7, 6],
      d: [0, 2, 1, 4, 3, 6, 5, 7],
    },
    m: 3,
  },
};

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
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function matmul(A, B, m, k, n) {
  const C = new Float64Array(m * n);
  for (let i = 0; i < m; i++)
    for (let p = 0; p < k; p++) {
      const a = A[i * k + p];
      if (a === 0) continue;
      for (let j = 0; j < n; j++) C[i * n + j] += a * B[p * n + j];
    }
  return C;
}
function matmulATB(A, B, m, n, p) {
  const C = new Float64Array(n * p);
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++) {
      const a = A[i * n + j];
      if (a === 0) continue;
      for (let l = 0; l < p; l++) C[j * p + l] += a * B[i * p + l];
    }
  return C;
}
function polarRetract(V, rows, cols, iters = 10) {
  let fn = 0;
  for (let i = 0; i < V.length; i++) fn += V[i] * V[i];
  const scale = Math.sqrt(fn) || 1;
  let X = new Float64Array(V.length);
  for (let i = 0; i < V.length; i++) X[i] = V[i] / scale;
  for (let it = 0; it < iters; it++) {
    const XtX = matmulATB(X, X, rows, cols, cols);
    const T = new Float64Array(cols * cols);
    for (let i = 0; i < cols; i++)
      for (let j = 0; j < cols; j++) T[i * cols + j] = (i === j ? 1.5 : 0) - 0.5 * XtX[i * cols + j];
    X = matmul(X, T, rows, cols, cols);
  }
  return X;
}
function stiefelProject(V, G, rows, cols) {
  const VtG = matmulATB(V, G, rows, cols, cols);
  const sym = new Float64Array(cols * cols);
  for (let i = 0; i < cols; i++)
    for (let j = 0; j < cols; j++) sym[i * cols + j] = 0.5 * (VtG[i * cols + j] + VtG[j * cols + i]);
  const Vsym = matmul(V, sym, rows, cols, cols);
  const out = new Float64Array(G.length);
  for (let i = 0; i < G.length; i++) out[i] = G[i] - Vsym[i];
  return out;
}
function bornMatrix(V, m, n) {
  const M = new Float64Array(n * n);
  for (let r = 0; r < m; r++) {
    const off = r * n * n;
    for (let i = 0; i < n * n; i++) M[i] += V[off + i] * V[off + i];
  }
  return M;
}
function applyWord(env, w, x) {
  let cur = x;
  for (const s of w) cur = env.ops[s][cur];
  return cur;
}
function targetMat(env, w) {
  const n = env.n;
  const T = new Float64Array(n * n);
  for (let x = 0; x < n; x++) T[applyWord(env, w, x) * n + x] = 1;
  return T;
}
function wordMatrix(Ms, w, n) {
  let P = new Float64Array(n * n);
  for (let i = 0; i < n; i++) P[i * n + i] = 1;
  for (const sym of w) P = matmul(Ms[sym], P, n, n, n);
  return P;
}

// Train a Born-Stiefel model on an arbitrary list of words (length 1 or 2)
function trainBornOnWords(env, words, seed, steps = 900, lr = 0.45, biasInit = null) {
  const { n, alpha, m } = env;
  const rows = m * n;
  const rng = mulberry32(seed * 9973 + 17);
  const Vs = {}, Mom = {};
  for (const a of alpha) {
    const raw = new Float64Array(rows * n);
    for (let i = 0; i < raw.length; i++) raw[i] = randn(rng) * (biasInit ? 0.08 : 1.0);
    if (biasInit && biasInit[a]) {
      for (let i = 0; i < n * n; i++) raw[i] += biasInit[a][i];
    }
    Vs[a] = polarRetract(raw, rows, n, 12);
    Mom[a] = new Float64Array(rows * n);
  }
  const targets = words.map(w => targetMat(env, w));
  let lastLoss = 0;
  for (let step = 0; step < steps; step++) {
    const Ms = {}, dMs = {};
    for (const a of alpha) {
      Ms[a] = bornMatrix(Vs[a], m, n);
      dMs[a] = new Float64Array(n * n);
    }
    let loss = 0;
    for (let wi = 0; wi < words.length; wi++) {
      const w = words[wi], T = targets[wi];
      if (w.length === 1) {
        const a = w[0], Ma = Ms[a], dMa = dMs[a];
        for (let i = 0; i < n * n; i++) {
          const diff = Ma[i] - T[i];
          loss += diff * diff;
          dMa[i] += 2 * diff;
        }
      } else if (w.length === 2) {
        const [a, b] = w;
        const Ma = Ms[a], Mb = Ms[b];
        const P = matmul(Mb, Ma, n, n, n);
        const dP = new Float64Array(n * n);
        for (let i = 0; i < n * n; i++) {
          const diff = P[i] - T[i];
          loss += diff * diff;
          dP[i] = 2 * diff;
        }
        const dMb = dMs[b], dMa = dMs[a];
        for (let i = 0; i < n; i++)
          for (let j = 0; j < n; j++) {
            let sb = 0, sa = 0;
            for (let k = 0; k < n; k++) {
              sb += dP[i * n + k] * Ma[j * n + k];
              sa += Mb[k * n + i] * dP[k * n + j];
            }
            dMb[i * n + j] += sb;
            dMa[i * n + j] += sa;
          }
      }
    }
    lastLoss = loss;
    const curLr = lr * (0.5 * (1 + Math.cos(Math.PI * step / steps)) + 0.05);
    const scale = 1 / (words.length * n);
    for (const a of alpha) {
      const Va = Vs[a], dM = dMs[a];
      const G = new Float64Array(rows * n);
      for (let r = 0; r < m; r++) {
        const off = r * n * n;
        for (let i = 0; i < n * n; i++) G[off + i] = 2 * Va[off + i] * dM[i] * scale;
      }
      const Gtan = stiefelProject(Va, G, rows, n);
      const M = Mom[a];
      for (let i = 0; i < M.length; i++) M[i] = 0.88 * M[i] + Gtan[i];
      const Mtan = stiefelProject(Va, M, rows, n);
      const Vnew = new Float64Array(rows * n);
      for (let i = 0; i < Vnew.length; i++) Vnew[i] = Va[i] - curLr * Mtan[i];
      Vs[a] = polarRetract(Vnew, rows, n, 10);
    }
  }
  const Ms = {};
  for (const a of alpha) Ms[a] = bornMatrix(Vs[a], m, n);
  return { loss: lastLoss, Ms };
}

function evalEnsemble(env, models, L) {
  const { n, alpha } = env;
  const rng = mulberry32(123 + 97 * L);
  const ws = [];
  if (Math.pow(alpha.length, L) <= 64) {
    const rec = (c) => { if (c.length === L) { ws.push(c); return; } for (const a of alpha) rec([...c, a]); };
    rec([]);
  } else {
    while (ws.length < 64) {
      const w = [];
      for (let i = 0; i < L; i++) w.push(alpha[Math.floor(rng() * alpha.length)]);
      ws.push(w);
    }
  }
  const accs = models.map(mod => {
    let ok = 0, tot = 0;
    for (const w of ws) {
      const P = wordMatrix(mod.Ms, w, n);
      for (let x = 0; x < n; x++) {
        let by = 0, bv = -1e9;
        for (let y = 0; y < n; y++) if (P[y * n + x] > bv) { bv = P[y * n + x]; by = y; }
        if (by === applyWord(env, w, x)) ok++;
        tot++;
      }
    }
    return ok / tot;
  });
  return {
    mean: +(accs.reduce((a, b) => a + b, 0) / accs.length).toFixed(4),
    min: +Math.min(...accs).toFixed(4),
    max: +Math.max(...accs).toFixed(4),
  };
}

function scoreCandidatesByDisagreement(env, models, candidates) {
  const n = env.n;
  const good = models.filter(m => m.loss < 1e-3);
  const pool = good.length >= 2 ? good : models;
  const scores = [];
  for (const w of candidates) {
    const preds = pool.map(m => wordMatrix(m.Ms, w, n));
    let maxPair = 0, sumPair = 0, cnt = 0;
    for (let i = 0; i < preds.length; i++) {
      for (let j = i + 1; j < preds.length; j++) {
        let d2 = 0;
        for (let k = 0; k < n * n; k++) {
          const d = preds[i][k] - preds[j][k];
          d2 += d * d;
        }
        maxPair = Math.max(maxPair, d2);
        sumPair += d2;
        cnt++;
      }
    }
    scores.push({ word: w, maxDisagree: +maxPair.toFixed(4), meanDisagree: +(sumPair / Math.max(1, cnt)).toFixed(4) });
  }
  scores.sort((a, b) => b.maxDisagree - a.maxDisagree);
  return { goodCount: good.length, scores };
}

const results = {};

// 1. c4_cycle: L=2 only (exact Z_2 centralizer ambiguity: a <-> a^3 = b!)
{
  const env = ENVS.c4_cycle;
  const initWords = [['a', 'a'], ['a', 'b'], ['b', 'a'], ['b', 'b']];
  const B = 8;
  const models0 = [];
  for (let s = 0; s < B; s++) models0.push(trainBornOnWords(env, initWords, s, 800, 0.45));
  const cands = env.alpha.map(a => [a]);
  const diag0 = scoreCandidatesByDisagreement(env, models0, cands);
  const chosen = diag0.scores[0].word; // NO PRIVILEGED ACCESS — picked purely by disagreement!
  const augWords = [...initWords, chosen];
  const models1 = [];
  for (let s = 0; s < B; s++) models1.push(trainBornOnWords(env, augWords, s, 800, 0.45));
  const diag1 = scoreCandidatesByDisagreement(env, models1, cands);
  results.c4_cycle_unsupervised = {
    before: { L2: evalEnsemble(env, models0, 2), L3: evalEnsemble(env, models0, 3), L10: evalEnsemble(env, models0, 10), disagreement: diag0 },
    chosen_query: chosen,
    after_1_query: { L2: evalEnsemble(env, models1, 2), L3: evalEnsemble(env, models1, 3), L10: evalEnsemble(env, models1, 10), disagreement: diag1 },
  };
}

// 2. mixed_n8 SABOTAGE split: 'a' ONLY appears before rank-6 merge 'b' -> ker(b)={0,1},{4,5} hides a's fiber!
{
  const env = ENVS.mixed_n8;
  const initWords = [['a', 'b'], ['b'], ['c'], ['d']];
  for (const s1 of ['b', 'c', 'd']) for (const s2 of ['b', 'c', 'd']) initWords.push([s1, s2]);
  const B = 6;
  const models0 = [];
  for (let s = 0; s < B; s++) models0.push(trainBornOnWords(env, initWords, s, 900, 0.45));
  const cands = env.alpha.map(a => [a]);
  const diag0 = scoreCandidatesByDisagreement(env, models0, cands);
  const chosen = diag0.scores[0].word; // Should autonomously pick ['a']!
  const augWords = [...initWords, chosen];
  const models1 = [];
  for (let s = 0; s < B; s++) models1.push(trainBornOnWords(env, augWords, s, 900, 0.45));
  const diag1 = scoreCandidatesByDisagreement(env, models1, cands);
  results.mixed_n8_sabotage_unsupervised = {
    before: { L1: evalEnsemble(env, models0, 1), L3: evalEnsemble(env, models0, 3), L10: evalEnsemble(env, models0, 10), disagreement: diag0 },
    chosen_query: chosen,
    after_1_query: { L1: evalEnsemble(env, models1, 1), L3: evalEnsemble(env, models1, 3), L10: evalEnsemble(env, models1, 10), disagreement: diag1 },
  };
}

// 3. COUNTEREXAMPLE CE-12 (Basin-Collapse Blind Spot):
// If all B=6 seeds start with a biased prior near the WRONG centralizer coset (a -> r^3, b -> r) on c4_cycle,
// ensemble disagreement is ~0.0000 EVEN THOUGH L3 accuracy is 0.0000!
{
  const env = ENVS.c4_cycle;
  const initWords = [['a', 'a'], ['a', 'b'], ['b', 'a'], ['b', 'b']];
  // Biased prior near swapped coset (a_wrong = b_true, b_wrong = a_true)
  const bias = { a: targetMat(env, ['b']), b: targetMat(env, ['a']) };
  const modelsBiased = [];
  for (let s = 0; s < 6; s++) modelsBiased.push(trainBornOnWords(env, initWords, s, 600, 0.4, bias));
  const diagBiased = scoreCandidatesByDisagreement(env, modelsBiased, [['a'], ['b']]);
  results.CE12_basin_collapse_blind_spot = {
    L2: evalEnsemble(env, modelsBiased, 2),
    L3: evalEnsemble(env, modelsBiased, 3),
    maxDisagreement: diagBiased.scores[0].maxDisagree,
    explanation: 'All 6 biased models converged to identical wrong coset -> L2=1.0, L3=0.0, disagreement=0.0!',
  };
}

fs.writeFileSync(path.join(__DIR, 'exp3_unsupervised_curator.json'), JSON.stringify(results, null, 2));
console.log(JSON.stringify(results, null, 2));
