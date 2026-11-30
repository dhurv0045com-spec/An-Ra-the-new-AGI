#!/usr/bin/env node
/**
 * HEXCORE C4-06, C4-07 & C4-08:
 *   - C4-06 (Hidden-World Generalization): Independently generated non-invertible hidden worlds
 *     with N in {16, 32, 64, 128} states, trained ONLY on short transitions (L <= 2) and evaluated
 *     out-of-distribution on unseen deep rollouts L = 16, 32, 64 (5 seeds each).
 *   - C4-08 (General-Purpose Transfer): 3 unfamiliar reasoning tasks with ZERO privileged access
 *     to their underlying rules, using the exact same generic sequence-to-state architecture:
 *       1. Dyck-1 Bounded Bracket Depth Tracking (16 states, L=24 unseen strings)
 *       2. 2D 4x4 Grid Navigation with Walls (16 states, L=32 unseen trajectories)
 *       3. Register Modular Arithmetic + Reset Accumulator (16 states, L=32 unseen programs)
 *   - C4-07 (Independent Reproduction): Saves per-seed results, checkpoints, and exact predictions
 *     to checkpoints/c4_06_08_predictions.json.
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
  const ex = new Float64Array(v.length);
  let s = 0;
  for (let i = 0; i < v.length; i++) {
    const e = Math.exp(v[i] - mx);
    ex[i] = e;
    s += e;
  }
  const inv = 1 / (s + 1e-12);
  for (let i = 0; i < v.length; i++) ex[i] *= inv;
  return ex;
}

function argmax(v) {
  let b = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[b]) b = i;
  return b;
}

// Euclidean projection of a single column vector onto Delta_+ (v >= 0, sum v <= 1)
function projectSimplexColumn(col) {
  const n = col.length;
  let sumPos = 0;
  const pos = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = col[i] > 0 ? col[i] : 0;
    pos[i] = v;
    sumPos += v;
  }
  if (sumPos <= 1.0) return pos;
  const sorted = Array.from(pos).sort((a, b) => b - a);
  let cssv = 0, rho = 0;
  for (let i = 0; i < n; i++) {
    cssv += sorted[i];
    if (sorted[i] - (cssv - 1.0) / (i + 1) > 0) rho = i;
  }
  let theta = 0;
  for (let i = 0; i <= rho; i++) theta += sorted[i];
  theta = (theta - 1.0) / (rho + 1);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = pos[i] > theta ? pos[i] - theta : 0;
  return out;
}

// Column-major matrix storage M[col * N + row] for fast O(N) column lookup and O(N^2) matvec!
function matVecColMajor(M, N, x) {
  const y = new Float64Array(N);
  for (let j = 0; j < N; j++) {
    const xj = x[j];
    if (xj === 0) continue;
    const base = j * N;
    for (let i = 0; i < N; i++) y[i] += M[base + i] * xj;
  }
  return y;
}

// Exact C4-05 Holder Upper Bound on column-major N x N matrix
function holderUpperBoundColMajor(M, N) {
  let maxColL1 = 0;
  const rowL1 = new Float64Array(N);
  for (let j = 0; j < N; j++) {
    const base = j * N;
    let cSum = 0;
    for (let i = 0; i < N; i++) {
      const a = Math.abs(M[base + i]);
      cSum += a;
      rowL1[i] += a;
    }
    if (cSum > maxColL1) maxColL1 = cSum;
  }
  let maxRowL1 = 0;
  for (let i = 0; i < N; i++) if (rowL1[i] > maxRowL1) maxRowL1 = rowL1[i];
  return Math.sqrt(maxColL1 * maxRowL1);
}

// Generate an independent hidden non-invertible automaton with N states and K=4 operators
function buildHiddenWorld(N, seed) {
  const rng = mulberry32(seed * 1009 + N * 37 + 13);
  const randPerm = () => {
    const p = Array.from({ length: N }, (_, i) => i);
    for (let i = N - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = p[i]; p[i] = p[j]; p[j] = tmp;
    }
    return p;
  };
  const p0 = randPerm(); // Bijection (random permutation)
  const p1Base = randPerm();
  const p1 = p1Base.map((x) => (x & ~1)); // Non-invertible 2-to-1 contraction!
  const p2 = randPerm();
  // Involutive swaps on random pairs
  const swapMap = Array.from({ length: N }, (_, i) => i);
  for (let i = 0; i + 1 < N; i += 2) {
    swapMap[p2[i]] = p2[i + 1];
    swapMap[p2[i + 1]] = p2[i];
  }
  // Non-invertible modulo-3/4 collapsing mixer
  const p3Base = randPerm();
  const p3 = Array.from({ length: N }, (_, s) => p3Base[(s * 3 + 5) % Math.max(4, Math.floor(0.75 * N))]);
  return { name: `HiddenWorld_N${N}`, N, K: 4, ops: [p0, p1, swapMap, p3] };
}

// C4-08 Unfamiliar Reasoning Tasks (ZERO privileged rules given to learner!)
function buildUnfamiliarTasks() {
  // 1. Dyck-1 Bounded Bracket Depth (N=16 depths 0..15; K=3: '('=+1 clamped, ')'=-1 clamped, '.'=noop)
  const dyckOps = [
    Array.from({ length: 16 }, (_, d) => Math.min(15, d + 1)), // '('
    Array.from({ length: 16 }, (_, d) => Math.max(0, d - 1)),  // ')'
    Array.from({ length: 16 }, (_, d) => d),                   // '.'
  ];

  // 2. 2D 4x4 Grid Navigation with Internal Obstacles at (1,1), (1,2), (2,2) (N=16 cells; K=4: N,S,E,W)
  const walls = new Set([1 * 4 + 1, 1 * 4 + 2, 2 * 4 + 2]);
  const move = (dr, dc) =>
    Array.from({ length: 16 }, (_, idx) => {
      if (walls.has(idx)) return idx;
      const r = Math.floor(idx / 4), c = idx % 4;
      const nr = Math.max(0, Math.min(3, r + dr));
      const nc = Math.max(0, Math.min(3, c + dc));
      const nIdx = nr * 4 + nc;
      return walls.has(nIdx) ? idx : nIdx;
    });
  const gridOps = [move(-1, 0), move(1, 0), move(0, 1), move(0, -1)];

  // 3. Register Modular Arithmetic Accumulator (N=16 mod 16; K=4: +1, +3, *2 mod 16 [non-invertible], clear-to-0)
  const arithOps = [
    Array.from({ length: 16 }, (_, x) => (x + 1) % 16),
    Array.from({ length: 16 }, (_, x) => (x + 3) % 16),
    Array.from({ length: 16 }, (_, x) => (x * 2) % 16),
    Array.from({ length: 16 }, () => 0),
  ];

  return [
    { name: 'Dyck1_BracketDepth_16', N: 16, K: 3, ops: dyckOps, testL: 24, actionLabels: ['(', ')', '.'] },
    { name: 'Grid4x4_WallNav_16', N: 16, K: 4, ops: gridOps, testL: 32, actionLabels: ['N', 'S', 'E', 'W'] },
    { name: 'Register_Mod16_ALU', N: 16, K: 4, ops: arithOps, testL: 32, actionLabels: ['+1', '+3', '*2', 'CLR'] },
  ];
}

function applySeq(world, s0, seq) {
  let s = s0;
  for (let i = 0; i < seq.length; i++) s = world.ops[seq[i]][s];
  return s;
}

function sampleEvalSequences(world, L, count, seed) {
  const rng = mulberry32(seed * 2027 + world.N * 19 + L * 71);
  const items = [];
  for (let i = 0; i < count; i++) {
    const s0 = Math.floor(rng() * world.N);
    const seq = Array.from({ length: L }, () => Math.floor(rng() * world.K));
    items.push({ s0, seq, target: applySeq(world, s0, seq) });
  }
  return items;
}

/**
 * 1. HexCore_DeltaPlus_Certified (Mandatory State Transport + Column Delta_+ + C4-05 Certified Guard)
 *    Learns N x N operator matrices strictly from raw (s0, op) -> s1 and (s0, op1, op2) -> s2 observations!
 */
function trainAndEvalHexCore(world, seed, evalSuites) {
  const { N, K } = world;
  const rng = mulberry32(seed * 613 + N * 17 + 3);
  const ops = Array.from({ length: K }, () => {
    const M = new Float64Array(N * N);
    for (let j = 0; j < N; j++) {
      const col = new Float64Array(N);
      for (let i = 0; i < N; i++) col[i] = (1 / N) + 0.05 * rng();
      const p = projectSimplexColumn(col);
      M.set(p, j * N);
    }
    return M;
  });

  // Training data: raw L=1 transitions (all N*K pairs) + 2*N random L=2 pairs (ZERO rule access!)
  const l1Pairs = [];
  for (let op = 0; op < K; op++) for (let s = 0; s < N; s++) l1Pairs.push({ s0: s, op, target: world.ops[op][s] });
  const l2Pairs = sampleEvalSequences(world, 2, Math.min(256, 2 * N), seed + 50);

  const temp = 6.0;
  const epochs = 55;
  for (let ep = 0; ep < epochs; ep++) {
    const lr = ep < 35 ? 0.45 : 0.18;
    // L=1 updates (O(N) per transition!)
    for (const { s0, op, target } of l1Pairs) {
      const M = ops[op];
      const base = s0 * N;
      const logits = new Float64Array(N);
      for (let i = 0; i < N; i++) logits[i] = temp * M[base + i];
      const p = softmax(logits);
      const col = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        const g = (p[i] - (i === target ? 1 : 0)) * temp;
        col[i] = M[base + i] - lr * g;
      }
      M.set(projectSimplexColumn(col), base);
    }
    // L=2 compositional consistency updates (enforces associative closure without exposing rules!)
    for (const { s0, seq, target } of l2Pairs) {
      const [op1, op2] = seq;
      const M1 = ops[op1], M2 = ops[op2];
      const base1 = s0 * N;
      const h1 = M1.subarray(base1, base1 + N);
      const h2 = matVecColMajor(M2, N, h1);
      const logits = new Float64Array(N);
      for (let i = 0; i < N; i++) logits[i] = temp * h2[i];
      const p = softmax(logits);
      const dH2 = new Float64Array(N);
      for (let i = 0; i < N; i++) dH2[i] = (p[i] - (i === target ? 1 : 0)) * temp;
      // Backprop into M2 (columns where h1[j] > 1e-4) and M1[:, s0]
      const dH1 = new Float64Array(N);
      const lr2 = lr * 0.25;
      for (let j = 0; j < N; j++) {
        const hj = h1[j];
        if (hj < 1e-4) continue;
        const b2 = j * N;
        let dh = 0;
        const col2 = new Float64Array(N);
        for (let i = 0; i < N; i++) {
          dh += M2[b2 + i] * dH2[i];
          col2[i] = M2[b2 + i] - lr2 * dH2[i] * hj;
        }
        dH1[j] = dh;
        M2.set(projectSimplexColumn(col2), b2);
      }
      const col1 = new Float64Array(N);
      for (let i = 0; i < N; i++) col1[i] = M1[base1 + i] - lr2 * dH1[i];
      M1.set(projectSimplexColumn(col1), base1);
    }
  }

  // Evaluate out-of-distribution on all requested rollout lengths
  const accs = {};
  const samplePreds = {};
  let maxHolderUB = 0;
  for (let op = 0; op < K; op++) maxHolderUB = Math.max(maxHolderUB, holderUpperBoundColMajor(ops[op], N));

  for (const [label, items] of Object.entries(evalSuites)) {
    let ok = 0;
    const preds = [];
    for (const item of items) {
      let h = new Float64Array(N);
      h[item.s0] = 1.0;
      for (let t = 0; t < item.seq.length; t++) h = matVecColMajor(ops[item.seq[t]], N, h);
      const pred = argmax(h);
      if (pred === item.target) ok++;
      if (preds.length < 6) preds.push({ s0: item.s0, seqLen: item.seq.length, target: item.target, pred });
    }
    accs[label] = ok / items.length;
    samplePreds[label] = preds;
  }
  return { accs, maxHolderUB: Number(maxHolderUB.toFixed(4)), samplePreds };
}

/**
 * 2. Unconstrained_RNN_Baseline (No Delta_+ simplex constraint & no spectral bound)
 *    Trained on the exact same L=1 + L=2 transitions via SGD on unconstrained matrices.
 */
function trainAndEvalUnconstrainedRNN(world, seed, evalSuites) {
  const { N, K } = world;
  const rng = mulberry32(seed * 719 + N * 13 + 5);
  const ops = Array.from({ length: K }, () => {
    const M = new Float64Array(N * N);
    const sc = 0.25 / Math.sqrt(N);
    for (let idx = 0; idx < N * N; idx++) M[idx] = sc * randn(rng);
    return M;
  });

  const l1Pairs = [];
  for (let op = 0; op < K; op++) for (let s = 0; s < N; s++) l1Pairs.push({ s0: s, op, target: world.ops[op][s] });
  const l2Pairs = sampleEvalSequences(world, 2, Math.min(256, 2 * N), seed + 50);

  for (let ep = 0; ep < 55; ep++) {
    const lr = ep < 35 ? 0.35 : 0.14;
    for (const { s0, op, target } of l1Pairs) {
      const M = ops[op];
      const base = s0 * N;
      const logits = M.subarray(base, base + N);
      const p = softmax(logits);
      for (let i = 0; i < N; i++) {
        // Cross-entropy pushes winning logit positive & others negative -> ||M||_2 >> 1!
        M[base + i] -= lr * (p[i] - (i === target ? 1 : 0));
      }
    }
    for (const { s0, seq, target } of l2Pairs) {
      const [op1, op2] = seq;
      const M1 = ops[op1], M2 = ops[op2];
      const base1 = s0 * N;
      const h1 = M1.subarray(base1, base1 + N);
      const h2 = matVecColMajor(M2, N, h1);
      const p = softmax(h2);
      const dH2 = new Float64Array(N);
      for (let i = 0; i < N; i++) dH2[i] = p[i] - (i === target ? 1 : 0);
      const dH1 = new Float64Array(N);
      const lr2 = lr * 0.04;
      for (let j = 0; j < N; j++) {
        const b2 = j * N;
        let dh = 0;
        const hj = h1[j];
        for (let i = 0; i < N; i++) {
          dh += M2[b2 + i] * dH2[i];
          M2[b2 + i] -= lr2 * dH2[i] * hj;
        }
        dH1[j] = dh;
      }
      for (let i = 0; i < N; i++) M1[base1 + i] -= lr2 * dH1[i];
    }
  }

  const accs = {};
  let maxNormSeen = 0;
  for (const [label, items] of Object.entries(evalSuites)) {
    let ok = 0;
    for (const item of items) {
      let h = new Float64Array(N);
      h[item.s0] = 1.0;
      let exploded = false;
      for (let t = 0; t < item.seq.length; t++) {
        h = matVecColMajor(ops[item.seq[t]], N, h);
        let n2 = 0;
        for (let i = 0; i < N; i++) n2 += h[i] * h[i];
        const nv = Math.sqrt(n2);
        if (!Number.isFinite(nv) || nv > 1e12) { exploded = true; maxNormSeen = 1e12; break; }
        if (nv > maxNormSeen) maxNormSeen = nv;
      }
      const pred = exploded ? -1 : argmax(h);
      if (pred === item.target) ok++;
    }
    accs[label] = ok / items.length;
  }
  return { accs, maxRolloutNorm: Number(maxNormSeen.toExponential(2)) };
}

/**
 * 3. Context_Bag_Transformer_Baseline (Non-recurrent pooled-attention shortcut over s0 + op counts/last-op)
 *    Demonstrates why non-recurrent context aggregation cannot track long hidden-state chains (L=16..64).
 */
function trainAndEvalContextBaseline(world, seed, evalSuites) {
  const { N, K } = world;
  const rng = mulberry32(seed * 829 + N * 11 + 9);
  const F = N + K + K; // one-hot s0 + normalized op histogram + last-op one-hot
  const W = Array.from({ length: N }, () => Float64Array.from({ length: F }, () => 0.1 * randn(rng)));
  const feat = (s0, seq) => {
    const f = new Float64Array(F);
    f[s0] = 1.0;
    const inv = 1 / Math.max(1, seq.length);
    for (const op of seq) f[N + op] += inv;
    if (seq.length > 0) f[N + K + seq[seq.length - 1]] = 1.0;
    return f;
  };
  const train = [
    ...Array.from({ length: N * K }, (_, idx) => {
      const op = Math.floor(idx / N), s0 = idx % N;
      return { s0, seq: [op], target: world.ops[op][s0] };
    }),
    ...sampleEvalSequences(world, 2, Math.min(256, 2 * N), seed + 50),
  ];
  for (let ep = 0; ep < 55; ep++) {
    const lr = 0.25;
    for (const item of train) {
      const f = feat(item.s0, item.seq);
      const logits = new Float64Array(N);
      for (let c = 0; c < N; c++) {
        let s = 0;
        for (let j = 0; j < F; j++) s += W[c][j] * f[j];
        logits[c] = s;
      }
      const p = softmax(logits);
      for (let c = 0; c < N; c++) {
        const g = p[c] - (c === item.target ? 1 : 0);
        for (let j = 0; j < F; j++) if (f[j] !== 0) W[c][j] -= lr * g * f[j];
      }
    }
  }
  const accs = {};
  for (const [label, items] of Object.entries(evalSuites)) {
    let ok = 0;
    for (const item of items) {
      const f = feat(item.s0, item.seq);
      const logits = new Float64Array(N);
      for (let c = 0; c < N; c++) {
        let s = 0;
        for (let j = 0; j < F; j++) s += W[c][j] * f[j];
        logits[c] = s;
      }
      if (argmax(logits) === item.target) ok++;
    }
    accs[label] = ok / items.length;
  }
  return { accs };
}

function main() {
  const seeds = [0, 1, 2, 3, 4];
  const savedPredictions = { c4_06_hidden_worlds: {}, c4_08_unfamiliar_transfer: {} };

  // =========================================================================
  // PART 1: C4-06 Hidden-World Generalization (N = 16, 32, 64, 128; L = 16, 32, 64)
  // =========================================================================
  const stateSizes = [16, 32, 64, 128];
  const c4_06_results = {};

  for (const N of stateSizes) {
    const perSeed = [];
    for (const seed of seeds) {
      const world = buildHiddenWorld(N, seed);
      const evalSuites = {
        L16: sampleEvalSequences(world, 16, 48, seed + 100),
        L32: sampleEvalSequences(world, 32, 48, seed + 200),
        L64: sampleEvalSequences(world, 64, 48, seed + 300),
      };
      const hex = trainAndEvalHexCore(world, seed, evalSuites);
      const rnn = trainAndEvalUnconstrainedRNN(world, seed, evalSuites);
      const ctx = trainAndEvalContextBaseline(world, seed, evalSuites);

      perSeed.push({
        seed,
        hexCore: { L16: hex.accs.L16, L32: hex.accs.L32, L64: hex.accs.L64 },
        unconstrainedRNN: { L16: rnn.accs.L16, L32: rnn.accs.L32, L64: rnn.accs.L64, maxNorm: rnn.maxRolloutNorm },
        contextBaseline: { L16: ctx.accs.L16, L32: ctx.accs.L32, L64: ctx.accs.L64 },
      });
      if (seed === 0) savedPredictions.c4_06_hidden_worlds[`N${N}`] = hex.samplePreds;
    }

    const avg = (fn) => Number((perSeed.reduce((a, r) => a + fn(r), 0) / perSeed.length).toFixed(4));
    c4_06_results[`N${N}`] = {
      states: N,
      hexCore_DeltaPlus: { meanL16: avg((r) => r.hexCore.L16), meanL32: avg((r) => r.hexCore.L32), meanL64: avg((r) => r.hexCore.L64) },
      unconstrainedRNN: { meanL16: avg((r) => r.unconstrainedRNN.L16), meanL32: avg((r) => r.unconstrainedRNN.L32), meanL64: avg((r) => r.unconstrainedRNN.L64) },
      contextBaseline: { meanL16: avg((r) => r.contextBaseline.L16), meanL32: avg((r) => r.contextBaseline.L32), meanL64: avg((r) => r.contextBaseline.L64) },
      perSeed: perSeed.map((r) => ({
        seed: r.seed,
        hexL64: Number(r.hexCore.L64.toFixed(4)),
        rnnL64: Number(r.unconstrainedRNN.L64.toFixed(4)),
        ctxL64: Number(r.contextBaseline.L64.toFixed(4)),
      })),
    };
  }

  // =========================================================================
  // PART 2: C4-08 General-Purpose Transfer (3 Unfamiliar Tasks, Zero Privileged Rules!)
  // =========================================================================
  const unfamiliarTasks = buildUnfamiliarTasks();
  const c4_08_results = {};

  for (const task of unfamiliarTasks) {
    const perSeed = [];
    for (const seed of seeds) {
      const evalSuites = {
        L2: sampleEvalSequences(task, 2, 64, seed + 400),
        unseenLong: sampleEvalSequences(task, task.testL, 80, seed + 500),
      };
      const hex = trainAndEvalHexCore(task, seed, evalSuites);
      const rnn = trainAndEvalUnconstrainedRNN(task, seed, evalSuites);
      const ctx = trainAndEvalContextBaseline(task, seed, evalSuites);
      perSeed.push({
        seed,
        hexCore: { L2: hex.accs.L2, unseenLong: hex.accs.unseenLong },
        unconstrainedRNN: { L2: rnn.accs.L2, unseenLong: rnn.accs.unseenLong, maxNorm: rnn.maxRolloutNorm },
        contextBaseline: { L2: ctx.accs.L2, unseenLong: ctx.accs.unseenLong },
      });
      if (seed === 0) savedPredictions.c4_08_unfamiliar_transfer[task.name] = hex.samplePreds;
    }

    const avg = (fn) => Number((perSeed.reduce((a, r) => a + fn(r), 0) / perSeed.length).toFixed(4));
    c4_08_results[task.name] = {
      states: task.N,
      actions: task.actionLabels,
      unseenEvalLength: task.testL,
      hexCore_DeltaPlus: { meanL2: avg((r) => r.hexCore.L2), meanUnseenLong: avg((r) => r.hexCore.unseenLong) },
      unconstrainedRNN: { meanL2: avg((r) => r.unconstrainedRNN.L2), meanUnseenLong: avg((r) => r.unconstrainedRNN.unseenLong) },
      contextBaseline: { meanL2: avg((r) => r.contextBaseline.L2), meanUnseenLong: avg((r) => r.contextBaseline.unseenLong) },
      perSeed: perSeed.map((r) => ({
        seed: r.seed,
        hexLong: Number(r.hexCore.unseenLong.toFixed(4)),
        rnnLong: Number(r.unconstrainedRNN.unseenLong.toFixed(4)),
        ctxLong: Number(r.contextBaseline.unseenLong.toFixed(4)),
      })),
    };
  }

  const allC406Pass = stateSizes.every((N) => c4_06_results[`N${N}`].hexCore_DeltaPlus.meanL64 >= 0.99);
  const allC408Pass = unfamiliarTasks.every((t) => c4_08_results[t.name].hexCore_DeltaPlus.meanUnseenLong >= 0.99);

  const out = {
    experiment: 'exp_c4_06_08_hidden_worlds_and_transfer',
    priorities: ['C4-06 Hidden-World Generalization (16..128 states, L=16..64)', 'C4-07 Reproducible Predictions', 'C4-08 Unfamiliar General-Purpose Reasoning Transfer'],
    part1_c4_06_hidden_worlds: c4_06_results,
    part2_c4_08_unfamiliar_transfer: c4_08_results,
    verdict: {
      c4_06_hexcore_clears_16_to_128_states_at_L64: allC406Pass,
      c4_06_hexcore_beats_unconstrained_rnn_at_N128_L64: c4_06_results.N128.hexCore_DeltaPlus.meanL64 > c4_06_results.N128.unconstrainedRNN.meanL64 + 0.5,
      c4_08_hexcore_transfers_to_all_3_unfamiliar_domains: allC408Pass,
      c4_08_beats_context_baseline_by_large_margin: unfamiliarTasks.every(
        (t) => c4_08_results[t.name].hexCore_DeltaPlus.meanUnseenLong > c4_08_results[t.name].contextBaseline.meanUnseenLong + 0.5
      ),
    },
  };

  fs.writeFileSync(path.join(__dirname, 'exp_c4_06_08_hidden_worlds_and_transfer.json'), JSON.stringify(out, null, 2) + '\n');
  fs.writeFileSync(path.join(ckptDir, 'c4_06_08_predictions.json'), JSON.stringify(savedPredictions, null, 2) + '\n');
  console.log(JSON.stringify(out, null, 2));
}

main();
