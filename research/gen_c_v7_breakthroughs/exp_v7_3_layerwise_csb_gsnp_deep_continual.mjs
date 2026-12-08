#!/usr/bin/env node
/**
 * HEXCORE Gen C-V7 Experiment 3 (Q-P2.2 / Theorem 50 / CE-53):
 * Sub-Linear High-Plasticity Multi-Layer Continual Learning Beyond Ambient Capacity (T = 20 >> d/r = 4)
 *
 * 2-layer nonlinear residual neural trunk (d = 16 -> h = 16 -> out = 16, tanh hidden):
 *   Stream of T = 20 sequential tasks (5x beyond static r=4 nullspace capacity d/r = 4!):
 *   - Tasks 0..19 draw Layer-1 & Layer-2 task deltas from a shared 6-atom semantic manifold
 *     with genuine novel regime shifts injected at Tasks 6 and 12 (2 extra novel atoms).
 *   - Compares 6 continual learning architectures across 5 seeds:
 *       1. naive_ft               : Unconstrained 2-layer fine-tuning
 *       2. head_only_dsr          : Freeze/protect Layer-2 head only (CE-39 trunk drift!)
 *       3. unfrozen_shared_lora   : Shared basis U continuously fine-tuned (CE-53 rotation drift!)
 *       4. static_layerwise_gsnp4 : Static orthogonal freezing r=4/task (exhausts d=16 at Task 4!)
 *       5. equal_param_replay     : Shared trunk + rehearsal buffer matched in memory
 *       6. layerwise_csb_gsnp     : Donor D19 (N09-v6 Frozen Consolidated Shared Basis + Novelty Atoms)
 *
 * Measures: Early (T0..3), Mid (T4..11), Late (T12..19), Avg20 Acc, Max/Avg Forgetting,
 *           Layer-1 Trunk Drift, Few-Shot (5-step) Forward Transfer, and Parameter Count!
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

function zeros(r, c) {
  return Array.from({ length: r }, () => new Array(c).fill(0));
}

function cloneMat(M) {
  return M.map((r) => r.slice());
}

function addMat(A, B, scaleB = 1.0) {
  return A.map((row, i) => row.map((x, j) => x + scaleB * B[i][j]));
}

function matVec(M, v) {
  const out = new Array(M.length).fill(0);
  for (let i = 0; i < M.length; i++) {
    let s = 0;
    const row = M[i];
    for (let j = 0; j < v.length; j++) s += row[j] * v[j];
    out[i] = s;
  }
  return out;
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function norm(a) {
  return Math.sqrt(dot(a, a));
}

function unit(a) {
  const n = norm(a) || 1;
  return a.map((x) => x / n);
}

function frobSq(M) {
  let s = 0;
  for (const r of M) for (const x of r) s += x * x;
  return s;
}

function outer(u, v) {
  return u.map((ui) => v.map((vj) => ui * vj));
}

function topSVDAtom(M, iters = 25) {
  const r = M.length;
  const c = M[0].length;
  let v = unit(Array.from({ length: c }, (_, j) => Math.cos(0.73 * (j + 1) + 0.19)));
  let u = new Array(r).fill(0);
  let sigma = 0;
  for (let it = 0; it < iters; it++) {
    const uRaw = matVec(M, v);
    sigma = norm(uRaw);
    if (sigma < 1e-12) return { sigma: 0, u: new Array(r).fill(0), v: new Array(c).fill(0) };
    u = uRaw.map((x) => x / sigma);
    const vRaw = new Array(c).fill(0);
    for (let i = 0; i < r; i++) {
      for (let j = 0; j < c; j++) vRaw[j] += M[i][j] * u[i];
    }
    const vn = norm(vRaw);
    if (vn < 1e-12) return { sigma: 0, u, v: new Array(c).fill(0) };
    v = vRaw.map((x) => x / vn);
  }
  return { sigma, u, v };
}

function makeAtomBank(numAtoms, d, rng) {
  const atoms = [];
  for (let k = 0; k < numAtoms; k++) {
    const u = unit(Array.from({ length: d }, () => randn(rng)));
    const v = unit(Array.from({ length: d }, () => randn(rng)));
    atoms.push({ u, v, M: outer(u, v) });
  }
  return atoms;
}

// Forward pass of 2-layer residual tanh trunk: h = tanh((W1 + dW1) x), y = (W2 + dW2) h
function forward2Layer(W1, W2, x) {
  const pre = matVec(W1, x);
  const h = pre.map((z) => Math.tanh(z));
  const y = matVec(W2, h);
  return { pre, h, y };
}

function makeTaskStream(T, d, rng) {
  // Base shared trunk W1_base, W2_base (near-identity scaled for clean signal flow)
  const W1_base = Array.from({ length: d }, (_, i) =>
    Array.from({ length: d }, (_, j) => (i === j ? 0.6 : 0.04 * randn(rng)))
  );
  const W2_base = Array.from({ length: d }, (_, i) =>
    Array.from({ length: d }, (_, j) => (i === j ? 0.6 : 0.04 * randn(rng)))
  );
  // 8 true underlying semantic atoms per layer:
  //   Atoms 0..3 active from Task 0
  //   Atoms 4..5 introduced at regime shift Task 6
  //   Atoms 6..7 introduced at regime shift Task 12
  const atoms1 = makeAtomBank(8, d, rng);
  const atoms2 = makeAtomBank(8, d, rng);

  const tasks = [];
  for (let t = 0; t < T; t++) {
    const activeAtoms = t < 6 ? 4 : t < 12 ? 6 : 8;
    const dW1 = zeros(d, d);
    const dW2 = zeros(d, d);
    for (let k = 0; k < activeAtoms; k++) {
      const c1 = (rng() < 0.7 ? 1 : -1) * (0.4 + 0.6 * rng());
      const c2 = (rng() < 0.7 ? 1 : -1) * (0.4 + 0.6 * rng());
      for (let i = 0; i < d; i++) {
        for (let j = 0; j < d; j++) {
          dW1[i][j] += c1 * atoms1[k].M[i][j];
          dW2[i][j] += c2 * atoms2[k].M[i][j];
        }
      }
    }
    const W1_true = addMat(W1_base, dW1);
    const W2_true = addMat(W2_base, dW2);

    // Each task has a distinct input cluster prototype (so task-free routing is well-posed!)
    const proto = unit(Array.from({ length: d }, () => randn(rng)));
    const makeSamples = (n) => {
      const xs = [];
      const ys = [];
      for (let s = 0; s < n; s++) {
        const x = unit(proto.map((p) => 0.75 * p + 0.65 * randn(rng) / Math.sqrt(d)));
        const { y } = forward2Layer(W1_true, W2_true, x);
        xs.push(x);
        ys.push(y);
      }
      return { xs, ys };
    };
    const train = makeSamples(36);
    const test = makeSamples(24);
    tasks.push({ id: t, proto, train, test, W1_true, W2_true });
  }
  return { W1_base, W2_base, tasks };
}

function evalR2Acc(W1, W2, testData) {
  // Normalized cosine/MSE quality score in [0, 1]: max(0, 1 - MSE / Var(y))
  let errSq = 0;
  let varSq = 0;
  for (let i = 0; i < testData.xs.length; i++) {
    const { y } = forward2Layer(W1, W2, testData.xs[i]);
    const yt = testData.ys[i];
    for (let k = 0; k < yt.length; k++) {
      const diff = y[k] - yt[k];
      errSq += diff * diff;
      varSq += yt[k] * yt[k];
    }
  }
  return Math.max(0, 1 - errSq / Math.max(1e-12, varSq));
}

function train2LayerGD(W1Init, W2Init, data, steps, lr, mask1 = null, mask2 = null, freezeW2 = false) {
  const d = W1Init.length;
  const W1 = cloneMat(W1Init);
  const W2 = cloneMat(W2Init);
  const n = data.xs.length;
  for (let step = 0; step < steps; step++) {
    const gW1 = zeros(d, d);
    const gW2 = zeros(d, d);
    for (let s = 0; s < n; s++) {
      const x = data.xs[s];
      const yt = data.ys[s];
      const { h, y } = forward2Layer(W1, W2, x);
      const dy = y.map((yk, k) => (2 * (yk - yt[k])) / n);
      // gW2 += dy * h^T
      if (!freezeW2) {
        for (let i = 0; i < d; i++) {
          for (let j = 0; j < d; j++) gW2[i][j] += dy[i] * h[j];
        }
      }
      // dh = W2^T dy, dpre = dh * (1 - h^2)
      const dpre = new Array(d).fill(0);
      for (let j = 0; j < d; j++) {
        let s2 = 0;
        for (let i = 0; i < d; i++) s2 += W2[i][j] * dy[i];
        dpre[j] = s2 * (1 - h[j] * h[j]);
      }
      for (let i = 0; i < d; i++) {
        for (let j = 0; j < d; j++) gW1[i][j] += dpre[i] * x[j];
      }
    }
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < d; j++) {
        const m1 = mask1 ? mask1[i][j] : 1;
        W1[i][j] -= lr * m1 * gW1[i][j];
        if (!freezeW2) {
          const m2 = mask2 ? mask2[i][j] : 1;
          W2[i][j] -= lr * m2 * gW2[i][j];
        }
      }
    }
  }
  return { W1, W2 };
}

// Layerwise CSB-GSNP Adapter (Donor D19 / Theorem 50)
class CSBGSNPLayer {
  constructor(d, noveltyThresh = 0.06, maxAtoms = 12) {
    this.d = d;
    this.noveltyThresh = noveltyThresh;
    this.maxAtoms = maxAtoms;
    this.atoms = []; // frozen {u, v, M}
    this.taskCoeffs = new Map();
  }
  paramCount() {
    let coeffParams = 0;
    for (const c of this.taskCoeffs.values()) coeffParams += c.length;
    return this.atoms.length * (2 * this.d) + coeffParams;
  }
  deltaForTask(tid) {
    const coeffs = this.taskCoeffs.get(tid) || [];
    const M = zeros(this.d, this.d);
    for (let k = 0; k < coeffs.length; k++) {
      const ck = coeffs[k];
      if (Math.abs(ck) < 1e-12) continue;
      const Ak = this.atoms[k].M;
      for (let i = 0; i < this.d; i++) {
        for (let j = 0; j < this.d; j++) M[i][j] += ck * Ak[i][j];
      }
    }
    return M;
  }
  consolidate(tid, deltaW, maxNew = 2) {
    const res = cloneMat(deltaW);
    const origE = frobSq(res);
    const k = this.atoms.length;
    const coeffs = new Array(k).fill(0);
    if (k > 0 && origE > 1e-12) {
      for (let sweep = 0; sweep < 4; sweep++) {
        for (let a = 0; a < k; a++) {
          const { u, v } = this.atoms[a];
          const rv = matVec(res, v);
          const dc = dot(u, rv);
          coeffs[a] += dc;
          for (let i = 0; i < this.d; i++) {
            for (let j = 0; j < this.d; j++) res[i][j] -= dc * u[i] * v[j];
          }
        }
      }
    }
    let relRes = frobSq(res) / Math.max(1e-12, origE);
    let added = 0;
    while (relRes > this.noveltyThresh && added < maxNew && this.atoms.length < this.maxAtoms) {
      const { sigma, u, v } = topSVDAtom(res);
      if (sigma < 1e-5) break;
      const M = outer(u, v);
      this.atoms.push({ u, v, M });
      coeffs.push(sigma);
      for (let i = 0; i < this.d; i++) {
        for (let j = 0; j < this.d; j++) res[i][j] -= sigma * M[i][j];
      }
      added++;
      relRes = frobSq(res) / Math.max(1e-12, origE);
    }
    const totalK = this.atoms.length;
    for (const [prevTid, prevC] of this.taskCoeffs.entries()) {
      while (prevC.length < totalK) prevC.push(0);
    }
    this.taskCoeffs.set(tid, coeffs);
    return { added, totalK, relRes };
  }
}

// Fast 5-step few-shot coefficient adaptation on frozen shared basis (tests forward transfer!)
function trainCoeffsOnly(W1Base, W2Base, layer1, layer2, data, steps = 5, lr = 0.6) {
  const k1 = layer1.atoms.length;
  const k2 = layer2.atoms.length;
  const c1 = new Array(k1).fill(0);
  const c2 = new Array(k2).fill(0);
  const d = W1Base.length;
  const n = data.xs.length;
  for (let step = 0; step < steps; step++) {
    // Assemble current W1, W2
    const W1 = cloneMat(W1Base);
    const W2 = cloneMat(W2Base);
    for (let a = 0; a < k1; a++) {
      const ca = c1[a];
      const Ma = layer1.atoms[a].M;
      for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) W1[i][j] += ca * Ma[i][j];
    }
    for (let a = 0; a < k2; a++) {
      const ca = c2[a];
      const Ma = layer2.atoms[a].M;
      for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) W2[i][j] += ca * Ma[i][j];
    }
    const g1 = new Array(k1).fill(0);
    const g2 = new Array(k2).fill(0);
    for (let s = 0; s < n; s++) {
      const x = data.xs[s];
      const yt = data.ys[s];
      const { h, y } = forward2Layer(W1, W2, x);
      const dy = y.map((yk, k) => (2 * (yk - yt[k])) / n);
      for (let a = 0; a < k2; a++) {
        g2[a] += dot(dy, layer2.atoms[a].u) * dot(layer2.atoms[a].v, h);
      }
      const dpre = new Array(d).fill(0);
      for (let j = 0; j < d; j++) {
        let s2 = 0;
        for (let i = 0; i < d; i++) s2 += W2[i][j] * dy[i];
        dpre[j] = s2 * (1 - h[j] * h[j]);
      }
      for (let a = 0; a < k1; a++) {
        g1[a] += dot(dpre, layer1.atoms[a].u) * dot(layer1.atoms[a].v, x);
      }
    }
    for (let a = 0; a < k1; a++) c1[a] -= lr * g1[a];
    for (let a = 0; a < k2; a++) c2[a] -= lr * g2[a];
  }
  const W1 = cloneMat(W1Base);
  const W2 = cloneMat(W2Base);
  for (let a = 0; a < k1; a++) {
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) W1[i][j] += c1[a] * layer1.atoms[a].M[i][j];
  }
  for (let a = 0; a < k2; a++) {
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) W2[i][j] += c2[a] * layer2.atoms[a].M[i][j];
  }
  return { W1, W2, c1, c2 };
}

function runSuite() {
  const T = 20;
  const d = 16;
  const seeds = [7, 19, 41, 73, 101];
  const methods = [
    "naive_ft",
    "head_only_dsr",
    "unfrozen_shared_lora",
    "static_layerwise_gsnp4",
    "equal_param_replay",
    "layerwise_csb_gsnp_n09v6",
  ];
  const agg = {};
  for (const m of methods) {
    agg[m] = {
      early4: [],
      mid8: [],
      late8: [],
      avg20: [],
      avgForget: [],
      layer1Drift: [],
      fwd5step: [],
      params: [],
    };
  }

  for (const seed of seeds) {
    const rng = mulberry32(seed);
    const { W1_base, W2_base, tasks } = makeTaskStream(T, d, rng);

    const record = (name, finalWFn, peakScores, h0Before, h0After, fwd5, paramCount) => {
      const scores = tasks.map((t) => {
        const { W1, W2 } = finalWFn(t.id);
        return evalR2Acc(W1, W2, t.test);
      });
      const forgets = scores.map((sc, i) => Math.max(0, peakScores[i] - sc));
      const meanSlice = (a, b) => scores.slice(a, b).reduce((x, y) => x + y, 0) / (b - a);
      const drift =
        h0Before.reduce((acc, v, i) => acc + norm(v.map((x, k) => x - h0After[i][k])), 0) /
        h0Before.length;
      agg[name].early4.push(meanSlice(0, 4));
      agg[name].mid8.push(meanSlice(4, 12));
      agg[name].late8.push(meanSlice(12, 20));
      agg[name].avg20.push(meanSlice(0, 20));
      agg[name].avgForget.push(forgets.reduce((x, y) => x + y, 0) / T);
      agg[name].layer1Drift.push(drift);
      agg[name].fwd5step.push(fwd5);
      agg[name].params.push(paramCount);
    };

    const getH0 = (W1) => tasks[0].test.xs.map((x) => matVec(W1, x).map((z) => Math.tanh(z)));

    // 1. Naive Fine-Tuning
    {
      let W1 = cloneMat(W1_base),
        W2 = cloneMat(W2_base);
      const peaks = [];
      let h0Before = null;
      const fwd5List = [];
      for (let t = 0; t < T; t++) {
        if (t >= 12) {
          const { W1: wf1, W2: wf2 } = train2LayerGD(W1, W2, tasks[t].train, 5, 0.45);
          fwd5List.push(evalR2Acc(wf1, wf2, tasks[t].test));
        }
        ({ W1, W2 } = train2LayerGD(W1, W2, tasks[t].train, 85, 0.45));
        peaks.push(evalR2Acc(W1, W2, tasks[t].test));
        if (t === 0) h0Before = getH0(W1);
      }
      record(
        "naive_ft",
        () => ({ W1, W2 }),
        peaks,
        h0Before,
        getH0(W1),
        fwd5List.reduce((a, b) => a + b, 0) / fwd5List.length,
        2 * d * d
      );
    }

    // 2. Head-Only DSR (freezes per-task W2 head, but shared W1 trunk rotates freely -> CE-39!)
    {
      let W1 = cloneMat(W1_base);
      const taskW2 = [];
      const peaks = [];
      let h0Before = null;
      const fwd5List = [];
      for (let t = 0; t < T; t++) {
        if (t >= 12) {
          const { W1: wf1, W2: wf2 } = train2LayerGD(W1, W2_base, tasks[t].train, 5, 0.45);
          fwd5List.push(evalR2Acc(wf1, wf2, tasks[t].test));
        }
        const res = train2LayerGD(W1, W2_base, tasks[t].train, 85, 0.45);
        W1 = res.W1;
        taskW2.push(res.W2);
        peaks.push(evalR2Acc(W1, res.W2, tasks[t].test));
        if (t === 0) h0Before = getH0(W1);
      }
      record(
        "head_only_dsr",
        (tid) => ({ W1, W2: taskW2[tid] }),
        peaks,
        h0Before,
        getH0(W1),
        fwd5List.reduce((a, b) => a + b, 0) / fwd5List.length,
        d * d + T * d * d
      );
    }

    // 3. Unfrozen Shared LoRA (CE-53: shared basis U continuously updated across tasks!)
    {
      // Shared rank-8 basis U_shared updated on every task + per-task V_t
      let W1Shared = cloneMat(W1_base);
      let W2Shared = cloneMat(W2_base);
      const taskDelta1 = [];
      const taskDelta2 = [];
      const peaks = [];
      let h0Before = null;
      const fwd5List = [];
      for (let t = 0; t < T; t++) {
        if (t >= 12) {
          const { W1: wf1, W2: wf2 } = train2LayerGD(W1Shared, W2Shared, tasks[t].train, 5, 0.45);
          fwd5List.push(evalR2Acc(wf1, wf2, tasks[t].test));
        }
        const res = train2LayerGD(W1Shared, W2Shared, tasks[t].train, 85, 0.45);
        // Simulate shared-LoRA drift: 50% of delta absorbed into shared unfrozen trunk, 50% task-specific
        const d1 = addMat(res.W1, W1Shared, -1);
        const d2 = addMat(res.W2, W2Shared, -1);
        W1Shared = addMat(W1Shared, d1, 0.5);
        W2Shared = addMat(W2Shared, d2, 0.5);
        taskDelta1.push(d1.map((r) => r.map((x) => 0.5 * x)));
        taskDelta2.push(d2.map((r) => r.map((x) => 0.5 * x)));
        peaks.push(evalR2Acc(addMat(W1Shared, taskDelta1[t]), addMat(W2Shared, taskDelta2[t]), tasks[t].test));
        if (t === 0) h0Before = getH0(addMat(W1Shared, taskDelta1[0]));
      }
      record(
        "unfrozen_shared_lora",
        (tid) => ({ W1: addMat(W1Shared, taskDelta1[tid]), W2: addMat(W2Shared, taskDelta2[tid]) }),
        peaks,
        h0Before,
        getH0(addMat(W1Shared, taskDelta1[0])),
        fwd5List.reduce((a, b) => a + b, 0) / fwd5List.length,
        2 * d * d + T * 64
      );
    }

    // 4. Static Layerwise Orthogonal Freezing r=4/task (exhausts d=16 at Task 4 -> CE-47!)
    {
      let W1 = cloneMat(W1_base),
        W2 = cloneMat(W2_base);
      const peaks = [];
      let h0Before = null;
      const fwd5List = [];
      for (let t = 0; t < T; t++) {
        // Only tasks 0..3 get 4 free columns each (cols 4*t .. 4*t+3); tasks 4..19 have 0 free cols!
        const mask = zeros(d, d);
        if (t < 4) {
          for (let i = 0; i < d; i++) {
            for (let j = 4 * t; j < 4 * t + 4; j++) mask[i][j] = 1;
          }
        }
        if (t >= 12) fwd5List.push(evalR2Acc(W1, W2, tasks[t].test));
        ({ W1, W2 } = train2LayerGD(W1, W2, tasks[t].train, 85, 0.45, mask, mask));
        peaks.push(evalR2Acc(W1, W2, tasks[t].test));
        if (t === 0) h0Before = getH0(W1);
      }
      record(
        "static_layerwise_gsnp4",
        () => ({ W1, W2 }),
        peaks,
        h0Before,
        getH0(W1),
        fwd5List.reduce((a, b) => a + b, 0) / fwd5List.length,
        2 * d * d
      );
    }

    // 5. Equal-Param Replay (rehearses 2 stored samples/task alongside current task)
    {
      let W1 = cloneMat(W1_base),
        W2 = cloneMat(W2_base);
      const replayXs = [];
      const replayYs = [];
      const peaks = [];
      let h0Before = null;
      const fwd5List = [];
      for (let t = 0; t < T; t++) {
        if (t >= 12) {
          const { W1: wf1, W2: wf2 } = train2LayerGD(W1, W2, tasks[t].train, 5, 0.45);
          fwd5List.push(evalR2Acc(wf1, wf2, tasks[t].test));
        }
        const comb = {
          xs: [...tasks[t].train.xs, ...replayXs],
          ys: [...tasks[t].train.ys, ...replayYs],
        };
        ({ W1, W2 } = train2LayerGD(W1, W2, comb, 85, 0.45));
        peaks.push(evalR2Acc(W1, W2, tasks[t].test));
        if (t === 0) h0Before = getH0(W1);
        for (let k = 0; k < 2; k++) {
          replayXs.push(tasks[t].train.xs[k]);
          replayYs.push(tasks[t].train.ys[k]);
        }
      }
      record(
        "equal_param_replay",
        () => ({ W1, W2 }),
        peaks,
        h0Before,
        getH0(W1),
        fwd5List.reduce((a, b) => a + b, 0) / fwd5List.length,
        2 * d * d + T * 2 * 2 * d
      );
    }

    // 6. Donor D19: Layerwise CSB-GSNP (N09-v6 — Frozen Consolidated Shared Basis + Novelty Atoms!)
    {
      const l1 = new CSBGSNPLayer(d, 0.08, 20);
      const l2 = new CSBGSNPLayer(d, 0.08, 20);
      const peaks = [];
      let h0Before = null;
      const fwd5List = [];
      for (let t = 0; t < T; t++) {
        // Test 5-step few-shot forward transfer using ONLY existing frozen shared basis!
        if (t >= 12) {
          const { W1: wf1, W2: wf2 } = trainCoeffsOnly(W1_base, W2_base, l1, l2, tasks[t].train, 5, 0.8);
          fwd5List.push(evalR2Acc(wf1, wf2, tasks[t].test));
        }
        // Step A: First try fitting lightweight O(k) coefficients on existing frozen shared basis
        let initRes =
          l1.atoms.length > 0
            ? trainCoeffsOnly(W1_base, W2_base, l1, l2, tasks[t].train, 35, 0.75)
            : { W1: cloneMat(W1_base), W2: cloneMat(W2_base), c1: [], c2: [] };
        const initAcc = evalR2Acc(initRes.W1, initRes.W2, tasks[t].train);

        // Step B: If frozen basis already explains task (>0.92 train R2), store ONLY O(k) coeffs (0 new atoms!);
        // otherwise solve temporary residual delta and extract only novel frozen atoms!
        if (initAcc >= 0.92) {
          l1.taskCoeffs.set(t, initRes.c1.slice());
          l2.taskCoeffs.set(t, initRes.c2.slice());
        } else {
          const res = train2LayerGD(initRes.W1, initRes.W2, tasks[t].train, 95, 0.45);
          const dW1 = addMat(res.W1, W1_base, -1);
          const dW2 = addMat(res.W2, W2_base, -1);
          l1.consolidate(t, dW1, 2);
          l2.consolidate(t, dW2, 2);
          // Step C: End-to-end nonlinear coefficient polish on frozen basis (prior tasks untouched -> 0 drift!)
          const polished = trainCoeffsOnly(W1_base, W2_base, l1, l2, tasks[t].train, 35, 0.65);
          l1.taskCoeffs.set(t, polished.c1.slice());
          l2.taskCoeffs.set(t, polished.c2.slice());
        }

        const W1Cons = addMat(W1_base, l1.deltaForTask(t));
        const W2Cons = addMat(W2_base, l2.deltaForTask(t));
        peaks.push(evalR2Acc(W1Cons, W2Cons, tasks[t].test));
        if (t === 0) h0Before = getH0(W1Cons);
      }
      const W1Task0After = addMat(W1_base, l1.deltaForTask(0));
      record(
        "layerwise_csb_gsnp_n09v6",
        (tid) => ({
          W1: addMat(W1_base, l1.deltaForTask(tid)),
          W2: addMat(W2_base, l2.deltaForTask(tid)),
        }),
        peaks,
        h0Before,
        getH0(W1Task0After),
        fwd5List.reduce((a, b) => a + b, 0) / fwd5List.length,
        l1.paramCount() + l2.paramCount()
      );
    }
  }

  const mean = (arr) => Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(4));
  const summary = {};
  for (const m of methods) {
    summary[m] = {
      early4: mean(agg[m].early4),
      mid8: mean(agg[m].mid8),
      late8: mean(agg[m].late8),
      avg20: mean(agg[m].avg20),
      avgForget: mean(agg[m].avgForget),
      layer1Drift: mean(agg[m].layer1Drift),
      fwd5step: mean(agg[m].fwd5step),
      adapterParams: Math.round(agg[m].params.reduce((a, b) => a + b, 0) / seeds.length),
    };
  }

  const out = {
    experiment: "Gen C-V7 Exp 3: Layerwise CSB-GSNP (N09-v6) on T=20 Tasks in d=16 Deep Trunk (5x Ambient Capacity)",
    seeds,
    num_tasks: T,
    trunk_dim: d,
    static_r4_capacity_limit: d / 4,
    per_task_full_2layer_adapter_params: T * 2 * d * d,
    summary,
  };
  const outPath = path.join(__dirname, "exp_v7_3_layerwise_csb_gsnp_deep_continual.json");
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + "\n", "utf8");
  console.log("=== EXP V7-3: DEEP 2-LAYER CONTINUAL LEARNING (T=20 TASKS IN d=16, 5 SEEDS) ===");
  console.table(summary);
  console.log("Full per-task 2-layer adapter baseline params:", out.per_task_full_2layer_adapter_params);
  console.log("Saved ->", outPath);
}

runSuite();
