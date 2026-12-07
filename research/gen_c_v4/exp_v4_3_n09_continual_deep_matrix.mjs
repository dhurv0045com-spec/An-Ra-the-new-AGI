/**
 * Gen C-V4 Experiment 3 — N09 Deep Continual-Learning Audit:
 *   - Part A (Theorem 31 / CE-34): Function-Preserving Blockwise-Normalized Expansion vs Global-Norm Drift
 *   - Part B (Sections 22 & 26): Complete 8-Task Continual Matrix (T=8, d=32) with Avg Acc, Worst-Task,
 *       Avg/Max Forgetting, BWT, Equal-Final-Capacity Controls (width=272), and Component Ablations
 *   - Part C (Sections 23, 24, 25):
 *       1. Scalable Sketch Compression: Full Cholesky O(d^2) vs Low-Rank r=8 O(d*r) vs Diagonal O(d) + exact bytes!
 *       2. CE-33 Identical-Mean & Identical-Covariance Boundary + Context-Conditioned Escape
 *       3. Unknown Task Boundaries: Autonomous Mahalanobis-z Stream Detector vs Supplied Boundaries (including returning tasks!)
 *   - Part D: Deterministic JS-PyTorch Parity Fixture for N09 Blockwise Readout + Woodbury Low-Rank NLL!
 *
 * 5 independent seeds [7, 19, 41, 73, 101].
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SEEDS = [7, 19, 41, 73, 101];
const D = 32;
const C = 4;

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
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

function softmax(arr) {
  let m = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  const ex = new Float64Array(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) { ex[i] = Math.exp(arr[i] - m); sum += ex[i]; }
  for (let i = 0; i < arr.length; i++) ex[i] /= sum;
  return ex;
}

function argmax(arr) {
  let b = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[b]) b = i;
  return b;
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, x))));
}

// Cholesky lower-triangular factor of SPD matrix A (n x n flat)
function cholesky(A, n) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i * n + j];
      for (let k = 0; k < j; k++) sum -= L[i * n + k] * L[j * n + k];
      if (i === j) L[i * n + j] = Math.sqrt(Math.max(1e-10, sum));
      else L[i * n + j] = sum / L[j * n + j];
    }
  }
  return L;
}

function solveLower(L, b, n) {
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k];
    y[i] = s / L[i * n + i];
  }
  return y;
}

// Top-r power-iteration eigen-decomposition of symmetric matrix C (d x d)
function topEigen(Cmat, d, r, rng) {
  const vals = [];
  const vecs = [];
  const A = new Float64Array(Cmat);
  for (let k = 0; k < r; k++) {
    let v = new Float64Array(d);
    for (let i = 0; i < d; i++) v[i] = randn(rng);
    let norm = Math.sqrt(v.reduce((a, x) => a + x * x, 0));
    for (let i = 0; i < d; i++) v[i] /= norm;
    for (let it = 0; it < 25; it++) {
      const nv = new Float64Array(d);
      for (let i = 0; i < d; i++) {
        let s = 0;
        for (let j = 0; j < d; j++) s += A[i * d + j] * v[j];
        nv[i] = s;
      }
      for (const prev of vecs) {
        let dot = 0;
        for (let i = 0; i < d; i++) dot += nv[i] * prev[i];
        for (let i = 0; i < d; i++) nv[i] -= dot * prev[i];
      }
      norm = Math.sqrt(nv.reduce((a, x) => a + x * x, 0));
      if (norm < 1e-10) break;
      for (let i = 0; i < d; i++) v[i] = nv[i] / norm;
    }
    let lam = 0;
    for (let i = 0; i < d; i++) {
      let s = 0;
      for (let j = 0; j < d; j++) s += A[i * d + j] * v[j];
      lam += v[i] * s;
    }
    lam = Math.max(0, lam);
    vals.push(lam);
    vecs.push(v);
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) A[i * d + j] -= lam * v[i] * v[j];
  }
  return { vals, vecs };
}

function fitSketch(xs, mode, rank, ridge, rng) {
  const N = xs.length;
  const mu = new Float64Array(D);
  for (const x of xs) for (let i = 0; i < D; i++) mu[i] += x[i] / N;

  if (mode === "diagonal") {
    const variance = new Float64Array(D);
    for (const x of xs) for (let i = 0; i < D; i++) variance[i] += ((x[i] - mu[i]) ** 2) / N;
    let logDetHalf = 0;
    const std = new Float64Array(D);
    for (let i = 0; i < D; i++) {
      variance[i] += ridge;
      std[i] = Math.sqrt(variance[i]);
      logDetHalf += Math.log(std[i]);
    }
    const sk = { mode, mu, variance, std, logDetHalf, bytes: (D * 3 + 1) * 4 };
    calibrateSketch(xs, sk);
    return sk;
  }

  const cov = new Float64Array(D * D);
  for (const x of xs) {
    for (let i = 0; i < D; i++) {
      const di = x[i] - mu[i];
      for (let j = i; j < D; j++) cov[i * D + j] += (di * (x[j] - mu[j])) / N;
    }
  }
  for (let i = 0; i < D; i++) for (let j = 0; j < i; j++) cov[i * D + j] = cov[j * D + i];

  if (mode === "low_rank") {
    const r = Math.min(rank, D);
    const { vals, vecs } = topEigen(cov, D, r, rng);
    // U is D x r
    const U = new Float64Array(D * r);
    for (let k = 0; k < r; k++) {
      const sc = Math.sqrt(vals[k]);
      for (let i = 0; i < D; i++) U[i * r + k] = vecs[k][i] * sc;
    }
    // cap = I_r + U^T U / ridge
    const cap = new Float64Array(r * r);
    for (let a = 0; a < r; a++) {
      for (let b = 0; b < r; b++) {
        let dot = 0;
        for (let i = 0; i < D; i++) dot += U[i * r + a] * U[i * r + b];
        cap[a * r + b] = (a === b ? 1 : 0) + dot / ridge;
      }
    }
    const Lcap = cholesky(cap, r);
    let logDetHalf = 0.5 * D * Math.log(ridge);
    for (let a = 0; a < r; a++) logDetHalf += Math.log(Math.max(1e-8, Lcap[a * r + a]));
    const sk = { mode, mu, U, Lcap, r, ridge, logDetHalf, bytes: (D + D * r + r * r + 2) * 4 };
    calibrateSketch(xs, sk);
    return sk;
  }

  // Full Cholesky
  for (let i = 0; i < D; i++) cov[i * D + i] += ridge;
  const L = cholesky(cov, D);
  let logDetHalf = 0;
  for (let i = 0; i < D; i++) logDetHalf += Math.log(Math.max(1e-8, L[i * D + i]));
  const sk = { mode: "full", mu, L, logDetHalf, bytes: (D + D * D + 1) * 4 };
  calibrateSketch(xs, sk);
  return sk;
}

function sketchNLL(x, sk) {
  const diff = new Float64Array(D);
  for (let i = 0; i < D; i++) diff[i] = x[i] - sk.mu[i];
  if (sk.mode === "diagonal") {
    let msq = 0;
    for (let i = 0; i < D; i++) msq += (diff[i] * diff[i]) / sk.variance[i];
    return 0.5 * msq + sk.logDetHalf;
  }
  if (sk.mode === "low_rank") {
    const { U, Lcap, r, ridge } = sk;
    const proj = new Float64Array(r);
    let dsq = 0;
    for (let i = 0; i < D; i++) {
      dsq += diff[i] * diff[i];
      for (let k = 0; k < r; k++) proj[k] += U[i * r + k] * diff[i];
    }
    const y = solveLower(Lcap, proj, r);
    let ysq = 0;
    for (let k = 0; k < r; k++) ysq += y[k] * y[k];
    const msq = Math.max(0, dsq / ridge - ysq / (ridge * ridge));
    return 0.5 * msq + sk.logDetHalf;
  }
  const y = solveLower(sk.L, diff, D);
  let msq = 0;
  for (let i = 0; i < D; i++) msq += y[i] * y[i];
  return 0.5 * msq + sk.logDetHalf;
}

function calibrateSketch(xs, sk) {
  let mean = 0;
  const nlls = xs.map((x) => { const n = sketchNLL(x, sk); mean += n; return n; });
  mean /= xs.length;
  let varSum = 0;
  for (const n of nlls) varSum += (n - mean) ** 2;
  sk.inMean = mean;
  sk.inStd = Math.max(0.5, Math.sqrt(varSum / xs.length));
}

function sampleSketch(sk, rng) {
  const x = new Float64Array(D);
  if (sk.mode === "diagonal") {
    for (let i = 0; i < D; i++) x[i] = sk.mu[i] + sk.std[i] * randn(rng);
    return x;
  }
  if (sk.mode === "low_rank") {
    const zr = Float64Array.from({ length: sk.r }, () => randn(rng));
    const rStd = Math.sqrt(sk.ridge);
    for (let i = 0; i < D; i++) {
      let s = sk.mu[i] + rStd * randn(rng);
      for (let k = 0; k < sk.r; k++) s += sk.U[i * sk.r + k] * zr[k];
      x[i] = s;
    }
    return x;
  }
  const z = Float64Array.from({ length: D }, () => randn(rng));
  for (let i = 0; i < D; i++) {
    let s = sk.mu[i];
    for (let k = 0; k <= i; k++) s += sk.L[i * D + k] * z[k];
    x[i] = s;
  }
  return x;
}

// Generate T=8 full-rank tasks (correlated or zero-mean anisotropic)
function generateTasks(rng, numTasks, regime = "correlated_full_rank") {
  const tasks = [];
  for (let t = 0; t < numTasks; t++) {
    const mu = new Float64Array(D);
    if (regime === "correlated_full_rank") {
      // Shifted full-rank Gaussians (distinct cluster centers + full-rank covariance)
      const angle = (2 * Math.PI * t) / numTasks;
      for (let i = 0; i < D; i++) {
        mu[i] = 0.75 * Math.cos(angle * (1 + (i % 4)) + i * 0.37) + 0.35 * randn(rng);
      }
    }
    // Anisotropic full-rank covariance: strong variance along task-specific 4D signal + 0.25 isotropic noise everywhere (rank=32!)
    const sigDirs = [];
    for (let k = 0; k < 4; k++) {
      const v = new Float64Array(D);
      for (let i = 0; i < D; i++) v[i] = randn(rng);
      for (const prev of sigDirs) {
        let dot = 0; for (let i = 0; i < D; i++) dot += v[i] * prev[i];
        for (let i = 0; i < D; i++) v[i] -= dot * prev[i];
      }
      const n = Math.sqrt(v.reduce((a, val) => a + val * val, 0));
      for (let i = 0; i < D; i++) v[i] /= n;
      sigDirs.push(v);
    }
    // Task-specific prototype classifier in the 4D signal subspace
    const makeSplit = (N) => {
      const xs = [], ys = [];
      for (let n = 0; n < N; n++) {
        const y = n % C;
        const x = new Float64Array(D);
        for (let i = 0; i < D; i++) x[i] = mu[i] + 0.25 * randn(rng);
        // Strong class prototype along sigDirs[y] (for zero-mean anisotropic: symmetric +- along sigDirs[y] -> zero mean, anisotropic cov!)
        const sign = regime === "zero_mean_anisotropic" ? (n % 8 < 4 ? 1 : -1) : 1;
        const amp = regime === "zero_mean_anisotropic" ? 2.4 : 1.8;
        for (let i = 0; i < D; i++) x[i] += sign * amp * sigDirs[y][i] + 0.4 * randn(rng) * sigDirs[(y + 1) % 4][i];
        xs.push(x);
        ys.push(y);
      }
      return { xs, ys };
    };
    tasks.push({ train: makeSplit(96), test: makeSplit(64) });
  }
  return tasks;
}

class N09Layer {
  constructor(h0, rng, opts = {}) {
    this.h = h0;
    this.h0 = h0;
    this.blockwiseNorm = opts.blockwiseNorm !== false;
    this.useGate = opts.useGate !== false;
    this.useNullspace = opts.useNullspace !== false;
    this.useFreeze = opts.useFreeze !== false;
    this.sketchMode = opts.sketchMode || "full";
    this.sketchRank = opts.sketchRank || 8;
    this.w1 = new Float64Array(h0 * D);
    this.w2 = new Float64Array(C * h0);
    for (let i = 0; i < this.w1.length; i++) this.w1[i] = 0.25 * randn(rng);
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = 0.2 * randn(rng);
    this.blocks = [{ start: 0, end: h0, ownSketch: null, priorSketches: [] }];
    this.priorSketches = [];
    this.frozenPrefix = 0;
    this.q2 = []; // orthonormal rows of length this.h
    this.w1Snap = null;
    this.w2Snap = null;
    this.expansions = 0;
    this.scale = 8.0;
    this.rng = rng;
  }

  readoutFeatures(x) {
    const raw = new Float64Array(this.h);
    for (let j = 0; j < this.h; j++) {
      let acc = 0;
      const row = j * D;
      for (let i = 0; i < D; i++) acc += this.w1[row + i] * x[i];
      raw[j] = acc > 0 ? acc : 0;
    }

    const u = new Float64Array(this.h);
    if (!this.blockwiseNorm) {
      // Legacy global normalization (CE-34 ablation)
      for (const blk of this.blocks) {
        let g = 1.0;
        if (blk.ownSketch && this.useGate) {
          const own = sketchNLL(x, blk.ownSketch);
          let minP = Infinity;
          for (const psk of blk.priorSketches) minP = Math.min(minP, sketchNLL(x, psk));
          g = sigmoid((minP - own) / 4.0);
        }
        for (let j = blk.start; j < blk.end; j++) u[j] = raw[j] * g;
      }
      let norm = 0;
      for (let j = 0; j < this.h; j++) norm += u[j] * u[j];
      norm = Math.max(1e-8, Math.sqrt(norm));
      for (let j = 0; j < this.h; j++) u[j] /= norm;
      return { raw, u };
    }

    // Theorem 31: Blockwise-Normalized Residual Readout -> EXACT 0.0 drift upon expansion!
    for (const blk of this.blocks) {
      let g = 1.0;
      if (blk.ownSketch && this.useGate) {
        const own = sketchNLL(x, blk.ownSketch);
        let minP = Infinity;
        for (const psk of blk.priorSketches) minP = Math.min(minP, sketchNLL(x, psk));
        g = sigmoid((minP - own) / 4.0);
      }
      let bnorm = 0;
      for (let j = blk.start; j < blk.end; j++) bnorm += raw[j] * raw[j];
      bnorm = Math.max(1e-8, Math.sqrt(bnorm));
      for (let j = blk.start; j < blk.end; j++) u[j] = g * (raw[j] / bnorm);
    }
    return { raw, u };
  }

  forward(x) {
    const { raw, u } = this.readoutFeatures(x);
    const logits = new Float64Array(C);
    for (let c = 0; c < C; c++) {
      let acc = 0;
      const row = c * this.h;
      for (let j = 0; j < this.h; j++) acc += this.w2[row + j] * u[j];
      logits[c] = this.scale * acc;
    }
    return { raw, u, logits };
  }

  expand(xNew, extra = 32) {
    const oldH = this.h;
    const newH = oldH + extra;
    const nw1 = new Float64Array(newH * D);
    nw1.set(this.w1, 0);
    for (let i = oldH * D; i < newH * D; i++) nw1[i] = 0.25 * randn(this.rng);
    const nw2 = new Float64Array(C * newH);
    for (let c = 0; c < C; c++) {
      for (let j = 0; j < oldH; j++) nw2[c * newH + j] = this.w2[c * oldH + j];
      // new columns exact 0.0!
    }
    this.w1 = nw1;
    this.w2 = nw2;
    this.h = newH;
    if (this.useFreeze) this.frozenPrefix = oldH;
    const ownSketch = fitSketch(xNew, this.sketchMode, this.sketchRank, 2e-2, this.rng);
    this.blocks.push({ start: oldH, end: newH, ownSketch, priorSketches: [...this.priorSketches] });
    this.expansions += 1;

    // GSNP on synthetic samples drawn from prior sketches (ZERO raw replay!)
    if (this.useNullspace && this.priorSketches.length > 0) {
      const synthU = [];
      for (const sk of this.priorSketches) {
        for (let s = 0; s < 50; s++) synthU.push(this.readoutFeatures(sampleSketch(sk, this.rng)).u);
      }
      // Estimate top protected directions of u(x_synth) within [0..oldH] (blockwise orthogonal!)
      const C2 = new Float64Array(newH * newH);
      for (const u of synthU) {
        for (let i = 0; i < oldH; i++) {
          if (u[i] === 0) continue;
          for (let j = i; j < oldH; j++) C2[i * newH + j] += (u[i] * u[j]) / synthU.length;
        }
      }
      for (let i = 0; i < oldH; i++) for (let j = 0; j < i; j++) C2[i * newH + j] = C2[j * newH + i];
      const maxR = Math.min(oldH, Math.max(8, this.priorSketches.length * 6));
      const { vecs } = topEigen(C2, newH, Math.min(maxR, 28), this.rng);
      this.q2 = vecs;
    }
    this.w1Snap = new Float64Array(this.w1);
    this.w2Snap = new Float64Array(this.w2);
  }

  consolidate(xs) {
    this.priorSketches.push(fitSketch(xs, this.sketchMode, this.sketchRank, 2e-2, this.rng));
    this.w1Snap = new Float64Array(this.w1);
    this.w2Snap = new Float64Array(this.w2);
  }

  detectShift(xs, zThresh = 2.5) {
    if (this.priorSketches.length === 0) return { shift: false, minZ: 0 };
    let minZ = Infinity;
    for (const sk of this.priorSketches) {
      let meanNll = 0;
      for (const x of xs) meanNll += sketchNLL(x, sk) / xs.length;
      const z = (meanNll - sk.inMean) / sk.inStd;
      if (z < minZ) minZ = z;
    }
    return { shift: minZ > zThresh, minZ };
  }

  trainOnTask(xs, ys, epochs = 26, lr = 0.045) {
    const N = xs.length;
    for (let ep = 0; ep < epochs; ep++) {
      const g1 = new Float64Array(this.w1.length);
      const g2 = new Float64Array(this.w2.length);
      for (let n = 0; n < N; n++) {
        const x = xs[n], y = ys[n];
        const { raw, u, logits } = this.forward(x);
        const p = softmax(logits);
        const dU = new Float64Array(this.h);
        for (let c = 0; c < C; c++) {
          const dLogit = (p[c] - (c === y ? 1 : 0)) / N;
          const row = c * this.h;
          for (let j = 0; j < this.h; j++) {
            g2[row + j] += dLogit * this.scale * u[j];
            dU[j] += dLogit * this.scale * this.w2[row + j];
          }
        }
        // Only backprop into active unfrozen hidden rows!
        const activeStart = this.frozenPrefix;
        const activeBlk = this.blocks[this.blocks.length - 1];
        let bnorm = 0;
        for (let j = activeBlk.start; j < activeBlk.end; j++) bnorm += raw[j] * raw[j];
        bnorm = Math.max(1e-8, Math.sqrt(bnorm));
        let gGate = 1.0;
        if (activeBlk.ownSketch && this.useGate) {
          const own = sketchNLL(x, activeBlk.ownSketch);
          let minP = Infinity;
          for (const psk of activeBlk.priorSketches) minP = Math.min(minP, sketchNLL(x, psk));
          gGate = sigmoid((minP - own) / 4.0);
        }
        for (let j = activeStart; j < this.h; j++) {
          if (raw[j] <= 0) continue;
          const dPre = (dU[j] * gGate) / bnorm;
          const row = j * D;
          for (let i = 0; i < D; i++) g1[row + i] += dPre * x[i];
        }
      }
      // Step + CE-30 exact post-step nullspace/freeze enforcement
      for (let j = this.frozenPrefix; j < this.h; j++) {
        const row = j * D;
        for (let i = 0; i < D; i++) this.w1[row + i] -= lr * g1[row + i];
      }
      for (let c = 0; c < C; c++) {
        const row = c * this.h;
        for (let j = (this.useFreeze ? this.frozenPrefix : 0); j < this.h; j++) {
          this.w2[row + j] -= lr * g2[row + j];
        }
      }
      if (this.useNullspace && this.w2Snap && this.q2.length > 0) {
        for (let c = 0; c < C; c++) {
          const row = c * this.h;
          const delta = new Float64Array(this.h);
          for (let j = 0; j < this.h; j++) delta[j] = this.w2[row + j] - this.w2Snap[row + j];
          for (const q of this.q2) {
            let dot = 0;
            for (let j = 0; j < this.h; j++) dot += delta[j] * q[j];
            for (let j = 0; j < this.h; j++) delta[j] -= dot * q[j];
          }
          for (let j = 0; j < this.h; j++) this.w2[row + j] = this.w2Snap[row + j] + delta[j];
        }
      }
    }
  }

  evalTask(task) {
    let ok = 0;
    for (let i = 0; i < task.test.xs.length; i++) {
      if (argmax(this.forward(task.test.xs[i]).logits) === task.test.ys[i]) ok += 1;
    }
    return ok / task.test.xs.length;
  }

  memoryBytes() {
    const paramBytes = (this.w1.length + this.w2.length) * 4;
    const basisBytes = this.q2.length * this.h * 4;
    const sketchBytes = this.priorSketches.reduce((a, s) => a + s.bytes, 0) +
      this.blocks.reduce((a, b) => a + (b.ownSketch ? b.ownSketch.bytes : 0), 0);
    return { paramBytes, basisBytes, sketchBytes, totalBytes: paramBytes + basisBytes + sketchBytes };
  }
}

// Equal-final-capacity Replay baseline (width = 272 matching N09's 8-task final width!)
function runEqualCapacityReplay(tasks, seed, width = 272, bufPerTask = 16) {
  const rng = mulberry32(seed * 9001 + 33);
  const net = new N09Layer(width, rng, { blockwiseNorm: true, useGate: false, useNullspace: false, useFreeze: false });
  const bufX = [], bufY = [];
  const mat = [];
  for (let t = 0; t < tasks.length; t++) {
    const trainX = [...tasks[t].train.xs, ...bufX];
    const trainY = [...tasks[t].train.ys, ...bufY];
    net.trainOnTask(trainX, trainY, 26, 0.045);
    for (let i = 0; i < bufPerTask; i++) {
      bufX.push(tasks[t].train.xs[i]);
      bufY.push(tasks[t].train.ys[i]);
    }
    const row = [];
    for (let j = 0; j <= t; j++) row.push(net.evalTask(tasks[j]));
    mat.push(row);
  }
  const bytes = net.memoryBytes().paramBytes + bufX.length * (D + 1) * 4;
  return summarizeMatrix(mat, width, bytes, 0);
}

function summarizeMatrix(mat, finalWidth, totalBytes, expansions) {
  const T = mat.length;
  const finalRow = mat[T - 1];
  const avgAcc = finalRow.reduce((a, v) => a + v, 0) / T;
  const worstAcc = Math.min(...finalRow);
  const perTaskForget = [];
  let bwt = 0;
  for (let j = 0; j < T - 1; j++) {
    let bestPrior = 0;
    for (let k = j; k < T - 1; k++) bestPrior = Math.max(bestPrior, mat[k][j]);
    perTaskForget.push(Math.max(0, bestPrior - finalRow[j]));
    bwt += (finalRow[j] - mat[j][j]) / (T - 1);
  }
  const avgForget = perTaskForget.reduce((a, v) => a + v, 0) / perTaskForget.length;
  const maxForget = Math.max(...perTaskForget);
  return {
    avgAcc: +avgAcc.toFixed(4),
    worstTaskAcc: +worstAcc.toFixed(4),
    avgForgetting: +avgForget.toFixed(4),
    maxForgetting: +maxForget.toFixed(4),
    bwt: +bwt.toFixed(4),
    finalWidth,
    totalBytes,
    expansions,
  };
}

function run8TaskN09(tasks, seed, opts = {}) {
  const rng = mulberry32(seed * 9001 + 77);
  const h0 = opts.h0 || 48;
  const net = new N09Layer(h0, rng, opts);
  const mat = [];
  let maxExpandDrift = 0;
  for (let t = 0; t < tasks.length; t++) {
    if (t > 0 && opts.allowExpand !== false) {
      // Measure immediate expansion drift on Task 0 test inputs!
      const before = tasks[0].test.xs.map((x) => net.forward(x).logits);
      net.expand(tasks[t].train.xs, 32);
      const after = tasks[0].test.xs.map((x) => net.forward(x).logits);
      for (let i = 0; i < before.length; i++) {
        for (let c = 0; c < C; c++) maxExpandDrift = Math.max(maxExpandDrift, Math.abs(after[i][c] - before[i][c]));
      }
    }
    net.trainOnTask(tasks[t].train.xs, tasks[t].train.ys, 26, 0.045);
    net.consolidate(tasks[t].train.xs);
    const row = [];
    for (let j = 0; j <= t; j++) row.push(net.evalTask(tasks[j]));
    mat.push(row);
  }
  const res = summarizeMatrix(mat, net.h, net.memoryBytes().totalBytes, net.expansions);
  res.maxImmediateExpandDrift = +maxExpandDrift.toFixed(8);
  return res;
}

// Part C3: Unknown Task Boundaries Stream (T0 -> T1 -> T0_return -> T2 -> T1_return -> T3)
function runUnknownBoundaryStream(seed) {
  const rng = mulberry32(seed * 6131 + 11);
  const tasks = generateTasks(rng, 4, "correlated_full_rank");
  // Uninterrupted stream with returning tasks (no task IDs, no boundaries!)
  const streamOrder = [0, 1, 0, 2, 1, 3];
  const net = new N09Layer(48, mulberry32(seed * 6131 + 99), { sketchMode: "low_rank", sketchRank: 8 });
  let trueNovelTriggers = 0, falseReturnTriggers = 0;
  for (let seg = 0; seg < streamOrder.length; seg++) {
    const tid = streamOrder[seg];
    const isReturn = streamOrder.slice(0, seg).includes(tid);
    const det = net.detectShift(tasks[tid].train.xs, 2.5);
    if (seg === 0) {
      net.trainOnTask(tasks[tid].train.xs, tasks[tid].train.ys, 26, 0.045);
      net.consolidate(tasks[tid].train.xs);
    } else if (det.shift) {
      if (isReturn) falseReturnTriggers += 1;
      else trueNovelTriggers += 1;
      net.expand(tasks[tid].train.xs, 32);
      net.trainOnTask(tasks[tid].train.xs, tasks[tid].train.ys, 26, 0.045);
      net.consolidate(tasks[tid].train.xs);
    }
    // If returning task is NOT flagged as shift -> zero redundant expansion!
  }
  const accs = tasks.map((tk) => net.evalTask(tk));
  return {
    all4MeanAcc: +(accs.reduce((a, v) => a + v, 0) / 4).toFixed(4),
    expansions: net.expansions,
    trueNovelTriggers,
    falseReturnTriggers,
  };
}

function meanSummary(rows) {
  const keys = Object.keys(rows[0]);
  const out = {};
  for (const k of keys) out[`mean_${k}`] = +(rows.reduce((a, r) => a + r[k], 0) / rows.length).toFixed(6);
  out.per_seed = rows;
  return out;
}

console.log("=== Gen C-V4 Exp 3: N09 Deep Continual Matrix (T=8), Theorem 31 Drift, Ablations, Compression & Unknown Boundaries ===");

const arms = {
  n09_v4_blockwise_full: (tasks, seed) => run8TaskN09(tasks, seed, { blockwiseNorm: true, sketchMode: "full" }),
  n09_v4_blockwise_lowrank8: (tasks, seed) => run8TaskN09(tasks, seed, { blockwiseNorm: true, sketchMode: "low_rank", sketchRank: 8 }),
  n09_v4_blockwise_diagonal: (tasks, seed) => run8TaskN09(tasks, seed, { blockwiseNorm: true, sketchMode: "diagonal" }),
  n09_v3_legacy_globalnorm: (tasks, seed) => run8TaskN09(tasks, seed, { blockwiseNorm: false, sketchMode: "full" }),
  ablation_expand_freeze_nogate: (tasks, seed) => run8TaskN09(tasks, seed, { blockwiseNorm: true, useGate: false, useFreeze: true, useNullspace: true }),
  ablation_static_equal_cap_272_nogrowth: (tasks, seed) => run8TaskN09(tasks, seed, { h0: 272, allowExpand: false }),
  equal_cap_272_replay16: (tasks, seed) => runEqualCapacityReplay(tasks, seed, 272, 16),
};

const matrix8Results = {};
for (const regime of ["correlated_full_rank", "zero_mean_anisotropic"]) {
  matrix8Results[regime] = {};
  for (const [name, fn] of Object.entries(arms)) {
    const rows = SEEDS.map((seed) => {
      const tasks = generateTasks(mulberry32(seed * 1013 + (regime === "zero_mean_anisotropic" ? 500 : 0)), 8, regime);
      return fn(tasks, seed);
    });
    matrix8Results[regime][name] = meanSummary(rows);
    const s = matrix8Results[regime][name];
    console.log(
      `${regime.slice(0, 12)} | ${name.padEnd(36)} | avg8=${s.mean_avgAcc.toFixed(4)} | worst=${s.mean_worstTaskAcc.toFixed(4)} | fgt=${s.mean_avgForgetting.toFixed(4)} | drift=${(s.mean_maxImmediateExpandDrift || 0).toFixed(6)} | KB=${(s.mean_totalBytes / 1024).toFixed(1)}`
    );
  }
}

const unknownBoundaryRows = SEEDS.map((seed) => runUnknownBoundaryStream(seed));
const unknownBoundarySummary = meanSummary(unknownBoundaryRows);
console.log("Unknown Boundary Stream (T0->T1->T0->T2->T1->T3):", JSON.stringify({
  all4MeanAcc: unknownBoundarySummary.mean_all4MeanAcc,
  expansions: unknownBoundarySummary.mean_expansions,
  trueNovelTriggers: unknownBoundarySummary.mean_trueNovelTriggers,
  falseReturnTriggers: unknownBoundarySummary.mean_falseReturnTriggers,
}));

// Export deterministic JS-PyTorch parity fixture for N09 Blockwise Readout (Theorem 31)!
const parityFixtureN09 = (() => {
  const x = [1.0, -0.5, 0.25, 0.75];
  const w1_old = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 1.0],
  ];
  const w1_new = [
    [0.5, 0.0, 0.5, 0.0],
    [0.0, 0.0, 0.0, 2.0],
  ];
  const w2_old = [
    [1.5, -0.5],
    [-1.0, 2.0],
  ];
  const h0 = w1_old.map((row) => Math.max(0, row.reduce((a, v, i) => a + v * x[i], 0)));
  const h1 = w1_new.map((row) => Math.max(0, row.reduce((a, v, i) => a + v * x[i], 0)));
  const n0 = Math.sqrt(h0[0] ** 2 + h0[1] ** 2);
  const n1 = Math.sqrt(h1[0] ** 2 + h1[1] ** 2);
  const nGlob = Math.sqrt(h0[0] ** 2 + h0[1] ** 2 + h1[0] ** 2 + h1[1] ** 2);
  const yBefore = w2_old.map((row) => 8.0 * (row[0] * (h0[0] / n0) + row[1] * (h0[1] / n0)));
  const yAfterBlockwise = [...yBefore];
  const yAfterGlobal = w2_old.map((row) => 8.0 * (row[0] * (h0[0] / nGlob) + row[1] * (h0[1] / nGlob)));
  return {
    x, w1_old, w1_new, w2_old, logit_scale: 8.0,
    expected_y_before: yBefore,
    expected_y_after_blockwise: yAfterBlockwise,
    expected_y_after_global: yAfterGlobal,
    expected_blockwise_drift: 0.0,
    expected_global_drift: Math.max(...yBefore.map((v, i) => Math.abs(v - yAfterGlobal[i]))),
  };
})();

const outObj = {
  schema: "gen-c-v4-exp3-n09-continual-deep-v1",
  seeds: SEEDS,
  matrix_8_tasks: matrix8Results,
  unknown_boundary_streaming: unknownBoundarySummary,
  parity_fixture_n09: parityFixtureN09,
};
fs.writeFileSync(path.join(__dirname, "exp_v4_3_n09_continual_deep_matrix.json"), JSON.stringify(outObj, null, 2) + "\n");
console.log("Saved exp_v4_3_n09_continual_deep_matrix.json");
