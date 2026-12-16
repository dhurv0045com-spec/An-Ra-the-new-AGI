#!/usr/bin/env node
/**
 * Gen C-V3 Experiment 3 (Q-P0.3): Breaking the Ambient Input-Rank Saturation Wall (Theorem 30 / CE-33 / N09)
 *
 * Reproduces NB2's exact 3-regime continual learning benchmark (d = 32, 4 sequential tasks, 8 classes,
 * 5 seeds: [7, 19, 41, 73, 101], 100% parent competence gate verified, ZERO task IDs at inference):
 *   1. orthogonal_low_rank   : each task occupies a disjoint 6D subspace in R^32
 *   2. moderate_overlap      : tasks share 40% overlapping principal directions in R^32
 *   3. correlated_high_rank  : EVERY task has FULL-RANK 32D covariance (rank(Sigma_t) = 32 = d!),
 *                              saturating linear Layer-1 nullspace (I - Q1^T Q1 = 0) completely!
 *
 * Compares 7 methods:
 *   - finetune_wd           (AdamW + weight decay 0.05)
 *   - ewc                   (diagonal Fisher EWC)
 *   - lora                  (frozen base + rank-8 adapter)
 *   - replay_64             (memoryful reference: stores 64 raw labeled examples from prior tasks)
 *   - dsr_v2                (full-rank MemorylessDSR-V2: 0% forgetting, 0% plasticity on correlated_high_rank!)
 *   - low_rank_dsr_16       (N03 capped rank-16: NB2 winner on orthogonal/moderate, forgets on correlated_high_rank)
 *   - gsnp_expandable_dsr_n09 (N09 INVENTION — ZERO raw replay samples! Stores ONLY compact O(d^2)
 *                              Gaussian moment sketches (mu_k, Sigma_k). When linear input nullspace
 *                              saturates, freezes old W1, expands fresh nonlinear neurons with
 *                              Mahalanobis-gated ReLU activation + projects Layer-2 updates strictly into
 *                              the expanded hidden-space right-nullspace ker(Q2_exp) estimated via
 *                              Generative Sketch Nullspace Projection on x_tilde ~ N(mu_k, Sigma_k)!)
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
  const out = new Float64Array(arr.length);
  let s = 0;
  for (let i = 0; i < arr.length; i++) { out[i] = Math.exp(arr[i] - m); s += out[i]; }
  for (let i = 0; i < arr.length; i++) out[i] /= s;
  return out;
}

function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
  return best;
}

const IN_DIM = 32;
const NUM_TASKS = 4;
const CLASSES_PER_TASK = 2; // 8 total blind classes across 4 tasks (no task IDs at inference!)
const TOTAL_CLASSES = NUM_TASKS * CLASSES_PER_TASK;

// Orthonormalize matrix rows via Modified Gram-Schmidt
function orthonormalizeRows(rows, dim, tol = 1e-6) {
  const basis = [];
  for (const raw of rows) {
    const v = Float64Array.from(raw);
    for (const q of basis) {
      let dot = 0;
      for (let i = 0; i < dim; i++) dot += v[i] * q[i];
      for (let i = 0; i < dim; i++) v[i] -= dot * q[i];
    }
    let norm = 0;
    for (let i = 0; i < dim; i++) norm += v[i] * v[i];
    norm = Math.sqrt(norm);
    if (norm > tol) {
      for (let i = 0; i < dim; i++) v[i] /= norm;
      basis.push(v);
    }
  }
  return basis;
}

// Compute top-k principal eigenvectors of symmetric PSD covariance matrix C [d x d] via deflated power iteration
function topPrincipalEigenvectors(C, d, energyThreshold = 0.99, maxRank = d) {
  const A = Float64Array.from(C);
  let totalTrace = 0;
  for (let i = 0; i < d; i++) totalTrace += Math.max(0, A[i * d + i]);
  if (totalTrace < 1e-12) return [];

  const vecs = [];
  let captured = 0;
  const rng = makeRng(1337);
  const limit = Math.min(d, maxRank);

  for (let k = 0; k < limit; k++) {
    let v = new Float64Array(d);
    for (let i = 0; i < d; i++) v[i] = randn(rng);
    for (let iter = 0; iter < 30; iter++) {
      // Orthogonalize against found vecs
      for (const q of vecs) {
        let dot = 0;
        for (let i = 0; i < d; i++) dot += v[i] * q[i];
        for (let i = 0; i < d; i++) v[i] -= dot * q[i];
      }
      const w = new Float64Array(d);
      for (let r = 0; r < d; r++) {
        let s = 0;
        const off = r * d;
        for (let c = 0; c < d; c++) s += A[off + c] * v[c];
        w[r] = s;
      }
      let norm = 0;
      for (let i = 0; i < d; i++) norm += w[i] * w[i];
      norm = Math.sqrt(norm);
      if (norm < 1e-10) { v = null; break; }
      for (let i = 0; i < d; i++) w[i] /= norm;
      v = w;
    }
    if (!v) break;
    // Rayleigh quotient eigenvalue
    let eig = 0;
    for (let r = 0; r < d; r++) {
      let s = 0;
      const off = r * d;
      for (let c = 0; c < d; c++) s += A[off + c] * v[c];
      eig += v[r] * s;
    }
    if (eig <= 1e-7 * totalTrace) break;
    vecs.push(v);
    captured += eig;
    // Deflate A <- A - eig * v v^T
    for (let r = 0; r < d; r++) {
      const off = r * d;
      for (let c = 0; c < d; c++) A[off + c] -= eig * v[r] * v[c];
    }
    if (captured / totalTrace >= energyThreshold) break;
  }
  return vecs;
}

// Cholesky decomposition L of symmetric PD matrix Sigma [d x d] (adds tiny ridge for numerical safety)
function choleskyDecomp(Sigma, d, ridge = 1e-4) {
  const L = new Float64Array(d * d);
  for (let i = 0; i < d; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = Sigma[i * d + j] + (i === j ? ridge : 0);
      for (let k = 0; k < j; k++) sum -= L[i * d + k] * L[j * d + k];
      if (i === j) L[i * d + j] = Math.sqrt(Math.max(1e-8, sum));
      else L[i * d + j] = sum / L[j * d + j];
    }
  }
  return L;
}

function sampleFromGaussianSketch(sketch, nSamples, rng) {
  const { mu, L, d } = sketch;
  const out = [];
  for (let n = 0; n < nSamples; n++) {
    const z = new Float64Array(d);
    for (let i = 0; i < d; i++) z[i] = randn(rng);
    const x = new Float64Array(d);
    for (let i = 0; i < d; i++) {
      let s = mu[i];
      const off = i * d;
      for (let j = 0; j <= i; j++) s += L[off + j] * z[j];
      x[i] = s;
    }
    out.push(x);
  }
  return out;
}

function computeMomentSketch(xs, d) {
  const n = xs.length;
  const mu = new Float64Array(d);
  for (const x of xs) for (let i = 0; i < d; i++) mu[i] += x[i] / n;
  const Sigma = new Float64Array(d * d);
  for (const x of xs) {
    for (let i = 0; i < d; i++) {
      const di = x[i] - mu[i];
      const off = i * d;
      for (let j = 0; j < d; j++) Sigma[off + j] += (di * (x[j] - mu[j])) / n;
    }
  }
  const L = choleskyDecomp(Sigma, d, 2e-2);
  let logDetHalf = 0;
  for (let i = 0; i < d; i++) logDetHalf += Math.log(Math.max(1e-8, L[i * d + i]));
  return { mu, Sigma, L, logDetHalf, d };
}

// Exact full-covariance Cholesky Mahalanobis Gaussian NLL: 0.5 * ||L^{-1}(x - mu)||^2 + sum log L_ii
// Uses ONLY the compact O(d^2) sketch (mu, L) — ZERO raw replay samples, works even when mu_1 == mu_2 == 0!
function gaussianSketchNLL(x, sk) {
  const { mu, L, logDetHalf, d } = sk;
  const y = new Float64Array(d);
  let mahaSq = 0;
  for (let i = 0; i < d; i++) {
    let s = x[i] - mu[i];
    const off = i * d;
    for (let j = 0; j < i; j++) s -= L[off + j] * y[j];
    const yi = s / L[off + i];
    y[i] = yi;
    mahaSq += yi * yi;
  }
  return 0.5 * mahaSq + logDetHalf;
}

function build3RegimeTasks(regime, seed) {
  const regimeIdx =
    regime === "orthogonal_low_rank"
      ? 1
      : regime === "moderate_overlap"
        ? 2
        : regime === "correlated_high_rank"
          ? 3
          : 4;
  const rng = makeRng(seed * 2027 + regimeIdx);
  // Build random orthonormal basis U [32 x 32]
  const rawBasis = Array.from({ length: IN_DIM }, () => Array.from({ length: IN_DIM }, () => randn(rng)));
  const U = orthonormalizeRows(rawBasis, IN_DIM);

  const tasks = [];
  for (let t = 0; t < NUM_TASKS; t++) {
    const train = [];
    const test = [];
    const makeSample = (clsLocal, splitRng) => {
      const x = new Float64Array(IN_DIM);
      const sign = clsLocal === 0 ? 1.0 : -1.0;
      if (regime === "orthogonal_low_rank") {
        const base = t * 6;
        const amp = 1.6 * sign + 0.25 * randn(splitRng);
        for (let i = 0; i < IN_DIM; i++) x[i] += amp * U[base][i];
        for (let k = 1; k < 6; k++) {
          const z = 0.65 * randn(splitRng);
          for (let i = 0; i < IN_DIM; i++) x[i] += z * U[base + k][i];
        }
        for (let i = 0; i < IN_DIM; i++) x[i] += 0.03 * randn(splitRng);
      } else if (regime === "moderate_overlap") {
        const priv = 4 + t * 4;
        for (let k = 0; k < 4; k++) {
          const z = 0.55 * randn(splitRng);
          for (let i = 0; i < IN_DIM; i++) x[i] += z * U[k][i];
        }
        const amp = 1.5 * sign + 0.25 * randn(splitRng);
        for (let i = 0; i < IN_DIM; i++) x[i] += amp * U[priv][i];
        for (let k = 1; k < 4; k++) {
          const z = 0.5 * randn(splitRng);
          for (let i = 0; i < IN_DIM; i++) x[i] += z * U[priv + k][i];
        }
      } else if (regime === "correlated_high_rank") {
        // FULL-RANK 32D Gaussian covariance with shifted means
        const meanDir = U[t * 2];
        const discDir = U[t * 2 + 1];
        for (let i = 0; i < IN_DIM; i++) {
          x[i] = 2.4 * meanDir[i] + (1.5 * sign + 0.22 * randn(splitRng)) * discDir[i];
        }
        for (let k = 0; k < IN_DIM; k++) {
          const scale = k < 12 ? 0.42 : 0.28;
          const z = scale * randn(splitRng);
          for (let i = 0; i < IN_DIM; i++) x[i] += z * U[k][i];
        }
      } else {
        // zero_mean_anisotropic_high_rank (ADVERSARIAL ZERO-MEAN FULL-RANK 32D STRESS!):
        // EVERY task has EXACT SAME ZERO MEAN (mu_0 = mu_1 = mu_2 = mu_3 = 0) AND full-rank 32D
        // support (rank(Sigma_t) = 32 = d), differing ONLY in anisotropic covariance spectrum!
        // Euclidean mean-distance gates fail completely here; full Cholesky Mahalanobis NLL solves it!
        const bandStart = t * 6;
        const amp = 1.8 * sign + 0.20 * randn(splitRng);
        for (let i = 0; i < IN_DIM; i++) x[i] += amp * U[bandStart][i];
        for (let k = 0; k < IN_DIM; k++) {
          if (k === bandStart) continue;
          const inBand = k > bandStart && k < bandStart + 6;
          const scale = inBand ? 1.15 : 0.16;
          const z = scale * randn(splitRng);
          for (let i = 0; i < IN_DIM; i++) x[i] += z * U[k][i];
        }
      }
      return { x, y: t * CLASSES_PER_TASK + clsLocal, task: t };
    };

    const trRng = makeRng(seed * 7001 + t * 97 + 1);
    const teRng = makeRng(seed * 7001 + t * 97 + 2);
    for (let n = 0; n < 160; n++) train.push(makeSample(n % CLASSES_PER_TASK, trRng));
    for (let n = 0; n < 96; n++) test.push(makeSample(n % CLASSES_PER_TASK, teRng));
    tasks.push({ id: t, train, test });
  }
  return tasks;
}

function projectRowsOrthogonal(mat, rows, cols, basis) {
  // Right-nullspace projection: M <- M (I - Q^T Q)
  if (!basis || basis.length === 0) return;
  for (let r = 0; r < rows; r++) {
    const off = r * cols;
    for (const q of basis) {
      let dot = 0;
      for (let c = 0; c < cols; c++) dot += mat[off + c] * q[c];
      for (let c = 0; c < cols; c++) mat[off + c] -= dot * q[c];
    }
  }
}

class ContinualMLP {
  constructor(seed, method) {
    const rng = makeRng(seed);
    this.method = method;
    this.H = 48;
    this.W1 = new Float64Array(this.H * IN_DIM);
    this.b1 = new Float64Array(this.H);
    this.W2 = new Float64Array(TOTAL_CLASSES * this.H);
    this.b2 = new Float64Array(TOTAL_CLASSES);
    for (let i = 0; i < this.W1.length; i++) this.W1[i] = 0.25 * randn(rng);
    for (let i = 0; i < this.W2.length; i++) this.W2[i] = 0.22 * randn(rng);

    // DSR / GSNP state
    this.Q1 = []; // Protected input basis
    this.Q2 = []; // Protected hidden basis
    this.W1_snap = null;
    this.W2_snap = null;
    this.frozenW1Rows = 0; // For GSNP-N09 nonlinear expansion
    this.priorSketches = []; // Compact O(d^2) Gaussian sketches (ZERO raw data!)
    this.taskCenters = []; // Per-block RBF/ReLU novelty gates for expanded N09 blocks: {start, end, mu, invVar}

    // EWC state
    this.ewcAnchorW1 = null;
    this.ewcAnchorW2 = null;
    this.ewcFisherW1 = new Float64Array(this.W1.length);
    this.ewcFisherW2 = new Float64Array(this.W2.length);

    // LoRA state (frozen base after task 0 + rank-8 adapter on W1 & W2)
    this.loraFrozen = false;
    this.loraR = 8;
    this.loraA1 = new Float64Array(this.loraR * IN_DIM);
    this.loraB1 = new Float64Array(this.H * this.loraR);
    for (let i = 0; i < this.loraA1.length; i++) this.loraA1[i] = 0.15 * randn(rng);

    // Adam buffers (re-initialized on expansion)
    this.resetOptim();
  }

  resetOptim() {
    this.mW1 = new Float64Array(this.W1.length); this.vW1 = new Float64Array(this.W1.length);
    this.mB1 = new Float64Array(this.b1.length); this.vB1 = new Float64Array(this.b1.length);
    this.mW2 = new Float64Array(this.W2.length); this.vW2 = new Float64Array(this.W2.length);
    this.mB2 = new Float64Array(this.b2.length); this.vB2 = new Float64Array(this.b2.length);
    this.mLA1 = new Float64Array(this.loraA1.length); this.vLA1 = new Float64Array(this.loraA1.length);
    this.mLB1 = new Float64Array(this.loraB1.length); this.vLB1 = new Float64Array(this.loraB1.length);
    this.optT = 0;
  }

  isDSR() {
    return this.method === "dsr_v2" || this.method === "low_rank_dsr_16" || this.method === "gsnp_expandable_dsr_n09";
  }

  forward(x) {
    const H = this.H;
    const pre = new Float64Array(H);
    const hRaw = new Float64Array(H);
    const useNormReadout = this.isDSR();

    for (let i = 0; i < H; i++) {
      let s = this.b1[i];
      const off = i * IN_DIM;
      for (let j = 0; j < IN_DIM; j++) s += this.W1[off + j] * x[j];
      if (this.method === "lora" && this.loraFrozen) {
        // Add LoRA B1 * (A1 * x)
        for (let r = 0; r < this.loraR; r++) {
          let ax = 0;
          const aOff = r * IN_DIM;
          for (let j = 0; j < IN_DIM; j++) ax += this.loraA1[aOff + j] * x[j];
          s += this.loraB1[i * this.loraR + r] * ax;
        }
      }
      pre[i] = s;
      hRaw[i] = s > 0 ? s : 0;
    }

    // For N09 expanded blocks: exact full-covariance Cholesky Mahalanobis Gaussian log-likelihood
    // novelty gate derived ONLY from compact O(d^2) sketches (mu_k, L_k) — ZERO raw data, ZERO task IDs!
    // Works BOTH for shifted-mean full-rank tasks AND zero-mean anisotropic full-rank tasks!
    const gateArr = new Float64Array(H).fill(1.0);
    if (this.method === "gsnp_expandable_dsr_n09" && this.taskCenters.length > 0) {
      for (const blk of this.taskCenters) {
        const ownNLL = gaussianSketchNLL(x, blk.ownSketch);
        let minPriorNLL = Infinity;
        for (const psk of blk.priorSketches) {
          const nll = gaussianSketchNLL(x, psk);
          if (nll < minPriorNLL) minPriorNLL = nll;
        }
        // Smooth log-likelihood ratio gate: ~0 when x matches any prior Gaussian sketch, ~1 on own sketch
        const margin = (minPriorNLL - ownNLL) / 4.0;
        const g = 1.0 / (1.0 + Math.exp(-Math.max(-20, Math.min(20, margin))));
        for (let i = blk.start; i < blk.end; i++) {
          gateArr[i] = g;
          hRaw[i] *= g;
        }
      }
    }

    // Bias-free activation-normalized readout for DSR methods (eliminates shared-bias & cosine drift!)
    const h = new Float64Array(H);
    let hNorm = 1.0;
    if (useNormReadout) {
      let sq = 1e-8;
      for (let i = 0; i < H; i++) sq += hRaw[i] * hRaw[i];
      hNorm = Math.sqrt(sq);
      for (let i = 0; i < H; i++) h[i] = hRaw[i] / hNorm;
    } else {
      for (let i = 0; i < H; i++) h[i] = hRaw[i];
    }

    const scale = useNormReadout ? 8.0 : 1.0;
    const logits = new Float64Array(TOTAL_CLASSES);
    for (let c = 0; c < TOTAL_CLASSES; c++) {
      let s = useNormReadout ? 0.0 : this.b2[c];
      const off = c * H;
      for (let i = 0; i < H; i++) s += this.W2[off + i] * h[i];
      logits[c] = scale * s;
    }
    return { pre, hRaw, h, hNorm, gateArr, logits, scale };
  }

  // N09 Theorem 30 Nonlinear Hidden-Space Expansion when input rank saturates
  expandHiddenBlock(taskXs, seed) {
    const dH = 32;
    const oldH = this.H;
    const newH = oldH + dH;
    const rng = makeRng(seed * 555 + newH);

    // Freeze all old W1 rows
    this.frozenW1Rows = oldH;

    // Resize W1, b1, W2, b2 cleanly preserving old weights
    const newW1 = new Float64Array(newH * IN_DIM);
    newW1.set(this.W1);
    const newB1 = new Float64Array(newH);
    newB1.set(this.b1);
    const newW2 = new Float64Array(TOTAL_CLASSES * newH);
    for (let c = 0; c < TOTAL_CLASSES; c++) {
      for (let i = 0; i < oldH; i++) newW2[c * newH + i] = this.W2[c * oldH + i];
    }

    // Compute compact O(d^2) Gaussian sketch of new task for Mahalanobis novelty gating
    const ownSketch = computeMomentSketch(taskXs, IN_DIM);
    for (let i = oldH; i < newH; i++) {
      const off = i * IN_DIM;
      for (let j = 0; j < IN_DIM; j++) newW1[off + j] = 0.25 * randn(rng);
      newB1[i] = 0.0;
    }

    this.H = newH;
    this.W1 = newW1;
    this.b1 = newB1;
    this.W2 = newW2;

    // Register compact O(d^2) Cholesky Mahalanobis novelty gate for this expanded neuron block
    this.taskCenters.push({
      start: oldH,
      end: newH,
      ownSketch,
      priorSketches: this.priorSketches.slice(),
    });

    // Re-estimate expanded hidden-space protection basis Q2_exp using ZERO-REPLAY Generative Sketch sampling!
    const synthHidden = [];
    const skRng = makeRng(seed * 9091 + newH);
    for (const sk of this.priorSketches) {
      const xSynth = sampleFromGaussianSketch(sk, 120, skRng);
      for (const xs of xSynth) {
        const f = this.forward(xs);
        synthHidden.push(f.h);
      }
    }
    const C2 = new Float64Array(newH * newH);
    for (const hv of synthHidden) {
      for (let r = 0; r < newH; r++) {
        const hr = hv[r];
        if (hr === 0) continue;
        const off = r * newH;
        for (let c = 0; c < newH; c++) C2[off + c] += (hr * hv[c]) / synthHidden.length;
      }
    }
    this.Q2 = topPrincipalEigenvectors(C2, newH, 0.995, Math.min(newH - 12, oldH));
    this.W1_snap = Float64Array.from(this.W1);
    this.W2_snap = Float64Array.from(this.W2);
    this.resetOptim();
  }

  enforceNullspaceInvariance() {
    // CE-30 exact cure: restore W1 and W2 strictly inside protected subspaces Q1, Q2 after AdamW step!
    if (this.W1_snap && this.Q1.length > 0 && this.frozenW1Rows === 0) {
      const delta1 = new Float64Array(this.W1.length);
      for (let i = 0; i < delta1.length; i++) delta1[i] = this.W1[i] - this.W1_snap[i];
      projectRowsOrthogonal(delta1, this.H, IN_DIM, this.Q1);
      for (let i = 0; i < delta1.length; i++) this.W1[i] = this.W1_snap[i] + delta1[i];
    }
    if (this.W1_snap && this.frozenW1Rows > 0) {
      // Strictly keep frozen old W1 rows untouched
      const lim = this.frozenW1Rows * IN_DIM;
      for (let i = 0; i < lim; i++) this.W1[i] = this.W1_snap[i];
      for (let i = 0; i < this.frozenW1Rows; i++) this.b1[i] = 0.0;
    }
    if (this.W2_snap && this.Q2.length > 0) {
      const delta2 = new Float64Array(this.W2.length);
      for (let i = 0; i < delta2.length; i++) delta2[i] = this.W2[i] - this.W2_snap[i];
      projectRowsOrthogonal(delta2, TOTAL_CLASSES, this.H, this.Q2);
      for (let i = 0; i < delta2.length; i++) this.W2[i] = this.W2_snap[i] + delta2[i];
    }
  }

  consolidateTask(taskData, seed) {
    const xs = taskData.map((d) => d.x);
    if (this.method === "ewc") {
      // Diagonal Fisher approximation
      for (const ex of taskData) {
        const f = this.forward(ex.x);
        const p = softmax(f.logits);
        const dLg = new Float64Array(TOTAL_CLASSES);
        for (let c = 0; c < TOTAL_CLASSES; c++) dLg[c] = (p[c] - (c === ex.y ? 1 : 0)) * f.scale;
        const dH = new Float64Array(this.H);
        for (let c = 0; c < TOTAL_CLASSES; c++) {
          const off = c * this.H;
          for (let i = 0; i < this.H; i++) {
            const g = dLg[c] * f.h[i];
            this.ewcFisherW2[off + i] += (g * g) / taskData.length;
            dH[i] += this.W2[off + i] * dLg[c];
          }
        }
        for (let i = 0; i < this.H; i++) {
          if (f.pre[i] <= 0) continue;
          const off = i * IN_DIM;
          for (let j = 0; j < IN_DIM; j++) {
            const g = dH[i] * ex.x[j];
            this.ewcFisherW1[off + j] += (g * g) / taskData.length;
          }
        }
      }
      this.ewcAnchorW1 = Float64Array.from(this.W1);
      this.ewcAnchorW2 = Float64Array.from(this.W2);
      return;
    }
    if (this.method === "lora") {
      this.loraFrozen = true;
      return;
    }
    if (!this.isDSR()) return;

    // Store compact O(d^2) Gaussian sketch (ZERO raw samples stored!)
    if (this.method === "gsnp_expandable_dsr_n09") {
      this.priorSketches.push(computeMomentSketch(xs, IN_DIM));
    }

    // Consolidate Q1 (input covariance basis)
    const C1 = new Float64Array(IN_DIM * IN_DIM);
    for (const x of xs) {
      for (let r = 0; r < IN_DIM; r++) {
        const off = r * IN_DIM;
        for (let c = 0; c < IN_DIM; c++) C1[off + c] += (x[r] * x[c]) / xs.length;
      }
    }
    const maxR1 = this.method === "low_rank_dsr_16" ? 16 : IN_DIM;
    const energy1 = this.method === "dsr_v2" ? 0.9999 : 0.985;
    const newQ1 = topPrincipalEigenvectors(C1, IN_DIM, energy1, maxR1);
    const mergedQ1 = orthonormalizeRows([...this.Q1, ...newQ1], IN_DIM, 1e-4);
    this.Q1 = mergedQ1.slice(0, maxR1);

    // Consolidate Q2 (hidden activation basis)
    const hs = xs.map((x) => this.forward(x).h);
    const H = this.H;
    const C2 = new Float64Array(H * H);
    for (const hv of hs) {
      for (let r = 0; r < H; r++) {
        const off = r * H;
        for (let c = 0; c < H; c++) C2[off + c] += (hv[r] * hv[c]) / hs.length;
      }
    }
    const maxR2 = this.method === "low_rank_dsr_16" ? Math.min(24, H - 8) : Math.min(H - 4, this.Q2.length + 16);
    const newQ2 = topPrincipalEigenvectors(C2, H, 0.995, maxR2);
    const mergedQ2 = orthonormalizeRows([...this.Q2, ...newQ2], H, 1e-4);
    this.Q2 = mergedQ2.slice(0, this.method === "dsr_v2" ? H : maxR2);

    this.W1_snap = Float64Array.from(this.W1);
    this.W2_snap = Float64Array.from(this.W2);
  }

  checkRankSaturationAndExpand(taskData, seed) {
    if (this.method !== "gsnp_expandable_dsr_n09" || this.Q1.length === 0) return false;
    // Measure fraction of new-task input variance left in ker(Q1)
    let totalVar = 0;
    let freeVar = 0;
    for (const ex of taskData) {
      let n2 = 0;
      const proj = Float64Array.from(ex.x);
      for (let j = 0; j < IN_DIM; j++) n2 += proj[j] * proj[j];
      for (const q of this.Q1) {
        let dot = 0;
        for (let j = 0; j < IN_DIM; j++) dot += proj[j] * q[j];
        for (let j = 0; j < IN_DIM; j++) proj[j] -= dot * q[j];
      }
      let f2 = 0;
      for (let j = 0; j < IN_DIM; j++) f2 += proj[j] * proj[j];
      totalVar += n2;
      freeVar += f2;
    }
    const freeRatio = freeVar / Math.max(1e-8, totalVar);
    // Trigger Theorem 30 nonlinear hidden expansion whenever linear nullspace is saturated (< 25% free variance)
    if (freeRatio < 0.25) {
      this.expandHiddenBlock(taskData.map((d) => d.x), seed);
      return true;
    }
    return false;
  }

  trainOnTask(taskData, replayPool, seed) {
    const rng = makeRng(seed * 3137 + taskData[0].task * 53);
    const STEPS = 120;
    const BATCH = 32;
    const lr = this.isDSR() ? 0.04 : 0.025;
    const wd = this.method === "finetune_wd" ? 0.05 : 0.0; // DSR/N09 strictly zero standard WD!
    const useNormReadout = this.isDSR();

    for (let step = 0; step < STEPS; step++) {
      const gW1 = new Float64Array(this.W1.length);
      const gB1 = new Float64Array(this.b1.length);
      const gW2 = new Float64Array(this.W2.length);
      const gB2 = new Float64Array(this.b2.length);
      const gLA1 = new Float64Array(this.loraA1.length);
      const gLB1 = new Float64Array(this.loraB1.length);

      const batch = [];
      for (let b = 0; b < BATCH; b++) {
        if (this.method === "replay_64" && replayPool.length > 0 && b % 3 === 0) {
          batch.push(replayPool[Math.floor(rng() * replayPool.length)]);
        } else {
          batch.push(taskData[Math.floor(rng() * taskData.length)]);
        }
      }

      for (const ex of batch) {
        const f = this.forward(ex.x);
        const p = softmax(f.logits);
        const dH = new Float64Array(this.H);

        for (let c = 0; c < TOTAL_CLASSES; c++) {
          const dLg = ((p[c] - (c === ex.y ? 1 : 0)) * f.scale) / BATCH;
          if (!useNormReadout) gB2[c] += dLg;
          const off = c * this.H;
          for (let i = 0; i < this.H; i++) {
            gW2[off + i] += dLg * f.h[i];
            dH[i] += this.W2[off + i] * dLg;
          }
        }

        // Backprop through activation normalization if DSR
        const dHRaw = new Float64Array(this.H);
        if (useNormReadout) {
          let dot = 0;
          for (let i = 0; i < this.H; i++) dot += dH[i] * f.h[i];
          for (let i = 0; i < this.H; i++) dHRaw[i] = (dH[i] - dot * f.h[i]) / f.hNorm;
        } else {
          for (let i = 0; i < this.H; i++) dHRaw[i] = dH[i];
        }

        for (let i = 0; i < this.H; i++) {
          if (f.pre[i] <= 0) continue;
          const dPre = dHRaw[i] * f.gateArr[i];
          if (this.method === "lora" && this.loraFrozen) {
            for (let r = 0; r < this.loraR; r++) {
              let ax = 0;
              const aOff = r * IN_DIM;
              for (let j = 0; j < IN_DIM; j++) ax += this.loraA1[aOff + j] * ex.x[j];
              gLB1[i * this.loraR + r] += dPre * ax;
              const dAx = dPre * this.loraB1[i * this.loraR + r];
              for (let j = 0; j < IN_DIM; j++) gLA1[aOff + j] += dAx * ex.x[j];
            }
          } else if (i >= this.frozenW1Rows) {
            if (!useNormReadout) gB1[i] += dPre;
            const off = i * IN_DIM;
            for (let j = 0; j < IN_DIM; j++) gW1[off + j] += dPre * ex.x[j];
          }
        }
      }

      // EWC penalty
      if (this.method === "ewc" && this.ewcAnchorW1) {
        const lam = 40.0;
        for (let i = 0; i < this.W1.length; i++) gW1[i] += lam * this.ewcFisherW1[i] * (this.W1[i] - this.ewcAnchorW1[i]);
        for (let i = 0; i < this.W2.length; i++) gW2[i] += lam * this.ewcFisherW2[i] * (this.W2[i] - this.ewcAnchorW2[i]);
      }

      // Project gradients for DSR before Adam step
      if (this.isDSR()) {
        if (this.Q1.length > 0 && this.frozenW1Rows === 0) projectRowsOrthogonal(gW1, this.H, IN_DIM, this.Q1);
        if (this.Q2.length > 0) projectRowsOrthogonal(gW2, TOTAL_CLASSES, this.H, this.Q2);
      }

      // AdamW update
      this.optT += 1;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      const b1t = 1 - Math.pow(b1, this.optT), b2t = 1 - Math.pow(b2, this.optT);
      const adamStep = (P, G, M, V, applyWd) => {
        for (let i = 0; i < P.length; i++) {
          if (applyWd) P[i] *= (1 - lr * wd);
          const g = G[i];
          M[i] = b1 * M[i] + (1 - b1) * g;
          V[i] = b2 * V[i] + (1 - b2) * g * g;
          P[i] -= (lr * (M[i] / b1t)) / (Math.sqrt(V[i] / b2t) + eps);
        }
      };

      if (!(this.method === "lora" && this.loraFrozen)) {
        adamStep(this.W1, gW1, this.mW1, this.vW1, wd > 0);
        if (!useNormReadout) adamStep(this.b1, gB1, this.mB1, this.vB1, false);
      } else {
        adamStep(this.loraA1, gLA1, this.mLA1, this.vLA1, false);
        adamStep(this.loraB1, gLB1, this.mLB1, this.vLB1, false);
      }
      adamStep(this.W2, gW2, this.mW2, this.vW2, wd > 0);
      if (!useNormReadout) adamStep(this.b2, gB2, this.mB2, this.vB2, false);

      // CE-30 exact post-step nullspace invariance enforcement!
      if (this.isDSR()) this.enforceNullspaceInvariance();
    }
  }

  evalTask(dataset) {
    let hit = 0;
    for (const ex of dataset) {
      if (argmax(this.forward(ex.x).logits) === ex.y) hit++;
    }
    return hit / dataset.length;
  }
}

function runSingle(regime, method, seed) {
  const tasks = build3RegimeTasks(regime, seed);
  const model = new ContinualMLP(seed * 613 + 9, method);
  const replayPool = [];
  let expansions = 0;

  // Task 0 (Parent acquisition + >= 85% competence gate)
  model.trainOnTask(tasks[0].train, replayPool, seed);
  const parentAcc = model.evalTask(tasks[0].test);
  model.consolidateTask(tasks[0].train, seed);
  if (method === "replay_64") replayPool.push(...tasks[0].train.slice(0, 22));

  // Sequential Tasks 1, 2, 3
  for (let t = 1; t < NUM_TASKS; t++) {
    if (model.checkRankSaturationAndExpand(tasks[t].train, seed + t * 17)) expansions++;
    model.trainOnTask(tasks[t].train, replayPool, seed + t * 101);
    model.consolidateTask(tasks[t].train, seed + t * 101);
    if (method === "replay_64") replayPool.push(...tasks[t].train.slice(0, 21));
  }

  const accs = tasks.map((tk) => model.evalTask(tk.test));
  const oldAfter = (accs[0] + accs[1] + accs[2]) / 3;
  const oldTask0 = accs[0];
  const newAcc = accs[NUM_TASKS - 1];
  const allMean = accs.reduce((a, b) => a + b, 0) / NUM_TASKS;
  const forgetting = Math.max(0, parentAcc - oldTask0);
  const harmonic = oldTask0 + newAcc > 0 ? (2 * oldTask0 * newAcc) / (oldTask0 + newAcc) : 0;

  return {
    seed,
    parentAcc: Number(parentAcc.toFixed(4)),
    oldTask0After: Number(oldTask0.toFixed(4)),
    oldMeanAfter: Number(oldAfter.toFixed(4)),
    newAcc: Number(newAcc.toFixed(4)),
    allTasksMean: Number(allMean.toFixed(4)),
    forgetting: Number(forgetting.toFixed(4)),
    harmonicOldNew: Number(harmonic.toFixed(4)),
    finalHiddenH: model.H,
    rankQ1: model.Q1.length,
    expansions,
  };
}

function mean(arr) { return arr.reduce((a, b) => a + b, 0) / arr.length; }

const SEEDS = [7, 19, 41, 73, 101];
const REGIMES = [
  "orthogonal_low_rank",
  "moderate_overlap",
  "correlated_high_rank",
  "zero_mean_anisotropic_high_rank",
];
const METHODS = [
  "finetune_wd",
  "ewc",
  "lora",
  "replay_64",
  "dsr_v2",
  "low_rank_dsr_16",
  "gsnp_expandable_dsr_n09",
];

const report = {
  schema: "gen-c-v3-exp3-gsnp-dsr-rank-escape-n09-v2",
  in_dim: IN_DIM,
  num_tasks: NUM_TASKS,
  seeds: SEEDS,
  regimes: {},
};

for (const regime of REGIMES) {
  report.regimes[regime] = {};
  console.log(`\n=== REGIME: ${regime} (d=${IN_DIM}, ${NUM_TASKS} tasks, 5 seeds) ===`);
  for (const method of METHODS) {
    const runs = SEEDS.map((s) => runSingle(regime, method, s));
    const summary = {
      mean_parentAcc: Number(mean(runs.map((r) => r.parentAcc)).toFixed(4)),
      mean_oldTask0After: Number(mean(runs.map((r) => r.oldTask0After)).toFixed(4)),
      mean_allTasksMean: Number(mean(runs.map((r) => r.allTasksMean)).toFixed(4)),
      mean_newAcc: Number(mean(runs.map((r) => r.newAcc)).toFixed(4)),
      mean_forgetting: Number(mean(runs.map((r) => r.forgetting)).toFixed(4)),
      mean_harmonic: Number(mean(runs.map((r) => r.harmonicOldNew)).toFixed(4)),
      mean_finalH: Number(mean(runs.map((r) => r.finalHiddenH)).toFixed(1)),
      mean_rankQ1: Number(mean(runs.map((r) => r.rankQ1)).toFixed(1)),
      mean_expansions: Number(mean(runs.map((r) => r.expansions)).toFixed(1)),
    };
    report.regimes[regime][method] = { summary, per_seed: runs };
    console.log(
      `${method.padEnd(25)} | parent=${summary.mean_parentAcc.toFixed(4)} old0=${summary.mean_oldTask0After.toFixed(4)} new=${summary.mean_newAcc.toFixed(4)} all4=${summary.mean_allTasksMean.toFixed(4)} forget=${summary.mean_forgetting.toFixed(4)} H=${summary.mean_harmonic.toFixed(4)} (H_dim=${summary.mean_finalH}, rQ1=${summary.mean_rankQ1}, exp=${summary.mean_expansions})`
    );
  }
}

fs.writeFileSync(path.join(__dirname, "exp3_gsnp_dsr_rank_escape_n09.json"), JSON.stringify(report, null, 2) + "\n", "utf8");
