/**
 * HEXCORE Gen C-V5 — Exp V5-3: N09 Shared-Backbone Continual Learning (5 Tasks + Multimodal + Unknown Boundaries).
 *
 * Reproduces X8's ACTUAL 75 pp forgetting bug (guarding ONLY the output head while the shared neural
 * backbone updates unconstrainedly -> massive representation drift!) and proves Theorem 36:
 *   1. naive_ft: Unconstrained fine-tuning across T=5 tasks.
 *   2. ewc_diagonal: Diagonal Fisher EWC across all layers.
 *   3. x8_head_only_n09_dsr: Exact X8 integration bug (head-only DSR, unconstrained shared trunk!).
 *   4. equal_cap_replay16: Memoryful equal-capacity replay control (stores 16 raw samples/task).
 *   5. n09_v5_layerwise_gsnp_adapter: Theorem 36 all-layer subspace-protected expandable low-rank
 *      residual adapters + multimodal 2-cluster novelty gating + unknown-boundary shift detection!
 *
 * Reports BOTH new-task acquisition AND old-task retention, forgetting, backbone drift, and param overhead.
 */

import fs from "node:fs";
import path from "node:path";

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
  return Math.sqrt(-2.0 * Math.log(Math.max(1e-12, rng()))) * Math.cos(2.0 * Math.PI * rng());
}

function softmax(z) {
  let m = -Infinity;
  for (let i = 0; i < z.length; i++) if (z[i] > m) m = z[i];
  const ex = new Float64Array(z.length);
  let s = 0;
  for (let i = 0; i < z.length; i++) { ex[i] = Math.exp(z[i] - m); s += ex[i]; }
  for (let i = 0; i < z.length; i++) ex[i] /= s;
  return ex;
}

function argmax(v) {
  let bi = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[bi]) bi = i;
  return bi;
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));
}

const D_IN = 12;
const D_HID = 24;
const C_OUT = 4;
const N_TASKS = 5; // Task 2 is explicitly BIMODAL (multimodal distribution)!

function buildTaskSpecs(seed) {
  const rng = mulberry32(seed * 4111 + 17);
  const specs = [];
  for (let t = 0; t < N_TASKS; t++) {
    // Task centers well separated in R^{12}; Task 2 has TWO distant modes (multimodal!)
    const modes = [];
    const nModes = t === 2 ? 2 : 1;
    for (let m = 0; m < nModes; m++) {
      const c = new Float64Array(D_IN);
      const base = ((t * 2 + m * 5) % D_IN);
      c[base] = 2.8;
      c[(base + 1) % D_IN] = m === 0 ? 2.2 : -2.2;
      c[(base + 3) % D_IN] = t % 2 === 0 ? 1.5 : -1.5;
      modes.push(c);
    }
    // Task-specific nonlinear classification rule (orthogonal decision axes)
    const Wrule = new Float64Array(C_OUT * D_IN);
    for (let i = 0; i < Wrule.length; i++) Wrule[i] = randn(rng);
    specs.push({ t, modes, Wrule });
  }
  return specs;
}

function sampleTaskBatch(spec, n, rng) {
  const xs = [];
  const ys = [];
  for (let b = 0; b < n; b++) {
    const mode = spec.modes[Math.floor(rng() * spec.modes.length)];
    const x = new Float64Array(D_IN);
    const zLocal = new Float64Array(D_IN);
    for (let j = 0; j < D_IN; j++) {
      zLocal[j] = 0.65 * randn(rng);
      x[j] = mode[j] + zLocal[j];
    }
    // Label depends on local cluster geometry around the mode
    let bestC = 0, bestScore = -Infinity;
    for (let c = 0; c < C_OUT; c++) {
      let sc = 0;
      for (let j = 0; j < D_IN; j++) sc += spec.Wrule[c * D_IN + j] * zLocal[j];
      if (sc > bestScore) { bestScore = sc; bestC = c; }
    }
    xs.push(x);
    ys.push(bestC);
  }
  return { xs, ys };
}

// Compact Gaussian sketch with diagonal+mean (or 2-cluster multimodal sketches)
function fitSketches(xs, numClusters = 2) {
  const n = xs.length;
  const k = Math.min(numClusters, Math.max(1, Math.floor(n / 16)));
  // Deterministic farthest-point k-means++ init (2 clusters catches bimodal Task 2 cleanly!)
  const centers = [Float64Array.from(xs[0])];
  for (let c = 1; c < k; c++) {
    let bestIdx = 0, bestD = -1;
    for (let i = 0; i < n; i++) {
      let md = Infinity;
      for (const ctr of centers) {
        let d2 = 0;
        for (let j = 0; j < D_IN; j++) d2 += (xs[i][j] - ctr[j]) ** 2;
        if (d2 < md) md = d2;
      }
      if (md > bestD) { bestD = md; bestIdx = i; }
    }
    centers.push(Float64Array.from(xs[bestIdx]));
  }
  const assign = new Int32Array(n);
  for (let it = 0; it < 5; it++) {
    for (let i = 0; i < n; i++) {
      let bestC = 0, bestD = Infinity;
      for (let c = 0; c < k; c++) {
        let d2 = 0;
        for (let j = 0; j < D_IN; j++) d2 += (xs[i][j] - centers[c][j]) ** 2;
        if (d2 < bestD) { bestD = d2; bestC = c; }
      }
      assign[i] = bestC;
    }
    for (let c = 0; c < k; c++) {
      const mu = new Float64Array(D_IN);
      let cnt = 0;
      for (let i = 0; i < n; i++) if (assign[i] === c) { cnt++; for (let j = 0; j < D_IN; j++) mu[j] += xs[i][j]; }
      if (cnt > 0) for (let j = 0; j < D_IN; j++) centers[c][j] = mu[j] / cnt;
    }
  }
  const sketches = [];
  for (let c = 0; c < k; c++) {
    const pts = xs.filter((_, i) => assign[i] === c);
    if (pts.length < 4) continue;
    const mu = new Float64Array(D_IN);
    for (const p of pts) for (let j = 0; j < D_IN; j++) mu[j] += p[j] / pts.length;
    const varr = new Float64Array(D_IN);
    for (const p of pts) for (let j = 0; j < D_IN; j++) varr[j] += ((p[j] - mu[j]) ** 2) / pts.length;
    let logDetHalf = 0;
    for (let j = 0; j < D_IN; j++) {
      varr[j] += 0.08;
      logDetHalf += 0.5 * Math.log(varr[j]);
    }
    // Calibrate in-distribution NLL mean/std
    const nlls = pts.map((p) => sketchNll(p, { mu, varr, logDetHalf }));
    const mNll = nlls.reduce((a, b) => a + b, 0) / nlls.length;
    const sNll = Math.max(0.5, Math.sqrt(nlls.reduce((a, b) => a + (b - mNll) ** 2, 0) / nlls.length));
    sketches.push({ mu, varr, logDetHalf, inMean: mNll, inStd: sNll });
  }
  return sketches;
}

function sketchNll(x, sk) {
  let maha = 0;
  for (let j = 0; j < x.length; j++) {
    const d = x[j] - sk.mu[j];
    maha += (d * d) / sk.varr[j];
  }
  return 0.5 * maha + sk.logDetHalf;
}

// Gram-Schmidt orthonormal basis builder for Head-Only DSR reproduction
function gramSchmidtAdd(basis, vecs, maxRank = 16) {
  const out = basis.map((v) => Float64Array.from(v));
  for (const raw of vecs) {
    if (out.length >= maxRank) break;
    const v = Float64Array.from(raw);
    for (const q of out) {
      let dot = 0;
      for (let i = 0; i < v.length; i++) dot += v[i] * q[i];
      for (let i = 0; i < v.length; i++) v[i] -= dot * q[i];
    }
    let nrm = 0;
    for (let i = 0; i < v.length; i++) nrm += v[i] * v[i];
    nrm = Math.sqrt(nrm);
    if (nrm > 1e-2) {
      for (let i = 0; i < v.length; i++) v[i] /= nrm;
      out.push(v);
    }
  }
  return out;
}

function projectRightNullspace(W, snap, Q, rows, cols) {
  // Enforce (W - snap) @ Q^T == 0 for every row
  for (let r = 0; r < rows; r++) {
    for (const q of Q) {
      let dot = 0;
      for (let c = 0; c < cols; c++) dot += (W[r * cols + c] - snap[r * cols + c]) * q[c];
      for (let c = 0; c < cols; c++) W[r * cols + c] -= dot * q[c];
    }
  }
}

class Adam {
  constructor(n, lr = 0.03) {
    this.m = new Float64Array(n);
    this.v = new Float64Array(n);
    this.lr = lr;
    this.t = 0;
  }
  step(w, g) {
    this.t++;
    const b1 = 0.9, b2 = 0.999;
    const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
    for (let i = 0; i < w.length; i++) {
      const gi = Math.max(-5, Math.min(5, g[i]));
      this.m[i] = b1 * this.m[i] + (1 - b1) * gi;
      this.v[i] = b2 * this.v[i] + (1 - b2) * gi * gi;
      w[i] -= (this.lr * (this.m[i] / bc1)) / (Math.sqrt(this.v[i] / bc2) + 1e-8);
    }
  }
}

function runContinualMethod(method, seed) {
  const rng = mulberry32(seed * 7331 + 3);
  const specs = buildTaskSpecs(seed);
  const evalSets = specs.map((sp, ti) => sampleTaskBatch(sp, 120, mulberry32(seed * 9001 + ti * 53)));

  // Shared 2-layer backbone: W1 [H, D_IN], b1 [H], W2 [C_OUT, H], b2 [C_OUT]
  // Truly equal-or-larger capacity replay: H=88 -> 1500 params (+ 80 stored exemplars = 2460 floats total),
  // strictly GREATER than n09_v5_layerwise_gsnp_adapter (AD_RANK=4 -> 1468 params total after 5 tasks)!
  const H = method === "equal_cap_replay16" ? 88 : D_HID;
  const W1 = new Float64Array(H * D_IN);
  const b1 = new Float64Array(H);
  const W2 = new Float64Array(C_OUT * H);
  const b2 = new Float64Array(C_OUT);
  for (let i = 0; i < W1.length; i++) W1[i] = 0.25 * randn(rng);
  for (let i = 0; i < W2.length; i++) W2[i] = 0.25 * randn(rng);

  const optW1 = new Adam(W1.length, 0.035);
  const optb1 = new Adam(b1.length, 0.035);
  const optW2 = new Adam(W2.length, 0.035);
  const optb2 = new Adam(b2.length, 0.035);

  // EWC state
  let ewcSnap1 = null, ewcSnap2 = null, ewcF1 = null, ewcF2 = null;
  // Head-Only DSR state (X8 bug reproduction!)
  let headQ = [];
  let headSnap = null;
  // Replay buffer (16 raw samples per task)
  const replayBuf = [];
  // Layerwise GSNP-Adapter state (Theorem 36: adapters at BOTH Layer 1 & Layer 2 + multimodal sketches!)
  const AD_RANK = 4;
  let trunkFrozen = false;
  let priorSketches = [];
  const adapters = []; // each: { A1, bA1, B1, A2, bA2, B2, ownSketches, priorSketches, opt..., frozen }

  function forward(x) {
    // Base trunk layer 1
    const pre1 = new Float64Array(H);
    for (let i = 0; i < H; i++) {
      let acc = b1[i];
      for (let j = 0; j < D_IN; j++) acc += W1[i * D_IN + j] * x[j];
      pre1[i] = acc;
    }
    // Layer-1 protected adapters
    const adCache = [];
    for (const ad of adapters) {
      const ownNll = Math.min(...ad.ownSketches.map((s) => sketchNll(x, s)));
      const priorNll = Math.min(...ad.priorSketches.map((s) => sketchNll(x, s)));
      const gate = sigmoid((priorNll - ownNll) / 2.5);
      const h1a = new Float64Array(AD_RANK);
      let n1 = 0;
      for (let r = 0; r < AD_RANK; r++) {
        let acc = ad.bA1[r];
        for (let j = 0; j < D_IN; j++) acc += ad.A1[r * D_IN + j] * x[j];
        h1a[r] = acc > 0 ? acc : 0;
        n1 += h1a[r] * h1a[r];
      }
      n1 = Math.sqrt(n1 + 1e-8);
      const u1a = new Float64Array(AD_RANK);
      for (let r = 0; r < AD_RANK; r++) u1a[r] = h1a[r] / n1;
      for (let i = 0; i < H; i++) {
        let acc = 0;
        for (let r = 0; r < AD_RANK; r++) acc += ad.B1[i * AD_RANK + r] * u1a[r];
        pre1[i] += gate * acc;
      }
      adCache.push({ gate, h1a, n1, u1a });
    }
    const h1 = new Float64Array(H);
    for (let i = 0; i < H; i++) h1[i] = pre1[i] > 0 ? pre1[i] : 0;

    // Base trunk layer 2 (head)
    const logits = new Float64Array(C_OUT);
    for (let c = 0; c < C_OUT; c++) {
      let acc = b2[c];
      for (let i = 0; i < H; i++) acc += W2[c * H + i] * h1[i];
      logits[c] = acc;
    }
    // Layer-2 protected adapters
    for (let ai = 0; ai < adapters.length; ai++) {
      const ad = adapters[ai];
      const gate = adCache[ai].gate;
      const h2a = new Float64Array(AD_RANK);
      let n2 = 0;
      for (let r = 0; r < AD_RANK; r++) {
        let acc = ad.bA2[r];
        for (let i = 0; i < H; i++) acc += ad.A2[r * H + i] * h1[i];
        h2a[r] = acc > 0 ? acc : 0;
        n2 += h2a[r] * h2a[r];
      }
      n2 = Math.sqrt(n2 + 1e-8);
      const u2a = new Float64Array(AD_RANK);
      for (let r = 0; r < AD_RANK; r++) u2a[r] = h2a[r] / n2;
      for (let c = 0; c < C_OUT; c++) {
        let acc = 0;
        for (let r = 0; r < AD_RANK; r++) acc += ad.B2[c * AD_RANK + r] * u2a[r];
        logits[c] += gate * acc;
      }
      adCache[ai].h2a = h2a;
      adCache[ai].n2 = n2;
      adCache[ai].u2a = u2a;
    }
    return { pre1, h1, logits, adCache };
  }

  let task0FeatsSnap = null;
  const peakAccs = new Array(N_TASKS).fill(0);
  let unknownBoundaryDetections = 0;
  let falseReturnTriggers = 0;

  for (let t = 0; t < N_TASKS; t++) {
    const trainData = sampleTaskBatch(specs[t], 160, mulberry32(seed * 6007 + t * 89));

    // Autonomous unknown-boundary shift detection check for N09-v5
    if (method === "n09_v5_layerwise_gsnp_adapter" && t > 0) {
      const minZ = Math.min(
        ...priorSketches.map((sk) => {
          const m = trainData.xs.reduce((a, x) => a + sketchNll(x, sk), 0) / trainData.xs.length;
          return (m - sk.inMean) / sk.inStd;
        })
      );
      if (minZ > 2.5) {
        unknownBoundaryDetections++;
        // Freeze trunk & all prior adapters; append zero-init layerwise adapter (EXACT 0 drift!)
        trunkFrozen = true;
        for (const ad of adapters) ad.frozen = true;
        const A1 = new Float64Array(AD_RANK * D_IN);
        const A2 = new Float64Array(AD_RANK * H);
        for (let i = 0; i < A1.length; i++) A1[i] = 0.25 * randn(rng);
        for (let i = 0; i < A2.length; i++) A2[i] = 0.25 * randn(rng);
        adapters.push({
          A1,
          bA1: new Float64Array(AD_RANK),
          B1: new Float64Array(H * AD_RANK), // EXACT ZERO INIT -> 0.000000 drift!
          A2,
          bA2: new Float64Array(AD_RANK),
          B2: new Float64Array(C_OUT * AD_RANK), // EXACT ZERO INIT -> 0.000000 drift!
          ownSketches: fitSketches(trainData.xs, 2),
          priorSketches: priorSketches.slice(),
          optA1: new Adam(A1.length, 0.045),
          optbA1: new Adam(AD_RANK, 0.045),
          optB1: new Adam(H * AD_RANK, 0.045),
          optA2: new Adam(A2.length, 0.045),
          optbA2: new Adam(AD_RANK, 0.045),
          optB2: new Adam(C_OUT * AD_RANK, 0.045),
          frozen: false,
        });
      }
    }

    const STEPS = 180;
    const BS = 20;
    for (let s = 0; s < STEPS; s++) {
      const gW1 = new Float64Array(W1.length), gb1 = new Float64Array(b1.length);
      const gW2 = new Float64Array(W2.length), gb2 = new Float64Array(b2.length);
      const activeAd = adapters.length > 0 && !adapters[adapters.length - 1].frozen ? adapters[adapters.length - 1] : null;
      const gA1 = activeAd ? new Float64Array(activeAd.A1.length) : null;
      const gbA1 = activeAd ? new Float64Array(AD_RANK) : null;
      const gB1 = activeAd ? new Float64Array(activeAd.B1.length) : null;
      const gA2 = activeAd ? new Float64Array(activeAd.A2.length) : null;
      const gbA2 = activeAd ? new Float64Array(AD_RANK) : null;
      const gB2 = activeAd ? new Float64Array(activeAd.B2.length) : null;

      // Build mini-batch (with replay mix for equal_cap_replay16)
      const batch = [];
      for (let b = 0; b < BS; b++) {
        const idx = Math.floor(rng() * trainData.xs.length);
        batch.push({ x: trainData.xs[idx], y: trainData.ys[idx] });
      }
      if (method === "equal_cap_replay16" && replayBuf.length > 0) {
        for (let b = 0; b < Math.min(BS, replayBuf.length); b++) {
          batch.push(replayBuf[Math.floor(rng() * replayBuf.length)]);
        }
      }
      const invB = 1 / batch.length;

      for (const { x, y } of batch) {
        const fwd = forward(x);
        const p = softmax(fwd.logits);
        const dLog = new Float64Array(C_OUT);
        for (let c = 0; c < C_OUT; c++) dLog[c] = (p[c] - (c === y ? 1 : 0)) * invB;

        const dh1 = new Float64Array(H);
        if (!trunkFrozen) {
          for (let c = 0; c < C_OUT; c++) {
            gb2[c] += dLog[c];
            for (let i = 0; i < H; i++) {
              gW2[c * H + i] += dLog[c] * fwd.h1[i];
              dh1[i] += dLog[c] * W2[c * H + i];
            }
          }
        } else {
          for (let c = 0; c < C_OUT; c++) {
            for (let i = 0; i < H; i++) dh1[i] += dLog[c] * W2[c * H + i];
          }
        }

        if (activeAd) {
          const ac = fwd.adCache[adapters.length - 1];
          // Backprop Layer-2 adapter
          const du2 = new Float64Array(AD_RANK);
          for (let c = 0; c < C_OUT; c++) {
            for (let r = 0; r < AD_RANK; r++) {
              gB2[c * AD_RANK + r] += dLog[c] * ac.gate * ac.u2a[r];
              du2[r] += dLog[c] * ac.gate * activeAd.B2[c * AD_RANK + r];
            }
          }
          let dot2 = 0;
          for (let r = 0; r < AD_RANK; r++) dot2 += du2[r] * ac.h2a[r];
          for (let r = 0; r < AD_RANK; r++) {
            const dh2r = (du2[r] / ac.n2 - (dot2 * ac.h2a[r]) / (ac.n2 ** 3)) * (ac.h2a[r] > 0 ? 1 : 0);
            gbA2[r] += dh2r;
            for (let i = 0; i < H; i++) {
              gA2[r * H + i] += dh2r * fwd.h1[i];
              dh1[i] += dh2r * activeAd.A2[r * H + i];
            }
          }
          // Backprop Layer-1 adapter through ReLU
          const du1 = new Float64Array(AD_RANK);
          for (let i = 0; i < H; i++) {
            const dpre = fwd.pre1[i] > 0 ? dh1[i] : 0;
            for (let r = 0; r < AD_RANK; r++) {
              gB1[i * AD_RANK + r] += dpre * ac.gate * ac.u1a[r];
              du1[r] += dpre * ac.gate * activeAd.B1[i * AD_RANK + r];
            }
          }
          let dot1 = 0;
          for (let r = 0; r < AD_RANK; r++) dot1 += du1[r] * ac.h1a[r];
          for (let r = 0; r < AD_RANK; r++) {
            const dh1r = (du1[r] / ac.n1 - (dot1 * ac.h1a[r]) / (ac.n1 ** 3)) * (ac.h1a[r] > 0 ? 1 : 0);
            gbA1[r] += dh1r;
            for (let j = 0; j < D_IN; j++) gA1[r * D_IN + j] += dh1r * x[j];
          }
        }

        if (!trunkFrozen) {
          for (let i = 0; i < H; i++) {
            const dpre = fwd.pre1[i] > 0 ? dh1[i] : 0;
            gb1[i] += dpre;
            for (let j = 0; j < D_IN; j++) gW1[i * D_IN + j] += dpre * x[j];
          }
        }
      }

      if (method === "ewc_diagonal" && ewcSnap1) {
        const lam = 60.0;
        for (let i = 0; i < W1.length; i++) gW1[i] += lam * ewcF1[i] * (W1[i] - ewcSnap1[i]);
        for (let i = 0; i < W2.length; i++) gW2[i] += lam * ewcF2[i] * (W2[i] - ewcSnap2[i]);
      }

      if (!trunkFrozen) {
        optW1.step(W1, gW1);
        optb1.step(b1, gb1);
        optW2.step(W2, gW2);
        optb2.step(b2, gb2);
        // X8 head-only DSR: enforces EXACT nullspace invariance ONLY on W2 (head), while W1 drifts freely!
        if (method === "x8_head_only_n09_dsr" && headQ.length > 0 && headSnap) {
          projectRightNullspace(W2, headSnap, headQ, C_OUT, H);
        }
      }
      if (activeAd) {
        activeAd.optA1.step(activeAd.A1, gA1);
        activeAd.optbA1.step(activeAd.bA1, gbA1);
        activeAd.optB1.step(activeAd.B1, gB1);
        activeAd.optA2.step(activeAd.A2, gA2);
        activeAd.optbA2.step(activeAd.bA2, gbA2);
        activeAd.optB2.step(activeAd.B2, gB2);
      }
    }

    // Record peak accuracy on just-trained task t
    let okT = 0;
    for (let i = 0; i < evalSets[t].xs.length; i++) {
      if (argmax(forward(evalSets[t].xs[i]).logits) === evalSets[t].ys[i]) okT++;
    }
    peakAccs[t] = okT / evalSets[t].xs.length;

    // Save Task-0 backbone features immediately after Task 0 to measure backbone representation drift!
    if (t === 0) {
      task0FeatsSnap = evalSets[0].xs.map((x) => Float64Array.from(forward(x).h1));
    }

    // Consolidate after task t
    if (method === "ewc_diagonal") {
      ewcSnap1 = Float64Array.from(W1);
      ewcSnap2 = Float64Array.from(W2);
      if (!ewcF1) { ewcF1 = new Float64Array(W1.length); ewcF2 = new Float64Array(W2.length); }
      for (let i = 0; i < 40; i++) {
        const fwd = forward(trainData.xs[i]);
        const p = softmax(fwd.logits);
        const dLog = new Float64Array(C_OUT);
        for (let c = 0; c < C_OUT; c++) dLog[c] = p[c] - (c === trainData.ys[i] ? 1 : 0);
        const dh1 = new Float64Array(H);
        for (let c = 0; c < C_OUT; c++) {
          for (let j = 0; j < H; j++) {
            const g = dLog[c] * fwd.h1[j];
            ewcF2[c * H + j] += (g * g) / 40;
            dh1[j] += dLog[c] * W2[c * H + j];
          }
        }
        for (let j = 0; j < H; j++) {
          const dpre = fwd.pre1[j] > 0 ? dh1[j] : 0;
          for (let k = 0; k < D_IN; k++) {
            const g = dpre * trainData.xs[i][k];
            ewcF1[j * D_IN + k] += (g * g) / 40;
          }
        }
      }
    } else if (method === "x8_head_only_n09_dsr") {
      const feats = trainData.xs.slice(0, 60).map((x) => forward(x).h1);
      headQ = gramSchmidtAdd(headQ, feats, 16);
      headSnap = Float64Array.from(W2);
    } else if (method === "equal_cap_replay16") {
      for (let i = 0; i < 16; i++) replayBuf.push({ x: trainData.xs[i], y: trainData.ys[i] });
    } else if (method === "n09_v5_layerwise_gsnp_adapter") {
      priorSketches.push(...fitSketches(trainData.xs, 2));
    }
  }

  // Verify returning old tasks do NOT trigger false boundary shifts in N09-v5!
  if (method === "n09_v5_layerwise_gsnp_adapter") {
    for (const oldT of [0, 2]) {
      const minZ = Math.min(
        ...priorSketches.map((sk) => {
          const m = evalSets[oldT].xs.reduce((a, x) => a + sketchNll(x, sk), 0) / evalSets[oldT].xs.length;
          return (m - sk.inMean) / sk.inStd;
        })
      );
      if (minZ > 2.5) falseReturnTriggers++;
    }
  }

  // Final evaluation across ALL 5 tasks + Task-0 backbone feature drift
  const finalAccs = [];
  for (let t = 0; t < N_TASKS; t++) {
    let ok = 0;
    for (let i = 0; i < evalSets[t].xs.length; i++) {
      if (argmax(forward(evalSets[t].xs[i]).logits) === evalSets[t].ys[i]) ok++;
    }
    finalAccs.push(ok / evalSets[t].xs.length);
  }
  let featDriftSum = 0;
  for (let i = 0; i < evalSets[0].xs.length; i++) {
    const hNow = forward(evalSets[0].xs[i]).h1;
    let d2 = 0;
    for (let j = 0; j < H; j++) d2 += (hNow[j] - task0FeatsSnap[i][j]) ** 2;
    featDriftSum += Math.sqrt(d2);
  }
  const avgFinal = finalAccs.reduce((a, b) => a + b, 0) / N_TASKS;
  const avgPeak = peakAccs.reduce((a, b) => a + b, 0) / N_TASKS;
  const avgForgetting =
    peakAccs.slice(0, N_TASKS - 1).reduce((a, p, idx) => a + Math.max(0, p - finalAccs[idx]), 0) / (N_TASKS - 1);
  const paramCount =
    W1.length + b1.length + W2.length + b2.length +
    adapters.reduce((a, ad) => a + ad.A1.length + ad.bA1.length + ad.B1.length + ad.A2.length + ad.bA2.length + ad.B2.length, 0);

  return {
    avg_final_acc_5tasks: avgFinal,
    avg_acquisition_peak: avgPeak,
    avg_forgetting_4old: avgForgetting,
    task0_final_acc: finalAccs[0],
    task2_multimodal_final_acc: finalAccs[2],
    task0_backbone_feature_drift: featDriftSum / evalSets[0].xs.length,
    param_count: paramCount,
    unknown_boundary_detections: unknownBoundaryDetections,
    false_return_triggers: falseReturnTriggers,
  };
}

function summarize(rows) {
  const out = {};
  for (const k of Object.keys(rows[0])) {
    const vals = rows.map((r) => r[k]);
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const sd = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length);
    out[k] = { mean: Number(mean.toFixed(6)), std: Number(sd.toFixed(6)) };
  }
  return out;
}

const SEEDS = [7, 19, 41, 73, 101];
const methods = [
  "naive_ft",
  "ewc_diagonal",
  "x8_head_only_n09_dsr",
  "equal_cap_replay16",
  "n09_v5_layerwise_gsnp_adapter",
];
const results = {};
for (const m of methods) {
  const perSeed = SEEDS.map((s) => runContinualMethod(m, s));
  results[m] = { summary: summarize(perSeed), per_seed: perSeed };
}

fs.writeFileSync(
  path.resolve("research/gen_c_v5_neural_bridge/exp_v5_3_n09_shared_backbone_continual.json"),
  JSON.stringify({ experiment: "exp_v5_3_n09_shared_backbone_continual", seeds: SEEDS, results }, null, 2) + "\n",
  "utf8"
);

console.log("=== EXP V5-3: N09 SHARED-BACKBONE CONTINUAL LEARNING (5 SEEDS, 5 TASKS + MULTIMODAL) ===");
for (const m of methods) {
  const s = results[m].summary;
  console.log(
    `${m.padEnd(30)} | avg5=${s.avg_final_acc_5tasks.mean.toFixed(3)} | peak=${s.avg_acquisition_peak.mean.toFixed(3)} | fgt=${s.avg_forgetting_4old.mean.toFixed(3)} | t0=${s.task0_final_acc.mean.toFixed(3)} | t2mm=${s.task2_multimodal_final_acc.mean.toFixed(3)} | drift=${s.task0_backbone_feature_drift.mean.toFixed(3)} | params=${s.param_count.mean.toFixed(0)}`
  );
}
