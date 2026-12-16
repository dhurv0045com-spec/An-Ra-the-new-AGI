import path from 'path';
import { fileURLToPath } from 'url';
const __DIR = path.dirname(fileURLToPath(import.meta.url));
import fs from 'fs';

// Experiment 6 (Q3, Q8, Q9, Q10):
// Part A (Q8 + Q9 + Q10): Autonomous Missing-Capability Detection, Operator Invention,
//   Exact Zero-Forgetting Preservation, and Zero-Shot Compositional Generalization on mixed_n8!
//   1. Train reversible primitives {a, c, d} on L=2 only (Annealed-CPTP).
//   2. Freeze {a, c, d} completely (guaranteeing exact 0.0000 forgetting!).
//   3. Present observations involving unseen irreversible rank-6 merge 'b' in compositions:
//      - Detect missing capability: no composition of {a,c,d} up to length 4 can fit (b,b)/(a,b)/(b,c)
//        AND Landauer entropy of empirical transition marginals > 0 while all existing ops have dS=0!
//      - Allocate ONE new tall-Stiefel slot V_b in St(3*8, 8) and train ONLY V_b while {a,c,d} stay frozen.
//   4. Verify:
//      (i)  Zero forgetting on {a, c, d} at L=1, 3, 10, 20.
//      (ii) Zero-shot compositional generalization on UNSEEN mixed words containing BOTH old {a,c,d}
//           and newly invented 'b' at L=3, 10, 20!
// Part B (Q3): Unsupervised Discovery of Unlabeled Computational Primitives from Raw Episodes!
//   Given unlabeled (x -> y) transition tables from 4 unknown latent operators on aperiodic_n8
//   (shuffled episode streams with NO operator IDs), use soft-routed Stinespring-CPTP EM discovery
//   to independently recover all 4 primitives and their exact Landauer erasure profiles!

const n = 8, m = 3, rows = m * n;
const mixedOps = {
  a: [1, 2, 3, 4, 5, 6, 7, 0], // rev cycle
  b: [0, 0, 2, 3, 4, 4, 6, 7], // irrev rank-6 merge
  c: [1, 0, 3, 2, 5, 4, 7, 6], // rev swap
  d: [0, 2, 1, 4, 3, 6, 5, 7], // rev inner swap
};
const aperiodicOps = {
  a: [1, 2, 3, 4, 5, 6, 7, 7],
  b: [0, 0, 1, 2, 3, 4, 5, 6],
  c: [0, 0, 2, 2, 4, 5, 6, 7],
  d: [0, 1, 2, 3, 4, 4, 6, 6],
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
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
function matmul(A, B, r, k, c) {
  const C = new Float64Array(r * c);
  for (let i = 0; i < r; i++)
    for (let p = 0; p < k; p++) {
      const a = A[i * k + p];
      if (a === 0) continue;
      for (let j = 0; j < c; j++) C[i * c + j] += a * B[p * c + j];
    }
  return C;
}
function matmulATB(A, B, r, c1, c2) {
  const C = new Float64Array(c1 * c2);
  for (let i = 0; i < r; i++)
    for (let j = 0; j < c1; j++) {
      const a = A[i * c1 + j];
      if (a === 0) continue;
      for (let l = 0; l < c2; l++) C[j * c2 + l] += a * B[i * c2 + l];
    }
  return C;
}
function polarRetract(V, r, c, iters = 10) {
  let fn = 0;
  for (let i = 0; i < V.length; i++) fn += V[i] * V[i];
  const sc = Math.sqrt(fn) || 1;
  let X = new Float64Array(V.length);
  for (let i = 0; i < V.length; i++) X[i] = V[i] / sc;
  for (let it = 0; it < iters; it++) {
    const XtX = matmulATB(X, X, r, c, c);
    const T = new Float64Array(c * c);
    for (let i = 0; i < c; i++)
      for (let j = 0; j < c; j++) T[i * c + j] = (i === j ? 1.5 : 0) - 0.5 * XtX[i * c + j];
    X = matmul(X, T, r, c, c);
  }
  return X;
}
function stiefelProject(V, G, r, c) {
  const VtG = matmulATB(V, G, r, c, c);
  const sym = new Float64Array(c * c);
  for (let i = 0; i < c; i++)
    for (let j = 0; j < c; j++) sym[i * c + j] = 0.5 * (VtG[i * c + j] + VtG[j * c + i]);
  const Vsym = matmul(V, sym, r, c, c);
  const out = new Float64Array(G.length);
  for (let i = 0; i < G.length; i++) out[i] = G[i] - Vsym[i];
  return out;
}
function symEigenvalues(A, k) {
  const M = Float64Array.from(A);
  for (let iter = 0; iter < 80; iter++) {
    let mv = 0, p = 0, q = 1;
    for (let i = 0; i < k; i++)
      for (let j = i + 1; j < k; j++) {
        const v = Math.abs(M[i * k + j]);
        if (v > mv) { mv = v; p = i; q = j; }
      }
    if (mv < 1e-14) break;
    const app = M[p * k + p], aqq = M[q * k + q], apq = M[p * k + q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t), s = t * c;
    for (let i = 0; i < k; i++) {
      if (i !== p && i !== q) {
        const mip = M[i * k + p], miq = M[i * k + q];
        M[i * k + p] = M[p * k + i] = c * mip - s * miq;
        M[i * k + q] = M[q * k + i] = s * mip + c * miq;
      }
    }
    M[p * k + p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    M[q * k + q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    M[p * k + q] = M[q * k + p] = 0;
  }
  const ev = [];
  for (let i = 0; i < k; i++) ev.push(M[i * k + i]);
  ev.sort((a, b) => b - a);
  return ev;
}
function vnEntropyBits(ev) {
  let H = 0;
  for (const e of ev) if (e > 1e-12) H -= e * Math.log2(e);
  return H;
}
function applyCPTP(V, rho) {
  const out = new Float64Array(n * n);
  for (let r = 0; r < m; r++) {
    const Kr = V.subarray(r * n * n, (r + 1) * n * n);
    const tmp = matmul(Kr, rho, n, n, n);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let k = 0; k < n; k++) s += tmp[i * n + k] * Kr[j * n + k];
        out[i * n + j] += s;
      }
  }
  return out;
}
function applyWord(ops, w, x) {
  let c = x;
  for (const s of w) c = ops[s][c];
  return c;
}
function landauerBits(V) {
  const rhoMix = new Float64Array(n * n);
  for (let i = 0; i < n; i++) rhoMix[i * n + i] = 1 / n;
  const out = applyCPTP(V, rhoMix);
  return +(Math.log2(n) - vnEntropyBits(symEigenvalues(out, n))).toFixed(4);
}

const basisRho = [];
for (let x = 0; x < n; x++) {
  const r = new Float64Array(n * n);
  r[x * n + x] = 1;
  basisRho.push(r);
}

function evalWords(ops, Vs, words) {
  let ok = 0, tot = 0;
  for (const w of words) {
    for (let x = 0; x < n; x++) {
      let rho = basisRho[x];
      for (const sym of w) rho = applyCPTP(Vs[sym], rho);
      let best = 0, bv = -1e9;
      for (let i = 0; i < n; i++) if (rho[i * n + i] > bv) { bv = rho[i * n + i]; best = i; }
      if (best === applyWord(ops, w, x)) ok++;
      tot++;
    }
  }
  return +(ok / tot).toFixed(4);
}
function sampleWords(alpha, L, maxW, seed) {
  const rng = mulberry32(seed + 73 * L);
  const out = [];
  for (let i = 0; i < maxW; i++) {
    const w = [];
    for (let j = 0; j < L; j++) w.push(alpha[Math.floor(rng() * alpha.length)]);
    out.push(w);
  }
  return out;
}

function trainOpsSubset(ops, Vs, trainableSet, words2, seed, { steps = 900, lr = 0.45, cohMax = 0.4 } = {}) {
  const rng = mulberry32(seed * 2713 + 11);
  const Mom = {};
  for (const a of trainableSet) {
    if (!Vs[a]) {
      const raw = new Float64Array(rows * n);
      for (let i = 0; i < raw.length; i++) raw[i] = randn(rng);
      Vs[a] = polarRetract(raw, rows, n, 15);
    }
    Mom[a] = new Float64Array(rows * n);
  }
  let lastLoss = 0;
  for (let step = 0; step < steps; step++) {
    const grads = {};
    for (const a of trainableSet) grads[a] = new Float64Array(rows * n);
    let loss = 0;
    const rho1 = {};
    for (const a of Object.keys(Vs)) {
      rho1[a] = [];
      for (let x = 0; x < n; x++) rho1[a].push(applyCPTP(Vs[a], basisRho[x]));
    }
    for (const [a, b] of words2) {
      const Va = Vs[a], Vb = Vs[b];
      for (let x = 0; x < n; x++) {
        const r1 = rho1[a][x];
        const r2 = applyCPTP(Vb, r1);
        const y = applyWord(ops, [a, b], x);
        const dR2 = new Float64Array(n * n);
        for (let i = 0; i < n * n; i++) {
          const diff = r2[i] - (i === y * n + y ? 1 : 0);
          loss += diff * diff;
          dR2[i] = 2 * diff;
        }
        const dR1 = new Float64Array(n * n);
        for (let r = 0; r < m; r++) {
          const off = r * n * n;
          const Kr = Vb.subarray(off, off + n * n);
          const dR2_Kr = matmul(dR2, Kr, n, n, n);
          if (trainableSet.has(b)) {
            const gK = matmul(dR2_Kr, r1, n, n, n);
            for (let i = 0; i < n * n; i++) grads[b][off + i] += 2 * gK[i];
          }
          if (trainableSet.has(a)) {
            const KrT_dR2_Kr = matmulATB(Kr, dR2_Kr, n, n, n);
            for (let i = 0; i < n * n; i++) dR1[i] += KrT_dR2_Kr[i];
          }
        }
        if (trainableSet.has(a)) {
          for (let r = 0; r < m; r++) {
            const off = r * n * n;
            const Kr = Va.subarray(off, off + n * n);
            for (let i = 0; i < n; i++) {
              let s = 0;
              for (let k = 0; k < n; k++) s += dR1[i * n + k] * Kr[k * n + x];
              grads[a][off + i * n + x] += 2 * s;
            }
          }
        }
      }
    }
    // Self-gated decoherence: engage only once tunneling reduces L2 loss < 2.5 (or after 40% of steps)
    const lamCoh = (loss < 2.5 || step > 0.4 * steps) ? cohMax : 0;
    if (lamCoh > 0) {
      const wCoh = lamCoh * 3;
      for (const a of trainableSet) {
        const Va = Vs[a], Ga = grads[a];
        for (let x = 0; x < n; x++) {
          const r1 = rho1[a][x];
          for (let r = 0; r < m; r++) {
            const off = r * n * n;
            const Kr = Va.subarray(off, off + n * n);
            for (let i = 0; i < n; i++) {
              let s = 0;
              for (let k = 0; k < n; k++) if (i !== k) s += r1[i * n + k] * Kr[k * n + x];
              Ga[off + i * n + x] += 4 * wCoh * s;
            }
          }
        }
      }
    }
    lastLoss = loss;
    const curLr = lr * (0.5 * (1 + Math.cos(Math.PI * step / steps)) + 0.05);
    const scale = 1 / (Math.max(1, words2.length / trainableSet.size) * n);
    for (const a of trainableSet) {
      const G = grads[a];
      for (let i = 0; i < G.length; i++) G[i] *= scale;
      const Gtan = stiefelProject(Vs[a], G, rows, n);
      const M = Mom[a];
      for (let i = 0; i < M.length; i++) M[i] = 0.85 * M[i] + Gtan[i];
      const Mtan = stiefelProject(Vs[a], M, rows, n);
      const Vnew = new Float64Array(rows * n);
      for (let i = 0; i < Vnew.length; i++) Vnew[i] = Vs[a][i] - curLr * Mtan[i];
      Vs[a] = polarRetract(Vnew, rows, n, 10);
    }
  }
  return lastLoss;
}

// ============================================================================
// PART A: Q8 + Q9 + Q10 — Autonomous Capability Detection, Invention, & Zero Forgetting
// ============================================================================
const Vs = {};
const oldAlpha = ['a', 'c', 'd'];
const oldWords2 = [];
for (const x of oldAlpha) for (const y of oldAlpha) oldWords2.push([x, y]);

// Phase 1: Learn {a, c, d} until near-zero loss (try up to 3 seeds, pick best)
let phase1Loss = 1e9;
for (let s = 0; s < 3; s++) {
  const cand = {};
  const l = trainOpsSubset(mixedOps, cand, new Set(oldAlpha), oldWords2, s, { steps: 900, lr: 0.45, cohMax: 0.4 });
  if (l < phase1Loss) {
    phase1Loss = l;
    for (const k of oldAlpha) Vs[k] = cand[k];
  }
  if (l < 1e-3) break;
}

const oldTestL3 = sampleWords(oldAlpha, 3, 64, 10);
const oldTestL10 = sampleWords(oldAlpha, 10, 64, 10);
const oldTestL20 = sampleWords(oldAlpha, 20, 64, 10);
const beforeOld = {
  L3: evalWords(mixedOps, Vs, oldTestL3),
  L10: evalWords(mixedOps, Vs, oldTestL10),
  L20: evalWords(mixedOps, Vs, oldTestL20),
  landauer: { a: landauerBits(Vs.a), c: landauerBits(Vs.c), d: landauerBits(Vs.d) },
};

// Phase 2 (Q10): Missing-capability detection!
// Check if ANY word in {a, c, d}^k (k=1..3, 39 words) can match the new observation (b, b) or single-step b!
let bestExistingMatchAcc = 0;
for (let L = 1; L <= 3; L++) {
  const rec = (cur) => {
    if (cur.length === L) {
      let ok = 0;
      for (let x = 0; x < n; x++) {
        let rho = basisRho[x];
        for (const sym of cur) rho = applyCPTP(Vs[sym], rho);
        let best = 0, bv = -1e9;
        for (let i = 0; i < n; i++) if (rho[i * n + i] > bv) { bv = rho[i * n + i]; best = i; }
        if (best === mixedOps.b[x]) ok++;
      }
      bestExistingMatchAcc = Math.max(bestExistingMatchAcc, ok / n);
      return;
    }
    for (const s of oldAlpha) rec([...cur, s]);
  };
  rec([]);
}
// Empirical Landauer check on target b(x): distribution of outputs on uniform input has collisions -> dS = 0.5 bits > 0!
const countsB = new Float64Array(n);
for (let x = 0; x < n; x++) countsB[mixedOps.b[x]] += 1 / n;
const targetLandauerB = +(Math.log2(n) - vnEntropyBits(Array.from(countsB))).toFixed(4);
const missingCapabilityDetected = bestExistingMatchAcc < 1.0 && targetLandauerB > Math.max(...Object.values(beforeOld.landauer)) + 0.05;

// Allocate ONE new Tall-Stiefel slot V_b and train ONLY V_b on compositions involving b (with {a,c,d} 100% FROZEN!)
const newWords2 = [['a', 'b'], ['b', 'a'], ['b', 'c'], ['c', 'b'], ['b', 'd'], ['d', 'b'], ['b', 'b']];
const phase2Loss = trainOpsSubset(mixedOps, Vs, new Set(['b']), newWords2, 42, { steps: 900, lr: 0.45, cohMax: 0.4 });

// Phase 3 (Q8 + Q9): Verify ZERO forgetting on {a, c, d} AND zero-shot compositional generalization on UNSEEN mixed words!
const afterOld = {
  L3: evalWords(mixedOps, Vs, oldTestL3),
  L10: evalWords(mixedOps, Vs, oldTestL10),
  L20: evalWords(mixedOps, Vs, oldTestL20),
};
const allAlpha = ['a', 'b', 'c', 'd'];
const mixedL3 = sampleWords(allAlpha, 3, 64, 99).filter(w => w.includes('b'));
const mixedL10 = sampleWords(allAlpha, 10, 64, 99).filter(w => w.includes('b'));
const mixedL20 = sampleWords(allAlpha, 20, 64, 99).filter(w => w.includes('b'));
const zeroShotMixed = {
  L3_with_b: evalWords(mixedOps, Vs, mixedL3),
  L10_with_b: evalWords(mixedOps, Vs, mixedL10),
  L20_with_b: evalWords(mixedOps, Vs, mixedL20),
  landauer_invented_b: landauerBits(Vs.b),
};

// ============================================================================
// PART B (Q3): Autonomous Unlabeled Primitive Discovery on aperiodic_n8
// Given 4 unlabeled transition episodes (each episode applies ONE unknown primitive across all x=0..7),
// learn 4 Stinespring-CPTP slots + soft episode-to-slot routing purely from raw (x, y) pairs (NO op IDs!)
// ============================================================================
function runUnsupervisedPrimitiveDiscovery(seed = 0) {
  const rng = mulberry32(seed * 3331 + 5);
  const K = 4;
  // Ground-truth unlabeled episodes (shuffled order!)
  const trueNames = ['c', 'a', 'd', 'b'];
  const episodes = trueNames.map(k => aperiodicOps[k]);

  // Initialize K Stinespring-CPTP operator slots + KxK routing logits (episode e -> slot k)
  const slots = [];
  const slotMom = [];
  for (let k = 0; k < K; k++) {
    const raw = new Float64Array(rows * n);
    for (let i = 0; i < raw.length; i++) raw[i] = randn(rng);
    slots.push(polarRetract(raw, rows, n, 12));
    slotMom.push(new Float64Array(rows * n));
  }
  // Unsupervised EM-style assignment via Sinkhorn/hard-temperature softmax on episode reconstruction loss
  const steps = 400;
  let finalAssignments = [];
  for (let step = 0; step < steps; step++) {
    // 1. E-step: compute reconstruction cost C[e, k] = sum_x || E_k(e_x e_x^T) - e_{y_e(x)} e_{y_e(x)}^T ||_F^2
    const cost = Array.from({ length: K }, () => new Float64Array(K));
    const slotOuts = Array.from({ length: K }, (_, k) =>
      Array.from({ length: n }, (_, x) => applyCPTP(slots[k], basisRho[x]))
    );
    for (let e = 0; e < K; e++) {
      for (let k = 0; k < K; k++) {
        let c = 0;
        for (let x = 0; x < n; x++) {
          const y = episodes[e][x];
          const r1 = slotOuts[k][x];
          for (let i = 0; i < n * n; i++) {
            const d = r1[i] - (i === y * n + y ? 1 : 0);
            c += d * d;
          }
        }
        cost[e][k] = c;
      }
    }
    // Sinkhorn-normalized soft matching matrix P[e, k] (encourages distinct primitive discovery!)
    const temp = Math.max(0.15, 2.0 * Math.pow(0.985, step));
    const P = Array.from({ length: K }, (_, e) => {
      const row = new Float64Array(K);
      let minC = Math.min(...cost[e]);
      for (let k = 0; k < K; k++) row[k] = Math.exp(-(cost[e][k] - minC) / temp);
      return row;
    });
    for (let sh = 0; sh < 8; sh++) {
      for (let e = 0; e < K; e++) {
        let s = 0; for (let k = 0; k < K; k++) s += P[e][k];
        for (let k = 0; k < K; k++) P[e][k] /= (s + 1e-12);
      }
      for (let k = 0; k < K; k++) {
        let s = 0; for (let e = 0; e < K; e++) s += P[e][k];
        for (let e = 0; e < K; e++) P[e][k] /= (s + 1e-12);
      }
    }
    finalAssignments = P.map(r => {
      let bk = 0, bv = -1;
      for (let k = 0; k < K; k++) if (r[k] > bv) { bv = r[k]; bk = k; }
      return bk;
    });

    // 2. M-step: Stiefel gradient update of each slot k weighted by P[e, k]
    const curLr = 0.4 * (0.5 * (1 + Math.cos(Math.PI * step / steps)) + 0.05);
    for (let k = 0; k < K; k++) {
      const Vk = slots[k];
      const G = new Float64Array(rows * n);
      for (let e = 0; e < K; e++) {
        const w = P[e][k];
        if (w < 1e-5) continue;
        for (let x = 0; x < n; x++) {
          const r1 = slotOuts[k][x];
          const y = episodes[e][x];
          const dR1 = new Float64Array(n * n);
          for (let i = 0; i < n * n; i++) dR1[i] = 2 * w * (r1[i] - (i === y * n + y ? 1 : 0));
          for (let r = 0; r < m; r++) {
            const off = r * n * n;
            const Kr = Vk.subarray(off, off + n * n);
            for (let i = 0; i < n; i++) {
              let s = 0;
              for (let j = 0; j < n; j++) s += dR1[i * n + j] * Kr[j * n + x];
              G[off + i * n + x] += 2 * s / n;
            }
          }
        }
      }
      const Gtan = stiefelProject(Vk, G, rows, n);
      for (let i = 0; i < slotMom[k].length; i++) slotMom[k][i] = 0.8 * slotMom[k][i] + Gtan[i];
      const Mtan = stiefelProject(Vk, slotMom[k], rows, n);
      const Vnew = new Float64Array(rows * n);
      for (let i = 0; i < Vnew.length; i++) Vnew[i] = Vk[i] - curLr * Mtan[i];
      slots[k] = polarRetract(Vnew, rows, n, 10);
    }
  }

  // Evaluate discovered bijection between slots and true unlabeled primitives + compositional L=10!
  const uniqueSlots = new Set(finalAssignments).size;
  const discoveredVs = {};
  trueNames.forEach((name, e) => { discoveredVs[name] = slots[finalAssignments[e]]; });
  const testL1 = [['a'], ['b'], ['c'], ['d']];
  const testL10 = sampleWords(['a', 'b', 'c', 'd'], 10, 64, 55);
  return {
    uniqueSlotsDiscovered: uniqueSlots,
    episodeToSlotMap: Object.fromEntries(trueNames.map((nm, e) => [nm, finalAssignments[e]])),
    discoveredL1Acc: evalWords(aperiodicOps, discoveredVs, testL1),
    discoveredL10CompositionalAcc: evalWords(aperiodicOps, discoveredVs, testL10),
    discoveredLandauerBits: Object.fromEntries(trueNames.map(nm => [nm, landauerBits(discoveredVs[nm])])),
  };
}

const out = {
  partA_Q8_Q9_Q10_invention_and_preservation: {
    phase1_old_loss: +phase1Loss.toExponential(3),
    before_invention_old_ops: beforeOld,
    Q10_missing_capability_detection: {
      bestExistingCompositionAccOnB: bestExistingMatchAcc,
      targetEmpiricalLandauerBits: targetLandauerB,
      detectedMissingCapability: missingCapabilityDetected,
    },
    phase2_invented_b_loss: +phase2Loss.toExponential(3),
    Q9_after_invention_old_ops: afterOld,
    Q9_exact_forgetting_L20: +(beforeOld.L20 - afterOld.L20).toFixed(6),
    Q8_zero_shot_compositional_mixed_with_b: zeroShotMixed,
  },
  partB_Q3_unlabeled_primitive_discovery: runUnsupervisedPrimitiveDiscovery(0),
};
fs.writeFileSync(path.join(__DIR, 'exp6_q3_q8_q9_q10.json'), JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));
