import path from 'path';
import { fileURLToPath } from 'url';
const __DIR = path.dirname(fileURLToPath(import.meta.url));
import fs from 'fs';

// Exact environments matching anra-hexcore/research/xfactor_discovery_002/scaled_envs.py
const ENVS = {
  s4_natural: {
    n: 4,
    alpha: ['a', 'b', 'c'],
    ops: {
      a: [1, 2, 3, 0],
      b: [1, 0, 2, 3],
      c: [0, 2, 1, 3],
    },
    m: 2,
  },
  s5_natural: {
    n: 5,
    alpha: ['a', 'b', 'c', 'd'],
    ops: {
      a: [1, 2, 3, 4, 0],
      b: [1, 0, 2, 3, 4],
      c: [0, 2, 1, 3, 4],
      d: [4, 3, 2, 1, 0],
    },
    m: 2,
  },
  c4_cycle: {
    n: 4,
    alpha: ['a', 'b'],
    ops: {
      a: [1, 2, 3, 0],
      b: [3, 0, 1, 2],
    },
    m: 2,
  },
  aperiodic_n8: {
    n: 8,
    alpha: ['a', 'b', 'c', 'd'],
    ops: {
      a: [1, 2, 3, 4, 5, 6, 7, 7],
      b: [0, 0, 1, 2, 3, 4, 5, 6],
      c: [0, 0, 2, 2, 4, 5, 6, 7],
      d: [0, 1, 2, 3, 4, 4, 6, 6],
    },
    m: 3,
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

// Matrix helpers (flat Float64Array, row-major)
function matmul(A, B, m, k, n) {
  const C = new Float64Array(m * n);
  for (let i = 0; i < m; i++) {
    const iOff = i * k;
    const cOff = i * n;
    for (let p = 0; p < k; p++) {
      const a = A[iOff + p];
      if (a === 0) continue;
      const bOff = p * n;
      for (let j = 0; j < n; j++) C[cOff + j] += a * B[bOff + j];
    }
  }
  return C;
}

function matmulATB(A, B, m, n, p) {
  // A: m x n, B: m x p -> n x p
  const C = new Float64Array(n * p);
  for (let i = 0; i < m; i++) {
    const aOff = i * n;
    const bOff = i * p;
    for (let j = 0; j < n; j++) {
      const a = A[aOff + j];
      if (a === 0) continue;
      const cOff = j * p;
      for (let l = 0; l < p; l++) C[cOff + l] += a * B[bOff + l];
    }
  }
  return C;
}

// Polar retraction onto St(rows, cols) via Newton-Schulz (exact HexCoreMuon primitive)
function polarRetract(V, rows, cols, iters = 12) {
  // Normalize by Frobenius norm first so singular values < sqrt(3)
  let fn = 0;
  for (let i = 0; i < V.length; i++) fn += V[i] * V[i];
  const scale = Math.sqrt(fn) || 1;
  let X = new Float64Array(V.length);
  for (let i = 0; i < V.length; i++) X[i] = V[i] / scale;

  for (let it = 0; it < iters; it++) {
    const XtX = matmulATB(X, X, rows, cols, cols);
    // T = 1.5*I - 0.5*XtX
    const T = new Float64Array(cols * cols);
    for (let i = 0; i < cols; i++) {
      for (let j = 0; j < cols; j++) {
        T[i * cols + j] = (i === j ? 1.5 : 0) - 0.5 * XtX[i * cols + j];
      }
    }
    X = matmul(X, T, rows, cols, cols);
  }
  return X;
}

// Stiefel Riemannian tangent projection: G_tan = G - 0.5 * V * (V^T G + G^T V)
function stiefelProject(V, G, rows, cols) {
  const VtG = matmulATB(V, G, rows, cols, cols);
  const sym = new Float64Array(cols * cols);
  for (let i = 0; i < cols; i++) {
    for (let j = 0; j < cols; j++) {
      sym[i * cols + j] = 0.5 * (VtG[i * cols + j] + VtG[j * cols + i]);
    }
  }
  const Vsym = matmul(V, sym, rows, cols, cols);
  const out = new Float64Array(G.length);
  for (let i = 0; i < G.length; i++) out[i] = G[i] - Vsym[i];
  return out;
}

// Jacobi eigenvalues for small symmetric matrix (k x k)
function symEigenvalues(A, k) {
  const M = Float64Array.from(A);
  for (let iter = 0; iter < 60; iter++) {
    let maxVal = 0, p = 0, q = 1;
    for (let i = 0; i < k; i++) {
      for (let j = i + 1; j < k; j++) {
        const v = Math.abs(M[i * k + j]);
        if (v > maxVal) { maxVal = v; p = i; q = j; }
      }
    }
    if (maxVal < 1e-14) break;
    const app = M[p * k + p], aqq = M[q * k + q], apq = M[p * k + q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;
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
  const evals = [];
  for (let i = 0; i < k; i++) evals.push(M[i * k + i]);
  evals.sort((a, b) => b - a);
  return evals;
}

function vnEntropy(evals) {
  let H = 0;
  for (const e of evals) {
    if (e > 1e-12) H -= e * Math.log2(e);
  }
  return H;
}

// Compute Stinespring environment entropy S_env (in bits) on maximally mixed state rho_mix = I/n
// G_env[r, s] = (1/n) Tr(K_r K_s^T)
function stinespringEnvEntropyBits(V, m, n) {
  const G = new Float64Array(m * m);
  for (let r = 0; r < m; r++) {
    for (let s = 0; s < m; s++) {
      let tr = 0;
      const rOff = r * n * n;
      const sOff = s * n * n;
      for (let i = 0; i < n * n; i++) tr += V[rOff + i] * V[sOff + i];
      G[r * m + s] = tr / n;
    }
  }
  const evals = symEigenvalues(G, m);
  return { bits: vnEntropy(evals), evals: evals.map(x => +x.toFixed(6)) };
}

function applyWord(env, word, x) {
  let cur = x;
  for (const s of word) cur = env.ops[s][cur];
  return cur;
}

function sampleWords(alpha, L, maxWords, seed) {
  const total = Math.pow(alpha.length, L);
  if (total <= maxWords) {
    const out = [];
    const rec = (cur) => {
      if (cur.length === L) { out.push(cur); return; }
      for (const a of alpha) rec([...cur, a]);
    };
    rec([]);
    return out;
  }
  const rng = mulberry32(seed + 97 * L);
  const seen = new Set();
  const out = [];
  while (out.length < maxWords) {
    const w = [];
    for (let i = 0; i < L; i++) w.push(alpha[Math.floor(rng() * alpha.length)]);
    const key = w.join('');
    if (!seen.has(key)) { seen.add(key); out.push(w); }
  }
  return out;
}

// ============================================================================
// PART A: Full Stinespring-CPTP — Inspect CE-11 on s4_natural + Kraus entropy on mixed_n8
// ============================================================================
function applyCPTP(V, m, n, rho) {
  // rho: n x n -> sum_r K_r rho K_r^T
  const out = new Float64Array(n * n);
  for (let r = 0; r < m; r++) {
    const Kr = V.subarray(r * n * n, (r + 1) * n * n);
    const tmp = matmul(Kr, rho, n, n, n);
    // out += tmp * Kr^T
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let k = 0; k < n; k++) s += tmp[i * n + k] * Kr[j * n + k];
        out[i * n + j] += s;
      }
    }
  }
  return out;
}

function trainFullCPTP(envName, seed, steps = 900, lr = 0.25) {
  const env = ENVS[envName];
  const { n, alpha, m } = env;
  const rows = m * n;
  const rng = mulberry32(seed * 1337 + 42);
  const Vs = {};
  const Mom = {};
  for (const a of alpha) {
    const raw = new Float64Array(rows * n);
    for (let i = 0; i < raw.length; i++) raw[i] = randn(rng);
    Vs[a] = polarRetract(raw, rows, n, 15);
    Mom[a] = new Float64Array(rows * n);
  }
  // Prebuild pure basis density matrices e_x e_x^T
  const basisRho = [];
  for (let x = 0; x < n; x++) {
    const r = new Float64Array(n * n);
    r[x * n + x] = 1;
    basisRho.push(r);
  }
  const words2 = [];
  for (const a of alpha) for (const b of alpha) words2.push([a, b]);

  let lastLoss = 0;
  for (let step = 0; step < steps; step++) {
    const grads = {};
    for (const a of alpha) grads[a] = new Float64Array(rows * n);
    let loss = 0;
    // Cache rho1[a][x] = E_a(e_x e_x^T)
    const rho1 = {};
    for (const a of alpha) {
      rho1[a] = [];
      for (let x = 0; x < n; x++) rho1[a].push(applyCPTP(Vs[a], m, n, basisRho[x]));
    }
    for (const [a, b] of words2) {
      const Va = Vs[a], Vb = Vs[b];
      const Ga = grads[a], Gb = grads[b];
      for (let x = 0; x < n; x++) {
        const r1 = rho1[a][x];
        const r2 = applyCPTP(Vb, m, n, r1);
        const y = applyWord(env, [a, b], x);
        // Loss = ||r2 - e_y e_y^T||_F^2
        const dR2 = new Float64Array(n * n);
        for (let i = 0; i < n * n; i++) {
          const diff = r2[i] - (i === y * n + y ? 1 : 0);
          loss += diff * diff;
          dR2[i] = 2 * diff;
        }
        // Backprop through E_b: dKb_r += 2 * dR2 * Kb_r * r1 (since dR2, r1 symmetric)
        // and dR1 = sum_r Kb_r^T * dR2 * Kb_r
        const dR1 = new Float64Array(n * n);
        for (let r = 0; r < m; r++) {
          const off = r * n * n;
          const Kr = Vb.subarray(off, off + n * n);
          const dR2_Kr = matmul(dR2, Kr, n, n, n);
          const gK = matmul(dR2_Kr, r1, n, n, n);
          for (let i = 0; i < n * n; i++) Gb[off + i] += 2 * gK[i];
          const KrT_dR2_Kr = matmulATB(Kr, dR2_Kr, n, n, n);
          for (let i = 0; i < n * n; i++) dR1[i] += KrT_dR2_Kr[i];
        }
        // Backprop through E_a on basisRho[x]: r0 only has (x,x)=1!
        for (let r = 0; r < m; r++) {
          const off = r * n * n;
          const Kr = Va.subarray(off, off + n * n);
          // (dR1 * Kr)[:, x] goes into column x of Ga_r
          for (let i = 0; i < n; i++) {
            let s = 0;
            for (let k = 0; k < n; k++) s += dR1[i * n + k] * Kr[k * n + x];
            Ga[off + i * n + x] += 2 * s;
          }
        }
      }
    }
    lastLoss = loss;
    const curLr = lr * (0.5 * (1 + Math.cos(Math.PI * step / steps)) + 0.05);
    const scale = 1 / (words2.length * n);
    for (const a of alpha) {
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

  function evalLen(L) {
    const ws = sampleWords(alpha, L, 64, 123);
    let ok = 0, tot = 0, maxTrErr = 0, maxOffDiag = 0;
    for (const w of ws) {
      for (let x = 0; x < n; x++) {
        let rho = basisRho[x];
        for (const sym of w) rho = applyCPTP(Vs[sym], m, n, rho);
        let tr = 0, bestI = 0, bestV = -1e9;
        for (let i = 0; i < n; i++) {
          const v = rho[i * n + i];
          tr += v;
          if (v > bestV) { bestV = v; bestI = i; }
          for (let j = 0; j < n; j++) {
            if (i !== j) maxOffDiag = Math.max(maxOffDiag, Math.abs(rho[i * n + j]));
          }
        }
        maxTrErr = Math.max(maxTrErr, Math.abs(tr - 1));
        if (bestI === applyWord(env, w, x)) ok++;
        tot++;
      }
    }
    return { acc: ok / tot, maxTrErr, maxOffDiag };
  }

  const e1 = evalLen(1), e2 = evalLen(2), e3 = evalLen(3), e10 = evalLen(10);
  const envEntropies = {};
  for (const a of alpha) envEntropies[a] = stinespringEnvEntropyBits(Vs[a], m, n);

  // Check if L1 state matches Householder H_n e_{a(x)} e_{a(x)}^T H_n^T
  let householderErr = 0;
  for (const a of alpha) {
    for (let x = 0; x < n; x++) {
      const r1 = applyCPTP(Vs[a], m, n, basisRho[x]);
      const y = env.ops[a][x];
      // H_n e_y = (2/n)*1 - e_y
      const v = new Float64Array(n);
      for (let i = 0; i < n; i++) v[i] = 2 / n - (i === y ? 1 : 0);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const d = r1[i * n + j] - v[i] * v[j];
          householderErr += d * d;
        }
      }
    }
  }
  householderErr = Math.sqrt(householderErr / (alpha.length * n));

  return {
    seed,
    loss: +lastLoss.toExponential(3),
    L1: +e1.acc.toFixed(4),
    L2: +e2.acc.toFixed(4),
    L3: +e3.acc.toFixed(4),
    L10: +e10.acc.toFixed(4),
    trErr10: +e10.maxTrErr.toExponential(2),
    L1OffDiag: +e1.maxOffDiag.toFixed(4),
    householderErr: +householderErr.toExponential(3),
    envEntropies,
  };
}

// ============================================================================
// PART B: Born-Stiefel (Decohered Stinespring) Transport: M_ij = sum_r (K_{r,ij})^2
// ============================================================================
function bornMatrix(V, m, n) {
  const M = new Float64Array(n * n);
  for (let r = 0; r < m; r++) {
    const off = r * n * n;
    for (let i = 0; i < n * n; i++) {
      const v = V[off + i];
      M[i] += v * v;
    }
  }
  return M;
}

function trainBornStiefel(envName, seed, steps = 1200, lr = 0.4) {
  const env = ENVS[envName];
  const { n, alpha, m } = env;
  const rows = m * n;
  const rng = mulberry32(seed * 7919 + 101);
  const Vs = {};
  const Mom = {};
  for (const a of alpha) {
    const raw = new Float64Array(rows * n);
    for (let i = 0; i < raw.length; i++) raw[i] = randn(rng);
    Vs[a] = polarRetract(raw, rows, n, 15);
    Mom[a] = new Float64Array(rows * n);
  }
  const words2 = [];
  const targets = [];
  for (const a of alpha) {
    for (const b of alpha) {
      words2.push([a, b]);
      const T = new Float64Array(n * n);
      for (let x = 0; x < n; x++) {
        const y = applyWord(env, [a, b], x);
        T[y * n + x] = 1;
      }
      targets.push(T);
    }
  }

  let lastLoss = 0;
  for (let step = 0; step < steps; step++) {
    const Ms = {};
    const dMs = {};
    for (const a of alpha) {
      Ms[a] = bornMatrix(Vs[a], m, n);
      dMs[a] = new Float64Array(n * n);
    }
    let loss = 0;
    for (let wIdx = 0; wIdx < words2.length; wIdx++) {
      const [a, b] = words2[wIdx];
      const Ma = Ms[a], Mb = Ms[b], T = targets[wIdx];
      const P = matmul(Mb, Ma, n, n, n);
      const dP = new Float64Array(n * n);
      for (let i = 0; i < n * n; i++) {
        const diff = P[i] - T[i];
        loss += diff * diff;
        dP[i] = 2 * diff;
      }
      // dMb += dP * Ma^T; dMa += Mb^T * dP
      const dMb = dMs[b], dMa = dMs[a];
      for (let i = 0; i < n; i++) {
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
    const scale = 1 / (words2.length * n);
    for (const a of alpha) {
      const Va = Vs[a];
      const dM = dMs[a];
      const G = new Float64Array(rows * n);
      for (let r = 0; r < m; r++) {
        const off = r * n * n;
        for (let i = 0; i < n * n; i++) {
          G[off + i] = 2 * Va[off + i] * dM[i] * scale;
        }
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
  let maxColErr = 0;
  for (const a of alpha) {
    Ms[a] = bornMatrix(Vs[a], m, n);
    for (let x = 0; x < n; x++) {
      let s = 0;
      for (let y = 0; y < n; y++) s += Ms[a][y * n + x];
      maxColErr = Math.max(maxColErr, Math.abs(s - 1));
    }
  }

  function evalLen(L) {
    const ws = sampleWords(alpha, L, 64, 123);
    let ok = 0, tot = 0, maxMassErr = 0;
    for (const w of ws) {
      let P = new Float64Array(n * n);
      for (let i = 0; i < n; i++) P[i * n + i] = 1;
      for (const sym of w) P = matmul(Ms[sym], P, n, n, n);
      for (let x = 0; x < n; x++) {
        let bestY = 0, bestV = -1e9, colSum = 0;
        for (let y = 0; y < n; y++) {
          const v = P[y * n + x];
          colSum += v;
          if (v > bestV) { bestV = v; bestY = y; }
        }
        maxMassErr = Math.max(maxMassErr, Math.abs(colSum - 1));
        if (bestY === applyWord(env, w, x)) ok++;
        tot++;
      }
    }
    return { acc: ok / tot, maxMassErr };
  }

  const e1 = evalLen(1), e2 = evalLen(2), e3 = evalLen(3), e10 = evalLen(10), e20 = evalLen(20);
  const envEntropies = {};
  for (const a of alpha) envEntropies[a] = stinespringEnvEntropyBits(Vs[a], m, n);

  return {
    seed,
    loss: +lastLoss.toExponential(3),
    L1: +e1.acc.toFixed(4),
    L2: +e2.acc.toFixed(4),
    L3: +e3.acc.toFixed(4),
    L10: +e10.acc.toFixed(4),
    L20: +e20.acc.toFixed(4),
    massErr20: +e20.maxMassErr.toExponential(2),
    colErr: +maxColErr.toExponential(2),
    envEntropies,
  };
}

const results = { partA_fullCPTP: {}, partB_bornStiefel: {} };

console.log('=== PART A: Full Stinespring-CPTP Diagnostic (CE-11 on s4 + Autonomous Reversibility on mixed_n8) ===');
for (const envName of ['s4_natural', 'mixed_n8', 'aperiodic_n8']) {
  const runs = [];
  for (let s = 0; s < 6; s++) runs.push(trainFullCPTP(envName, s, 900, 0.25));
  results.partA_fullCPTP[envName] = runs;
  console.log(`\n[Full CPTP] ${envName}:`);
  for (const r of runs) {
    const entStr = Object.entries(r.envEntropies).map(([k, v]) => `${k}:${v.bits.toFixed(3)}b`).join(' ');
    console.log(`  seed=${r.seed} loss=${r.loss} L1=${r.L1} L2=${r.L2} L3=${r.L3} L10=${r.L10} L1OffDiag=${r.L1OffDiag} H_err=${r.householderErr} S_env=[${entStr}]`);
  }
}

console.log('\n=== PART B: Born-Stiefel (Decohered Stinespring) across ALL 5 Environments (10 seeds, L=2 ONLY, NO PGC, NO CURATOR) ===');
for (const envName of Object.keys(ENVS)) {
  const runs = [];
  for (let s = 0; s < 10; s++) runs.push(trainBornStiefel(envName, s, 1200, 0.45));
  results.partB_bornStiefel[envName] = runs;
  const zeroLoss = runs.filter(r => r.loss < 1e-4);
  const zeroAndL3 = zeroLoss.filter(r => r.L3 === 1);
  const allL3 = runs.filter(r => r.L3 === 1);
  const allL20 = runs.filter(r => r.L20 === 1);
  console.log(`\n[Born-Stiefel] ${envName}: zeroLoss=${zeroLoss.length}/10, L3=1|zeroLoss=${zeroAndL3.length}/${zeroLoss.length}, L3=1 total=${allL3.length}/10, L20=1 total=${allL20.length}/10`);
  for (const r of runs) {
    const entStr = Object.entries(r.envEntropies).map(([k, v]) => `${k}:${v.bits.toFixed(3)}b`).join(' ');
    console.log(`  seed=${r.seed} loss=${r.loss} L2=${r.L2} L3=${r.L3} L10=${r.L10} L20=${r.L20} massErr20=${r.massErr20} S_env=[${entStr}]`);
  }
}

fs.writeFileSync(path.join(__DIR, 'exp1_results.json'), JSON.stringify(results, null, 2));
console.log('\nSaved /tmp/hexcore_cycle4_research/exp1_results.json');
