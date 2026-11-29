import path from 'path';
import { fileURLToPath } from 'url';
const __DIR = path.dirname(fileURLToPath(import.meta.url));
import fs from 'fs';

const ENVS = {
  s4_natural: { n: 4, alpha: ['a', 'b', 'c'], ops: { a: [1,2,3,0], b: [1,0,2,3], c: [0,2,1,3] }, m: 2 },
  s5_natural: { n: 5, alpha: ['a', 'b', 'c', 'd'], ops: { a: [1,2,3,4,0], b: [1,0,2,3,4], c: [0,2,1,3,4], d: [4,3,2,1,0] }, m: 2 },
  c4_cycle:   { n: 4, alpha: ['a', 'b'], ops: { a: [1,2,3,0], b: [3,0,1,2] }, m: 2 },
  aperiodic_n8: { n: 8, alpha: ['a', 'b', 'c', 'd'], ops: { a: [1,2,3,4,5,6,7,7], b: [0,0,1,2,3,4,5,6], c: [0,0,2,2,4,5,6,7], d: [0,1,2,3,4,4,6,6] }, m: 3 },
  mixed_n8:   { n: 8, alpha: ['a', 'b', 'c', 'd'], ops: { a: [1,2,3,4,5,6,7,0], b: [0,0,2,3,4,4,6,7], c: [1,0,3,2,5,4,7,6], d: [0,2,1,4,3,6,5,7] }, m: 3 },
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
function vnEntropyBits(evals) {
  let H = 0;
  for (const e of evals) if (e > 1e-12) H -= e * Math.log2(e);
  return H;
}
function applyCPTP(V, m, n, rho) {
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
function applyWord(env, w, x) {
  let c = x;
  for (const s of w) c = env.ops[s][c];
  return c;
}
function sampleWords(alpha, L, maxW, seed) {
  if (Math.pow(alpha.length, L) <= maxW) {
    const out = [];
    const rec = (c) => { if (c.length === L) { out.push(c); return; } for (const a of alpha) rec([...c, a]); };
    rec([]);
    return out;
  }
  const rng = mulberry32(seed + 97 * L);
  const out = [];
  for (let i = 0; i < maxW; i++) {
    const w = [];
    for (let j = 0; j < L; j++) w.push(alpha[Math.floor(rng() * alpha.length)]);
    out.push(w);
  }
  return out;
}

// Train Stinespring-CPTP with optional Annealed Off-Diagonal Decoherence Regularizer (ZERO extra labels!)
// Reg = lambda_coh * sum_{a, x} || E_a(e_x e_x^T) - diag(E_a(e_x e_x^T)) ||_F^2
function trainAnnealedCPTP(envName, seed, { steps = 1000, lr = 0.6, cohMax = 0.25, cohStartFrac = 0.15, inspect = false } = {}) {
  const env = ENVS[envName];
  const { n, alpha, m } = env;
  const rows = m * n;
  const rng = mulberry32(seed * 1337 + 42);
  const Vs = {}, Mom = {};
  for (const a of alpha) {
    const raw = new Float64Array(rows * n);
    for (let i = 0; i < raw.length; i++) raw[i] = randn(rng);
    Vs[a] = polarRetract(raw, rows, n, 15);
    Mom[a] = new Float64Array(rows * n);
  }
  const basisRho = [];
  for (let x = 0; x < n; x++) {
    const r = new Float64Array(n * n);
    r[x * n + x] = 1;
    basisRho.push(r);
  }
  const words2 = [];
  for (const a of alpha) for (const b of alpha) words2.push([a, b]);

  let lastL2Loss = 0;
  for (let step = 0; step < steps; step++) {
    const grads = {};
    for (const a of alpha) grads[a] = new Float64Array(rows * n);
    let l2Loss = 0;
    const rho1 = {};
    for (const a of alpha) {
      rho1[a] = [];
      for (let x = 0; x < n; x++) rho1[a].push(applyCPTP(Vs[a], m, n, basisRho[x]));
    }
    for (const [a, b] of words2) {
      const Va = Vs[a], Vb = Vs[b], Ga = grads[a], Gb = grads[b];
      for (let x = 0; x < n; x++) {
        const r1 = rho1[a][x];
        const r2 = applyCPTP(Vb, m, n, r1);
        const y = applyWord(env, [a, b], x);
        const dR2 = new Float64Array(n * n);
        for (let i = 0; i < n * n; i++) {
          const diff = r2[i] - (i === y * n + y ? 1 : 0);
          l2Loss += diff * diff;
          dR2[i] = 2 * diff;
        }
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
        for (let r = 0; r < m; r++) {
          const off = r * n * n;
          const Kr = Va.subarray(off, off + n * n);
          for (let i = 0; i < n; i++) {
            let s = 0;
            for (let k = 0; k < n; k++) s += dR1[i * n + k] * Kr[k * n + x];
            Ga[off + i * n + x] += 2 * s;
          }
        }
      }
    }
    // Annealed off-diagonal decoherence penalty on L=1 (ZERO LABELS REQUIRED!)
    const frac = step / steps;
    const lamCoh = cohMax > 0 && frac >= cohStartFrac
      ? cohMax * Math.min(1, (frac - cohStartFrac) / 0.35)
      : 0;
    if (lamCoh > 0) {
      const wCoh = lamCoh * alpha.length; // scale comparable to L2 terms
      for (const a of alpha) {
        const Va = Vs[a], Ga = grads[a];
        for (let x = 0; x < n; x++) {
          const r1 = rho1[a][x];
          // dReg/dR1 has 2 * wCoh * r1[i,j] for i != j, 0 on diagonal
          for (let r = 0; r < m; r++) {
            const off = r * n * n;
            const Kr = Va.subarray(off, off + n * n);
            for (let i = 0; i < n; i++) {
              let s = 0;
              for (let k = 0; k < n; k++) {
                if (i !== k) s += r1[i * n + k] * Kr[k * n + x];
              }
              Ga[off + i * n + x] += 4 * wCoh * s;
            }
          }
        }
      }
    }
    lastL2Loss = l2Loss;
    const curLr = lr * (0.5 * (1 + Math.cos(Math.PI * step / steps)) + 0.05);
    const scale = 1 / (alpha.length * n); // per-operator normalization!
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
    let ok = 0, tot = 0, maxTrErr = 0;
    for (const w of ws) {
      for (let x = 0; x < n; x++) {
        let rho = basisRho[x];
        for (const sym of w) rho = applyCPTP(Vs[sym], m, n, rho);
        let tr = 0, bestI = 0, bestV = -1e9;
        for (let i = 0; i < n; i++) {
          const v = rho[i * n + i];
          tr += v;
          if (v > bestV) { bestV = v; bestI = i; }
        }
        maxTrErr = Math.max(maxTrErr, Math.abs(tr - 1));
        if (bestI === applyWord(env, w, x)) ok++;
        tot++;
      }
    }
    return { acc: ok / tot, maxTrErr };
  }

  // Compute EXACT basis-invariant Landauer entropy drop: log2(n) - S(E_a(I/n))
  const rhoMix = new Float64Array(n * n);
  for (let i = 0; i < n; i++) rhoMix[i * n + i] = 1 / n;
  const landauerBits = {};
  for (const a of alpha) {
    const outMix = applyCPTP(Vs[a], m, n, rhoMix);
    const evals = symEigenvalues(outMix, n);
    landauerBits[a] = +(Math.log2(n) - vnEntropyBits(evals)).toFixed(4);
  }

  let inspection = null;
  if (inspect) {
    const r1_a0 = applyCPTP(Vs['a'], m, n, basisRho[0]);
    const mat = [];
    for (let i = 0; i < n; i++) {
      const row = [];
      for (let j = 0; j < n; j++) row.push(+r1_a0[i * n + j].toFixed(4));
      mat.push(row);
    }
    inspection = { rho1_a_on_e0: mat, evals_rho1: symEigenvalues(r1_a0, n).map(x => +x.toFixed(4)) };
  }

  const e1 = evalLen(1), e2 = evalLen(2), e3 = evalLen(3), e10 = evalLen(10), e20 = evalLen(20);
  return {
    seed,
    loss: +lastL2Loss.toExponential(3),
    L1: +e1.acc.toFixed(4),
    L2: +e2.acc.toFixed(4),
    L3: +e3.acc.toFixed(4),
    L10: +e10.acc.toFixed(4),
    L20: +e20.acc.toFixed(4),
    trErr20: +e20.maxTrErr.toExponential(2),
    landauerBits,
    inspection,
  };
}

// 1. Inspect s4_natural seed=1 WITHOUT decoherence (CE-11 mystery: what is 0.3339?!)
console.log('=== 1. Inspecting CE-11 on s4_natural seed=1 (cohMax=0) ===');
const ce11 = trainAnnealedCPTP('s4_natural', 1, { steps: 900, lr: 0.15, cohMax: 0, inspect: true });
console.log(JSON.stringify(ce11, null, 2));

// 2. Benchmark Annealed-Decoherence Stinespring-CPTP (ZERO extra labels, ZERO PGC, ZERO Curator!)
console.log('\n=== 2. Annealed-Decoherence Stinespring-CPTP (6 seeds per env, L=2 ONLY!) ===');
const summary = { ce11_inspect: ce11, annealed_cptp: {} };
for (const envName of Object.keys(ENVS)) {
  const runs = [];
  for (let s = 0; s < 6; s++) {
    runs.push(trainAnnealedCPTP(envName, s, { steps: 1000, lr: 0.45, cohMax: 0.4, cohStartFrac: 0.15 }));
  }
  summary.annealed_cptp[envName] = runs;
  const z = runs.filter(r => r.loss < 1e-3);
  const l3ok = runs.filter(r => r.L3 === 1);
  const l20ok = runs.filter(r => r.L20 === 1);
  console.log(`\n[Annealed-CPTP] ${envName}: zeroLoss=${z.length}/6, L3=1: ${l3ok.length}/6, L20=1: ${l20ok.length}/6`);
  for (const r of runs) {
    console.log(`  seed=${r.seed} loss=${r.loss} L2=${r.L2} L3=${r.L3} L10=${r.L10} L20=${r.L20} trErr20=${r.trErr20} dS_Landauer=${JSON.stringify(r.landauerBits)}`);
  }
}

fs.writeFileSync(path.join(__DIR, 'exp1c_annealed_cptp.json'), JSON.stringify(summary, null, 2));
console.log('\nSaved /tmp/hexcore_cycle4_research/exp1c_annealed_cptp.json');
