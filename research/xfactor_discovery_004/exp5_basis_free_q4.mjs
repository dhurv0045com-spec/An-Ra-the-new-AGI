import path from 'path';
import { fileURLToPath } from 'url';
const __DIR = path.dirname(fileURLToPath(import.meta.url));
import fs from 'fs';

// Experiment 5 (Q4): Basis-Free Overparameterized Latent Space (d = 8 > n = 4 on s4_natural)
// States are embedded via a RANDOM unknown orthogonal frame E in St(d, n), so states rho_x = (E e_x)(E e_x)^T
// have DENSE off-diagonal entries in ambient R^d (no canonical basis!).
// Tests BOTH:
//   1. Unconstrained Stinespring-CPTP in R^8 (demonstrating BOTH CE-11 coherence escape AND Theorem 6A
//      CPTP Pipeline Escape into the 4D unused orthogonal complement E_perp!)
//   2. Basis-Free Commutative-Closure Stinespring-CPTP using ONLY O(d)-invariant, label-free regularizers:
//        L_close = sum_{a,x} (1 - Tr(P_S E_a(rho_x)))^2   (prevents E_perp pipeline escape)
//        L_comm  = sum_{a,x,y} || [E_a(rho_x), rho_y] ||_F^2 (prevents CE-11 coherence gauge without canonical basis!)

const n = 4, d = 8, m = 2, rows = m * d;
const alpha = ['a', 'b', 'c'];
const ops = { a: [1, 2, 3, 0], b: [1, 0, 2, 3], c: [0, 2, 1, 3] };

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
function polarRetract(V, r, c, iters = 12) {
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
function applyCPTP(V, rho) {
  const out = new Float64Array(d * d);
  for (let r = 0; r < m; r++) {
    const Kr = V.subarray(r * d * d, (r + 1) * d * d);
    const tmp = matmul(Kr, rho, d, d, d);
    for (let i = 0; i < d; i++)
      for (let j = 0; j < d; j++) {
        let s = 0;
        for (let k = 0; k < d; k++) s += tmp[i * d + k] * Kr[j * d + k];
        out[i * d + j] += s;
      }
  }
  return out;
}
function applyWord(w, x) {
  let c = x;
  for (const s of w) c = ops[s][c];
  return c;
}

function runLatent(seed, useBasisFreeClosure) {
  const rng = mulberry32(seed * 6151 + 77);
  // Random unknown orthogonal frame E in St(d=8, n=4)
  const rawE = new Float64Array(d * n);
  for (let i = 0; i < rawE.length; i++) rawE[i] = randn(rng);
  const E = polarRetract(rawE, d, n, 18); // d x n orthonormal columns!

  // Latent pure density states rho_x = psi_x psi_x^T in S_+^8 (DENSE off-diagonals!)
  const stateRhos = [];
  const P_S = new Float64Array(d * d); // Empirical state-space projector sum_x rho_x
  for (let x = 0; x < n; x++) {
    const r = new Float64Array(d * d);
    for (let i = 0; i < d; i++)
      for (let j = 0; j < d; j++) {
        const v = E[i * n + x] * E[j * n + x];
        r[i * d + j] = v;
        P_S[i * d + j] += v;
      }
    stateRhos.push(r);
  }
  const P_perp = new Float64Array(d * d);
  for (let i = 0; i < d * d; i++) P_perp[i] = (Math.floor(i / d) === i % d ? 1 : 0) - P_S[i];

  const Vs = {}, Mom = {};
  for (const a of alpha) {
    const raw = new Float64Array(rows * d);
    for (let i = 0; i < raw.length; i++) raw[i] = randn(rng);
    Vs[a] = polarRetract(raw, rows, d, 15);
    Mom[a] = new Float64Array(rows * d);
  }
  const words2 = [];
  for (const a of alpha) for (const b of alpha) words2.push([a, b]);

  const steps = 650;
  let lastLoss = 0;
  for (let step = 0; step < steps; step++) {
    const grads = {};
    for (const a of alpha) grads[a] = new Float64Array(rows * d);
    let loss = 0;
    const rho1 = {};
    for (const a of alpha) {
      rho1[a] = [];
      for (let x = 0; x < n; x++) rho1[a].push(applyCPTP(Vs[a], stateRhos[x]));
    }
    for (const [a, b] of words2) {
      const Va = Vs[a], Vb = Vs[b], Ga = grads[a], Gb = grads[b];
      for (let x = 0; x < n; x++) {
        const r1 = rho1[a][x];
        const r2 = applyCPTP(Vb, r1);
        const y = applyWord([a, b], x);
        const target = stateRhos[y];
        const dR2 = new Float64Array(d * d);
        for (let i = 0; i < d * d; i++) {
          const diff = r2[i] - target[i];
          loss += diff * diff;
          dR2[i] = 2 * diff;
        }
        const dR1 = new Float64Array(d * d);
        for (let r = 0; r < m; r++) {
          const off = r * d * d;
          const Kr = Vb.subarray(off, off + d * d);
          const dR2_Kr = matmul(dR2, Kr, d, d, d);
          const gK = matmul(dR2_Kr, r1, d, d, d);
          for (let i = 0; i < d * d; i++) Gb[off + i] += 2 * gK[i];
          const KrT_dR2_Kr = matmulATB(Kr, dR2_Kr, d, d, d);
          for (let i = 0; i < d * d; i++) dR1[i] += KrT_dR2_Kr[i];
        }
        // Backprop through Va on stateRhos[x]
        for (let r = 0; r < m; r++) {
          const off = r * d * d;
          const Kr = Va.subarray(off, off + d * d);
          const dR1_Kr = matmul(dR1, Kr, d, d, d);
          const gK = matmul(dR1_Kr, stateRhos[x], d, d, d);
          for (let i = 0; i < d * d; i++) Ga[off + i] += 2 * gK[i];
        }
      }
    }

    // Basis-Free O(d)-Invariant Regularizers (ZERO labels, ZERO canonical basis!):
    // 1. Subspace closure: L_close = lamClose * Tr(P_perp r1)  (linear in r1 since r1 >= 0, P_perp >= 0!)
    // 2. Commutativity:    L_comm  = lamComm * sum_y || [r1, rho_y] ||_F^2
    //    d/dr1 || r1 A - A r1 ||_F^2 = 2 * ( (r1 A - A r1) A - A (r1 A - A r1) ) = 2 * [ [r1, A], A ] (for symmetric A)
    //    Wait: check sign! Let C = r1 A - A r1 (skew-symmetric!).
    //    d/dr1 Tr(C^T C) = d/dr1 Tr((A r1 - r1 A)(r1 A - A r1)) = 2 (C^T A - A C^T) = 2 (A C - C A)!
    if (useBasisFreeClosure) {
      const frac = step / steps;
      const lamClose = 1.5;
      const lamComm = frac >= 0.15 ? 1.5 * Math.min(1, (frac - 0.15) / 0.35) : 0;
      for (const a of alpha) {
        const Va = Vs[a], Ga = grads[a];
        for (let x = 0; x < n; x++) {
          const r1 = rho1[a][x];
          const dR1 = new Float64Array(d * d);
          // Gradient of lamClose * Tr(P_perp r1) wrt r1 is lamClose * P_perp
          for (let i = 0; i < d * d; i++) dR1[i] += lamClose * P_perp[i];
          if (lamComm > 0) {
            for (let y = 0; y < n; y++) {
              const A = stateRhos[y];
              const rA = matmul(r1, A, d, d, d);
              const Ar = matmul(A, r1, d, d, d);
              const C = new Float64Array(d * d);
              for (let i = 0; i < d * d; i++) C[i] = rA[i] - Ar[i];
              const AC = matmul(A, C, d, d, d);
              const CA = matmul(C, A, d, d, d);
              for (let i = 0; i < d * d; i++) dR1[i] += 2 * lamComm * (CA[i] - AC[i]);
            }
          }
          for (let r = 0; r < m; r++) {
            const off = r * d * d;
            const Kr = Va.subarray(off, off + d * d);
            const dR1_Kr = matmul(dR1, Kr, d, d, d);
            const gK = matmul(dR1_Kr, stateRhos[x], d, d, d);
            for (let i = 0; i < d * d; i++) Ga[off + i] += 2 * gK[i];
          }
        }
      }
    }

    lastLoss = loss;
    const curLr = 0.35 * (0.5 * (1 + Math.cos(Math.PI * step / steps)) + 0.05);
    const scale = 1 / (alpha.length * n);
    for (const a of alpha) {
      const G = grads[a];
      for (let i = 0; i < G.length; i++) G[i] *= scale;
      const Gtan = stiefelProject(Vs[a], G, rows, d);
      const M = Mom[a];
      for (let i = 0; i < M.length; i++) M[i] = 0.85 * M[i] + Gtan[i];
      const Mtan = stiefelProject(Vs[a], M, rows, d);
      const Vnew = new Float64Array(rows * d);
      for (let i = 0; i < Vnew.length; i++) Vnew[i] = Vs[a][i] - curLr * Mtan[i];
      Vs[a] = polarRetract(Vnew, rows, d, 10);
    }
  }

  // Evaluate accuracy via basis-free fidelity Tr(rho_pred * rho_y) and measure E_perp leakage at L=1!
  let leakageL1 = 0;
  for (const a of alpha) {
    for (let x = 0; x < n; x++) {
      const r1 = applyCPTP(Vs[a], stateRhos[x]);
      let leak = 0;
      for (let i = 0; i < d * d; i++) leak += P_perp[i] * r1[i];
      leakageL1 += leak;
    }
  }
  leakageL1 /= (alpha.length * n);

  function evalLen(L) {
    const rngE = mulberry32(555 + 31 * L);
    const ws = [];
    if (L <= 3) {
      const rec = (c) => { if (c.length === L) { ws.push(c); return; } for (const a of alpha) rec([...c, a]); };
      rec([]);
    } else {
      for (let i = 0; i < 64; i++) {
        const w = [];
        for (let j = 0; j < L; j++) w.push(alpha[Math.floor(rngE() * alpha.length)]);
        ws.push(w);
      }
    }
    let ok = 0, tot = 0;
    for (const w of ws) {
      for (let x = 0; x < n; x++) {
        let rho = stateRhos[x];
        for (const sym of w) rho = applyCPTP(Vs[sym], rho);
        let bestY = 0, bestFid = -1e9;
        for (let y = 0; y < n; y++) {
          let fid = 0;
          const sy = stateRhos[y];
          for (let i = 0; i < d * d; i++) fid += rho[i] * sy[i];
          if (fid > bestFid) { bestFid = fid; bestY = y; }
        }
        if (bestY === applyWord(w, x)) ok++;
        tot++;
      }
    }
    return +(ok / tot).toFixed(4);
  }

  return {
    seed,
    mode: useBasisFreeClosure ? 'basis_free_commutative_closure' : 'unconstrained_latent_cptp',
    loss: +lastLoss.toExponential(3),
    leakageL1: +leakageL1.toFixed(4),
    L1: evalLen(1),
    L2: evalLen(2),
    L3: evalLen(3),
    L10: evalLen(10),
  };
}

const out = { unconstrained: [], basis_free_closure: [] };
for (let s = 0; s < 5; s++) {
  out.unconstrained.push(runLatent(s, false));
  out.basis_free_closure.push(runLatent(s, true));
}
fs.writeFileSync(path.join(__DIR, 'exp5_basis_free_q4.json'), JSON.stringify(out, null, 2));
console.log('=== Experiment 5 (Q4): Basis-Free Rotated Latent Space (d=8 > n=4 on s4_natural, L=2 ONLY) ===');
console.log('Unconstrained Latent CPTP (exhibits CPTP Pipeline Escape into E_perp!):');
for (const r of out.unconstrained) console.log(' ', JSON.stringify(r));
console.log('Basis-Free Commutative-Closure CPTP (O(d)-invariant, ZERO labels!):');
for (const r of out.basis_free_closure) console.log(' ', JSON.stringify(r));
