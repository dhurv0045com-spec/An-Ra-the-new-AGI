import path from 'path';
import { fileURLToPath } from 'url';
const __DIR = path.dirname(fileURLToPath(import.meta.url));
import fs from 'fs';

// Verify that aperiodic_n8's L=2 loss landscape has STRICTLY POSITIVE-LOSS LOCAL MINIMA
// near quasi-involutions J_0 = I - 2 e0 e0^T and Z = (2,3,0,1,4,5,6,7),
// proving NO post-hoc linear canonicalizer can cure them (No-Go Theorem 9).
const n = 8;
const alpha = ['a', 'b', 'c', 'd'];
const ops = {
  a: [1, 2, 3, 4, 5, 6, 7, 7],
  b: [0, 0, 1, 2, 3, 4, 5, 6],
  c: [0, 0, 2, 2, 4, 5, 6, 7],
  d: [0, 1, 2, 3, 4, 4, 6, 6],
};

function toMat(mp) {
  const M = new Float64Array(n * n);
  for (let x = 0; x < n; x++) M[mp[x] * n + x] = 1;
  return M;
}
function matmul(A, B) {
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let k = 0; k < n; k++) {
      const a = A[i * n + k];
      if (a === 0) continue;
      for (let j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
    }
  return C;
}

const Ts = {};
for (const a of alpha) Ts[a] = toMat(ops[a]);
const pairs = [];
for (const a of alpha) for (const b of alpha) pairs.push({ a, b, T: matmul(Ts[b], Ts[a]) });

function lossAndGrad(Ms, consMu = 0.0) {
  let loss = 0;
  const grads = {};
  for (const a of alpha) grads[a] = new Float64Array(n * n);
  for (const { a, b, T } of pairs) {
    const Ma = Ms[a], Mb = Ms[b];
    const P = matmul(Mb, Ma);
    const dP = new Float64Array(n * n);
    for (let i = 0; i < n * n; i++) {
      const diff = P[i] - T[i];
      loss += diff * diff;
      dP[i] = 2 * diff;
    }
    const ga = grads[a], gb = grads[b];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let sa = 0, sb = 0;
        for (let k = 0; k < n; k++) {
          sb += dP[i * n + k] * Ma[j * n + k];
          sa += Mb[k * n + i] * dP[k * n + j];
        }
        gb[i * n + j] += sb;
        ga[i * n + j] += sa;
      }
    }
  }
  if (consMu > 0) {
    for (const a of alpha) {
      const M = Ms[a], g = grads[a];
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let i = 0; i < n; i++) s += M[i * n + j];
        const diff = s - 1;
        loss += consMu * diff * diff;
        for (let i = 0; i < n; i++) g[i * n + j] += 2 * consMu * diff;
      }
    }
  }
  let gnorm = 0;
  for (const a of alpha) for (let i = 0; i < n * n; i++) gnorm += grads[a][i] * grads[a][i];
  return { loss, grads, gnorm: Math.sqrt(gnorm) };
}

function pack(Ms) {
  const v = new Float64Array(4 * n * n);
  alpha.forEach((a, idx) => v.set(Ms[a], idx * n * n));
  return v;
}
function unpack(v) {
  const Ms = {};
  alpha.forEach((a, idx) => { Ms[a] = Float64Array.from(v.subarray(idx * n * n, (idx + 1) * n * n)); });
  return Ms;
}

// Polish using L-BFGS (m=15) with backtracking Armijo line search to drive ||grad|| < 1e-11
function lbfgsPolish(initMs, consMu = 0.0, maxIters = 1500) {
  let x = pack(initMs);
  const dim = x.length;
  const evalFG = (vec) => {
    const r = lossAndGrad(unpack(vec), consMu);
    return { f: r.loss, g: pack(r.grads), gnorm: r.gnorm };
  };
  let cur = evalFG(x);
  const S = [], Y = [], RHO = [];
  const hist = 15;
  for (let it = 0; it < maxIters; it++) {
    if (cur.gnorm < 1e-11) break;
    // Two-loop recursion
    const q = Float64Array.from(cur.g);
    const al = new Float64Array(S.length);
    for (let i = S.length - 1; i >= 0; i--) {
      let dot = 0;
      for (let j = 0; j < dim; j++) dot += S[i][j] * q[j];
      al[i] = RHO[i] * dot;
      for (let j = 0; j < dim; j++) q[j] -= al[i] * Y[i][j];
    }
    let gamma = 1.0;
    if (S.length > 0) {
      const sLast = S[S.length - 1], yLast = Y[Y.length - 1];
      let sy = 0, yy = 0;
      for (let j = 0; j < dim; j++) { sy += sLast[j] * yLast[j]; yy += yLast[j] * yLast[j]; }
      if (yy > 1e-20) gamma = sy / yy;
    }
    const r = new Float64Array(dim);
    for (let j = 0; j < dim; j++) r[j] = gamma * q[j];
    for (let i = 0; i < S.length; i++) {
      let dot = 0;
      for (let j = 0; j < dim; j++) dot += Y[i][j] * r[j];
      const beta = RHO[i] * dot;
      for (let j = 0; j < dim; j++) r[j] += S[i][j] * (al[i] - beta);
    }
    const p = new Float64Array(dim);
    let gp = 0;
    for (let j = 0; j < dim; j++) { p[j] = -r[j]; gp += cur.g[j] * p[j]; }
    if (gp >= 0) { S.length = 0; Y.length = 0; RHO.length = 0; for (let j = 0; j < dim; j++) p[j] = -cur.g[j]; }

    let step = 1.0, next = null;
    for (let ls = 0; ls < 30; ls++) {
      const xn = new Float64Array(dim);
      for (let j = 0; j < dim; j++) xn[j] = x[j] + step * p[j];
      const cand = evalFG(xn);
      if (cand.f <= cur.f + 1e-4 * step * gp) { next = { xn, cand }; break; }
      step *= 0.5;
    }
    if (!next) break;
    const sVec = new Float64Array(dim), yVec = new Float64Array(dim);
    let sy = 0;
    for (let j = 0; j < dim; j++) {
      sVec[j] = next.xn[j] - x[j];
      yVec[j] = next.cand.g[j] - cur.g[j];
      sy += sVec[j] * yVec[j];
    }
    if (sy > 1e-20) {
      if (S.length >= hist) { S.shift(); Y.shift(); RHO.shift(); }
      S.push(sVec); Y.push(yVec); RHO.push(1 / sy);
    }
    x = next.xn;
    cur = next.cand;
  }

  // Compute exact Hessian via central finite differences of gradient (256 x 256) and find min eigenvalue via power/Lanczos or shifted inverse!
  // Actually let's check min/max Rayleigh quotient over 500 random directions + exact inverse power / Lanczos (60 steps)!
  const eps = 1e-6;
  function hvp(v) {
    const xp = new Float64Array(dim), xm = new Float64Array(dim);
    for (let i = 0; i < dim; i++) { xp[i] = x[i] + eps * v[i]; xm[i] = x[i] - eps * v[i]; }
    const gp = evalFG(xp).g, gm = evalFG(xm).g;
    const out = new Float64Array(dim);
    for (let i = 0; i < dim; i++) out[i] = (gp[i] - gm[i]) / (2 * eps);
    return out;
  }
  // Lanczos for extreme eigenvalues of the 256x256 Hessian
  const mLanc = 80;
  let qPrev = new Float64Array(dim);
  let qCur = new Float64Array(dim);
  for (let i = 0; i < dim; i++) qCur[i] = Math.sin((i + 1) * 1.234567);
  let qn = Math.sqrt(qCur.reduce((s, v) => s + v * v, 0));
  for (let i = 0; i < dim; i++) qCur[i] /= qn;
  const Q = [qCur];
  const al = [], be = [];
  for (let k = 0; k < mLanc; k++) {
    const w = hvp(qCur);
    if (k > 0) for (let i = 0; i < dim; i++) w[i] -= be[k - 1] * qPrev[i];
    let a = 0;
    for (let i = 0; i < dim; i++) a += qCur[i] * w[i];
    al.push(a);
    for (let i = 0; i < dim; i++) w[i] -= a * qCur[i];
    // Full reorthogonalization
    for (const qj of Q) {
      let d = 0;
      for (let i = 0; i < dim; i++) d += qj[i] * w[i];
      for (let i = 0; i < dim; i++) w[i] -= d * qj[i];
    }
    let b = Math.sqrt(w.reduce((s, v) => s + v * v, 0));
    if (b < 1e-12) break;
    be.push(b);
    qPrev = qCur;
    qCur = new Float64Array(dim);
    for (let i = 0; i < dim; i++) qCur[i] = w[i] / b;
    Q.push(qCur);
  }
  // Jacobi on tridiagonal matrix T (size K x K)
  const K = al.length;
  const Tmat = new Float64Array(K * K);
  for (let i = 0; i < K; i++) {
    Tmat[i * K + i] = al[i];
    if (i < K - 1) Tmat[i * K + (i + 1)] = Tmat[(i + 1) * K + i] = be[i];
  }
  for (let it = 0; it < 3000; it++) {
    let mv = 0, p = 0, q = 1;
    for (let i = 0; i < K; i++)
      for (let j = i + 1; j < K; j++) {
        const v = Math.abs(Tmat[i * K + j]);
        if (v > mv) { mv = v; p = i; q = j; }
      }
    if (mv < 1e-12) break;
    const app = Tmat[p * K + p], aqq = Tmat[q * K + q], apq = Tmat[p * K + q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t), s = t * c;
    for (let i = 0; i < K; i++) {
      if (i !== p && i !== q) {
        const mip = Tmat[i * K + p], miq = Tmat[i * K + q];
        Tmat[i * K + p] = Tmat[p * K + i] = c * mip - s * miq;
        Tmat[i * K + q] = Tmat[q * K + i] = s * mip + c * miq;
      }
    }
    Tmat[p * K + p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    Tmat[q * K + q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    Tmat[p * K + q] = Tmat[q * K + p] = 0;
  }
  const evals = [];
  for (let i = 0; i < K; i++) evals.push(Tmat[i * K + i]);
  evals.sort((a, b) => a - b);

  // Evaluate L2, L3, L4 accuracy & column sums
  const Ms = unpack(x);
  const evalAcc = (L) => {
    let ok = 0, tot = 0;
    const rec = (w, P) => {
      if (w.length === L) {
        for (let st = 0; st < n; st++) {
          let y = st;
          for (const sym of w) y = ops[sym][y];
          let best = 0, bv = -1e9;
          for (let r = 0; r < n; r++) if (P[r * n + st] > bv) { bv = P[r * n + st]; best = r; }
          if (best === y) ok++;
          tot++;
        }
        return;
      }
      for (const a of alpha) rec([...w, a], matmul(Ms[a], P));
    };
    const I = new Float64Array(n * n);
    for (let i = 0; i < n; i++) I[i * n + i] = 1;
    rec([], I);
    return ok / tot;
  };
  const kappas = {};
  for (const a of alpha) {
    let s = 0;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) s += Ms[a][i * n + j];
    kappas[a] = +(s / n).toFixed(4);
  }
  return {
    loss: +cur.f.toFixed(6),
    gnorm: +cur.gnorm.toExponential(2),
    minHessianEig: +evals[0].toFixed(6),
    secondMinEig: +evals[1].toFixed(6),
    maxHessianEig: +evals[evals.length - 1].toFixed(4),
    L2_acc: +evalAcc(2).toFixed(4),
    L3_acc: +evalAcc(3).toFixed(4),
    L4_acc: +evalAcc(4).toFixed(4),
    kappas,
  };
}

// Initialize at 3 explicit quasi-involutions J * T_a:
// 1. J0 = I - 2 e0 e0^T (sink reflection, consMu=0)
const J0 = new Float64Array(n * n);
for (let i = 0; i < n; i++) J0[i * n + i] = i === 0 ? -1 : 1;
const initJ0 = {};
for (const a of alpha) initJ0[a] = matmul(J0, Ts[a]);

// 2. Z = (2,3,0,1,4,5,6,7) (quasi-commuting permutation involution on {0,1,2,3}, consMu=0 and consMu=0.5)
const Z = toMat([2, 3, 0, 1, 4, 5, 6, 7]);
const initZ = {};
for (const a of alpha) initZ[a] = matmul(Z, Ts[a]);

// 3. J_split_half = diag(1,1,1,1,-1,-1,-1,-1) * Z (half-negated + Z-twisted, consMu=0.5)
const Jhalf = new Float64Array(n * n);
for (let i = 0; i < n; i++) Jhalf[i * n + i] = i < 4 ? 1 : -1;
const Jmix = matmul(Jhalf, Z);
const initMix = {};
for (const a of alpha) initMix[a] = matmul(Jmix, Ts[a]);

const out = {
  J0_cons0: lbfgsPolish(initJ0, 0.0, 2000),
  Z_cons0: lbfgsPolish(initZ, 0.0, 2000),
  Z_cons05: lbfgsPolish(initZ, 0.5, 2000),
  Jmix_cons05: lbfgsPolish(initMix, 0.5, 2000),
};
fs.writeFileSync(path.join(__DIR, 'exp2b_quasi_involution_traps.json'), JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));
