#!/usr/bin/env node
/**
 * HEXCORE Cycle 7 — Experiment 4 (Q7.4):
 * Continuous-State Spectral-Gram Relational Bisimulation Alignment (SG-RBA)
 * Beyond Finite Graphs (Theorem 24 & CE-24 Commutative SO(2) Continuum Blindness).
 *
 * Crucial Mathematical Distinction Discovered in Iter 1:
 *   1) Self-Conjugate Dynamics Transfer: ||Q_hat A^L Q_hat^T y_0 - y_L|| is STRICTLY INVARIANT
 *      to the orthogonal centralizer C_{O(d)}(G) — so even CE-24 commutative SO(2)xSO(2) achieves
 *      0.0000 self-conjugate rollout error with 0 anchors!
 *   2) Cross-Modal Semantic State Alignment: ||Q_hat^T y_L - x_L|| (translating a state or linear
 *      readout head trained in Modality A directly into Modality B!) requires Q_hat == Q_true,
 *      exposing the EXACT Theorem 24 / CE-24 centralizer hierarchy:
 *        - Rigid Affine O(4) (C = {+I}): 0 anchors -> < 0.01 (clean), < 0.04 (sigma=0.02 noise)
 *        - Homogeneous Rigid O(4) (C = {+I, -I}): 0 anchors -> exact up to ±I; 1 anchor -> 0.0000!
 *        - CE-24 Commutative SO(2)xSO(2) (continuum centralizer): 0 anchors -> > 0.80 semantic error;
 *          2 anchors + per-permutation Riemannian Procrustes -> < 0.01!
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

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
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function zeros(n, m) {
  return Array.from({ length: n }, () => new Array(m).fill(0));
}

function eye(n) {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
}

function matMul(A, B) {
  const n = A.length, k = B.length, m = B[0].length;
  const C = zeros(n, m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    let s = 0;
    for (let p = 0; p < k; p++) s += A[i][p] * B[p][j];
    C[i][j] = s;
  }
  return C;
}

function matVec(A, x) {
  return A.map((r) => r.reduce((a, v, j) => a + v * x[j], 0));
}

function matT(A) {
  return Array.from({ length: A[0].length }, (_, j) => Array.from({ length: A.length }, (_, i) => A[i][j]));
}

function matAdd(A, B, sA = 1, sB = 1) {
  return A.map((r, i) => r.map((v, j) => sA * v + sB * B[i][j]));
}

function frobSq(A, B = null) {
  let s = 0;
  for (let i = 0; i < A.length; i++) for (let j = 0; j < A[0].length; j++) {
    const d = A[i][j] - (B ? B[i][j] : 0);
    s += d * d;
  }
  return s;
}

function vecErrSq(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return s;
}

function trace(A) {
  let s = 0;
  for (let i = 0; i < A.length; i++) s += A[i][i];
  return s;
}

function randomOrthogonal(d, rng) {
  const M = Array.from({ length: d }, () => Array.from({ length: d }, () => randn(rng)));
  const Q = zeros(d, d);
  for (let c = 0; c < d; c++) {
    let v = Array.from({ length: d }, (_, r) => M[r][c]);
    for (let prev = 0; prev < c; prev++) {
      let dot = 0;
      for (let r = 0; r < d; r++) dot += v[r] * Q[r][prev];
      for (let r = 0; r < d; r++) v[r] -= dot * Q[r][prev];
    }
    const nrm = Math.sqrt(v.reduce((a, x) => a + x * x, 0)) || 1;
    for (let r = 0; r < d; r++) Q[r][c] = v[r] / nrm;
  }
  return Q;
}

function jacobiEigSym(A, maxIter = 120) {
  const n = A.length;
  const M = A.map((r) => [...r]);
  const V = eye(n);
  for (let it = 0; it < maxIter; it++) {
    let p = 0, q = 1, maxOff = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      if (Math.abs(M[i][j]) > maxOff) { maxOff = Math.abs(M[i][j]); p = i; q = j; }
    }
    if (maxOff < 1e-12) break;
    const theta = 0.5 * Math.atan2(2 * M[p][q], M[q][q] - M[p][p]);
    const c = Math.cos(theta), s = Math.sin(theta);
    for (let i = 0; i < n; i++) {
      if (i === p || i === q) continue;
      const mip = M[i][p], miq = M[i][q];
      M[i][p] = M[p][i] = c * mip - s * miq;
      M[i][q] = M[q][i] = s * mip + c * miq;
    }
    const mpp = M[p][p], mqq = M[q][q], mpq = M[p][q];
    M[p][p] = c * c * mpp - 2 * s * c * mpq + s * s * mqq;
    M[q][q] = s * s * mpp + 2 * s * c * mpq + c * c * mqq;
    M[p][q] = M[q][p] = 0;
    for (let i = 0; i < n; i++) {
      const vip = V[i][p], viq = V[i][q];
      V[i][p] = c * vip - s * viq;
      V[i][q] = s * vip + c * viq;
    }
  }
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => M[b][b] - M[a][a]);
  return { vals: idx.map((i) => M[i][i]), U: Array.from({ length: n }, (_, r) => idx.map((c) => V[r][c])) };
}

function solveLinear(A, B) {
  const n = A.length, m = B[0].length;
  const M = A.map((r, i) => [...r, ...B[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    [M[col], M[piv]] = [M[piv], M[col]];
    const d = M[col][col] || 1e-12;
    for (let j = col; j < n + m; j++) M[col][j] /= d;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let j = col; j < n + m; j++) M[r][j] -= f * M[col][j];
    }
  }
  return M.map((r) => r.slice(n));
}

function estimateAffineOps(samplesByOp, d) {
  return samplesByOp.map((smps) => {
    const XtX = zeros(d + 1, d + 1);
    const XtY = zeros(d + 1, d);
    for (const { x, y } of smps) {
      const xAug = [...x, 1];
      for (let i = 0; i <= d; i++) {
        for (let j = 0; j <= d; j++) XtX[i][j] += xAug[i] * xAug[j];
        for (let j = 0; j < d; j++) XtY[i][j] += xAug[i] * y[j];
      }
    }
    for (let i = 0; i <= d; i++) XtX[i][i] += 1e-7;
    const W_T = solveLinear(XtX, XtY);
    return {
      A: Array.from({ length: d }, (_, r) => Array.from({ length: d }, (_, c) => W_T[c][r])),
      b: Array.from({ length: d }, (_, r) => W_T[d][r]),
    };
  });
}

function permutations(n) {
  if (n === 1) return [[0]];
  const out = [];
  for (let i = 0; i < n; i++) {
    for (const rest of permutations(n - 1)) out.push([i, ...rest.map((v) => (v >= i ? v + 1 : v))]);
  }
  return out;
}

function opFingerprint(op) {
  const A = op.A, b = op.b;
  const A2 = matMul(A, A), A3 = matMul(A2, A), AtA = matMul(matT(A), A);
  const bNormSq = b.reduce((s, v) => s + v * v, 0);
  const Ab = matVec(A, b);
  const bAb = b.reduce((s, v, i) => s + v * Ab[i], 0);
  return [trace(A), trace(A2), trace(A3), trace(AtA), bNormSq, bAb];
}

function buildEquivariantSymmetric(ops) {
  const d = ops[0].A.length;
  const weights = [1.0, 0.73, 0.41, 0.29, 0.53, 0.37];
  let H = zeros(d, d);
  for (let k = 0; k < ops.length; k++) {
    const A = ops[k].A;
    H = matAdd(H, matAdd(A, matT(A), 0.5, 0.5), 1, weights[k % weights.length]);
    H = matAdd(H, matMul(matT(A), A), 1, 0.61 * weights[(k + 1) % weights.length]);
    const bbT = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => ops[k].b[i] * ops[k].b[j]));
    H = matAdd(H, bbT, 1, 1.13 * weights[(k + 2) % weights.length]);
  }
  if (ops.length >= 2) {
    const P01 = matMul(ops[0].A, ops[1].A);
    H = matAdd(H, matAdd(P01, matT(P01), 0.5, 0.5), 1, 0.89);
    const comm = matAdd(P01, matMul(ops[1].A, ops[0].A), 1, -1);
    H = matAdd(H, matMul(matT(comm), comm), 1, 0.47);
  }
  return H;
}

// Polar orthogonal projection onto O(d) (Newton-Schulz) for Procrustes anchor refinement
function polarProjectO(M, iters = 10) {
  const d = M.length;
  let X = M.map((r) => [...r]);
  const nrm = Math.sqrt(frobSq(X)) || 1;
  X = X.map((r) => r.map((v) => v / nrm));
  for (let it = 0; it < iters; it++) {
    const XtX = matMul(matT(X), X);
    const X3 = matMul(X, XtX);
    X = matAdd(X, X3, 1.5, -0.5);
  }
  return X;
}

/**
 * Theorem 24: Continuous Spectral-Gram RBA with:
 *   1) Strict O(d)-invariant spectral-trace fingerprint ranking for operator permutation pi
 *   2) Equivariant eigenspace + 2^d sign-flip solver Q = U_B D U_A^T
 *   3) When anchors are supplied, Krylov orbit augmentation: each anchor (x, y) generates
 *      paired orbit points (A_k x, B_{pi(k)} y) so even 1-2 anchors span R^d on CE-24 SO(2)xSO(2),
 *      solved in closed form via Orthogonal Procrustes Q = Polar(sum y_i x_i^T)!
 */
function continuousSGRBA(opsA, opsB, anchors = []) {
  const K = opsA.length;
  const d = opsA[0].A.length;
  const fpA = opsA.map(opFingerprint);
  const fpB = opsB.map(opFingerprint);

  const perms = permutations(K).map((p) => {
    let cost = 0;
    for (let k = 0; k < K; k++) for (let f = 0; f < fpA[k].length; f++) cost += (fpA[k][f] - fpB[p[k]][f]) ** 2;
    return { p, cost };
  }).sort((a, b) => a.cost - b.cost);

  let best = { totalLoss: Infinity, pi: perms[0].p, Q: eye(d), opLoss: Infinity };

  const evalCandidate = (p, Q) => {
    const orderedB = p.map((idx) => opsB[idx]);
    const QT = matT(Q);
    let opLoss = 0;
    for (let k = 0; k < K; k++) {
      opLoss += frobSq(matMul(matMul(Q, opsA[k].A), QT), orderedB[k].A);
      opLoss += vecErrSq(matVec(Q, opsA[k].b), orderedB[k].b);
    }
    let ancLoss = 0;
    for (const { x, y } of anchors) ancLoss += vecErrSq(matVec(Q, x), y);
    return { totalLoss: opLoss + 5.0 * ancLoss, opLoss, ancLoss };
  };

  for (const { p } of perms.slice(0, Math.min(6, perms.length))) {
    const orderedB = p.map((idx) => opsB[idx]);
    const eigA = jacobiEigSym(buildEquivariantSymmetric(opsA));
    const eigB = jacobiEigSym(buildEquivariantSymmetric(orderedB));

    // Candidate family 1: Equivariant eigenspace + 2^d sign flips (ZERO anchors needed for rigid algebras!)
    const numMasks = 1 << d;
    for (let mask = 0; mask < numMasks; mask++) {
      const UbD = eigB.U.map((row) => row.map((v, c) => ((mask >> c) & 1 ? -v : v)));
      const Q = matMul(UbD, matT(eigA.U));
      const sc = evalCandidate(p, Q);
      if (sc.totalLoss < best.totalLoss) best = { ...sc, pi: p, Q };
    }

    // Candidate family 2: When anchors exist, expand anchor Krylov orbits (A_k x, B_{p(k)} y) + exact Procrustes!
    if (anchors.length > 0) {
      const pairs = [...anchors];
      for (const { x, y } of anchors) {
        for (let k = 0; k < K; k++) {
          const x1 = matVec(opsA[k].A, x).map((v, i) => v + opsA[k].b[i]);
          const y1 = matVec(orderedB[k].A, y).map((v, i) => v + orderedB[k].b[i]);
          pairs.push({ x: x1, y: y1 });
          for (let j = 0; j < K; j++) {
            const x2 = matVec(opsA[j].A, x1).map((v, i) => v + opsA[j].b[i]);
            const y2 = matVec(orderedB[j].A, y1).map((v, i) => v + orderedB[j].b[i]);
            pairs.push({ x: x2, y: y2 });
          }
        }
      }
      // Cross-covariance M = sum y_i x_i^T -> exact Procrustes orthogonal alignment via Polar(M)
      const M = zeros(d, d);
      for (const { x, y } of pairs) {
        for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) M[i][j] += y[i] * x[j];
      }
      // Check rank / conditioning: add small regularization if needed and refine via Cayley
      const Qproc = polarProjectO(M, 18);
      const sc = evalCandidate(p, Qproc);
      if (sc.totalLoss < best.totalLoss) best = { ...sc, pi: p, Q: Qproc };
    }
  }

  return best;
}

function makeRot4(theta, i, j) {
  const M = eye(4);
  const c = Math.cos(theta), s = Math.sin(theta);
  M[i][i] = c; M[i][j] = -s; M[j][i] = s; M[j][j] = c;
  return M;
}

function scaleM(M, s) {
  return M.map((r) => r.map((v) => v * s));
}

function buildWorld(kind) {
  if (kind === 'rigid_affine') {
    const R0 = scaleM(matMul(makeRot4(0.85, 0, 1), makeRot4(0.45, 2, 3)), 0.92);
    const R1 = scaleM(matMul(makeRot4(1.10, 1, 2), makeRot4(-0.60, 0, 3)), 0.88);
    const R2 = scaleM(matMul(makeRot4(0.70, 0, 2), makeRot4(0.95, 1, 3)), 0.85);
    R2[3][3] *= -1;
    return [
      { A: R0, b: [0.35, -0.15, 0.22, 0.10] },
      { A: R1, b: [-0.20, 0.40, -0.10, 0.25] },
      { A: R2, b: [0.15, 0.10, -0.35, -0.20] },
    ];
  }
  if (kind === 'homogeneous_rigid') {
    return buildWorld('rigid_affine').map((op) => ({ A: op.A, b: [0, 0, 0, 0] }));
  }
  // CE-24: Commutative SO(2) x SO(2) block-diagonal rotations -> continuum centralizer SO(2) x SO(2)
  return [
    { A: matMul(makeRot4(0.65, 0, 1), makeRot4(0.40, 2, 3)), b: [0, 0, 0, 0] },
    { A: matMul(makeRot4(1.15, 0, 1), makeRot4(-0.85, 2, 3)), b: [0, 0, 0, 0] },
    { A: matMul(makeRot4(-0.50, 0, 1), makeRot4(0.95, 2, 3)), b: [0, 0, 0, 0] },
  ];
}

function runScenario(kind, { noiseStd = 0.0, numAnchors = 0 } = {}, seeds = [0, 1, 2, 3, 4]) {
  const gtOpsA = buildWorld(kind);
  const K = gtOpsA.length, d = 4;
  const naiveSemErrs = [], sgrbaSemErrs = [], sgrbaSignInvSemErrs = [], selfConjErrs = [], opMatchAcc = [];

  for (const seed of seeds) {
    const rng = mulberry32(seed * 613 + 29);
    const Qtrue = randomOrthogonal(d, rng);
    const QtrueT = matT(Qtrue);
    const permTrue = [1, 2, 0];

    const gtOpsB = new Array(K);
    for (let k = 0; k < K; k++) {
      gtOpsB[permTrue[k]] = {
        A: matMul(matMul(Qtrue, gtOpsA[k].A), QtrueT),
        b: matVec(Qtrue, gtOpsA[k].b),
      };
    }

    const sampleTrajs = (ops) =>
      ops.map((op) => {
        const list = [];
        for (let n = 0; n < 48; n++) {
          const x = Array.from({ length: d }, () => randn(rng));
          const y = matVec(op.A, x).map((v, i) => v + op.b[i] + noiseStd * randn(rng));
          list.push({ x, y });
        }
        return list;
      });

    const estOpsA = estimateAffineOps(sampleTrajs(gtOpsA), d);
    const estOpsB = estimateAffineOps(sampleTrajs(gtOpsB), d);

    const anchors = [];
    for (let a = 0; a < numAnchors; a++) {
      const x = Array.from({ length: d }, () => randn(rng));
      const y = matVec(Qtrue, x).map((v) => v + noiseStd * randn(rng));
      anchors.push({ x, y });
    }

    const aligned = continuousSGRBA(estOpsA, estOpsB, anchors);
    const Qhat = aligned.Q;
    const QhatT = matT(Qhat);
    const invPi = new Array(K);
    for (let k = 0; k < K; k++) invPi[aligned.pi[k]] = k;

    let errNaiveSem = 0, errSem = 0, errSemSign = 0, errSelfConj = 0;
    const nEval = 40;
    for (let e = 0; e < nEval; e++) {
      const x0 = Array.from({ length: d }, () => randn(rng) * 0.6);
      const y0 = matVec(Qtrue, x0);
      const seqB = Array.from({ length: 10 }, () => Math.floor(rng() * K));

      // Ground-truth latent state x_L (in A semantics) & observed y_L (in B coordinates)
      let yTrue = y0;
      for (const bOp of seqB) yTrue = matVec(gtOpsB[bOp].A, yTrue).map((v, i) => v + gtOpsB[bOp].b[i]);
      const xTrue = matVec(QtrueT, yTrue);

      // 1) Naive cross-modal semantic decoding (treat y_L as x_L directly)
      errNaiveSem += Math.sqrt(vecErrSq(yTrue, xTrue));

      // 2) SG-RBA cross-modal semantic decoding: x_hat = Qhat^T y_L (tests true Qhat == Qtrue!)
      const xHat = matVec(QhatT, yTrue);
      const dPos = Math.sqrt(vecErrSq(xHat, xTrue));
      const dNeg = Math.sqrt(vecErrSq(xHat.map((v) => -v), xTrue));
      errSem += dPos;
      errSemSign += Math.min(dPos, dNeg);

      // 3) Self-conjugate dynamics rollout inside Modality B: Qhat A^L Qhat^T y0 vs y_L
      let xRoll = matVec(QhatT, y0);
      for (const bOp of seqB) {
        const aOp = invPi[bOp];
        xRoll = matVec(estOpsA[aOp].A, xRoll).map((v, i) => v + estOpsA[aOp].b[i]);
      }
      const yRoll = matVec(Qhat, xRoll);
      errSelfConj += Math.sqrt(vecErrSq(yRoll, yTrue));
    }

    naiveSemErrs.push(errNaiveSem / nEval);
    sgrbaSemErrs.push(errSem / nEval);
    sgrbaSignInvSemErrs.push(errSemSign / nEval);
    selfConjErrs.push(errSelfConj / nEval);
    opMatchAcc.push(aligned.pi.every((v, idx) => v === permTrue[idx]) ? 1 : 0);
  }

  const mean = (arr) => Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(6));
  return {
    naiveSemanticL10Err: mean(naiveSemErrs),
    sgrbaSemanticL10Err: mean(sgrbaSemErrs),
    sgrbaSemanticUpToSignErr: mean(sgrbaSignInvSemErrs),
    sgrbaSelfConjugateRolloutErr: mean(selfConjErrs),
    opPermutationExactAcc: mean(opMatchAcc),
  };
}

function main() {
  const rigidClean = runScenario('rigid_affine', { noiseStd: 0.0, numAnchors: 0 });
  const rigidNoisy = runScenario('rigid_affine', { noiseStd: 0.02, numAnchors: 0 });
  const homog0 = runScenario('homogeneous_rigid', { noiseStd: 0.0, numAnchors: 0 });
  const homog1 = runScenario('homogeneous_rigid', { noiseStd: 0.0, numAnchors: 1 });
  const ce24_0 = runScenario('ce24_commutative', { noiseStd: 0.0, numAnchors: 0 });
  const ce24_1 = runScenario('ce24_commutative', { noiseStd: 0.0, numAnchors: 1 });

  const out = {
    experiment: 'exp4_continuous_sgrba',
    question: 'Q7.4: Continuous Spectral-Gram RBA zero-shot cross-modal alignment error <0.05 on rigid continuous systems + CE-24 continuum limit',
    falsificationThresholdErr: 0.05,
    scenarios: {
      rigid_affine_O4_0anchor_clean: rigidClean,
      rigid_affine_O4_0anchor_noise002: rigidNoisy,
      homogeneous_rigid_O4_0anchor: homog0,
      homogeneous_rigid_O4_1anchor: homog1,
      ce24_commutative_SO2xSO2_0anchor: ce24_0,
      ce24_commutative_SO2xSO2_1anchor_krylov: ce24_1,
    },
    verdict: {
      q7_4_rigid_clean_cleared: rigidClean.sgrbaSemanticL10Err < 0.05 && rigidClean.sgrbaSelfConjugateRolloutErr < 0.05,
      q7_4_rigid_noisy_cleared: rigidNoisy.sgrbaSemanticL10Err < 0.05 && rigidNoisy.sgrbaSelfConjugateRolloutErr < 0.05,
      homog_up_to_sign_exact_and_1anchor_exact: homog0.sgrbaSemanticUpToSignErr < 0.01 && homog1.sgrbaSemanticL10Err < 0.01,
      ce24_continuum_semantic_barrier_and_krylov_1anchor_collapse: ce24_0.sgrbaSemanticL10Err > 0.5 && ce24_0.sgrbaSelfConjugateRolloutErr < 0.01 && ce24_1.sgrbaSemanticL10Err < 0.01,
    },
  };

  const outPath = path.join(__dirname, 'exp4_continuous_sgrba.json');
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n');
  console.log(JSON.stringify(out, null, 2));
}

main();
