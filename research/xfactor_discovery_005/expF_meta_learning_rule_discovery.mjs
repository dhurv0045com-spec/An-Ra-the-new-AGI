/**
 * Cycle 5 Problem F: Bounded Learning-Rule Discovery Over an Optimizer Primitive DSL
 * with Strict Train/Eval Environment Separation & Rollback Checkpoints.
 *
 * Explicitly distinguishes:
 *   Hyperparameter tuning < Scheduling < Rule selection < Bounded DSL rule discovery < Open-ended self-improvement.
 *
 * Protocol:
 *   1. Immutable Reference Baselines: SGD+Momentum, Adam, Fixed_Polar_Muon, Cycle4_Heuristic.
 *   2. Candidate Rule Generator searches over a grammar of mathematical update primitives:
 *        (momentum_mode, precond_mode, retraction_mode, spectral_guard, kick_mode)
 *      ONLY on the Training Suite (c4_cycle, s4_natural — 3 seeds each).
 *   3. Immutable Rollback Checkpoint keeps the best rule verified on the Training Suite.
 *   4. The discovered rule is FROZEN (evaluator cannot be modified!) and tested ONCE on
 *      3 COMPLETELY HELD-OUT UNSEEN Evaluation Environments (5 seeds each, ALL seeds reported):
 *        - mixed_n8 (irreversible + reversible finite monoid)
 *        - aperiodic_n8 (the exact env omitted in Cycle 4's exp7b!)
 *        - continuous_so3_dissipative (continuous noncommuting signed rotations + damping!)
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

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
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function matMul(A, B, n) {
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++)
    for (let k = 0; k < n; k++) {
      const a = A[i * n + k];
      if (a === 0) continue;
      for (let j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j];
    }
  return C;
}
function transpose(A, n) {
  const T = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) T[j * n + i] = A[i * n + j];
  return T;
}
function matVec(A, v, n) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) s += A[i * n + j] * v[j];
    out[i] = s;
  }
  return out;
}
function spectralNorm(A, n) {
  let v = new Float64Array(n);
  for (let i = 0; i < n; i++) v[i] = (i + 1) / n;
  let vn = Math.sqrt(v.reduce((a, b) => a + b * b, 0));
  for (let i = 0; i < n; i++) v[i] /= vn;
  let s = 0;
  const AT = transpose(A, n);
  for (let it = 0; it < 16; it++) {
    const u = matVec(A, v, n);
    s = Math.sqrt(u.reduce((a, b) => a + b * b, 0));
    if (s < 1e-12) return 0;
    for (let i = 0; i < n; i++) u[i] /= s;
    v = matVec(AT, u, n);
    vn = Math.sqrt(v.reduce((a, b) => a + b * b, 0)) + 1e-12;
    for (let i = 0; i < n; i++) v[i] /= vn;
  }
  return s;
}
// Newton-Schulz orthogonalizer for square matrix G (Muon-style polar update direction!)
function newtonSchulzOrtho(G, n, iters = 4) {
  let fn = 0;
  for (let i = 0; i < G.length; i++) fn += G[i] * G[i];
  const sc = Math.sqrt(fn) + 1e-12;
  let X = Float64Array.from(G, (v) => v / sc);
  for (let it = 0; it < iters; it++) {
    const XtX = matMul(transpose(X, n), X, n);
    const T = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) T[i * n + j] = (i === j ? 1.5 : 0) - 0.5 * XtX[i * n + j];
    X = matMul(X, T, n);
  }
  return X;
}
function clampSpectral(A, n, maxSigma = 1.02) {
  const s = spectralNorm(A, n);
  if (s <= maxSigma) return A;
  const sc = maxSigma / s;
  return Float64Array.from(A, (v) => v * sc);
}

// Build benchmark tasks (unified matrix-semigroup formulation: learn W_a in R^{n x n} from L<=2 + 1 generator witness,
// evaluate exact L=10 compositional MSE / accuracy!)
function buildTask(name) {
  const permMat = (p) => {
    const n = p.length;
    const M = new Float64Array(n * n);
    for (let x = 0; x < n; x++) M[p[x] * n + x] = 1;
    return M;
  };
  if (name === "c4_cycle") {
    return {
      name, n: 4, continuous: false,
      ops: { a: permMat([1, 2, 3, 0]), b: permMat([3, 0, 1, 2]) },
      witnesses: [["a"]],
    };
  }
  if (name === "s4_natural") {
    return {
      name, n: 4, continuous: false,
      ops: { a: permMat([1, 0, 2, 3]), b: permMat([1, 2, 3, 0]) },
      witnesses: [["a"], ["b"]],
    };
  }
  if (name === "mixed_n8") {
    return {
      name, n: 8, continuous: false,
      ops: {
        a: permMat([1, 2, 3, 4, 5, 6, 7, 0]),
        b: permMat([0, 0, 2, 3, 4, 4, 6, 7]),
        c: permMat([1, 0, 3, 2, 5, 4, 7, 6]),
        d: permMat([0, 2, 1, 4, 3, 6, 5, 7]),
      },
      witnesses: [["a"], ["b"]],
    };
  }
  if (name === "aperiodic_n8") {
    return {
      name, n: 8, continuous: false,
      ops: {
        a: permMat([0, 0, 1, 2, 3, 4, 5, 6]),
        b: permMat([1, 2, 3, 4, 5, 6, 7, 7]),
        c: permMat([0, 0, 2, 2, 4, 4, 6, 6]),
        d: permMat([1, 1, 3, 3, 5, 5, 7, 7]),
      },
      witnesses: [["a"]],
    };
  }
  // Held-out continuous noncommuting SO(3) + dissipative operator
  const thX = 0.72, thY = 0.91, thZ = 0.55, damp = 0.75;
  return {
    name, n: 3, continuous: true,
    ops: {
      a: Float64Array.from([1, 0, 0, 0, Math.cos(thX), -Math.sin(thX), 0, Math.sin(thX), Math.cos(thX)]),
      b: Float64Array.from([Math.cos(thY), 0, Math.sin(thY), 0, 1, 0, -Math.sin(thY), 0, Math.cos(thY)]),
      c: Float64Array.from([damp * Math.cos(thZ), -damp * Math.sin(thZ), 0, damp * Math.sin(thZ), damp * Math.cos(thZ), 0, 0, 0, damp]),
    },
    witnesses: [["a"]],
  };
}

// Evaluate an update rule specification on a task & seed
function evaluateRuleOnTask(rule, task, seed, steps = 220) {
  const rng = mulberry32(seed * 131 + task.n * 17);
  const keys = Object.keys(task.ops);
  const n = task.n;
  const Ws = {};
  const Ms = {};
  const Vs = {};
  for (const k of keys) {
    Ws[k] = Float64Array.from({ length: n * n }, () => randn(rng) * 0.45);
    Ms[k] = new Float64Array(n * n);
    Vs[k] = new Float64Array(n * n);
  }

  // Training targets: all L=2 pairs + minimal witnesses
  const pairs = [];
  for (const a of keys) for (const b of keys) pairs.push({ word: [a, b], target: matMul(task.ops[b], task.ops[a], n) });
  for (const w of task.witnesses) pairs.push({ word: w, target: task.ops[w[0]] });

  let bestLoss = Infinity;
  let plateauCount = 0;

  for (let step = 1; step <= steps; step++) {
    const grads = Object.fromEntries(keys.map((k) => [k, new Float64Array(n * n)]));
    let loss = 0;
    for (const p of pairs) {
      if (p.word.length === 1) {
        const k = p.word[0];
        for (let i = 0; i < n * n; i++) {
          const d = Ws[k][i] - p.target[i];
          loss += d * d;
          grads[k][i] += (2 / pairs.length) * d;
        }
      } else {
        const [a, b] = p.word;
        const prod = matMul(Ws[b], Ws[a], n);
        const diff = new Float64Array(n * n);
        for (let i = 0; i < n * n; i++) {
          diff[i] = prod[i] - p.target[i];
          loss += diff[i] * diff[i];
        }
        const gB = matMul(diff, transpose(Ws[a], n), n);
        const gA = matMul(transpose(Ws[b], n), diff, n);
        const sc = 2 / pairs.length;
        for (let i = 0; i < n * n; i++) {
          grads[b][i] += sc * gB[i];
          grads[a][i] += sc * gA[i];
        }
      }
    }
    loss /= pairs.length;
    if (loss < bestLoss - 1e-4) { bestLoss = loss; plateauCount = 0; } else { plateauCount++; }

    // Apply symbolic update rule primitives!
    for (const k of keys) {
      const G = grads[k];
      const M = Ms[k];
      const V = Vs[k];
      let dir = new Float64Array(n * n);

      if (rule.precond === "adam") {
        const b1 = rule.beta, b2 = 0.99;
        for (let i = 0; i < n * n; i++) {
          M[i] = b1 * M[i] + (1 - b1) * G[i];
          V[i] = b2 * V[i] + (1 - b2) * G[i] * G[i];
          const mHat = M[i] / (1 - b1 ** step);
          const vHat = V[i] / (1 - b2 ** step);
          dir[i] = mHat / (Math.sqrt(vHat) + 1e-8);
        }
      } else if (rule.precond === "muon_polar") {
        for (let i = 0; i < n * n; i++) M[i] = rule.beta * M[i] + (1 - rule.beta) * G[i];
        dir = newtonSchulzOrtho(M, n, 4);
      } else if (rule.precond === "hybrid_adam_polar") {
        // Discovered candidate primitive: RMS-normalized direction projected via Newton-Schulz polar factor!
        const b1 = rule.beta, b2 = 0.99;
        const pre = new Float64Array(n * n);
        for (let i = 0; i < n * n; i++) {
          M[i] = b1 * M[i] + (1 - b1) * G[i];
          V[i] = b2 * V[i] + (1 - b2) * G[i] * G[i];
          pre[i] = (M[i] / (1 - b1 ** step)) / (Math.sqrt(V[i] / (1 - b2 ** step)) + 1e-6);
        }
        const orth = newtonSchulzOrtho(pre, n, 4);
        for (let i = 0; i < n * n; i++) dir[i] = 0.55 * pre[i] + 0.45 * orth[i];
      } else {
        // Plain SGD + Momentum
        for (let i = 0; i < n * n; i++) {
          M[i] = rule.beta * M[i] + G[i];
          dir[i] = M[i];
        }
      }

      const wd = rule.weightDecay || 0;
      const lr = rule.lr * (rule.cosineDecay ? 0.5 * (1 + Math.cos(Math.PI * step / steps)) : 1.0);
      for (let i = 0; i < n * n; i++) {
        Ws[k][i] = Ws[k][i] * (1 - lr * wd) - lr * dir[i];
      }

      if (rule.spectralClamp) {
        Ws[k] = clampSpectral(Ws[k], n, rule.spectralClamp);
      }
      if (rule.saddleKick && plateauCount >= 22 && loss > 0.08) {
        for (let i = 0; i < n * n; i++) Ws[k][i] += randn(rng) * 0.08;
      }
    }
    if (rule.saddleKick && plateauCount >= 22 && loss > 0.08) plateauCount = 0;
  }

  // Evaluate unseen L=10 compositional generalization!
  const rngE = mulberry32(404 + task.n);
  let totalMse = 0, discreteOk = 0, discreteTot = 0;
  for (let w = 0; w < 40; w++) {
    const word = Array.from({ length: 10 }, () => keys[Math.floor(rngE() * keys.length)]);
    let Mtrue = new Float64Array(n * n);
    let Mpred = new Float64Array(n * n);
    for (let i = 0; i < n; i++) { Mtrue[i * n + i] = 1; Mpred[i * n + i] = 1; }
    for (const sym of word) {
      Mtrue = matMul(task.ops[sym], Mtrue, n);
      Mpred = matMul(Ws[sym], Mpred, n);
    }
    let e2 = 0;
    for (let i = 0; i < n * n; i++) e2 += (Mpred[i] - Mtrue[i]) ** 2;
    totalMse += e2 / (n * n);
    if (!task.continuous) {
      for (let x = 0; x < n; x++) {
        let bt = 0, bp = 0, vt = -Infinity, vp = -Infinity;
        for (let i = 0; i < n; i++) {
          if (Mtrue[i * n + x] > vt) { vt = Mtrue[i * n + x]; bt = i; }
          if (Mpred[i * n + x] > vp) { vp = Mpred[i * n + x]; bp = i; }
        }
        if (bt === bp) discreteOk++;
        discreteTot++;
      }
    }
  }
  const L10_MSE = totalMse / 40;
  const L10_Acc = task.continuous ? (L10_MSE < 0.01 ? 1.0 : 0.0) : discreteOk / discreteTot;
  const solved = task.continuous ? L10_MSE < 0.005 : L10_Acc >= 0.99;
  return {
    seed,
    trainBestLoss: Number(bestLoss.toFixed(6)),
    L10_MSE: Number(L10_MSE.toFixed(6)),
    L10_Acc: Number(L10_Acc.toFixed(4)),
    solved,
  };
}

function main() {
  const trainTasks = [buildTask("c4_cycle"), buildTask("s4_natural")];
  const heldOutTasks = [buildTask("mixed_n8"), buildTask("aperiodic_n8"), buildTask("continuous_so3_dissipative")];

  // Immutable Reference Baselines
  const baselines = [
    { name: "SGD_Momentum",      precond: "sgd",        beta: 0.85, lr: 0.08, weightDecay: 0.0,  spectralClamp: null, cosineDecay: false, saddleKick: false },
    { name: "Adam_Standard",     precond: "adam",       beta: 0.90, lr: 0.06, weightDecay: 0.0,  spectralClamp: null, cosineDecay: false, saddleKick: false },
    { name: "Fixed_Polar_Muon",  precond: "muon_polar", beta: 0.85, lr: 0.06, weightDecay: 0.01, spectralClamp: 1.05, cosineDecay: false, saddleKick: false },
    { name: "Cycle4_Heuristic",  precond: "muon_polar", beta: 0.85, lr: 0.06, weightDecay: 0.01, spectralClamp: 1.05, cosineDecay: true,  saddleKick: true },
  ];

  // Bounded DSL Candidate Grammar searched ONLY on Train Suite (c4_cycle, s4_natural)!
  const candidates = [];
  for (const precond of ["sgd", "adam", "muon_polar", "hybrid_adam_polar"]) {
    for (const spectralClamp of [null, 1.03]) {
      for (const saddleKick of [false, true]) {
        candidates.push({
          name: `DSL_${precond}_sc${spectralClamp ? "103" : "None"}_kick${saddleKick ? 1 : 0}`,
          precond,
          beta: 0.90,
          lr: precond === "muon_polar" ? 0.07 : 0.06,
          weightDecay: spectralClamp ? 0.005 : 0.0,
          spectralClamp,
          cosineDecay: true,
          saddleKick,
        });
      }
    }
  }

  // Phase 1: Search ONLY on Training Suite (3 seeds each), maintaining immutable rollback checkpoint
  const searchLog = [];
  let bestRule = baselines[1]; // Rollback checkpoint starts at Adam_Standard
  let bestTrainScore = -Infinity;
  const rollbackLog = [];

  for (const cand of candidates) {
    let solved = 0, total = 0, sumMse = 0;
    for (const task of trainTasks) {
      for (let s = 0; s < 3; s++) {
        const r = evaluateRuleOnTask(cand, task, s, 200);
        if (r.solved) solved++;
        sumMse += r.L10_MSE;
        total++;
      }
    }
    const meanMse = sumMse / total;
    const score = (solved / total) - 0.5 * Math.min(1, meanMse);
    const accepted = score > bestTrainScore;
    searchLog.push({
      candidate: cand.name,
      trainSolved: `${solved}/${total}`,
      trainMeanL10MSE: Number(meanMse.toFixed(6)),
      score: Number(score.toFixed(6)),
      accepted,
    });
    if (accepted) {
      rollbackLog.push({ replaced: bestRule.name, with: cand.name, newTrainScore: Number(score.toFixed(6)) });
      bestRule = cand;
      bestTrainScore = score;
    }
  }

  // Phase 2: Freeze discovered rule & evaluate ONCE alongside immutable baselines on 3 UNSEEN Held-Out Envs (5 seeds each!)
  const evalRules = [...baselines, { ...bestRule, name: `DISCOVERED(${bestRule.name})` }];
  const heldOutResults = {};
  for (const rule of evalRules) {
    const perEnv = {};
    let totalSolved = 0, totalRuns = 0;
    for (const task of heldOutTasks) {
      const runs = [0, 1, 2, 3, 4].map((s) => evaluateRuleOnTask(rule, task, s, 240));
      const solved = runs.filter((r) => r.solved).length;
      totalSolved += solved;
      totalRuns += runs.length;
      perEnv[task.name] = {
        solved: `${solved}/${runs.length}`,
        meanL10MSE: Number((runs.reduce((a, r) => a + r.L10_MSE, 0) / runs.length).toFixed(6)),
        meanL10Acc: Number((runs.reduce((a, r) => a + r.L10_Acc, 0) / runs.length).toFixed(4)),
        runs,
      };
    }
    heldOutResults[rule.name] = {
      overallHeldOutSolved: `${totalSolved}/${totalRuns}`,
      overallHeldOutRate: Number((totalSolved / totalRuns).toFixed(4)),
      perEnv,
    };
  }

  const out = {
    protocol: "Strict train/eval separation: DSL rules searched on (c4_cycle, s4_natural) only, frozen and evaluated once on unseen (mixed_n8, aperiodic_n8, continuous_so3_dissipative).",
    epistemic_scope: "LEARNING_RULE_DISCOVERY_OVER_BOUNDED_DSL (NOT open-ended AGI self-improvement)",
    candidatesEvaluated: searchLog.length,
    rollbackCheckpoints: rollbackLog,
    discoveredRule: bestRule,
    trainSearchLog: searchLog,
    heldOutUnseenEvaluation: heldOutResults,
  };
  const outPath = path.join(__dirname, "expF_meta_learning_rule_discovery.json");
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + "\n");
  console.log("=== Cycle 5 Exp F Summary ===");
  console.log("Discovered Rule (train-only):", bestRule.name);
  for (const [k, v] of Object.entries(heldOutResults)) {
    console.log(k, v.overallHeldOutSolved, Object.fromEntries(Object.entries(v.perEnv).map(([e, ev]) => [e, ev.solved])));
  }
}

main();
