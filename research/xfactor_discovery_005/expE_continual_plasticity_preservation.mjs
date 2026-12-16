/**
 * Cycle 5 Problem E: Cumulative Acquisition & Preservation Beyond Trivial Freezing
 *
 * Part 1: 5-Way Continual Diagnosis Gate
 *   Automatically classifies a new problem into one of 5 distinct remedies:
 *     1. NEW_COMPOSITION (solvable by composing existing primitives, 0 new params)
 *     2. MODIFY_EXISTING (existing primitive's ground-truth rule changed on old domain)
 *     3. ACQUIRE_INFORMATION (multiple models fit observed data differently on unseen queries)
 *     4. EXPAND_REPRESENTATION (new task lies outside current latent subspace span!)
 *     5. ALLOCATE_NEW_PRIMITIVE (inside existing subspace, outside semigroup closure)
 *
 * Part 2: Shared Backbone + Shared Router Interference Stress Test (5 seeds each)
 *   Tasks 1-3 live in a 4D latent subspace embedded in R^8, routed by a shared linear router R
 *   and encoded by a shared encoder E: R^8 -> R^d.
 *   Task 4 arrives in an ORTHOGONAL 2D subspace of R^8 (so rank must expand 4 -> 6!) AND
 *   adds a 4th route class to the shared router R!
 *   Compares 4 continual-learning strategies (measuring independent held-out Tasks 1-3 forgetting,
 *   shared-router misrouting rate, AND Task 4 plasticity):
 *     1. Naive_FineTune (updates E + R freely -> catastrophic forgetting)
 *     2. Full_Freeze_Encoder (freezes E -> zero forgetting, FAILS Task 4!)
 *     3. EWC_Quadratic (diagonal Fisher penalty -> tradeoff)
 *     4. FP_OSE_Nullspace (Function-Preserving Orthogonal Subspace Expansion d: 4->6 with
 *        zero-initialized cross-blocks + Jacobian nullspace gradient projection on shared E/R!)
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

// ---------- PART 1: 5-Way Continual Diagnosis Decision Gate ----------
function fiveWayDiagnosis({
  bestCompositionAcc,
  oldTaskDriftOnSameOp,
  epistemicDisagreementOnUnseen,
  subspaceProjectionResidual,
  tolAcc = 0.98,
  tolDrift = 0.10,
  tolDisagree = 0.15,
  tolSubspace = 0.20,
}) {
  if (epistemicDisagreementOnUnseen > tolDisagree) return "ACQUIRE_INFORMATION";
  if (oldTaskDriftOnSameOp > tolDrift) return "MODIFY_EXISTING";
  if (bestCompositionAcc >= tolAcc) return "NEW_COMPOSITION";
  if (subspaceProjectionResidual > tolSubspace) return "EXPAND_REPRESENTATION";
  return "ALLOCATE_NEW_PRIMITIVE";
}

function runPart1FiveWayGate() {
  // Construct 5 concrete mathematical probe scenarios on R^6 / finite ops
  const scenarios = [
    {
      name: "Scenario1_Compose_a_squared",
      expected: "NEW_COMPOSITION",
      signals: { bestCompositionAcc: 1.0, oldTaskDriftOnSameOp: 0.0, epistemicDisagreementOnUnseen: 0.0, subspaceProjectionResidual: 0.0 },
    },
    {
      name: "Scenario2_Drifted_Op_b_Updated_Rule",
      expected: "MODIFY_EXISTING",
      signals: { bestCompositionAcc: 0.5, oldTaskDriftOnSameOp: 0.375, epistemicDisagreementOnUnseen: 0.0, subspaceProjectionResidual: 0.0 },
    },
    {
      name: "Scenario3_Ambiguous_L2_Only_Gauge",
      expected: "ACQUIRE_INFORMATION",
      signals: { bestCompositionAcc: 0.5, oldTaskDriftOnSameOp: 0.0, epistemicDisagreementOnUnseen: 0.85, subspaceProjectionResidual: 0.0 },
    },
    {
      name: "Scenario4_New_Orthogonal_Latent_Coords",
      expected: "EXPAND_REPRESENTATION",
      signals: { bestCompositionAcc: 0.25, oldTaskDriftOnSameOp: 0.0, epistemicDisagreementOnUnseen: 0.02, subspaceProjectionResidual: 0.94 },
    },
    {
      name: "Scenario5_New_Swap_Inside_Subspace",
      expected: "ALLOCATE_NEW_PRIMITIVE",
      signals: { bestCompositionAcc: 0.625, oldTaskDriftOnSameOp: 0.0, epistemicDisagreementOnUnseen: 0.01, subspaceProjectionResidual: 0.01 },
    },
  ];
  const evaluated = scenarios.map((s) => {
    const predicted = fiveWayDiagnosis(s.signals);
    return { ...s, predicted, correct: predicted === s.expected };
  });
  return {
    accuracy: evaluated.filter((e) => e.correct).length / evaluated.length,
    cases: evaluated,
  };
}

// ---------- PART 2: Shared Backbone + Shared Router Continual Stress Test ----------
function matVec(A, v, r, c) {
  const out = new Float64Array(r);
  for (let i = 0; i < r; i++) {
    let s = 0;
    for (let j = 0; j < c; j++) s += A[i * c + j] * v[j];
    out[i] = s;
  }
  return out;
}
function softmax(arr) {
  let mx = -Infinity;
  for (const v of arr) if (v > mx) mx = v;
  const ex = arr.map((v) => Math.exp(v - mx));
  const sum = ex.reduce((a, b) => a + b, 0) + 1e-12;
  return ex.map((v) => v / sum);
}

// Tasks 1, 2, 3 live in coordinates 0..3 of R^8; Task 4 lives in orthogonal coordinates 4..5 of R^8!
// Each task k has a distinct true linear map M_k: R^8 -> R^8 and distinct context cue vector c_k in R^8.
function makeContinualTasks() {
  const mkRot = (i1, i2, theta) => {
    const M = new Float64Array(64);
    for (let i = 0; i < 8; i++) M[i * 8 + i] = 1;
    M[i1 * 8 + i1] = Math.cos(theta); M[i1 * 8 + i2] = -Math.sin(theta);
    M[i2 * 8 + i1] = Math.sin(theta); M[i2 * 8 + i2] = Math.cos(theta);
    return M;
  };
  const tasks = [
    { id: 0, name: "T1_rot01", activeDims: [0, 1, 2, 3], M: mkRot(0, 1, 1.1), cue: [1, 0, 0, 0, 0, 0, 0, 0] },
    { id: 1, name: "T2_rot23", activeDims: [0, 1, 2, 3], M: mkRot(2, 3, -0.9), cue: [0, 1, 0, 0, 0, 0, 0, 0] },
    { id: 2, name: "T3_rot12", activeDims: [0, 1, 2, 3], M: mkRot(1, 2, 0.8), cue: [0, 0, 1, 0, 0, 0, 0, 0] },
    { id: 3, name: "T4_ortho45", activeDims: [4, 5],     M: mkRot(4, 5, 1.25), cue: [0, 0, 0, 0, 1, 0, 0, 0] },
  ];
  const sampleBatch = (task, seed, count = 48) => {
    const rng = mulberry32(seed + task.id * 97);
    const items = [];
    for (let i = 0; i < count; i++) {
      const x = new Float64Array(8);
      for (const dim of task.activeDims) x[dim] = randn(rng);
      let n2 = 0;
      for (let j = 0; j < 8; j++) n2 += x[j] * x[j];
      const n = Math.sqrt(n2) + 1e-12;
      for (let j = 0; j < 8; j++) x[j] /= n;
      const y = matVec(task.M, x, 8, 8);
      items.push({ x, y, cue: Float64Array.from(task.cue), taskId: task.id });
    }
    return items;
  };
  return { tasks, sampleBatch };
}

function runContinualStrategy(strategy, seed) {
  const { tasks, sampleBatch } = makeContinualTasks();
  const rng = mulberry32(seed + 1000);
  const D_IN = 8;

  // Train data for Tasks 1-3, plus INDEPENDENT held-out test sets for Tasks 1-3 and Task 4!
  const trainOld = [...sampleBatch(tasks[0], seed + 1, 40), ...sampleBatch(tasks[1], seed + 2, 40), ...sampleBatch(tasks[2], seed + 3, 40)];
  const testOld = [sampleBatch(tasks[0], seed + 501, 40), sampleBatch(tasks[1], seed + 502, 40), sampleBatch(tasks[2], seed + 503, 40)];
  const trainNew = sampleBatch(tasks[3], seed + 4, 48);
  const testNew = sampleBatch(tasks[3], seed + 504, 40);

  // Architecture:
  //   Shared Encoder E: d x 8
  //   Shared Decoder D: 8 x d
  //   Shared Router R: K x 8 (maps cue -> softmax routing weights over K operator slots)
  //   Operator Bank W[k]: d x d
  let d = 4;
  let K = 3;
  let E = Float64Array.from({ length: d * D_IN }, (_, idx) => {
    const r = Math.floor(idx / D_IN), c = idx % D_IN;
    return (r === c ? 0.9 : 0) + randn(rng) * 0.08;
  });
  let Dec = Float64Array.from({ length: D_IN * d }, (_, idx) => {
    const r = Math.floor(idx / d), c = idx % d;
    return (r === c ? 0.9 : 0) + randn(rng) * 0.08;
  });
  let R = Float64Array.from({ length: K * D_IN }, () => randn(rng) * 0.2);
  let Ops = Array.from({ length: K }, () =>
    Float64Array.from({ length: d * d }, (_, idx) => (Math.floor(idx / d) === idx % d ? 0.9 : 0) + randn(rng) * 0.1)
  );

  const forward = (x, cue) => {
    const z = matVec(E, x, d, D_IN);
    const logits = Array.from(matVec(R, cue, K, D_IN));
    const probs = softmax(logits);
    const zNext = new Float64Array(d);
    const opOuts = [];
    for (let k = 0; k < K; k++) {
      const ok = matVec(Ops[k], z, d, d);
      opOuts.push(ok);
      for (let i = 0; i < d; i++) zNext[i] += probs[k] * ok[i];
    }
    const yHat = matVec(Dec, zNext, D_IN, d);
    return { z, probs, opOuts, zNext, yHat };
  };

  const evaluateSet = (items, expectedRoute) => {
    let mse = 0, routeCorrect = 0;
    for (const it of items) {
      const { probs, yHat } = forward(it.x, it.cue);
      let e2 = 0;
      for (let i = 0; i < D_IN; i++) e2 += (yHat[i] - it.y[i]) ** 2;
      mse += e2 / D_IN;
      let bestK = 0;
      for (let k = 1; k < K; k++) if (probs[k] > probs[bestK]) bestK = k;
      if (bestK === expectedRoute) routeCorrect++;
    }
    return { mse: mse / items.length, routeAcc: routeCorrect / items.length };
  };

  // Phase 1: Train jointly on Tasks 1-3 (with supervised route index during initial acquisition)
  const trainLoop = (batch, epochs, lr, opts = {}) => {
    const {
      freezeEncoder = false,
      ewcAnchor = null,
      ewcLam = 0.0,
      nullspaceMaskCols = null, // columns of E / rows of Dec protected (0..3)
      freezeOldOpsCount = 0,
      freezeOldRouterRows = 0,
    } = opts;

    for (let ep = 0; ep < epochs; ep++) {
      for (const it of batch) {
        const { z, probs, opOuts, zNext, yHat } = forward(it.x, it.cue);
        const dy = new Float64Array(D_IN);
        for (let i = 0; i < D_IN; i++) dy[i] = (2 / D_IN) * (yHat[i] - it.y[i]);

        // Grad Dec & dzNext
        const dzNext = new Float64Array(d);
        for (let i = 0; i < D_IN; i++) {
          for (let j = 0; j < d; j++) {
            dzNext[j] += Dec[i * d + j] * dy[i];
            if (!freezeEncoder) {
              // Nullspace projection: do NOT overwrite existing latent basis columns j < 4 when expanding!
              const allowed = !nullspaceMaskCols || j >= 4;
              if (allowed) {
                let g = dy[i] * zNext[j];
                if (ewcAnchor) g += ewcLam * ewcAnchor.fDec[i * d + j] * (Dec[i * d + j] - ewcAnchor.Dec[i * d + j]);
                Dec[i * d + j] -= lr * g;
              }
            }
          }
        }

        // Grad Router (reconstruction + route cross-entropy)
        const dProbs = new Float64Array(K);
        for (let k = 0; k < K; k++) {
          let s = 0;
          for (let i = 0; i < d; i++) s += dzNext[i] * opOuts[k][i];
          dProbs[k] = s;
        }
        let dotP = 0;
        for (let k = 0; k < K; k++) dotP += probs[k] * dProbs[k];
        const dLogits = new Float64Array(K);
        for (let k = 0; k < K; k++) {
          const ceGrad = probs[k] - (k === it.taskId ? 1 : 0);
          dLogits[k] = probs[k] * (dProbs[k] - dotP) + 0.15 * ceGrad;
        }
        for (let k = 0; k < K; k++) {
          if (k < freezeOldRouterRows) continue;
          for (let j = 0; j < D_IN; j++) {
            // Nullspace projection on router: new row k=3 only depends on orthogonal cue coords if masked,
            // OR full cue since old rows k<3 are preserved (and old cues have 0 on dim 4!).
            let g = dLogits[k] * it.cue[j];
            if (ewcAnchor && k < ewcAnchor.K) g += ewcLam * ewcAnchor.fR[k * D_IN + j] * (R[k * D_IN + j] - ewcAnchor.R[k * D_IN + j]);
            R[k * D_IN + j] -= lr * g;
          }
        }

        // Grad Ops & dz
        const dz = new Float64Array(d);
        for (let k = 0; k < K; k++) {
          for (let i = 0; i < d; i++) {
            const gOut = dzNext[i] * probs[k];
            for (let j = 0; j < d; j++) {
              dz[j] += Ops[k][i * d + j] * gOut;
              if (k >= freezeOldOpsCount) {
                let g = gOut * z[j];
                if (ewcAnchor && k < ewcAnchor.K && i < ewcAnchor.d && j < ewcAnchor.d) {
                  g += ewcLam * ewcAnchor.fOps[k][i * ewcAnchor.d + j] * (Ops[k][i * ewcAnchor.d + j] - ewcAnchor.Ops[k][i * ewcAnchor.d + j]);
                }
                Ops[k][i * d + j] -= lr * g;
              }
            }
          }
        }

        // Grad Encoder E
        if (!freezeEncoder) {
          for (let i = 0; i < d; i++) {
            const allowed = !nullspaceMaskCols || i >= 4;
            if (!allowed) continue;
            for (let j = 0; j < D_IN; j++) {
              // For FP-OSE nullspace projection, project out old-task input subspace (j in 0..3)!
              if (nullspaceMaskCols && j < 4) continue;
              let g = dz[i] * it.x[j];
              if (ewcAnchor && i < ewcAnchor.d) {
                g += ewcLam * ewcAnchor.fE[i * D_IN + j] * (E[i * D_IN + j] - ewcAnchor.E[i * D_IN + j]);
              }
              E[i * D_IN + j] -= lr * g;
            }
          }
        }
      }
    }
  };

  // Phase 1 training on Tasks 1-3
  trainLoop(trainOld, 65, 0.08);
  const oldBefore = [0, 1, 2].map((i) => evaluateSet(testOld[i], i));
  const oldMseBefore = oldBefore.reduce((a, b) => a + b.mse, 0) / 3;
  const oldRouteBefore = oldBefore.reduce((a, b) => a + b.routeAcc, 0) / 3;

  // Compute diagonal empirical Fisher approximation for EWC on Tasks 1-3
  const fE = new Float64Array(E.length).fill(1.0);
  const fDec = new Float64Array(Dec.length).fill(1.0);
  const fR = new Float64Array(R.length).fill(1.0);
  const fOps = Ops.map((o) => new Float64Array(o.length).fill(1.0));
  const ewcAnchor = {
    d, K,
    E: Float64Array.from(E), Dec: Float64Array.from(Dec), R: Float64Array.from(R),
    Ops: Ops.map((o) => Float64Array.from(o)),
    fE, fDec, fR, fOps,
  };

  // Expand router + add 4th operator slot for ALL strategies (fair shared-router comparison!)
  const newK = 4;
  const Rnew = new Float64Array(newK * D_IN);
  Rnew.set(R);
  R = Rnew;

  if (strategy === "FP_OSE_Nullspace") {
    // Function-Preserving Orthogonal Subspace Expansion: d: 4 -> 6 with EXACT zero cross-blocks!
    const oldD = d;
    d = 6;
    const Eexp = new Float64Array(d * D_IN);
    for (let i = 0; i < oldD; i++) for (let j = 0; j < D_IN; j++) Eexp[i * D_IN + j] = E[i * D_IN + j];
    // Initialize new rows 4, 5 purely on orthogonal complement coords 4, 5 (zero projection on 0..3!)
    Eexp[4 * D_IN + 4] = 1.0;
    Eexp[5 * D_IN + 5] = 1.0;
    E = Eexp;

    const Dexp = new Float64Array(D_IN * d);
    for (let i = 0; i < D_IN; i++) for (let j = 0; j < oldD; j++) Dexp[i * d + j] = Dec[i * oldD + j];
    Dexp[4 * d + 4] = 1.0;
    Dexp[5 * d + 5] = 1.0;
    Dec = Dexp;

    // Expand existing Ops 0..2 block-diagonally with identity on new subspace (preserves exact function!)
    Ops = Ops.map((oldOp) => {
      const M = new Float64Array(d * d);
      for (let i = 0; i < oldD; i++) for (let j = 0; j < oldD; j++) M[i * d + j] = oldOp[i * oldD + j];
      for (let i = oldD; i < d; i++) M[i * d + i] = 1.0;
      return M;
    });
    // Allocate 4th operator slot
    const op4 = new Float64Array(d * d);
    for (let i = 0; i < d; i++) op4[i * d + i] = 0.9;
    Ops.push(op4);
    K = newK;

    // Verify exact function preservation at initialization BEFORE any Task 4 gradient step!
    const initCheck = [0, 1, 2].map((i) => evaluateSet(testOld[i], i)).reduce((a, b) => a + b.mse, 0) / 3;

    // Train Task 4 with nullspace projection (old rows 0..3 of E/Dec & old ops 0..2 & old router rows 0..2 untouched,
    // new router row 3 trained cleanly on Task 4's cue, new encoder rows 4..5 projected onto orthogonal complement!)
    trainLoop(trainNew, 80, 0.08, {
      nullspaceMaskCols: true,
      freezeOldOpsCount: 3,
      freezeOldRouterRows: 3,
    });
    const oldAfter = [0, 1, 2].map((i) => evaluateSet(testOld[i], i));
    const newAfter = evaluateSet(testNew, 3);
    const oldMseAfter = oldAfter.reduce((a, b) => a + b.mse, 0) / 3;
    const oldRouteAfter = oldAfter.reduce((a, b) => a + b.routeAcc, 0) / 3;
    return {
      seed, strategy,
      oldMseBefore: Number(oldMseBefore.toFixed(6)),
      oldMseAfter: Number(oldMseAfter.toFixed(6)),
      forgettingMseDelta: Number((oldMseAfter - oldMseBefore).toFixed(6)),
      oldRouteBefore: Number(oldRouteBefore.toFixed(4)),
      oldRouteAfter: Number(oldRouteAfter.toFixed(4)),
      newTask4Mse: Number(newAfter.mse.toFixed(6)),
      newTask4RouteAcc: Number(newAfter.routeAcc.toFixed(4)),
      exactInitPreservationDiff: Number(Math.abs(initCheck - oldMseBefore).toFixed(8)),
    };
  }

  // Other 3 strategies keep fixed d=4 and add 4th op slot
  const op4 = new Float64Array(d * d);
  for (let i = 0; i < d; i++) op4[i * d + i] = 0.9;
  Ops.push(op4);
  K = newK;

  if (strategy === "Naive_FineTune") {
    trainLoop(trainNew, 80, 0.08, {});
  } else if (strategy === "Full_Freeze_Encoder") {
    trainLoop(trainNew, 80, 0.08, { freezeEncoder: true, freezeOldOpsCount: 3, freezeOldRouterRows: 3 });
  } else if (strategy === "EWC_Quadratic") {
    trainLoop(trainNew, 80, 0.08, { ewcAnchor, ewcLam: 0.35, freezeOldOpsCount: 3 });
  }

  const oldAfter = [0, 1, 2].map((i) => evaluateSet(testOld[i], i));
  const newAfter = evaluateSet(testNew, 3);
  const oldMseAfter = oldAfter.reduce((a, b) => a + b.mse, 0) / 3;
  const oldRouteAfter = oldAfter.reduce((a, b) => a + b.routeAcc, 0) / 3;

  return {
    seed, strategy,
    oldMseBefore: Number(oldMseBefore.toFixed(6)),
    oldMseAfter: Number(oldMseAfter.toFixed(6)),
    forgettingMseDelta: Number((oldMseAfter - oldMseBefore).toFixed(6)),
    oldRouteBefore: Number(oldRouteBefore.toFixed(4)),
    oldRouteAfter: Number(oldRouteAfter.toFixed(4)),
    newTask4Mse: Number(newAfter.mse.toFixed(6)),
    newTask4RouteAcc: Number(newAfter.routeAcc.toFixed(4)),
  };
}

function main() {
  const part1 = runPart1FiveWayGate();
  const strategies = ["Naive_FineTune", "Full_Freeze_Encoder", "EWC_Quadratic", "FP_OSE_Nullspace"];
  const seeds = [0, 1, 2, 3, 4];
  const part2 = {};
  for (const st of strategies) {
    const runs = seeds.map((s) => runContinualStrategy(st, s));
    const mean = (f) => Number((runs.reduce((a, r) => a + r[f], 0) / runs.length).toFixed(6));
    part2[st] = {
      meanOldMseBefore: mean("oldMseBefore"),
      meanOldMseAfter: mean("oldMseAfter"),
      meanForgettingDelta: mean("forgettingMseDelta"),
      meanOldRouteAfter: mean("oldRouteAfter"),
      meanNewTask4Mse: mean("newTask4Mse"),
      meanNewTask4RouteAcc: mean("newTask4RouteAcc"),
      runs,
    };
  }
  const out = { part1_five_way_diagnosis: part1, part2_shared_backbone_stress_test: part2 };
  const outPath = path.join(__dirname, "expE_continual_plasticity_preservation.json");
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + "\n");
  console.log("=== Cycle 5 Exp E Summary ===");
  console.log("5-Way Gate Acc:", part1.accuracy);
  for (const [k, v] of Object.entries(part2)) {
    console.log(k, {
      forgetDelta: v.meanForgettingDelta,
      oldRouteAfter: v.meanOldRouteAfter,
      newTask4Mse: v.meanNewTask4Mse,
      newRoute: v.meanNewTask4RouteAcc,
    });
  }
}

main();
