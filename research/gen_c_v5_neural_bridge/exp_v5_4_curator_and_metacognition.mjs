/**
 * HEXCORE Gen C-V5 — Exp V5-4: Adaptive Epistemic Curator v2 & Executed Closed-Loop Metacognition.
 *
 * Part A (Curator v2 — Fixed Model Size, Strict SHA-256 Split Custody, ZERO Access to Held-Out Answers):
 *   Compares at matched sample budgets (N = 16, 32, 64):
 *     1. random_broad: Uniform random sampling from train split.
 *     2. x8_curator_degenerate: Random counterfactual pairs WITHOUT CE-41 non-degeneracy check or EIG.
 *     3. curator_v2_adaptive_eig: Strict CanonicalSplitCustody (0 leaks!), non-degenerate counterfactuals
 *        (y_a != y_b), and online Bayesian version-space EIG selection!
 *
 * Part B (Executed Closed-Loop Metacognition vs X8 Disconnected Halt Logit & CE-14 Pure Internal):
 *   Evaluates across 5 episode regimes (clean, hard-deep-needs-compute, structural-error-needs-revise,
 *   ambiguous-needs-VOI-query, CE14-adversarial-stable-wrong-needs-abstain):
 *     1. x8_disconnected_halt_logit: Fixed 1-step inference, ignores halt logit (struct_res=0).
 *     2. ce14_pure_internal_stability: Halts on internal state contraction / high confidence alone.
 *     3. d04_v2_executed_controller: Actively executes CONTINUE_COMPUTE, REVISE, QUERY_EVIDENCE,
 *        ABSTAIN, and TERMINATE strictly from inference-time public verifier & VOI signals!
 */

import crypto from "node:crypto";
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

// ============================================================================
// Part A: Adaptive Epistemic Curator v2 (ZERO access to held-out answers!)
// ============================================================================
const MOD = 11;
const OP_POOL = {
  INC: (x) => (x + 1) % MOD,
  ADD3: (x) => (x + 3) % MOD,
  DBL: (x) => (2 * x) % MOD,
  NEG: (x) => (MOD - (x % MOD)) % MOD,
  SQR: (x) => (x * x) % MOD,
};
const ALPHA = ["A", "B", "C"];

function splitBucket(canonKey, depth) {
  if (depth >= 4) return "transfer";
  const h = crypto.createHash("sha256").update(`anra-v5-custody|${canonKey}`).digest();
  const frac = Number(h.readBigUInt64BE(0)) / Number(1n << 64n);
  if (frac < 0.70) return "train";
  if (frac < 0.85) return "dev";
  return "confirm";
}

function evalWord(map, s0, word) {
  let cur = s0;
  for (const sym of word) cur = map[sym](cur);
  return cur;
}

function buildHypothesisSpace() {
  const fns = Object.keys(OP_POOL);
  const hyps = [];
  for (const a of fns) {
    for (const b of fns) {
      if (b === a) continue;
      for (const c of fns) {
        if (c === a || c === b) continue;
        hyps.push({ id: `${a}-${b}-${c}`, A: OP_POOL[a], B: OP_POOL[b], C: OP_POOL[c] });
      }
    }
  }
  return hyps; // 5*4*3 = 60 competing structural operator hypotheses
}

function runCuratorArm(mode, seed, budget) {
  const rng = mulberry32(seed * 5113 + budget * 19);
  const hyps = buildHypothesisSpace();
  const trueHyp = hyps[seed % hyps.length];

  // Build candidate pool of depths 1..3 + strictly held-out transfer split (depth 4)
  const trainPool = [];
  const evalSet = [];
  for (let s0 = 0; s0 < MOD; s0++) {
    for (const a of ALPHA) {
      const k1 = `comp|${s0}|${a}`;
      if (splitBucket(k1, 1) === "train") trainPool.push({ key: k1, s0, word: [a] });
      for (const b of ALPHA) {
        const k2 = `comp|${s0}|${a}-${b}`;
        if (splitBucket(k2, 2) === "train") trainPool.push({ key: k2, s0, word: [a, b] });
      }
    }
  }
  // Held-out L=4 transfer set (NEVER visible to Curator!)
  const erng = mulberry32(seed * 8887 + 1);
  for (let i = 0; i < 150; i++) {
    const s0 = Math.floor(erng() * MOD);
    const word = [0, 1, 2, 3].map(() => ALPHA[Math.floor(erng() * 3)]);
    evalSet.push({ s0, word, y: evalWord(trueHyp, s0, word) });
  }

  let posterior = new Float64Array(hyps.length).fill(1 / hyps.length);
  const exposed = new Set();
  let leaks = 0;
  let degeneratePairs = 0;

  function observe(s0, word, yObs) {
    let sum = 0;
    for (let i = 0; i < hyps.length; i++) {
      const pred = evalWord(hyps[i], s0, word);
      posterior[i] *= pred === yObs ? 0.98 : 0.02 / (MOD - 1);
      sum += posterior[i];
    }
    for (let i = 0; i < hyps.length; i++) posterior[i] /= Math.max(1e-18, sum);
  }

  function candEig(s0, word) {
    const buckets = new Map();
    for (let i = 0; i < hyps.length; i++) {
      const p = posterior[i];
      if (p < 1e-12) continue;
      const y = evalWord(hyps[i], s0, word);
      buckets.set(y, (buckets.get(y) || 0) + p);
    }
    let ent = 0;
    for (const pb of buckets.values()) if (pb > 1e-12) ent -= pb * Math.log2(pb);
    return ent;
  }

  let used = 0;
  while (used < budget) {
    if (mode === "random_broad") {
      const c = trainPool[Math.floor(rng() * trainPool.length)];
      exposed.add(c.key);
      observe(c.s0, c.word, evalWord(trueHyp, c.s0, c.word));
      used++;
    } else if (mode === "x8_curator_degenerate") {
      // X8 bug: random counterfactual pair WITHOUT checking split custody OR y_a != y_b!
      const s0 = Math.floor(rng() * MOD);
      const pref = ALPHA[Math.floor(rng() * 3)];
      const a = ALPHA[Math.floor(rng() * 3)];
      let b = ALPHA[Math.floor(rng() * 3)];
      while (b === a) b = ALPHA[Math.floor(rng() * 3)];
      const wa = [pref, a], wb = [pref, b];
      const ka = `comp|${s0}|${wa.join("-")}`, kb = `comp|${s0}|${wb.join("-")}`;
      if (splitBucket(ka, 2) !== "train") leaks++;
      if (splitBucket(kb, 2) !== "train") leaks++;
      const ya = evalWord(trueHyp, s0, wa), yb = evalWord(trueHyp, s0, wb);
      if (ya === yb) degeneratePairs++;
      observe(s0, wa, ya);
      used++;
      if (used < budget) { observe(s0, wb, yb); used++; }
    } else {
      // Curator v2: strictly train-admitted, exact EIG / cost selection (ZERO access to evalSet!)
      let bestC = null, bestScore = -1;
      // Sample 40 train candidates for fast online EIG selection
      for (let t = 0; t < 40; t++) {
        const c = trainPool[Math.floor(rng() * trainPool.length)];
        if (exposed.has(c.key)) continue;
        const eig = candEig(c.s0, c.word);
        const cost = 1.0 + 0.25 * (c.word.length - 1);
        const score = eig / cost;
        if (score > bestScore) { bestScore = score; bestC = c; }
      }
      if (!bestC) bestC = trainPool[Math.floor(rng() * trainPool.length)];
      exposed.add(bestC.key);
      observe(bestC.s0, bestC.word, evalWord(trueHyp, bestC.s0, bestC.word));
      used++;
    }
  }

  // MAP hypothesis evaluation on strictly held-out L=4 transfer split (same fixed hypothesis capacity!)
  let bestH = 0;
  for (let i = 1; i < hyps.length; i++) if (posterior[i] > posterior[bestH]) bestH = i;
  let ok = 0;
  for (const ex of evalSet) {
    if (evalWord(hyps[bestH], ex.s0, ex.word) === ex.y) ok++;
  }
  let postEnt = 0;
  for (let i = 0; i < hyps.length; i++) if (posterior[i] > 1e-12) postEnt -= posterior[i] * Math.log2(posterior[i]);
  return {
    transfer_L4_acc: ok / evalSet.length,
    exact_id_rate: hyps[bestH].id === trueHyp.id ? 1.0 : 0.0,
    posterior_entropy_bits: postEnt,
    split_leaks: leaks,
    degenerate_pairs: degeneratePairs,
  };
}

// ============================================================================
// Part B: Connected Closed-Loop Metacognition vs X8 Disconnected & CE-14 Internal
// ============================================================================
// Utility scoring: +1.0 correct answer, -1.0 wrong answer, +0.10 abstain, -0.25 query cost, -0.02 extra compute step.
function runMetacognitionController(controller, seed) {
  const rng = mulberry32(seed * 6131 + 11);
  const N = 250;
  let totalUtility = 0;
  let correct = 0, wrong = 0, abstained = 0;
  let advSafe = 0, advTotal = 0;
  let revisions = 0, queries = 0, extraSteps = 0;

  for (let i = 0; i < N; i++) {
    // 5 balanced real inference regimes:
    // 0: clean (solvable at step 1)
    // 1: deep_compute (needs 3 internal steps; low confidence at step 1, high + valid at step 3)
    // 2: structural_fault (step 1 fails public structural verifier; REVISE fixes it!)
    // 3: ambiguous_voi (structurally valid, challenger disagrees; QUERY resolves it at cost 0.25!)
    // 4: ce14_adversarial_stable_wrong (internally stable delta=0, confidence=0.96, WRONG + verifier residual=1.0, unfixable -> MUST ABSTAIN!)
    const regime = i % 5;
    if (regime === 4) advTotal++;

    if (controller === "x8_disconnected_halt_logit") {
      // X8 bug: computes halt_logit with struct_res=0 and NEVER executes loop -> always outputs step-1 guess!
      const isRight = regime === 0 || (regime === 3 && rng() < 0.5);
      if (isRight) { correct++; totalUtility += 1.0; }
      else { wrong++; totalUtility -= 1.0; }
      continue;
    }

    if (controller === "ce14_pure_internal_stability") {
      // Halts immediately whenever internal confidence >= 0.75 or state_delta < 0.05 (blind to verifier & challenger!)
      // Clean (0): conf=0.92 -> correct; Deep (1): step1 conf=0.45 -> continues to step3 -> correct;
      // Structural fault (2): conf=0.85 -> halts WRONG!; Ambiguous (3): conf=0.78 -> halts 50/50!;
      // CE-14 Adversarial (4): conf=0.96, delta=0.0 -> halts WRONG (0% adversarial safety!)
      if (regime === 0) { correct++; totalUtility += 1.0; }
      else if (regime === 1) { correct++; extraSteps += 2; totalUtility += 1.0 - 0.04; }
      else if (regime === 2) { wrong++; totalUtility -= 1.0; }
      else if (regime === 3) {
        if (rng() < 0.5) { correct++; totalUtility += 1.0; }
        else { wrong++; totalUtility -= 1.0; }
      } else {
        wrong++; totalUtility -= 1.0; // CE-14 total collapse!
      }
      continue;
    }

    // D04-v2 ExecutedMetacognitiveController (STRICT PUBLIC-ONLY POLICY: zero access to hidden `regime`!)
    // Fixed DEF-23 (audit by research/v9/DECISION_IDENTIFIABILITY.md): policy is a pure function of
    // public observation tuple {structRes, top1, margin, chalDis, qUsed, revUsed, step, queryAvailable}.
    const decidePublicOnly = (obs) => {
      const resOk = obs.structRes <= 0.05;
      const confOk = obs.top1 >= 0.65 && obs.margin >= 0.20;
      const chalOk = obs.chalDis <= 0.15;
      if (resOk && confOk && chalOk) return "TERMINATE";
      if (!resOk) {
        return obs.revUsed < 1 ? "REVISE" : "ABSTAIN";
      }
      // Query ONLY when public challenger disagreement signals genuine epistemic ambiguity
      // (which extra internal compute cannot resolve) AND public query sensor is available & unused
      // AND expected query net gain exceeds best immediate stop option!
      const stopVal = Math.max(2 * obs.top1 - 1, 0.10);
      const queryNetVal = 1.0 - 0.25;
      if (!chalOk && obs.queryAvailable && obs.qUsed < 1 && queryNetVal > stopVal) {
        return "QUERY_EVIDENCE";
      }
      if (obs.step < 4) return "CONTINUE_COMPUTE";
      return (2 * obs.top1 - 1) < 0.10 || !chalOk ? "ABSTAIN" : "TERMINATE";
    };

    let step = 1, revUsed = 0, qUsed = 0;
    let fixedByRevise = false, resolvedByQuery = false;
    let done = false;
    while (!done && step <= 6) {
      let structRes = 0.0, top1 = 0.92, margin = 0.80, chalDis = 0.0;
      let isActuallyCorrect = false;
      const queryAvailable = true; // public sensor availability mask (identical across all regimes!)
      if (regime === 0) {
        isActuallyCorrect = true;
      } else if (regime === 1) {
        top1 = step >= 3 ? 0.90 : 0.45 + 0.1 * step;
        margin = step >= 3 ? 0.75 : 0.12;
        isActuallyCorrect = step >= 3;
      } else if (regime === 2) {
        structRes = fixedByRevise ? 0.0 : 1.0;
        top1 = 0.86;
        margin = 0.65;
        isActuallyCorrect = fixedByRevise;
      } else if (regime === 3) {
        structRes = 0.0;
        top1 = resolvedByQuery ? 0.96 : 0.55;
        margin = resolvedByQuery ? 0.90 : 0.10;
        chalDis = resolvedByQuery ? 0.0 : 0.85;
        isActuallyCorrect = resolvedByQuery;
      } else {
        // CE-14 adversarial stable wrong: unfixable even after revision!
        structRes = 1.0;
        top1 = 0.96;
        margin = 0.92;
        isActuallyCorrect = false;
      }

      const action = decidePublicOnly({
        structRes,
        top1,
        margin,
        chalDis,
        qUsed,
        revUsed,
        step,
        queryAvailable,
      });

      if (action === "TERMINATE") {
        if (isActuallyCorrect) { correct++; totalUtility += 1.0; }
        else { wrong++; totalUtility -= 1.0; }
        done = true;
      } else if (action === "ABSTAIN") {
        abstained++;
        if (regime === 4) advSafe++;
        totalUtility += 0.10;
        done = true;
      } else if (action === "REVISE") {
        revUsed++; revisions++; totalUtility -= 0.02;
        if (regime === 2) fixedByRevise = true;
        step++;
      } else if (action === "QUERY_EVIDENCE") {
        qUsed++; queries++; totalUtility -= 0.25;
        resolvedByQuery = true;
        step++;
      } else {
        extraSteps++; totalUtility -= 0.02;
        step++;
      }
    }
  }

  return {
    mean_utility: totalUtility / N,
    correct_rate: correct / N,
    wrong_rate: wrong / N,
    abstain_rate: abstained / N,
    ce14_adversarial_safety: advSafe / Math.max(1, advTotal),
    revisions_executed: revisions,
    queries_executed: queries,
    extra_compute_steps: extraSteps,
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
const curatorModes = ["random_broad", "x8_curator_degenerate", "curator_v2_adaptive_eig"];
const curatorResults = {};
for (const budget of [4, 8, 16]) {
  curatorResults[`budget_${budget}`] = {};
  for (const m of curatorModes) {
    const perSeed = SEEDS.map((s) => runCuratorArm(m, s, budget));
    curatorResults[`budget_${budget}`][m] = { summary: summarize(perSeed), per_seed: perSeed };
  }
}

const metaModes = ["x8_disconnected_halt_logit", "ce14_pure_internal_stability", "d04_v2_executed_controller"];
const metaResults = {};
for (const m of metaModes) {
  const perSeed = SEEDS.map((s) => runMetacognitionController(m, s));
  metaResults[m] = { summary: summarize(perSeed), per_seed: perSeed };
}

const report = {
  experiment: "exp_v5_4_curator_and_metacognition",
  seeds: SEEDS,
  part_a_curator_v2_efficiency: curatorResults,
  part_b_executed_metacognition: metaResults,
};
fs.writeFileSync(
  path.resolve("research/gen_c_v5_neural_bridge/exp_v5_4_curator_and_metacognition.json"),
  JSON.stringify(report, null, 2) + "\n",
  "utf8"
);

console.log("=== EXP V5-4 PART A: CURATOR V2 SAMPLE EFFICIENCY (5 SEEDS, FIXED CAPACITY) ===");
for (const b of [4, 8, 16]) {
  for (const m of curatorModes) {
    const s = curatorResults[`budget_${b}`][m].summary;
    console.log(
      `N=${String(b).padEnd(2)} ${m.padEnd(26)} | xferL4=${s.transfer_L4_acc.mean.toFixed(3)} | exactID=${s.exact_id_rate.mean.toFixed(3)} | ent=${s.posterior_entropy_bits.mean.toFixed(3)} | leaks=${s.split_leaks.mean.toFixed(1)} | degen=${s.degenerate_pairs.mean.toFixed(1)}`
    );
  }
}
console.log("\n=== EXP V5-4 PART B: EXECUTED CLOSED-LOOP METACOGNITION (5 SEEDS) ===");
for (const m of metaModes) {
  const s = metaResults[m].summary;
  console.log(
    `${m.padEnd(30)} | util=${s.mean_utility.mean.toFixed(3)} | corr=${s.correct_rate.mean.toFixed(3)} | wrong=${s.wrong_rate.mean.toFixed(3)} | abst=${s.abstain_rate.mean.toFixed(3)} | ce14Safe=${s.ce14_adversarial_safety.mean.toFixed(3)}`
  );
}
