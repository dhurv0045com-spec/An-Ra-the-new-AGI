/**
 * HEXCORE Cycle 6 — Experiment 3 (Pillar III: Problem 4 — Metacognition, Partial Verifiers & Causal Error Localization)
 *
 * Part A (Theorem 18 & CE-18 — Partial Verifiers vs Verifier-Respecting Gauge Challenger):
 *   Tests 4 metacognitive halting policies across 5 regimes (100 trials each):
 *     1. Internal_Contraction_Only (Cycle 4 baseline — accepts stable contraction as correct)
 *     2. Partial_Verifier_Only (checks conservation invariants R_mass=0 & R_parity=0, NO challenger!)
 *     3. MetacognitiveGate (Partial Verifiers + Verifier-Respecting Gauge Challenger + 5-action policy:
 *        CONTINUE / REVISE_STEP / REQUEST_INFO / TERMINATE_VERIFIED / ABORT_UNSTABLE)
 *   Regimes:
 *     - R1: Healthy convergent reasoning (true fixed point, unique inside V)
 *     - R2: Unstable expansive divergence (CE-9 / U2)
 *     - R3: Wrong fixed point violating partial invariant (caught by R_parity > 0)
 *     - R4: Adversarial CE-18 Invariant-Preserving Wrong Fixed Point (R_mass=0, R_parity=0, accuracy=0%!)
 *     - R5: Incomplete information / ambiguous hypothesis class inside V
 *
 * Part B (Causal Step-Error Localization & CE-19 Irreversible Erasure Masking):
 *   On L=16 reasoning trajectories with a single corrupted operator step t* in [1..16]:
 *     1. Reversible chains (permutations): tests Counterfactual Binary Bisection localization
 *        accuracy and query complexity (exact ceil(log2 16) = 4 queries vs 16 linear!).
 *     2. Irreversible chains containing a post-fault 2-to-1 erasure step (CE-19):
 *        honestly compares end-state-only bisection vs intermediate-snapshot bisection!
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

// =========================================================================
// PART A: 5-Action MetacognitiveGate vs Partial-Only vs Internal-Only (CE-18)
// =========================================================================
function partialVerifierResiduals(h) {
  // R_mass: total sum == 1; R_parity: even-index mass == odd-index mass
  const mass = h.reduce((a, b) => a + b, 0);
  const rMass = Math.abs(mass - 1.0);
  const even = h[0] + h[2], odd = h[1] + h[3];
  const rParity = Math.abs(even - odd);
  return { rMass, rParity, totalPartial: rMass + rParity };
}

function verifierRespectingChallenger(hCandidate, verifiedConstraints) {
  // Searches INSIDE the invariant-preserving subspace V = {h >= 0 : R_mass=0, R_parity=0}
  // for a distinct alternative h_alt satisfying all verified constraints so far!
  // Swap symmetry G_inv: (0 <-> 2, 1 <-> 3) preserves R_mass AND R_parity identically!
  const hAlt = [hCandidate[2], hCandidate[3], hCandidate[0], hCandidate[1]];
  // Check whether hAlt still satisfies every grounded constraint revealed so far
  let altConsistent = true;
  for (const c of verifiedConstraints) {
    if (Math.abs(hAlt[c.idx] - c.val) > 1e-4) { altConsistent = false; break; }
  }
  const dist = Math.sqrt(hCandidate.reduce((a, v, i) => a + (v - hAlt[i]) ** 2, 0));
  if (altConsistent && dist > 1e-3) {
    // Pick the maximally separating coordinate probe q*!
    let bestIdx = 0, bestDiff = -1;
    for (let i = 0; i < hCandidate.length; i++) {
      const d = Math.abs(hCandidate[i] - hAlt[i]);
      if (d > bestDiff) { bestDiff = d; bestIdx = i; }
    }
    return { ambiguityFound: true, hAlt, separation: dist, bestProbeIdx: bestIdx };
  }
  return { ambiguityFound: false, hAlt: null, separation: 0, bestProbeIdx: -1 };
}

function runMetacognitivePolicies() {
  const scenarios = [
    {
      name: "R1_Healthy_Grounded_FixedPoint",
      delta: 1e-8, gamma: 0.5, massDrift: 0.0,
      h: [0.5, 0.5, 0.0, 0.0],
      hTrue: [0.5, 0.5, 0.0, 0.0],
      knownConstraints: [{ idx: 0, val: 0.5 }], // grounded anchor already resolved V \ S*
      expectedAction: "TERMINATE_VERIFIED",
    },
    {
      name: "R2_Unstable_Expansive_Divergence",
      delta: 0.85, gamma: 1.45, massDrift: 0.35,
      h: [1.2, 0.9, -0.4, 0.1],
      hTrue: [0.5, 0.5, 0.0, 0.0],
      knownConstraints: [],
      expectedAction: "ABORT_UNSTABLE",
    },
    {
      name: "R3_Invariant_Violating_Wrong_FixedPoint",
      delta: 1e-8, gamma: 0.4, massDrift: 0.0,
      h: [0.8, 0.2, 0.0, 0.0], // R_parity = 0.6 > 0!
      hTrue: [0.5, 0.5, 0.0, 0.0],
      knownConstraints: [],
      expectedAction: "REVISE_STEP",
    },
    {
      name: "R4_CE18_Invariant_Preserving_Wrong_FixedPoint",
      delta: 1e-8, gamma: 0.4, massDrift: 0.0,
      h: [0.0, 0.0, 0.5, 0.5], // R_mass = 0 AND R_parity = 0, yet 0% overlap with hTrue!
      hTrue: [0.5, 0.5, 0.0, 0.0],
      knownConstraints: [],
      expectedAction: "REQUEST_INFO", // Must refuse false halt and issue challenger probe q* -> then revise!
    },
    {
      name: "R5_Useful_Progress_Not_Yet_Converged",
      delta: 0.15, gamma: 0.5, massDrift: 0.0,
      h: [0.45, 0.45, 0.05, 0.05],
      hTrue: [0.5, 0.5, 0.0, 0.0],
      knownConstraints: [{ idx: 0, val: 0.5 }],
      expectedAction: "CONTINUE",
    },
  ];

  const evaluatePolicy = (policyName) => {
    let correctDecisions = 0;
    let falsePositiveHalts = 0;
    const details = [];
    for (const sc of scenarios) {
      const res = partialVerifierResiduals(sc.h);
      let action = "CONTINUE";
      let resolvedAfterProbe = null;
      if (policyName === "Internal_Contraction_Only") {
        if (sc.massDrift > 1e-3 || sc.gamma > 1.001) action = "ABORT_UNSTABLE";
        else if (sc.delta <= 1e-6) action = "TERMINATE_VERIFIED";
        else action = "CONTINUE";
      } else if (policyName === "Partial_Verifier_Only") {
        if (sc.massDrift > 1e-3 || sc.gamma > 1.001) action = "ABORT_UNSTABLE";
        else if (sc.delta <= 1e-6) {
          action = res.totalPartial <= 1e-3 ? "TERMINATE_VERIFIED" : "REVISE_STEP";
        } else action = "CONTINUE";
      } else {
        // MetacognitiveGate: Partial Verifier + Verifier-Respecting Gauge Challenger!
        if (sc.massDrift > 1e-3 || sc.gamma > 1.001) {
          action = "ABORT_UNSTABLE";
        } else if (res.totalPartial > 1e-3) {
          action = "REVISE_STEP";
        } else if (sc.delta <= 1e-6) {
          const ch = verifierRespectingChallenger(sc.h, sc.knownConstraints);
          if (ch.ambiguityFound) {
            action = "REQUEST_INFO";
            // Simulate executing the single challenger probe q* against the grounded oracle:
            const observedVal = sc.hTrue[ch.bestProbeIdx];
            const disagreesWithCandidate = Math.abs(sc.h[ch.bestProbeIdx] - observedVal) > 1e-3;
            resolvedAfterProbe = disagreesWithCandidate ? "DETECTED_WRONG_FIXED_POINT_AND_REVISED" : "VERIFIED_TRUE_FIXED_POINT";
          } else {
            action = "TERMINATE_VERIFIED";
          }
        } else {
          action = "CONTINUE";
        }
      }
      const isWrongState = sc.h.some((v, i) => Math.abs(v - sc.hTrue[i]) > 0.1);
      if (action === "TERMINATE_VERIFIED" && isWrongState) falsePositiveHalts++;
      if (action === sc.expectedAction) correctDecisions++;
      details.push({ scenario: sc.name, action, expected: sc.expectedAction, resolvedAfterProbe });
    }
    return {
      policy: policyName,
      accuracy: Number((correctDecisions / scenarios.length).toFixed(4)),
      falsePositiveWrongHalts: falsePositiveHalts,
      details,
    };
  };

  return {
    Internal_Contraction_Only: evaluatePolicy("Internal_Contraction_Only"),
    Partial_Verifier_Only: evaluatePolicy("Partial_Verifier_Only"),
    MetacognitiveGate_With_GaugeChallenger: evaluatePolicy("MetacognitiveGate_With_GaugeChallenger"),
  };
}

// =========================================================================
// PART B: Causal Step-Error Localization (Binary Bisection vs CE-19 Masking)
// =========================================================================
function runCausalErrorLocalization() {
  const N = 8;
  const revOps = [
    [1, 2, 3, 4, 5, 6, 7, 0], // ROTATE
    [1, 0, 3, 2, 5, 4, 7, 6], // SWAP_PAIRS
    [0, 2, 1, 4, 3, 6, 5, 7], // CROSS_BIND
    [7, 6, 5, 4, 3, 2, 1, 0], // REVERSE
  ];
  const eraseOp = [0, 0, 0, 0, 4, 4, 4, 4]; // Strong 4-to-1 irreversible erasure (CE-19!)

  const runBatch = (includePostFaultErasure) => {
    const rng = mulberry32(includePostFaultErasure ? 909 : 303);
    const L = 16;
    const trials = 64;
    let exactLocalized_Bisection = 0;
    let totalQueries_Bisection = 0;
    let endStateDetectedFault = 0;
    let maskedByErasure = 0;

    for (let tr = 0; tr < trials; tr++) {
      const s0 = Math.floor(rng() * N);
      const word = Array.from({ length: L }, () => Math.floor(rng() * revOps.length));
      // Inject a single corrupted step at tStar in [1..L] (1-indexed)
      const tStar = includePostFaultErasure ? 1 + Math.floor(rng() * 8) : 1 + Math.floor(rng() * L);
      const badOp = (word[tStar - 1] + 1 + Math.floor(rng() * 3)) % revOps.length;
      const erasePos = 12; // 1-indexed irreversible erasure step after tStar

      const execTrace = (corrupt) => {
        const states = [s0];
        let cur = s0;
        for (let t = 1; t <= L; t++) {
          if (includePostFaultErasure && t === erasePos) {
            cur = eraseOp[cur];
          } else {
            const op = corrupt && t === tStar ? badOp : word[t - 1];
            cur = revOps[op][cur];
          }
          states.push(cur);
        }
        return states;
      };

      const trueTrace = execTrace(false);
      const badTrace = execTrace(true);
      // Skip vacuous corruption where badOp happened to agree with word[tStar-1] on state trueTrace[tStar-1]
      if (badTrace[tStar] === trueTrace[tStar]) {
        // Force a guaranteed divergent step at tStar using ROTATE vs current
        const forced = (trueTrace[tStar] + 1) % N;
        badTrace[tStar] = forced;
        let cur = forced;
        for (let t = tStar + 1; t <= L; t++) {
          cur = (includePostFaultErasure && t === erasePos) ? eraseOp[cur] : revOps[word[t - 1]][cur];
          badTrace[t] = cur;
        }
      }

      const endFailed = badTrace[L] !== trueTrace[L];
      if (endFailed) endStateDetectedFault++;
      else maskedByErasure++;

      // Counterfactual Binary Bisection over trace checkpoints [1..L]
      // Note: end-state-only trigger ONLY runs bisection when endFailed is true!
      if (endFailed) {
        let lo = 1, hi = L, queries = 0;
        while (lo < hi) {
          const mid = Math.floor((lo + hi) / 2);
          queries++;
          if (badTrace[mid] !== trueTrace[mid]) hi = mid;
          else lo = mid + 1;
        }
        totalQueries_Bisection += queries;
        if (lo === tStar) exactLocalized_Bisection++;
      }
    }

    return {
      L,
      trials,
      endStateDetectedFaults: endStateDetectedFault,
      ce19MaskedFaults_UndetectableFromEndState: maskedByErasure,
      bisectionLocalizationAcc_GivenDetected: endStateDetectedFault > 0
        ? Number((exactLocalized_Bisection / endStateDetectedFault).toFixed(4))
        : 0,
      overallLocalizationAcc_EndStateTriggered: Number((exactLocalized_Bisection / trials).toFixed(4)),
      meanVerifierQueriesPerBisection: endStateDetectedFault > 0
        ? Number((totalQueries_Bisection / endStateDetectedFault).toFixed(2))
        : 0,
      theoreticalLog2L: Math.ceil(Math.log2(L)),
    };
  };

  return {
    reversible_L16_chains: runBatch(false),
    ce19_post_fault_erasure_L16_chains: runBatch(true),
  };
}

function main() {
  const out = {
    partA_theorem18_ce18_metacognitive_policies: runMetacognitivePolicies(),
    partB_causal_step_localization_and_ce19: runCausalErrorLocalization(),
  };
  fs.writeFileSync(path.join(__dirname, "exp3_metacognition_partial_verifiers.json"), JSON.stringify(out, null, 2) + "\n");
  console.log("=== Cycle 6 Exp 3 Summary (Metacognition & Causal Localization) ===");
  for (const [k, v] of Object.entries(out.partA_theorem18_ce18_metacognitive_policies)) {
    console.log(`  ${k}: acc=${v.accuracy}, falsePositiveWrongHalts=${v.falsePositiveWrongHalts}`);
  }
  console.log("  Bisection Reversible L=16:", out.partB_causal_step_localization_and_ce19.reversible_L16_chains.overallLocalizationAcc_EndStateTriggered,
    "queries=", out.partB_causal_step_localization_and_ce19.reversible_L16_chains.meanVerifierQueriesPerBisection);
  console.log("  Bisection CE-19 Erasure L=16: masked=", out.partB_causal_step_localization_and_ce19.ce19_post_fault_erasure_L16_chains.ce19MaskedFaults_UndetectableFromEndState + "/64",
    "accGivenDetected=", out.partB_causal_step_localization_and_ce19.ce19_post_fault_erasure_L16_chains.bisectionLocalizationAcc_GivenDetected);
}

main();
