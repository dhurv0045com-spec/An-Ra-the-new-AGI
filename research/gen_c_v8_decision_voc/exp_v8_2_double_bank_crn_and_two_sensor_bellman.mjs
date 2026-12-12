#!/usr/bin/env node
/**
 * HEXCORE Gen C-V8 — Experiment V8-2 (5 seeds):
 *   Part A: Double-Bank CRN Advantage Estimation (D21a) vs Single-Bank Optimism (CE-55)
 *           and Legacy Single-Class Stopping BCE (DEF-24).
 *   Part B: 2-Sensor Shared-Budget Sequential Inquiry (CE-56) — Neural Recurrent Bellman VoC
 *           & Exact Bellman DP (D21b) vs Myopic Linear Fee Head & Stale-Observation Control.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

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

function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
}

// =========================================================================
// PART A: Double-Bank CRN Advantage Estimation vs Single-Bank CE-55 & DEF-24
// =========================================================================

function runPartA(seeds) {
  const methods = [
    'legacy_single_class_bce',
    'indep_rng_single_bank',
    'crn_single_bank_max',
    'double_bank_crn_d21',
  ];
  const results = {};

  for (const method of methods) {
    const nullBiasList = [];
    const balGatePassList = [];
    const ctrlAccList = [];
    const ctrlRegretList = [];

    for (const seed of seeds) {
      const rng = mulberry32(seed * 131 + method.length * 17);
      // 1. Measure null-state optimism bias directly (true delta1 = delta2 = 0, noise in {-0.5, +0.5})
      const nNull = 400;
      const estNull = [];
      for (let i = 0; i < nNull; i++) {
        const b1 = [rng() < 0.5 ? -0.5 : 0.5, rng() < 0.5 ? -0.5 : 0.5];
        const b2 = [rng() < 0.5 ? -0.5 : 0.5, rng() < 0.5 ? -0.5 : 0.5];
        if (method === 'double_bank_crn_d21') {
          const jStar = b1[0] >= b1[1] ? 0 : 1;
          estNull.push(b2[jStar]);
        } else if (method === 'crn_single_bank_max') {
          estNull.push(Math.max(b1[0], b1[1]));
        } else if (method === 'indep_rng_single_bank') {
          // Independent baseline world variance adds +-1 noise on stop vs action
          const wStop = rng() < 0.5 ? -1.0 : 1.0;
          const w1 = rng() < 0.5 ? -1.0 : 1.0;
          const w2 = rng() < 0.5 ? -1.0 : 1.0;
          estNull.push(Math.max(w1 + b1[0] - wStop, w2 + b1[1] - wStop));
        } else {
          // legacy_single_class_bce ignores advantage entirely (hard-codes halt=1)
          estNull.push(0.0);
        }
      }
      nullBiasList.push(mean(estNull));

      // 2. Generate 320 training states spanning negative, neutral, and positive true advantage
      //    Feature x = [1, uncertainty u in [0, 1], fee c in [0.05, 0.65]]
      //    True advantage of best intervention: delta*(u, c) = 0.85*u - c (action 0 helps if u > c/0.85)
      const trainStates = [];
      let posCount = 0;
      let negCount = 0;
      for (let i = 0; i < 320; i++) {
        const u = rng();
        const c = 0.05 + 0.6 * rng();
        const trueD1 = 0.85 * u - c;
        const trueD2 = 0.45 * u - c; // weaker second intervention

        let label = null;
        if (method === 'legacy_single_class_bce') {
          // DEF-24: X9 reference-string residual trap -> 100% single-class label=1!
          label = 1;
        } else {
          // K=4 rollouts per bank
          const K = 4;
          let sum1 = [0, 0];
          let sum2 = [0, 0];
          for (let k = 0; k < K; k++) {
            const wBase = rng() < 0.5 ? -1.0 : 1.0;
            const n1 = rng() < 0.5 ? -0.45 : 0.45;
            const n2 = rng() < 0.5 ? -0.45 : 0.45;
            if (method === 'indep_rng_single_bank') {
              const wAlt1 = rng() < 0.5 ? -1.0 : 1.0;
              const wAlt2 = rng() < 0.5 ? -1.0 : 1.0;
              sum1[0] += wAlt1 + trueD1 + n1 - wBase;
              sum1[1] += wAlt2 + trueD2 + n2 - wBase;
            } else {
              // CRN cancels wBase identically!
              sum1[0] += trueD1 + n1;
              sum1[1] += trueD2 + n2;
            }
            const m1 = rng() < 0.5 ? -0.45 : 0.45;
            const m2 = rng() < 0.5 ? -0.45 : 0.45;
            sum2[0] += trueD1 + m1;
            sum2[1] += trueD2 + m2;
          }
          const avg1 = [sum1[0] / K, sum1[1] / K];
          const avg2 = [sum2[0] / K, sum2[1] / K];
          const jStar = avg1[0] >= avg1[1] ? 0 : 1;
          const estAdv = method === 'double_bank_crn_d21' ? avg2[jStar] : avg1[jStar];
          // Margin mask on double_bank_crn_d21
          if (method === 'double_bank_crn_d21') {
            if (estAdv > 0.04) label = 1;
            else if (estAdv < -0.04) label = 0;
            else label = null;
          } else {
            label = estAdv > 0 ? 1 : 0;
          }
        }
        if (label !== null) {
          if (label === 1) posCount++;
          else negCount++;
          trainStates.push({ x: [1.0, u, c], y: label });
        }
      }

      const minorityFrac =
        trainStates.length > 0 ? Math.min(posCount, negCount) / trainStates.length : 0;
      const balanceGatePassed = posCount > 0 && negCount > 0 && minorityFrac >= 0.05;
      balGatePassList.push(balanceGatePassed ? 1 : 0);

      // Train logistic stopping/intervention head w^T x
      const w = [0.0, 0.0, 0.0];
      for (let ep = 0; ep < 180; ep++) {
        const g = [0.0, 0.0, 0.0];
        for (const s of trainStates) {
          const z = w[0] * s.x[0] + w[1] * s.x[1] + w[2] * s.x[2];
          const p = sigmoid(z);
          const err = p - s.y;
          for (let j = 0; j < 3; j++) g[j] += err * s.x[j] / trainStates.length;
        }
        for (let j = 0; j < 3; j++) w[j] -= 1.2 * g[j];
      }

      // Evaluate on 400 held-out states
      let hits = 0;
      let regSum = 0;
      for (let i = 0; i < 400; i++) {
        const u = rng();
        const c = 0.05 + 0.6 * rng();
        const trueAdv = 0.85 * u - c;
        const optAct = trueAdv > 0 ? 1 : 0;
        const predAct = sigmoid(w[0] + w[1] * u + w[2] * c) >= 0.5 ? 1 : 0;
        if (predAct === optAct) hits++;
        const earned = predAct === 1 ? trueAdv : 0.0;
        const best = Math.max(0.0, trueAdv);
        regSum += best - earned;
      }
      ctrlAccList.push(hits / 400);
      ctrlRegretList.push((regSum / 400) * 100);
    }

    results[method] = {
      null_optimism_bias: +mean(nullBiasList).toFixed(4),
      two_class_balance_gate_pass_rate: +mean(balGatePassList).toFixed(4),
      heldout_controller_acc: +mean(ctrlAccList).toFixed(4),
      heldout_regret_cents: +mean(ctrlRegretList).toFixed(2),
    };
  }
  return results;
}

// =========================================================================
// PART B: 2-Sensor Shared-Budget Sequential Inquiry (CE-56)
// =========================================================================

const SENSORS = [
  { name: 'S1', q: 0.8, c: 0.04 },
  { name: 'S2', q: 0.95, c: 0.33 },
];

function stopVal(p) {
  return Math.max(2 * p - 1, 1 - 2 * p, 0.0);
}

function bayesBranches(p, q) {
  const pA = p * q + (1 - p) * (1 - q);
  const pB = 1 - pA;
  return [
    { prob: pA, post: (p * q) / Math.max(1e-12, pA) },
    { prob: pB, post: (p * (1 - q)) / Math.max(1e-12, pB) },
  ];
}

function solveBellmanExact(p, budget, usedMask = 0, maxDepth = 2) {
  let bestAct = 0; // 0=STOP, 1=S1, 2=S2
  let bestVal = stopVal(p);
  if (maxDepth <= 0) return { act: bestAct, val: bestVal };
  for (let i = 0; i < 2; i++) {
    if ((usedMask >> i) & 1) continue;
    if (SENSORS[i].c > budget + 1e-12) continue;
    let ev = -SENSORS[i].c;
    for (const br of bayesBranches(p, SENSORS[i].q)) {
      const sub = solveBellmanExact(br.post, budget - SENSORS[i].c, usedMask | (1 << i), maxDepth - 1);
      ev += br.prob * sub.val;
    }
    if (ev > bestVal + 1e-12) {
      bestVal = ev;
      bestAct = i + 1;
    }
  }
  return { act: bestAct, val: bestVal };
}

class NeuralBellmanValueNet {
  constructor(seed) {
    const rng = mulberry32(seed);
    this.inDim = 7; // [p, 1-p, |2p-1|, budget, canS1, canS2, canBoth]
    this.hid = 24;
    this.W1 = Array.from({ length: this.hid }, () =>
      Array.from({ length: this.inDim }, () => (rng() - 0.5) * 0.6)
    );
    this.b1 = new Float64Array(this.hid);
    this.W2 = new Float64Array(this.hid);
    this.b2 = 0.0;
  }

  features(p, budget, usedMask) {
    const can1 = ((usedMask & 1) === 0 && budget >= SENSORS[0].c - 1e-12) ? 1 : 0;
    const can2 = ((usedMask & 2) === 0 && budget >= SENSORS[1].c - 1e-12) ? 1 : 0;
    const canBoth = (usedMask === 0 && budget >= SENSORS[0].c + SENSORS[1].c - 1e-12) ? 1 : 0;
    return [p, 1 - p, Math.abs(2 * p - 1), budget, can1, can2, canBoth];
  }

  predictV(p, budget, usedMask) {
    const x = this.features(p, budget, usedMask);
    const h = new Float64Array(this.hid);
    let out = this.b2;
    for (let i = 0; i < this.hid; i++) {
      let acc = this.b1[i];
      for (let j = 0; j < this.inDim; j++) acc += this.W1[i][j] * x[j];
      h[i] = Math.tanh(acc);
      out += this.W2[i] * h[i];
    }
    return { val: out, h, x };
  }

  // 1-step Bellman lookahead using learned continuation value V_theta(post, budget - c_i, used | (1<<i))
  chooseAction(p, budget, usedMask) {
    let bestAct = 0;
    let bestQ = stopVal(p);
    for (let i = 0; i < 2; i++) {
      if ((usedMask >> i) & 1) continue;
      if (SENSORS[i].c > budget + 1e-12) continue;
      let ev = -SENSORS[i].c;
      for (const br of bayesBranches(p, SENSORS[i].q)) {
        const nextB = budget - SENSORS[i].c;
        const nextM = usedMask | (1 << i);
        const contV = Math.max(stopVal(br.post), this.predictV(br.post, nextB, nextM).val);
        ev += br.prob * contV;
      }
      if (ev > bestQ + 1e-12) {
        bestQ = ev;
        bestAct = i + 1;
      }
    }
    return { act: bestAct, qVal: bestQ };
  }

  tdStep(samples, lr) {
    const gW1 = Array.from({ length: this.hid }, () => new Float64Array(this.inDim));
    const gb1 = new Float64Array(this.hid);
    const gW2 = new Float64Array(this.hid);
    let gb2 = 0.0;
    const invN = 1 / samples.length;
    for (const s of samples) {
      const target = this.chooseAction(s.p, s.budget, s.usedMask).qVal;
      const { val, h, x } = this.predictV(s.p, s.budget, s.usedMask);
      const err = (val - target) * invN;
      gb2 += err;
      for (let i = 0; i < this.hid; i++) {
        gW2[i] += err * h[i];
        const dh = err * this.W2[i] * (1 - h[i] * h[i]);
        gb1[i] += dh;
        for (let j = 0; j < this.inDim; j++) gW1[i][j] += dh * x[j];
      }
    }
    this.b2 -= lr * gb2;
    for (let i = 0; i < this.hid; i++) {
      this.W2[i] -= lr * gW2[i];
      this.b1[i] -= lr * gb1[i];
      for (let j = 0; j < this.inDim; j++) this.W1[i][j] -= lr * gW1[i][j];
    }
  }
}

function evalPolicyExactEV(policyFn, p, budget, usedMask = 0, ignoreObs = false) {
  const act = policyFn(p, budget, usedMask);
  if (act === 0) return stopVal(p);
  const idx = act - 1;
  if (((usedMask >> idx) & 1) || SENSORS[idx].c > budget + 1e-12) return stopVal(p);
  let ev = -SENSORS[idx].c;
  for (const br of bayesBranches(p, SENSORS[idx].q)) {
    const observedP = ignoreObs ? p : br.post;
    // If policy ignores sensor observation, next decision uses stale p, while true payoff uses br.post!
    const nextAct = policyFn(observedP, budget - SENSORS[idx].c, usedMask | (1 << idx));
    if (nextAct === 0) {
      // Action chosen from stale belief -> optimal answer for stale belief evaluated on true br.post
      const chooseA = observedP >= 0.5;
      ev += br.prob * (chooseA ? 2 * br.post - 1 : 1 - 2 * br.post);
    } else {
      const idx2 = nextAct - 1;
      if (((usedMask | (1 << idx)) >> idx2) & 1 || SENSORS[idx2].c > budget - SENSORS[idx].c + 1e-12) {
        ev += br.prob * stopVal(br.post);
      } else {
        let ev2 = -SENSORS[idx2].c;
        for (const br2 of bayesBranches(br.post, SENSORS[idx2].q)) {
          const chooseA2 = (ignoreObs ? p : br2.post) >= 0.5;
          ev2 += br2.prob * (chooseA2 ? 2 * br2.post - 1 : 1 - 2 * br2.post);
        }
        ev += br.prob * ev2;
      }
    }
  }
  return ev;
}

function runPartB(seeds) {
  // Held-out evaluation grid centered around the CE-56 reversal zone (p in [0.25..0.75], B in [0.04..0.45])
  const evalStates = [];
  const evalPriors = [0.32, 0.38, 0.44, 0.56, 0.6, 0.64, 0.68];
  const evalBudgets = [0.05, 0.34, 0.37, 0.4, 0.45];
  for (const p of evalPriors) for (const b of evalBudgets) evalStates.push({ p, b });
  // Specific CE-56 reversal zone states (B >= 0.37, p in {0.38, 0.44, 0.56, 0.60, 0.64})
  const reversalStates = evalStates.filter(
    (s) => s.b >= 0.37 && Math.abs(s.p - 0.5) >= 0.05 && Math.abs(s.p - 0.5) <= 0.15
  );

  const exactVals = evalStates.map((s) => solveBellmanExact(s.p, s.b, 0, 2).val);
  const exactRevVals = reversalStates.map((s) => solveBellmanExact(s.p, s.b, 0, 2).val);

  const evalNamed = (policyFn, ignoreObs = false) => {
    const vals = evalStates.map((s) => evalPolicyExactEV(policyFn, s.p, s.b, 0, ignoreObs));
    const revVals = reversalStates.map((s) => evalPolicyExactEV(policyFn, s.p, s.b, 0, ignoreObs));
    const regAll = mean(vals.map((v, i) => (exactVals[i] - v) * 100));
    const regRev = mean(revVals.map((v, i) => (exactRevVals[i] - v) * 100));
    const firstActHits = mean(
      reversalStates.map((s) =>
        policyFn(s.p, s.b, 0) === solveBellmanExact(s.p, s.b, 0, 2).act ? 1 : 0
      )
    );
    return {
      mean_ev_cents: +(mean(vals) * 100).toFixed(2),
      mean_regret_cents: +regAll.toFixed(2),
      reversal_zone_regret_cents: +regRev.toFixed(2),
      reversal_first_action_acc: +firstActHits.toFixed(4),
    };
  };

  const policies = {
    one_shot_no_query: evalNamed(() => 0),
    myopic_linear_fee_head: evalNamed((p, b, m) => solveBellmanExact(p, b, m, 1).act),
    stale_obs_control: evalNamed((p, b, m) => solveBellmanExact(p, b, m, 2).act, true),
    exact_bellman_dp_d21: evalNamed((p, b, m) => solveBellmanExact(p, b, m, 2).act),
  };

  // Train neural_recurrent_bellman_voc across 5 seeds via Bellman TD backups on random (p, B, mask)
  const nnAll = [];
  for (const seed of seeds) {
    const rng = mulberry32(seed * 701);
    const net = new NeuralBellmanValueNet(seed);
    const trainSamples = [];
    for (let i = 0; i < 240; i++) {
      const p = 0.05 + 0.9 * rng();
      const budget = 0.55 * rng();
      const usedMask = Math.floor(rng() * 4);
      trainSamples.push({ p, budget, usedMask });
    }
    for (let ep = 0; ep < 220; ep++) {
      const lr = 0.09 * (0.3 + 0.7 * (1 - ep / 220));
      for (let off = 0; off < trainSamples.length; off += 24) {
        net.tdStep(trainSamples.slice(off, off + 24), lr);
      }
    }
    nnAll.push(evalNamed((p, b, m) => net.chooseAction(p, b, m).act));
  }
  policies.neural_recurrent_bellman_voc = {
    mean_ev_cents: +mean(nnAll.map((r) => r.mean_ev_cents)).toFixed(2),
    mean_regret_cents: +mean(nnAll.map((r) => r.mean_regret_cents)).toFixed(2),
    reversal_zone_regret_cents: +mean(nnAll.map((r) => r.reversal_zone_regret_cents)).toFixed(2),
    reversal_first_action_acc: +mean(nnAll.map((r) => r.reversal_first_action_acc)).toFixed(4),
  };

  return policies;
}

const SEEDS = [41, 73, 109, 151, 197];
const partA = runPartA(SEEDS);
const partB = runPartB(SEEDS);

const out = {
  experiment: 'exp_v8_2_double_bank_crn_and_two_sensor_bellman',
  seeds: SEEDS,
  part_a_crn_advantage: partA,
  part_b_two_sensor_bellman: partB,
};

const outPath = path.join(__dirname, 'exp_v8_2_double_bank_crn_and_two_sensor_bellman.json');
fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n', 'utf8');

console.log('=== EXP V8-2 PART A: DOUBLE-BANK CRN vs SINGLE-BANK CE-55 & DEF-24 (5 SEEDS) ===');
for (const [k, v] of Object.entries(partA)) {
  console.log(
    `${k.padEnd(26)} | nullBias=${v.null_optimism_bias.toFixed(4)} | balGate=${v.two_class_balance_gate_pass_rate.toFixed(2)} | acc=${v.heldout_controller_acc.toFixed(3)} | reg(c)=${v.heldout_regret_cents.toFixed(2)}`
  );
}
console.log('=== EXP V8-2 PART B: 2-SENSOR SHARED-BUDGET BELLMAN VoC vs MYOPIC LINEAR (CE-56) ===');
for (const [k, v] of Object.entries(partB)) {
  console.log(
    `${k.padEnd(30)} | EV(c)=${v.mean_ev_cents.toFixed(2).padStart(5)} | reg(c)=${v.mean_regret_cents.toFixed(2).padStart(5)} | revReg(c)=${v.reversal_zone_regret_cents.toFixed(2).padStart(5)} | rev1stAcc=${v.reversal_first_action_acc.toFixed(3)}`
  );
}
console.log(`Saved -> ${outPath}`);
