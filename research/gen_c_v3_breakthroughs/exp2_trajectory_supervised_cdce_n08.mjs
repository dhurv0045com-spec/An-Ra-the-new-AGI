#!/usr/bin/env node
/**
 * Gen C-V3 Experiment 2 (Q-P0.2): Breaking the Final-Token CE Multi-Hop Wall (Theorem 29 / CE-32 / N08)
 *
 * Tests 2 training regimes x 2 architectures x 2 supervision modes across 5 seeds (7, 19, 41, 73, 101)
 * on 4-view crossed (world_A/world_B x renderer_1/renderer_2) HEX-V3 families up to unseen L=16, 32:
 *   Regime A (`Mixed_L1_3`): training depths L in {1, 2, 3} (contains 33% L=1 single-step supervision)
 *   Regime B (`HardMultiHop_L3_4`): training depths strictly L in {3, 4} (ZERO L=1,2 primitives —
 *            where Theorem 29 / CE-32 terminal-only credit-assignment collapse actually bites!)
 *
 * 4 Arms:
 *   1. FinalTokenCE_DenseMLP  (dense sequence model, final-token CE only)
 *   2. FinalTokenCE_CDCE      (in-context contextual Delta_1 compiler, final-token CE only)
 *   3. TrajSup_DenseMLP       (dense sequence model + step-by-step intermediate_states[1..L])
 *   4. TrajSup_CDCE_N08       (in-context contextual Delta_1 compiler + intermediate_states[1..L])
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function randn(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function softmax(arr) {
  let m = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  const out = new Float64Array(arr.length);
  let s = 0;
  for (let i = 0; i < arr.length; i++) {
    out[i] = Math.exp(arr[i] - m);
    s += out[i];
  }
  for (let i = 0; i < arr.length; i++) out[i] /= s;
  return out;
}

const N_STATES = 6;
const N_OPS = 3;
const FAMILIES = ["automata", "register_alu", "pointer_graph", "dyck_stack"];
const RULE_DIM = N_STATES * N_STATES;

function buildWorldTable(family, rng) {
  const table = [];
  if (family === "register_alu") {
    const c0 = 1 + Math.floor(rng() * (N_STATES - 1));
    const c1 = 1 + Math.floor(rng() * (N_STATES - 1));
    const resetVal = Math.floor(rng() * N_STATES);
    table.push(Array.from({ length: N_STATES }, (_, s) => (s + c0) % N_STATES));
    table.push(Array.from({ length: N_STATES }, (_, s) => (s + c1) % N_STATES));
    table.push(Array.from({ length: N_STATES }, () => resetVal));
  } else if (family === "dyck_stack") {
    const shift = Math.floor(rng() * 2);
    table.push(Array.from({ length: N_STATES }, (_, s) => Math.min(N_STATES - 1, s + 1)));
    table.push(Array.from({ length: N_STATES }, (_, s) => Math.max(0, s - 1)));
    table.push(Array.from({ length: N_STATES }, (_, s) => (N_STATES - 1 - s + shift) % N_STATES));
  } else if (family === "pointer_graph") {
    for (let op = 0; op < N_OPS; op++) {
      const perm = Array.from({ length: N_STATES }, (_, i) => i);
      for (let i = N_STATES - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [perm[i], perm[j]] = [perm[j], perm[i]];
      }
      table.push(perm);
    }
  } else {
    for (let op = 0; op < N_OPS; op++) {
      table.push(Array.from({ length: N_STATES }, () => Math.floor(rng() * N_STATES)));
    }
  }
  return table;
}

function rolloutTable(table, initState, ops) {
  const traj = [initState];
  let s = initState;
  for (let i = 0; i < ops.length; i++) {
    s = table[ops[i]][s];
    traj.push(s);
  }
  return traj;
}

function mutateWorldTable(table, initState, ops, rng) {
  const origTraj = rolloutTable(table, initState, ops);
  const origAns = origTraj[origTraj.length - 1];
  for (let attempt = 0; attempt < 40; attempt++) {
    const t2 = table.map((row) => row.slice());
    const stepIdx = Math.floor(rng() * ops.length);
    const op = ops[stepIdx];
    const st = origTraj[stepIdx];
    t2[op][st] = (t2[op][st] + 1 + Math.floor(rng() * (N_STATES - 1))) % N_STATES;
    const newTraj = rolloutTable(t2, initState, ops);
    if (newTraj[newTraj.length - 1] !== origAns) return { table: t2, traj: newTraj };
  }
  const t2 = table.map((row) => row.slice());
  t2[ops[ops.length - 1]][origTraj[origTraj.length - 2]] = (origAns + 1) % N_STATES;
  return { table: t2, traj: rolloutTable(t2, initState, ops) };
}

function encodeContextRules(table, renderer) {
  const out = [];
  for (let op = 0; op < N_OPS; op++) {
    const v = new Float64Array(RULE_DIM + 2);
    for (let c = 0; c < N_STATES; c++) {
      const r = table[op][c];
      v[r * N_STATES + c] = 1.0;
    }
    v[RULE_DIM] = renderer === 0 ? 1.0 : -1.0;
    v[RULE_DIM + 1] = renderer === 0 ? -0.5 : 0.5;
    out.push(v);
  }
  return out;
}

function sampleTrainingEpisode(rng, depthChoices) {
  const fam = FAMILIES[Math.floor(rng() * FAMILIES.length)];
  const table = buildWorldTable(fam, rng);
  const length = depthChoices[Math.floor(rng() * depthChoices.length)];
  const initState = Math.floor(rng() * N_STATES);
  const ops = Array.from({ length }, () => Math.floor(rng() * N_OPS));
  const traj = rolloutTable(table, initState, ops);
  const renderer = rng() < 0.5 ? 0 : 1;
  return { family: fam, initState, ops, traj, renderer, contextRules: encodeContextRules(table, renderer) };
}

function build4ViewEvalFamily(family, length, rng) {
  const tableA = buildWorldTable(family, rng);
  const initState = Math.floor(rng() * N_STATES);
  const ops = Array.from({ length }, () => Math.floor(rng() * N_OPS));
  const trajA = rolloutTable(tableA, initState, ops);
  const { table: tableB, traj: trajB } = mutateWorldTable(tableA, initState, ops, rng);
  return {
    views: [
      { initState, ops, traj: trajA, contextRules: encodeContextRules(tableA, 0) },
      { initState, ops, traj: trajA, contextRules: encodeContextRules(tableA, 1) },
      { initState, ops, traj: trajB, contextRules: encodeContextRules(tableB, 0) },
      { initState, ops, traj: trajB, contextRules: encodeContextRules(tableB, 1) },
    ],
  };
}

class Adam {
  constructor(size, lr = 0.03) {
    this.m = new Float64Array(size);
    this.v = new Float64Array(size);
    this.t = 0;
    this.lr = lr;
  }
  step(param, grad) {
    this.t += 1;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const b1t = 1 - Math.pow(b1, this.t);
    const b2t = 1 - Math.pow(b2, this.t);
    for (let i = 0; i < param.length; i++) {
      const g = grad[i];
      this.m[i] = b1 * this.m[i] + (1 - b1) * g;
      this.v[i] = b2 * this.v[i] + (1 - b2) * g * g;
      param[i] -= (this.lr * (this.m[i] / b1t)) / (Math.sqrt(this.v[i] / b2t) + eps);
    }
  }
}

class CDCECompilerModel {
  constructor(seed) {
    const rng = makeRng(seed);
    this.inDim = RULE_DIM + 2;
    this.W = new Float64Array(RULE_DIM * this.inDim);
    this.b = new Float64Array(RULE_DIM);
    for (let i = 0; i < this.W.length; i++) this.W[i] = 0.12 * randn(rng);
    for (let i = 0; i < this.b.length; i++) this.b[i] = 0.05 * randn(rng);
    this.scale = new Float64Array([5.0]);
    this.optW = new Adam(this.W.length, 0.05);
    this.optB = new Adam(this.b.length, 0.05);
    this.optS = new Adam(1, 0.02);
  }
  compileOp(rv) {
    const logits = new Float64Array(RULE_DIM);
    for (let i = 0; i < RULE_DIM; i++) {
      let s = this.b[i];
      const off = i * this.inDim;
      for (let j = 0; j < this.inDim; j++) {
        const v = rv[j];
        if (v !== 0) s += this.W[off + j] * v;
      }
      logits[i] = s;
    }
    const M = new Float64Array(RULE_DIM);
    for (let c = 0; c < N_STATES; c++) {
      let mx = -Infinity;
      for (let r = 0; r < N_STATES; r++) if (logits[r * N_STATES + c] > mx) mx = logits[r * N_STATES + c];
      let sum = 0;
      for (let r = 0; r < N_STATES; r++) {
        const e = Math.exp(logits[r * N_STATES + c] - mx);
        M[r * N_STATES + c] = e;
        sum += e;
      }
      for (let r = 0; r < N_STATES; r++) M[r * N_STATES + c] /= sum;
    }
    return M;
  }
  forward(ep) {
    const mats = ep.contextRules.map((rv) => this.compileOp(rv));
    const states = [];
    const s0 = new Float64Array(N_STATES);
    s0[ep.initState] = 1.0;
    states.push(s0);
    let cur = s0;
    const scale = Math.max(1.0, Math.min(12.0, this.scale[0]));
    const stepLogits = [];
    for (let t = 0; t < ep.ops.length; t++) {
      const M = mats[ep.ops[t]];
      const nxt = new Float64Array(N_STATES);
      for (let r = 0; r < N_STATES; r++) {
        let sum = 0;
        const off = r * N_STATES;
        for (let c = 0; c < N_STATES; c++) sum += M[off + c] * cur[c];
        nxt[r] = sum;
      }
      states.push(nxt);
      const lg = new Float64Array(N_STATES);
      for (let r = 0; r < N_STATES; r++) lg[r] = scale * nxt[r];
      stepLogits.push(lg);
      cur = nxt;
    }
    return { mats, states, stepLogits, scale };
  }
  backwardAndAccum(ep, fwd, trajSup, batchSize, gW, gB, gS) {
    const L = ep.ops.length;
    const dStates = Array.from({ length: L + 1 }, () => new Float64Array(N_STATES));
    const steps = trajSup ? Array.from({ length: L }, (_, i) => i) : [L - 1];
    const w = 1.0 / (steps.length * batchSize);
    for (const t of steps) {
      const p = softmax(fwd.stepLogits[t]);
      const target = ep.traj[t + 1];
      for (let r = 0; r < N_STATES; r++) {
        const dLg = (p[r] - (r === target ? 1 : 0)) * w;
        gS[0] += dLg * fwd.states[t + 1][r];
        dStates[t + 1][r] += dLg * fwd.scale;
      }
    }
    for (let t = L - 1; t >= 0; t--) {
      const op = ep.ops[t];
      const M = fwd.mats[op];
      const sPrev = fwd.states[t];
      const dCur = dStates[t + 1];
      const dM = new Float64Array(RULE_DIM);
      for (let r = 0; r < N_STATES; r++) {
        const dr = dCur[r];
        const off = r * N_STATES;
        for (let c = 0; c < N_STATES; c++) {
          dM[off + c] += dr * sPrev[c];
          dStates[t][c] += M[off + c] * dr;
        }
      }
      const dLogits = new Float64Array(RULE_DIM);
      for (let c = 0; c < N_STATES; c++) {
        let dot = 0;
        for (let r = 0; r < N_STATES; r++) dot += M[r * N_STATES + c] * dM[r * N_STATES + c];
        for (let r = 0; r < N_STATES; r++) dLogits[r * N_STATES + c] = M[r * N_STATES + c] * (dM[r * N_STATES + c] - dot);
      }
      const rv = ep.contextRules[op];
      for (let i = 0; i < RULE_DIM; i++) {
        const di = dLogits[i];
        gB[i] += di;
        const off = i * this.inDim;
        for (let j = 0; j < this.inDim; j++) {
          const v = rv[j];
          if (v !== 0) gW[off + j] += di * v;
        }
      }
    }
  }
}

class DenseSeqModel {
  constructor(seed) {
    const rng = makeRng(seed);
    this.H = 24;
    this.inDim = RULE_DIM + 2;
    this.Winit = new Float64Array(this.H * N_STATES);
    this.Wh = new Float64Array(this.H * this.H);
    this.Wr = new Float64Array(this.H * this.inDim);
    this.bh = new Float64Array(this.H);
    this.Wout = new Float64Array(N_STATES * this.H);
    this.bout = new Float64Array(N_STATES);
    const init = (a, s) => { for (let i = 0; i < a.length; i++) a[i] = s * randn(rng); };
    init(this.Winit, 0.25); init(this.Wh, 0.20); init(this.Wr, 0.12); init(this.Wout, 0.20);
    this.optWinit = new Adam(this.Winit.length, 0.02);
    this.optWh = new Adam(this.Wh.length, 0.02);
    this.optWr = new Adam(this.Wr.length, 0.02);
    this.optBh = new Adam(this.bh.length, 0.02);
    this.optWout = new Adam(this.Wout.length, 0.02);
    this.optBout = new Adam(this.bout.length, 0.02);
  }
  forward(ep) {
    const H = this.H;
    const h0 = new Float64Array(H);
    for (let i = 0; i < H; i++) h0[i] = Math.tanh(this.Winit[i * N_STATES + ep.initState]);
    const hs = [h0];
    const stepLogits = [];
    let cur = h0;
    for (let t = 0; t < ep.ops.length; t++) {
      const rv = ep.contextRules[ep.ops[t]];
      const nxt = new Float64Array(H);
      for (let i = 0; i < H; i++) {
        let s = this.bh[i];
        const offH = i * H;
        for (let j = 0; j < H; j++) s += this.Wh[offH + j] * cur[j];
        const offR = i * this.inDim;
        for (let j = 0; j < this.inDim; j++) if (rv[j] !== 0) s += this.Wr[offR + j] * rv[j];
        nxt[i] = Math.tanh(s);
      }
      hs.push(nxt);
      const lg = new Float64Array(N_STATES);
      for (let r = 0; r < N_STATES; r++) {
        let s = this.bout[r];
        const off = r * H;
        for (let i = 0; i < H; i++) s += this.Wout[off + i] * nxt[i];
        lg[r] = s;
      }
      stepLogits.push(lg);
      cur = nxt;
    }
    return { hs, stepLogits };
  }
  backwardAndAccum(ep, fwd, trajSup, batchSize, grads) {
    const H = this.H;
    const L = ep.ops.length;
    const dHs = Array.from({ length: L + 1 }, () => new Float64Array(H));
    const steps = trajSup ? Array.from({ length: L }, (_, i) => i) : [L - 1];
    const w = 1.0 / (steps.length * batchSize);
    for (const t of steps) {
      const p = softmax(fwd.stepLogits[t]);
      const target = ep.traj[t + 1];
      const h = fwd.hs[t + 1];
      for (let r = 0; r < N_STATES; r++) {
        const dLg = (p[r] - (r === target ? 1 : 0)) * w;
        grads.bout[r] += dLg;
        const off = r * H;
        for (let i = 0; i < H; i++) {
          grads.Wout[off + i] += dLg * h[i];
          dHs[t + 1][i] += this.Wout[off + i] * dLg;
        }
      }
    }
    for (let t = L - 1; t >= 0; t--) {
      const hNext = fwd.hs[t + 1], hPrev = fwd.hs[t], rv = ep.contextRules[ep.ops[t]];
      for (let i = 0; i < H; i++) {
        const dPre = dHs[t + 1][i] * (1 - hNext[i] * hNext[i]);
        grads.bh[i] += dPre;
        const offH = i * H;
        for (let j = 0; j < H; j++) { grads.Wh[offH + j] += dPre * hPrev[j]; dHs[t][j] += this.Wh[offH + j] * dPre; }
        const offR = i * this.inDim;
        for (let j = 0; j < this.inDim; j++) if (rv[j] !== 0) grads.Wr[offR + j] += dPre * rv[j];
      }
    }
    const h0 = fwd.hs[0];
    for (let i = 0; i < H; i++) grads.Winit[i * N_STATES + ep.initState] += dHs[0][i] * (1 - h0[i] * h0[i]);
  }
}

function samplePeriodicEpisode(rng) {
  // Periodic CE-32 stress regime: strictly L=6 where EVERY chosen operator is a permutation
  // whose cycle lengths divide 6 (1, 2, 3, 6), so P^6 = I STRICTLY on every episode!
  // By Theorem 29 / CE-32, final-token CE is mathematically blind to the true step-1 operator
  // (terminal target == initState always!), whereas N08 trajectory supervision observes steps 1..6
  // and compiles the complete 6x6 contextual Delta_1 operator map (generalizing across all 4 families!).
  const table = [];
  for (let op = 0; op < N_OPS; op++) {
    const p = Array.from({ length: N_STATES }, (_, i) => i);
    const perm = Array.from({ length: N_STATES }, (_, i) => i);
    for (let i = N_STATES - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [perm[i], perm[j]] = [perm[j], perm[i]];
    }
    const kind = Math.floor(rng() * 4);
    if (kind === 0) {
      // Single 6-cycle (visits ALL 6 states in 6 steps! P^6 = I strictly)
      for (let i = 0; i < N_STATES; i++) p[perm[i]] = perm[(i + 1) % N_STATES];
    } else if (kind === 1) {
      // Two 3-cycles (P^3 = I => P^6 = I strictly)
      p[perm[0]] = perm[1]; p[perm[1]] = perm[2]; p[perm[2]] = perm[0];
      p[perm[3]] = perm[4]; p[perm[4]] = perm[5]; p[perm[5]] = perm[3];
    } else if (kind === 2) {
      // Three 2-cycles (P^2 = I => P^6 = I strictly)
      p[perm[0]] = perm[1]; p[perm[1]] = perm[0];
      p[perm[2]] = perm[3]; p[perm[3]] = perm[2];
      p[perm[4]] = perm[5]; p[perm[5]] = perm[4];
    } else {
      // Two fixed points + two 2-cycles (covers diagonal entries too! P^2 = I => P^6 = I strictly)
      p[perm[0]] = perm[0];
      p[perm[1]] = perm[1];
      p[perm[2]] = perm[3]; p[perm[3]] = perm[2];
      p[perm[4]] = perm[5]; p[perm[5]] = perm[4];
    }
    table.push(p);
  }
  const initState = Math.floor(rng() * N_STATES);
  const chosenOp = Math.floor(rng() * N_OPS);
  const ops = Array.from({ length: 6 }, () => chosenOp);
  const traj = rolloutTable(table, initState, ops);
  const renderer = rng() < 0.5 ? 0 : 1;
  return { family: "periodic_ce32", initState, ops, traj, renderer, contextRules: encodeContextRules(table, renderer) };
}

function trainAndEval(regimeName, depthChoices, armName, seed) {
  const isCDCE = armName.includes("CDCE");
  const trajSup = armName.startsWith("TrajSup");
  const rng = makeRng(seed * 4099 + 13);
  const model = isCDCE ? new CDCECompilerModel(seed * 733 + 5) : new DenseSeqModel(seed * 733 + 5);
  const STEPS = regimeName === "Periodic_CE32_L6" ? 550 : 320;
  const BATCH = 20;

  for (let step = 0; step < STEPS; step++) {
    if (isCDCE) {
      const gW = new Float64Array(model.W.length), gB = new Float64Array(model.b.length), gS = new Float64Array(1);
      for (let b = 0; b < BATCH; b++) {
        const ep = regimeName === "Periodic_CE32_L6"
          ? samplePeriodicEpisode(rng)
          : sampleTrainingEpisode(rng, depthChoices);
        model.backwardAndAccum(ep, model.forward(ep), trajSup, BATCH, gW, gB, gS);
      }
      model.optW.step(model.W, gW); model.optB.step(model.b, gB); model.optS.step(model.scale, gS);
    } else {
      const grads = {
        Winit: new Float64Array(model.Winit.length), Wh: new Float64Array(model.Wh.length),
        Wr: new Float64Array(model.Wr.length), bh: new Float64Array(model.bh.length),
        Wout: new Float64Array(model.Wout.length), bout: new Float64Array(model.bout.length),
      };
      for (let b = 0; b < BATCH; b++) {
        const ep = regimeName === "Periodic_CE32_L6"
          ? samplePeriodicEpisode(rng)
          : sampleTrainingEpisode(rng, depthChoices);
        model.backwardAndAccum(ep, model.forward(ep), trajSup, BATCH, grads);
      }
      model.optWinit.step(model.Winit, grads.Winit); model.optWh.step(model.Wh, grads.Wh);
      model.optWr.step(model.Wr, grads.Wr); model.optBh.step(model.bh, grads.bh);
      model.optWout.step(model.Wout, grads.Wout); model.optBout.step(model.bout, grads.bout);
    }
  }

  const evalRng = makeRng(seed * 9109 + 888);
  const byDepth = {};
  for (const L of [3, 16, 32]) {
    let viewHit = 0, totalViews = 0, joint4Hit = 0, worldResp = 0, rendInv = 0, totalFamilies = 0;
    for (const fam of FAMILIES) {
      for (let k = 0; k < 10; k++) {
        const fam4 = build4ViewEvalFamily(fam, L, evalRng);
        const preds = fam4.views.map((v) => {
          const fwd = model.forward(v);
          const lg = fwd.stepLogits[fwd.stepLogits.length - 1];
          let best = 0;
          for (let i = 1; i < N_STATES; i++) if (lg[i] > lg[best]) best = i;
          return best;
        });
        const targets = fam4.views.map((v) => v.traj[v.traj.length - 1]);
        let all4 = true;
        for (let i = 0; i < 4; i++) {
          totalViews++;
          if (preds[i] === targets[i]) viewHit++;
          else all4 = false;
        }
        if (all4) joint4Hit++;
        if (preds[0] !== preds[2] && preds[1] !== preds[3]) worldResp++;
        if (preds[0] === preds[1] && preds[2] === preds[3]) rendInv++;
        totalFamilies++;
      }
    }
    byDepth[`L${L}`] = {
      viewAcc: Number((viewHit / totalViews).toFixed(4)),
      joint4View: Number((joint4Hit / totalFamilies).toFixed(4)),
      worldResp: Number((worldResp / totalFamilies).toFixed(4)),
      rendInv: Number((rendInv / totalFamilies).toFixed(4)),
    };
  }
  return { seed, byDepth };
}

function mean(arr) { return arr.reduce((a, b) => a + b, 0) / arr.length; }

const SEEDS = [7, 19, 41, 73, 101];
const ARMS = ["FinalTokenCE_DenseMLP", "FinalTokenCE_CDCE", "TrajSup_DenseMLP", "TrajSup_CDCE_N08"];
const REGIMES = {
  Mixed_L1_3: [1, 2, 3],
  HardMultiHop_L3_4: [3, 4],
  Periodic_CE32_L6: [6],
};

const report = { schema: "gen-c-v3-exp2-trajectory-cdce-n08-v3", seeds: SEEDS, regimes: {} };

for (const [rName, depths] of Object.entries(REGIMES)) {
  report.regimes[rName] = {};
  console.log(`\n=== REGIME: ${rName} (train L in [${depths.join(",")}]) ===`);
  for (const arm of ARMS) {
    const runs = SEEDS.map((s) => trainAndEval(rName, depths, arm, s));
    const summary = {};
    for (const key of ["L3", "L16", "L32"]) {
      summary[key] = {
        viewAcc: Number(mean(runs.map((r) => r.byDepth[key].viewAcc)).toFixed(4)),
        joint4View: Number(mean(runs.map((r) => r.byDepth[key].joint4View)).toFixed(4)),
        worldResp: Number(mean(runs.map((r) => r.byDepth[key].worldResp)).toFixed(4)),
        rendInv: Number(mean(runs.map((r) => r.byDepth[key].rendInv)).toFixed(4)),
      };
    }
    report.regimes[rName][arm] = { summary, per_seed: runs };
    console.log(
      `${arm.padEnd(23)} | L3=${summary.L3.viewAcc.toFixed(4)}/${summary.L3.joint4View.toFixed(4)} | L16=${summary.L16.viewAcc.toFixed(4)}/${summary.L16.joint4View.toFixed(4)} | L32=${summary.L32.viewAcc.toFixed(4)}/${summary.L32.joint4View.toFixed(4)} (wResp=${summary.L32.worldResp.toFixed(4)}, rInv=${summary.L32.rendInv.toFixed(4)})`
    );
  }
}

fs.writeFileSync(path.join(__dirname, "exp2_trajectory_supervised_cdce_n08.json"), JSON.stringify(report, null, 2) + "\n", "utf8");
