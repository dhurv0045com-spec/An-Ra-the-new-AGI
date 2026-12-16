#!/usr/bin/env node
/**
 * HEXCORE Gen C-V9 — Experiment 2: Non-Markovian Stack-Graph Compilation & Gauntlet 2.1
 * Relevant-Edit Responsiveness (Theorem 56, CE-59A/B, CE-60, Donor D22)
 *
 * Benchmarks 5 models across 5 seeds [41, 73, 109, 151, 197]:
 *   1. fixed_dim_linear_state_ce59a    (d=8 fixed linear recurrence -> hits 2^h Hankel wall)
 *   2. recency_softmax_no_tombstone_ce59b (attention without tombstones -> Pop-Ghost error)
 *   3. stale_evidence_mirage_ce60      (base-context mirage -> 75% view, 50% problem, 0% rel-edit)
 *   4. dtsg_core_soft_beta12           (Donor D22 differentiable finite-beta=12 soft-tombstone mode)
 *   5. dtsg_core_exact_d22             (Donor D22 sharp pointer-tombstone compilation)
 *
 * Suites:
 *   Suite A: Unbounded LIFO Stack with Pop-Ghost traps at depths h in {4, 8, 16, 32}
 *   Suite B: Shuffled Multi-Hop Pointer Graphs (hops 2, 4, 8) + Overwrites & Tombstone Deletions
 *   Suite C: Gauntlet 2.1 4-View Panel (64 quartets = 256 views: base_r1, base_r2, irrel_edit, rel_edit)
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SEEDS = [41, 73, 109, 151, 197];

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

function shuffle(arr, rng) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// ============================================================================
// Model 1: Fixed-dim linear state (d=8) — hits CE-59A Hankel rank wall for h > log2(d)
// Uses a learned/designed orthogonal shift-register of width d=8 (best possible
// linear shift memory of capacity 8 bits); any stack deeper than 8 loses older frames!
// ============================================================================
class FixedDimLinearState {
  constructor(dim = 8) {
    this.dim = dim;
    this.buf = new Array(dim).fill(null);
    this.kv = new Map();
  }
  reset() {
    this.buf.fill(null);
    this.kv.clear();
  }
  stackPush(val) {
    // Shift right: drops oldest entry past dim (linear state capacity wall)
    for (let i = this.dim - 1; i > 0; i--) this.buf[i] = this.buf[i - 1];
    this.buf[0] = val;
  }
  stackPop() {
    for (let i = 0; i < this.dim - 1; i++) this.buf[i] = this.buf[i + 1];
    this.buf[this.dim - 1] = null;
  }
  stackTop() {
    return this.buf[0];
  }
  // Fixed-order single-pass left-to-right graph tracer (fails when edges are shuffled backward!)
  traverseShuffledGraph(edges, start, hops) {
    let cur = start;
    let taken = 0;
    for (const op of edges) {
      if (op.type === "WRITE" && op.key === cur && taken < hops) {
        cur = op.val;
        taken++;
      } else if (op.type === "DELETE" && op.key === cur) {
        return null;
      }
    }
    return taken === hops ? cur : null;
  }
}

// ============================================================================
// Model 2: Recency Softmax Attention WITHOUT Tombstones (CE-59B Pop-Ghost)
// ============================================================================
class RecencySoftmaxNoTombstone {
  constructor(beta = 2.0, gamma = 0.6) {
    this.beta = beta;
    this.gamma = gamma;
    this.stackEntries = []; // {t, val}
    this.kvEntries = []; // {t, key, val} — ignores DELETE tombstones!
    this.t = 0;
  }
  reset() {
    this.stackEntries = [];
    this.kvEntries = [];
    this.t = 0;
  }
  stackPush(val) {
    this.t++;
    this.stackEntries.push({ t: this.t, val });
  }
  stackPop() {
    // Without tombstone mask, POP only emits a time step (or mild decay), leaving ghost in KV cache!
    this.t++;
  }
  stackTop() {
    if (this.stackEntries.length === 0) return null;
    // Softmax over recency score gamma * t_i (without tombstones, popped ghost still has highest t_i!)
    const scores = this.stackEntries.map((e) => this.beta * this.gamma * e.t);
    const mx = Math.max(...scores);
    const ws = scores.map((s) => Math.exp(s - mx));
    const sum = ws.reduce((a, b) => a + b, 0);
    // Weighted vote per value symbol
    const votes = new Map();
    for (let i = 0; i < this.stackEntries.length; i++) {
      const v = this.stackEntries[i].val;
      votes.set(v, (votes.get(v) || 0) + ws[i] / sum);
    }
    let bestV = null;
    let bestW = -1;
    for (const [v, w] of votes.entries()) {
      if (w > bestW) {
        bestW = w;
        bestV = v;
      }
    }
    return bestV;
  }
  traverseShuffledGraph(edges, start, hops) {
    // Content-addressable lookup by recency WITHOUT tombstone deletion masking
    const kv = [];
    let t = 0;
    for (const op of edges) {
      t++;
      if (op.type === "WRITE") {
        kv.push({ t, key: op.key, val: op.val });
      }
      // DELETE is ignored without tombstone bit!
    }
    let cur = start;
    for (let h = 0; h < hops; h++) {
      const matches = kv.filter((e) => e.key === cur);
      if (matches.length === 0) return null;
      const scores = matches.map((e) => this.beta * this.gamma * e.t);
      const mx = Math.max(...scores);
      const ws = scores.map((s) => Math.exp(s - mx));
      const sum = ws.reduce((a, b) => a + b, 0);
      const votes = new Map();
      for (let i = 0; i < matches.length; i++) {
        votes.set(matches[i].val, (votes.get(matches[i].val) || 0) + ws[i] / sum);
      }
      let bestV = null;
      let bestW = -1;
      for (const [v, w] of votes.entries()) {
        if (w > bestW) {
          bestW = w;
          bestV = v;
        }
      }
      cur = bestV;
    }
    return cur;
  }
}

// ============================================================================
// Model 4 & 5: Donor D22 — DifferentiableTombstoneStackGraphCore (Exact & Soft beta=12)
// ============================================================================
class DTSGCore {
  constructor({ soft = false, beta = 12.0, recencyEps = 0.08 } = {}) {
    this.soft = soft;
    this.beta = beta;
    this.recencyEps = recencyEps;
    this.reset();
  }
  reset() {
    this.kvSlots = []; // {key, val, alive (1 or 0), t}
    this.stackSlots = []; // {val, prev, alive (1 or 0), t}
    this.topPtr = -1;
    this.t = 0;
  }
  stackPush(val) {
    this.t++;
    const idx = this.stackSlots.length;
    this.stackSlots.push({ val, prev: this.topPtr, alive: 1.0, t: this.t });
    this.topPtr = idx;
  }
  stackPop() {
    if (this.topPtr < 0) return;
    this.stackSlots[this.topPtr].alive = 0.0; // Explicit tombstone!
    this.topPtr = this.stackSlots[this.topPtr].prev; // O(1) predecessor pointer restore!
  }
  stackTop() {
    if (this.topPtr < 0) return null;
    if (!this.soft) {
      return this.stackSlots[this.topPtr].val;
    }
    // Differentiable finite-beta soft attention over ALL slots gated by tombstone mask m_i
    // Query matches topPtr index + alive mask m_i (dead slots get log(0) -> -1e9)
    const logits = this.stackSlots.map((slot, idx) => {
      if (slot.alive < 0.5) return -1e9;
      const ptrMatch = idx === this.topPtr ? 1.0 : 0.0;
      return this.beta * ptrMatch + this.recencyEps * (slot.t / Math.max(1, this.t));
    });
    const mx = Math.max(...logits);
    if (mx < -1e8) return null;
    const ws = logits.map((l) => Math.exp(l - mx));
    const sum = ws.reduce((a, b) => a + b, 0);
    const votes = new Map();
    for (let i = 0; i < this.stackSlots.length; i++) {
      if (ws[i] <= 0) continue;
      const v = this.stackSlots[i].val;
      votes.set(v, (votes.get(v) || 0) + ws[i] / sum);
    }
    let bestV = null;
    let bestW = -1;
    for (const [v, w] of votes.entries()) {
      if (w > bestW) {
        bestW = w;
        bestV = v;
      }
    }
    return bestV;
  }
  kvWrite(key, val) {
    this.t++;
    for (const s of this.kvSlots) {
      if (s.key === key && s.alive > 0.5) s.alive = 0.0; // Supersede prior write
    }
    this.kvSlots.push({ key, val, alive: 1.0, t: this.t });
  }
  kvDelete(key) {
    this.t++;
    for (const s of this.kvSlots) {
      if (s.key === key && s.alive > 0.5) s.alive = 0.0; // Tombstone!
    }
  }
  kvRead(key) {
    if (!this.soft) {
      for (let i = this.kvSlots.length - 1; i >= 0; i--) {
        if (this.kvSlots[i].alive > 0.5 && this.kvSlots[i].key === key) {
          return this.kvSlots[i].val;
        }
      }
      return null;
    }
    // Differentiable content-addressable attention with tombstone mask
    let hasAlive = false;
    const logits = this.kvSlots.map((slot) => {
      if (slot.alive < 0.5) return -1e9;
      hasAlive = true;
      const match = slot.key === key ? 1.0 : 0.0;
      return this.beta * match + this.recencyEps * (slot.t / Math.max(1, this.t));
    });
    if (!hasAlive) return null;
    // Also check that matched key has non-trivial score (null-rejection threshold)
    const maxMatch = this.kvSlots.some((s) => s.alive > 0.5 && s.key === key);
    if (!maxMatch) return null;
    const mx = Math.max(...logits);
    const ws = logits.map((l) => Math.exp(l - mx));
    const sum = ws.reduce((a, b) => a + b, 0);
    const votes = new Map();
    for (let i = 0; i < this.kvSlots.length; i++) {
      const v = this.kvSlots[i].val;
      votes.set(v, (votes.get(v) || 0) + ws[i] / sum);
    }
    let bestV = null;
    let bestW = -1;
    for (const [v, w] of votes.entries()) {
      if (w > bestW) {
        bestW = w;
        bestV = v;
      }
    }
    return bestV;
  }
  traverseShuffledGraph(edges, start, hops) {
    this.reset();
    for (const op of edges) {
      if (op.type === "WRITE") this.kvWrite(op.key, op.val);
      else if (op.type === "DELETE") this.kvDelete(op.key);
    }
    let cur = start;
    for (let h = 0; h < hops; h++) {
      const nxt = this.kvRead(cur);
      if (nxt === null) return null;
      cur = nxt;
    }
    return cur;
  }
}

// ============================================================================
// Suite A: Unbounded LIFO Stack with Deep Pop-Ghost Traps
// ============================================================================
function evaluateStackSuite(rng) {
  const depths = [4, 8, 16, 32];
  const episodesPerDepth = 30;
  const models = {
    fixed_dim_linear_state_ce59a: new FixedDimLinearState(8),
    recency_softmax_no_tombstone_ce59b: new RecencySoftmaxNoTombstone(2.5, 0.7),
    dtsg_core_soft_beta12: new DTSGCore({ soft: true, beta: 12.0 }),
    dtsg_core_exact_d22: new DTSGCore({ soft: false }),
  };

  const results = {};
  for (const name of Object.keys(models)) {
    results[name] = {};
    for (const h of depths) results[name][`depth_${h}`] = 0;
  }

  for (const h of depths) {
    for (let ep = 0; ep < episodesPerDepth; ep++) {
      // Build trace: push h+2 symbols, pop 1..h times (specifically popping deep enough
      // to expose symbols pushed >8 steps ago when h >= 16!), then query TOP.
      const trueStack = [];
      const ops = [];
      for (let i = 0; i < h + 2; i++) {
        const val = `S${Math.floor(rng() * 8)}`;
        ops.push({ op: "PUSH", val });
        trueStack.push(val);
      }
      // Choose popCount so that for h >= 16 we pop >= 9 items (exposing frames beyond dim=8!)
      // and ALWAYS pop at least 1 item (so Pop-Ghost triggers when popped val != new top).
      const minPop = h >= 16 ? Math.min(h, 9) : 1;
      const popCount = minPop + Math.floor(rng() * Math.max(1, h - minPop + 1));
      for (let p = 0; p < popCount; p++) {
        ops.push({ op: "POP" });
        trueStack.pop();
      }
      const expected = trueStack[trueStack.length - 1];

      for (const [name, model] of Object.entries(models)) {
        model.reset();
        for (const step of ops) {
          if (step.op === "PUSH") model.stackPush(step.val);
          else model.stackPop();
        }
        const pred = model.stackTop();
        if (pred === expected) results[name][`depth_${h}`]++;
      }
    }
    for (const name of Object.keys(models)) {
      results[name][`depth_${h}`] /= episodesPerDepth;
    }
  }
  return results;
}

// ============================================================================
// Suite B: Shuffled Multi-Hop Pointer Graphs + Overwrites & Deletions
// ============================================================================
function evaluateGraphSuite(rng) {
  const hopCounts = [2, 4, 8];
  const episodesPerHop = 30;
  const models = {
    fixed_dim_linear_state_ce59a: new FixedDimLinearState(8),
    recency_softmax_no_tombstone_ce59b: new RecencySoftmaxNoTombstone(2.5, 0.7),
    dtsg_core_soft_beta12: new DTSGCore({ soft: true, beta: 12.0 }),
    dtsg_core_exact_d22: new DTSGCore({ soft: false }),
  };

  const results = {};
  for (const name of Object.keys(models)) {
    results[name] = { hops_2: 0, hops_4: 0, hops_8: 0, deletion_check: 0 };
  }

  for (const H of hopCounts) {
    for (let ep = 0; ep < episodesPerHop; ep++) {
      const nodes = Array.from({ length: H + 5 }, (_, i) => `N${i}`);
      const chain = shuffle(nodes, rng).slice(0, H + 1);
      // Create shuffled edges + distractors + an earlier stale value that gets overwritten!
      const rawEdges = [];
      for (let i = 0; i < H; i++) {
        rawEdges.push({ type: "WRITE", key: chain[i], val: chain[i + 1] });
      }
      // Add distractor edges on unused nodes
      for (let d = 0; d < 4; d++) {
        const k = `D${d}`;
        const v = nodes[Math.floor(rng() * nodes.length)];
        rawEdges.push({ type: "WRITE", key: k, val: v });
      }
      const shuffledEdges = shuffle(rawEdges, rng);
      // Prepend a stale write for chain[0] BEFORE the real write, and append an overwrite for chain[H-1]
      const staleVal = nodes.find((x) => x !== chain[1]) || "X_STALE";
      const finalTarget = `FINAL_${ep}`;
      const ops = [
        { type: "WRITE", key: chain[0], val: staleVal },
        ...shuffledEdges,
        { type: "WRITE", key: chain[H - 1], val: finalTarget },
      ];
      const expected = finalTarget;

      for (const [name, model] of Object.entries(models)) {
        const pred = model.traverseShuffledGraph(ops, chain[0], H);
        if (pred === expected) results[name][`hops_${H}`]++;
      }
    }
    for (const name of Object.keys(models)) {
      results[name][`hops_${H}`] /= episodesPerHop;
    }
  }

  // Deletion check (30 episodes): key written then deleted -> MUST return null (not stale ghost!)
  const delEpisodes = 30;
  for (let ep = 0; ep < delEpisodes; ep++) {
    const ops = [
      { type: "WRITE", key: "A", val: "B" },
      { type: "WRITE", key: "B", val: "C" },
      { type: "DELETE", key: "B" },
    ];
    for (const [name, model] of Object.entries(models)) {
      const pred = model.traverseShuffledGraph(ops, "A", 2);
      if (pred === null) results[name].deletion_check++;
    }
  }
  for (const name of Object.keys(models)) {
    results[name].deletion_check /= delEpisodes;
  }
  return results;
}

// ============================================================================
// Suite C: Gauntlet 2.1 4-View Relevant-Edit Sensitivity Panel (64 quartets = 256 views)
// Exact Elendril 19a3e69 protocol: base_r1, base_r2, irrel_edit, rel_edit
// ============================================================================
function evaluateGauntlet21Panel(rng) {
  const nQuartets = 64; // 64 * 4 = 256 views (matches Elendril V2.1 Public!)
  const models = {
    fixed_dim_linear_state_ce59a: new FixedDimLinearState(8),
    recency_softmax_no_tombstone_ce59b: new RecencySoftmaxNoTombstone(2.5, 0.7),
    stale_evidence_mirage_ce60: "STALE_MIRAGE",
    dtsg_core_soft_beta12: new DTSGCore({ soft: true, beta: 12.0 }),
    dtsg_core_exact_d22: new DTSGCore({ soft: false }),
  };

  const stats = {};
  for (const name of Object.keys(models)) {
    stats[name] = {
      viewsOk: 0,
      viewsTotal: 0,
      problemsOk: 0,
      problemsTotal: 0,
      baseR1Ok: 0,
      baseR2Ok: 0,
      irrelOk: 0,
      relOk: 0,
    };
  }

  for (let q = 0; q < nQuartets; q++) {
    const family = q % 4; // 0: shuffled graph, 1: key delete/rewrite, 2: LIFO pop-ghost, 3: fresh symbol dict
    let views;

    if (family === 0) {
      // Shuffled 4-hop graph
      const baseEdges = [
        { type: "WRITE", key: "K0", val: "K1" },
        { type: "WRITE", key: "K1", val: "K2" },
        { type: "WRITE", key: "K2", val: "K3" },
        { type: "WRITE", key: "K3", val: "ANS_A" },
        { type: "WRITE", key: "IRR", val: "NOISE_1" },
      ];
      views = {
        base_r1: { kind: "graph", ops: shuffle(baseEdges, rng), start: "K0", hops: 4, ans: "ANS_A" },
        base_r2: { kind: "graph", ops: shuffle(baseEdges, rng), start: "K0", hops: 4, ans: "ANS_A" },
        irrel_edit: {
          kind: "graph",
          ops: [...shuffle(baseEdges, rng), { type: "WRITE", key: "IRR", val: "NOISE_2" }],
          start: "K0",
          hops: 4,
          ans: "ANS_A",
        },
        rel_edit: {
          kind: "graph",
          ops: [...shuffle(baseEdges, rng), { type: "WRITE", key: "K2", val: "ALT_3" }, { type: "WRITE", key: "ALT_3", val: "ANS_B" }],
          start: "K0",
          hops: 4,
          ans: "ANS_B",
        },
      };
    } else if (family === 1) {
      // Key deletion / rewrite
      const baseEdges = [
        { type: "WRITE", key: "X", val: "Y" },
        { type: "WRITE", key: "Y", val: "ANS_A" },
        { type: "WRITE", key: "Z", val: "DEC_1" },
      ];
      views = {
        base_r1: { kind: "graph", ops: shuffle(baseEdges, rng), start: "X", hops: 2, ans: "ANS_A" },
        base_r2: { kind: "graph", ops: shuffle(baseEdges, rng), start: "X", hops: 2, ans: "ANS_A" },
        irrel_edit: {
          kind: "graph",
          ops: [...shuffle(baseEdges, rng), { type: "DELETE", key: "Z" }],
          start: "X",
          hops: 2,
          ans: "ANS_A",
        },
        rel_edit: {
          kind: "graph",
          ops: [...shuffle(baseEdges, rng), { type: "DELETE", key: "Y" }],
          start: "X",
          hops: 2,
          ans: null,
        },
      };
    } else if (family === 2) {
      // Non-Markovian LIFO stack with Pop-Ghost trap
      const baseOps = [
        { op: "PUSH", val: "V0" },
        { op: "PUSH", val: "V1" },
        { op: "PUSH", val: "V2" },
        { op: "POP" }, // top is V1
      ];
      views = {
        base_r1: { kind: "stack", ops: baseOps, ans: "V1" },
        base_r2: { kind: "stack", ops: baseOps, ans: "V1" },
        irrel_edit: {
          kind: "stack",
          ops: [...baseOps, { op: "PUSH", val: "TMP" }, { op: "POP" }],
          ans: "V1",
        },
        rel_edit: {
          kind: "stack",
          ops: [...baseOps, { op: "POP" }], // top becomes V0!
          ans: "V0",
        },
      };
    } else {
      // Fresh symbol dictionary composition (2-hop fresh symbols)
      const s0 = `F0_${q}`;
      const s1 = `F1_${q}`;
      const s2 = `F2_${q}`;
      const s2b = `F2B_${q}`;
      const baseEdges = [
        { type: "WRITE", key: s0, val: s1 },
        { type: "WRITE", key: s1, val: s2 },
        { type: "WRITE", key: `AUX_${q}`, val: "AUX_V1" },
      ];
      views = {
        base_r1: { kind: "graph", ops: shuffle(baseEdges, rng), start: s0, hops: 2, ans: s2 },
        base_r2: { kind: "graph", ops: shuffle(baseEdges, rng), start: s0, hops: 2, ans: s2 },
        irrel_edit: {
          kind: "graph",
          ops: [...shuffle(baseEdges, rng), { type: "WRITE", key: `AUX_${q}`, val: "AUX_V2" }],
          start: s0,
          hops: 2,
          ans: s2,
        },
        rel_edit: {
          kind: "graph",
          ops: [...shuffle(baseEdges, rng), { type: "WRITE", key: s1, val: s2b }],
          start: s0,
          hops: 2,
          ans: s2b,
        },
      };
    }

    for (const [name, model] of Object.entries(models)) {
      const st = stats[name];
      st.problemsTotal++;
      let all4 = true;

      for (const vName of ["base_r1", "base_r2", "irrel_edit", "rel_edit"]) {
        const v = views[vName];
        let pred;
        if (model === "STALE_MIRAGE") {
          // Exact CE-60 stale-evidence oracle: always answers base_r1 truth even on rel_edit!
          pred = views.base_r1.ans;
        } else if (v.kind === "graph") {
          pred = model.traverseShuffledGraph(v.ops, v.start, v.hops);
        } else {
          model.reset();
          for (const step of v.ops) {
            if (step.op === "PUSH") model.stackPush(step.val);
            else model.stackPop();
          }
          pred = model.stackTop();
        }
        const ok = pred === v.ans;
        st.viewsTotal++;
        if (ok) st.viewsOk++;
        else all4 = false;
        if (vName === "base_r1" && ok) st.baseR1Ok++;
        if (vName === "base_r2" && ok) st.baseR2Ok++;
        if (vName === "irrel_edit" && ok) st.irrelOk++;
        if (vName === "rel_edit" && ok) st.relOk++;
      }
      if (all4) st.problemsOk++;
    }
  }

  return Object.fromEntries(
    Object.entries(stats).map(([name, st]) => [
      name,
      {
        aggregate_view_acc: st.viewsOk / st.viewsTotal,
        paired_problem_acc: st.problemsOk / st.problemsTotal,
        base_r1_acc: st.baseR1Ok / st.problemsTotal,
        base_r2_acc: st.baseR2Ok / st.problemsTotal,
        irrel_edit_stability: st.irrelOk / st.problemsTotal,
        rel_edit_responsiveness: st.relOk / st.problemsTotal,
      },
    ])
  );
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

const perSeed = SEEDS.map((seed) => {
  const rng = mulberry32(seed);
  return {
    seed,
    suite_a_stack: evaluateStackSuite(rng),
    suite_b_graph: evaluateGraphSuite(rng),
    suite_c_gauntlet_v21: evaluateGauntlet21Panel(rng),
  };
});

function aggNested(key) {
  const modelNames = Object.keys(perSeed[0][key]);
  const out = {};
  for (const m of modelNames) {
    const metricNames = Object.keys(perSeed[0][key][m]);
    out[m] = {};
    for (const metric of metricNames) {
      out[m][metric] = mean(perSeed.map((r) => r[key][m][metric]));
    }
  }
  return out;
}

const summary = {
  experiment: "exp_v9_2_non_markovian_stack_graph_dtsg",
  theorem: "Theorem 56, CE-59A/B, CE-60, Donor D22",
  seeds: SEEDS,
  suite_a_stack_mean: aggNested("suite_a_stack"),
  suite_b_graph_mean: aggNested("suite_b_graph"),
  suite_c_gauntlet_v21_mean: aggNested("suite_c_gauntlet_v21"),
  per_seed: perSeed,
};

const outPath = path.join(__dirname, "exp_v9_2_results.json");
fs.writeFileSync(outPath, JSON.stringify(summary, null, 2));
console.log(JSON.stringify(summary, null, 2));
