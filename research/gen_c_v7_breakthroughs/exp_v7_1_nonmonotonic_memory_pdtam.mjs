#!/usr/bin/env node
/**
 * HEXCORE Gen C-V7 Experiment 1 (Q-P1.2 / Theorem 48 / CE-51):
 * Non-Monotonic Dynamic Memory — Reproducing & Solving Hitchhiker Y8B's
 * 221/384 `conflict_last_write` and 0/384 `erase_relevant` Walls + Multi-Hop Erasure.
 *
 * Tests 5 architectures across 5 seeds and slot counts S in {4, 8, 16, 32}:
 *   1. y8b_content_softmax   : Position-free closed-world softmax (reproduces Y8B exact wall)
 *   2. additive_linear_attn  : Hebbian M += v k^T fast weights (CE-51b erasure impossibility)
 *   3. recency_sink_softmax  : Donor D18b (monotone recency + null sink logit)
 *   4. pdtam_ortho           : Donor D18 (O(d^2) Projective Delta-Tombstone Scan, ortho keys)
 *   5. pdtam_dense_learned   : Donor D18 on realistic non-orthogonal dense keys (d=48, V=32)
 *                              with 2-pass iterative projective delta refinement
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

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
  const u = Math.max(1e-12, rng());
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function norm(a) {
  return Math.sqrt(dot(a, a));
}

function unit(a) {
  const n = norm(a) || 1;
  return a.map((x) => x / n);
}

function makeOrthoKeys(V) {
  return Array.from({ length: V }, (_, i) => {
    const v = new Array(V).fill(0);
    v[i] = 1;
    return v;
  });
}

function makeDenseKeys(V, d, rng) {
  // Random dense Gaussian unit embeddings (realistic non-orthogonal neural keys)
  const keys = Array.from({ length: V }, () =>
    unit(Array.from({ length: d }, () => randn(rng)))
  );
  // Light repulsion (5 steps of Grassmannian separation) mimicking learned embeddings
  for (let iter = 0; iter < 5; iter++) {
    for (let i = 0; i < V; i++) {
      const g = new Array(d).fill(0);
      for (let j = 0; j < V; j++) {
        if (i === j) continue;
        const c = dot(keys[i], keys[j]);
        for (let k = 0; k < d; k++) g[k] -= c * keys[j][k];
      }
      const nxt = keys[i].map((x, k) => x + 0.08 * g[k]);
      keys[i] = unit(nxt);
    }
  }
  let maxCoh = 0;
  for (let i = 0; i < V; i++) {
    for (let j = i + 1; j < V; j++) {
      maxCoh = Math.max(maxCoh, Math.abs(dot(keys[i], keys[j])));
    }
  }
  return { keys, maxCoh };
}

function makeZeroMat(d) {
  return Array.from({ length: d }, () => new Array(d).fill(0));
}

function matVec(M, v) {
  const d = M.length;
  const out = new Array(d).fill(0);
  for (let i = 0; i < d; i++) {
    let s = 0;
    const row = M[i];
    for (let j = 0; j < d; j++) s += row[j] * v[j];
    out[i] = s;
  }
  return out;
}

function matMul(A, B) {
  const d = A.length;
  const out = makeZeroMat(d);
  for (let i = 0; i < d; i++) {
    for (let k = 0; k < d; k++) {
      const aik = A[i][k];
      if (aik === 0) continue;
      for (let j = 0; j < d; j++) out[i][j] += aik * B[k][j];
    }
  }
  return out;
}

// Projective Delta-Tombstone Memory (streaming & parallel tree scan)
function pdtamStream(events, d, passes = 1) {
  const M = makeZeroMat(d);
  const c = new Array(d).fill(0);
  for (let p = 0; p < passes; p++) {
    for (const ev of events) {
      const k = ev.k;
      const beta = 1.0;
      const tau = ev.erase ? 1.0 : 0.0;
      const v = ev.erase ? null : ev.v;
      const Mk = matVec(M, k);
      const ck = dot(c, k);
      const targetScale = 1.0 - tau;
      for (let i = 0; i < d; i++) {
        const vi = v ? v[i] : 0;
        const delta = beta * (targetScale * vi - Mk[i]);
        const row = M[i];
        for (let j = 0; j < d; j++) row[j] += delta * k[j];
      }
      const dc = beta * (targetScale - ck);
      for (let j = 0; j < d; j++) c[j] += dc * k[j];
    }
  }
  return { M, c };
}

function pdtamParallelScan(events, d) {
  if (events.length === 0) return { M: makeZeroMat(d), c: new Array(d).fill(0) };
  let ops = events.map((ev) => {
    const k = ev.k;
    const tau = ev.erase ? 1.0 : 0.0;
    const scale = 1.0 - tau;
    const A = Array.from({ length: d }, (_, i) =>
      Array.from({ length: d }, (_, j) => (i === j ? 1 : 0) - k[i] * k[j])
    );
    const B = Array.from({ length: d }, (_, i) =>
      Array.from({ length: d }, (_, j) => (ev.erase ? 0 : scale * ev.v[i] * k[j]))
    );
    const bc = k.map((kj) => scale * kj);
    return { A, B, bc };
  });
  while (ops.length > 1) {
    const nxt = [];
    for (let i = 0; i < ops.length; i += 2) {
      if (i + 1 < ops.length) {
        const o1 = ops[i];
        const o2 = ops[i + 1];
        const A12 = matMul(o1.A, o2.A);
        const B1A2 = matMul(o1.B, o2.A);
        const B12 = B1A2.map((row, r) => row.map((x, col) => x + o2.B[r][col]));
        const c12 = new Array(d).fill(0);
        for (let j = 0; j < d; j++) {
          let s = o2.bc[j];
          for (let r = 0; r < d; r++) s += o1.bc[r] * o2.A[r][j];
          c12[j] = s;
        }
        nxt.push({ A: A12, B: B12, bc: c12 });
      } else {
        nxt.push(ops[i]);
      }
    }
    ops = nxt;
  }
  return { M: ops[0].B, c: ops[0].bc };
}

function pdtamQueryEntity(state, qKey, allKeys, thresh = 0.5) {
  const pres = dot(state.c, qKey);
  if (pres < thresh) return -1; // ABSENT
  const val = matVec(state.M, qKey);
  let best = 0;
  let bestSim = -1e18;
  for (let i = 0; i < allKeys.length; i++) {
    const s = dot(val, allKeys[i]);
    if (s > bestSim) {
      bestSim = s;
      best = i;
    }
  }
  return best;
}

function pdtamMultihop2(state, startKey, allKeys, thresh = 0.5) {
  const pres1 = dot(state.c, startKey);
  if (pres1 < thresh) return -1;
  const h1 = unit(matVec(state.M, startKey));
  const pres2 = dot(state.c, h1);
  if (pres2 < thresh) return -1;
  const h2 = matVec(state.M, h1);
  let best = 0;
  let bestSim = -1e18;
  for (let i = 0; i < allKeys.length; i++) {
    const s = dot(h2, allKeys[i]);
    if (s > bestSim) {
      bestSim = s;
      best = i;
    }
  }
  return best;
}

// Additive Hebbian linear attention (CE-51b baseline)
function additiveBuild(events, d) {
  const M = makeZeroMat(d);
  for (const ev of events) {
    if (ev.erase) continue; // no subtractive projection available
    for (let i = 0; i < d; i++) {
      for (let j = 0; j < d; j++) M[i][j] += ev.v[i] * ev.k[j];
    }
  }
  return M;
}

function additiveQuery(M, qKey, allKeys) {
  const val = matVec(M, qKey);
  if (norm(val) < 0.25) return -1;
  let best = 0;
  let bestSim = -1e18;
  for (let i = 0; i < allKeys.length; i++) {
    const s = dot(val, allKeys[i]);
    if (s > bestSim) {
      bestSim = s;
      best = i;
    }
  }
  return best;
}

// Content-only closed-world softmax (reproduces Hitchhiker Y8B exactly)
function y8bSoftmaxRead(qKey, bank, V, rng, temp = 12.0) {
  // bank: [{k, valId}] where valId >= 0 (erased keys are either omitted or cannot be represented as ABSENT)
  if (bank.length === 0) return 0;
  const logits = bank.map((e) => temp * dot(qKey, e.k) + 1e-4 * randn(rng));
  const m = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - m));
  const z = exps.reduce((a, b) => a + b, 0);
  const entProbs = new Array(V).fill(0);
  for (let i = 0; i < bank.length; i++) {
    if (bank[i].valId >= 0) entProbs[bank[i].valId] += exps[i] / z;
  }
  let best = 0;
  for (let i = 1; i < V; i++) if (entProbs[i] > entProbs[best]) best = i;
  return best; // closed-world: NEVER outputs -1 (ABSENT)
}

// Donor D18b: Recency-Sink Softmax Attention
function recencySinkRead(qKey, bank, V, temp = 14.0, gamma = 5.0, sinkLogit = 7.0) {
  const n = bank.length;
  const logits = bank.map(
    (e, pos) => temp * dot(qKey, e.k) + gamma * ((pos + 1) / Math.max(1, n))
  );
  logits.push(sinkLogit);
  const m = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - m));
  const z = exps.reduce((a, b) => a + b, 0);
  const entProbs = new Array(V).fill(0);
  let absentProb = exps[n] / z;
  for (let i = 0; i < n; i++) {
    if (bank[i].valId < 0) absentProb += exps[i] / z;
    else entProbs[bank[i].valId] += exps[i] / z;
  }
  let best = 0;
  for (let i = 1; i < V; i++) if (entProbs[i] > entProbs[best]) best = i;
  return absentProb >= entProbs[best] ? -1 : best;
}

function sampleDistinct(V, count, rng) {
  const arr = Array.from({ length: V }, (_, i) => i);
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr.slice(0, count);
}

function runSuite() {
  const V = 32;
  const dDense = 48;
  const seeds = [7, 19, 41, 73, 101];
  const slotCounts = [4, 8, 16, 32];
  const episodesPerSlot = 32;
  const ops = [
    "retain",
    "overwrite",
    "erase_irrelevant",
    "conflict_last_write",
    "erase_relevant",
    "multihop_erasure",
  ];
  const models = [
    "y8b_content_softmax",
    "additive_linear_attn",
    "recency_sink_softmax",
    "pdtam_ortho",
    "pdtam_dense_learned",
  ];

  const stats = {};
  for (const m of models) {
    stats[m] = {};
    for (const op of ops) stats[m][op] = { ok: 0, n: 0 };
  }
  let maxParSeqDiff = 0;
  const denseCoherences = [];

  for (const seed of seeds) {
    const rng = mulberry32(seed);
    const orthoKeys = makeOrthoKeys(V);
    const { keys: denseKeys, maxCoh } = makeDenseKeys(V, dDense, rng);
    denseCoherences.push(maxCoh);

    for (const S of slotCounts) {
      for (let ep = 0; ep < episodesPerSlot; ep++) {
        // Choose S distinct keys and random values
        const keyIds = sampleDistinct(V, S, rng);
        const valIds = keyIds.map(() => Math.floor(rng() * V));
        const qIdx = Math.floor(rng() * S);
        const qKeyId = keyIds[qIdx];
        const irrIdx = (qIdx + 1) % S;
        const irrKeyId = keyIds[irrIdx];
        const newValId = (valIds[qIdx] + 1 + Math.floor(rng() * (V - 1))) % V;

        const evalCase = (opName, bankEntries, targetId, isMultihop = false) => {
          // 1. Y8B Content-Only Softmax (delete entries when erased, keep duplicates for conflict)
          const y8bBank = bankEntries
            .filter((e) => !e.erase)
            .map((e) => ({ k: orthoKeys[e.kId], valId: e.vId }));
          let y8bPred;
          if (!isMultihop) {
            y8bPred = y8bSoftmaxRead(orthoKeys[qKeyId], y8bBank, V, rng);
          } else {
            const h1 = y8bSoftmaxRead(orthoKeys[qKeyId], y8bBank, V, rng);
            y8bPred = y8bSoftmaxRead(orthoKeys[h1], y8bBank, V, rng);
          }
          stats.y8b_content_softmax[opName].n++;
          if (y8bPred === targetId) stats.y8b_content_softmax[opName].ok++;

          // 2. Additive linear attention (ortho keys)
          const addEvs = bankEntries.map((e) => ({
            k: orthoKeys[e.kId],
            v: e.erase ? null : orthoKeys[e.vId],
            erase: e.erase,
          }));
          const Madd = additiveBuild(addEvs, V);
          let addPred;
          if (!isMultihop) {
            addPred = additiveQuery(Madd, orthoKeys[qKeyId], orthoKeys);
          } else {
            const h1 = additiveQuery(Madd, orthoKeys[qKeyId], orthoKeys);
            addPred = h1 < 0 ? -1 : additiveQuery(Madd, orthoKeys[h1], orthoKeys);
          }
          stats.additive_linear_attn[opName].n++;
          if (addPred === targetId) stats.additive_linear_attn[opName].ok++;

          // 3. Recency-Sink Softmax (Donor D18b)
          const rsBank = bankEntries.map((e) => ({
            k: denseKeys[e.kId],
            valId: e.erase ? -1 : e.vId,
          }));
          let rsPred;
          if (!isMultihop) {
            rsPred = recencySinkRead(denseKeys[qKeyId], rsBank, V);
          } else {
            const h1 = recencySinkRead(denseKeys[qKeyId], rsBank, V);
            rsPred = h1 < 0 ? -1 : recencySinkRead(denseKeys[h1], rsBank, V);
          }
          stats.recency_sink_softmax[opName].n++;
          if (rsPred === targetId) stats.recency_sink_softmax[opName].ok++;

          // 4. PDTAM Ortho (Donor D18) + verify parallel scan == sequential scan on S<=8
          const pdOrthoState = pdtamStream(addEvs, V, 1);
          if (ep === 0 && S === 8 && opName === "erase_relevant") {
            const parState = pdtamParallelScan(addEvs, V);
            for (let r = 0; r < V; r++) {
              maxParSeqDiff = Math.max(maxParSeqDiff, Math.abs(parState.c[r] - pdOrthoState.c[r]));
              for (let col = 0; col < V; col++) {
                maxParSeqDiff = Math.max(
                  maxParSeqDiff,
                  Math.abs(parState.M[r][col] - pdOrthoState.M[r][col])
                );
              }
            }
          }
          const pdOrthoPred = isMultihop
            ? pdtamMultihop2(pdOrthoState, orthoKeys[qKeyId], orthoKeys)
            : pdtamQueryEntity(pdOrthoState, orthoKeys[qKeyId], orthoKeys);
          stats.pdtam_ortho[opName].n++;
          if (pdOrthoPred === targetId) stats.pdtam_ortho[opName].ok++;

          // 5. PDTAM Dense Learned (non-orthogonal keys d=48, 3-pass delta refinement)
          const denseEvs = bankEntries.map((e) => ({
            k: denseKeys[e.kId],
            v: e.erase ? null : denseKeys[e.vId],
            erase: e.erase,
          }));
          const pdDenseState = pdtamStream(denseEvs, dDense, 3);
          const pdDensePred = isMultihop
            ? pdtamMultihop2(pdDenseState, denseKeys[qKeyId], denseKeys)
            : pdtamQueryEntity(pdDenseState, denseKeys[qKeyId], denseKeys);
          stats.pdtam_dense_learned[opName].n++;
          if (pdDensePred === targetId) stats.pdtam_dense_learned[opName].ok++;
        };

        const baseBank = keyIds.map((kId, idx) => ({ kId, vId: valIds[idx], erase: false }));

        // Op 1: retain
        evalCase("retain", baseBank, valIds[qIdx]);

        // Op 2: overwrite (in-place replacement in bank)
        const owBank = baseBank.map((e, idx) =>
          idx === qIdx ? { kId: e.kId, vId: newValId, erase: false } : e
        );
        evalCase("overwrite", owBank, newValId);

        // Op 3: erase_irrelevant (append tombstone for irrKeyId; query qKeyId)
        const eiBank = [...baseBank, { kId: irrKeyId, vId: -1, erase: true }];
        evalCase("erase_irrelevant", eiBank, valIds[qIdx]);

        // Op 4: conflict_last_write (append duplicate (qKeyId, newValId) keeping old entry!)
        const clwBank = [...baseBank, { kId: qKeyId, vId: newValId, erase: false }];
        evalCase("conflict_last_write", clwBank, newValId);

        // Op 5: erase_relevant (append tombstone for qKeyId; target = -1 ABSENT)
        const erBank = [...baseBank, { kId: qKeyId, vId: -1, erase: true }];
        evalCase("erase_relevant", erBank, -1);

        // Op 6: multihop_erasure (qKey -> midKey -> targetVal, then ERASE midKey; 2-hop from qKey -> -1 ABSENT)
        const midKeyId = irrKeyId;
        const mhBank = baseBank.map((e, idx) =>
          idx === qIdx ? { kId: qKeyId, vId: midKeyId, erase: false } : e
        );
        mhBank.push({ kId: midKeyId, vId: -1, erase: true });
        evalCase("multihop_erasure", mhBank, -1, true);
      }
    }
  }

  const summary = {};
  for (const m of models) {
    summary[m] = {};
    let totalOk = 0;
    let totalN = 0;
    for (const op of ops) {
      const rate = stats[m][op].ok / stats[m][op].n;
      summary[m][op] = Number(rate.toFixed(4));
      totalOk += stats[m][op].ok;
      totalN += stats[m][op].n;
    }
    summary[m].overall = Number((totalOk / totalN).toFixed(4));
  }

  const out = {
    experiment: "Gen C-V7 Exp 1: Non-Monotonic Dynamic Memory (PDTAM vs Y8B Softmax vs Additive)",
    seeds,
    slot_counts: slotCounts,
    episodes_per_slot_per_seed: episodesPerSlot,
    total_episodes_per_op: seeds.length * slotCounts.length * episodesPerSlot,
    dense_key_dim: dDense,
    vocab_size: V,
    dense_max_coherence_mean: Number(
      (denseCoherences.reduce((a, b) => a + b, 0) / denseCoherences.length).toFixed(4)
    ),
    pdtam_parallel_vs_sequential_max_abs_diff: maxParSeqDiff,
    summary,
  };

  const outPath = path.join(__dirname, "exp_v7_1_nonmonotonic_memory_pdtam.json");
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + "\n", "utf8");
  console.log("=== EXP V7-1: NON-MONOTONIC DYNAMIC MEMORY (5 SEEDS x S={4,8,16,32}) ===");
  console.table(summary);
  console.log("Parallel vs Sequential max abs diff:", maxParSeqDiff);
  console.log("Dense key mean max coherence:", out.dense_max_coherence_mean);
  console.log("Saved ->", outPath);
}

runSuite();
