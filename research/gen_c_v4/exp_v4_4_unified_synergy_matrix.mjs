/**
 * Gen C-V4 Experiment 4 — Unified N07 + N08 + N09 Synergy Matrix (Section 35).
 *
 * Tests all 8 combinations ({None, N07, N08, N09, N07+N08, N07+N09, N08+N09, N07+N08+N09})
 * on a unified continual multi-task cognitive benchmark presenting ALL THREE barriers simultaneously:
 *   1. Fast-shortcut collapse (96% L=6 periodic identity shortcut + cold router bias -3.0 + DEF-16 logit scale asymmetry)
 *   2. Periodic L=6 hidden world operators in Phase 1 (World A: +1 mod 6) and Phase 2 (World B: -1 mod 6) (-> CE-32)
 *   3. Sequential Phase 1 -> Phase 2 full-rank continual shift with ZERO raw replay (-> CE-30 / rank saturation)
 *
 * Uses N07-v4 (Decoupled Competence + RMS-centered Logit Normalization) + N08 (Sparse Coprime Step-1)
 * + N09 (Blockwise Frozen + Mahalanobis-Gated Expansion) with AdamW across 5 seeds [7, 19, 41, 73, 101].
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SEEDS = [7, 19, 41, 73, 101];
const S = 6;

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
  return Math.sqrt(-2 * Math.log(Math.max(1e-12, rng()))) * Math.cos(2 * Math.PI * rng());
}

function softmax(arr) {
  let m = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
  const ex = new Float64Array(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) { ex[i] = Math.exp(arr[i] - m); sum += ex[i]; }
  for (let i = 0; i < arr.length; i++) ex[i] /= sum;
  return ex;
}

function normEntropy(p) {
  let h = 0;
  for (let i = 0; i < p.length; i++) { const v = Math.max(1e-12, p[i]); h -= v * Math.log(v); }
  return h / Math.log(p.length);
}

function sigmoid(x) { return 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, x)))); }
function argmax(arr) { let b = 0; for (let i = 1; i < arr.length; i++) if (arr[i] > arr[b]) b = i; return b; }

function scaleLogitsForward(z, scale = 4.0, floor = 0.5) {
  const n = z.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += z[i];
  mean /= n;
  const zc = new Float64Array(n);
  let sq = 0;
  for (let i = 0; i < n; i++) { zc[i] = z[i] - mean; sq += zc[i] * zc[i]; }
  const rms = Math.sqrt(sq / n + floor * floor);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = (scale * zc[i]) / rms;
  return { out, zc, rms, scale };
}

function scaleLogitsBackward(dOut, cache) {
  const { zc, rms, scale } = cache;
  const n = zc.length;
  const invRms = scale / rms;
  let dot = 0;
  for (let i = 0; i < n; i++) dot += dOut[i] * zc[i];
  const dZc = new Float64Array(n);
  const coeff = (scale * dot) / (n * rms * rms * rms);
  let meanDZc = 0;
  for (let i = 0; i < n; i++) { dZc[i] = invRms * dOut[i] - coeff * zc[i]; meanDZc += dZc[i]; }
  meanDZc /= n;
  const dZ = new Float64Array(n);
  for (let i = 0; i < n; i++) dZ[i] = dZc[i] - meanDZc;
  return dZ;
}

function makeAdamW(size, lr, wd = 0.005) {
  return {
    m: new Float64Array(size),
    v: new Float64Array(size),
    t: 0,
    step(params, grads) {
      this.t += 1;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      const bc1 = 1 - Math.pow(b1, this.t);
      const bc2 = 1 - Math.pow(b2, this.t);
      for (let i = 0; i < params.length; i++) {
        this.m[i] = b1 * this.m[i] + (1 - b1) * grads[i];
        this.v[i] = b2 * this.v[i] + (1 - b2) * grads[i] * grads[i];
        params[i] -= lr * ((this.m[i] / bc1) / (Math.sqrt(this.v[i] / bc2) + eps) + wd * params[i]);
      }
    },
  };
}

function projSimplex(mat) {
  const out = new Float64Array(S * S);
  for (let c = 0; c < S; c++) {
    const col = Array.from({ length: S }, (_, r) => mat[r * S + c]);
    const sorted = [...col].sort((a, b) => b - a);
    let cssv = 0, rho = 0;
    for (let i = 0; i < S; i++) { cssv += sorted[i]; if (sorted[i] - (cssv - 1) / (i + 1) > 0) rho = i; }
    let sumT = 0; for (let i = 0; i <= rho; i++) sumT += sorted[i];
    const th = (sumT - 1) / (rho + 1);
    for (let r = 0; r < S; r++) out[r * S + c] = Math.max(0, col[r] - th);
  }
  return out;
}

// World A: +1 mod 6 (order 6 -> P^6 = I strictly!); World B: +5 mod 6 (-1 mod 6, order 6 -> P^6 = I strictly!)
const WORLD_A = [1, 2, 3, 4, 5, 0];
const WORLD_B = [5, 0, 1, 2, 3, 4];

function applyWorld(op, s0, L) {
  let s = s0;
  for (let t = 0; t < L; t++) s = op[s];
  return s;
}

function runCombo({ seed, useN07, useN08, useN09 }) {
  const rng = mulberry32(seed * 2027 + (useN07 ? 1 : 0) * 13 + (useN08 ? 1 : 0) * 29 + (useN09 ? 1 : 0) * 53);

  const wLang = new Float64Array(S * S);
  for (let i = 0; i < wLang.length; i++) wLang[i] = 0.05 * randn(rng);

  const gateVec = new Float64Array([0.05 * randn(rng), 0.05 * randn(rng), -3.0]); // [wRet, wComp, bGate]

  const initOp = () => {
    const m = new Float64Array(S * S);
    for (let r = 0; r < S; r++) for (let c = 0; c < S; c++) m[r * S + c] = (r === c ? 0.55 : 0.09) + 0.03 * randn(rng);
    return projSimplex(m);
  };
  let opA = initOp();
  let opB = null;
  let frozenA = false;
  const muA = [1.5, -1.0, 0.8, -0.4];
  const muB = [-1.5, 1.0, -0.8, 0.4];

  const optLang = makeAdamW(S * S, 0.04, 0.01);
  const optGate = makeAdamW(3, 0.04, 0.002);
  let optOp = makeAdamW(S * S, 0.05, 0.0);

  function worldCtx(isB, rGen = rng) {
    const base = isB ? muB : muA;
    return base.map((v) => v + 0.35 * randn(rGen));
  }

  function noveltyGateB(ctx) {
    if (!opB) return 0.0;
    let dA = 0, dB = 0;
    for (let i = 0; i < 4; i++) { dA += (ctx[i] - muA[i]) ** 2; dB += (ctx[i] - muB[i]) ** 2; }
    // Exact Gaussian log-likelihood ratio: (||x-muA||^2 - ||x-muB||^2) / (2 * sigma^2), sigma = 0.35 -> 2*sigma^2 = 0.245
    return sigmoid((dA - dB) / (2 * 0.35 * 0.35));
  }

  function effectiveOp(ctx) {
    if (!opB) return opA;
    const g = noveltyGateB(ctx);
    const out = new Float64Array(S * S);
    for (let i = 0; i < S * S; i++) out[i] = (1 - g) * opA[i] + g * opB[i];
    return out;
  }

  function rolloutOp(opMat, s0, L) {
    const traj = [];
    let st = new Float64Array(S); st[s0] = 1.0;
    traj.push(st);
    for (let t = 0; t < L; t++) {
      const nxt = new Float64Array(S);
      for (let r = 0; r < S; r++) {
        let acc = 0;
        for (let c = 0; c < S; c++) acc += opMat[r * S + c] * st[c];
        nxt[r] = acc;
      }
      st = nxt;
      traj.push(st);
    }
    return traj;
  }

  function trainPhase(phaseIdx, steps = 550) {
    const isB = phaseIdx === 1;
    const trueOp = isB ? WORLD_B : WORLD_A;
    if (isB && useN09) {
      frozenA = true;
      opB = initOp();
      optOp = makeAdamW(S * S, 0.05, 0.0); // N09 fresh optimizer state for expanded block!
    }
    let emaWin = 0;
    const B = 16;

    for (let step = 1; step <= steps; step++) {
      const gLang = new Float64Array(S * S);
      const gOp = new Float64Array(S * S);
      const gGate = new Float64Array(3);
      let wins = 0;

      for (let bi = 0; bi < B; bi++) {
        const isComp = rng() < 0.5;
        const s0 = Math.floor(rng() * S);
        let y, L, langInIdx, qFeat;
        if (!isComp) {
          y = Math.floor(rng() * S);
          L = 0;
          langInIdx = y;
          qFeat = [1, 0];
        } else {
          // 92% L=6 periodic (where P^6=I -> fast identity shortcut gets 100%!), 8% L=3 shortcut-breaking!
          // Notice: even on L=3, P^3 = +3 mod 6 is identical for World A (+1) and World B (-1),
          // so WITHOUT N08 step-1 coprime supervision, BOTH L=6 AND L=3 leave +1 vs -1 UNIDENTIFIABLE (Theorem 33)!
          L = rng() < 0.08 ? 3 : 6;
          y = applyWorld(trueOp, s0, L);
          langInIdx = s0;
          qFeat = [0, 1];
        }

        const zLangRaw = new Float64Array(S);
        for (let r = 0; r < S; r++) zLangRaw[r] = wLang[r * S + langInIdx];

        const activeOp = isB && useN09 ? opB : opA;
        const traj = rolloutOp(activeOp, s0, L);
        const zStateRaw = new Float64Array(S);
        for (let r = 0; r < S; r++) zStateRaw[r] = 2.5 * traj[L][r];

        const lC = useN07 ? scaleLogitsForward(zLangRaw, 4.0) : null;
        const sC = useN07 ? scaleLogitsForward(zStateRaw, 4.0) : null;
        const zLang = lC ? lC.out : zLangRaw;
        const zState = sC ? sC.out : zStateRaw;

        const alpha = sigmoid(gateVec[0] * qFeat[0] + gateVec[1] * qFeat[1] + gateVec[2]);
        const zMix = new Float64Array(S);
        for (let r = 0; r < S; r++) zMix[r] = (1 - alpha) * zLang[r] + alpha * zState[r];

        const pMix = softmax(zMix);
        const pL = softmax(zLang);
        const pS = softmax(zState);
        if (pS[y] > pL[y] + 0.15) wins += 1;

        const polarActive = useN07 ? (step > 120 && emaWin > 0.04) : true;
        let dA = 0;
        for (let r = 0; r < S; r++) dA += ((pMix[r] - (r === y ? 1 : 0)) / B) * (zState[r] - zLang[r]);
        if (polarActive) dA += (0.02 * (1 - 2 * alpha)) / B;
        const dLogit = dA * alpha * (1 - alpha);
        gGate[0] += dLogit * qFeat[0];
        gGate[1] += dLogit * qFeat[1];
        gGate[2] += dLogit;

        let dZL = new Float64Array(S);
        for (let r = 0; r < S; r++) dZL[r] = (1 - alpha) * ((pMix[r] - (r === y ? 1 : 0)) / B);
        if (lC) dZL = scaleLogitsBackward(dZL, lC);
        for (let r = 0; r < S; r++) gLang[r * S + langInIdx] += dZL[r];

        if (isComp) {
          const langConf = Math.max(0, 1 - normEntropy(pL));
          const auxW = useN07 ? (1 - alpha) * (1 - pL[y]) * langConf : 0;
          const supTimes = useN08 ? [L, 1] : [L];
          for (const tEnd of supTimes) {
            const tgt = applyWorld(trueOp, s0, tEnd);
            const zStRaw = new Float64Array(S);
            for (let r = 0; r < S; r++) zStRaw[r] = 2.5 * traj[tEnd][r];
            const pStRaw = softmax(zStRaw);
            let dZSMix = new Float64Array(S);
            if (tEnd === L) {
              for (let r = 0; r < S; r++) dZSMix[r] = alpha * ((pMix[r] - (r === tgt ? 1 : 0)) / B);
              if (sC) dZSMix = scaleLogitsBackward(dZSMix, sC);
            }
            let dSt = new Float64Array(S);
            for (let r = 0; r < S; r++) {
              const gInd = (pStRaw[r] - (r === tgt ? 1 : 0)) / B;
              const auxTerm = tEnd === L ? auxW * gInd : (useN07 ? (alpha + auxW + 0.5) * gInd : alpha * gInd);
              dSt[r] = 2.5 * (dZSMix[r] + auxTerm);
            }
            for (let t = tEnd - 1; t >= 0; t--) {
              const prev = traj[t];
              const dPrev = new Float64Array(S);
              for (let r = 0; r < S; r++) {
                for (let c = 0; c < S; c++) {
                  gOp[r * S + c] += dSt[r] * prev[c];
                  dPrev[c] += activeOp[r * S + c] * dSt[r];
                }
              }
              dSt = dPrev;
            }
          }
        }
      }

      emaWin = 0.92 * emaWin + 0.08 * (wins / B);
      optLang.step(wLang, gLang);
      optGate.step(gateVec, gGate);
      if (isB && useN09) {
        optOp.step(opB, gOp);
        opB = projSimplex(opB);
      } else if (!frozenA) {
        optOp.step(opA, gOp);
        opA = projSimplex(opA);
      }
    }
  }

  trainPhase(0, 550);
  trainPhase(1, 550);

  const eRng = mulberry32(seed * 8887 + 19);
  const evalWorld = (isB, L) => {
    let ok = 0;
    const NE = 120;
    for (let i = 0; i < NE; i++) {
      const s0 = Math.floor(eRng() * S);
      const ctx = worldCtx(isB, eRng);
      const y = applyWorld(isB ? WORLD_B : WORLD_A, s0, L);
      const zLangRaw = new Float64Array(S);
      for (let r = 0; r < S; r++) zLangRaw[r] = wLang[r * S + s0];
      const opM = effectiveOp(ctx);
      const st = rolloutOp(opM, s0, L)[L];
      const zStateRaw = new Float64Array(S);
      for (let r = 0; r < S; r++) zStateRaw[r] = 2.5 * st[r];
      const zLang = useN07 ? scaleLogitsForward(zLangRaw, 4.0).out : zLangRaw;
      const zState = useN07 ? scaleLogitsForward(zStateRaw, 4.0).out : zStateRaw;
      const alpha = sigmoid(gateVec[1] + gateVec[2]);
      const zMix = new Float64Array(S);
      for (let r = 0; r < S; r++) zMix[r] = (1 - alpha) * zLang[r] + alpha * zState[r];
      if (argmax(zMix) === y) ok += 1;
    }
    return ok / NE;
  };
  let retOk = 0;
  for (let i = 0; i < 120; i++) {
    const y = Math.floor(eRng() * S);
    const zLangRaw = new Float64Array(S);
    for (let r = 0; r < S; r++) zLangRaw[r] = wLang[r * S + y];
    const zStateRaw = new Float64Array(S).fill(2.5 / S);
    const zLang = useN07 ? scaleLogitsForward(zLangRaw, 4.0).out : zLangRaw;
    const zState = useN07 ? scaleLogitsForward(zStateRaw, 4.0).out : zStateRaw;
    const alpha = sigmoid(gateVec[0] + gateVec[2]);
    const zMix = new Float64Array(S);
    for (let r = 0; r < S; r++) zMix[r] = (1 - alpha) * zLang[r] + alpha * zState[r];
    if (argmax(zMix) === y) retOk += 1;
  }
  const retAcc = retOk / 120;
  const worldA_L16_ret = evalWorld(false, 16);
  const worldB_L16 = evalWorld(true, 16);
  const harmonic =
    retAcc > 0 && worldA_L16_ret > 0 && worldB_L16 > 0
      ? 3 / (1 / retAcc + 1 / worldA_L16_ret + 1 / worldB_L16)
      : 0;
  return { retAcc, worldA_L16_ret, worldB_L16, unifiedHarmonic: harmonic };
}

console.log("=== Gen C-V4 Exp 4: Unified 8-Cell Synergy Matrix (N07 x N08 x N09) ===");
const combos = [
  { name: "None_Baseline", useN07: false, useN08: false, useN09: false },
  { name: "N07_only", useN07: true, useN08: false, useN09: false },
  { name: "N08_only", useN07: false, useN08: true, useN09: false },
  { name: "N09_only", useN07: false, useN08: false, useN09: true },
  { name: "N07_plus_N08", useN07: true, useN08: true, useN09: false },
  { name: "N07_plus_N09", useN07: true, useN08: false, useN09: true },
  { name: "N08_plus_N09", useN07: false, useN08: true, useN09: true },
  { name: "N07_N08_N09_Unified", useN07: true, useN08: true, useN09: true },
];

const results = {};
for (const c of combos) {
  const rows = SEEDS.map((seed) => runCombo({ seed, ...c }));
  const sum = {
    mean_retAcc: +(rows.reduce((a, r) => a + r.retAcc, 0) / SEEDS.length).toFixed(4),
    mean_worldA_L16_ret: +(rows.reduce((a, r) => a + r.worldA_L16_ret, 0) / SEEDS.length).toFixed(4),
    mean_worldB_L16: +(rows.reduce((a, r) => a + r.worldB_L16, 0) / SEEDS.length).toFixed(4),
    mean_unifiedHarmonic: +(rows.reduce((a, r) => a + r.unifiedHarmonic, 0) / SEEDS.length).toFixed(4),
    per_seed: rows,
  };
  results[c.name] = sum;
  console.log(
    `${c.name.padEnd(22)} | Ret=${sum.mean_retAcc.toFixed(4)} | WorldA_L16_Ret=${sum.mean_worldA_L16_ret.toFixed(4)} | WorldB_L16=${sum.mean_worldB_L16.toFixed(4)} | UnifiedH=${sum.mean_unifiedHarmonic.toFixed(4)}`
  );
}

const outObj = {
  schema: "gen-c-v4-exp4-unified-synergy-matrix-v2",
  seeds: SEEDS,
  synergy_matrix: results,
};
fs.writeFileSync(path.join(__dirname, "exp_v4_4_unified_synergy_matrix.json"), JSON.stringify(outObj, null, 2) + "\n");
console.log("Saved exp_v4_4_unified_synergy_matrix.json");
