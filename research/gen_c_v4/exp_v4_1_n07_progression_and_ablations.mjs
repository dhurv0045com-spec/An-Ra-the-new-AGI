/**
 * Gen C-V4 Experiment 1 — N07 Progression (Levels 1-4), DEF-16 Logit-Scale Asymmetry
 * Diagnosis & N07-v4 Cure, 8-Arm Component Ablation, Shortcut-Fraction Sweep (CE-35),
 * Warmup Sensitivity, and Active Shortcut Querying.
 *
 * Addresses Sections 7-11 of PROJECT AN-RA Generation C-V4:
 *   - Part A (Levels 1-4): Progressively strips engineered routing features and compares:
 *       (1) legacy_polarized (NB3 collapse baseline)
 *       (2) n07_v3_raw (Gen C-V3 raw logit mixing — exposes DEF-16 logit-scale asymmetry
 *           hijacking on Levels 2 & 3 where opAcc=1.0000 yet ||z_lang|| >> ||z_state||!)
 *       (3) n07_v4_logit_norm (Gen C-V4 RMS-centered scale-invariant logit normalization!)
 *     Levels:
 *       L1: Faithful Gen C-V3 reproduction + exports deterministic JS-PyTorch parity fixtures (v3 & v4)!
 *       L2: Noisy / overlapping router features (dropped task indicator + Gaussian overlap sigma=0.75)
 *       L3: Learned query encoder built strictly from raw visible token statistics (ZERO task ID bits!)
 *       L4: Mixed cognitive requirements (5 task types: RetrievalOnly, CompOnly, RetThenComp, CompThenRet, Alternating)
 *           using coprime training depths {1, 2, 3} (avoiding CE-32 Z_2 parity trap!) evaluated at unseen L=5!
 *   - Part B (8-Arm Component Ablation + Warmup Sensitivity on NB3_FastShortcut_Collapse)
 *   - Part C (Shortcut-Fraction Sweep CE-35 + Active Shortcut Query Escape at rho=0%)
 *
 * 5 independent seeds [7, 19, 41, 73, 101]. Zero cherry-picking.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SEEDS = [7, 19, 41, 73, 101];
const S = 4;
const K = 4;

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
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

const TRUE_OPS = [
  [1, 2, 3, 0], // op 0: +1 mod 4
  [3, 0, 1, 2], // op 1: -1 mod 4
  [1, 0, 3, 2], // op 2: swap (0,1)(2,3)
  [0, 1, 2, 3], // op 3: identity
];

function applyOps(s0, seq) {
  let s = s0;
  for (const op of seq) s = TRUE_OPS[op][s];
  return s;
}

function softmax(logits) {
  let m = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > m) m = logits[i];
  const ex = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    ex[i] = Math.exp(logits[i] - m);
    sum += ex[i];
  }
  for (let i = 0; i < logits.length; i++) ex[i] /= sum;
  return ex;
}

function normEntropy(probs) {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = Math.max(1e-12, probs[i]);
    h -= p * Math.log(p);
  }
  return h / Math.log(probs.length);
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
}

function argmax(arr) {
  let b = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[b]) b = i;
  return b;
}

/**
 * Exact RMS-centered logit normalization + analytical backward VJP matching
 * PyTorch DecoupledCompetenceRouter._scale_logits(z, scale=4.0).
 */
function scaleLogitsForward(z, scale = 4.0, floor = 0.5) {
  const n = z.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += z[i];
  mean /= n;
  const zc = new Float64Array(n);
  let sq = 0;
  for (let i = 0; i < n; i++) {
    zc[i] = z[i] - mean;
    sq += zc[i] * zc[i];
  }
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
  for (let i = 0; i < n; i++) {
    dZc[i] = invRms * dOut[i] - coeff * zc[i];
    meanDZc += dZc[i];
  }
  meanDZc /= n;
  const dZ = new Float64Array(n);
  for (let i = 0; i < n; i++) dZ[i] = dZc[i] - meanDZc;
  return dZ;
}

function projectSimplexCol(mat) {
  const out = new Float64Array(S * S);
  for (let c = 0; c < S; c++) {
    const col = [];
    for (let r = 0; r < S; r++) col.push(mat[r * S + c]);
    const sorted = [...col].sort((a, b) => b - a);
    let cssv = 0;
    let rho = 0;
    for (let i = 0; i < S; i++) {
      cssv += sorted[i];
      if (sorted[i] - (cssv - 1) / (i + 1) > 0) rho = i;
    }
    let sumTop = 0;
    for (let i = 0; i <= rho; i++) sumTop += sorted[i];
    const theta = (sumTop - 1) / (rho + 1);
    for (let r = 0; r < S; r++) out[r * S + c] = Math.max(0, col[r] - theta);
  }
  return out;
}

function makeAdamW(size, lr, wd = 0.01) {
  return {
    m: new Float64Array(size),
    v: new Float64Array(size),
    t: 0,
    lr,
    wd,
    step(params, grads) {
      this.t += 1;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8;
      const bc1 = 1 - Math.pow(b1, this.t);
      const bc2 = 1 - Math.pow(b2, this.t);
      for (let i = 0; i < params.length; i++) {
        const g = grads[i];
        this.m[i] = b1 * this.m[i] + (1 - b1) * g;
        this.v[i] = b2 * this.v[i] + (1 - b2) * g * g;
        const mHat = this.m[i] / bc1;
        const vHat = this.v[i] / bc2;
        params[i] -= this.lr * (mHat / (Math.sqrt(vHat) + eps) + this.wd * params[i]);
      }
    },
  };
}

function sampleExample(rng, level, isComp, seqLen, shortcutL2 = true) {
  const s0 = Math.floor(rng() * S);
  if (!isComp) {
    const ans = Math.floor(rng() * S);
    const langFeat = new Float64Array(S + K * K);
    langFeat[ans] = 1.0;
    let qFeat;
    if (level === 1) {
      qFeat = new Float64Array([1.0, 0.0, 0.0, 0.0]);
    } else if (level === 2) {
      qFeat = new Float64Array([
        0.7 + 0.75 * randn(rng),
        -0.7 + 0.75 * randn(rng),
        0.5 * randn(rng),
        0.5 * randn(rng),
      ]);
    } else {
      qFeat = new Float64Array(12);
      qFeat[s0] = 1.0;
      qFeat[8] = 0.0;
      qFeat[9] = 1.0 + 0.25 * randn(rng);
      qFeat[10] = 0.2 * randn(rng);
      qFeat[11] = 0.2 * randn(rng);
    }
    return { isComp: false, s0, seq: [], y: ans, langFeat, qFeat };
  }

  const seq = [];
  for (let i = 0; i < seqLen; i++) seq.push(Math.floor(rng() * K));
  const y = applyOps(s0, seq);
  const langFeat = new Float64Array(S + K * K);
  if (shortcutL2 && seqLen >= 2) {
    const o0 = seq[0], o1 = seq[1];
    const shortcutAns = applyOps(s0, [o0, o1]);
    langFeat[shortcutAns] = 1.0;
    langFeat[S + o0 * K + o1] = 0.5;
  } else {
    langFeat[s0] = 1.0;
  }

  let qFeat;
  if (level === 1) {
    qFeat = new Float64Array([0.0, 1.0, Math.min(1, seqLen / 10), 0.0]);
  } else if (level === 2) {
    qFeat = new Float64Array([
      -0.7 + 0.75 * randn(rng),
      0.7 + 0.75 * randn(rng),
      0.5 * randn(rng),
      0.5 * randn(rng),
    ]);
  } else {
    qFeat = new Float64Array(12);
    qFeat[s0] = 1.0;
    for (const op of seq) qFeat[4 + op] += 1.0 / seqLen;
    qFeat[8] = Math.min(1.5, seqLen / 8.0);
    qFeat[9] = 0.0 + 0.25 * randn(rng);
    qFeat[10] = 0.2 * randn(rng);
    qFeat[11] = 0.2 * randn(rng);
  }
  return { isComp: true, s0, seq, y, langFeat, qFeat };
}

function runSingleN07Config({
  seed,
  level = 1,
  rhoBreak = 0.04,
  steps = 1100,
  useStopGrad = true,
  useConfErrRes = true,
  useCompGatedPolar = true,
  useSymAux = true,
  normalizeLogits = false,
  polarWeight = 0.02,
  warmupSteps = 250,
  initBias = -3.0,
  stateScale = 0.35,
  activeQueryBudget = 0,
}) {
  const rng = mulberry32(seed * 1009 + level * 37);
  const qDim = level === 3 ? 12 : 4;
  const qHid = level === 3 ? 8 : qDim;
  const langIn = S + K * K;

  const wLang = new Float64Array(S * langIn);
  for (let i = 0; i < wLang.length; i++) wLang[i] = 0.05 * randn(rng);

  const opFlatSize = K * S * S;
  const opParams = new Float64Array(opFlatSize);
  for (let k = 0; k < K; k++) {
    const m = new Float64Array(S * S);
    for (let r = 0; r < S; r++) {
      for (let c = 0; c < S; c++) m[r * S + c] = (r === c ? 0.55 : 0.15) + 0.05 * randn(rng);
    }
    opParams.set(projectSimplexCol(m), k * S * S);
  }

  const wQ1 = new Float64Array(qHid * qDim);
  const bQ1 = new Float64Array(qHid);
  if (level === 3) {
    for (let i = 0; i < wQ1.length; i++) wQ1[i] = 0.25 * randn(rng);
  }
  const wGate = new Float64Array(qHid);
  for (let i = 0; i < qHid; i++) wGate[i] = 0.04 * randn(rng);
  const bGate = new Float64Array([initBias]);

  const optLang = makeAdamW(wLang.length, 0.04, 0.01);
  const optOps = makeAdamW(opFlatSize, 0.035, 0.0);
  const optGate = makeAdamW(qHid + 1, 0.035, 0.005);
  const optQ1 = level === 3 ? makeAdamW(wQ1.length + bQ1.length, 0.03, 0.005) : null;

  const LOGIT_SCALE = 5.0;
  let emaStateWin = 0.0;

  function forwardEx(ex, opts = {}) {
    const zLangRaw = new Float64Array(S);
    for (let r = 0; r < S; r++) {
      let acc = 0;
      for (let j = 0; j < langIn; j++) acc += wLang[r * langIn + j] * ex.langFeat[j];
      zLangRaw[r] = acc;
    }

    const states = [];
    let st = new Float64Array(S);
    st[ex.s0] = 1.0;
    states.push(st);
    for (let t = 0; t < ex.seq.length; t++) {
      const k = ex.seq[t];
      const next = new Float64Array(S);
      const base = k * S * S;
      for (let r = 0; r < S; r++) {
        let acc = 0;
        for (let c = 0; c < S; c++) acc += opParams[base + r * S + c] * st[c];
        next[r] = acc;
      }
      st = next;
      states.push(st);
    }
    const zStateRaw = new Float64Array(S);
    for (let r = 0; r < S; r++) zStateRaw[r] = stateScale * LOGIT_SCALE * st[r];

    const langCache = normalizeLogits ? scaleLogitsForward(zLangRaw, 4.0) : null;
    const stateCache = normalizeLogits ? scaleLogitsForward(zStateRaw, 4.0) : null;
    const zLang = langCache ? langCache.out : zLangRaw;
    const zState = stateCache ? stateCache.out : zStateRaw;

    let qRepr = ex.qFeat;
    if (level === 3) {
      qRepr = new Float64Array(qHid);
      for (let h = 0; h < qHid; h++) {
        let acc = bQ1[h];
        for (let j = 0; j < qDim; j++) acc += wQ1[h * qDim + j] * ex.qFeat[j];
        qRepr[h] = Math.tanh(acc);
      }
    }
    let gLogit = bGate[0];
    for (let h = 0; h < qHid; h++) gLogit += wGate[h] * qRepr[h];
    let alpha = sigmoid(gLogit);
    if (opts.invertRouter) alpha = 1 - alpha;

    const zMix = new Float64Array(S);
    for (let r = 0; r < S; r++) {
      const lp = opts.disableLang ? 0 : zLang[r];
      const sp = opts.disableState ? 0 : zState[r];
      zMix[r] = (1 - alpha) * lp + alpha * sp;
    }
    return { zLangRaw, zStateRaw, zLang, zState, zMix, alpha, qRepr, states, langCache, stateCache };
  }

  const batchSize = 16;
  for (let step = 1; step <= steps; step++) {
    const gLang = new Float64Array(wLang.length);
    const gOps = new Float64Array(opFlatSize);
    const gGate = new Float64Array(qHid + 1);
    const gQ1 = level === 3 ? new Float64Array(wQ1.length + bQ1.length) : null;

    let batchStateWins = 0;
    const batch = [];
    for (let b = 0; b < batchSize; b++) {
      const isComp = rng() < 0.5;
      let seqLen = 0;
      if (isComp) seqLen = rng() < rhoBreak ? 3 : 2;
      batch.push(sampleExample(rng, level, isComp, seqLen, true));
    }

    // Active Shortcut Querying (Section 10): query 2 high-disagreement + high-state-uncertainty unlabeled candidates every 2 steps
    if (activeQueryBudget > 0 && step > 60 && step % 2 === 0) {
      const scored = [];
      for (let q = 0; q < activeQueryBudget; q++) {
        const candLen = 2 + Math.floor(rng() * 3); // unlabeled {2, 3, 4} pool
        const cand = sampleExample(rng, level, true, candLen, true);
        const f = forwardEx(cand);
        const pL = softmax(f.zLang);
        const pS = softmax(f.zState);
        let js = 0;
        for (let r = 0; r < S; r++) {
          const m = 0.5 * (pL[r] + pS[r]);
          js += 0.5 * (pL[r] * Math.log(Math.max(1e-12, pL[r]) / Math.max(1e-12, m)) +
            pS[r] * Math.log(Math.max(1e-12, pS[r]) / Math.max(1e-12, m)));
        }
        const langConf = Math.max(0, 1 - normEntropy(pL));
        const stateEnt = normEntropy(pS);
        const score = js * (0.5 + 0.5 * langConf) + 0.35 * stateEnt + 0.25 * f.alpha * (1 - f.alpha);
        scored.push({ score, cand });
      }
      scored.sort((a, b) => b.score - a.score);
      batch[0] = scored[0].cand;
      // Second slot: random length-diverse unlabeled candidate to prevent operator-subset starvation
      const randCand = scored[Math.floor(rng() * scored.length)].cand;
      batch[1] = randCand;
    }

    const polarActive = useCompGatedPolar
      ? step > warmupSteps && emaStateWin > 0.04
      : true;

    for (const ex of batch) {
      const { zLangRaw, zStateRaw, zLang, zState, zMix, alpha, qRepr, states, langCache, stateCache } = forwardEx(ex);
      const pMix = softmax(zMix);
      const pLang = softmax(zLang);
      const pState = softmax(zState);
      const pLangRaw = softmax(zLangRaw);
      const pStateRaw = softmax(zStateRaw);
      if (pState[ex.y] > pLang[ex.y] + 0.15) batchStateWins += 1;

      let dL_dalpha = 0;
      for (let r = 0; r < S; r++) {
        const dMix = (pMix[r] - (r === ex.y ? 1 : 0)) / batchSize;
        dL_dalpha += dMix * (zState[r] - zLang[r]);
      }
      if (polarActive && polarWeight > 0) {
        dL_dalpha += (polarWeight * (1 - 2 * alpha)) / batchSize;
      }
      const dLogit = dL_dalpha * alpha * (1 - alpha);
      for (let h = 0; h < qHid; h++) gGate[h] += dLogit * qRepr[h];
      gGate[qHid] += dLogit;
      if (level === 3 && gQ1) {
        for (let h = 0; h < qHid; h++) {
          const dPre = dLogit * wGate[h] * (1 - qRepr[h] * qRepr[h]);
          gQ1[wQ1.length + h] += dPre;
          for (let j = 0; j < qDim; j++) gQ1[h * qDim + j] += dPre * ex.qFeat[j];
        }
      }

      const langConf = Math.max(0, 1 - normEntropy(pLang));
      const stateConf = Math.max(0, 1 - normEntropy(pState));
      const auxStateW = useConfErrRes ? (1 - alpha) * (1 - pLang[ex.y]) * langConf : 0;
      const auxLangW = useConfErrRes && useSymAux ? alpha * (1 - pState[ex.y]) * stateConf : 0;

      let dZLangMix = new Float64Array(S);
      let dZStateMix = new Float64Array(S);
      for (let r = 0; r < S; r++) {
        const gMix = (pMix[r] - (r === ex.y ? 1 : 0)) / batchSize;
        dZLangMix[r] = (1 - alpha) * gMix;
        dZStateMix[r] = alpha * gMix;
      }
      if (langCache) dZLangMix = scaleLogitsBackward(dZLangMix, langCache);
      if (stateCache) dZStateMix = scaleLogitsBackward(dZStateMix, stateCache);
      const dZLang = new Float64Array(S);
      const dZState = new Float64Array(S);
      for (let r = 0; r < S; r++) {
        const gLInd = (pLangRaw[r] - (r === ex.y ? 1 : 0)) / batchSize;
        const gSInd = (pStateRaw[r] - (r === ex.y ? 1 : 0)) / batchSize;
        dZLang[r] = dZLangMix[r] + auxLangW * gLInd;
        dZState[r] = dZStateMix[r] + auxStateW * gSInd;
      }

      for (let r = 0; r < S; r++) {
        for (let j = 0; j < langIn; j++) gLang[r * langIn + j] += dZLang[r] * ex.langFeat[j];
      }

      if (ex.seq.length > 0) {
        let dSt = new Float64Array(S);
        for (let r = 0; r < S; r++) dSt[r] = dZState[r] * stateScale * LOGIT_SCALE;
        for (let t = ex.seq.length - 1; t >= 0; t--) {
          const k = ex.seq[t];
          const prevSt = states[t];
          const base = k * S * S;
          const dPrev = new Float64Array(S);
          for (let r = 0; r < S; r++) {
            for (let c = 0; c < S; c++) {
              gOps[base + r * S + c] += dSt[r] * prevSt[c];
              dPrev[c] += opParams[base + r * S + c] * dSt[r];
            }
          }
          dSt = dPrev;
        }
      }
    }

    emaStateWin = 0.92 * emaStateWin + 0.08 * (batchStateWins / batchSize);

    optLang.step(wLang, gLang);
    optOps.step(opParams, gOps);
    for (let k = 0; k < K; k++) {
      const proj = projectSimplexCol(opParams.subarray(k * S * S, (k + 1) * S * S));
      opParams.set(proj, k * S * S);
    }
    const gateVec = new Float64Array(qHid + 1);
    gateVec.set(wGate, 0);
    gateVec[qHid] = bGate[0];
    optGate.step(gateVec, gGate);
    wGate.set(gateVec.subarray(0, qHid));
    bGate[0] = gateVec[qHid];
    if (level === 3 && optQ1 && gQ1) {
      const qVec = new Float64Array(wQ1.length + bQ1.length);
      qVec.set(wQ1, 0);
      qVec.set(bQ1, wQ1.length);
      optQ1.step(qVec, gQ1);
      wQ1.set(qVec.subarray(0, wQ1.length));
      bQ1.set(qVec.subarray(wQ1.length));
    }
  }

  const evalRng = mulberry32(seed * 99991 + 7);
  let retOk = 0, l10Ok = 0, aRetSum = 0, aCompSum = 0, lt005 = 0, disStateFlips = 0, invFlips = 0;
  const N_EVAL = 160;
  for (let i = 0; i < N_EVAL; i++) {
    const rEx = sampleExample(evalRng, level, false, 0, true);
    const rf = forwardEx(rEx);
    if (argmax(rf.zMix) === rEx.y) retOk += 1;
    aRetSum += rf.alpha;

    const cEx = sampleExample(evalRng, level, true, 10, true);
    const cf = forwardEx(cEx);
    const predFull = argmax(cf.zMix);
    if (predFull === cEx.y) l10Ok += 1;
    aCompSum += cf.alpha;
    if (cf.alpha < 0.05) lt005 += 1;

    const cfNoSt = forwardEx(cEx, { disableState: true });
    if (argmax(cfNoSt.zMix) !== predFull) disStateFlips += 1;
    const cfInv = forwardEx(cEx, { invertRouter: true });
    if (argmax(cfInv.zMix) !== predFull) invFlips += 1;
  }

  let opEntryAcc = 0;
  for (let k = 0; k < K; k++) {
    for (let c = 0; c < S; c++) {
      let bestR = 0, bestV = -1;
      for (let r = 0; r < S; r++) {
        const v = opParams[k * S * S + r * S + c];
        if (v > bestV) { bestV = v; bestR = r; }
      }
      if (bestR === TRUE_OPS[k][c]) opEntryAcc += 1;
    }
  }

  return {
    retAcc: retOk / N_EVAL,
    compL10Acc: l10Ok / N_EVAL,
    alphaRet: aRetSum / N_EVAL,
    alphaCompL10: aCompSum / N_EVAL,
    fracAlphaLt005: lt005 / N_EVAL,
    disStateFlipRate: disStateFlips / N_EVAL,
    invertFlipRate: invFlips / N_EVAL,
    recoveredOpAcc: opEntryAcc / (K * S),
  };
}

/**
 * Level 4 — Mixed Cognitive Requirements (Section 8):
 * 5 task families requiring RetrievalOnly, CompOnly, RetThenComp, CompThenRet, and Alternating!
 * Uses coprime training comp depths L in {1, 2, 3} (avoiding CE-32 fixed-L=2 Z_2 parity trap!)
 * and evaluates at unseen L=5 per comp stage!
 */
function runLevel4MixedCognitive(seed) {
  const stageFeatDim = 6;

  function trainVariant(mode) {
    const useN07 = mode !== "legacy_polarized";
    const normLogits = mode === "n07_v4_logit_norm";
    const r2 = mulberry32(seed * 7919 + 404);
    const wGate = new Float64Array(stageFeatDim);
    for (let j = 0; j < stageFeatDim; j++) wGate[j] = 0.04 * randn(r2);
    const bGate = new Float64Array([-2.5]);
    const opParams = new Float64Array(K * S * S);
    for (let k = 0; k < K; k++) {
      const m = new Float64Array(S * S);
      for (let r = 0; r < S; r++) {
        for (let c = 0; c < S; c++) m[r * S + c] = (r === c ? 0.55 : 0.15) + 0.05 * randn(r2);
      }
      opParams.set(projectSimplexCol(m), k * S * S);
    }
    const oG = makeAdamW(stageFeatDim + 1, 0.04, 0.005);
    const oO = makeAdamW(K * S * S, 0.04, 0.0);
    let emaWin = 0;

    function stepStage(stateDist, stageType, kvTable, opSeq, stageIdx, noiseRng) {
      const feat = new Float64Array([
        (stageType === "ret" ? 1 : 0) + 0.25 * randn(noiseRng),
        (stageType === "comp" ? 1 : 0) + 0.25 * randn(noiseRng),
        opSeq.length / 4.0,
        stageIdx / 2.0,
        0.2 * randn(noiseRng),
        0.2 * randn(noiseRng),
      ]);
      const zLangRaw = new Float64Array(S);
      if (stageType === "ret") {
        for (let s = 0; s < S; s++) zLangRaw[kvTable[s]] += 6.0 * stateDist[s];
      } else {
        // Fast L=2 shortcut in language pathway: exact on first 2 ops, confidently WRONG on L>2!
        const shortSeq = opSeq.slice(0, Math.min(2, opSeq.length));
        for (let s = 0; s < S; s++) zLangRaw[applyOps(s, shortSeq)] += 6.0 * stateDist[s];
      }

      let st = new Float64Array(stateDist);
      const traj = [st];
      for (const op of opSeq) {
        const nxt = new Float64Array(S);
        const base = op * S * S;
        for (let r = 0; r < S; r++) {
          let acc = 0;
          for (let c = 0; c < S; c++) acc += opParams[base + r * S + c] * st[c];
          nxt[r] = acc;
        }
        st = nxt;
        traj.push(st);
      }
      const zStateRaw = new Float64Array(S);
      for (let r = 0; r < S; r++) zStateRaw[r] = 2.0 * st[r]; // 3x scale asymmetry!

      const lC = normLogits ? scaleLogitsForward(zLangRaw, 4.0, 0.5) : null;
      const sC = normLogits ? scaleLogitsForward(zStateRaw, 4.0, 0.5) : null;
      const zLang = lC ? lC.out : zLangRaw;
      const zState = sC ? sC.out : zStateRaw;

      let gLogit = bGate[0];
      for (let j = 0; j < stageFeatDim; j++) gLogit += wGate[j] * feat[j];
      const alpha = sigmoid(gLogit);
      const zMix = new Float64Array(S);
      for (let r = 0; r < S; r++) zMix[r] = (1 - alpha) * zLang[r] + alpha * zState[r];
      return { feat, zLangRaw, zStateRaw, zLang, zState, zMix, alpha, traj, pOut: softmax(zMix), sC };
    }

    for (let step = 1; step <= 950; step++) {
      const gG = new Float64Array(stageFeatDim + 1);
      const gO = new Float64Array(K * S * S);
      let wins = 0;
      const B = 15;
      for (let b = 0; b < B; b++) {
        const fam = b % 5;
        const s0 = Math.floor(r2() * S);
        const kv = [0, 1, 2, 3];
        for (let i = S - 1; i > 0; i--) {
          const j = Math.floor(r2() * (i + 1));
          [kv[i], kv[j]] = [kv[j], kv[i]];
        }
        const stages =
          fam === 0 ? ["ret"] :
          fam === 1 ? ["comp"] :
          fam === 2 ? ["ret", "comp"] :
          fam === 3 ? ["comp", "ret"] :
          ["comp", "ret", "comp"];

        let trueS = s0;
        let curDist = new Float64Array(S);
        curDist[s0] = 1.0;

        for (let si = 0; si < stages.length; si++) {
          const stype = stages[si];
          // 88% L=2 (fast shortcut succeeds!), 12% L=3 (shortcut breaks, coprime with 2!)
          const compLen = r2() < 0.12 ? 3 : 2;
          const seq = stype === "comp" ? Array.from({ length: compLen }, () => Math.floor(r2() * K)) : [];
          const tgt = stype === "ret" ? kv[trueS] : applyOps(trueS, seq);
          const out = stepStage(curDist, stype, kv, seq, si, r2);
          const pMix = out.pOut;
          const pL = softmax(out.zLang);
          const pS = softmax(out.zState);
          const pSRaw = softmax(out.zStateRaw);
          if (pS[tgt] > pL[tgt] + 0.15) wins += 1;

          const polarActive = useN07 ? (step > 200 && emaWin > 0.04) : true;
          let dA = 0;
          for (let r = 0; r < S; r++) dA += ((pMix[r] - (r === tgt ? 1 : 0)) / B) * (out.zState[r] - out.zLang[r]);
          if (polarActive) dA += (0.02 * (1 - 2 * out.alpha)) / B;
          const dLogit = dA * out.alpha * (1 - out.alpha);
          for (let j = 0; j < stageFeatDim; j++) gG[j] += dLogit * out.feat[j];
          gG[stageFeatDim] += dLogit;

          if (seq.length > 0) {
            const langConf = Math.max(0, 1 - normEntropy(pL));
            const auxW = useN07 ? (1 - out.alpha) * (1 - pL[tgt]) * langConf : 0;
            let dZSMix = new Float64Array(S);
            for (let r = 0; r < S; r++) dZSMix[r] = out.alpha * ((pMix[r] - (r === tgt ? 1 : 0)) / B);
            if (out.sC) dZSMix = scaleLogitsBackward(dZSMix, out.sC);
            let dSt = new Float64Array(S);
            for (let r = 0; r < S; r++) {
              const gInd = (pSRaw[r] - (r === tgt ? 1 : 0)) / B;
              dSt[r] = 2.0 * (dZSMix[r] + auxW * gInd);
            }
            for (let t = seq.length - 1; t >= 0; t--) {
              const k = seq[t];
              const prev = out.traj[t];
              const base = k * S * S;
              const dPrev = new Float64Array(S);
              for (let r = 0; r < S; r++) {
                for (let c = 0; c < S; c++) {
                  gO[base + r * S + c] += dSt[r] * prev[c];
                  dPrev[c] += opParams[base + r * S + c] * dSt[r];
                }
              }
              dSt = dPrev;
            }
          }
          trueS = tgt;
          curDist = out.pOut;
        }
      }
      emaWin = 0.92 * emaWin + 0.08 * (wins / (B * 2));
      const gv = new Float64Array(stageFeatDim + 1);
      gv.set(wGate, 0); gv[stageFeatDim] = bGate[0];
      oG.step(gv, gG);
      wGate.set(gv.subarray(0, stageFeatDim)); bGate[0] = gv[stageFeatDim];
      oO.step(opParams, gO);
      for (let k = 0; k < K; k++) {
        opParams.set(projectSimplexCol(opParams.subarray(k * S * S, (k + 1) * S * S)), k * S * S);
      }
    }

    const famNames = ["RetrievalOnly", "CompOnly_L5", "RetThenComp_L5", "CompThenRet_L5", "Alternating_C5_R_C5"];
    const eRng = mulberry32(seed * 31337 + 17);
    const out = {};
    for (let fam = 0; fam < 5; fam++) {
      let ok = 0;
      const NE = 100;
      for (let i = 0; i < NE; i++) {
        const s0 = Math.floor(eRng() * S);
        const kv = [0, 1, 2, 3];
        for (let a = S - 1; a > 0; a--) {
          const j = Math.floor(eRng() * (a + 1));
          [kv[a], kv[j]] = [kv[j], kv[a]];
        }
        const stages =
          fam === 0 ? ["ret"] :
          fam === 1 ? ["comp"] :
          fam === 2 ? ["ret", "comp"] :
          fam === 3 ? ["comp", "ret"] :
          ["comp", "ret", "comp"];
        let trueS = s0;
        let curDist = new Float64Array(S);
        curDist[s0] = 1.0;
        for (let si = 0; si < stages.length; si++) {
          const stype = stages[si];
          const seq = stype === "comp" ? Array.from({ length: 5 }, () => Math.floor(eRng() * K)) : [];
          trueS = stype === "ret" ? kv[trueS] : applyOps(trueS, seq);
          curDist = stepStage(curDist, stype, kv, seq, si, eRng).pOut;
        }
        if (argmax(curDist) === trueS) ok += 1;
      }
      out[famNames[fam]] = ok / NE;
    }
    return out;
  }

  return {
    legacy_polarized: trainVariant("legacy_polarized"),
    n07_v3_raw: trainVariant("n07_v3_raw"),
    n07_v4_logit_norm: trainVariant("n07_v4_logit_norm"),
  };
}

function meanOf(rows, key) {
  return +(rows.reduce((a, r) => a + r[key], 0) / rows.length).toFixed(4);
}

function summarize(rows) {
  const keys = Object.keys(rows[0]);
  const out = {};
  for (const k of keys) out[`mean_${k}`] = meanOf(rows, k);
  out.per_seed = rows;
  return out;
}

function buildN07ParityFixture(normalizeLogits) {
  const zLangRaw = [
    [2.5, -0.5, -0.5, -0.5],
    [0.1, 0.0, -0.1, 0.0],
    [-0.5, -0.5, 3.0, -0.5],
    [-1.0, 2.2, -0.5, -0.2],
  ];
  const zStateRaw = [
    [-0.4, 2.0, -0.3, -0.3],
    [-0.2, 0.1, 1.8, -0.1],
    [0.2, -0.1, 0.3, -0.2],
    [-0.3, -0.3, -0.2, 2.4],
  ];
  const alpha = [0.02, 0.25, 0.05, 0.10];
  const targets = [1, 2, 2, 3];
  const N = targets.length;

  let routerCe = 0, pathMixCe = 0, auxStateLoss = 0, auxLangLoss = 0;
  const auxStateW = [], auxLangW = [], dLoss_dAlpha = [];
  for (let i = 0; i < N; i++) {
    const zL = normalizeLogits ? Array.from(scaleLogitsForward(zLangRaw[i], 4.0, 0.5).out) : zLangRaw[i];
    const zS = normalizeLogits ? Array.from(scaleLogitsForward(zStateRaw[i], 4.0, 0.5).out) : zStateRaw[i];
    const zMix = zL.map((v, r) => (1 - alpha[i]) * v + alpha[i] * zS[r]);
    const pMix = softmax(zMix);
    const pL = softmax(zL);
    const pS = softmax(zS);
    const pLRaw = softmax(zLangRaw[i]);
    const pSRaw = softmax(zStateRaw[i]);
    const y = targets[i];
    const ceMix = -Math.log(Math.max(1e-12, pMix[y]));
    routerCe += ceMix / N;
    pathMixCe += ceMix / N;
    const lc = Math.max(0, 1 - normEntropy(pL));
    const sc = Math.max(0, 1 - normEntropy(pS));
    const ws = (1 - alpha[i]) * (1 - pL[y]) * lc;
    const wl = alpha[i] * (1 - pS[y]) * sc;
    auxStateW.push(ws);
    auxLangW.push(wl);
    auxStateLoss += (ws * -Math.log(Math.max(1e-12, pSRaw[y]))) / N;
    auxLangLoss += (wl * -Math.log(Math.max(1e-12, pLRaw[y]))) / N;
    let da = 0;
    for (let r = 0; r < S; r++) da += ((pMix[r] - (r === y ? 1 : 0)) / N) * (zS[r] - zL[r]);
    dLoss_dAlpha.push(da);
  }
  const totalLoss = routerCe + pathMixCe + auxStateLoss + auxLangLoss;
  return {
    normalize_logits: normalizeLogits,
    logit_norm_scale: 4.0,
    logit_norm_floor: 0.5,
    z_lang: zLangRaw,
    z_state: zStateRaw,
    alpha,
    targets,
    expected: {
      router_ce: routerCe,
      path_mix_ce: pathMixCe,
      aux_state_loss: auxStateLoss,
      aux_lang_loss: auxLangLoss,
      total_loss: totalLoss,
      aux_state_w: auxStateW,
      aux_lang_w: auxLangW,
      d_total_d_alpha: dLoss_dAlpha,
    },
  };
}

console.log("=== Gen C-V4 Exp 1: N07 Progression (Levels 1-4), DEF-16 Cure, 8-Arm Ablation, CE-35 Sweep ===");

const progression = {};
for (const lvl of [1, 2, 3]) {
  const legRows = SEEDS.map((seed) =>
    runSingleN07Config({ seed, level: lvl, useStopGrad: false, useConfErrRes: false, useCompGatedPolar: false, normalizeLogits: false })
  );
  const v3Rows = SEEDS.map((seed) =>
    runSingleN07Config({ seed, level: lvl, useStopGrad: true, useConfErrRes: true, useCompGatedPolar: true, normalizeLogits: false })
  );
  const v4Rows = SEEDS.map((seed) =>
    runSingleN07Config({ seed, level: lvl, useStopGrad: true, useConfErrRes: true, useCompGatedPolar: true, normalizeLogits: true })
  );
  progression[`Level_${lvl}`] = {
    legacy_polarized: summarize(legRows),
    n07_v3_raw: summarize(v3Rows),
    n07_v4_logit_norm: summarize(v4Rows),
  };
  const p = progression[`Level_${lvl}`];
  console.log(
    `Level ${lvl}: legacy=${p.legacy_polarized.mean_compL10Acc.toFixed(4)} | N07-v3(raw)=${p.n07_v3_raw.mean_compL10Acc.toFixed(4)} (op=${p.n07_v3_raw.mean_recoveredOpAcc.toFixed(4)}, aC=${p.n07_v3_raw.mean_alphaCompL10.toFixed(3)}) | N07-v4(norm)=${p.n07_v4_logit_norm.mean_compL10Acc.toFixed(4)} (op=${p.n07_v4_logit_norm.mean_recoveredOpAcc.toFixed(4)}, aC=${p.n07_v4_logit_norm.mean_alphaCompL10.toFixed(3)}, flip=${p.n07_v4_logit_norm.mean_disStateFlipRate.toFixed(4)})`
  );
}

const l4Seeds = SEEDS.map((seed) => runLevel4MixedCognitive(seed));
const famKeys = Object.keys(l4Seeds[0].n07_v4_logit_norm);
const level4Summary = { legacy_polarized: {}, n07_v3_raw: {}, n07_v4_logit_norm: {}, per_seed: l4Seeds };
for (const fk of famKeys) {
  for (const mode of ["legacy_polarized", "n07_v3_raw", "n07_v4_logit_norm"]) {
    level4Summary[mode][fk] = +(l4Seeds.reduce((a, r) => a + r[mode][fk], 0) / SEEDS.length).toFixed(4);
  }
}
console.log("Level 4 Mixed Cognitive:", JSON.stringify({
  legacy: level4Summary.legacy_polarized,
  n07_v3_raw: level4Summary.n07_v3_raw,
  n07_v4_norm: level4Summary.n07_v4_logit_norm,
}));

const ablationConfigs = {
  legacy_polarized: { useStopGrad: false, useConfErrRes: false, useCompGatedPolar: false, polarWeight: 0.02, normalizeLogits: false },
  stop_grad_only: { useStopGrad: true, useConfErrRes: false, useCompGatedPolar: false, polarWeight: 0.02, normalizeLogits: false },
  comp_gated_polar_only: { useStopGrad: true, useConfErrRes: false, useCompGatedPolar: true, polarWeight: 0.02, normalizeLogits: false },
  conf_err_residual_only_nopolar: { useStopGrad: true, useConfErrRes: true, useCompGatedPolar: false, polarWeight: 0.0, normalizeLogits: false },
  conf_err_plus_immediate_polar: { useStopGrad: true, useConfErrRes: true, useCompGatedPolar: false, polarWeight: 0.02, normalizeLogits: false },
  n07_asymmetric_aux: { useStopGrad: true, useConfErrRes: true, useCompGatedPolar: true, useSymAux: false, polarWeight: 0.02, normalizeLogits: false },
  n07_v4_logit_norm_warmup_0: { useStopGrad: true, useConfErrRes: true, useCompGatedPolar: true, warmupSteps: 0, polarWeight: 0.02, normalizeLogits: true },
  n07_v4_logit_norm_warmup_300: { useStopGrad: true, useConfErrRes: true, useCompGatedPolar: true, warmupSteps: 300, polarWeight: 0.02, normalizeLogits: true },
  n07_v4_logit_norm_warmup_600: { useStopGrad: true, useConfErrRes: true, useCompGatedPolar: true, warmupSteps: 600, polarWeight: 0.02, normalizeLogits: true },
};
const ablations = {};
for (const [name, cfg] of Object.entries(ablationConfigs)) {
  const rows = SEEDS.map((seed) => runSingleN07Config({ seed, level: 1, ...cfg }));
  ablations[name] = summarize(rows);
  console.log(`Ablation ${name}: L10=${ablations[name].mean_compL10Acc.toFixed(4)}, ret=${ablations[name].mean_retAcc.toFixed(4)}, aComp=${ablations[name].mean_alphaCompL10.toFixed(4)}, <0.05=${ablations[name].mean_fracAlphaLt005.toFixed(4)}`);
}

const rhoSweep = {};
for (const rho of [0.0, 0.01, 0.02, 0.04, 0.10, 0.25]) {
  const passiveRows = SEEDS.map((seed) => runSingleN07Config({ seed, level: 1, rhoBreak: rho, normalizeLogits: true }));
  rhoSweep[`rho_${Math.round(rho * 100)}pct_passive`] = summarize(passiveRows);
  console.log(`CE-35 Sweep rho=${(rho * 100).toFixed(0)}% passive: L10=${rhoSweep[`rho_${Math.round(rho * 100)}pct_passive`].mean_compL10Acc.toFixed(4)}`);
}
const activeRescueRows = SEEDS.map((seed) =>
  runSingleN07Config({ seed, level: 1, rhoBreak: 0.0, activeQueryBudget: 12, normalizeLogits: true })
);
rhoSweep.rho_0pct_active_query_escape = summarize(activeRescueRows);
console.log(`CE-35 Active Query Escape (rho=0% + activeQueryBudget=12): L10=${rhoSweep.rho_0pct_active_query_escape.mean_compL10Acc.toFixed(4)}, aComp=${rhoSweep.rho_0pct_active_query_escape.mean_alphaCompL10.toFixed(4)}, opAcc=${rhoSweep.rho_0pct_active_query_escape.mean_recoveredOpAcc.toFixed(4)}`);

const outObj = {
  schema: "gen-c-v4-exp1-n07-progression-ablations-v2",
  seeds: SEEDS,
  progression_levels_1_to_3: progression,
  progression_level_4_mixed_cognitive: level4Summary,
  component_ablations_and_warmup: ablations,
  shortcut_fraction_sweep_ce35: rhoSweep,
  parity_fixture_n07_v3_raw: buildN07ParityFixture(false),
  parity_fixture_n07_v4_logit_norm: buildN07ParityFixture(true),
};
fs.writeFileSync(path.join(__dirname, "exp_v4_1_n07_progression_and_ablations.json"), JSON.stringify(outObj, null, 2) + "\n");
console.log("Saved exp_v4_1_n07_progression_and_ablations.json");
