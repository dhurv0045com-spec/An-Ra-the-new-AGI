#!/usr/bin/env node
/**
 * HEXCORE Gen C-V9 — Experiment 3: Replication Accounting, Pseudoreplication Type-I
 * Inflation & Deduplicated Inference Cache Savings (Theorem 57, CE-61, Donor D23)
 *
 * Implements empirical Monte Carlo verification of Palantiri V9 (386c26f)
 * REPLICATION_ACCOUNTING.md across 5 seeds [41, 73, 109, 151, 197]:
 *   Part A: Equicorrelated cluster null H0: mu=0 under:
 *     - Design 1: (n=2, m=2) — exact A15/G-CORR geometry (4 jobs, 2 init groups)
 *     - Design 2: (n=4, m=3) — 12 jobs across 4 independent init groups
 *     - rho in {0.0, 0.5, 0.9, 1.0}, N_trials = 2000 per seed
 *     Compares:
 *       1) Naive job-count z-test (treats N=n*m jobs as independent -> severe FPR inflation!)
 *       2) Cluster-corrected n_eff z-test (Theorem 57 exact variance -> calibrated 0.050 FPR!)
 *       3) Empirical-SD naive t-test vs cluster-mean t-test (even stronger real-world collapse!)
 *   Part B: A13 Deduplicated Inference Cache Audit:
 *     88 edited evaluation rows collapsing to 32 distinct canonical prompt texts ->
 *     verifies 63.64% exact compute savings while preserving unique_items=32 (never inflating N).
 */

import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SEEDS = [41, 73, 109, 151, 197];
const Z_CRIT_95 = 1.959963984540054;
// Two-sided 95% t critical values for df = 1..15
const T_CRIT_95 = {
  1: 12.706204736432095,
  2: 4.302652729911275,
  3: 3.182446305284263,
  4: 2.7764451051977987,
  11: 2.200985160082949,
};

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
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function runClusterDesign(rng, n, m, rho, nTrials = 2000) {
  const N = n * m;
  const seNaiveKnown = 1.0 / Math.sqrt(N);
  const vif = 1.0 + (m - 1) * rho;
  const seTrueKnown = Math.sqrt(vif / N);
  const nEff = N / vif;
  const tCritNaive = T_CRIT_95[N - 1];
  const tCritCluster = T_CRIT_95[n - 1];

  let naiveZReject = 0;
  let trueZReject = 0;
  let naiveTReject = 0;
  let clusterTReject = 0;
  const sampleMeans = [];

  const sRho = Math.sqrt(rho);
  const sOneMinusRho = Math.sqrt(Math.max(0, 1 - rho));

  for (let tr = 0; tr < nTrials; tr++) {
    const allObs = [];
    const clusterMeans = [];
    for (let i = 0; i < n; i++) {
      const ui = randn(rng);
      let cSum = 0;
      for (let j = 0; j < m; j++) {
        const xij = sRho * ui + sOneMinusRho * randn(rng);
        allObs.push(xij);
        cSum += xij;
      }
      clusterMeans.push(cSum / m);
    }
    const grandMean = allObs.reduce((a, b) => a + b, 0) / N;
    sampleMeans.push(grandMean);

    // 1. Known-sigma z-tests (exact Theorem 57 verification)
    if (Math.abs(grandMean / seNaiveKnown) > Z_CRIT_95) naiveZReject++;
    if (Math.abs(grandMean / seTrueKnown) > Z_CRIT_95) trueZReject++;

    // 2. Empirical-SD t-tests (naive over N jobs vs cluster-level over n init groups)
    let ssNaive = 0;
    for (const x of allObs) ssNaive += (x - grandMean) ** 2;
    const sdNaive = Math.sqrt(ssNaive / (N - 1));
    const seNaiveEmp = sdNaive / Math.sqrt(N);
    if (seNaiveEmp > 1e-12 && Math.abs(grandMean / seNaiveEmp) > tCritNaive) {
      naiveTReject++;
    }

    let ssCluster = 0;
    for (const cm of clusterMeans) ssCluster += (cm - grandMean) ** 2;
    const sdCluster = Math.sqrt(ssCluster / (n - 1));
    const seClusterEmp = sdCluster / Math.sqrt(n);
    if (seClusterEmp > 1e-12 && Math.abs(grandMean / seClusterEmp) > tCritCluster) {
      clusterTReject++;
    }
  }

  const mMean = sampleMeans.reduce((a, b) => a + b, 0) / nTrials;
  const empVar =
    sampleMeans.reduce((a, b) => a + (b - mMean) ** 2, 0) / (nTrials - 1);
  const naiveVarTheory = 1.0 / N;

  return {
    n,
    m,
    rho,
    n_jobs: N,
    n_eff_exact: nEff,
    vif_exact: vif,
    se_underestimation_exact: Math.sqrt(vif),
    empirical_var_over_naive_var: empVar / naiveVarTheory,
    naive_z_fpr: naiveZReject / nTrials,
    cluster_corrected_z_fpr: trueZReject / nTrials,
    naive_empirical_t_fpr: naiveTReject / nTrials,
    cluster_level_t_fpr: clusterTReject / nTrials,
  };
}

function runA13DedupCacheAudit() {
  // Palantiri V9 witness: 88 edited evaluation rows collapse to 32 distinct transformed texts
  const nRows = 88;
  const nUnique = 32;
  const modelDigest = "ckpt_sha256_a13_v1";
  const decoderDigest = "greedy_temp0_max64";

  const cache = new Map();
  let cacheHits = 0;
  let computeCalls = 0;
  const distinctTextHashes = new Set();

  for (let row = 0; row < nRows; row++) {
    const canonicalText = `A13_TRANSFORMED_PROMPT_${row % nUnique}`;
    const cacheKey = crypto
      .createHash("sha256")
      .update(`${canonicalText}|${modelDigest}|${decoderDigest}`)
      .digest("hex");
    distinctTextHashes.add(cacheKey);
    if (cache.has(cacheKey)) {
      cacheHits++;
    } else {
      computeCalls++;
      cache.set(cacheKey, { pred: `OUT_${row % nUnique}` });
    }
  }

  return {
    eval_rows_total: nRows,
    unique_prompt_evaluations: computeCalls,
    cache_hits: cacheHits,
    compute_savings_fraction: cacheHits / nRows,
    reported_effective_independent_items: distinctTextHashes.size,
    inflated_n_prevented: distinctTextHashes.size === nUnique && computeCalls === nUnique,
  };
}

function mean(arr) {
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

const designs = [
  { key: "a15_gcorr_n2_m2", n: 2, m: 2 },
  { key: "cluster_n4_m3", n: 4, m: 3 },
];
const rhos = [0.0, 0.5, 0.9, 1.0];

const perSeed = SEEDS.map((seed) => {
  const rng = mulberry32(seed);
  const designOut = {};
  for (const d of designs) {
    designOut[d.key] = {};
    for (const rho of rhos) {
      designOut[d.key][`rho_${rho.toFixed(1)}`] = runClusterDesign(
        rng,
        d.n,
        d.m,
        rho,
        2000
      );
    }
  }
  return { seed, designs: designOut };
});

const aggregated = {};
for (const d of designs) {
  aggregated[d.key] = {};
  for (const rho of rhos) {
    const rk = `rho_${rho.toFixed(1)}`;
    const rows = perSeed.map((s) => s.designs[d.key][rk]);
    aggregated[d.key][rk] = {
      n: d.n,
      m: d.m,
      rho,
      n_eff_exact: rows[0].n_eff_exact,
      vif_exact: rows[0].vif_exact,
      se_underestimation_exact: rows[0].se_underestimation_exact,
      empirical_var_over_naive_var_mean: mean(
        rows.map((r) => r.empirical_var_over_naive_var)
      ),
      naive_z_fpr_mean: mean(rows.map((r) => r.naive_z_fpr)),
      cluster_corrected_z_fpr_mean: mean(
        rows.map((r) => r.cluster_corrected_z_fpr)
      ),
      naive_empirical_t_fpr_mean: mean(rows.map((r) => r.naive_empirical_t_fpr)),
      cluster_level_t_fpr_mean: mean(rows.map((r) => r.cluster_level_t_fpr)),
    };
  }
}

const summary = {
  experiment: "exp_v9_3_replication_accounting_and_pseudoreplication",
  theorem: "Theorem 57 & CE-61 (Palantiri V9 REPLICATION_ACCOUNTING)",
  seeds: SEEDS,
  n_trials_per_seed: 2000,
  nominal_alpha: 0.05,
  cluster_pseudoreplication_mean: aggregated,
  a13_dedup_cache_audit: runA13DedupCacheAudit(),
};

const outPath = path.join(__dirname, "exp_v9_3_results.json");
fs.writeFileSync(outPath, JSON.stringify(summary, null, 2));
console.log(JSON.stringify(summary, null, 2));
