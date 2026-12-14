# GAUNTLET v3.0 Production Qualification Report

**Campaign ID:** `gauntlet-v3-abb6e43221` | **Engine:** `GAUNTLET_ENGINE_VERSION = 3.0.0` | **Benchmark:** `gauntlet-v3.2-anchor` | **Core Contract:** `2.0.0` | **Scorer:** `gauntlet-scorer-v2.1`

## 1. Real Archive Qualification & Verification Results
All three owner FULL archives (`ELENDRIL_V91_FULL.zip`, `ELENDRIL_V9_FULL.zip`, `ELENDRIL_V8_X9A_FULL (1).zip`) were inspected on CPU (`devices_used = ["cpu"]`, `gpu_profile_status = "GPU_RUNTIME_UNMEASURED_ON_CPU_HOST"`, `training_launched = false`):
- **Checkpoints inventoried:** `256` (`V9.1`: `92`, `V9`: `110`, `X9A`: `54`) -> `251` distinct parameter hashes, `5` exact weight duplicates detected.
- **Models hydrated & benchmarked locally on CPU:** `20` representative models (`13` V9.1 across matched seeds `223, 251, 277`, `2` V9 on seed `109`, `5` X9A on seed `19`) in `839.96s` without timeouts, with `231` remaining obligations recorded transparently in `EVALUATION_OBLIGATIONS.json`.
- **Ranking Gate:** `COHORT_INCOMPLETE_NO_ARCHITECTURE_RANKING` (`20 / 251` unique parameter hashes evaluated; zero GPU claims fabricated from CPU execution).

## 2. Empirical Highlights Observed on `v3_decision_fresh_v2` (`fresh_unseen` Split)
*Note: `fresh_unseen` metrics on novel unseen stakes (`0` duplicate parents/prompts) are strictly separated from `seen_contrast` diagnostics.*
- **Engineered Reference Ceilings & Baselines (`fresh_unseen`):** `exact_bellman_oracle` = `1.000` joint (`0.00c` regret); `fee_below_prize_rule` = `0.250` joint (`11.97c`); `always_abstain` = `0.000` joint (`50.70c`); `always_answer_a` = `0.000` joint (`88.38c`).
- **V9.1 Matched Multi-Seed Treatment Deltas (`n_seeds = 3`, 60 paired parents, `conf = LOW`):**
  - `core:value` vs `core:numeric`: paired fresh joint accuracy delta `+0.033` (`core-value-223` `0.400`, `core-value-251` `0.200`, `core-value-277` `0.200` vs `core-numeric-223` `0.050`, `core-numeric-251` `0.400`, `core-numeric-277` `0.250`), with trade-offs of `-0.100` abstain recall and `+4.96c` mean regret. Notice `core-value-251` scored `0.750` on `seen_contrast` vs `0.200` on `fresh_unseen`, demonstrating why split separation is mandatory.
  - `core:byte_value` vs `core:numeric`: paired fresh joint accuracy delta `-0.083` (`core-byte_value-223` `0.050`, `core-byte_value-251` `0.300`, `core-byte_value-277` `0.100`) and `+3.36c` mean regret.
  - `core:raw` (`seeds 223, 251`): `0.000` / `0.050` fresh joint, `113.50c` / `99.54c` regret, `0.550` / `0.583` format flip rate.
- **Causal Numeric-Branch Mute + Norm-Matched Sham Control (`CAUSAL_EVIDENCE.json`, `fresh_unseen`):**
  - Across `6` non-sham V9.1 checkpoints (`FINDING-017`), numeric muting yielded mean action flip rate `0.421` and mean joint drop `+0.200` vs norm-matched random sham flip rate `0.417` (`core-value-223`: `0.700` flip / `+0.300` drop vs sham `0.650`; `core-numeric-251`: `0.525` flip / `+0.350` drop vs sham `0.625`; `core-sham-223` & `core-sham-251`: `0.000` flip / `0.000` drop).
  - *Repaired Capability Semantics:* This audit is stored strictly under `mechanism_dependence_audit`; V9/V9.1 4-action classification heads keep `internal_computation = UNSUPPORTED` (`None`) on `CAPABILITY_PROFILES.json`.
- **X9A Native GAUNTLET (`smoke`) + Generative Ladders (`v3_comp_reuse_ladder_v2` & `v3_fewshot_ladder_v2`, `n = 5`):**
  - `100`-case compositional ladder: `mean_acc = 0.040` (best `0.060` on `X9A_DISC_A05-Sham_S9_19`, `0.050` on `A13` and `A15-AdamW`, `0.040` on `A02`, `0.000` on `A01`).
  - `100`-case multi-control few-shot ladder: `unrestricted = 0.008` (max `0.020`) vs `constrained = 0.080` (max `0.110`), isolating output formatting/support bottlenecks (`FINDING-018`).
  - Native `GAUNTLET` suite (`smoke` on CPU): `verified = True` with `mean_native_cognitive_profile = 0.0` (`MEASURED_ZERO`, explicitly separate from `N/A` / `UNSUPPORTED` on V9/V9.1).

## 3. Open Limitations & Next Required Run
1. `231 / 251` unique parameter hashes remain in `EVALUATION_OBLIGATIONS.json`; multi-seed contrasts on `< 3` shared seeds suppress bootstrap CIs (`SUPPRESSED_BELOW_MIN_SEEDS`), and architecture ranking stays blocked until GPU cohort completion.
2. GPU memory and CUDA dual-device throughput remain unmeasured (`GPU_RUNTIME_UNMEASURED_ON_CPU_HOST`) until owner-authorized execution in `notebooks/GAUNTLET_V3_KNOWLEDGE_EXTRACTION_KAGGLE.ipynb`.
3. `V9.1` 4-action heads only expose Step-1 VOI logits; closed-loop Step-2 post-observation revision requires X9A or generative V9/V10 architectures.
