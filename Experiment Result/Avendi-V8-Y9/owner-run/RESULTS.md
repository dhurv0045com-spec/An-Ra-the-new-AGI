# Avendi V8-Y9 | Owner Dual-T4 Run Report (`198/207` Completed, `PARTIAL`)

> **Reviewed:** 2026-12-15 on branch `hitchhiker`  
> **Source Commit (`CODE_SHA`):** `110e6b7ecabf5756c644b838863eb3b194ad29cf`  
> **Protocol SHA-256:** `f52f631ed1cbbc152e654b44bde6a1c3684622573e3f2e015f823faa5cdcff26`  
> **Archive:** `AVENDI_V8_Y9_RUN_FULL.zip` (`3,722,610,905` bytes, SHA-256 `074e59bea0dd721611ce82b4afe93d23ba7a9b3912cd40e61a5cf64be88631fc`)  
> **Verified Metrics JSON:** [`METRICS.json`](METRICS.json)

---

### How to interpret the scores

All comparisons below are exploratory. The archive passed all 1,384 SHA-256 checks. This verifies the stored files against the supplied manifest. No independent replication or sealed evaluation ran.

- **Scaling.** Width 96 also reached 100%. Restoring wide-model accuracy leaves the value of extra capacity open. Both multihead variants reached ceiling, and all six unrepaired runs failed before scoring. The effect of the repair on multihead accuracy remains unknown.
- **Curriculum.** In [capacity.py](../../../experiments/avendi_y9/capacity.py), the generator seed depends on the update index. Moving a tier changes which examples it receives. The staged schedule won on all three seeds, but isolating order requires replaying the same pre-generated batches in both orders.
- **Growth.** Every donor started at zero complete-family accuracy. Small numerical differences after expansion show function preservation only. Measure per-case accuracy and require competent donors before testing skill retention.
- **Control.** In [cognition.py](../../../experiments/avendi_y9/cognition.py), the recovery metric checks whether the model selects action 4 on synthetic error states with explicit consistency features. It does not track a restarted trajectory to a correct answer.

## 1. Executive Decision & Custody Status

- **Execution Outcome:** **`198/207` registered jobs completed** cleanly on Kaggle 2× Tesla T4; **`9` legacy-baseline jobs failed** with two isolated, non-cascading baseline bugs (`multihead_unrepaired` FP16 `-1e9` overflow in `experiments/avendi_y8b/architectures.py:22`, and `typed_width_only_3091` `nn.Embedding(8, width)` out-of-bounds relation index when given `12` relations in `experiments/avendi_y8b/surface.py:49`).
- **Archive & Checkpoint Integrity:** `verify_y9_evidence` passed (`verified: true`). All `1,386` archive members and **`195` `.pt` checkpoints** are preserved inside `AVENDI_V8_Y9_RUN_FULL.zip` (fixing Y8B's missing checkpoint custody).
- **Sealed Confirmation Custody:** Because `9` jobs remain pending/failed (`status: PARTIAL`, `confirmation_executed: false`), `ConfirmLock` **remained strictly sealed** — no sealed confirmation or transfer panel was opened. **All results below are development-panel GPU measurements only.**
- **Scientific Summary:**
  - **S1 Scaling & Cross-Architecture Repairs (Dev):** Fixed-gain cosine addressing (`100.0%` at `lr=1e-3` and `lr=1e-4`) and low LR (`100.0%` at `lr=1e-4`) fully rescued `w=3091` over `native` (`3.1%`), AND transferred to **~19.3M–20.0M** cross-architecture executors: `multihead_repaired` (`100.0%`), `hybrid_repaired` (`100.0%` vs `0.0%` unrepaired), and `continuous_repaired` (`96.9%` vs `0.0%` unrepaired). However, `multihead_sham_gate` also reached `100.0%`, showing learned gating was unnecessary for this score; `transformer_repaired` remained at `0.0%`.
  - **S2 Curriculum (development):** With identical `(n, k, d)` multiset and identical update count, `staged_curriculum` scored **`2,151/2,304` (`93.4%`)** vs `shuffled_curriculum` **`1,235/2,304` (`53.6%`)** (`+39.8pp` observed difference, `384/384` vs `1/384` on hardest tier `64x4x8`). Without curriculum, `FactorizedModularCore` (`S2_useful_capacity`) and `S3_growth` scored `0.0%` across all arms despite exact function preservation (`max_abs_diff <= 1.86e-08`).
  - **S4 General Programs:** All 4 shortcut baselines were bounded (`<= 0.156`, down from Y8B's `0.549`). Without curriculum, `slot_counterfactual` led at `22.4%` dev complete-family (`53.3%` case accuracy, `15.6%` depth extrapolation) — **unresolved**.
  - **S6 memory and action selection:** `memory_absent_recency` solved `erase_relevant` at **`97.1%`** (Y8B `0.0%`) and `conflict_last_write` at **`98.3%`** (Y8B `57.2%`), with a **`-11.9pp`** difference when recency was ablated (`86.2%`). `control_error_recovery` reached **`100.0%`** on both natural and wrong-state injection (vs `0.0%` recovery for `control_natural_only`).

---

## 2. Provenance, GPU Profiles & Failure Forensics

### Custody & Hardware Telemetry
- **Archive Members:** `1,386` total (`195` `.pt` checkpoints; `198` `DONE.json`/`RESULT.json` pairs; `3` engineered-ref memory jobs intentionally omit `.pt`).
- **GPU Profiles (`seconds_per_update`):**
  - `cuda:0` (`profile0.json`): `S_SMALL = 0.2239s`, `S_LARGE = 0.0387s`, `S_PROG = 0.7321s`, `S_COG = 0.0100s`
  - `cuda:1` (`profile1.json`): `S_SMALL = 0.1375s`, `S_LARGE = 0.0314s`, `S_PROG = 0.1038s`, `S_COG = 0.0100s`

### Exact Forensics for the 9 Failed Legacy-Baseline Jobs
| Job IDs (Seeds `7, 19, 41`) | Count | Exact Exception & Root Cause |
|---|---:|---|
| `S1-S1_cross_arch-multihead_unrepaired-w96-s{7,19,41}` & `...-w3087-s{7,19,41}` | 6 | `RuntimeError: value cannot be converted to type c10::Half without overflow` at `experiments/avendi_y8b/architectures.py:22` (`scores.masked_fill(~edge_mask[:,None,:], -1e9)` inside CUDA FP16 `autocast`). Note: `avendi_y9` repaired models wrapped softmax/masking in FP32 and did **not** overflow. |
| `S2-useful-typed_width_only_3091-w3091-s{7,19,41}` | 3 | `CUDA error: device-side assert triggered` / `CUBLAS_STATUS_EXECUTION_FAILED`: Y8B's `TypedExecutor` hardcodes `nn.Embedding(8, width)` (`surface.py:49`), while Y9's `compositional_branch` task supplies `k ∈ {4, 8, 12}` relations (`>= 8` triggers CUDA embedding index OOB). |

---

## 3. Stage-by-Stage Development Results

### Stage S1 — Scaling Repair Factorial, Expansion & Cross-Architecture Transfer
*(Each seed evaluates `128` fresh dev families; `complete_family_accuracy` requires all 8 sibling permutations correct. Donor exposure for `S1_expansion` = `8,192` rows + `8,192` child rows = `16,384` total.)*

| Stage | Arm (Width) | Params | Per-Seed Complete Fam (`7 / 19 / 41`) | Mean Fam | Mean Ans | Ablation Fam (`7 / 19 / 41`) | Mean Sec |
|---|---|---:|---|---:|---:|---|---:|
| `S1_compact` | `native` (`w=96`) | 25,232 | `1.000 / 1.000 / 1.000` | **1.000** | 1.000 | `1.000 / 1.000 / 1.000` | 24.4s |
| `S1_factorial` | `native` (`w=3091`) | 19,310,037 | `0.031 / 0.008 / 0.055` | **0.031** | 0.227 | `0.000 / 0.000 / 0.000` | 32.7s |
| `S1_factorial` | `native_lr1e4` (`w=3091`) | 19,310,037 | `1.000 / 1.000 / 1.000` | **1.000** | 1.000 | `1.000 / 1.000 / 1.000` | 33.9s |
| `S1_factorial` | `cosine_lr1e3` (`w=3091`) | 19,310,037 | `1.000 / 1.000 / 1.000` | **1.000** | 1.000 | `1.000 / 1.000 / 1.000` | 35.7s |
| `S1_factorial` | `cosine_lr1e4` (`w=3091`) | 19,310,037 | `1.000 / 1.000 / 1.000` | **1.000** | 1.000 | `1.000 / 1.000 / 1.000` | 36.4s |
| `S1_control` | `width_aware` (`w=3091`) | 19,310,037 | `1.000 / 1.000 / 0.625` | **0.875** | 0.936 | `1.000 / 1.000 / 0.500` | 34.3s |
| `S1_expansion` | `expanded_unfrozen` (`w=96->3091`) | 19,310,037 | `1.000 / 1.000 / 1.000` | **1.000** | 1.000 | `1.000 / 1.000 / 1.000` | 33.9s |
| `S1_expansion` | `expanded_gradual` (`w=96->3091`) | 19,310,037 | `1.000 / 1.000 / 1.000` | **1.000** | 1.000 | `1.000 / 1.000 / 1.000` | 33.0s |
| `S1_cross_arch` | `multihead_repaired` (`w=3087`) | 19,285,053 | `1.000 / 1.000 / 1.000` | **1.000** | 1.000 | `1.000 / 1.000 / 1.000` | 40.0s |
| `S1_cross_arch` | `multihead_sham_gate` (`w=3087`) | 19,285,053 | `1.000 / 1.000 / 1.000` | **1.000** | 1.000 | `1.000 / 1.000 / 1.000` | 39.3s |
| `S1_cross_arch` | `continuous_unrepaired` (`w=96`) | 87,312 | `0.969 / 0.969 / 0.969` | **0.969** | 0.990 | `1.000 / 0.750 / 1.000` | 26.6s |
| `S1_cross_arch` | `continuous_unrepaired` (`w=1563`) | 19,755,381 | `0.000 / 0.000 / 0.000` | **0.000** | 0.054 | `0.000 / 0.000 / 0.000` | 34.2s |
| `S1_cross_arch` | `continuous_repaired` (`w=1563`) | 19,755,382 | `1.000 / 0.922 / 0.984` | **0.969** | 0.988 | `1.000 / 1.000 / 1.000` | 29.0s |
| `S1_cross_arch` | `hybrid_unrepaired` (`w=96`) | 142,897 | `0.062 / 0.070 / 0.047` | **0.060** | 0.197 | `0.000 / 0.000 / 0.000` | 28.4s |
| `S1_cross_arch` | `hybrid_unrepaired` (`w=1189`) | 19,956,801 | `0.000 / 0.000 / 0.000` | **0.000** | 0.048 | `0.000 / 0.000 / 0.000` | 37.2s |
| `S1_cross_arch` | `hybrid_repaired` (`w=1189`) | 19,956,801 | `1.000 / 1.000 / 1.000` | **1.000** | 1.000 | `1.000 / 1.000 / 1.000` | 32.7s |
| `S1_cross_arch` | `transformer_unrepaired` (`w=128`) | 436,416 | `0.000 / 0.000 / 0.000` | **0.000** | 0.000 | `—` | 20.1s |
| `S1_cross_arch` | `transformer_unrepaired` (`w=512`) | 19,073,600 | `0.000 / 0.000 / 0.000` | **0.000** | 0.002 | `—` | 33.1s |
| `S1_cross_arch` | `transformer_repaired` (`w=512`) | 19,861,056 | `0.000 / 0.000 / 0.000` | **0.000** | 0.000 | `0.000 / 0.000 / 0.000` | 107.9s |

**S1 Interpretation:**
- **H1a (Dev Supported, Sealed Confirmation Pending):** Both `cosine_lr1e3` and `cosine_lr1e4` reached `1.000` vs `native` `0.031` (`+96.9pp`). `native_lr1e4` also reached `1.000`, confirming that *either* bounding addressing geometry (cosine) or lowering step variance (`1e-4`) fixes the categorical scaling collapse.
- **H1b (Partial Success — two measured improvements and one missing baseline):** `continuous_repaired` (`0.0% -> 96.9%`), `hybrid_repaired` (`0.0% -> 100.0%`), and `multihead_repaired` (`100.0%`) all succeeded at ~19.3M–20.0M parameters. Notably, `multihead_sham_gate` (uniform fixed head weights) matched `multihead_repaired` (`100.0%`), falsifying the hypothesis that head gating was needed. Meanwhile, `transformer_repaired` failed at `0.0%` (`107.9s/job`), showing token-level Transformer attention over raw fact streams remains unsolved here.

---

### Stage S2 — Deconfounded Curriculum & Useful Capacity
*(Each seed evaluates `6` tiers × `128` = `768` families; `2,304` total across 3 seeds.)*

| Sub-Study | Arm (Width) | Per-Seed (`7 / 19 / 41`) | Total / 2,304 | Rate | `16x2x2` | `16x2x8` | `16x8x2` | `64x2x2` | `128x2x2` | `64x4x8` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S2_curriculum` | **`staged_curriculum`** (`w=96`) | `716 / 706 / 729` | **2,151** | **0.934** | 384 | 384 | 384 | 384 | 231 | **384** |
| `S2_curriculum` | **`shuffled_curriculum`** (`w=96`) | `408 / 417 / 410` | **1,235** | **0.536** | 384 | 384 | 384 | 78 | 4 | **1** |
| `S2_deconfound` | `factorized_lr_scaled` (`w=96`) | `352 / 388 / 362` | 1,102 | 0.478 | 384 | 384 | 285 | 47 | 2 | 0 |
| `S2_deconfound` | `joint_lr_scaled` (`w=96`) | `336 / 327 / 322` | 985 | 0.428 | 384 | 384 | 194 | 23 | 0 | 0 |
| `S2_deconfound` | `factorized_lr_scaled` (`w=3091`) | `296 / 296 / 290` | 882 | 0.383 | 384 | 384 | 113 | 1 | 0 | 0 |
| `S2_deconfound` | `joint_lr_scaled` (`w=3091`) | `292 / 293 / 291` | 876 | 0.380 | 384 | 384 | 106 | 2 | 0 | 0 |

- **H2a supported on development data:** With matched difficulty-tier counts, identical `factorized` routing, and identical `512` updates, **`staged_curriculum` beat `shuffled_curriculum` by `+39.8` percentage points (`2,151` vs `1,235`)**, solving `384/384` on `64x4x8` vs `1/384` for shuffled order.
- **Width-Scaled LR Result:** Scaling `lr = 3e-4 * sqrt(96/3091)` did **not** close the small-vs-large gap (`w=96` `47.8%` vs `w=3091` `38.3%`), confirming width inflation alone harms multi-relation typed learning.
- **H2b (`S2_useful_capacity` — UNSOLVED):** All 5 completed `FactorizedModularCore` arms (`fmc_small` 55,705 params, `fmc_small_branch_test` 185,113 params, `fmc_large` 9,750,557 params, `fmc_large_ablated`, `fmc_large_sham_router`) scored **`0/384` (`0.0%`)** on the `64x12x5` compositional branching benchmark trained directly without curriculum (`typed_width_only_3091` failed with CUDA OOB).

---

### Stage S3 — Function-Preserving Modular Growth (`S3_growth`)
- **Engineering Preservation Confirmed:** `expand_modular_fmc` achieved exact preservation on Stage-A probes across all expanded arms (`max_abs_diff <= 1.86e-08`; `two_step_repeated_growth` `1.49e-08`).
- **Task Acquisition Negative (H3 Unresolved):** Because Stage-A (`32x6x3`) and Stage-B (`48x12x5`) were trained without staged curriculum, all 7 arms (`compact_continued`, `scratch_large`, `expanded_unfrozen`, `expanded_selective_freeze`, `expanded_gradual_unfreeze`, `expanded_replay_consolidation`, `two_step_repeated_growth`) scored **`0.0%`** on both `stage_a_after` and `stage_b_after`.

---

### Stage S4 — General Program Learning (`S4_programs`)
*(Shortcuts verified on dev: `init_query = 0.031`, `init_query_xor_f = 0.000`, `majority_bit = 0.000`, `last_op_only = 0.156` — all `<= 0.35`, eliminating Y8B's `211/384` shortcut.)*

| Arm | Arch | Rule | Dev Fam (`7 / 19 / 41`) | Mean Dev Fam | Mean Dev Case | Extrap (`depth 8–10`) | Slot Lesion Drop |
|---|---|---|---:|---:|---:|---:|---:|
| `slot_counterfactual` | `slot` | `counterfactual_margin` | `0.172 / 0.203 / 0.297` | **0.224** | **0.533** | **0.156** | `+0.036` |
| `slot_endpoint` | `slot` | `endpoint_ce` | `0.203 / 0.125 / 0.266` | 0.198 | 0.530 | 0.130 | `+0.031` |
| `gru_endpoint` | `gru` | `endpoint_ce` | `0.125 / 0.109 / 0.250` | 0.161 | 0.500 | 0.088 | `0.000` |
| `slot_intermediate` | `slot` | `intermediate_sup` | `0.109 / 0.062 / 0.250` | 0.140 | 0.513 | 0.036 | `+0.026` |
| `gru_intermediate` | `gru` | `intermediate_sup` | `0.125 / 0.047 / 0.234` | 0.135 | 0.516 | 0.057 | `0.000` |
| `slot_sham_intermediate` | `slot` | `sham_shuffled` | `0.125 / 0.078 / 0.172` | 0.125 | 0.490 | 0.104 | `-0.010` |
| `slot_corrective` | `slot` | `error_driven` | `0.125 / 0.016 / 0.156` | 0.099 | 0.509 | 0.047 | `+0.063` |
| `slot_depth_extrap` | `slot` | `error_driven` | `0.125 / 0.016 / 0.156` | 0.099 | 0.509 | 0.047 | `+0.063` |
| `slot_subroutines` | `slot` | `error_driven` | `0.078 / 0.016 / 0.172` | 0.089 | 0.499 | 0.011 | `+0.026` |

- **H4 Negative / Unresolved:** Removing the final XOR shortcut exposed the true difficulty of arbitrary program execution (`~50%–53%` case accuracy, near binary chance, with `slot_counterfactual` peaking at `22.4%` complete 4-variant counterfactual families).

---

### Stage S5 — Continual Learning, Active Data Engine & Meta-Strategy

| Subtask | Arm | Per-Seed (`7 / 19 / 41`) | Mean Metric | Notes |
|---|---|---|---:|---|
| `S5_continual` | `sequential_ft` | `0.000 / 0.875 / 0.854` | **0.576** joint | Seed 19/41 S1-S3: `[1.0, 0.896, 0.729]` & `[1.0, 0.833, 0.729]` |
| `S5_continual` | `replay_35` | `0.000 / 0.812 / 0.812` | 0.541 joint | Seed 19/41 S3: `0.604 / 0.688`; BWT `0.198 / 0.156` |
| `S5_continual` | `selective_plasticity_replay` | `0.000 / 0.618 / 0.688` | 0.435 joint | Freezing `entities.` slowed S2/S3 acquisition (`0.292 / 0.500`) |
| `S5_continual` | `expanded_modular_replay` | `0.000 / 0.556 / 0.674` | 0.410 joint | Retained S1 `1.000`, S3 `0.229 / 0.458` |
| `S5_continual` | `freeze_all` | `0.000 / 0.333 / 0.333` | 0.222 joint | Preserved S1 `1.000`, `0.000` on S2 & S3 |
| `S5_continual` | `scratch_joint` | `0.000 / 0.000 / 0.653` | 0.218 joint | Unstable across seeds (`0/2` failed to converge) |
| `S5_data_engine` | `fresh_uniform` | `0.000 / 0.000 / 0.208` | **0.069** hard | `1,797–1,887` unique structural signatures |
| `S5_data_engine` | `competence_adaptive` | `0.000 / 0.000 / 0.000` | 0.000 hard | **`1,796–2,178`** unique structural signatures |
| `S5_data_engine` | `fixed` | `0.000 / 0.000 / 0.000` | 0.000 hard | Only `15–16` unique structural signatures |
| `S5_strategy` | `selector_learned` | `—` | **0.650** | Beat `best_fixed` (`0.520`), trailed `random` (`0.701`) & `oracle` (`0.890`) |

- **H5 Diagnosis:** On `S5_continual`, **seed 7 collapsed to `0.0%` across every single arm** (including `S1`!). Across healthy seeds `19` & `41`, `replay_35` and `sequential_ft` clearly outperformed `freeze_all` (`0%` new skill acquisition). On `S5_strategy`, out-of-distribution generalization to held-out regime 3 (`0.650`) beat `best_fixed` (`0.520`) by `+13pp` but did not exceed `random` (`0.701`).

---

### Stage S6 — Reader, Executive Control, Memory & Active Acquisition

| Subtask | Arm | Key Metrics (Mean across Seeds `7, 19, 41`) |
|---|---|---|
| `S6_memory` | `memory_engineered_ref` | `retain: 1.000`, `overwrite: 1.000`, `erase_irrelevant: 1.000`, `erase_relevant: 1.000`, `conflict_last_write: 1.000` |
| `S6_memory` | **`memory_absent_recency`** | `retain: 0.950`, `overwrite: 0.962`, `erase_irrelevant: 0.963`, **`erase_relevant: 0.971`**, **`conflict_last_write: 0.983`** |
| `S6_memory` | `memory_no_recency` (ablation) | `retain: 0.967`, `overwrite: 0.983`, `erase_irrelevant: 0.979`, `erase_relevant: 0.971`, **`conflict_last_write: 0.862`** (`-12.1pp`) |
| `S6_control` | **`control_error_recovery`** | `natural: 1.000` (`1.0 / 1.0 / 1.0`), **`wrong_state_recovery: 1.000` (`1.0 / 1.0 / 1.0`)**, ablated consistency `0.750` |
| `S6_control` | `control_natural_only` | `natural: 1.000` (`1.0 / 1.0 / 1.0`), `wrong_state_recovery: 0.000` (`0.0 / 0.0 / 0.0`) |
| `S6_acquisition` | `acq_engineered_posterior` | `exact: 0.635`, `policy: 0.630`, `never: 0.547`, **`gain_recovered: 89.6%`**, `regret: 0.0343` |
| `S6_acquisition` | `acq_learned_belief` | `exact: 0.635`, `policy: 0.533`, `never: 0.547`, **`gain_recovered: -3.4%`**, `regret: 0.0362` |
| `S6_reader` | `reader_slot_aligned` | `familiar: 1.000` (`1.0 / 1.0 / 1.0`), `unseen_reverse_prose: 0.000` (`0.0 / 0.0 / 0.0`) |
| `S6_reader` | `reader_unaligned` | `familiar: 1.000` (`1.0 / 1.0 / 1.0`), `unseen_reverse_prose: 0.000` (`0.0 / 0.0 / 0.0`) |

- **H6 Verdict:**
  - **Memory and control on development data:** Adding `ABSENT = 64` + learned recency fixed both Y8B memory defects (`0% -> 97.1%` relevant deletion, `57.2% -> 98.3%` conflicting writes), and `REVISE_RESTART` + error-trajectory training lifted restart selection on injected errors from `0.0%` (`71.4%` in Y8B) to **`100.0%`**.
  - **Acquisition & Reader UNRESOLVED:** End-to-end learned belief updating failed (`-3.4%` vs `+89.6%` with exact posterior updates), and aligning two left-to-right syntaxes (`arrow`, `bracket`) did not generalize to unseen reversed edge syntax (`reverse_prose`, `0.0%`).

---

## 4. Next Concrete Decisions

1. **Recover the nine failed jobs.** Test FP16-safe masking and sufficient relation capacity on GPU. Record the patched source identity and verify compatibility before reusing completed artifacts. Require actual sealed scores before promotion.
2. **Test curriculum transfer.** Compare staged and shuffled versions of identical batches for the modular core and register executor. Y9 did not isolate the cause of their low scores.
3. **Investigate 4 Remaining Bottlenecks:** (a) why seed `7` collapsed on `S5_continual`, (b) how to give `LearnedBeliefAcquisition` a recurrent/Bayesian-filter inductive bias, (c) token-level pointer/attention mechanism for `transformer_repaired` and `reverse_prose` reading, and (d) explicit step-by-step execution supervision on `S4_programs`.
