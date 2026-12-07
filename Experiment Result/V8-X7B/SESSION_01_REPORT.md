# V8-X7B Session 1 Execution & Scientific Report

**Run Date:** 2026-12-07 / 2026-12-08  
**Pinned Source Commit (`source`):** `b394bb1021790bb4b7aed71b7bea66b7e1eef61a`  
**Protocol Digest:** `e234ff1a4d3d1b5b17dfa6489617ce8835c43f0116914448f4924f88870a602d`  
**Kaggle Notebook:** `elendril-v8-x7b-kaggle-t4x2` (2 × Tesla T4, 300-minute session budget, 20-minute reserve)  
**Session Status:** `PARTIAL` (`23 / 319` registered jobs completed, `0` errors)  
**Machine-Readable Summary:** [SESSION_01_METRICS.json](SESSION_01_METRICS.json)

---

## 1. Executive Summary

Session 1 of **V8-X7B** executed cleanly on Kaggle 2 × T4 with **zero errors**, completing **23 jobs** before stopping at the planned safety reserve (`1,203.98 s` remaining vs. `1,200 s` reserved):
- **2 × T4 Preflight & Parity Passed:** `595.73 s` preflight qualified **76** configurations across `cuda:0` and `cuda:1` with `EXACT_DISCRETE_FIELDS` parity (`atol = 0.003`; max abs error `0.002274` on `cuda:0` at `1.91x` speedup, `0.000835` on `cuda:1` at `1.33x` speedup).
- **Primary Scientific Finding (`belief-ce` vs. Specialist Objectives):** Training `P-Ref+` with plain `pure-ce` on the `belief` recipe (`X7B_S2_belief-ce_S20` across seeds `7`, `19`, `41`) reproduced the **exact same probe profile** as the specialized margin/utility objectives (`action-margin-v2`, `adaptive-margin-v2`, `step-utility-v2`): **64/64** on the familiar recipe, **12/20** (`2/10` all-costs-correct) on familiar priors with novel costs, **8/32** (`2/16` all-costs-correct) on novel priors and costs, and **0.0** on the broad development score. This demonstrates that the earlier `64/64` vs. `0/64` separation against `broad_fresh` `pure-ce` was driven by **training data support (`belief` vs. `broad_fresh`)**, not by the specialized margin objectives.
- **10-Family Diagnostic Ladder (`DIAG`, seed 7, `3,840` total cases):** Across all 10 diagnostic families (`C01`–`C10`, 384 cases each across `L0`–`L5`), baseline accuracy was **0/384 (0.00%)** on 9 of 10 families and **3/384 (0.78%)** on `C01_NOVEL_OP_INDUCTION` (where all 3 matches were the constant prediction `ANSWER:11`).
- **Historical X7 Migration & Continuation:** All 9 complete X7 S2 seed-7 checkpoints verified cleanly, and `X7B_S2_grammar-ce-v2_S20_7` resumed from update `917/1,024` to `1,024/1,024` with a final broad dev score of **`0.3359375`**.

---

## 2. Preflight & Dual-T4 Qualification (`X7B_GPU_PROFILE.json`)

| Metric / Check | `cuda:0` | `cuda:1` |
|---|---|---|
| Preflight status | `PASS` | `PASS` |
| Total preflight time | `595.73 s` (`76` profiled configs) | ← shared |
| Generation policy | `singleton-v1` | `singleton-v1` |
| Discrete parity | `EXACT_DISCRETE_FIELDS` (`22` public views) | `EXACT_DISCRETE_FIELDS` (`22` public views) |
| Scoring parity (`fp16=True`, `atol=0.003`) | `max_abs_error = 0.002274` (`passed=True`) | `max_abs_error = 0.000835` (`passed=True`) |
| Batched vs. serial scoring speedup | `1.91x` (`0.0367 s` vs `0.0702 s`) | `1.33x` (`0.0323 s` vs `0.0430 s`) |
| Eval timing (`batch = 1 / 8 / 16`) | `6.31 s / 6.20 s / 6.28 s` | `19.41 s / 19.38 s / 19.12 s` |

---

## 3. Completed Training Runs & Development Contrasts (`S2`, Seed 7 + `belief-ce` Seeds 7, 19, 41)

### 3.1 Broad Development Scores (`S2`, `S20`)

| Job ID | Source | Broad Dev Score | Paired Delta vs. `pure-ce` / `belief-ce` (Seed 7) |
|---|---|---:|---:|
| `X7B_S2_pure-ce_S20_7` | Migrated X7 | `0.556108` | baseline (`pure-ce`) |
| `X7B_S2_pairmargin-v2_S20_7` | Migrated X7 | `0.555398` | `-0.000710` |
| `X7B_S2_difficulty-weighted-control_S20_7` | Migrated X7 | `0.553977` | `-0.002131` |
| `X7B_S2_exactcf-v2_S20_7` | Migrated X7 | `0.539773` | `-0.016335` |
| `X7B_S2_ecco-v2_S20_7` | Migrated X7 | `0.436080` | `-0.120028` |
| `X7B_S2_equivariance-v2_S20_7` | Migrated X7 | `0.436080` | `-0.120028` |
| `X7B_S2_grammar-ce-v2_S20_7` | Resumed (`917 -> 1024`) | `0.335938` | `-0.220170` |
| `X7B_S2_action-margin-v2_S20_7` | Migrated X7 | `0.000000` | `0.000000` vs. `belief-ce` |
| `X7B_S2_adaptive-margin-v2_S20_7` | Migrated X7 | `0.000000` | `0.000000` vs. `belief-ce` |
| `X7B_S2_step-utility-v2_S20_7` | Migrated X7 | `0.000000` | `0.000000` vs. `belief-ce` |
| `X7B_S2_belief-ce_S20_7` | **New X7B run** | `0.000000` | baseline (`belief-ce`) |
| `X7B_S2_belief-ce_S20_19` | **New X7B run** | `0.000000` | — |
| `X7B_S2_belief-ce_S20_41` | **New X7B run** | `0.000000` | — |

### 3.2 `X7B_S2_belief-ce_S20` Across All Three Seeds (`7`, `19`, `41`)

All three seeds (`P-Ref+`, `20,267,976` parameters, `1,024` updates, `16,384` examples) completed cleanly and yielded **identical** probe counts:

| Seed | Compute Time | Peak Allocated VRAM | Familiar Recipe (`64` views) | Familiar Priors, Novel Costs (`20` views) | Novel Priors & Costs (`32` views) |
|---:|---:|---:|---:|---:|---:|
| `7` | `249.73 s` | `607.6 MB` | `64/64` (`16/16` all-costs) | `12/20` (`2/10` all-costs) | `8/32` (`2/16` all-costs, `18` `QUERY`) |
| `19` | `243.38 s` | `612.0 MB` | `64/64` (`16/16` all-costs) | `12/20` (`2/10` all-costs) | `8/32` (`2/16` all-costs, `18` `QUERY`) |
| `41` | `248.69 s` | `612.0 MB` | `64/64` (`16/16` all-costs) | `12/20` (`2/10` all-costs) | `8/32` (`2/16` all-costs, `18` `QUERY`) |

**Interpretation:** Comparing against [RESULTS.md](RESULTS.md), `belief-ce` matches `action-margin-v2` and `adaptive-margin-v2` on every probe cell (`64/64`, `12/20`, `8/32`) and matches `step-utility-v2` on familiar recipe (`64/64`) and novel priors (`8/32`, `2/16` boundary pairs). Thus, specialized margin losses did not improve out-of-support belief generalization over standard cross-entropy on the same `belief` training distribution.

---

## 4. 10-Family Diagnostic Ladder (`DIAG`, Seed 7)

Each diagnostic job evaluated `384` cases (`64` per level across `L0`–`L5`):

| Job ID | Overall Correct | Accuracy | Per-Level Breakdown (`L0 / L1 / L2 / L3 / L4 / L5`) | Notes |
|---|---:|---:|---|---|
| `X7B_DIAG_1_novel-op-induction_7` | `3 / 384` | `0.78%` | `1 / 0 / 0 / 2 / 0 / 0` (of `64`) | All 3 hits had `gold == prediction == "ANSWER:11"` |
| `X7B_DIAG_2_fst-rule-composition_7` | `0 / 384` | `0.00%` | `0 / 0 / 0 / 0 / 0 / 0` | — |
| `X7B_DIAG_3_grid-transform-arc_7` | `0 / 384` | `0.00%` | `0 / 0 / 0 / 0 / 0 / 0` | — |
| `X7B_DIAG_4_compositional-scan_7` | `0 / 384` | `0.00%` | `0 / 0 / 0 / 0 / 0 / 0` | — |
| `X7B_DIAG_5_relational-graph-cf_7` | `0 / 384` | `0.00%` | `0 / 0 / 0 / 0 / 0 / 0` | — |
| `X7B_DIAG_6_open-world-deduction_7` | `0 / 384` | `0.00%` | `0 / 0 / 0 / 0 / 0 / 0` | — |
| `X7B_DIAG_7_hierarchical-listops_7` | `0 / 384` | `0.00%` | `0 / 0 / 0 / 0 / 0 / 0` | — |
| `X7B_DIAG_8_adaptive-memory-revision_7` | `0 / 384` | `0.00%` | `0 / 0 / 0 / 0 / 0 / 0` | — |
| `X7B_DIAG_9_metacognition-self-check_7` | `0 / 384` | `0.00%` | `0 / 0 / 0 / 0 / 0 / 0` | — |
| `X7B_DIAG_C1language-math-transfer_7` | `0 / 384` | `0.00%` | `0 / 0 / 0 / 0 / 0 / 0` | — |

---

## 5. Campaign Queue State & Resumption for Session 2

- **Registered Jobs:** `319` (`status = PARTIAL`, `confirmation_open = false`, `errors = {}`)
- **Completed:** `23` (`10` migrated/resumed X7 `S2`, `3` `X7B_S2_belief-ce_S20`, `10` `X7B_DIAG_*` seed `7`)
- **Blocked (Gated):** `18` (`S5Q` jobs waiting on `WAIT_QUALIFIED_OBJECTIVE`)
- **Deferred (Budget):** `276` in `SESSION_STATUS.json` (`S2: 86`, `S3: 70`, `S7: 33`, `S4: 21`, `DIAG: 20`, `S5: 18`, `S6: 18`, `TRACE: 6`, `S1: 4`)

### Next Session Resumption
To continue from the 23 completed checkpoints without recomputing them:
1. Attach **both** the original X7 output (`ELENDRIL_V8_X7_KAGGLE_T4X288937eff1c`) **and** this Session 1 X7B notebook output (`x7b-volume/`) as inputs in Kaggle (plus `ELENDRIL_V8_X6_FULL.zip` for the 4 `S1` jobs).
2. Run [ELENDRIL_V8_X7B_KAGGLE_T4X2.ipynb](../../notebooks/ELENDRIL_V8_X7B_KAGGLE_T4X2.ipynb) with **GPU T4 x2** and **Internet On**.
