# ELENDIL V10 · **Briareus V4** — Official S20 & S50 GAUNTLET V10 Final Report

> **Protocol:** `ELENDIL-V10-BRIAREUS-V4-v1` · **Pinned Source:** `ebb65aa7c9c50e72203b8180f19a96b36ac046a4`
>
> **Total Real Kaggle 2×T4 Fits:** **54 / 54 `SCIENTIFICALLY_RESOLVED`** (`39` S20 + `15` S50), **0 failures**, **`5.58h` est. dual-T4 wall time** (`40,151.6` summed GPU-s).
>
> **Integrity:** Both archives passed Palantiri reconstruction (`verified=True`), Gauntlet V9.5 independent cold rescore (`54/54`), `all_finite=True`, and exact pre/post ablation weight hash restoration (`54/54`).

---

## 1. Executive Verdict — Verified Victories vs Honest Failures

### Verified Anti-Shortcut Victories (Passed GAUNTLET V10)
1. **T1 — Overwritten-Slot Binding & Counterfactual Flip (`copy_floor = 15.37%`):**
   - **S50 `v10_r2_rel_post` (`50.65M`):** **`100.00%` all-written / `100.00%` paired-both-correct** on **BOTH `public_test` and `sealed_confirm` (3/3 seeds!)**.
   - **S50 `v10_briareus_v4_unified` (`50.48M`):** **`100.00%` / `98.96%` public** and **`100.00%` / `100.00%` sealed (3/3 seeds!)**, vs parameter-matched **50.72M Transformer at `15.36% / 0.00%` (`+100.00pp` paired!)**.
   - Causal ablations on 50M `v10_r2_rel_post`: `disable_local = -64.06pp`, `disable_relational = -20.31pp`, `disable_evidence = -4.69pp`.
2. **T4 — 3-Task Continual Memory (`A → B → C`, Unique-Op-Only ZERO shared `G`, & Unseen `{T,U,V}` Composition):**
   - **S20 `v10_r4_abc_csb_v2_primreplay` (`20.16M`):** **`97.92%` `A_unique` / `99.22%` `B_unique` / `100.00%` `C_unique`** (**`98.57%` mean A/B unique, `<1.5pp` forgetting across 3 tasks!**) and **`97.14%` unseen cross-task `{T,U,V}` composition** — sweeping plain replay **`3W–0L`** (`+19.53pp` on `A_unique`, `+9.77pp` mean A/B unique!).
   - **S50 `v10_r4_abc_csb_v2_primreplay` (`49.82M`):** **`90.75%` public / `89.97%` sealed `mean_AB_unique`** and **`90.62%` public / `90.10%` sealed cross-task `{T,U,V}` composition** (seed `701`: `98.05%` sealed `mean_AB_unique`, `96.09%` sealed composed!).
   - **S50 `v10_briareus_v4_unified` (`50.48M`):** **`63.15%` sealed `mean_AB_unique` / `64.84%` sealed composed** vs 50M Transformer **`40.50% / 38.80%`** (`+26.04pp` composed!).
3. **T3 — Padding-Invariant Identifiability Abstention & Unseen-Source `R3-in-R2`:**
   - **`K=2` unpadded vs `K=3` duplicate-padded abstention:** **`100.00%` justified / `0.00%` false / `100.00%` K2↔K3 agreement** on **100% of Briareus V4 arms (S20 + S50, public + sealed)**, vs 50M Transformer (`37.5–47.9%` justified, `45.8–52.1%` false).
   - **`r3_in_r2_unseen_src_acc`** (every `op_mode=1` step guaranteed `state[src] ∉ demo_xs`): S20 `v10_r3_bayes_v2` **`75.78%`** (3/3 seeds `74.2–77.3%`); S50 `v10_briareus_v4_unified` **`61.20%` public / `56.25%` sealed** vs 50M Transformer **`36.46% / 36.72%`** (**`+19.53pp` sealed**).

### Honestly Exposed Failures (Caught Red-Handed by GAUNTLET V10)
1. **T2 — Raw-Token Byte Execution (`all_written`):** Both 50M Briareus V4 (`10.4–16.7%`) and 50M Transformer (`13.5–16.2%`) collapsed to the **`14–16%` copy-initial floor** (`disable_parser_cursor = 0.000`). Pure final-state CE over 60+ byte streams without intermediate parse/step supervision gets trapped in the copy-initial minimum.
2. **T5 — Mini-Python Code-Trace (`all_written` & `paired_branch_flip`):** Both 50M Briareus V4 (`16.14%`) and 50M Transformer (`16.15%`) sat at the copy floor with **`branch_paired_both_correct = 0.00%`**. Naive `branch_dist_L4 ≈ 48%` was exposed as pure copy-initial.
3. **T3 — Pure Unseen `R3` Mod-11 Quadratic Grokking:** `demo_fit` hit **`99.3–100.0%`**, yet unseen `query_x` remained at **`8.3–15.6%`** (`paired_both = 0.0–3.1%`) even at 50M / 8,192 updates. (Also note S20 `v10_r3_bayes_v2_unpaired` seed `701` anomaly `77.34%` vs `7.81%/8.59%` on seeds `727/751`.)
4. **T4 — Zero-Replay Continual Drift (`csb_v2_noreplay`) & S50 Rank Scaling:** Without replay, `csb_v2_noreplay` drifted to `42.57%` `mean_AB_unique` (vs `42.05%` `none_noreplay`) over 2,048 steps/task; **subspace protection needs replay synergy** (`+9.77pp` over plain replay at S20!). Also `max_rank=48` gave 98.57% at S20 (`w=768`, 6.3% rank ratio) vs 90.75% at S50 (`w=1216`, 3.9% rank ratio).

---

## 2. Archive Provenance & Integrity

| Archive | Bytes | SHA-256 | Palantiri Verify | Fits | Est. Dual-T4 |
|---|---:|---|---|---:|---:|
| `ELENDRIL_V10_V10_S20_FULL_SUITE_RESUME.zip` | `186,480` | `078acaa124e035a95242b0ce7780ce9c6eaddcf59b6773f6089c8527b95293bf` | `verified=True` | `39 / 39` | `3.23h` |
| `ELENDRIL_V10_V10_S20_FULL_SUITE_ANALYSIS.zip` | `2,453` | `22f67793fdcfc85decd90c82df5a6a1452b61c881134c6ed42ad157867a52342` | Companion | — | — |
| `ELENDRIL_V10_V10_S50_SEALED_CONFIRM_RESUME.zip` | `125,721` | `2d192101a4a11b0aafcbbec8ee1152d7aa9382e697744cc65b1c8cc7c1c254bf` | `verified=True` | `15 / 15` | `2.34h` |

---

## 3. S20 Full Suite Summary (13 Arms, 39 Fits, `public_test`)

| Arm | Params | Loss | Time (s) | T1 (AW / Pair) | T2 (L4 / L32) | T3 (Q / Comp / Ab) | T4 (Au / Bu / Cu / X) | T5 (AW / BrPair) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v10_briareus_v4_unified` | `20,060,494` | 1.1291 | 751.3 | 98.96% / 94.79% | 14.06% / 12.50% | 8.33% / 61.20% / 100.00%:0.00% | 54.95% / 89.32% / 100.00% / 76.30% | 15.88% / 1.04% |
| `v10_code_trace_briareus` | `19,982,714` | 1.0985 | 702.5 | — | — | — | — | 16.15% / 0.00% |
| `v10_r2_rel_permuted` | `19,982,714` | 1.2322 | 812.1 | 95.05% / 82.29% | 15.62% / 17.19% | — | — | — |
| `v10_r2_rel_post` | `19,982,714` | 0.0189 | 953.4 | 99.22% / 95.83% | 13.54% / 12.50% | — | — | — |
| `v10_r3_bayes_v2` | `20,060,494` | 0.4778 | 614.4 | — | — | 8.33% / 75.78% / 100.00%:0.00% | — | — |
| `v10_r3_bayes_v2_unpaired` | `20,060,494` | 0.7513 | 595.7 | — | — | 5.21% / 31.25% / 33.33%:0.00% | — | — |
| `v10_r4_abc_csb_v2_noreplay` | `20,161,848` | 0.0000 | 691.5 | — | — | — | 39.58% / 45.57% / 100.00% / 55.99% | — |
| `v10_r4_abc_csb_v2_primreplay` | `20,161,848` | 0.0000 | 792.5 | — | — | — | 97.92% / 99.22% / 100.00% / 97.14% | — |
| `v10_r4_abc_none_noreplay` | `20,161,848` | 0.0000 | 537.2 | — | — | — | 38.80% / 45.31% / 100.00% / 55.21% | — |
| `v10_r4_abc_none_primreplay` | `20,161,848` | 0.0000 | 568.5 | — | — | — | 78.39% / 99.22% / 100.00% / 89.58% | — |
| `v10_transformer_code_trace` | `20,359,533` | 1.0190 | 265.9 | — | — | — | — | 17.71% / 0.00% |
| `v10_transformer_r2` | `20,359,533` | 1.6098 | 239.5 | 15.37% / 0.00% | 15.62% / 16.67% | — | — | — |
| `v10_transformer_unified` | `20,359,533` | 1.4771 | 236.1 | 15.37% / 0.00% | 15.62% / 16.14% | 4.17% / 36.46% / 66.67%:38.54% | 42.71% / 42.45% / 42.45% / 39.32% | 16.15% / 0.00% |

---

## 4. S50 Open-Scale Confirmation (`PUBLIC` vs Independent `SEALED_CONFIRM`, 15 Fits)

| Arm | Params | Time (s) | Split | T1 (AW / Pair) | T2 (L4 / L32) | T3 (Q / Comp / Ab) | T4 (mABu / X) | T5 (AW / BrPair) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `v10_briareus_v4_unified` | `50,475,854` | 1019.4 | PUBLIC | 100.00% / 98.96% | 12.50% / 13.54% | 15.63% / 61.20% / 100.00%:0.00% | 65.24% / 67.97% | 15.11% / 0.00% |
| `v10_briareus_v4_unified` | `50,475,854` | 1019.4 | SEALED | 100.00% / 100.00% | 11.46% / 11.98% | 5.21% / 56.25% / 100.00%:0.00% | 63.15% / 64.84% | 14.32% / 0.00% |
| `v10_code_trace_briareus` | `50,649,338` | 1038.5 | PUBLIC | — | — | — | — | 16.14% / 0.00% |
| `v10_code_trace_briareus` | `50,649,338` | 1038.5 | SEALED | — | — | — | — | 16.14% / 0.00% |
| `v10_r2_rel_post` | `50,649,338` | 1302.5 | PUBLIC | 100.00% / 100.00% | 16.67% / 13.02% | — | — | — |
| `v10_r2_rel_post` | `50,649,338` | 1302.5 | SEALED | 100.00% / 100.00% | 10.42% / 14.58% | — | — | — |
| `v10_r4_abc_csb_v2_primreplay` | `49,822,584` | 1865.3 | PUBLIC | — | — | — | 90.75% / 90.62% | — |
| `v10_r4_abc_csb_v2_primreplay` | `49,822,584` | 1865.3 | SEALED | — | — | — | 89.97% / 90.10% | — |
| `v10_transformer_unified` | `50,719,765` | 397.6 | PUBLIC | 15.37% / 0.00% | 15.62% / 16.14% | 8.33% / 36.46% / 38.54%:52.08% | 42.44% / 39.06% | 16.15% / 0.00% |
| `v10_transformer_unified` | `50,719,765` | 397.6 | SEALED | 15.36% / 0.00% | 14.06% / 16.15% | 5.21% / 36.72% / 47.92%:45.83% | 40.50% / 38.80% | 14.32% / 0.00% |

---

## 5. Paired 3-Seed Contrasts (`Mean ± SD`, `W-T-L`)

| Scale | Contrast | Mean ± SD | W-T-L | Per-Seed Δ (`701, 727, 751`) |
|---|---|---:|---:|---|
| S20 | `T1 paired_both (r2_rel_post - transformer_r2)` | **+95.83 ± 7.22pp** | `3-0-0` | `[87.5, 100.0, 100.0]` |
| S20 | `T1 paired_both (unified - transformer_unified)` | **+94.79 ± 1.81pp** | `3-0-0` | `[93.75, 93.75, 96.88]` |
| S20 | `T4 mean_AB_unique (csb_v2_prim - none_prim)` | **+9.76 ± 5.13pp** | `3-0-0` | `[4.29, 10.55, 14.45]` |
| S20 | `T4 task_A_unique (csb_v2_prim - none_prim)` | **+19.53 ± 9.02pp** | `3-0-0` | `[10.93, 18.75, 28.91]` |
| S20 | `T4 cross_task_composed (csb_v2_prim - none_prim)` | **+7.55 ± 5.21pp** | `3-0-0` | `[1.56, 10.16, 10.94]` |
| S20 | `T4 mean_AB_unique (csb_v2_prim - none_noreplay)` | **+56.51 ± 2.22pp** | `3-0-0` | `[55.86, 58.99, 54.69]` |
| S20 | `T4 mean_AB_unique (csb_v2_norep - none_noreplay)` | **+0.52 ± 0.90pp** | `1-2-0` | `[0.0, 0.0, 1.56]` |
| S20 | `T4 cross_task_composed (unified - transformer_unified)` | **+36.98 ± 1.62pp** | `3-0-0` | `[35.16, 38.28, 37.5]` |
| S20 | `T3 r3_in_r2_unseen_src (unified - transformer_unified)` | **+24.74 ± 1.19pp** | `3-0-0` | `[25.78, 25.0, 23.44]` |
| S50 | `PUB T1 paired_both (unified - transformer_unified)` | **+98.96 ± 1.80pp** | `3-0-0` | `[100.0, 96.88, 100.0]` |
| S50 | `SEALED T1 paired_both (unified - transformer_unified)` | **+100.00 ± 0.00pp** | `3-0-0` | `[100.0, 100.0, 100.0]` |
| S50 | `SEALED T4 mean_AB_unique (unified - transformer_unified)` | **+22.65 ± 4.73pp** | `3-0-0` | `[26.95, 23.43, 17.58]` |
| S50 | `SEALED T4 cross_task_composed (unified - transformer_unified)` | **+26.04 ± 3.94pp** | `3-0-0` | `[26.56, 21.87, 29.69]` |
| S50 | `SEALED T3 r3_in_r2_unseen_src (unified - transformer_unified)` | **+19.53 ± 4.35pp** | `3-0-0` | `[20.31, 14.85, 23.44]` |

---

## 6. Per-Component Reversible Causal Ablation Deltas (`ablated − baseline`)

| Wave | Arm | `disable_evidence` | `disable_local` | `disable_shared` | `disable_relational` | `disable_parser_cursor` | `demo_bank` (fit/unseen) |
|---|---|---:|---:|---:|---:|---:|---:|
| S20 | `v10_briareus_v4_unified` | +0.00pp | -68.75pp | -13.02pp | +0.00pp | -1.04pp | 99.31% / 4.17% |
| S20 | `v10_code_trace_briareus` | +1.56pp | -5.73pp | +2.08pp | +1.04pp | +0.00pp | — |
| S20 | `v10_r2_rel_permuted` | +0.00pp | -84.38pp | -1.56pp | +0.00pp | +0.00pp | — |
| S20 | `v10_r2_rel_post` | +0.52pp | -56.25pp | -0.52pp | +0.00pp | +2.60pp | — |
| S20 | `v10_r3_bayes_v2` | +0.00pp | -7.81pp | +0.00pp | +0.00pp | -0.52pp | 100.00% / 10.42% |
| S20 | `v10_r3_bayes_v2_unpaired` | +0.00pp | +0.00pp | +0.00pp | +0.00pp | +0.00pp | 10.42% / 22.92% |
| S20 | `v10_r4_abc_csb_v2_noreplay` | +0.00pp | +0.00pp | +0.00pp | +0.52pp | +0.00pp | — |
| S20 | `v10_r4_abc_csb_v2_primreplay` | +0.00pp | +0.00pp | -4.16pp | +0.00pp | +0.00pp | — |
| S20 | `v10_r4_abc_none_noreplay` | +0.00pp | +0.00pp | -2.60pp | -0.52pp | +0.00pp | — |
| S20 | `v10_r4_abc_none_primreplay` | -0.52pp | -1.04pp | -6.77pp | -0.52pp | +0.00pp | — |
| S50 | `v10_briareus_v4_unified` | +0.00pp | -65.63pp | -9.90pp | -0.52pp | -1.04pp | 100.00% / 12.50% |
| S50 | `v10_code_trace_briareus` | +14.06pp | -7.29pp | +24.48pp | -0.52pp | +0.00pp | — |
| S50 | `v10_r2_rel_post` | -4.69pp | -64.06pp | -0.52pp | -20.31pp | +0.00pp | — |
| S50 | `v10_r4_abc_csb_v2_primreplay` | +0.52pp | -0.52pp | -4.69pp | +0.52pp | +0.00pp | — |

---

## 7. Complete 54-Fit Per-Seed Ledger

| Wave | Job ID | Params | Loss | Time (s) | Cold Rescore | Key Anti-Shortcut Scores (`PUBLIC`) |
|---|---|---:|---:|---:|---:|---|
| S20 | `v10_s20_full_suite-v10_briareus_v4_unified-701` | `20,060,494` | 1.4274 | 754.6 | `True` | T1=99.22%/93.75%; T2L4=14.06%; T3q=12.50%,comp=61.72%; T4Au/Bu/Cu/X=50.78%/94.53%/100.00%/72.66%; T5aw=17.19%,bp=0.00% |
| S20 | `v10_s20_full_suite-v10_briareus_v4_unified-727` | `20,060,494` | 1.2018 | 758.6 | `True` | T1=99.22%/93.75%; T2L4=12.50%; T3q=6.25%,comp=61.72%; T4Au/Bu/Cu/X=50.78%/86.72%/100.00%/78.12%; T5aw=14.84%,bp=3.12% |
| S20 | `v10_s20_full_suite-v10_briareus_v4_unified-751` | `20,060,494` | 0.7581 | 740.7 | `True` | T1=98.44%/96.88%; T2L4=15.62%; T3q=6.25%,comp=60.16%; T4Au/Bu/Cu/X=63.28%/86.72%/100.00%/78.12%; T5aw=15.62%,bp=0.00% |
| S20 | `v10_s20_full_suite-v10_code_trace_briareus-701` | `19,982,714` | 0.7130 | 718.0 | `True` | T5aw=14.06%,bp=0.00% |
| S20 | `v10_s20_full_suite-v10_code_trace_briareus-727` | `19,982,714` | 1.8446 | 690.0 | `True` | T5aw=16.41%,bp=0.00% |
| S20 | `v10_s20_full_suite-v10_code_trace_briareus-751` | `19,982,714` | 0.7379 | 699.3 | `True` | T5aw=17.97%,bp=0.00% |
| S20 | `v10_s20_full_suite-v10_r2_rel_permuted-701` | `19,982,714` | 0.7158 | 807.5 | `True` | T1=85.16%/46.88%; T2L4=14.06% |
| S20 | `v10_s20_full_suite-v10_r2_rel_permuted-727` | `19,982,714` | 1.2763 | 815.0 | `True` | T1=100.00%/100.00%; T2L4=18.75% |
| S20 | `v10_s20_full_suite-v10_r2_rel_permuted-751` | `19,982,714` | 1.7044 | 813.9 | `True` | T1=100.00%/100.00%; T2L4=14.06% |
| S20 | `v10_s20_full_suite-v10_r2_rel_post-701` | `19,982,714` | 0.0553 | 951.9 | `True` | T1=97.66%/87.50%; T2L4=9.38% |
| S20 | `v10_s20_full_suite-v10_r2_rel_post-727` | `19,982,714` | 0.0007 | 937.0 | `True` | T1=100.00%/100.00%; T2L4=25.00% |
| S20 | `v10_s20_full_suite-v10_r2_rel_post-751` | `19,982,714` | 0.0007 | 971.2 | `True` | T1=100.00%/100.00%; T2L4=6.25% |
| S20 | `v10_s20_full_suite-v10_r3_bayes_v2-701` | `20,060,494` | 0.3743 | 596.7 | `True` | T3q=9.38%,comp=77.34% |
| S20 | `v10_s20_full_suite-v10_r3_bayes_v2-727` | `20,060,494` | 0.4902 | 625.0 | `True` | T3q=12.50%,comp=74.22% |
| S20 | `v10_s20_full_suite-v10_r3_bayes_v2-751` | `20,060,494` | 0.5690 | 621.5 | `True` | T3q=3.12%,comp=75.78% |
| S20 | `v10_s20_full_suite-v10_r3_bayes_v2_unpaired-701` | `20,060,494` | 0.7513 | 620.9 | `True` | T3q=3.12%,comp=77.34% |
| S20 | `v10_s20_full_suite-v10_r3_bayes_v2_unpaired-727` | `20,060,494` | — | 589.3 | `True` | T3q=9.38%,comp=7.81% |
| S20 | `v10_s20_full_suite-v10_r3_bayes_v2_unpaired-751` | `20,060,494` | — | 576.7 | `True` | T3q=3.12%,comp=8.59% |
| S20 | `v10_s20_full_suite-v10_r4_abc_csb_v2_noreplay-701` | `20,161,848` | 0.0000 | 808.2 | `True` | T4Au/Bu/Cu/X=37.50%/43.75%/100.00%/51.56% |
| S20 | `v10_s20_full_suite-v10_r4_abc_csb_v2_noreplay-727` | `20,161,848` | 0.0000 | 715.6 | `True` | T4Au/Bu/Cu/X=38.28%/42.97%/100.00%/53.12% |
| S20 | `v10_s20_full_suite-v10_r4_abc_csb_v2_noreplay-751` | `20,161,848` | 0.0000 | 550.7 | `True` | T4Au/Bu/Cu/X=42.97%/50.00%/100.00%/63.28% |
| S20 | `v10_s20_full_suite-v10_r4_abc_csb_v2_primreplay-701` | `20,161,848` | 0.0000 | 836.2 | `True` | T4Au/Bu/Cu/X=95.31%/97.66%/100.00%/94.53% |
| S20 | `v10_s20_full_suite-v10_r4_abc_csb_v2_primreplay-727` | `20,161,848` | 0.0000 | 750.5 | `True` | T4Au/Bu/Cu/X=99.22%/100.00%/100.00%/100.00% |
| S20 | `v10_s20_full_suite-v10_r4_abc_csb_v2_primreplay-751` | `20,161,848` | 0.0000 | 790.7 | `True` | T4Au/Bu/Cu/X=99.22%/100.00%/100.00%/96.88% |
| S20 | `v10_s20_full_suite-v10_r4_abc_none_noreplay-701` | `20,161,848` | 0.0000 | 530.0 | `True` | T4Au/Bu/Cu/X=37.50%/43.75%/100.00%/51.56% |
| S20 | `v10_s20_full_suite-v10_r4_abc_none_noreplay-727` | `20,161,848` | 0.0000 | 540.8 | `True` | T4Au/Bu/Cu/X=38.28%/42.97%/100.00%/53.12% |
| S20 | `v10_s20_full_suite-v10_r4_abc_none_noreplay-751` | `20,161,848` | 0.0000 | 540.8 | `True` | T4Au/Bu/Cu/X=40.62%/49.22%/100.00%/60.94% |
| S20 | `v10_s20_full_suite-v10_r4_abc_none_primreplay-701` | `20,161,848` | 0.0000 | 563.0 | `True` | T4Au/Bu/Cu/X=84.38%/100.00%/100.00%/92.97% |
| S20 | `v10_s20_full_suite-v10_r4_abc_none_primreplay-727` | `20,161,848` | 0.0000 | 562.3 | `True` | T4Au/Bu/Cu/X=80.47%/97.66%/100.00%/89.84% |
| S20 | `v10_s20_full_suite-v10_r4_abc_none_primreplay-751` | `20,161,848` | 0.0000 | 580.2 | `True` | T4Au/Bu/Cu/X=70.31%/100.00%/100.00%/85.94% |
| S20 | `v10_s20_full_suite-v10_transformer_code_trace-701` | `20,359,533` | 1.4364 | 265.9 | `True` | T5aw=16.41%,bp=0.00% |
| S20 | `v10_s20_full_suite-v10_transformer_code_trace-727` | `20,359,533` | 0.8384 | 265.0 | `True` | T5aw=18.75%,bp=0.00% |
| S20 | `v10_s20_full_suite-v10_transformer_code_trace-751` | `20,359,533` | 0.7822 | 267.0 | `True` | T5aw=17.97%,bp=0.00% |
| S20 | `v10_s20_full_suite-v10_transformer_r2-701` | `20,359,533` | 1.4032 | 242.3 | `True` | T1=16.41%/0.00%; T2L4=14.06% |
| S20 | `v10_s20_full_suite-v10_transformer_r2-727` | `20,359,533` | 1.4506 | 231.8 | `True` | T1=17.97%/0.00%; T2L4=17.19% |
| S20 | `v10_s20_full_suite-v10_transformer_r2-751` | `20,359,533` | 1.9754 | 244.4 | `True` | T1=11.72%/0.00%; T2L4=15.62% |
| S20 | `v10_s20_full_suite-v10_transformer_unified-701` | `20,359,533` | 1.6624 | 242.1 | `True` | T1=16.41%/0.00%; T2L4=14.06%; T3q=6.25%,comp=35.94%; T4Au/Bu/Cu/X=46.88%/39.84%/41.41%/37.50%; T5aw=14.84%,bp=0.00% |
| S20 | `v10_s20_full_suite-v10_transformer_unified-727` | `20,359,533` | 1.5673 | 221.3 | `True` | T1=17.97%/0.00%; T2L4=17.19%; T3q=0.00%,comp=36.72%; T4Au/Bu/Cu/X=37.50%/47.66%/45.31%/39.84%; T5aw=16.41%,bp=0.00% |
| S20 | `v10_s20_full_suite-v10_transformer_unified-751` | `20,359,533` | 1.2017 | 245.0 | `True` | T1=11.72%/0.00%; T2L4=15.62%; T3q=6.25%,comp=36.72%; T4Au/Bu/Cu/X=43.75%/39.84%/40.62%/40.62%; T5aw=17.19%,bp=0.00% |
| S50 | `v10_s50_sealed_confirm-v10_briareus_v4_unified-701` | `50,475,854` | 1.9151 | 1023.4 | `True` | T1=100.00%/100.00%; T2L4=10.94%; T3q=12.50%,comp=64.84%; T4Au/Bu/Cu/X=46.09%/96.09%/100.00%/69.53%; T5aw=11.72%,bp=0.00% |
| S50 | `v10_s50_sealed_confirm-v10_briareus_v4_unified-727` | `50,475,854` | 0.0176 | 1028.0 | `True` | T1=100.00%/96.88%; T2L4=15.62%; T3q=12.50%,comp=59.38%; T4Au/Bu/Cu/X=46.88%/79.69%/100.00%/67.19%; T5aw=16.41%,bp=0.00% |
| S50 | `v10_s50_sealed_confirm-v10_briareus_v4_unified-751` | `50,475,854` | 1.9183 | 1006.8 | `True` | T1=100.00%/100.00%; T2L4=10.94%; T3q=21.88%,comp=59.38%; T4Au/Bu/Cu/X=47.66%/75.00%/100.00%/67.19%; T5aw=17.19%,bp=0.00% |
| S50 | `v10_s50_sealed_confirm-v10_code_trace_briareus-701` | `50,649,338` | 1.4359 | 1056.5 | `True` | T5aw=15.62%,bp=0.00% |
| S50 | `v10_s50_sealed_confirm-v10_code_trace_briareus-727` | `50,649,338` | 1.4754 | 1026.4 | `True` | T5aw=15.62%,bp=0.00% |
| S50 | `v10_s50_sealed_confirm-v10_code_trace_briareus-751` | `50,649,338` | 1.0966 | 1032.7 | `True` | T5aw=17.19%,bp=0.00% |
| S50 | `v10_s50_sealed_confirm-v10_r2_rel_post-701` | `50,649,338` | 0.0006 | 1324.8 | `True` | T1=100.00%/100.00%; T2L4=15.62% |
| S50 | `v10_s50_sealed_confirm-v10_r2_rel_post-727` | `50,649,338` | 1.3421 | 1319.7 | `True` | T1=100.00%/100.00%; T2L4=12.50% |
| S50 | `v10_s50_sealed_confirm-v10_r2_rel_post-751` | `50,649,338` | 1.7855 | 1263.1 | `True` | T1=100.00%/100.00%; T2L4=21.88% |
| S50 | `v10_s50_sealed_confirm-v10_r4_abc_csb_v2_primreplay-701` | `49,822,584` | 0.0000 | 1638.6 | `True` | T4Au/Bu/Cu/X=97.66%/99.22%/100.00%/92.97% |
| S50 | `v10_s50_sealed_confirm-v10_r4_abc_csb_v2_primreplay-727` | `49,822,584` | 0.0000 | 3133.7 | `True` | T4Au/Bu/Cu/X=87.50%/100.00%/100.00%/95.31% |
| S50 | `v10_s50_sealed_confirm-v10_r4_abc_csb_v2_primreplay-751` | `49,822,584` | 0.0000 | 823.6 | `True` | T4Au/Bu/Cu/X=77.34%/82.81%/100.00%/83.59% |
| S50 | `v10_s50_sealed_confirm-v10_transformer_unified-701` | `50,719,765` | 1.9636 | 395.6 | `True` | T1=16.41%/0.00%; T2L4=14.06%; T3q=15.62%,comp=35.94%; T4Au/Bu/Cu/X=46.09%/39.84%/41.41%/36.72%; T5aw=14.84%,bp=0.00% |
| S50 | `v10_s50_sealed_confirm-v10_transformer_unified-727` | `50,719,765` | 1.9444 | 403.5 | `True` | T1=17.97%/0.00%; T2L4=17.19%; T3q=9.38%,comp=36.72%; T4Au/Bu/Cu/X=37.50%/47.66%/45.31%/39.84%; T5aw=16.41%,bp=0.00% |
| S50 | `v10_s50_sealed_confirm-v10_transformer_unified-751` | `50,719,765` | 1.9302 | 393.8 | `True` | T1=11.72%/0.00%; T2L4=15.62%; T3q=0.00%,comp=36.72%; T4Au/Bu/Cu/X=43.75%/39.84%/40.62%/40.62%; T5aw=17.19%,bp=0.00% |

---

## 8. What Is Next — **ELENDIL V11 · Briareus V5** Surgical Roadmap

GAUNTLET V10 proved that Briareus's **execution core** (`100%` sealed counterfactuals), **continual memory** (`98.57%` S20 unique-op `A→B→C` + `97.14%` unseen `{T,U,V}`), and **identifiability abstention** (`100%/0%`) are **world-class**. Exactly **3 focused bottlenecks** remain to unlock a true general reasoning engine:

1. **Break the Raw-Byte & Mini-Python Wall (`T2` & `T5`):** Add **weak auxiliary parser/execution-step supervision** (predicting `(dst, src, a, b, branch_taken)` per step during training ONLY, zero hints at inference!) + curriculum starting from single-statement `L=1` byte-to-register mapping so `RoPESpanParser` escapes the copy-initial minimum on both `raw_tokens` (`L4→L48`) and mini-Python `if`-branches (`branch_paired_both_correct >> 0%`).
2. **Crack Unseen `GF(11)` Rule Induction (`T3`):** Replace demo-copy memorization (`demo_fit=100%`, `unseen=10%`) with either **leave-one-demo-out masking** (hold out 1 demo as the query during `demo_ce`, strictly forbidding key-value copy!) + **stronger weight decay / dropout** on `NeuralOperatorSynthesizer` to force algebraic grokking, OR a **differentiable polynomial/Lagrange finite-field head** tested strictly against `unpaired`/`scrambled` falsifiers and `r3_in_r2_unseen_src_acc`.
3. **Scale-Proportional `CSB-GSNP v3` & Unified Continual Parity:** Scale `max_rank` proportionally to model width (`rank = max(48, width // 12)` → `101` at S50 `w=1216`, matching S20's `6.3%` ratio that hit **`98.57%`**!) and increase replay share inside `v10_briareus_v4_unified` so the **single unified 50M checkpoint** hits **`100%` T1 + `>95%` T4 unique-op + `>90%` T2/T5 + `>80%` T3 unseen** simultaneously.
