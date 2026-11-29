# Avendi V8-Y6 (Y5.5 Closure & Unified Cognitive Architecture) · Owner GPU Run & Independent Audit

> **ERRATUM (2026-11-29, CPU checkpoint replay, see [Section 6](#6-erratum-cpu-checkpoint-replay)).** The `Y6-X`/`Y6-U` task generator tied depth to condition: in training every `complete` episode has depth 1, every `missing_bridge` depth 2 and every `memory_multi_turn` depth 3. The executor never saw a multi-hop `complete` chain. The `G2_exec_cat_vs_dense_depth4to6` PASS and the depth `4..6` rates below mostly reflect `missing_bridge` decisions, not traversal, and statements below that the executors were "trained on depths 1..3" overstate their exposure. The Y6 architecture is therefore **untested**, not refuted, on long-horizon traversal.

**Direct Answer on Completeness & Runtime.** **Yes — `AVENDI_Y6_FULL.zip` is a complete 100% FULL production run**, not a partial run or canary (`engineering_canary = false`, `60/60 dev`, `57/57 confirm`, `errors = []`, `pending = []`, `confirm_pending = []`, global `CONFIRM_LOCK.json` sealed). Total summed single-GPU execution time across all workers is **`3,727.79` GPU-seconds (`62.13` GPU-minutes)**. Executed concurrently across **2× NVIDIA T4 GPUs** (`~31.1` compute-minutes in ideal parallel utilization plus wave orchestration, checkpointing/pruning, and preflight checks), the observed **~46-minute wall-clock duration** matches the full 60-job schedule cleanly. Only the three optional diagnostic `Y55-Bridge` jobs (`s7, s19, s41`) returned `BLOCKED` (`0.0 s`) because `AVENDI_Y4_FULL.zip` and `AVENDI_Y5_FULL.zip` were not mounted under `/kaggle/input`; per protocol, optional diagnostics did not block confirmation.

**Scientific Decision.** Five mechanism findings emerge on pre-registered confirmation (`seeds 7, 19, 41`, `SCORER_VERSION = avendi_y6_scorer_v1`):
1. **Continual retention passes with a total plasticity trade-off (`Y55-F`):** `new` uncapped fine-tuning on `INVERT_ROLES` reaches `16/16` (`100%`) at every seed but erases `100%` of the familiar reader skill (`0/16`), whereas `new_cap` (`radial_norm_cap`) retains `16/16` (`100%`) of familiar syntax (`G4_y55_f_cap_vs_new_old` **PASS**, `+100.00` pp, 95% CI `[+100.00, +100.00]`) while learning `0/16` (`0%`) of the inverted task.
2. **Y5.5 Donor Composition saturates at ceiling without IIT differentiation (`Y55-C`):** Both parent (`parent_ep`) and all three children (`ordinary`, `iit`, `sham`) score `512/512` (`100%`) on finite `1..4`-hop panels and `384/384` (`100%`) on every intervention probe (`actual_donor = wrong_donor = unpatched = 100%`), leaving zero headroom for counterfactual IIT attribution.
3. **Syntax Reader masters familiar multi-grammar extraction but fails zero-shot unseen grammars (`Y6-R`):** On held-out familiar items across `G0..G3`, both `procedural` and `fixed3` score `16/16` (`100%`) complete families at all three seeds versus `0/16` for `procedural_sham` (`+100.00` pp genuine span-link grounding). On unseen `G4_table_unseen` / `G5_english_unseen`, both score `0/16` (`0%`): `G4` Markdown tables produce `0/64` extracted rows at every seed, while `G5` prose extracts `62/64` exact row counts at seed 7 (`34/64` at seed 41) without recovering every query span cleanly.
4. **Categorical Halting Executor beats Dense out-of-distribution (`Y6-X`):** On unseen depths `4..6`, `cat_halt` outperforms `dense_halt` in `3/3` seeds (`19.79%` vs `14.58%`, `G2_exec_cat_vs_dense_depth4to6` **PASS**), and cleanly beats `cat_sham` (`11.98%` vs `0.00%`), but suffers heavy over-abstention (`112` `complete` and `68` `memory_multi_turn` cases in seed 7 wrongly predicted `ABSTAIN`), keeping overall multi-condition accuracy at `20.96%` (`cat_halt`) and `17.45%` (`cont_halt`).
5. **End-to-End Unified Pipeline bottlenecks on front-end `G4`/`G5` parse failure (`Y6-U`):** Because `Y6-U` evaluates end-to-end on raw unseen grammars (`G4`/`G5`), front-end reader extraction failures starve `avendi6_cat` (`0.69%` mean family rate; `2.08%, 0.00%, 0.00%`) and `avendi6_cont` (`5.56%`; `0.00%, 0.00%, 16.67%`). Single-seed runs of end-to-end monolithic byte baselines solve `G4_table_unseen` cases directly on seed 7 (`mono_s20`: `20.83%`, `mono_s3`: `10.42%`) before collapsing to `0/48` on seeds 19 and 41.

All curated numbers, SHA-256 digests, per-stage timings, and error decompositions are stored in [METRICS.json](METRICS.json). Protocol source specification: [GEMINI_AVENDI_V8_Y6.md](../../../research/avendi/GEMINI_AVENDI_V8_Y6.md).

---

## 1. Custody, Completeness & Dual-T4 Runtime Breakdown

| Verification Item | Observed Archive Record |
|---|---|
| Archive & Size | `AVENDI_Y6_FULL.zip` (`1,081,052,395` bytes; kept outside Git per `AGENTS.md`) |
| Archive SHA-256 | `1edf8403508888f7ad00d2a3e669f44262aa0be412f4dcd11bc21e0e902bf4e4` |
| Pinned Code & Protocol | Commit `76119f8d7923ce1a9578d895a7c7ef001a4e08e1`; Protocol SHA-256 `070a8c1fc5aabb322a7eae6f911507f61e84a0cc4d2873f77543db7ebdd4cd52` |
| Archive Integrity (`verify_session_archive`) | `verified = true` across all `1,219` ZIP members; required manifests present |
| Independent Rescore (`rescore_y6_evidence`) | `VERIFIED_FROM_EVIDENCE_ONLY`, `rescored_count = 117` (`60 dev` + `57 confirm`), `defects = []` |
| Execution & Canary Flag | `execution = FINISHED_WITH_BLOCKS`, `engineering_canary = false`, `errors = []`, `pending = []`, `confirm_pending = []` |
| Global Embargo (`CONFIRM_LOCK.json`) | `authorized = true`, `eligible = 57`, `exclusions = {}`, `3` diagnostic `Y55-Bridge` entries isolated as `BLOCKED` |

### Runtime & Compute Schedule by Stage

Why 46 wall-clock minutes equals a 100% full run on `2×T4`:

| Stage | Jobs (Dev / Conf) | Updates / Dev Job | Statuses | Dev GPU-Seconds | Confirm GPU-Seconds | Total GPU-Seconds |
|---|---:|---:|---|---:|---:|---:|
| `Y55-C` (Donor composition closure) | 12 / 12 | 512 | `12 COMPLETE` | 183.94 s | 26.77 s | 210.71 s |
| `Y55-F` (Continual retention & cap) | 9 / 9 | 512 | `9 COMPLETE` | 415.04 s | 22.84 s | 437.89 s |
| `Y55-Bridge` (Optional Y4/Y5 replay) | 3 / 0 | 0 | `3 BLOCKED` | 0.00 s | 0.00 s | 0.00 s |
| `Y6-R` (Syntax reader procedural) | 9 / 9 | 1,024 | `9 COMPLETE` | 722.38 s | 18.86 s | 741.24 s |
| `Y6-X` (Halting, VoI & memory exec) | 12 / 12 | 1,024 | `12 COMPLETE` | 437.30 s | 81.44 s | 518.75 s |
| `Y6-U` (Unified vs monolithic showdown) | 15 / 15 | 1,024 / 1,536 | `15 COMPLETE` | 1,637.32 s | 181.89 s | 1,819.21 s |
| **Total (59 waves)** | **60 / 57** | **Full registered** | **57 COMPLETE, 3 BLOCKED** | **3,395.98 s** | **331.81 s** | **3,727.79 s (`62.13 GPU-min`)** |

---

## 2. Confirmation Contrast Matrix (`confirm`, Seeds 7, 19, 41)

All 13 pre-registered contrasts computed inside `ANALYSIS.json` (`matrix.confirm`):

| Contrast | Threshold | Seed Pairs `(s7, s19, s41)` Δ | Mean Δ | 95% t-Interval | Gate |
|---|---|---|---:|---:|---|
| `G1_reader_familiar_retention` (`proc - fixed3`, fam) | `>= -0.05` | `(0.0000, 0.0000, 0.0000)` | `+0.0000` | `[+0.0000, +0.0000]` | **PASS** |
| `G1_reader_proc_vs_fixed3_unseen` (`G4/G5`) | `>= +0.25` | `(0.0000, 0.0000, 0.0000)` | `0.0000` | `[0.0000, 0.0000]` | FAIL |
| `G1_reader_proc_vs_sham_unseen` (`G4/G5`) | `>= +0.25` | `(0.0000, 0.0000, 0.0000)` | `0.0000` | `[0.0000, 0.0000]` | FAIL |
| `G2_exec_cat_vs_dense_depth4to6` (`d4..6`) | `> 0.00` | `(+0.0312, +0.0938, +0.0312)` | **`+0.0521`** | `[-0.0376, +0.1417]` | **PASS** |
| `G2_exec_cat_memory_vs_erase` (`memory - erase`) | `> 0.00` | `(0.0000, 0.0000, 0.0000)` | `0.0000` | `[0.0000, 0.0000]` | FAIL |
| `G3_unified_cat_vs_mono_s3` (unseen `G4/G5`) | `>= +0.35` | `(-0.0833, 0.0000, 0.0000)` | `-0.0278` | `[-0.1473, +0.0917]` | FAIL |
| `G3_unified_cat_vs_mono_s20` (unseen `G4/G5`) | `>= +0.35` | `(-0.1875, 0.0000, 0.0000)` | `-0.0625` | `[-0.3314, +0.2064]` | FAIL |
| `G3_unified_cat_vs_sham` (unseen `G4/G5`) | `>= +0.35` | `(+0.0208, 0.0000, 0.0000)` | `+0.0069` | `[-0.0229, +0.0368]` | FAIL |
| `G3_unified_cont_vs_mono_s3` (unseen `G4/G5`) | `>= +0.35` | `(-0.1042, 0.0000, +0.1667)` | `+0.0208` | `[-0.3185, +0.3602]` | FAIL |
| `G4_y55_c_actual_donor` (`iit - sham`) | `>= +0.05` | `(0.0000, 0.0000, 0.0000)` | `0.0000` | `[0.0000, 0.0000]` | FAIL |
| `G4_y55_c_iit_vs_ordinary` (panel mean) | `>= +0.05` | `(0.0000, 0.0000, 0.0000)` | `0.0000` | `[0.0000, 0.0000]` | FAIL |
| `G4_y55_c_iit_vs_sham` (panel mean) | `>= +0.05` | `(0.0000, 0.0000, 0.0000)` | `0.0000` | `[0.0000, 0.0000]` | FAIL |
| `G4_y55_f_cap_vs_new_old` (old retention Δ) | `>= +0.25` | `(+1.0000, +1.0000, +1.0000)` | **`+1.0000`** | `[+1.0000, +1.0000]` | **PASS** |

Exact pooled McNemar tests on `Y6-U` (`n = 1,152` confirm episodes, Holm-Bonferroni corrected `m = 3`):
- `avendi6_cat` vs `mono_s20`: `30` treatment-only vs `149` baseline-only (`Δ = -10.33` pp, `p_raw = 3.60e-20`, `p_adj = 1.08e-19`).
- `avendi6_cat` vs `mono_s3`: `28` treatment-only vs `105` baseline-only (`Δ = -6.68` pp, `p_raw = 1.12e-11`, `p_adj = 2.24e-11`).
- `avendi6_cat` vs `avendi6_sham`: `22` treatment-only vs `8` baseline-only (`Δ = +1.22` pp, `p_raw = 0.0161`, `p_adj = 0.0161`).

---

## 3. Part I — Y5.5 Closure (`Y55-C`, `Y55-F`, `Y55-Bridge`)

### `Y55-C` — Corrected Donor Training & Ceiling Saturation

All 12 `Y55-C` confirmation runs (`parent_ep`, `ordinary`, `iit`, `sham` × 3 seeds, `512` dev updates) reached `100.00%`:

| Arm (Confirm, 3 seeds each) | Finite Panels `(1..4 hops)` | `actual_donor` | `wrong_donor` | `unpatched` | `base_output` |
|---|---:|---:|---:|---:|---:|
| `Y55-C-parent_ep` | `512 / 512` (`100.00%`) | `—` | `—` | `—` | `—` |
| `Y55-C-ordinary` | `512 / 512` (`100.00%`) | `384 / 384` (`100%`) | `384 / 384` (`100%`) | `384 / 384` (`100%`) | `0 / 384` (`0%`) |
| `Y55-C-iit` | `512 / 512` (`100.00%`) | `384 / 384` (`100%`) | `384 / 384` (`100%`) | `384 / 384` (`100%`) | `0 / 384` (`0%`) |
| `Y55-C-sham` | `512 / 512` (`100.00%`) | `384 / 384` (`100%`) | `384 / 384` (`100%`) | `384 / 384` (`100%`) | `0 / 384` (`0%`) |

*Finding.* `parent_ep` had `has_headroom = false` because categorical width-128 already solves all finite 1–4-hop graphs (`512/512`). Furthermore, `wrong_donor` and `unpatched` both returned `384/384` across depths 2–4, showing the intervention test did not pit genuinely counterfactual intermediate states against the unpatched path; IIT separation therefore requires a non-saturated task with true counterfactual donor swaps.

### `Y55-F` — Qualified Continual Preservation (`INVERT_ROLES` from `Y6-R-procedural`)

| Arm (Confirm, `s7 / s19 / s41`) | Parent New Skill | New Task (`INVERT_ROLES`) | Old Skill Retained (Familiar) | Plasticity vs Stability Verdict |
|---|---:|---:|---:|---|
| `Y55-F-new` (uncapped) | `0/16` (`0%`) | `16/16, 16/16, 16/16` (`100.00%`) | `0/16, 0/16, 0/16` (`0.00%`) | Total new acquisition + total catastrophic forgetting |
| `Y55-F-new_cap` (radial norm cap) | `0/16` (`0%`) | `0/16, 0/16, 0/16` (`0.00%`) | `16/16, 16/16, 16/16` (`100.00%`) | Total preservation (`G4 PASS`, `+100 pp`), zero new learning |
| `Y55-F-old_control` (replay control) | `0/16` (`0%`) | `0/16, 0/16, 0/16` (`0.00%`) | `16/16, 16/16, 16/16` (`100.00%`) | Stable baseline control |

*Finding.* Unlike Y4/Y5 (where byte parents failed pre-qualification at `0%`), `Y55-F` had a `100%` qualified procedural reader parent and cleanly demonstrated the classic **all-or-nothing plasticity-stability cliff**: uncapped updates erase 100% of old syntax (`16/16 -> 0/16`), while the radial norm cap locks weights too tightly to invert edge roles (`0/16` on `new`).

---

## 4. Part II — Avendi-6 Unified Architecture (`Y6-R`, `Y6-X`, `Y6-U`)

### `Y6-R` — Procedural 4-Grammar Syntax Reader

Trained on `G0_arrow`, `G1_bracket`, `G2_json`, `G3_english_train` (`procedural`) vs 3 fixed templates (`fixed3`) and label-shuffled control (`procedural_sham`), `1,024` dev updates:

| Arm (Confirm, `s7 / s19 / s41`) | Familiar Complete Families (`G0..G3`) | Unseen Complete Families (`G4/G5`) | `G4_table` RowCnt OK (`/64`) | `G4_table` Query OK (`/64`) | `G5_english` RowCnt OK (`/64`) | `G5_english` Query OK (`/64`) |
|---|---:|---:|---|---|---|---:|
| `Y6-R-procedural` | **`16/16, 16/16, 16/16` (`100.0%`)** | `0/16, 0/16, 0/16` (`0.0%`) | `0, 0, 0` (`64` zero-rows) | `5, 0, 14` | **`62, 0, 34`** | `44, 0, 0` |
| `Y6-R-fixed3` | **`16/16, 16/16, 16/16` (`100.0%`)** | `0/16, 0/16, 0/16` (`0.0%`) | `0, 0, 0` (`64` zero-rows) | `4, 0, 30` | `0, 14, 0` | `22, 0, 0` |
| `Y6-R-procedural_sham` | `0/16, 0/16, 0/16` (`0.0%`) | `0/16, 0/16, 0/16` (`0.0%`) | `0, 0, 0` | `0, 0, 0` | `0, 0, 0` | `0, 0, 0` |

*Diagnosis.* Zero-shot structural transfer failed cleanly for two distinct reasons:
- **Lexical/layout OOD collapse on `G4_table_unseen`:** The byte/local-conv tagger emitted `0` extracted rows on `64/64` Markdown-table prompts (`| KEY | VAL |`) across **all** runs and seeds — the model relies on inline separators (`->`, `=>`, `:`) learned from `G0..G3`.
- **Partial English generalization without complete family invariance (`G5_english_unseen`):** Procedural 4-grammar training enabled `62/64` (`s7`) and `34/64` (`s41`) exact edge-count extraction on held-out English sentences (compared to `0/64` and `0/64` for `fixed3` on `s7`/`s41`), but dropped query extraction on `20/64` (`s7`) or `64/64` (`s41`), costing every 8-cell family.

### `Y6-X` — Learned-Halting, Bellman VoI & Persistent `K=16` Memory Executor

Trained strictly on depths `1..3` without step-count hints, evaluated zero-shot across depths `2, 3, 4, 5, 6, 8` and three conditions (`complete`, `missing_bridge` VoI, `memory_multi_turn`):

| Arm (Confirm Mean, `s7 / s19 / s41`) | Overall Family Rate | Case Accuracy | Depth `4..6` Rate (`s7 / s19 / s41`) | Mean VoI Regret | `complete` | `missing_bridge` | `memory_multi_turn` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Y6-X-cat_halt` | **`11.98%`** (`15.6 / 14.1 / 6.3%`) | **`20.96%`** | **`19.79%`** (`21.9 / 25.0 / 12.5%`) | **`0.4409`** | `1.52%` | **`28.57%`** | `6.35%` |
| `Y6-X-cont_halt` | `11.46%` (`4.7 / 25.0 / 4.7%`) | `17.45%` | `19.79%` (`9.4 / 40.6 / 9.4%`) | `0.5720` | `0.00%` | `25.40%` | **`9.52%`** |
| `Y6-X-dense_halt` | `7.81%` (`10.9 / 7.8 / 4.7%`) | `13.41%` | `14.58%` (`18.8 / 15.6 / 9.4%`) | `0.5762` | `0.00%` | `19.05%` | `4.76%` |
| `Y6-X-cat_sham` | `0.00%` (`0 / 0 / 0%`) | `2.73%` | `0.00%` | `0.6921` | `0.00%` | `0.00%` | `0.00%` |

Causal ablation means (`overall family rate` unablated -> `erase_memory` / `shuffle_memory` / `disable_halt` / `disable_voi`):
- **`cat_halt`:** `11.98%` -> `11.46%` / `10.42%` / **`7.29%`** / `11.98%` (disabling halting cuts `s19` from `14.06% -> 3.12%` and `s41` from `6.25% -> 1.56%`, verifying causal halting usage on `missing_bridge`).
- **`cont_halt`:** `11.46%` -> `11.46%` / `11.46%` / `10.94%` / `11.46%`.
- **Operation confusion (confirm `cat_halt-s7`, `512` cases):** `112` `complete` (`ANSWER`) cases and `68` `memory_multi_turn` (`ANSWER`) cases wrongly predicted `ABSTAIN`, and `36` `missing_bridge` (`QUERY`) cases wrongly predicted `ABSTAIN`. Without an explicit horizon hint, the `halt_head` threshold fires conservatively mid-traversal, truncating multi-hop chains before reaching the terminal sink (hence `memory_multi_turn` hits primarily on `FORGET -> ABSTAIN` episodes, explaining why `erase_memory` did not reduce overall score on `s7`).

### `Y6-U` — End-to-End Unified Showdown vs Parameter-Matched `mono_s3` & ~6× `mono_s20`

Evaluated end-to-end from raw UTF-8 prompts rendered in **unseen** `G4_table_unseen` and `G5_english_unseen` grammars (`48` families / `384` episodes per seed):

| Arm (Confirm Mean, `s7 / s19 / s41`) | Overall Family Rate | Case Accuracy | `d4..6` Rate | VoI Regret | `complete` | `missing_bridge` | `memory` | `G4_table` | `G5_english` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Y6-U-avendi6_cat` | `0.69%` (`2.1 / 0.0 / 0.0%`) | `2.60%` | `0.00%` | `0.7585` | `0.00%` | `0.00%` | `2.08%` | `0.00%` | `1.39%` |
| `Y6-U-avendi6_cont` | `5.56%` (`0.0 / 0.0 / 16.7%`) | `8.25%` | `11.11%` | `0.6842` | `0.00%` | `16.67%` | `0.00%` | `11.11%` | `0.00%` |
| `Y6-U-avendi6_sham` | `0.00%` (`0 / 0 / 0%`) | `1.39%` | `0.00%` | `0.6729` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| `Y6-U-mono_s3` | `3.47%` (`10.4 / 0.0 / 0.0%`) | `9.29%` | `6.94%` | `0.5818` | `0.00%` | `4.17%` | `6.25%` | `6.94%` | `0.00%` |
| `Y6-U-mono_s20` | **`6.94%`** (`20.8 / 0.0 / 0.0%`) | **`12.94%`** | `13.89%` | **`0.5779`** | `0.00%` | `14.58%` | `6.25%` | `13.89%` | `0.00%` |

*Diagnosis.* Because `Y6-U` evaluates strictly on held-out `G4`/`G5` syntax where the front-end reader emits empty or partial edge sets (`0/64` rows on `G4` in `Y6-R`), the modular agent never receives an intact graph to traverse (`0/384` `complete` families across all 9 modular runs). Monolithic `mono_s20` (`1,536` end-to-end updates) bypassed reader span supervision and partially latched onto `G4` table rows at seed 7 (`10/48`), but failed completely (`0/48`) on seeds 19 and 41 and on `G5_english_unseen` (`0%` across all seeds).

---

## 5. Concrete Engineering & Research Implications for V8-Y7

1. **Unseen Grammar Generalization (`G4`/`G5` bottleneck):** Train the reader on a broader procedural meta-grammar distribution (`key/value/query` delimiters drawn randomly per episode rather than 4 fixed named templates) and test *both* familiar-grammar end-to-end (`G0..G3`) and unseen-grammar end-to-end (`G4`/`G5`) separately so executor bottlenecks and syntax-parser bottlenecks do not conflate `Y6-U`.
2. **Decouple `halt_head` from dead-end `ABSTAIN` (`Y6-X` over-abstention):** Separately calibrate normal step termination vs missing-edge detection using explicit match-score margin + normalized step survival features, and verify >85% on depth `2..6` `complete` chains *before* combining `missing_bridge` VoI and `memory_multi_turn`.
3. **Continual Adaptation without a Binary Freeze (`Y55-F`):** Replace the hard global `radial_norm_cap` with parameter-selective consolidation (EWC/LoRA adapters or replay-mixed `INVERT_ROLES` training) so new-role adaptation does not require erasing `100%` of familiar syntax.
4. **Mount Historical Y4/Y5 Inputs When Running `Y55-Bridge`:** Attach `AVENDI_Y4_FULL.zip` and `AVENDI_Y5_FULL.zip` as Kaggle dataset inputs if cross-generation frozen checkpoint replay is desired.
## 6. Erratum: CPU checkpoint replay

Read-only replay of the saved `Y6-X` / `Y6-U` checkpoints (CPU, no training, confirm split, seeds 7/19/41).

**Depth-condition aliasing (counted from the generator, seed 7).** Train: `complete`→depth 1 only (256 cases), `missing_bridge`→depth 2, `memory_multi_turn`→depth 3. Dev and confirm: `complete`→depths 2 and 5 only; `missing_bridge`→3 and 6; `memory_multi_turn`→4 and 8. Depths 3, 4, 6 and 8 never occur under `complete`, so "depth 4..6" never measured traversal by itself.

**Traversal with halt head, VoI head and abstention bypassed** (run exactly `depth` attention steps from the query):

| Executor | Train `complete` (depth 1) case acc, s7 / s19 / s41 | Confirm `complete` family rate, s7 / s19 / s41 | Memory keep/overwrite, missing-bridge with bridge supplied |
|---|---|---|---|
| `cat_halt` | 1.000 / 0.969 / 0.625 | 0.000 / 0.136 / 0.091 | 0.000 on all seeds |
| `cont_halt` | 1.000 / 1.000 / 0.930 | 0.000 / 0.000 / 0.000 | 0.000 on all seeds |
| `dense_halt` | not measured | 0.000 on all seeds | 0.000 on all seeds |

The executors learned the one-hop lookup and did not transfer it to two or more hops. Over-abstention was real but is not the main cause: bypassing it does not recover traversal.

**`Y6-U` on familiar grammars (G0..G3), avendi6 arms only** (monolithic baselines were not replayed on CPU for seeds 19/41; `mono_s3` seed 7 familiar: family 0.208, accuracy 0.250):

| Arm | Family rate s7 / s19 / s41 | Mean | Mean accuracy | `complete` family |
|---|---|---:|---:|---:|
| `avendi6_cat` | 0.167 / 0.021 / 0.000 | 0.063 | 0.200 | 0.000 |
| `avendi6_cont` | 0.042 / 0.250 / 0.063 | 0.118 | 0.194 | 0.000 |
| `avendi6_sham` | 0.000 / 0.000 / 0.000 | 0.000 | 0.014 | 0.000 |

Familiar syntax does not rescue the unified agent, so the unseen-grammar front end was not its only bottleneck. `complete` is 0 on every arm, consistent with the executor finding.

**Consequence for Y7.** Fix the generator first: cross depth with condition, train `complete` on depths 1..3 at minimum, and require the executor to pass a CPU multi-hop gate before any unified run. Reader unseen-format failure (`G4` tables) remains a separate, verified finding.
