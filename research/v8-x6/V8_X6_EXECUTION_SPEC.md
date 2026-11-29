# AN-RA V8-X6 — Adaptive Full-Program Execution Specification

> **Design Authority:** Authored per `orchestrator_agent.md` (Level-7) on top of empirical audit `Experiment Result/V8-X5/OWNER_RUN_01.md` & `OWNER_RUN_01_METRICS.json` (`35eceaa4`).
> **Target Execution Branch:** `Elendril` (synced cleanly from `ec3a11debc810647e977381cd18c82a48f43bcf8`).

---

## 0. Execution Directive & Empirical Diagnosis of V8-X5 (`OWNER_RUN_01`)

- **Execution Agent Manual:** Read `execution_agent.md` completely before coding.
- **Target Git Branch:** `Elendril`.
- **Quality-First Override:** Reuse `anra_v5.palantiri` (`CheckpointStore`, `CampaignOrchestrator.run_registered_plan`, `ConfirmLock`, `export_session_archives`, `verify_session_archive`, `safe_extract_planthir_archive`, `batched_rollout`, `exact_mcnemar_test`, `holm_bonferroni_adjust`, `bootstrap_paired_families`, `build_pinned_kaggle_notebook`, `win_long_path`) by default; wrap or override cleanly where multi-turn Bellman evaluation, X5 donor archive reuse, adaptive inter-stage progression, differentiable episodic memory, or pre-export analysis packaging require it, documenting every override in `PALANTIRI_FEEDBACK`.
- **Preservation Rule:** Do NOT modify legacy `experiments/x2`, `experiments/x3`, `experiments/x4`, `experiments/x5`, or `Experiment Result/V8-X1..X5`.

### Why V8-X5 Ran Only 14/79 Jobs & Exact B1 Defects Resolved in V8-X6

1. **Why only 14/79 ran:** `tools/build_elendril_x5_notebook.py` hardcoded `RUN_STAGES = ('B1',)` with manual gating blocking `B1-MH`..`D2`, while `run_x5_single_job` had no stage-specific schedule routing, no checkpoint inheritance, and placeholder downstream architectures.
2. **D1 (`C07` Type-B corruption):** `ed["expr"] = f"MIN(9,{ed['expr'][-2]})"` sliced `')'` (`ValueError` on motifs 1 & 3) and mislabeled motif 2 (`ANSWER:9` vs `ANSWER:8`). **Fix:** Regenerate `C07` Type-B expressions by mutating leaf operands in `vals` within the split operand band and recomputing exact values.
3. **D2 (Tool-toggle Type-E oracle conflicts):** 5 dev `E`-edits (`X04`, `X08`, `X05`, `X09`, `X11`) conflicted with `PublicOracleX5Decoder` because `RETRIEVE`/`QUERY` tools were toggled without restoring/synchronizing missing evidence. **Fix:** Keep evidence, tool flags, and gold targets strictly synchronized and validate `PublicOracleX6Decoder` agreement across ALL base+edited worlds on renderers 0 & 1 (`0` disagreements allowed).
4. **D3 (Renderer-to-intervention confound):** `build_semantic_group` always rendered `base` in `0` and `edit` in `1`, causing `broad-fresh-s41` to score `97/176` matched vs `50/176` crossed. **Fix:** Counterbalance `(0, 1)` and `(1, 0)` across training pairs and evaluate 4-view (`base@0`, `base@1`, `edit@0`, `edit@1`) matched vs crossed breakdown.
5. **D4 (Train/dev byte-for-byte prompt collision):** `C04` and `C07` Type-B edits stripped split bands/prefixes, causing `8/352` dev overlaps in `X5-B1-broad-repeated-s7`. **Fix:** Preserve split-disjoint operand bands/prefixes in all edits and fail closed on any prompt or canonical AST/graph/Horn overlap across splits.
6. **D5 (Evaluation & strict grammar gaps):** X5 dev scored 4 parents/family turn-0 only, missing closed-loop tool trajectories, and accepted bare strings as `ANSWER`. **Fix:** Score closed-loop trajectories (`strict_grammar_valid`, `first_action`, `terminal_supported_exact`, `bellman_regret`), enforce non-equal turn-0/terminal flip on all `B`/`E` pairs, and scale dev audits to `>= 64` parents/family (`1,408` parents) in production.
7. **D6 (Design confounds):** X5 tied `repeated->cuda:0`, `fresh->cuda:1`, and narrow motif `seed%4` (`3, 3, 1`). **Fix:** Counterbalance CUDA devices by `(exposure, seed)` and rotate narrow motifs `(0, 1, 2)` distinctly across `(7, 19, 41)`.
8. **D7 (Custody/export ordering):** `ConfirmLock` unlocked on B1 without scoring sealed `confirm`/`ood_transfer`, and factorial analysis was written after ZIP export. **Fix:** Package ALL analysis JSONs before `export_session_archives` and unlock `ConfirmLock` ONLY at 100% completion of eligible `S4/D2` jobs, then score sealed `confirm` (`renderer 2`) & `ood_transfer` (`renderer 3`).

---

## 1. Scientific Questions, Hypotheses, & Falsifiers

- **H-S1 (Counterbalanced B1 Bridge):** Removing the `(0,1)` renderer confound and device-lane coupling restores crossed-render generalization (`crossed_acc` approaches `matched_acc`) and clarifies `coverage (broad - narrow)` vs `exposure (fresh - repeated)` main effects on both turn-0 and terminal trajectory accuracy.
- **H-S2 (Horizon, Pairs, & Objectives):** Inheriting verified X5/S1 checkpoints (`B1-MH` 1024->2048->4096) and training with counterfactual/equivalence objectives (`B2`, `B3.1-PairMargin`, `B3.2-EquivCF`, `B3.3-StepUtility`, `B3.4-VerifyCalib`, `B3.5-PersistMem`) outperforms `B1-PureCE` on terminal joint accuracy and Bellman regret without shortcutting.
- **H-S3 (Causal Mechanisms vs Equal-Cost Shams):**
  - `C-REL` (edge/operation-routed) vs `C-REL-ShamOp` (equally parameterized head that predicts op without altering generator logits).
  - `C-DEPTH` (`U2`/`U4` anchored refinement, per-world stop-step recording & `0/1/2/4/8` trajectory) vs fixed depth.
  - `C-OP` (low-rank operator bank) vs `C-OP-DenseCtrl`.
  - `C-CE` (supporting vs conflicting evidence gate) vs `C-CE-Sham` (permuted sham counterevidence).
  - `C-MEM` (differentiable episodic scratchpad) evaluated on **role-reversal spillover** (correct A, query sibling B) and frozen-weight state hashes.
  - `C-TRANSPORT` evaluated on cross-domain graph->memory intermediate entity swap interchange.
- **H-S4 (Selective Integration `D-GRAFT` & Sealed Confirmation):** Grafted parent+donor outperforms active parent alone, passes `donor_off` & `D-GRAFT-Sham` controls, preserves all 6 historical family groups within a `<= 2pp` noninferiority margin, and passes sealed `confirm` (`renderer 2`) & `ood_transfer` (`renderer 3`).

---

## 2. Exact Data, Models, Objectives, & Split Custody

- **Families & Motifs:** All 22 X5 families × 4 structural motifs (`X01–X12`, `C01–C10`), prefix-free renderers `{0, 1}` (train/dev), `{2}` (confirm/L2), `{3}` (ood_transfer).
- **Discovery Seeds:** `(7, 19, 41)`; Confirmation Seeds: `(101, 202)`; Order Seed: `init_seed + 2000`.
- **Backbone:** S20 (`~19.87M` params, `context_length=640`) for production GPU; `tiny` (`<100k` params) for CPU canary/tests. `build_x6_model("R-Ref", ...)` reuses unchanged X4/X5 `R-Ref` constructor for bit-exact X5 donor checkpoint compatibility.
- **FP16 Safety:** Every custom attention score, mask (`-1e9`), softmax, and copy/generation mixture executes under `with torch.amp.autocast(dev.type, enabled=False):` in `torch.float32`.

---

## 3. Adaptive 5-Stage Campaign Architecture & Hardware Budget

| Stage | Scope & Jobs | Adaptation / Progression Rule |
|---|---|---|
| **`S0`** | `X6-S0-AUDIT-X5-DONORS` (re-evaluates all 14 frozen X5 B1 checkpoints from `ELENDRIL_V8_X5_FULL.zip`) | Automatic on launch when X5 archive/dir present (`SKIPPED_NO_X5_ARCHIVE` otherwise, never blocking `S1`). |
| **`S1`** | `B1-BRIDGE`: 12 counterbalanced factorial fits (`{narrow, broad} × {repeated, fresh} × {7, 19, 41}`) + 2 device-swapped seed-7 repeats (`14` jobs) | Authorized immediately on notebook launch; reuses verified X5 `S0` checkpoints where applicable or trains counterbalanced bridge cleanly. |
| **`S2`** | `B1-MH` (4 continuation jobs `2048`/`4096` inheriting verified X5/`S1` checkpoints) + `B-TWINS` (`A`–`E` 5 jobs) + `B2` (`D2-ExactCF`/`D4-ECCO` 6 jobs) + `B3` (`B3.0`–`B3.5` 6 jobs) = `21` jobs | Unlocks automatically once `S1` completes with finite losses and valid receipts (`>= 0` valid parents); missing parents isolate per-job as `BLOCKED_MISSING_PARENT`. |
| **`S3`** | `C0` (`Base`, `P-Ref`, `R-Ref` ×3 = 9) + `C1` (`C-P`, `C-READ`, `C-REL`, `C-REL-ShamOp`, `X6-DenseControl` ×3 = 15) + `C2` (`C-DEPTH`, `C-OP`, `C-OP-DenseCtrl`, `C-CE`, `C-CE-Sham`, `C-TRANSPORT`, `C-MEM` ×3 = 21) = `45` jobs | Unlocks automatically once `S2` completes; selects best dev-qualified learning recipe strictly from dev scores (never confirm). |
| **`S4`** | `D1` (`D-GRAFT`, `D-GRAFT-Sham`, `R-Ref-EqualCost` ×3 = 9) + `D2` (`D-GRAFT` ×2 confirm seeds `101, 202` = 2) = `11` jobs + sealed `confirm`/`ood` | Unlocks automatically if `S3` produces a dev-qualified finite treatment arm (`GATED_INVALID` with exact reason if all candidates fail finiteness or sham dominance). `ConfirmLock` opens ONLY when all eligible `D1`/`D2` jobs finish. |

- **Hardware / Disk Budget (Kaggle 2×T4):** `SESSION_MINUTES=600`, `RESERVE_MINUTES=45`, `LATEST`-only pruned `CheckpointStore` (`c/m`), batched evaluation `batch_size=32`, streamed `export_session_archives` writing pre-export analysis first and `ELENDRIL_V8_X6_FULL.zip` when free disk permits (`>= 2 GiB` reserve).

---

## 4. `PALANTIRI_GAPS_AND_OVERRIDES`
- Reuse `ExperimentModule`, `CampaignOrchestrator.run_registered_plan`, `CheckpointStore`, `ConfirmLock`, `verify_full_mode_dispatch`, `export_session_archives`, `verify_session_archive`, `safe_extract_planthir_archive`, `batched_rollout`, `exact_mcnemar_test`, `holm_bonferroni_adjust`, `bootstrap_paired_families`, `build_pinned_kaggle_notebook`, and `win_long_path`.
- Pre-authorized overrides documented in `research/v8-x6/PALANTIRI_FEEDBACK.md` (`X6-OV-01`..`X6-OV-05`).

---

## 5. Required Acceptance Gates
1. `0` oracle disagreements across all 22 families × base+edit × renderers 0 & 1; `0` train/dev prompt overlaps.
2. All 8 shortcut predictors (`family_only`, `public_format_only`, `length_template`, `cue_only`, `first_row`, `last_row_latest_value`, `bag_of_tokens`, `nearest_example`) blocked (`<= 10%` opposite-pair both-correct).
3. `u0000` CPU forward/backward + FP16 autocast + live gradient check on all 17 architectures + `0xB5` lossy decode shield.
4. Genuine non-stub behavior across all 9 objectives (`B1`..`B3.5`), X5 donor checkpoint inheritance (`S0 -> B1-MH`), invalid-candidate gating without blocking independent jobs, mocked dual-GPU `verify_full_mode_dispatch`, fresh-subprocess Palantiri CLI `init -> validate -> run -> verify-bundle -> replay-bundle` (`REPLAY_VERIFIED`), and pinned notebook `--check` + isolated `git archive` smoke.

```text
Read `execution_agent.md` completely, then implement, verify, and ship `research/v8-x6/V8_X6_EXECUTION_SPEC.md` on branch `Elendril` at 10/10 scientific and production quality.
```
