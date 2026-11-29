# Avendi V8-Y6: Y5.5 Closure & Unified Cognitive Architecture — Execution Specification

## 0. Execution Directive (Read First)
- **Execution Agent Manual:** Read [`execution_agent.md`](../../execution_agent.md) completely before coding.
- **Target Git Branch:** `hitchhiker` (base `feb23bea6b3252bd84db95be755b6622718f8801`).
- **Quality-First Override:** Planthir / Palantiri (`PLANTHIR_LEVEL = 7`) automates custody, trainers, statistics, checkpoints, and archives. Reuse `anra_v5.palantiri` by default, and override any soft default or incomplete helper cleanly under `experiments/avendi_y6/` while documenting all workarounds in `PALANTIRI_FEEDBACK`.
- **Hard Invariants (Never Breakable):**
  1. Zero stubs or fake metrics; every model, control, sham, oracle, and DP solver must execute genuine computation.
  2. Strict two-pass **Global Confirmation Embargo**: `train`/`dev`/`confirm`/`transfer` canonical graph pools must be mutually disjoint with 8-cell family cohesion; write `CONFIRM_LOCK.json` + `ConfirmLock` **only after 100% of non-diagnostic `dev` jobs complete** (`pending_confirm_jobs == []`), and verify lock integrity in both coordinator and confirmation worker before touching any confirmation panel.
  3. Uncompressed `FULL` mode fidelity (`seeds=(7, 19, 41)`, full denominators, full update schedules).
  4. Non-throwing unconstrained byte decoding (`UTF8.decode_lossy` / `decode_bytes_safe` on `0xB5` or malformed byte sequences) and FP32 masking before `-1e9` / `softmax` for FP16 autocast safety.
  5. Do not modify `experiments/avendi_y4/*`, `experiments/avendi_y5/*`, or `Experiment Result/*`.

---

## 1. Scientific Questions, Hypotheses, & Falsifiers

### Part I (~20% Compute Budget) — Y5.5 Closure
1. **`Y55-C` (Self-Contained Corrected Donor Composition):**
   - Train a fresh self-contained `Y4TypedCompositionModel('categorical', 128)` endpoint-only parent (`depths=(1, 2)`, `512` updates) on each seed `(7, 19, 41)`, verify `>= 0.90` on depths `(3, 4)` + check headroom on depths `(5, 6)`, then train matched `ordinary`, `iit` (renaming-repaired donor path), and `sham` (alternate valid donor) continuations (`512` updates each).
   - Measure panel accuracy on depths `(5, 6)` and 5-arm soft donor interchange (`actual_donor`, `oracle_donor`, `wrong_donor`, `rewired`, `identity`) on depths `(2, 3, 4)`.
2. **`Y55-F` (Qualified Continual Preservation):**
   - Fork `new`, `new_cap` (radial norm cap `max_rel_norm=0.001`), and `old_control` (`512` updates each) from the qualified `Y6-R-procedural` reader parent (instead of an unqualified byte-answer parent).
   - `old_task = forward_graph_parse`; `new_task = INVERSE_ROLES` (public instruction `INVERT_ROLES` swapping key/value semantics). Requires parent old `>= 0.80`, parent new `< 0.25`, child `new_cap` retaining `old >= 0.80` AND acquiring `new >= 0.80` (`gain >= +0.15`).
3. **`Y55-Bridge` (Optional Read-Only Y4/Y5 Replay Diagnostic, `role='diagnostic'`, 0 updates):**
   - If `AVENDI_Y4_FULL.zip` (`7d006b2e...`) and/or `AVENDI_Y5_FULL.zip` (`f144523c...`) are mounted under `--inputs`, run `2x2` `{oracle, learned}` reader x executor crossing on fresh paired graphs. If unmounted, return `status='BLOCKED'` cleanly without vetoing campaign confirmation.

### Part II (~80% Compute Budget) — Avendi-6 Unified Cognitive Architecture
4. **`Y6-R` (Procedural Syntax-Invariant Perception):**
   - Hypothesis: Training `AvendiY6SyntaxReader` (`AvendiY4ByteModel` S3 backbone + local byte conv + 4-role span head + FP32 bilinear edge-link scorer) across 4 procedural grammar families (`G0_arrow`, `G1_bracket`, `G2_json`, `G3_english_train`, including key/value reversed orderings like `DST:B1 SRC:A0`) enables zero-shot generalization to 2 completely unseen held-out grammar families (`G4_table_unseen`, `G5_english_unseen`), beating both `fixed3` (Y5's 3 templates) and `procedural_sham` (shuffled spans + edge links) while retaining familiar performance (`drop <= 0.05`).
5. **`Y6-X` (Learned-Halting Variable-Depth + Targeted VoI + Multi-Slot Persistent Memory):**
   - Remove supplied `depth`! `AvendiY6HaltingExecutor` (`categorical`, `continuous`, `dense`, plus `cat_sham` control; `width=128`) operates over **live graph rows union `K=16`-slot differentiable `AvendiY6MemoryBank`**.
   - Three tightly coupled behavioral sub-tasks trained jointly (`depths 1–3`, `1024` updates):
     - **Complete Variable-Depth Chains:** Learned `halt_head` stops at terminal sink without step count; tested zero-shot on held-out depths `4, 5, 6, 8`.
     - **Targeted Missing-Bridge VoI:** Identical public graphs where one interior bridge is absent (`cost=0.05` vs `cost=0.60`, `obtainable in {True, False}`); model must select targeted `QUERY(u_miss)` vs `ABSTAIN` within `<= 0.05` regret of exact vectorized Bellman DP oracle (`<= 1e-8` brute-force parity).
     - **Multi-Turn Persistent Memory:** Turn 1 writes 2–4 facts -> `CLEAR_CONTEXT` -> Turn 2 (`KEEP`, `UPDATE`, `FORGET`, or `DISTRACTOR`) -> Turn 3 partial graph + query requiring memory retrieval/composition (`>= 64` confirmation families = `512` cases/seed). Verified by surgical ablations (`erase_memory`, `shuffle_memory`, `disable_halt`, `disable_voi`).
6. **`Y6-U` (Headline Unified End-to-End Showdown vs Monolithic Transformers):**
   - Pit `avendi6_unified_cat` (~3.4M params) and `avendi6_unified_cont` (~3.4M params) head-to-head against `avendi6_sham`, parameter-matched monolithic `mono_s3` (`AvendiY4ByteModel` S3, ~3.2M params, `1536` updates), and ~6x larger monolithic `mono_s20` (`AvendiY4ByteModel` S20, ~19.7M params, `1024` updates) on the **exact same raw-text unified multi-turn partially-observable benchmark** (unseen grammars `G4/G5` + variable depth `4–6` + missing-bridge VoI + persistent memory revision), with per-cell failure localization (`depth`, `grammar`, `condition`, `assign`, `reverse_order`).

---

## 2. Exact Data, Models, Objectives, & Split Custody
- **Seeds:** Replicate seeds `(7, 19, 41)` across every arm.
- **Disjoint Splits:** Allocate 4-entity role blocks simultaneously across `('train', 'dev', 'confirm', 'transfer')` via `allocate_y4_disjoint_pools` with canonical edge-order/syntax/prefix-stripped hashes (`canonical_y6_graph_sig`) and planted renamed-duplicate fail-closed check. All 8 cells of every family remain in the same split.
- **Oracles & Controls:**
  - `oracle_parse_public_prompt` + `oracle_solve_complete` operate strictly on public UTF-8 text.
  - `bellman_voi_oracle` solves paid missing-bridge expected reward exactly (`<= 1e-8` vs decision-tree enumeration).
  - Shortcut suite (`first_row`, `last_row`, `prior_only`, `always_abstain`, `always_query`, `no_memory_live_only`) and destructive-mask checks verify zero shortcut leakage.

---

## 3. 60-Job Ledger & Kaggle 2xT4 Hardware Budget

| Stage | Arms (`s in {7,19,41}`) | Jobs | Role | Updates | Profile Group |
|---|---|---|---|---:|---|
| `Y55-C` | `parent_ep`, `ordinary`, `iit`, `sham` | 12 | `primary` | 512 | `Y55-C` |
| `Y55-Bridge` | `bridge` | 3 | `diagnostic` | 0 | `Y55-Bridge` |
| `Y6-R` | `fixed3`, `procedural`, `procedural_sham` | 9 | `primary` | 1024 | `Y6-R` |
| `Y55-F` | `new`, `new_cap`, `old_control` | 9 | `primary` | 512 | `Y55-F` |
| `Y6-X` | `cat_halt`, `cont_halt`, `dense_halt`, `cat_sham` | 12 | `primary` | 1024 | `Y6-X` |
| `Y6-U` | `avendi6_cat`, `avendi6_cont`, `avendi6_sham`, `mono_s3` (1536u), `mono_s20` (1024u) | 15 | `primary` | 1024–1536 | `Y6-U-unified` / `Y6-U-s3` / `Y6-U-s20` |

- **Total Jobs:** `60` (`57` trainable primary + `3` optional diagnostic).
- **Disk Budget (`<= 19.5 GiB`):** Dependency-aware `prune_completed_job_artifacts` compacts intermediate generations and strips terminal-leaf `optimizer.bin` after strict checkpoint restore verification while preserving continuation parent optimizers (`Y55-C-parent_ep`, `Y6-R-procedural`, `Y6-R-procedural_sham`, `Y6-X-cat_halt`, `Y6-X-cont_halt`, `Y6-X-cat_sham`). Keeping only `LATEST` + milestones bounds working footprint to `~2.5–3.8 GiB` compressed/uncompressed.
- **Wall-Clock Budget:** `SESSION_MINUTES = 660` (11h one-go single session on 2xT4 with FP16 AMP on GPU, batched rollout `batch_size=32–64`, and non-starving slice admission).

---

## 4. `PALANTIRI_GAPS_AND_OVERRIDES`
- **Reuse:** `ExperimentModule`, `CampaignOrchestrator`, `ConfirmLock`, `GenericExperimentTrainer`, `GenericTrainRecipe`, `CheckpointStore`, `TypedByteSequenceKernel`, `export_session_archives`, `verify_session_archive`, `safe_extract_planthir_archive`, `prune_completed_job_artifacts`, `bootstrap_paired_families`, `exact_mcnemar_test`, `holm_bonferroni_adjust`, `validate_fp16_autocast_forward_backward`, `validate_byte_decoder_resilience`, `sanitize_for_json`, `dump_json_safe`, `build_pinned_kaggle_notebook`.
- **Pre-Authorized Overrides:**
  1. Two-pass global `CONFIRM_LOCK.json` embargo + multi-parent DAG (`Y6-U` depends on both `Y6-R` and `Y6-X`) handled cleanly in `experiments/avendi_y6/module.py` alongside `ExperimentModule('avendi_y6')`.
  2. `verify_and_load_weights` in `experiments/avendi_y6/module.py` verifying leaf-compacted checkpoints (`COMPACTION_RECEIPT.json` + missing `optimizer.bin`) strictly via `manifest.json` component `byte_size` and `sha256`.
  3. `decode_bytes_safe` unwrapping `UTF8.decode_lossy` `(str, bool)` return tuple; `SessionJob(..., device=...)` explicit device binding for `command_builder(spec, work_root)`.

---

## 5. Preregistered Pass/Fail Qualification Gates (`G1`–`G4`)
- **G1 (`Y6-R`):** `procedural` unseen-grammar (`G4/G5`) complete-family parse exceeds `fixed3` and `procedural_sham` by `>= +0.25` across all 3 seeds AND retains familiar `G0–G3` within `<= 0.05`.
- **G2 (`Y6-X`):** `cat_halt` and `cont_halt` solve `>= 0.85` held-out depth `4–6` families without depth input, `cat_halt` outperforms `dense_halt` on depth `4–6`, VoI regret `<= 0.05`, and memory confirm exceeds `erase_memory` ablation by `>= +0.25` across all 3 seeds.
- **G3 (`Y6-U` Headline):** `avendi6_cat` (and/or `avendi6_cont`) achieves `>= 0.75` end-to-end complete families on unseen-grammar multi-turn + VoI + variable-depth evaluation AND outperforms `avendi6_sham`, matched `mono_s3`, and `6x` larger `mono_s20` by `>= +0.35` across all 3 seeds, with Holm-Bonferroni adjusted McNemar significance.
- **G4 (`Y55-C` & `Y55-F`):** `Y55-C` `iit` achieves `>= 0.90` depth `5–6` and actual-donor swap; `Y55-F` `new_cap` retains `old >= 0.80` AND acquires `new >= 0.80` (`gain >= +0.15`) from a `>= 0.80` qualified reader parent.

---

## 6. Required Acceptance Gates
1. `python -m pytest tests/test_avendi_y6_*.py tests/test_elendril_tree.py tests/test_planthir_v2_audit_upgrades.py tests/test_planthir_level7.py -n auto -q` passes 100%.
2. `python -m experiments.avendi_y6.module --preflight` and `--smoke` pass with `rescore_y6_evidence(AVENDI_Y6_EVIDENCE.zip)` `verified=True`.
3. Fresh-subprocess `PLANTHIR_BACKEND_MODULES=experiments.avendi_y6.module` CLI `init -> validate --canary -> run --canary -> verify-bundle -> replay-bundle` outputs `REPLAY_VERIFIED` & `MATCHED`.
4. `python -m anra_v5.palantiri level`, `doctor` (`GREEN_SIGNAL`), `calibrate` (`6/6`), `shield` (`4/4`).
5. Two-commit source-pinned single Kaggle notebook (`notebooks/AVENDI_V8_Y6_T4X2.ipynb`), clean `git archive` extraction check, `progress.md` entry (`<= 5` lines), push to `hitchhiker`, and `PALANTIRI_FEEDBACK`.
