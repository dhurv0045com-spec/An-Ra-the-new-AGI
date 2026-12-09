# PALANTIRI_FEEDBACK — V8-X9A (`ELENDRIL_V8_X9A_KAGGLE_T4X2.ipynb`)

**Target Branch:** `Elendril`  
**Base Platform Sync Commit:** `5844acfb16e7c56b6516a20f0e08701584e89979` (`PLANTHIR_LEVEL = 8`, `anra-planthir-level8-v1`)  
**Pinned X9A Code Commit (`CODE_SHA`):** `a248bc73ed273de18446b3fe5d6ce34b48c95d04`  
**Notebook Commit:** `2dfcf65a70bde87c70fb597673309645393d04e7`

---

## 1. Native Palantiri Level-8 Capabilities Used in X9A

1. **Level-8 Preflight & Health Gates:**
   - `python -m anra_v5.palantiri level` (`PLANTHIR_LEVEL = 8`), `doctor` (`GREEN_SIGNAL`), `calibrate`, `shield` (`LEVEL7_SHIELD_PASS`, `5/5`), `scientific-shield` (`LEVEL8_SHIELD_PASS`, `10/10`), and `gauntlet-discover` (`61` registered testers).
2. **`ExperimentModule` Lifecycle & End-to-End Replay (`experiments/x9/module.py`):**
   - Registered `ExperimentModule(backend_id="x9a_discovery", ..., supports_fp16=True)`.
   - Executed `init -> validate --canary -> run --canary -> verify-bundle -> replay-bundle` on CPU (`CUSTODY_VERIFIED`, `prediction_agreement_status = MATCHED` across `12` cases for `Base` and `X9-ELMOL`, `restore_verified = true`, `REPLAY_VERIFIED`).
3. **`GauntletBridge` & `PreregisteredCorrectiveRule` (`experiments/x9/gauntlet_adapter.py`, `experiments/x9/plan.py`, `experiments/x9/launch_x9a.py`):**
   - Pre-training `GauntletBridge.qualify_before_training`, frozen post-training `GauntletBridge.evaluate_checkpoint`, and `GauntletBridge.build_job_resolver(X9_PREREGISTERED_CORRECTIVE_RULES)` for `X9A_GCORR_1_S9_7` and `X9A_GCORR_2_S9_19`.
4. **Scientific Governance, Exposure Auditing, Split Custody & Archives:**
   - `ScientificObligationLedger` (`anra_v5.planthir.obligations`, `9` obligations across X9A and X7B/X8 carry-overs).
   - `audit_matched_exposure` enforcing equal updates and `effective_batch = 16` across S9 (`8 x 2`) and S20 (`4 x 4`).
   - `verify_split_disjointness` (`experiments/x9/data.py`), `decode_generated_bytes` (0xB5 lossy UTF-8 handling in `experiments/x9/models.py`), `CheckpointCatalog` (`experiments/x9/historical.py`), and `export_session_archives` + `verify_session_archive` (`ELENDRIL_V8_X9A_{ANALYSIS,EVIDENCE,SUMMARY,FULL}.zip`).
   - `build_pinned_kaggle_notebook`, `serialize_pinned_notebook`, and `verify_pinned_notebook_bytes` (`notebooks/ELENDRIL_V8_X9A_KAGGLE_T4X2.ipynb`, `byte_check.match = true`).

---

## 2. Scientific / Engineering Overrides (Where Native Helpers Were Bypassed)

Per the quality-first override law, the following X9A orchestration/training paths used small targeted campaign code in `experiments/x9/` rather than calling every Level-8 runtime helper verbatim:

- **`launch_x9a.py` (`ThreadPoolExecutor` + dependency check) instead of `CampaignOrchestrator.run_registered_plan` / `DynamicLaneScheduler`:**
  Used directly so X9A could integrate custom non-blocking `/kaggle/input` historical screening (`screen_compatible_x8_checkpoints`), dynamic `G-CORR` dependency resolution via `GauntletBridge.build_job_resolver`, S9/S20 scale overrides for CPU canaries, and post-export `.zip` binary `checkpoint.pt` SHA-256 verification before updating `ScientificObligationLedger`.
- **`worker.py` custom PyTorch loop instead of `GenericExperimentTrainer` / `ShardedEvaluationRunner` / `EvaluationCache` / `migrate_optimizer_state`:**
  Used to directly drive gradient accumulation (`microbatch * grad_accum == 16`), alternating AdamW vs `HexCoreMuonV3` + `WeylAmortizedSpectralGuard`, Task-0->Task-1 midpoint `consolidate_continual_task_()` (`X9-CSB-GSNP`) vs `expand_capacity_preserving_()` (`X9-SFPE`), executed metacognitive inference (`execute_metacognitive_inference`), and matched-subset C4-01 causal ablations. `EvaluationCache` and `ShardedEvaluationRunner` remain available for X9B's larger `S20`/`S50` scaling runs.
- **`execute_independent_confirmation` deferred to X9B:**
  By design, X9A runs strictly on development/transfer/memory/coprime/metacog panels (`X9A_TO_X9B_HANDOFF.json` records `confirm_panel_used: false`); sealed confirmation is reserved for X9B.

---

## 3. Concrete Friction Points Observed & Requested Platform Fixes

1. **Top-Level Export Asymmetry (`anra_v5.palantiri` vs `anra_v5.planthir`):**
   - *Observed:* Importing `ScientificObligationLedger`, `ScientificObligation`, `ObligationKind`, `ObligationStatus`, and `PreregisteredCorrectiveRule` from `anra_v5.palantiri` raised `ImportError`, because they were exposed on `anra_v5.planthir` (`obligations.py` / `gauntlet_bridge.py`) rather than re-exported on `anra_v5.palantiri`.
   - *Request:* Re-export `ScientificObligationLedger`, `ScientificObligation`, `ObligationKind`, `ObligationStatus`, and `PreregisteredCorrectiveRule` in `anra_v5/palantiri/__init__.py` so platform consumers have one canonical import surface.

2. **Conflicting Generation Return Contract Between Legacy Palantiri Replay & GAUNTLET v2.0.0:**
   - *Observed:* Palantiri's `X6CognitivePolicy.propose_with_telemetry` (`experiments/x6/module.py`) indexes `model.generate_bytes_batch(...)` elements as dicts (`res["text"]`, `res["mean_token_prob"]`, `res["seq_log_prob"]`, `res["valid_utf8"]`), which caused `TypeError: string indices must be integers, not 'str'` on `x9a_discovery` `run --canary`. Conversely, GAUNTLET v2.0.0 (`score_case_prediction`) strictly requires `str` and treats dict-stringified predictions (`"{'text': ...}"`) as X8 Defect #1. We had to add `_NormalizedX7BModel` for GAUNTLET/X9 workers and `_PolicyRichModelProxy` (plus `__call__`) in `experiments/x9/module.py` for Palantiri replay.
   - *Request:* Standardize on a typed telemetry method (e.g., `generate_telemetry_batch` returning structured `PredictionOutput` / telemetry records) and keep `generate_bytes_batch` cleanly returning `list[str]` (or `bytes`), eliminating legacy dict indexing inside `X6CognitivePolicy`.

3. **`GauntletBridge` Custom `external_panel` Ergonomics (`anra_v5/planthir/gauntlet_bridge.py:282`):**
   - *Observed:* Passing a custom `list[dict]` panel to `GauntletBridge.qualify_before_training(..., external_panel=...)` failed with `AttributeError: 'list' object has no attribute 'panel_id'`, forcing X9A to fall back to `external_panel=None` (`public_anchor_v1`) for `GauntletBridge` while scoring X9's Mod-13/dynamic-memory/VOI panels in `worker.py`.
   - *Request:* Provide an explicit `GauntletBridge.build_external_panel(panel_id, cases)` helper so domain-specific benchmarks flow directly into GAUNTLET v2.0.0 scorecards and custody receipts.

4. **Built-In Post-Export Binary Weight Audit in `export_session_archives`:**
   - *Observed:* X8 previously produced `X8_ALL_69_RESULTS.zip` with 0 `.pt` binaries. `export_session_archives` computes archive hashes cleanly when `full_files` is populated, but does not independently assert after writing that expected binary checkpoint members are readable and SHA-256-matched inside `_FULL.zip`; X9A added `_audit_full_zip_binaries` (`FULL_ZIP_BINARY_AUDIT.json`) to enforce this invariant.
   - *Request:* Add optional `required_binary_members` / post-write zip member SHA-256 verification directly inside `export_session_archives` (and `verify_session_archive`).

5. **Zip-Aware Archive Classification in `CheckpointCatalog`:**
   - *Observed:* `CheckpointCatalog.from_paths` did not inspect inside attached `.zip` bundles to classify `WEIGHTS_ARCHIVE` vs `NO_WEIGHTS_ARCHIVE`, requiring custom zip scanning in `experiments/x9/historical.py`.
   - *Request:* Teach `CheckpointCatalog` to inspect zip manifests natively, tag `WEIGHTS_ARCHIVE` vs `NO_WEIGHTS_ARCHIVE`, and flag weights-only files cleanly against `exact_resume` archives.

6. **Subprocess Interpreter Resolution in `build_pinned_kaggle_notebook` / Local Checks:**
   - *Observed:* In isolated `git archive` extraction checks on Windows, bare `"python"` in inner commands resolved to a system Python outside the repo `.venv` (`ModuleNotFoundError: No module named 'torch'`). While Kaggle containers use global/conda `python`, local verification and CLI helpers should default to `sys.executable`.
   - *Request:* Prefer `sys.executable` in Palantiri CLI/helper subprocess checks where cross-environment determinism matters.
