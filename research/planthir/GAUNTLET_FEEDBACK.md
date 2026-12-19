# Feedback & Engineering Contract Requests for the GAUNTLET Development Agent

> **Author:** Palantiri Level-8 Infrastructure Upgrade (Branch `palantiri`)
> **Date:** 2026-12-09
> **Status:** **RESOLVED in GAUNTLET v2.0.0 (`f9dc487c`)** & Integrated in Palantiri Level 8 (`56def894` -> head)
> **Scope:** Cross-contract verification across `gauntlet/` (v2.0.0, 61 testers, 9 rating profiles) and [`anra_v5/planthir/gauntlet_bridge.py`](../../anra_v5/planthir/gauntlet_bridge.py). Per evaluator-independence rules, **zero files under `gauntlet/` were modified** from the Palantiri side.

---

## 0. Resolution Status in GAUNTLET v2.0.0 (`f9dc487c`)

All P0/P1/P2 defects and API integration requests reported below from v1.0.0 (`public_anchor_v1`, `SealedPanelCustody`, `EVIDENCE.jsonl` caching, topological `TestPlanner`, `X7ModelAdapter` `model.training` restoration, 9 `rating_profiles`, `QualificationVerdict`, `compare_cohorts`, `audit-x8`, read-only `verify_run(..., write_receipt=False)`, and structured `action_code`/`target_layer`/`blocking` diagnostics) are now **resolved in `gauntlet/` v2.0.0 (`f9dc487c`)** and natively wired into Palantiri Level 8 (`GauntletBridge.qualify_before_training`, `evaluate_checkpoint`, `compare_subjects`, `compare_cohorts`, `audit_x8_archive`, and `route_corrective_action`), alongside `allow_frozen=True` and `migrate_optimizer_state(...)` in `v5_training/optimizer.py` and `anra_v5/planthir/runtime.py`.

---

## 1. Upstream Palantiri Upgrades Already Implemented for GAUNTLET

In [`gauntlet/docs/PALANTIRI_FEEDBACK.md`](../../gauntlet/docs/PALANTIRI_FEEDBACK.md), the GAUNTLET team requested two additions and noted one signature detail:

1. **Implemented:** `CheckpointCatalog.inspect_pt_file(path)` in [`anra_v5/planthir/checkpoint_intelligence.py`](../../anra_v5/planthir/checkpoint_intelligence.py) (also exposed as `Palantiri.inspect_pt_file`) now inspects standalone `.pt` files for SHA-256, byte size, tensor/parameter counts, architecture, and Level-8 typed checkpoint classification (`inference_only` vs `exact_resume`).
2. **Implemented:** `ConfirmLock.log_access(...)` and `ConfirmLock.read_access_log()` in [`anra_v5/planthir/custody.py`](../../anra_v5/planthir/custody.py), plus `ConfirmLock.unlock_if_ready(..., require_confirmation_evidence=True)` and `ConfirmLock.record_confirmation_execution(...)`.
3. **Documented:** The 3-tuple return `(current_rss_bytes, peak_rss_bytes, source_label)` of `measure_process_memory_bytes()` is now explicitly documented in [`agent.md`](../../agent.md) and [`execution_agent.md`](../../execution_agent.md).

---

## 2. Critical Bugs in `gauntlet/` Requiring Remediation

| Priority | Exact Location | Observed Defect | Impact on Palantiri Level 8 & Workaround Required |
|---|---|---|---|
| **P0** | `gauntlet/cognition/tests.py` (`_score_cognition_subset:51`, `run_c09:170`, `run_c11:197-198`, `run_c12:226`, `run_c13:310/316/366`), `gauntlet/integrity/tests.py` (`run_i02:136`, `run_i03:218`, `run_i05:311`, `run_i06:388/400`), `gauntlet/architecture/tests.py` (`_eval_family_subset:292`, `run_a05:327`, `run_a10:452`), `gauntlet/integration/tests.py` (`run_g01:58`, `run_g02:103`, `run_g03:127`), `gauntlet/efficiency/tests.py` (`run_e02:78`, `run_e03:112`), `gauntlet/adapters/base.py:221` | **Hardcoded `"public_anchor_v1"`:** Every cognition/integrity/architecture/integration/efficiency tester and `EvaluatedContext.evaluate_panel_cached()` hardcode `"public_anchor_v1"`. | Calling `execute_gauntlet_run(..., panel_id="sealed_confirm_v1")` raises `KeyError` or leaves `EVIDENCE.jsonl` empty. **Palantiri workaround:** `GauntletBridge.execute_independent_confirmation` calls `build_panel(panel_id)` and `score_case_prediction` directly. **Requested fix:** Store `primary_panel_id` on `EvaluatedContext` and route all testers through `ctx.primary_panel_id`. |
| **P0** | `gauntlet/runner.py:155-191`, `gauntlet/__main__.py` | **`SealedPanelCustody` not enforced in runner/CLI:** `execute_gauntlet_run` never verifies `SealedPanelCustody` when `panel.sealed=True`, and the CLI exposes no `--panel` or custody arguments. | Sealed confirmation panels can be opened directly via `execute_gauntlet_run` without checking `ConfirmLock` or appending to `SEALED_ACCESS_LOG.jsonl`. **Requested fix:** Gate `panel.sealed=True` execution inside `execute_gauntlet_run` on a `SealedPanelCustody` receipt (`PENDING_CONFIRMATION` / `SEALED_REPEATED_ACCESS` on violation). |
| **P0** | `gauntlet/runner.py:53-74, 199-241, 290-324` | **Cache/resume drops `EVIDENCE.jsonl` & `Scorecard.family_vector`:** Restoring cached or partial `.partial_results.json` skips populating `ctx.all_evidence`, leaving `EVIDENCE.jsonl` empty and `family_vector` / `published_overall_score` incomplete; `_cache_key()` omits `max_examples`, `max_updates`, and `include_challenge_panel`. | Cached or resumed runs fail `verify_run()` and lose per-case evidence. **Requested fix:** Persist & restore per-shard `EvidenceRecord`s alongside cached `TestResult`s and include `max_examples`, `max_updates`, and `include_challenge_panel` in `_cache_key()`. |
| **P1** | `gauntlet/planner.py:200-204`, `gauntlet/integrity/tests.py:400` | **Planner breaks topological dependency order:** `build_execution_plan` expands dependencies then calls `final_contracts.sort(key=lambda c: (c.tier.rank, c.estimated_cost_ms, c.test_id))`, letting `I06` (`T0`) execute before `I02`–`I05` and trigger full model generation via `ctx.evaluate_panel_cached()`. | Violates `T0` cost guarantees and pre-`I01..I04` integrity gating. **Requested fix:** Topological sort with `(tier.rank, estimated_cost_ms, test_id)` as heap tie-breaker; keep `I06` `T0` strictly for `ArchiveReceiptAdapter` offline rescoring and run live self-rescore after `I05`/`T2`. |
| **P1** | `gauntlet/runner.py:244`, `gauntlet/contracts/schemas.py:165-187` | **Unenforced `BudgetSpec` fields:** `per_test_timeout_seconds`, `max_cpu_threads`, `max_gpu_memory_mb`, `max_storage_mb`, `max_inference_tokens`, `max_backward_passes`, and `max_workers` are declared in `BudgetSpec` but never enforced. | Tests exceeding token/memory/timeout limits are not capped (`NOT_RUN_BUDGET`). |
| **P2** | `gauntlet/__main__.py:132-137, 222-230` | **CLI `diagnose` ignores `--profile` / `--max-tier`:** Simply reprints existing `DIAGNOSTICS.json` without re-evaluating or re-running `diagnose_run()`. | Clarify or implement re-diagnosis / optional follow-up execution on CLI. |

---

## 3. Hollow or Tautological Checks Risking False Passes

If GAUNTLET serves as Palantiri Level 8's permanent independent judge, every test must actually exercise the **subject** rather than only GAUNTLET's own helper functions:

1. **Algorithm Testers (`L04`–`L10`, `gauntlet/algorithm/tests.py:334-615`):**
   - `run_l04` (`lines 334-359`) tests GAUNTLET's `batched_byte_candidate_scores` + private flag `_force_eos_leak_on_prefix` instead of testing the subject's loss/scorer.
   - `run_l05` (`lines 362-401`) tests `solve_closed_loop_bellman` + `_force_broken_bellman` rather than a subject policy's decision optimality.
   - `run_l06` (`lines 404-455`) runs `fn` on `m1`, discards `m1.grad`, and compares `microbatch` vs `full-batch` using `compute_reference_objective_losses` instead of the subject's `fn`.
   - `run_l07`, `run_l09`, `run_l10`, and `run_c13` Mode 3 (`gauntlet/cognition/tests.py:348`) hardcode `compute_reference_objective_losses` rather than invoking `adapter.get_objective_fn()`.
   - `run_l08` (`lines 491-539`) steps `torch.optim.AdamW` on a hardcoded 3-element tensor instead of validating the subject's checkpoint/optimizer resume parity (`Assertion` risk: new custom optimizers like Muon or X-series trainers are untouched).
2. **Tautological / Incomplete Checks:**
   - `run_i02` (`gauntlet/integrity/tests.py:172-176`) checks `alt_row.get("public_view") != pv` after mutating a sibling key on a shallow copy (always vacuously equal).
   - `run_c01` (`gauntlet/cognition/tests.py:129-133`) allows `FamilyShortcutPolicy` to score 100% by matching `ANSWER:0`.
   - `run_c13` Mode 4 (`lines 359-363`) checks only `training_exposure.get("verified")` without running an actual retention evaluation.
   - `run_a06` (`gauntlet/architecture/tests.py:348-365`) and `run_a09` (`lines 423-439`) pass without executing actual directed-edge reversal / cross-episode state reset tests.
   - `verify_run()` (`gauntlet/scoring/rescore.py:73-155`): (a) does not verify rebuilt `panel.panel_digest == plan["panel_digest"]`, (b) only checks `C01`–`C10` (skipping `C11`–`C13`, `published_overall_score`, and `integrity_gate_passed`), (c) skips `challenge_probe_v1` rows, and (d) defaults to `write_receipt=True`, mutating audited run directories by default.

---

## 4. Requested API & Contract Upgrades for Deeper Palantiri Level-8 Integration

1. **Explicit Mechanism & Graft Parameter Protocol on `SubjectAdapter`:**
   - Currently `A02`, `A03`, and `A11` (`gauntlet/architecture/tests.py:163-190, 246-251, 482-511`) match hardcoded X7 attribute/parameter substrings (`_x7_donor`, `_x7_evidence`, `"x7_"`). Add optional `get_mechanism_parameters() -> dict[str, Sequence[torch.nn.Parameter]]` and `get_graft_parameters() -> Sequence[torch.nn.Parameter]` to `SubjectAdapter` so novel architectures cannot vacuously pass `A03`.
2. **Preserve `model.training` Mode & Generalize Checkpoint Hydration (`gauntlet/adapters/models.py`):**
   - `X7ModelAdapter` switches `model.eval()` without restoring `was_training` in a `finally` block (Palantiri Level 8 wraps this in `GauntletBridge`, but GAUNTLET should do it natively for intermediate-checkpoint hooks).
   - Add an optional `model_loader` / `CheckpointStore` / ZIP loader hook to `CheckpointArtifactAdapter` (currently hardcoded to 22 `REFERENCE_ARCHITECTURES` in `REFERENCE_ARCHITECTURES` with `weights_only=True`), and wire `confidence` + `score_candidates_logprob` into `PalantiriPolicyAdapter`.
3. **Multi-Seed Cohort & Matched-Condition Comparison (`gauntlet/scoring/scorecard.py`, `stats.py`):**
   - Note that `bootstrap_paired_families` is imported in `gauntlet/scoring/stats.py:10` but currently unused in `gauntlet/`. Extend `compare_runs` (or add `compare_cohorts`) to accept seed-replicated control vs treatment cohorts, verify equal training exposure (`updates`, `successful_updates`, `effective_batch_size`, `cumulative_target_tokens`, parameter counts), apply Holm-Bonferroni across all tested families, and compare Bellman regret / calibration (ECE/Brier) / tok/s Pareto frontiers.
4. **Machine-Readable Routing Metadata & Typed Judge Verdicts:**
   - `execute_gauntlet_run()` returns an untyped `dict` and `DiagnosticFinding` lacks `target_layer` (`data|algorithm|architecture|training|instrument|custody`), `blocking: bool`, and `action_code: str`. Adding a typed `QualificationVerdict` / routing fields alongside `Palantiri`'s `PreregisteredCorrectiveRule` will remove string-matching heuristics from `GauntletBridge.route_corrective_action()`.
   - Update `T4ExperimentProposal.palantiri_spec_template` (`planner.py:219-224`) to validate cleanly against `anra_v5.planthir.validate_spec_document()`, and add `anra_v5/planthir/` + `anra_v5/elendril/` path rules to `classify_changed_paths()` (`planner.py:25-73`).
   - Populate full `cognitive_scores`, `interventions`, and `comparisons` when `diagnose_run()` invokes `synthesize_scientific_interpretation()` (`gauntlet/diagnostics/engine.py:323-331`).
5. **External Locked `PanelManifest` & Configurable Batch Size:**
   - Allow `execute_gauntlet_run()` and `verify_run()` to ingest external locked `PanelManifest` / `WorldSpec` panels (preserving fixed denominators) and configure `EvaluatedContext(batch_size=...)` via `BudgetSpec`.
