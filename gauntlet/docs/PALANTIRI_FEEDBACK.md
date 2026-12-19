# Palantiri Level-8 Integration Notes (Resolved in GAUNTLET v2.0.0)

## 2026-12-12 | Scorer 2.1 update

The bridge now rejects incomplete selected checks or failed replay. A T1 preflight can qualify its T1 subset while excluding a requested T2 probe. Inspect `REVIEW.json.unavailable_requests` and make missing campaign obligations blocking before launch. Preserve `BUNDLE.json`, its seven listed artifacts and an independently recorded digest. A notebook should export the receipt even on interruption. A historical snapshot cannot be upgraded by changing its version string.

Use a unique run ID per arm and seed. Do not pair by directory order. Keep exposure evidence with the run. Replay validates recorded outputs and reconstructed metrics. It does not rerun a checkpoint or independently establish training history.

## Original 2.0 integration record

Status: **RESOLVED in `gauntlet` v2.0.0** (`SCHEMA_VERSION="gauntlet-v2.0"`, `SCORER_VERSION="gauntlet-scorer-v2.0"`, `PROTOCOL_VERSION="gauntlet-protocol-v2.0"`).

All P0, P1, P2, and API integration items requested by Palantiri Level-8 (`research/planthir/GAUNTLET_INTEGRATION_GUIDE.md` and `GAUNTLET_FEEDBACK.md`) have been implemented natively in `gauntlet/` without modifying `anra_v5/planthir/`:

1. **Panel Routing & Challenge Custody (`P0`)**
   - `EvaluatedContext` carries `primary_panel_id`, `batch_size`, and challenge evidence tracking (`evidence_records`).
   - `GauntletRunner` accepts external `panel`, enforces `SealedPanelCustody` (`record_access`, `record_execution`, and L8 `ConfirmLock` when present) on sealed/confirm panels, and rejects unpermitted repeated access with `TestStatus.SEALED_REPEATED_ACCESS`.
   - `C01` and `CH01` never emit `gold_payload="0"` in `gauntlet-worlds-v2.0`.

2. **Resume, Cache & Artifact Custody (`P0/P1`)**
   - Cache key includes full `BudgetSpec` dimensions (including `batch_size`, `max_cpu_threads`, `max_steps`, `per_test_timeout_seconds`, `max_inference_tokens`, `max_backward_passes`, `max_updates`), `panel_digest`, and `protocol_version`.
   - `EVIDENCE.jsonl` / `.partial_results.json` store and reload real `EvidenceRecord` predictions so `verify_run(..., write_receipt=False)` verifies resumed runs end-to-end without failing on missing predictions.
   - `rescore_evidence_log(..., write_receipt=False)` defaults to read-only verification and accepts `external_panel`, checks `panel_digest`, rescores `challenge_probe_v1` rows, and validates `C01`–`C12`, `integrity_gate_passed`, and `published_overall_score`.

3. **Planner, Budget & Algorithm Fidelity (`P0/P1`)**
   - `TestPlanner` resolves `dependencies` via Kahn topological sort with `heapq` tie-breaking `(tier.rank, cost_estimate_s, test_id)`, routes `anra_v5/planthir/` and `elendril/` git diffs cleanly, and emits schema-valid `T4ExperimentProposal` using `anra_v5.planthir.spec.init_spec_template(backend_id="v8", canary=True)` when available.
   - `GauntletRunner` tracks wall time, examples, inference tokens, backward passes, updates, per-test timeouts, and CPU thread hints from `BudgetSpec`, returning both `scorecard` and structured `verdict` (`QualificationVerdict`).
   - `L04`–`L08` execute actual subject `fn` / `score_candidates_logprob` / `optimizer_factory` / loss hooks (with clean `INAPPLICABLE` fallback when hooks are absent) rather than synthetic-only fixtures.

4. **Model Adapters & Architecture/Integrity Testers (`P1/P2`)**
   - `TorchByteModelAdapter` (keeping `X7ModelAdapter` and `save_x7_checkpoint_for_gauntlet` aliases) restores `model.training` inside `try...finally` across every forward/eval/train hook, and supports `get_mechanism_parameters`, `get_graft_parameters`, `get_stopping_controller`, and `get_optimizer_factory`.
   - `CheckpointArtifactAdapter` integrates L8 `CheckpointCatalog.inspect_pt_file(path)` plus real `.pt` `model_loader`.
   - `PalantiriPolicyAdapter` populates `confidence` via `score_candidates_logprob`.
   - `I02` uses non-mutating copies via `dataclasses.replace()`, `I04` checks `ANSWER:10` vs `ANSWER:1`, dict-stringification, and truncation, `I06` avoids generative leakage on T0 rescore, `I07` catches unpaired ablations & output truncation, and `I08` audits matched scaling exposures (`effective_batch_size`, `presentations`, target tokens, updates).
   - `D10` audits actual training-stream overlap against held-out splits; `A06` checks trajectory reversal sensitivity; `A09` tests real cross-episode state reset; `A13` tests stopping controller causal coupling.

5. **9 Rating Profiles, Cohort Comparison & Diagnostics (`API`)**
   - `Scorecard.rating_profiles` publishes 9 explicit 0–100 ratings (preserving `UNKNOWN_UNMEASURED` as `None` rather than coercing missing evidence to `0`): `architecture_quality`, `algorithm_quality`, `data_quality`, `cognitive_capabilities`, `generalization`, `memory_and_adaptation`, `integration_quality`, `computational_efficiency`, and `engineering_integrity`.
   - `compare_cohorts(...)` uses `bootstrap_paired_families` and `holm_bonferroni_adjust` with calibration and regret summaries; `compare_runs(...)` attaches matched-exposure warnings when budgets differ.
   - `DiagnosticFinding` populates `target_layer`, `blocking`, `action_code`, `numerical_evidence`, `estimated_cost_s`, and `confidence`, and `synthesize_scientific_interpretation` accepts both L7 and L8 structured payloads.

## V8-X9A Feedback Resolution (`2.0.0`, `67` Testers)
- **Immutable Adapter Binding:** Added `SubjectAdapter.with_checkpoint(checkpoint_path, checkpoint_sha256=None, ...)` returning a shallow clone with updated frozen `SubjectManifest` (`dataclasses.replace`).
- **Eager Schema Validation:** `GauntletCase.__post_init__` rejects unsupported `value_kind` values at instantiation (`SUPPORTED_VALUE_KINDS = {"exact", "tokens", "grid", "rational_unit"}`).
- **Sub-10s CPU CI Profiles:** Added `"smoke"` and `"canary"` profiles routing to `smoke_canary_v1` (4 families x 4 views = `16` cases) with `verified == True`, `weights_mutated == False`, and `integrity_gate_passed == True`.
- **Custom Domain Panel Constructor:** Exported `build_external_panel(panel_id, cases)` from `gauntlet.protocols` (plus `C12` cognitive fallback so custom panels populate `family_vector`, `rating_profiles`, and `verify_run`).
- **6 Native HEXCORE Gen C-V5/V6/V7 Testers:** Added `A14` (Weyl spectral efficiency & norm invariant), `A15` (layerwise backbone drift), `A16` (SFPE capacity expansion logit preservation), `A17` (router gradient flow under confidence skew), `D11` (coprime-depth & CE-52 semigroup bijectivity), and `C14` (non-monotonic PDTAM tombstone memory).
