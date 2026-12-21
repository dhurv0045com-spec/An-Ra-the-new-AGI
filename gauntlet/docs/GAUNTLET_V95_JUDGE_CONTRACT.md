# GAUNTLET V9.5 Independent Judge Contract (`gauntlet-v95-1.0.0`)

**Canonical branch:** `gauntlet` | **Package:** `gauntlet.v95` | **Protocol:** `gauntlet-v95-protocol-v1`
*(Preserves all historical v2/v3/v4 scores and `gauntlet/v4/` unchanged.)*

## 1. Frozen Release & Pinning Instructions
Pin `Elendril` and `palantiri` V9.5 evaluation runs to the exact `gauntlet` branch commit SHA containing `gauntlet/v95/`. Do **not** import `experiments/v95/` inside `gauntlet/v95/` — all benchmark generators and dual interpreters (`interpret_*_a` vs `interpret_*_b`) are strictly independent of training code.

## 2. Distinct Tracks & Privilege Boundaries
Scores across tracks are **never averaged** (`no_cross_task_average = True`). Every `CanonicalCase` separates hidden judge metadata (`world_id`, `family`, `semantic_program`, `changed_variable`, `expected_relation`, `gold_answer`, `gold_trace`, `allowed_answers`, `depth`, `split`) from `case.model_view()`.
- **8 tracks:** `parsed_state_update`, `raw_tokens`, `remapped_symbols_sufficient`, `ambiguous_demos`, `register_execution`, `graph_execution`, `decision_utility`, `adaptive_inference`.
- **5 privilege tiers:** `tool_free_frozen` (primary), `supplied_candidates`, `gold_prefix`, `training_only_target`, `diagnostic_state_restoration`.
- **5 verdict states:** `PASS`, `FAIL`, `NOT_APPLICABLE`, `UNSUPPORTED` (never counted as `PASS`), `ADAPTER_ERROR` (engineering fault only).

## 3. Panels, Audits & Historical Regression Fixtures
- Panels: unseen rule families (`mod 11/13`), order-sensitive composition, missing identifiable transitions, length ladder `(4, 8, 12, 16, 24, 32)`, delimiter/padding shifts, irrelevant suffix, causal change, memory interference (tombstone `DEL`), reversed task order, exact-rational threshold flips, abstention & query costs.
- Regression fixtures: `reg_a13_overlap_01` (A13 `w=0` non-identifiability / overlap) and `reg_billion_len12_vs_16` (V9.4 BILLION off-length prefix collapse).
- Pre-score rejection gate (`validate_panel_health`): rejects any panel with cross-split exact/semantic leakage, fragmented `parent_id`, oracle `< 1.0`, or any shortcut control (`label_prior`, `length_only`, `position_only`, `nearest_example`) `>= 0.80`.
- Sealed confirmation (`split="sealed_confirm"`) is excluded by default (`include_sealed=False`) and never exposed to experiment tuning.

## 4. 3-Stage Pipeline & Cold Rescoring
1. **Stage 0 (`run_v95_stage0(..., fail_fast=True)`):** Panel health + `verify_adapter_contract` (device, logits, numeric/output schema, unsupported honesty, cache equivalence).
2. **Stage 1 (`run_v95_stage1(..., cache=V95PredictionCache(), out_dir=...)`):** Hot-device evaluation passing only `case.model_view()`, caching strictly by `(subject_id, parameter_digest, decoder_config, case_input_digest, track, input_privilege, protocol_version)`, and exporting `RAW_PREDICTIONS.json`.
3. **Cold rescoring (`cold_rescore_bundle(bundle_dir, cases, expected_manifest=...)`):** Independently reloads raw predictions, verifies `bundle_digest` and `manifest_digest`, and recomputes every scenario metric without trusting summaries.
4. **Stage 2 (`run_v95_stage2(arm_results, baseline_arm_id=..., out_dir=...)`):** Emits `V95_COMPARISON_MATRIX.json`, `V95_OWNER_REPORT.md`, and `V95_HANDOFF_CONTRACT.json`, enforcing the historical **2-cent per-seed decision guard** independently on every seed, parent-clustered McNemar + Holm-Bonferroni, and honest `< 3`-seed CI suppression.

## 5. Unsupported Paths & Cost Estimate
- **External panels:** Custom structured executors without text heads report `UNSUPPORTED` on text tracks (never `PASS`). Stage 1 built-in v4 custom-panel hook remains deferred; pass domain panels directly via `V95SubjectAdapter` + `ExpectedCaseManifest`.
- **Causal claims:** `causal_claim_allowed = True` requires both a controlled intervention and a matched sham.
- **Cost estimate:** Full CPU fixture suite executes in `< 1.0s`; live GPU runtime & VRAM remain `GPU_RUNTIME_UNMEASURED_ON_CPU_HOST` until owner-authorized CUDA execution.
