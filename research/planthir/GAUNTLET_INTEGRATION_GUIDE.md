# Palantiri Level 8 ↔ GAUNTLET Integration Guide

## 1. End-to-End Scientific Workflow

```
Scientific Question
  └─▶ Registered Hypothesis & ScientificObligationLedger (required vs optional, n_eff)
        └─▶ GAUNTLET v4 Stage 0 Pre-Train Gate (fail_fast=True: H01 CUDA handshake, D01–D04, L01–L03, A01–A02)
              └─▶ Palantiri Multi-GPU Execution (run_adaptive_waves, exact-resume providers, matched exposure)
                    └─▶ GAUNTLET v4 Stage 1 Live-VRAM Eval (batch_size=64, 4-state PASS|FAIL|NOT_APPLICABLE|ADAPTER_ERROR)
                          └─▶ GAUNTLET v2/v3 & v4 Diagnostic Feedback (ADAPTER_ERROR != FAIL; g_corr_hint routing)
                                └─▶ Controlled Preregistered Correction (job_resolver + PreregisteredCorrectiveRule)
                                      └─▶ Stage 2 & Independent Held-Out Confirmation (GAUNTLET_GPU_SCORECARD + cold ConfirmLock)
                                            └─▶ Universal Handoff Bundle (EVALUATION_HANDOFF_MANIFEST.json) -> SCIENTIFIC_REPORT.{json,md}
```

## 2. Responsibility Boundary & Zero-Tolerance Discipline

- **Palantiri (`anra_v5.planthir`)** manages declarative specs (`CampaignDesignSpec`), trainers, exact-resume vs `inference_only` checkpoints (`StateProviderRegistry`), multi-GPU adaptive wave scheduling (`run_adaptive_waves`), matched-exposure and `n_eff` replication accounting, verified archives, obligation ledgers, and custody locks.
- **GAUNTLET (`gauntlet/`)** remains untouched as the independent judge: **v2/v3 (`73` registered testers + `gauntlet-scorer-v2.1`)** and **v4.0 (`28` orthogonal, self-calibrated live-GPU testers)**.
- **[`gauntlet_bridge.py`](../../anra_v5/planthir/gauntlet_bridge.py)** connects both subsystems fail-closed without mutating `gauntlet/` benchmarks or thresholds.
- **Zero-tolerance rules:**
  - Verify `python -m gauntlet selfcheck` and `python -m gauntlet calibrate-v4` (`28/28`) before trusting evaluation results.
  - Run `run_v4_stage0_preflight(..., fail_fast=True)` before burning GPU training hours; if it fails, stop and fix first.
  - Keep `ADAPTER_ERROR` strictly separate from scientific `FAIL` (`v4_report_to_diagnostics_payload`): `ADAPTER_ERROR` is an adapter/device/schema/OOM wiring bug and must NEVER trigger model `G-CORR` rules or be read as `0%` model intelligence.

## 3. GAUNTLET v4.0 Live-GPU & Handoff APIs (`GauntletBridge`)

- `GauntletBridge.discover_v4_testers(stage=..., category=...)`: inspect the `28` Stage 0 (`10`) / Stage 1 (`14`) / Stage 2 (`4`) testers read-only (`python -m anra_v5.palantiri gauntlet-v4-discover`).
- `GauntletBridge.build_live_adapter(model_id=..., architecture_id=..., io_contract=..., module=..., ...)`: wrap a live CPU/CUDA `nn.Module` or policy callable once with an explicit typed `IOContract` (`"byte_lm"`, `"choice_scorer"`, `"action_policy"`, `"numeric_readout"`).
- `GauntletBridge.run_v4_stage0_preflight(adapter, dataset=..., loss_fn=..., weighted_loss_fn=..., train_step_fn=..., fail_fast=True)`: runs pre-train handshake, data leakage/solvability, gradient direction/cancellation, and mask/reachability checks.
- `GauntletBridge.run_v4_stage1_checkpoint(adapter, batch_size=64, out_dir=..., leaderboard_path=...)`: runs all `14` Stage 1 testers while weights remain live in CUDA VRAM, caching prompts via `LiveEvalContext` and isolating any per-tester OOM.
- `GauntletBridge.v4_report_to_diagnostics_payload(v4_report)`: splits `adapter_errors` from scientific `findings` (carrying `g_corr_hint`) before passing into `route_corrective_action` / `build_job_resolver`.
- `GauntletBridge.run_v4_stage2_campaign(arm_reports, sealed_cases=..., out_dir=..., leaderboard_path=...)`: runs `G01–G04` (matched exposure, paired stats, regression matrix, sealed rescore) and writes `GAUNTLET_GPU_SCORECARD.{json,md}` + `GAUNTLET_LEADERBOARD.jsonl`. Always include `stage2.json` and `GAUNTLET_GPU_SCORECARD.{md,json}` in `export_session_archives(..., summary_files=...)`, and report `coverage_summary` + `warnings` (`GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED`, `GAUNTLET_MAJORITY_NOT_APPLICABLE`) prominently whenever any `C01–C07` benchmark is overridden to `NOT_APPLICABLE`.
- `export_v4_handoff_archive(...)` / `GauntletBridge.export_v4_handoff_bundle(..., snapshot_files=..., as_zip=True)` + `GauntletBridge.evaluate_v4_handoff_bundle(...)`: emits and verifies `EVALUATION_HANDOFF_MANIFEST.json` (`gauntlet-handoff-manifest-v1`) + SHA-256 checksums + optional `model_snapshot/` for cross-branch offline scoring via `python -m gauntlet eval-bundle <zip>` or `python -m anra_v5.palantiri gauntlet-v4-eval-bundle --bundle <zip>`.
- `build_tpu_gauntlet_adapter(...)`: for Kaggle TPU v5e-8 campaigns ([`TPU_V5E8_GUIDE.md`](TPU_V5E8_GUIDE.md)), creates a SHA-verified CPU mirror + `tpu_mark_step()` wrapper feeding GAUNTLET v4 Stage 0/1/2 with `ADAPTER_ERROR == 0` and honest `tpu_honesty_tag`.

## 4. Level-8 + GAUNTLET v2/v3 Registry & Confirmation APIs

- `GauntletBridge.discover_testers(...)`: discover all `73` registered v2/v3 testers read-only (`python -m anra_v5.palantiri gauntlet-discover`).
- `GauntletBridge.qualify_before_training(...)` & `GauntletBridge.evaluate_checkpoint(...)`: frozen T0–T2 panels with `9` rating profiles and `weights_mutated == False`.
- `GauntletBridge.compare_subjects(...)` & `GauntletBridge.compare_cohorts(...)`: matched-exposure cohort comparisons with Holm-Bonferroni statistics.
- `GauntletBridge.build_job_resolver(rules)` & `GauntletBridge.route_corrective_action(...)`: preregistered corrective routing on verified findings.
- `GauntletBridge.execute_independent_confirmation(...)` & `GauntletBridge.build_scientific_report(...)`: enforces `ConfirmLock` (`pending_confirm_jobs == []`), loads checkpoints from disk, cold-rescores `CONFIRM_EVIDENCE.jsonl`, and distinguishes `training_complete` from `scientifically_complete` alongside `ScientificObligationLedger`.

## 5. GAUNTLET IVIL v2.0.0 — First-Principles AGI Discovery & Cross-Runtime (`gauntlet/ivil/`)

- **Preflight Gate:** Run `python -m gauntlet calibrate-ivil` (`28/28` PASS) alongside `selfcheck` and `calibrate-v4` whenever a campaign enables IVIL probes. See [`gauntlet/docs/GAUNTLET_IVIL.md`](../../gauntlet/docs/GAUNTLET_IVIL.md) for full probe and cross-runtime contracts.
- **Additive `GauntletBridge` Wrappers:**
  - `GauntletBridge.discover_ivil_probes(category=...)`: read-only discovery of all `28` `IVIL-ALG/ARCH/COG/INFRA` probes and `6` `AGI_PRIMITIVES` (`python -m anra_v5.palantiri gauntlet-ivil-discover`).
  - `GauntletBridge.calibrate_ivil()`: runs `run_ivil_self_calibration()`.
  - `GauntletBridge.run_ivil_discovery(subjects, probe_ids=..., out_dir=..., run_cross_runtime=True, batch_sizes=..., bench_repeats=...)`: calls `run_ivil_suite(...)`, emits `IVIL_RESULTS.json`, `IVIL_REPORT.md`, `IVIL_CROSS_RUNTIME.json`, and `IVIL_CROSS_RUNTIME.md`, and attaches `routing_summary` cleanly separating `adapter_errors` (with `error_class`) from `bottlenecks_by_subject` (`root_codes`, `recommended_mutations`), `shared_frontier_blind_spots`, and evidence-gated `donor_hybrid_proposals`.
- **Honesty & Hygiene Rules:** Never coerce `UNMEASURED`, `UNSUPPORTED`, or `ADAPTER_ERROR` to `0.0` or `FAIL`; keep native C++20/Rust compiled binaries (`.exe`/`.dll`/`.so`) and raw IVIL JSON outputs outside Git.
