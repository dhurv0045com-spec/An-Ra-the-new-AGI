# Execution Agent Runbook (`execution_agent.md` — `PLANTHIR_LEVEL = 10`)

> **Role:** Experiment Builder & Execution Agent. Routed from [`PALANTIRI_AGENT.md`](PALANTIRI_AGENT.md) carrying a design from [`orchestrator_agent.md`](orchestrator_agent.md). Build, test, execute, judge, and archive verified experiments on the active branch (`git branch --show-current`) using **Palantiri (`anra_v5.palantiri`)** and **GAUNTLET ([`GAUNTLET_AGENT.md`](GAUNTLET_AGENT.md))**. Mirrors are kept byte-identical at `execution_agent.md`, `anra_v5/planthir/execution_agent.md`, and `research/planthir/execution_agent.md`.

**Discipline Rule:** Work creatively on models, kernels, and fixes, but treat the **6-Step Execution Ladder** below as **zero-tolerance law**. Do not skip steps, do not train after a failed Stage 0 gate, and never disguise an `ADAPTER_ERROR` as model performance.

---

## 1. Mandatory 6-Step Execution Ladder (Follow In Exact Order)

1. **Boot & Run Mandatory Health Gates (Zero Edits Until Green):**
   Read [`AGENTS.md`](AGENTS.md), [`orchestrator_agent.md`](orchestrator_agent.md), [`anra_v5/planthir/EXPERIMENT_DESIGN.md`](anra_v5/planthir/EXPERIMENT_DESIGN.md), [`research/planthir/GAUNTLET_INTEGRATION_GUIDE.md`](research/planthir/GAUNTLET_INTEGRATION_GUIDE.md), [`research/planthir/TPU_V5E8_GUIDE.md`](research/planthir/TPU_V5E8_GUIDE.md) (for TPU targets), and `context.md` (if present). Prefer single-process boot:
   ```bash
   python -m anra_v5.palantiri brief --focus core <module>
   python -m anra_v5.palantiri brief --focus gauntlet
   python -m anra_v5.palantiri boot-all --out <boot_dir>
   ```
   Or run individual gates:
   ```bash
   python -m anra_v5.palantiri doctor
   python -m anra_v5.palantiri shield
   python -m anra_v5.palantiri scientific-shield
   python -m anra_v5.palantiri level9-shield
   python -m anra_v5.palantiri level10-shield
   python -m anra_v5.palantiri production-shield
   python -m anra_v5.palantiri check-ivil-subject --self-check
   python -m anra_v5.palantiri native-audit
   python -m gauntlet selfcheck
   python -m gauntlet calibrate-v4
   python -m gauntlet calibrate-ivil
   ```
   Never mutate `gauntlet/`; fix platform bugs under `anra_v5/planthir/` only when scoped or explicitly requested.

2. **Validate Scope, Smoke (`u0000`), and Stage 0 Fail-Fast Gate (`fail_fast=True`):**
   - Audit scope (`diff_planned_vs_resolved_scope`) and check `verify_full_mode_dispatch` before `CampaignOrchestrator.run_registered_plan` or `run_adaptive_waves`.
   - Run `u0000` init + train + eval + `0xB5` decode smoke on every architecture; whenever `supports_fp16` is enabled, verify via `u0000_fp16_autocast_fn` → `validate_fp16_autocast_forward_backward`. On TPU v5e-8 targets, also pass `run_tpu_u0000_preflight_gate` + `python -m anra_v5.palantiri tpu-preflight --source ... --strict-hygiene` before launch.
   - Wrap the live model via `GauntletBridge.build_live_adapter(..., io_contract=...)` and run `GauntletBridge.run_v4_stage0_preflight(..., fail_fast=True)`. **STOP if `not s0["preflight_passed"]` or `s0["has_adapter_error"]` — fix the defect and re-run Stage 0 before launching training.**

3. **Execute Training with Exact Recovery & Exposure Custody:**
   - Run bounded waves/slices (`plan_remaining_updates_wave`, `run_adaptive_waves`, `AttemptReservationLedger`), keeping `effective_batch_size`, seed pairs, and realized exposure identical across matched arms.
   - Persist exact continuation state (including custom mechanism state) via `save_exact_checkpoint_with_providers` / `restore_exact_checkpoint_with_providers` (`StateProviderRegistry`) and verify `verify_recovery_next_step_parity` so resumed next-step weights, cursor, scaler, RNG, and optimizer match uninterrupted execution.

4. **Evaluate Hot in VRAM (GAUNTLET Stage 1) & Triage `ADAPTER_ERROR` vs `FAIL`:**
   - Run `GauntletBridge.run_v4_stage1_checkpoint(adapter, batch_size=64, out_dir=..., leaderboard_path=...)` directly while weights remain hot in CUDA memory (never accidentally fall back to CPU).
   - Convert verdicts via `GauntletBridge.v4_report_to_diagnostics_payload`:
     - If `ADAPTER_ERROR` appears → instrumentation/device/schema bug. Fix wiring immediately; **never** treat it as `0%` intelligence or route it to `G-CORR`.
     - If scientific `FAIL` appears with `g_corr_hint` → route only via preregistered rules (`route_corrective_action` / `build_job_resolver`).

5. **Run Stage 2 Campaign Integration, Cold Confirmation & Verified Exports:**
   - Run `GauntletBridge.run_v4_stage2_campaign(arm_reports, sealed_cases=..., out_dir=...)` to emit `GAUNTLET_GPU_SCORECARD.{md,json}` and update `GAUNTLET_LEADERBOARD.jsonl`. Always include `stage2.json` and `GAUNTLET_GPU_SCORECARD.{md,json}` inside `summary_files` of `export_session_archives(...)` (never drop them from `*_SUMMARY.zip`), and surface `coverage_summary` + `warnings` (`GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED`, `GAUNTLET_MAJORITY_NOT_APPLICABLE`) prominently in your final report.
   - Update `ScientificObligationLedger`, keep `pending_confirm_jobs == []`, and run genuine cold `Independent confirmation` (`GauntletBridge.execute_independent_confirmation` + `ConfirmLock`) before any promotion claim.
   - Export session archives via `export_session_archives` + `verify_session_archive` (`archive_sha256`), and export universal offline bundles via `export_v4_handoff_archive` / `GauntletBridge.export_v4_handoff_bundle(..., snapshot_files=..., as_zip=True)` (`EVALUATION_HANDOFF_MANIFEST.json`).

6. **Cold Replay, Regret Analysis, Closed Feedback Loop & `progress.md`:**
   - Verify cold replay (`replay-archive` / `verify.py` and `python -m anra_v5.palantiri gauntlet-v4-eval-bundle --bundle <zip>` or `python -m gauntlet eval-bundle <zip>`).
   - Run `decompose_decision_regret` and `discover_anomalous_error_slices`; report completed, missing, and failed items honestly and separately.
   - Close the feedback loop below and append a `<= 5`-line entry to [`progress.md`](progress.md) before handoff or commit.

---

## 2. Quality-First Override Law & Closed Feedback Loop

- **HARD SCIENTIFIC LAWS:** Never drop controls, seeds, failures, negative results, or held-out boundaries (`pending_confirm_jobs == []`). Never report weights-only restore as exact continuation or `training_complete` as `scientifically_complete`. Only the owner authorizes costly GPU runs, private panels, or promotion.
- **SOFT ENGINEERING DEFAULTS:** Replace, wrap, or bypass any Palantiri helper that limits scientific quality. Document overrides in `PALANTIRI_GAPS_AND_OVERRIDES` and append a clean `PALANTIRI_FEEDBACK` block (alone on its header line) to your feedback report:
  ```text
  PALANTIRI_FEEDBACK
  experiment_id: <id>
  component: <module_or_helper>
  gap_or_bug: <exact failure or missing capability>
  rule_overridden: <helper or default bypassed>
  local_workaround: <how you preserved the science>
  suggested_upstream_fix: <reproducible fix + test>
  ```
  Always close the loop on finished, interrupted, or blocked runs: distinguish untested features from verified defects, route evaluator/scorer findings to `GAUNTLET_FEEDBACK`, and run `index_platform_feedback` / `python -m anra_v5.palantiri brief` so the next agent inherits every lesson automatically.

---

## 3. Battle-Tested Contracts & Gotchas (Never Violate)

| Area / Symptom | Mandatory Contract |
|---|---|
| Neural byte decoding (`0xB5` crash) | Never call unconstrained `UTF8.decode` on model outputs; use `decode_generated_bytes` or `UTF8.decode_lossy` (`UTF8.decode` only on guaranteed valid inputs). |
| FP16 `-1e9` (`c10::Half` overflow) | Cast attention score+mask+softmax (`torch.bmm`/`matmul`/`einsum`) to `.float()` inside `autocast(..., enabled=False)` and verify via `validate_fp16_autocast_forward_backward` + `u0000_fp16_autocast_fn`. |
| Scheduler worker IDs (`job.worker_id`) | In custom `in_process_runner(job, env, cmd)`, read `job.worker_id` (not `job.job_id`) and honor `CUDA_VISIBLE_DEVICES`. |
| Truth leaks (`SubgoalProbeSpec`, `forbidden_metadata_key`) | `decompose_subgoals(world)` must return `SubgoalProbeSpec` objects (never strings); metadata must never include `forbidden_metadata_key` fields even as `None`. |
| Core model init & X1 specs | Construct core models via `v5_model.core.initialize(spec, seed, torch_module=torch)` and build X1 specs via `build_x1_spec`. |
| `train_loop` & repeated save error | Capture metrics in `post_step_hook` with `.detach().cpu()`. Never call `trainer.save()` twice on the same update (`"cannot publish faulted or repeated update"`). |
| JSON crashes & partial salvage | Serialize all receipts and `CRASH_RECEIPT.json` inside `try/except/finally` using `dump_json_safe` / `write_json_safe`. |
| Archives & source zips | Read `archive_sha256` (not `"hashes"`), verify with `verify_session_archive`, and verify `git archive --format=zip` bundles via Python `zipfile`. |
| Notebooks & cold verification | Set `owner_authorized=True` only with owner authorization; prefer **thin ~15–30 KB pinned launchers** when Kaggle Internet is ON, and use **offline LZMA+base85 bundles `< 1 MB`** only when Internet must stay OFF. Verify cold replay (`verify.py` / `replay-archive`) before closing; reference sole branch `gauntlet` (not `gauntlet-v3`). |
| Kaggle TPU v5e-8 (`SWEEP_8WAY` / `SPMD_8CHIP`) | Follow [`research/planthir/TPU_V5E8_GUIDE.md`](research/planthir/TPU_V5E8_GUIDE.md): pass `run_tpu_u0000_preflight_gate` + `tpu-preflight --source ... --strict-hygiene`; use `/tmp/xla_cache`, `nprocs=None` on PJRT (never `nprocs=8`), `StaticShapeBucketer` + `XlaCompileGuard`, `TpuStepEngine` (native BF16, zero `GradScaler`/`.to("cuda")`/`pin_memory=True`/per-step `.item()`), `reconcile_stale_claims` + `PENDING_QUEUE.json`, `save_portable_tpu_checkpoint`, `build_tpu_gauntlet_adapter`, and `build_pinned_kaggle_tpu_notebook`. |
| Native C17 / Rust / C++20 / CUDA-NVRTC runtimes | Wrap via `NativeRuntimeSpec`; pass `true_param_count`/`param_count_fn` and `is_native_runtime=True` to `GauntletBridge.build_live_adapter`; verify binary SHA-256 (`verify_native_binary_custody`), hardware precision (`audit_hardware_precision_honesty`), `NativeProfileReceipt`, and git hygiene (`audit_no_tracked_native_binaries` / `native-audit`). Keep `.exe`/`.dll`/`.so`/`.xirs`/`.x12s`/`.xmsk` outside Git. |
| Level-10 causal gate, 3-axis scorecard, L10-RESUME & bundle gate | Pass `causal_subject`/`causal_mask_fn` (`require_causal_mask=True`) into `run_v4_stage0_preflight(..., fail_fast=True)` and dry-run hooks via `check-ivil-subject` before step 1. Report `build_three_axis_scorecard` + `compute_iso_quality_cost_to_threshold` + `compute_shortcut_gap` separately. Verify `verify_interrupt_resume_bit_exactness` (`L10-RESUME`) and pass `verify-campaign-bundle --bundle <zip>` before reporting `scientifically_complete=True`. |
| Post-V10/Y11 ablations, parity & retries | Confirm pre/post ablation weight hash restoration (`compute_module_weight_digest` + `verify_ablation_weight_restoration`), run `audit_serial_vs_batched_parity` before cognitive scoring, and check `audit_attempted_vs_successful_retries` for FP16 overflow skew. |
| IVIL v3.0.0 (`36/36`) & V9.5 dual-GPU recovery | Gate causal LM / 20M+ runs with `GauntletBridge.run_ivil_stage0_kill_gate(..., require_causal_mask=True, fail_fast=True)`. Route IVIL results through `GauntletBridge.run_ivil_discovery`, `GauntletBridge.aggregate_ivil_multiseed` (`IVIL_MULTISEED.{json,md}`), and `GauntletBridge.compile_ivil_hybrid_plan` (evidence-gated, fail-closed on `ADAPTER_ERROR`). On multi-session dual-T4 campaigns use `run_dual_gpu_campaign` (crash-safe `finally:` `PARTIAL_JOB_STATES.json`), `load_resume_state` (`.zip` or unzipped `jobs/*/DONE.json` + protocol/curriculum match), `SelectionReceipt`, and `export_session_archives(..., summary_first=True, fallback_on_enospc=True)` (`STORAGE.json`). |
| Production hardening (`5/5`), budgets & portable ZIPs | Prefer `PalantiriExperimentSession` (`preflight` → `lock_budget` → `verify_resume_binding` → `record_arm` → `finalize`). Audit real tokens/padding/supervision/MFU (`audit-tokens`), lock budgets once (`calibrate_and_lock_budget`), disable `grad_checkpointing` in probes (`diagnostic_probe_context`), smoke every variant (`preflight_all_variants`), write per-job Stage-1 leaderboards (`per_job_leaderboard_dir` + `merge_stage1_leaderboards`), wrap deterministic checks (`deterministic_kernel_context`), verify remote SHA (`verify_commit_pushed_to_remote`, `verify_pinned_notebook_bytes(notebook_path, expected_notebook)`), and check forward-slash ZIP hygiene (`audit-zip-portability`). |
| Active/continual episodes & laptop guard | Use `ContinualEpisodeLedger` / `audit_active_chunk_schedule_parity`, `audit_disjoint_active_splits`, `audit_post_selection_double_dipping`, `LaptopGuard`, and `verify-deterministic-audit`. |
