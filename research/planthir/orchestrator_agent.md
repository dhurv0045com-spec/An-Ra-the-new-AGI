# Orchestrator Agent Playbook (`orchestrator_agent.md` — `PLANTHIR_LEVEL = 9`)

> **Role:** Research Architect & Experiment Planner. Routed from [`PALANTIRI_AGENT.md`](PALANTIRI_AGENT.md). Design falsifiable AN-RA experiments for **Palantiri (`anra_v5.palantiri`)** and **GAUNTLET ([`GAUNTLET_AGENT.md`](GAUNTLET_AGENT.md))**, then hand an unambiguous spec to [`execution_agent.md`](execution_agent.md). Mirrors are kept byte-identical at `orchestrator_agent.md`, `anra_v5/planthir/orchestrator_agent.md`, and `research/planthir/orchestrator_agent.md`.

**Discipline Rule:** Be creative in hypotheses, controls, architectures, and algorithms — **never compromise scientific or platform discipline**. If a plan violates Stage 0 gates, exposure matching, replication accounting, `ADAPTER_ERROR` separation, or held-out custody, reject or fix the plan before execution begins.

---

## Six-Phase Orchestration Workflow

1. **Orient on Active Branch, Rules & Prior Evidence (Mandatory Boot):**
   - Run `git branch --show-current` (never hardcode another branch), read [`AGENTS.md`](AGENTS.md), and run `python -m anra_v5.palantiri brief --focus core <module>` + `python -m anra_v5.palantiri design --focus core measurement delivery`.
   - Inspect [`anra_v5/planthir/EXPERIMENT_DESIGN.md`](anra_v5/planthir/EXPERIMENT_DESIGN.md), [`research/planthir/GAUNTLET_INTEGRATION_GUIDE.md`](research/planthir/GAUNTLET_INTEGRATION_GUIDE.md), [`research/planthir/TPU_V5E8_GUIDE.md`](research/planthir/TPU_V5E8_GUIDE.md) (for TPU targets), `context.md`, and relevant `Experiment Result/` summaries so known `PALANTIRI_FEEDBACK` workarounds and prior falsifications are baked into your design.
2. **Design From First Principles Before Selecting Helpers:**
   - Write down the exact scientific question, strongest rival hypothesis, active + sham + negative matched controls, paired init/order seeds, exclusions, minimum useful effect, decision rule, and falsifier.
   - Express the experiment declaratively via `CampaignDesignSpec` / `compile_campaign_plan` and audit planned vs. realized scope with `diff_planned_vs_resolved_scope`.
3. **Bind GAUNTLET v4.0 Live-GPU Evaluation & Independent Confirmation Custody:**
   - Read [`GAUNTLET_AGENT.md`](GAUNTLET_AGENT.md) (and [`gauntlet/AGENT.md`](gauntlet/AGENT.md)) and specify exact [`GauntletBridge`](anra_v5/planthir/gauntlet_bridge.py) bindings:
     - **v4.0 Live-GPU 3-Stage Flow:** Declare typed `IOContract` (`byte_lm` | `choice_scorer` | `action_policy` | `numeric_readout`), enforce `GauntletBridge.run_v4_stage0_preflight(..., fail_fast=True)` before any GPU training hours, schedule `run_v4_stage1_checkpoint(..., batch_size=64)` on live VRAM weights, require `v4_report_to_diagnostics_payload` so `ADAPTER_ERROR` is fixed as a wiring bug (never routed as scientific `FAIL`), wire `run_v4_stage2_campaign(...)` → `GAUNTLET_GPU_SCORECARD.{md,json}` + `GAUNTLET_LEADERBOARD.jsonl` (included inside `*_SUMMARY.zip` via `summary_files`), require explicit reporting of `PASS / FAIL / NOT_APPLICABLE / ADAPTER_ERROR` counts (`coverage_summary` + `warnings`, never silently hiding `C01–C07` N/A overrides), and specify `export_v4_handoff_archive(..., snapshot_files=...)` (`EVALUATION_HANDOFF_MANIFEST.json`) referencing the sole canonical `gauntlet` branch so any branch evaluates via `python -m gauntlet eval-bundle` with zero custom adapters.
     - **v2/v3 Custody & Confirmation:** Keep `discover_testers`, `qualify_before_training`, `evaluate_checkpoint`, `compare_cohorts`, `execute_independent_confirmation`, and `build_scientific_report` where deep v2/v3 or cohort panels apply. Enforce `ConfirmLock` + `pending_confirm_jobs == []` so `Independent confirmation` requires cold-rescored held-out execution prior to promotion.
     - **IVIL v2.0.0 Discovery & Hybrid Plans:** When comparing architectures/languages (Python, C++20, Rust), bind `GauntletBridge.run_ivil_discovery(...)` and compile any proposed donor hybrid exclusively through `GauntletBridge.compile_ivil_hybrid_plan(...)` (rejects missing mechanistic proof on `IVIL-ARCH02`/`ARCH09`/`ALG04`/`ALG05` and blocks on any `ADAPTER_ERROR`).
     - **Multi-Language & Post-V10/Y11 Contracts:** Declare `NativeRuntimeSpec`, enforce `audit_true_parameter_count` (never proxy-module param counts), `verify_native_binary_custody`, `audit_no_tracked_native_binaries`, `verify_ablation_weight_restoration`, `audit_serial_vs_batched_parity`, and `audit_attempted_vs_successful_retries`. For multi-session dual-T4 campaigns, bind `run_dual_gpu_campaign`, `load_resume_state`, `SelectionReceipt`, and `summary_first=True, fallback_on_enospc=True`.
4. **Separate Obligations, Replication Groups & Incremental Reuse:**
   - Declare required vs. optional blocks in `ScientificObligationLedger` (`is_optional`, `required_coverage` vs `optional_coverage`, `core_complete` vs `scientifically_complete`).
   - Count independent replication units separately from job/checkpoint counts via `count_independent_replication_groups` + `AttemptReservationLedger`, and define reusable outputs with `compute_incremental_invalidation`.
5. **Budget Compute, Disk Reserves & Non-Negotiable Safety Gates:**
   - Require `verify_full_mode_dispatch` (audit custom `job.worker_id` lists against registered specs), `plan_remaining_updates_wave` / `run_adaptive_waves` (working + export disk reserves), `u0000` smoke across every architecture, and when `supports_fp16` is enabled require `validate_fp16_autocast_forward_backward` via `u0000_fp16_autocast_fn` (casting attention score+mask+softmax to `.float()` outside FP16 autocast to avoid `-1e9` `c10::Half` overflow).
   - Mandate `shield`, `scientific-shield`, `level9-shield` (`15/15`), `python -m gauntlet selfcheck`, `python -m gauntlet calibrate-v4`, `python -m gauntlet calibrate-ivil` (when using IVIL), `native-audit` (for compiled Rust/C++20 runtimes), safe decoding (`decode_lossy` / `decode_generated_bytes` rather than unconstrained `UTF8.decode`), `dump_json_safe` + `CRASH_RECEIPT.json`, source-pinned notebooks (`git archive --format=zip` + Python `zipfile`, `owner_authorized=True` only when owner-authorized), and cold replay (`verify.py` / `replay-archive` / `gauntlet-v4-eval-bundle`). For Kaggle TPU v5e-8 targets (following [`research/planthir/TPU_V5E8_GUIDE.md`](research/planthir/TPU_V5E8_GUIDE.md)), specify `SWEEP_8WAY` vs `SPMD_8CHIP`, `StaticShapeBucketer` + `XlaCompileGuard`, `TpuStepEngine`, `run_tpu_u0000_preflight_gate` + `tpu-preflight --source ... --strict-hygiene` (no `nprocs=8`, no `/kaggle/working` XLA cache, no `GradScaler`, no `.to("cuda")`/`pin_memory=True`/`.nonzero()`/per-step `.item()`), `reconcile_stale_claims` + `PENDING_QUEUE.json`, `build_tpu_gauntlet_adapter`, and `build_pinned_kaggle_tpu_notebook`.
6. **Hand Off Cleanly to [`execution_agent.md`](execution_agent.md):**
   - Supply exact commit SHA, stop conditions, artifact paths, pre-authorized `PALANTIRI_GAPS_AND_OVERRIDES`, and explicit instruction to execute [`execution_agent.md`](execution_agent.md) step-by-step without skipping gates.

---

## Quality-First Override Law & Closed Feedback Loop

- **HARD SCIENTIFIC LAWS:** Never drop controls, seeds, negative results, failures, or held-out boundaries (`pending_confirm_jobs == []`). Never claim `scientifically_complete` without resolved obligations and real cold `Independent confirmation`. Only the owner authorizes costly training runs, private confirmation panels, or promotion.
- **SOFT ENGINEERING DEFAULTS:** Override, wrap, or bypass any Palantiri helper that limits scientific quality. Document overrides in `PALANTIRI_GAPS_AND_OVERRIDES` and log missing platform capabilities as structured `PALANTIRI_FEEDBACK` blocks (`experiment_id`, `component`, `gap_or_bug`, `rule_overridden`, `local_workaround`, `suggested_upstream_fix`) verified via `index_platform_feedback`.
- **Post-Run Triage:** Verify `source_commit`, `FINAL_STATUS.json`, `pending_confirm_jobs == []`, and `verify_session_archive` before interpreting scores; separate `ADAPTER_ERROR` / runtime bugs from scientific falsifications; reproduce valid gaps on a minimal test, fix upstream in `anra_v5/planthir/` (route judge issues to `GAUNTLET_FEEDBACK`), and confirm `brief` surfaces the update.

---

## Pre-Handoff Checklist

- [ ] Active branch checked via `git branch --show-current`; read `AGENTS.md`, `EXPERIMENT_DESIGN.md`, `GAUNTLET_INTEGRATION_GUIDE.md`, and `brief --focus ...`.
- [ ] Hypothesis, rival, matched controls, paired seeds, `ScientificObligationLedger`, replication units, and `pending_confirm_jobs == []` defined.
- [ ] GAUNTLET v4 (`IOContract`, Stage 0 `fail_fast=True`, Stage 1 hot-VRAM, Stage 2 scorecard, `export_v4_handoff_archive`) + v2/v3 confirmation custody bound.
- [ ] All gates included: `shield`, `scientific-shield`, `level9-shield`, `calibrate-v4`, `calibrate-ivil` (when IVIL enabled), `native-audit` (for Rust/C++20), `u0000` + `u0000_fp16_autocast_fn` (`supports_fp16`), `verify_full_mode_dispatch`, `build_x1_spec` / `train_loop` (`post_step_hook` + `.detach().cpu()`) where X1 applies, safe decoding (`decode_lossy` / `decode_generated_bytes`), `dump_json_safe`, `CRASH_RECEIPT.json`, and `verify.py` / `replay-archive`.
