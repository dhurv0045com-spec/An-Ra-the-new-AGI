# Palantiri Agent Constitution (`PALANTIRI_AGENT.md` — `PLANTHIR_LEVEL = 10`)

> **Start here for every AN-RA experiment.** AN-RA is an ML research and engineering project working toward AGI. **Palantiri (`anra_v5.palantiri` / `anra_v5.planthir` / `anra_v5.planter`, `PLANTHIR_LEVEL = 10`)** owns execution, multi-language runtime custody, recovery, and reproducibility; **GAUNTLET ([`GAUNTLET_AGENT.md`](GAUNTLET_AGENT.md), v2/v3 `73` testers + v4.0 `28` live-GPU testers + v95 judge + IVIL v3.0.0 `36` first-principles probes)** owns independent scientific judgment. Mirrors are kept byte-identical at `PALANTIRI_AGENT.md`, `anra_v5/planthir/PALANTIRI_AGENT.md`, and `research/planthir/PALANTIRI_AGENT.md`. (Branch-specific guidance lives separately in each branch's [`agent.md`](agent.md).)

---

## 1. Creative Freedom vs. Zero-Tolerance Discipline

- **Where you have creative freedom:** Scientific hypotheses, model architectures, objectives, controls, and wrapping or replacing soft Palantiri helpers when a new mechanism requires it (Path 2).
- **Where you have ZERO tolerance (hard discipline — no improvisation):**
  1. Never skip preflight, smoke, or calibration gates (`doctor`, `shield`, `scientific-shield`, `gauntlet selfcheck`, `gauntlet calibrate-v4`, Stage 0 `fail_fast=True`).
  2. Never burn GPU hours after a Stage 0 failure or `ADAPTER_ERROR` — fix the wiring/device/schema bug and re-pass Stage 0 before training.
  3. Never conflate `ADAPTER_ERROR` (instrumentation/device/type/EOS mismatch) with a model `FAIL` or `0%` score.
  4. Never drop matched controls, seeds, negative results, failures, or held-out custody (`pending_confirm_jobs == []`).
  5. Never treat `training_complete` as `scientifically_complete` when obligations are unresolved, never unlock confirmation without cold-rescored held-out execution, never resume weights-only checkpoints as exact continuation, never mutate `gauntlet/`, and **never hide GAUNTLET `NOT_APPLICABLE` overrides or omit `GAUNTLET_GPU_SCORECARD.{md,json}` / `stage2.json` from `*_SUMMARY.zip` and the final report**.

---

## 2. Mandatory Boot & Progressive Reading Flow (Execute in Exact Order)

1. **Check branch & repo rules:** Run `git branch --show-current` (never hardcode a different branch) and read [`AGENTS.md`](AGENTS.md).
2. **Pull compact task brief & design checklist (saves tokens):** Run:
   ```bash
   python -m anra_v5.palantiri brief --focus core <module>
   python -m anra_v5.palantiri brief --focus gauntlet
   python -m anra_v5.palantiri design --focus core measurement delivery   # --capabilities alias also accepted
   ```
   Read [`anra_v5/planthir/EXPERIMENT_DESIGN.md`](anra_v5/planthir/EXPERIMENT_DESIGN.md) and `context.md` (if present). This surfaces prior curated findings, exact hooks (including the `IvilSubject` / `LiveModelAdapter` return-key cheat-sheet), and past `PALANTIRI_FEEDBACK` fixes before you write code.
3. **Read your role & judge guides automatically (no hesitation on single-agent runs):**
   - Planning / designing → [`orchestrator_agent.md`](orchestrator_agent.md)
   - Building / executing / verifying → [`execution_agent.md`](execution_agent.md)
   - Evaluating / qualifying / scoring → [`GAUNTLET_AGENT.md`](GAUNTLET_AGENT.md), [`gauntlet/AGENT.md`](gauntlet/AGENT.md), [`gauntlet/GAUNTLET.md`](gauntlet/GAUNTLET.md), and [`research/planthir/GAUNTLET_INTEGRATION_GUIDE.md`](research/planthir/GAUNTLET_INTEGRATION_GUIDE.md)
   - Kaggle TPU v5e-8 execution → [`research/planthir/TPU_V5E8_GUIDE.md`](research/planthir/TPU_V5E8_GUIDE.md) (mandatory before any TPU code or notebook)
   - **Single-Agent End-to-End Rule:** If you are invoked alone to run an experiment end-to-end (*"read `PALANTIRI_AGENT.md` and execute the experiment"*), do **not** stop or ask whether you are the Orchestrator or Execution agent — execute **both roles in order**: follow `orchestrator_agent.md` first (lock hypothesis, matched controls, obligations, `IOContract`), then execute `execution_agent.md` + `GAUNTLET_AGENT.md` + `GAUNTLET_INTEGRATION_GUIDE.md` (and `TPU_V5E8_GUIDE.md` on TPU) through verified delivery and closed feedback.
4. **Run mandatory platform & judge gates before building or launching:**
   Preferred single-process boot (cuts cold-start overhead ~5x and writes signed `BOOT_RECEIPT.json`):
   ```bash
   python -m anra_v5.palantiri boot-all --out <boot_dir>
   ```
   Individual gates (equivalently):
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

---

## 3. Unified Palantiri + GAUNTLET v4.0 Live-GPU Mechanism

Use the connected 3-stage pipeline inside every GPU run (keeps the trained `nn.Module` hot in CUDA VRAM with zero per-experiment adapter boilerplate):

1. **Wrap model ONCE with typed `IOContract`:**
   - Call `GauntletBridge.build_live_adapter(..., io_contract=...)` using one explicit contract: `"byte_lm"`, `"choice_scorer"`, `"action_policy"`, or `"numeric_readout"`.
2. **Stage 0 — Pre-Train Fail-Fast Gate (`fail_fast=True`, 10 testers `H01, D01–D04, L01–L03, A01–A02`):**
   - Call `GauntletBridge.run_v4_stage0_preflight(adapter, dataset=..., loss_fn=..., ..., fail_fast=True)`. Runs 3-probe CUDA handshake, data leakage/solvability, gradient direction/cancellation, and causal mask checks. **If `not s0["preflight_passed"]`, STOP and fix before training.**
3. **Train with Palantiri custody:**
   - Compile via `CampaignDesignSpec` / `compile_campaign_plan` (`diff_planned_vs_resolved_scope`), dispatch via `CampaignOrchestrator.run_adaptive_waves` / `run_registered_plan`, track required/optional claims in `ScientificObligationLedger` and independent draws (`count_independent_replication_groups`, `AttemptReservationLedger`), and save custom state via `save_exact_checkpoint_with_providers` / `StateProviderRegistry`.
4. **Stage 1 — Hot-VRAM Checkpoint Eval (14 testers `I01–I03, A03–A04, C01–C07, E01–E02`):**
   - Call `GauntletBridge.run_v4_stage1_checkpoint(adapter, batch_size=64, out_dir=..., leaderboard_path=...)` immediately while `nn.Module` is still in VRAM (`LiveEvalContext` caches prompts, isolates per-tester CUDA OOMs, enforces strict 4-state verdicts: `PASS | FAIL | NOT_APPLICABLE | ADAPTER_ERROR`).
   - Use `GauntletBridge.v4_report_to_diagnostics_payload(report)` so `ADAPTER_ERROR` is flagged in `adapter_errors` and **only** scientific `FAIL` `g_corr_hint` tokens feed `route_corrective_action` / `build_job_resolver`.
5. **Stage 2 — Campaign Integration & Universal Offline Bundle (4 testers `G01–G04`):**
   - Call `GauntletBridge.run_v4_stage2_campaign(arm_reports, sealed_cases=..., out_dir=...)` → emits `GAUNTLET_GPU_SCORECARD.{md,json}` and `GAUNTLET_LEADERBOARD.jsonl`. Always include `stage2.json` and `GAUNTLET_GPU_SCORECARD.{md,json}` inside `summary_files` of `export_session_archives(...)` so they appear directly in `*_SUMMARY.zip`.
   - **Mandatory GAUNTLET Visibility Rule:** Always print exact `PASS / FAIL / NOT_APPLICABLE / ADAPTER_ERROR` counts and `coverage_summary` / `warnings` in your final result report. If `C01–C07` were overridden to `NOT_APPLICABLE` (warning `GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED`), state that explicitly at the top and display the native domain benchmark table right beside it.
   - Use the sole canonical **`gauntlet`** branch (never stale `gauntlet-v3`) when citing or archiving upstream GAUNTLET commits.
   - Export self-describing offline handoffs via `export_v4_handoff_archive` / `GauntletBridge.export_v4_handoff_bundle(..., snapshot_files=..., as_zip=True)` (`EVALUATION_HANDOFF_MANIFEST.json` + optional `model_snapshot/`) so any cross-branch agent evaluates with one command (`python -m gauntlet eval-bundle <zip>` or `python -m anra_v5.palantiri gauntlet-v4-eval-bundle --bundle <zip>`).
   - **Canonical Live-GPU + Archive Wiring (copy-paste skeleton):**
     ```python
     from anra_v5.palantiri import GauntletBridge, export_session_archives, export_v4_handoff_archive

     adapter = GauntletBridge.build_live_adapter(
         model_id=job_id, architecture_id=arch_id, io_contract="choice_scorer",
         module=model, device="auto", score_choices_fn=score_fn, training_metadata=meta,
     )
     s0 = GauntletBridge.run_v4_stage0_preflight(adapter, dataset=ds, loss_fn=loss_fn, fail_fast=True)
     assert s0["preflight_passed"]  # Never launch GPU training if False

     # Train with Palantiri custody (run_adaptive_waves / save_exact_checkpoint_with_providers) ...

     s1 = GauntletBridge.run_v4_stage1_checkpoint(adapter, batch_size=64, out_dir=run_dir / "s1", leaderboard_path=lb_path)
     diag = s1["diagnostics_payload"]
     if s1["has_adapter_error"]:
         raise RuntimeError(f"Fix wiring/device ADAPTER_ERROR first: {s1['adapter_errors']}")
     routed = GauntletBridge.route_corrective_action(diag, rules=preregistered_rules)  # routes scientific FAIL only

     s2 = GauntletBridge.run_v4_stage2_campaign(arm_reports, sealed_cases=sealed, out_dir=campaign_dir / "s2")
     export_session_archives(...)
     export_v4_handoff_archive(zip_path, model_id=job_id, architecture_id=arch_id, source_commit_sha=sha,
                               checkpoint_path=ckpt_pt, io_contract="choice_scorer",
                               loader_entrypoint="mod:load_fn", snapshot_files=[model_py])
     ```
   - **Level-10 Scientific Lifecycle:** `Scientific question -> Registered hypothesis -> Stage-0 causal kill gate (ARCH05) & IVIL hook validator (check-ivil-subject) -> GAUNTLET qualification (v4 + IVIL v3.0) -> Palantiri execution (Python / C17 / C++20 / Rust / CUDA-NVRTC / 2xT4 / TPU v5e-8) -> 3-axis scorecard, iso-quality cost-to-threshold & shortcut-gap measurement -> Diagnostic feedback & evidence-gated hybrid planning -> Controlled correction -> Independent confirmation -> verify-campaign-bundle`.
   - **Level-10 Discovery, Hardware Honesty, L10-RESUME & Completeness Gates:**
     - **Stage-0 Causal Kill Gate & Hook Schema Preflight:** Pass `causal_subject=` / `causal_mask_fn=` (`require_causal_mask=True`) into `GauntletBridge.run_v4_stage0_preflight(..., fail_fast=True)` so future-token leaks abort in `< 3s` before step 1. Run `python -m anra_v5.palantiri check-ivil-subject` (`GauntletBridge.validate_ivil_subject_hooks`) to catch missing hook keys (`ADAPTER_ERROR`) before training starts.
     - **Native True Param Count (`E01`):** For native C17/C++20/Rust/CUDA-NVRTC engines, pass `true_param_count=` / `param_count_fn=` and `is_native_runtime=True` to `GauntletBridge.build_live_adapter` (raises immediately if omitted).
     - **3-Axis Scorecard, Iso-Quality & Shortcut Gap (`discovery_scorecard.py`):** Always report `(A) runtime_integrity`, `(B) mechanism_causality`, and `(C) learned_generalization` separately (`build_three_axis_scorecard`), track cost-to-threshold (`compute_iso_quality_cost_to_threshold`), and compute `delta_shortcut` (`compute_shortcut_gap`).
     - **Hardware Honesty (`c17`, `cuda_nvrtc`, `.xmsk`), `L10-RESUME` & Bundle Gate:** Emit `NativeProfileReceipt` with `HardwareAttestation` and reject unsupported precision claims (`audit_hardware_precision_honesty`, e.g., `bf16`/`fp4` on `sm_75` T4). Verify interrupt-resume bit-exactness (`verify_interrupt_resume_bit_exactness`, catching cosine-LR resets). Gate final multi-model zips with `python -m anra_v5.palantiri verify-campaign-bundle --bundle <zip>` (`verify_campaign_bundle_completeness`) before claiming `scientifically_complete=True`.
   - **Level-9 Multi-Language, IVIL Discovery & Post-V10/Y11 Safeguards:**
     - **GAUNTLET IVIL v3.0.0 (`36/36`) Stage-0 Kill Gate, Multi-Seed Power & Hybrid Compiler:** Before step 1 of causal LM / 20M+ runs, call `GauntletBridge.run_ivil_stage0_kill_gate(subject, require_causal_mask=True, fail_fast=True)`. Call `GauntletBridge.run_ivil_discovery(...)` to map the 6 AGI primitives and 4-stage earliest causal bottlenecks, `GauntletBridge.compile_ivil_hybrid_plan(ivil_report, source_commit=..., protocol_sha256=...)` to turn only verified donor proposals (citing passing `IVIL-ARCH02`/`ARCH09`/`ALG04`/`ALG05` mechanistic proof, zero `ADAPTER_ERROR`s) into 4-arm preregistered hybrid plans (baseline, donor, hybrid, norm-matched sham), and `GauntletBridge.aggregate_ivil_multiseed(arm_seed_reports, min_seeds=3, out_dir=...)` at campaign end to distinguish `CONFIRMED_LAW` from `PRELIMINARY_LOW_SEED` / `UNDERTRAINED_HORIZON`.
     - **Native Multi-Language Runtime Custody (`anra_v5/planthir/native_runtime.py`):** Wrap Python/C++20/Rust engines with `NativeRuntimeSpec`, reject proxy parameter underreporting via `audit_true_parameter_count`, verify compiled binary SHA-256 via `verify_native_binary_custody`, and block tracked `.exe`/`.dll`/`.so`/`.xirs`/`.x12s` via `audit_no_tracked_native_binaries` (`python -m anra_v5.palantiri native-audit ...`).
     - **Post-V10 / Post-Y11 Hard Gates:** Confirm causal ablations restore weights identically (`compute_module_weight_digest` + `verify_ablation_weight_restoration`), enforce serial-vs-batched parity before cognitive scoring (`audit_serial_vs_batched_parity`), and reject FP16 overflow retry skew across arms (`audit_attempted_vs_successful_retries`).
   - **Production Hardening (`production-shield`, `5/5`) & Unified Session (`PalantiriExperimentSession`):**
     - **Single-Object Lifecycle:** Prefer `PalantiriExperimentSession(campaign_id, work_dir, source_commit=..., protocol_sha256=...)` (`preflight` → `lock_budget` → `verify_resume_binding` → `record_arm` → `finalize`) so preflight receipts, `CALIBRATED_BUDGET_LOCK.json`, 3-axis scorecards, `AGI_DISCOVERY_SYNTHESIS.md`, `joint_comparison.json`, and portable completeness-verified ZIPs are produced automatically.
     - **Token Starvation, Compute Ledger & Locked Budgets:** Audit real non-pad tokens, padding waste, supervision density, 6ND FLOPs, MFU, and iso-token skew via `audit_token_starvation_and_compute_ledger` / `python -m anra_v5.palantiri audit-tokens`. Lock immutable `stage_steps` once with OOM microbatch halving via `calibrate_and_lock_budget` (resumed runs reuse `lock_sha256` and never recalibrate).
     - **Deterministic Resume, Optimizer Binding & Dual-GPU Safety:** Wrap critical training/resume verification in `deterministic_kernel_context` (`verify_interrupt_resume_bit_exactness(..., enforce_deterministic=True)`), verify resumed optimizer parameter binding via `audit_optimizer_param_binding`, and check dual-GPU worker scripts for `ThreadPoolExecutor`/shared-RNG hazards via `audit_dual_gpu_worker_safety`. Use `GauntletBridge.diagnostic_probe_context` (disables `grad_checkpointing` during tiny probes) and `GauntletBridge.preflight_all_variants` before notebook generation; write per-job Stage-1 leaderboards (`per_job_leaderboard_dir`) and merge in Stage 2 (`merge_stage1_leaderboards`).
     - **Portable Archives & Remote-Pinned Notebooks:** Verify forward-slash ZIP members and JSON manifests via `audit_portable_archive_hygiene` / `python -m anra_v5.palantiri audit-zip-portability` (enforced inside `verify-campaign-bundle` for `.zip` files). Verify commits exist on `origin` before pinning via `verify_commit_pushed_to_remote` / `build_pinned_kaggle_notebook(..., verify_remote=True)`. **Exact argument order:** `verify_pinned_notebook_bytes(notebook_path, expected_notebook)` (path first, dict second).
     - **Active-Science & Continual-Episode Helpers:** Use `ContinualEpisodeLedger` / `audit_active_chunk_schedule_parity` (e.g. `(16, 16)` vs `(32,)`), `audit_disjoint_active_splits` (`train ∩ active_queries ∩ eval == ∅`), `audit_post_selection_double_dipping`, `LaptopGuard` (CPU thread cap + thermal abort), and `verify_deterministic_audit` / `python -m anra_v5.palantiri verify-deterministic-audit`.
   - **V9.5 / VX9.5 Unified Multi-Session Recovery:** Use `run_dual_gpu_campaign` (crash-safe `finally:` `PARTIAL_JOB_STATES.json` + optional `mirror_working_dir`), `load_resume_state` (supports both `.zip` and auto-unzipped Kaggle `jobs/*/DONE.json` dirs + `expected_curriculum_version`/`expected_protocol_sha256`), `discover_resume_archive`, `SelectionReceipt` + `verify_selection_receipt`, `exact_dedup_key`, `estimate_export_disk_bytes`, and `export_session_archives(..., summary_first=True, fallback_on_enospc=True)` (`STORAGE.json` external weight split).

---

## 4. Two-Agent Protocol, Paths 1–2 & Quality-First Override Law

Use [`orchestrator_agent.md`](orchestrator_agent.md) to design hypotheses, controls, obligations, and compute budgets, and [`execution_agent.md`](execution_agent.md) to build, run, verify, and archive on `git branch --show-current`.
- **Path 1 (Existing arms / CLI):** `boot-all`, `doctor`, `schema`, `init`, `validate`, `preflight`, `design` (`--capabilities` alias for `--focus`), `brief` (`--focus gauntlet`), `shield`, `scientific-shield`, `level9-shield`, `level10-shield`, `production-shield`, `check-ivil-subject`, `verify-campaign-bundle`, `audit-tokens`, `audit-zip-portability`, `verify-deterministic-audit`, `gauntlet-discover`, `gauntlet-v4-discover`, `gauntlet-ivil-discover`, `gauntlet-ivil-calibrate`, `native-audit`, `tpu-info`, `tpu-preflight`, `compile-plan`, `run`, `resume`, `inspect-run`, `status`, `obligations`, `plan-notebooks`, `verify-bundle --bundle-dir <dir>`, `replay-bundle --bundle-dir <dir>`, `gauntlet-v4-eval-bundle --bundle <zip>`, `verify-archive --archive <zip>`, `replay-archive --archive <zip>`, `replay-v91 <zip>`, `explain-error --code <CODE>`.
- **Path 2 (New architecture / env / loss):** Governed by the **6-Rule Zero-Degradation Specification** (preserve question, treatment, matched controls, hard cases, compute budget, decision rule; compile via `CampaignDesignSpec` or `ExperimentModule`, check `diff_planned_vs_resolved_scope`, verify cold replay via `replay_archive` + `verify.py`).

### Quality-First Override Law & Closed Feedback Loop
- **HARD SCIENTIFIC LAWS:** Preserve matched controls, paired seeds, negative results, failures, and held-out custody (`pending_confirm_jobs == []`, real cold `GauntletBridge.execute_independent_confirmation` + `ConfirmLock`). Only the owner authorizes costly GPU runs, private panels, or promotion.
- **SOFT ENGINEERING DEFAULTS:** Wrap or replace any helper that limits science. Log overrides in `PALANTIRI_GAPS_AND_OVERRIDES` and append a structured `PALANTIRI_FEEDBACK` block (and `GAUNTLET_FEEDBACK` for judge issues) so `index_platform_feedback` → `brief` automatically warns the next agent, and upstream fixes get regression-tested on a minimal fixture without mutating historical runs or `gauntlet/`.

---

## 5. Mandatory Builder Contract & Gotchas

- Check `verify_full_mode_dispatch` before `run_registered_plan` / `run_adaptive_waves`; match custom `job.worker_id` values against registered specs and `CUDA_VISIBLE_DEVICES`.
- Use `admit_slice` / `plan_remaining_updates_wave` for resumable waves, `reconcile_verified_resume` + `verify_recovery_next_step_parity` for exact crash parity, and `verify_session_archive` (`archive_sha256`) after `export_session_archives`.
- Run `u0000` across every architecture; whenever `supports_fp16` is enabled, run `validate_fp16_autocast_forward_backward` via `u0000_fp16_autocast_fn` and cast attention score+mask+softmax (`bmm`/`matmul`/`einsum`) to `.float()` outside FP16 autocast before `-1e9` masking (`c10::Half` max `65504` overflows otherwise).
- Construct `v5_model.core.initialize` with explicit `vocabulary` (`verify_shared_backbone_and_head_overhead`, `optimizer_spec_sha256`), use `StaticPromptKernel` + `policy.reset_episode()`, validate `SubgoalProbeSpec` against `forbidden_metadata_key` leaks, and frame `TokenSample` answers with `UTF8.special(SpecialToken.ANSWER)`.
- Use `decode_generated_bytes` or `UTF8.decode_lossy` for unconstrained outputs (`UTF8.decode` only on guaranteed valid inputs), write JSON receipts and `CRASH_RECEIPT.json` via `dump_json_safe` / `write_json_safe`, never call `trainer.save()` twice on the same update, pin notebooks (`owner_authorized=True` only when authorized, verified via `git archive --format=zip` + `zipfile` — default to **thin ~15–30 KB launchers** checking out `SOURCE_SHA` when Kaggle Internet is ON, and use **self-contained offline LZMA+base85 bundles `< 1 MB`** *only* when Internet must stay OFF), and run fast unit fixtures (`in_process_runner`, `canary` profiles) locally before cloud scaling.
- **Kaggle TPU v5e-8 Execution Contract (Zero Tolerance — read [`research/planthir/TPU_V5E8_GUIDE.md`](research/planthir/TPU_V5E8_GUIDE.md)):**
  - Choose `SWEEP_8WAY` (`TpuCampaignLauncher.run_sweep_8way`, 8 independent DAG jobs, seed strictly from `job_id`/`init_seed`, never chip ordinal) or `SPMD_8CHIP` (`TpuStepEngine` + `compute_spmd_batch_plan` + `shard_indices_for_ordinal(..., drop_last=True)` + `verify_spmd_weight_parity`).
  - Pass `run_tpu_u0000_preflight_gate` and `python -m anra_v5.palantiri tpu-preflight --source ... --strict-hygiene` BEFORE launching TPU quota.
  - Set `XLA_PERSISTENT_CACHE_PATH=/tmp/xla_cache` (never `/kaggle/working`), launch PJRT with `torch_xla.launch` (no `start_method="fork"`) or `xmp.spawn(..., nprocs=None)` (NEVER `nprocs=8`), pad batches via `StaticShapeBucketer` + `XlaCompileGuard(max_post_warmup_compiles=0)`, use native BF16 without `GradScaler`/`.half()`/`torch.float16`/`.to("cuda")`/`pin_memory=True`/`.nonzero()`/per-step `.item()`, honor the 45-min / 2 GB reserves (`reconcile_stale_claims` + `PENDING_QUEUE.json`), save CPU-portable checkpoints (`save_portable_tpu_checkpoint` / `TpuStepEngine.save_exact_checkpoint`), bridge live weights to GAUNTLET v4 via `build_tpu_gauntlet_adapter`, and emit notebooks via `build_pinned_kaggle_tpu_notebook`.

---

## 6. Cross-Branch Sync (When Another Branch Lacks Level-8 + GAUNTLET v4)

- **Bash:** `git fetch origin <src> && git checkout origin/<src> -- anra_v5/planthir anra_v5/palantiri anra_v5/planter PALANTIRI_AGENT.md GAUNTLET_AGENT.md orchestrator_agent.md execution_agent.md research/planthir && python -m anra_v5.palantiri doctor`
- **PowerShell:** `git fetch origin <src>; git checkout origin/<src> -- anra_v5/planthir anra_v5/palantiri anra_v5/planter PALANTIRI_AGENT.md GAUNTLET_AGENT.md orchestrator_agent.md execution_agent.md research/planthir; python -m anra_v5.palantiri doctor`
