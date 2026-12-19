# AN-RA | Start here

**Vision.** Build one learner that can acquire a skill, retain it through later training and use it to learn a different skill with less experience. Test whether a change to memory, weights or architecture earns its cost. Require independent evidence before promoting it.

**First decision.** What would you do differently if the result went the other way? State the question, strongest rival explanation and smallest test that separates them. Check the last result before spending compute.

| Branch | Where to start |
|---|---|
| `Elendril` | Learner and V9.1 checkpoints. Test whether a mechanism survives unfamiliar worlds. |
| `hitchhiker` | Avendi experiments. Read the latest owner results in README before scheduling more jobs. |
| `palantiri` | Reusable execution, recovery and evidence. Reduce repeated work without cutting the study. |
| `gauntlet-v3` | Independent evaluation. Test the scorer against missing, duplicated and reversed evidence. |
| `neon/hexcore-grand-discovery` | Integrated HEXCORE research. Turn theoretical predictions into falsifiable model tests. |
| `anra-hexcore` | Separate HEXCORE tree. Use the integrated branch for Gauntlet and Palantiri. |
| `codex/gauntlet-integration` | Verify that saved decisions survive export, replay and recovery across both tools. |

**Evidence to carry forward.** Read `GAUNTLET_INTEGRATION.md` at the repository root. In seed 223, Value solved 5/20 fresh price pairs versus Numeric 0/20. Only 17 pairs were distinct. When each counted once, QUERY recall tied at 12/17. The useful lead is fewer unnecessary purchases of information at high fees. Test that on unique matched worlds across seeds. The cause remains unresolved.

**Working agreement.** Use Palantiri where it helps. Write custom code when necessary. Keep every agreed arm, hard case, control and seed. Record blocked work. The 80% token-saving goal measures the platform and never caps an experiment. Keep costly training, sealed evaluation and promotion under owner control.

**Leave a useful handoff.** Record what changed, what failed, evidence paths, uncertainty and the next decision in the existing report and progress register. If a tool fell short, include `PALANTIRI_FEEDBACK` or `GAUNTLET_FEEDBACK` with the gap, workaround and smallest regression test. Check previous feedback before rebuilding anything.

This checkout has no Gauntlet package. Follow the local README for native checks. Keep experiment records on their originating branch.

---

# Palantiri Agent Constitution (`agent.md` — `PLANTHIR_LEVEL = 8`)

> **Start here for every AN-RA experiment.** AN-RA is an ML research and engineering project working toward AGI. **Palantiri (`anra_v5.palantiri` / `anra_v5.planthir` / `anra_v5.planter`, `PLANTHIR_LEVEL = 8`)** owns execution, custody, and reproducibility; **GAUNTLET (`gauntlet/`, v2/v3 `73` testers + v4.0 `28` self-calibrated live-GPU testers)** owns independent scientific judgment. Mirrors are kept byte-identical at `agent.md`, `anra_v5/planthir/agent.md`, and `research/planthir/agent.md`.

---

## 1. Creative Freedom vs. Zero-Tolerance Discipline

- **Where you have creative freedom:** Scientific hypotheses, model architectures, objectives, controls, and wrapping or replacing soft Palantiri helpers when a new mechanism requires it (Path 2).
- **Where you have ZERO tolerance (hard discipline — no improvisation):**
  1. Never skip preflight, smoke, or calibration gates (`doctor`, `shield`, `scientific-shield`, `gauntlet selfcheck`, `gauntlet calibrate-v4`, Stage 0 `fail_fast=True`).
  2. Never burn GPU hours after a Stage 0 failure or `ADAPTER_ERROR` — fix the wiring/device/schema bug and re-pass Stage 0 before training.
  3. Never conflate `ADAPTER_ERROR` (instrumentation/device/type/EOS mismatch) with a model `FAIL` or `0%` score.
  4. Never drop matched controls, seeds, negative results, failures, or held-out custody (`pending_confirm_jobs == []`).
  5. Never treat `training_complete` as `scientifically_complete` when obligations are unresolved, never unlock confirmation without cold-rescored held-out execution, never resume weights-only checkpoints as exact continuation, and never mutate `gauntlet/`.

---

## 2. Mandatory Boot & Progressive Reading Flow (Execute in Exact Order)

1. **Check branch & repo rules:** Run `git branch --show-current` (never hardcode a different branch) and read [`AGENTS.md`](AGENTS.md).
2. **Pull compact task brief & design checklist (saves tokens):** Run:
   ```bash
   python -m anra_v5.palantiri brief --focus core <module>
   python -m anra_v5.palantiri design --focus core measurement delivery
   ```
   Read [`anra_v5/planthir/EXPERIMENT_DESIGN.md`](anra_v5/planthir/EXPERIMENT_DESIGN.md) and `context.md` (if present). This surfaces prior curated findings, exact hooks, and past `PALANTIRI_FEEDBACK` fixes before you write code.
3. **Read your role & judge guides automatically (no hesitation on single-agent runs):**
   - Planning / designing → [`orchestrator_agent.md`](orchestrator_agent.md)
   - Building / executing / verifying → [`execution_agent.md`](execution_agent.md)
   - Evaluating / qualifying / scoring → [`gauntlet/AGENT.md`](gauntlet/AGENT.md), [`gauntlet/GAUNTLET.md`](gauntlet/GAUNTLET.md), and [`research/planthir/GAUNTLET_INTEGRATION_GUIDE.md`](research/planthir/GAUNTLET_INTEGRATION_GUIDE.md)
   - Kaggle TPU v5e-8 execution → [`research/planthir/TPU_V5E8_GUIDE.md`](research/planthir/TPU_V5E8_GUIDE.md) (mandatory before any TPU code or notebook)
   - **Single-Agent End-to-End Rule:** If you are invoked alone to run an experiment end-to-end (*"read `agent.md` and execute the experiment"*), do **not** stop or ask whether you are the Orchestrator or Execution agent — execute **both roles in order**: follow `orchestrator_agent.md` first (lock hypothesis, matched controls, obligations, `IOContract`), then execute `execution_agent.md` + `gauntlet/AGENT.md` + `GAUNTLET_INTEGRATION_GUIDE.md` (and `TPU_V5E8_GUIDE.md` on TPU) through verified delivery and closed feedback.
4. **Run mandatory platform & judge gates before building or launching:**
   ```bash
   python -m anra_v5.palantiri doctor
   python -m anra_v5.palantiri shield
   python -m anra_v5.palantiri scientific-shield
   python -m gauntlet selfcheck
   python -m gauntlet calibrate-v4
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
   - Call `GauntletBridge.run_v4_stage2_campaign(arm_reports, sealed_cases=..., out_dir=...)` → emits `GAUNTLET_GPU_SCORECARD.{md,json}` and `GAUNTLET_LEADERBOARD.jsonl`.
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
   - **Level-8 Scientific Lifecycle:** `Scientific question -> Registered hypothesis -> GAUNTLET qualification -> Palantiri execution -> GAUNTLET measurement -> Diagnostic feedback -> Controlled correction -> Independent confirmation`.

---

## 4. Two-Agent Protocol, Paths 1–2 & Quality-First Override Law

Use [`orchestrator_agent.md`](orchestrator_agent.md) to design hypotheses, controls, obligations, and compute budgets, and [`execution_agent.md`](execution_agent.md) to build, run, verify, and archive on `git branch --show-current`.
- **Path 1 (Existing arms / CLI):** `doctor`, `schema`, `init`, `validate`, `preflight`, `design`, `brief`, `shield`, `scientific-shield`, `gauntlet-discover`, `gauntlet-v4-discover`, `tpu-info`, `tpu-preflight`, `compile-plan`, `run`, `resume`, `inspect-run`, `status`, `obligations`, `plan-notebooks`, `verify-bundle --bundle-dir <dir>`, `replay-bundle --bundle-dir <dir>`, `gauntlet-v4-eval-bundle --bundle <zip>`, `verify-archive --archive <zip>`, `replay-archive --archive <zip>`, `replay-v91 <zip>`, `explain-error --code <CODE>`.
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
- Use `decode_generated_bytes` or `UTF8.decode_lossy` for unconstrained outputs (`UTF8.decode` only on guaranteed valid inputs), write JSON receipts and `CRASH_RECEIPT.json` via `dump_json_safe` / `write_json_safe`, never call `trainer.save()` twice on the same update, pin notebooks (`owner_authorized=True` only when authorized, verified via `git archive --format=zip` + `zipfile`), and run fast unit fixtures (`in_process_runner`, `canary` profiles) locally before cloud scaling.
- **Kaggle TPU v5e-8 Execution Contract (Zero Tolerance — read [`research/planthir/TPU_V5E8_GUIDE.md`](research/planthir/TPU_V5E8_GUIDE.md)):**
  - Choose `SWEEP_8WAY` (`TpuCampaignLauncher.run_sweep_8way`, 8 independent DAG jobs, seed strictly from `job_id`/`init_seed`, never chip ordinal) or `SPMD_8CHIP` (`TpuStepEngine` + `compute_spmd_batch_plan` + `shard_indices_for_ordinal(..., drop_last=True)` + `verify_spmd_weight_parity`).
  - Pass `run_tpu_u0000_preflight_gate` and `python -m anra_v5.palantiri tpu-preflight --source ... --strict-hygiene` BEFORE launching TPU quota.
  - Set `XLA_PERSISTENT_CACHE_PATH=/tmp/xla_cache` (never `/kaggle/working`), launch PJRT with `torch_xla.launch` (no `start_method="fork"`) or `xmp.spawn(..., nprocs=None)` (NEVER `nprocs=8`), pad batches via `StaticShapeBucketer` + `XlaCompileGuard(max_post_warmup_compiles=0)`, use native BF16 without `GradScaler`/`.half()`/`torch.float16`/`.to("cuda")`/`pin_memory=True`/`.nonzero()`/per-step `.item()`, honor the 45-min / 2 GB reserves (`reconcile_stale_claims` + `PENDING_QUEUE.json`), save CPU-portable checkpoints (`save_portable_tpu_checkpoint` / `TpuStepEngine.save_exact_checkpoint`), bridge live weights to GAUNTLET v4 via `build_tpu_gauntlet_adapter`, and emit notebooks via `build_pinned_kaggle_tpu_notebook`.

---

## 6. Cross-Branch Sync (When Another Branch Lacks Level-8 + GAUNTLET v4)

- **Bash:** `git fetch origin <src> && git checkout origin/<src> -- anra_v5/planthir anra_v5/palantiri anra_v5/planter agent.md orchestrator_agent.md execution_agent.md research/planthir && python -m anra_v5.palantiri doctor`
- **PowerShell:** `git fetch origin <src>; git checkout origin/<src> -- anra_v5/planthir anra_v5/palantiri anra_v5/planter agent.md orchestrator_agent.md execution_agent.md research/planthir; python -m anra_v5.palantiri doctor`
