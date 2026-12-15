# Execution Agent Guide (`execution_agent.md` — `PLANTHIR_LEVEL = 8`)

> **Role:** Experiment Builder & Execution Agent. You were routed here from [`agent.md`](agent.md) (carrying a design from [`orchestrator_agent.md`](orchestrator_agent.md)). Build, test, and ship verified experiment code and archives on the current active branch using **Palantiri (`anra_v5.palantiri`)** and **GAUNTLET (`gauntlet/AGENT.md`)**.
> Mirrors are kept byte-identical at `execution_agent.md`, `anra_v5/planthir/execution_agent.md`, and `research/planthir/execution_agent.md`.

---

## 1. Execution & Verification Workflow

1. **Read context & check tooling first:**
   Read [`AGENTS.md`](AGENTS.md) and check `orchestrator_agent.md` + [`context.md`](context.md) / [`anra_v5/planthir/EXPERIMENT_DESIGN.md`](anra_v5/planthir/EXPERIMENT_DESIGN.md). Run:
   ```bash
   python -m anra_v5.palantiri brief --focus core <module>
   python -m anra_v5.palantiri doctor
   python -m anra_v5.palantiri shield
   python -m anra_v5.palantiri scientific-shield
   python -m gauntlet selfcheck
   ```
   Work on `anra_v5.palantiri` (making shared platform fixes under `anra_v5/planthir/` only when requested; never mutate `gauntlet/`).
2. **Validate scope, controls & Level-8 preflight before launching GPU runs:**
   - Check `verify_full_mode_dispatch` before calling `CampaignOrchestrator.run_registered_plan` or `run_adaptive_waves` (or verify custom worker IDs against the registered manifest).
   - Run `u0000` init + train + eval + `0xB5` decode smoke checks across every architecture; pass `u0000_fp16_autocast_fn` -> `validate_fp16_autocast_forward_backward` whenever `supports_fp16` is enabled.
   - Verify exact continuation with `save_exact_checkpoint_with_providers` / `restore_exact_checkpoint_with_providers` (or `StateProviderRegistry`) plus `verify_recovery_next_step_parity` so next-step weights, cursor, scaler, RNG, and optimizer states match uninterrupted execution.
3. **Execute, audit custody, score & report honestly:**
   - Track obligations with `ScientificObligationLedger` and independent evaluation/confirmation via `GauntletBridge` (keeping `pending_confirm_jobs == []` and running real cold `Independent confirmation` before promotion).
   - Export and verify bundles via `export_session_archives` + `verify_session_archive` (`archive_sha256`), decompose decision regret (`decompose_decision_regret`), inspect concentrated anomalies (`discover_anomalous_error_slices`), run `replay-archive` / `verify.py` cold replay, and report completed, missing, and failed work separately.
   - Append a concise `<= 5`-line entry to [`progress.md`](progress.md) before handoff or commit.

---

## 2. Quality-First Override Law

- **HARD SCIENTIFIC LAWS:** Never drop controls, seeds, failures, or held-out data. Only the owner authorizes costly training runs, private confirmation panels, or promotion.
- **SOFT ENGINEERING DEFAULTS:** Replace, wrap, or bypass any Palantiri helper that limits scientific quality. Document overrides in `PALANTIRI_GAPS_AND_OVERRIDES` and log missing capabilities in your study feedback file using a clean block starting with `PALANTIRI_FEEDBACK` on its own line:
  ```text
  PALANTIRI_FEEDBACK
  experiment_id: <id>
  component: <module_or_helper>
  gap_or_bug: <exact failure or missing capability>
  rule_overridden: <helper or default bypassed>
  local_workaround: <how you preserved the science>
  suggested_upstream_fix: <reproducible fix + test>
  ```
  Always close the loop on finished, interrupted, or blocked runs: link `PALANTIRI_FEEDBACK` (or a 1-line "no gaps" note) and `GAUNTLET_FEEDBACK` from the handoff, distinguish untested features from verified defects, and run `index_platform_feedback` / `python -m anra_v5.palantiri brief` so the next agent discovers your workaround or upstream fix automatically.

---

## 3. Battle-Tested Contracts & Gotchas

| Area / Symptom | Required Practice |
|---|---|
| Neural byte decoding (`UTF8.decode` crash on `0xB5`) | Never call unconstrained `UTF8.decode` on model outputs; use `decode_generated_bytes` or `UTF8.decode_lossy` (`UTF8.decode` only on guaranteed valid inputs). |
| FP16 `-1e9` (`c10::Half` overflow) | Wrap attention score+mask+softmax (`torch.bmm`/`matmul`/`einsum`) in FP32 (`autocast(..., enabled=False)`) and verify via `validate_fp16_autocast_forward_backward` + `u0000_fp16_autocast_fn`. |
| Scheduler worker IDs (`job.worker_id`) | In custom `in_process_runner(job, env, cmd)`, read `job.worker_id` (not `job.job_id`) and honor `CUDA_VISIBLE_DEVICES`. |
| Truth leaks (`SubgoalProbeSpec`, `forbidden_metadata_key`) | `decompose_subgoals(world)` must return `SubgoalProbeSpec` objects (never strings), and `metadata` must never include `forbidden_metadata_key` fields even as `None`. |
| Legacy `v5_model.core.initialize` & X1 specs | Construct core models via `v5_model.core.initialize(spec, seed, torch_module=torch)` and build X1 specs via `build_x1_spec`. |
| `train_loop` & repeated save error | Capture metrics in `post_step_hook` with `.detach().cpu()`. Never call `trainer.save()` twice on the same update (avoid `"cannot publish faulted or repeated update"`). |
| JSON crashes & partial salvage | Always serialize receipts and `CRASH_RECEIPT.json` inside `try/except/finally` using `dump_json_safe` / `write_json_safe`. |
| Archives (`verify_session_archive`, `archive_sha256`) | Read `archive_sha256` (not `"hashes"`), verify bundles with `verify_session_archive`, and verify source zips from `git archive --format=zip` via Python `zipfile`. |
| Notebooks (`owner_authorized=True`) | Set `owner_authorized=True` only with owner authorization; always verify cold replay with `verify.py` / `replay-archive` before closing. |
