# Palantiri | Execution

Import anra_v5.palantiri and change shared code in anra_v5/planthir/. Compare the submitted IDs to the registry minus verified completions. Restore a checkpoint, then compare the next input, optimizer state and weights with uninterrupted execution.

Run `python -m pytest -q tests/test_planthir_efficiency_and_knowledge.py tests/test_planthir_v9_replication_accounting.py`.

## Before handoff

Read `AGENTS.md` and `context.md` at the repository root. For experiments select the relevant checks in `anra_v5/planthir/EXPERIMENT_DESIGN.md`. Record meaningful changes in `progress.md`. Check the plan in `orchestrator_agent.md`.

For campaigns compare `verify_full_mode_dispatch` with the registry before `run_registered_plan`. For custom dispatch inspect each `job.worker_id` and its assigned jobs. Check `SubgoalProbeSpec` inputs for leaks with `forbidden_metadata_key`. Verify the local `v5_model.core.initialize` signature for legacy models.

Verify the archive with `verify_session_archive`. Report completed, missing and failed work separately.

### Quality-First Override Law

**HARD SCIENTIFIC LAWS** — Preserve controls, seeds, failures and held-out data. Independent confirmation precedes promotion. Only the owner authorizes costly training, private evaluation or promotion.

**SOFT ENGINEERING DEFAULTS** — Replace a helper if it weakens the study. Record exceptions in `PALANTIRI_GAPS_AND_OVERRIDES`. For a gap, write `PALANTIRI_FEEDBACK` alone on a line in the study feedback file. Include experiment_id, component, gap_or_bug, local_workaround and suggested_upstream_fix on separate key-value lines. Verify discovery with `index_platform_feedback`.

<details>
<summary>Runtime checks for applicable jobs</summary>

- At `PLANTHIR_LEVEL = 8`, use `shield` and `scientific-shield` for platform checks. Verify actual evidence through `ScientificObligationLedger` and `GauntletBridge` even if `pending_confirm_jobs == []`.
- At `u0000`, test every architecture on target hardware. For `supports_fp16`, call `validate_fp16_autocast_forward_backward` through `u0000_fp16_autocast_fn`. Check for `c10::Half` overflow.
- For X1 use `build_x1_spec`. Capture `train_loop` diagnostics in `post_step_hook` with `.detach().cpu()`. For “cannot publish faulted or repeated update”, inspect the journal before restoring.
- Use `UTF8.decode` for valid input and `decode_generated_bytes` or `decode_lossy` for predictions. Save `CRASH_RECEIPT.json` with `dump_json_safe`.
- Pin notebook source. Read `git archive --format=zip` with `zipfile`. Use `owner_authorized=True` only with permission. Run cold replay via the study verifier, such as `verify.py`.

</details>
