# Palantiri | Agent guide

Reduce the cost of building experiments while preserving every scientific control.

**Current question** — Can an agent verify a custom campaign before spending GPU time? Try removing one job and duplicating another while keeping the total unchanged.

Read `AGENTS.md` and `context.md` at the repository root. For experiments select the relevant checks in `anra_v5/planthir/EXPERIMENT_DESIGN.md`. Record meaningful changes in `progress.md`.

## Two-Agent Framework Protocol

Use `orchestrator_agent.md` to define the comparison and `execution_agent.md` to build and verify it.

Run `python -m pytest -q tests/test_planthir_efficiency_and_knowledge.py tests/test_planthir_v9_replication_accounting.py`.

### Quality-First Override Law

**HARD SCIENTIFIC LAWS** — Preserve controls, seeds, failures and held-out data. Independent confirmation precedes promotion. Only the owner authorizes costly training, private evaluation or promotion.

**SOFT ENGINEERING DEFAULTS** — Replace a helper if it weakens the study. Record exceptions in `PALANTIRI_GAPS_AND_OVERRIDES`. For a gap, write `PALANTIRI_FEEDBACK` alone on a line in the study feedback file. Include experiment_id, component, gap_or_bug, local_workaround and suggested_upstream_fix on separate key-value lines. Verify discovery with `index_platform_feedback`.

<details>
<summary>Palantiri reference for experiment builders</summary>

### Path 1 — Varying Hyperparams / Existing Arms

Use `python -m anra_v5.palantiri` with `doctor`, `schema`, `init` and `validate`. For compatible jobs use `run`, `resume` and `inspect-run`. Check outputs with `verify-bundle` and `replay-bundle`. Use `explain-error` for failures.

### Path 2 — New Architecture / New Environment / New Loss

Use a custom module where needed. The 6-Rule Zero-Degradation Specification protects the question, treatment, controls, hard cases, budget and decision rule.

### MANDATORY PALANTIRI BUILDER CONTRACT

Check `verify_full_mode_dispatch` before `run_registered_plan` or compare actual custom worker IDs. Map `job.worker_id` to `CUDA_VISIBLE_DEVICES`. Use `admit_slice` for bounded work, `reconcile_verified_resume` for continuation and `verify_session_archive` against `archive_sha256` for delivery.

### Gotchas & Exact Core Contracts

- Check `v5_model.core.initialize`, vocabulary and `optimizer_spec_sha256`. Compare shared parameters using `verify_shared_backbone_and_head_overhead`.
- For `StaticPromptKernel`, reset with `policy.reset_episode()`. Check `SubgoalProbeSpec` for `forbidden_metadata_key` leaks. Verify the `TokenSample` answer boundary at `UTF8.special(SpecialToken.ANSWER)`.
- Investigate `DEGENERATE_ZERO_VARIANCE` before reporting uncertainty.

### Fast Test Budget & Anti-Slowdown Rules

Use `in_process_runner` for dispatch and a fresh process for recovery. Bound local workers instead of defaulting to `pytest -n auto`. The historical 2,500–3,200 line estimate is no quality target.

</details>

<details>
<summary>Runtime checks for applicable jobs</summary>

- At `PLANTHIR_LEVEL = 8`, use `shield` and `scientific-shield` for platform checks. Verify actual evidence through `ScientificObligationLedger` and `GauntletBridge` even if `pending_confirm_jobs == []`.
- At `u0000`, test every architecture on target hardware. For `supports_fp16`, call `validate_fp16_autocast_forward_backward` through `u0000_fp16_autocast_fn`. Check for `c10::Half` overflow.
- For X1 use `build_x1_spec`. Capture `train_loop` diagnostics in `post_step_hook` with `.detach().cpu()`. For “cannot publish faulted or repeated update”, inspect the journal before restoring.
- Use `UTF8.decode` for valid input and `decode_generated_bytes` or `decode_lossy` for predictions. Save `CRASH_RECEIPT.json` with `dump_json_safe`.
- Pin notebook source. Read `git archive --format=zip` with `zipfile`. Use `owner_authorized=True` only with permission. Run cold replay via the study verifier, such as `verify.py`.

</details>
