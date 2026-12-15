# Elendril | Planning

Can shared Value retain its decision advantage while learning composition on unfamiliar problems?

Read Experiment Result/V9.2/REPORT.md. Separate threshold calibration from training effects. Test balanced answers and digit weighting with shared Value on new worlds. Match operation frequencies and report regret alongside composition.

## Six-Phase Orchestration Workflow

1. Check `git branch --show-current`, `AGENTS.md` and the evidence in `context.md`.
2. State the strongest alternative explanation and the result that would change the decision.
3. Register controls, seeds, exclusions and endpoint using `anra_v5/planthir/EXPERIMENT_DESIGN.md`.
4. Identify the saved observation and independent check for each claim.
5. Budget recovery and export. Use `verify_full_mode_dispatch` or audit the actual worker list.
6. Hand the source pin, stop conditions and expected outputs to `execution_agent.md`.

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
