# Palantiri Agent Guide (`agent.md` — `PLANTHIR_LEVEL = 8`)

> **Start here for every AN-RA experiment.** Palantiri (`anra_v5.palantiri` / `anra_v5.planthir` / `anra_v5.planter`, `PLANTHIR_LEVEL = 8`) is the **experiment platform**, and GAUNTLET (`gauntlet/`) is the **independent judge**. Mirrors are kept byte-identical at `agent.md`, `anra_v5/planthir/agent.md`, and `research/planthir/agent.md`.

---

## 1. Progressive Reading Flow (Do This Automatically in Order)

1. **Read repository rules first:** Open [`AGENTS.md`](AGENTS.md) for the progress register rule (`progress.md`), curated results hygiene, and strict GAUNTLET non-mutation rules.
2. **Pull a compact task brief (saves agent tokens):** Run `python -m anra_v5.palantiri brief --focus core <module>` (or `Palantiri.brief(...)`) and check `python -m anra_v5.palantiri design --focus <modules>` / [`anra_v5/planthir/EXPERIMENT_DESIGN.md`](anra_v5/planthir/EXPERIMENT_DESIGN.md) plus [`context.md`](context.md) when present. This surfaces real Python hooks, prior curated evidence, and known `PALANTIRI_FEEDBACK` workarounds in ~1,200 tokens.
3. **Read the remaining guides automatically for your role:**
   - **Planning / designing an experiment** → read [`orchestrator_agent.md`](orchestrator_agent.md).
   - **Building / running / verifying code & notebooks** → read [`execution_agent.md`](execution_agent.md).
   - **Evaluating, qualifying, scoring, or confirming checkpoints** → read [`gauntlet/AGENT.md`](gauntlet/AGENT.md) and [`gauntlet/GAUNTLET.md`](gauntlet/GAUNTLET.md), then verify the judge with `python -m gauntlet selfcheck`.

---

## 2. How Palantiri & GAUNTLET Work Together

- **Palantiri (`anra_v5.palantiri`) owns execution & custody:**
  - Single-source campaign compilation (`CampaignDesignSpec`, `compile_campaign_plan`, `execute_compiled_campaign`, `diff_planned_vs_resolved_scope`).
  - Adaptive multi-GPU execution & scheduling (`CampaignOrchestrator.run_adaptive_waves`, `run_registered_plan`, `DynamicLaneScheduler`, `plan_remaining_updates_wave`, `admit_slice`).
  - Exact continuation & named custom state providers (`CheckpointStore`, `save_exact_checkpoint_with_providers`, `restore_exact_checkpoint_with_providers`, `verify_recovery_next_step_parity`, `reconcile_verified_resume`).
  - Obligation custody, replication accounting & archives (`ScientificObligationLedger`, `AttemptReservationLedger`, `count_independent_replication_groups`, `export_session_archives`, `verify_session_archive`, `replay_archive`, `render_owner_first_page`, `build_pinned_kaggle_notebook`).
  - Preflight & scientific shields (`doctor`, `calibrate`, `shield`, `scientific-shield`, `preflight`).
- **GAUNTLET (`gauntlet/`) owns independent scientific judgment:**
  - Pre-training qualification, frozen checkpoint evaluation, cohort comparisons, and cold-rescored held-out confirmation via `GauntletBridge` (`discover_testers`, `qualify_before_training`, `evaluate_checkpoint`, `compare_cohorts`, `build_job_resolver`, `execute_independent_confirmation`, `build_scientific_report`). Never mutate `gauntlet/` to make an experiment pass.
- **Level-8 Scientific Lifecycle:**
  `Scientific question -> Registered hypothesis -> GAUNTLET qualification -> Palantiri execution -> GAUNTLET measurement -> Diagnostic feedback -> Controlled correction -> Independent confirmation`.

---

## 3. Two-Agent Framework Protocol & Implementation Paths

Use the **Two-Agent Framework Protocol**: [`orchestrator_agent.md`](orchestrator_agent.md) defines the falsifiable hypothesis, controls, obligations, and hardware/disk plan; [`execution_agent.md`](execution_agent.md) builds, tests, and executes it cleanly using `anra_v5.palantiri` + `gauntlet/`. Never hardcode a different branch name — always work on `git branch --show-current`.

### Path 1 — Varying Hyperparams / Existing Arms
Use the declarative CLI via `python -m anra_v5.palantiri`:
- **Preflight & config:** `doctor`, `schema`, `init`, `validate`, `preflight`, `design`, `brief`, `shield`, `scientific-shield`, `gauntlet-discover`.
- **Run & custody:** `run`, `resume`, `inspect-run`, `status`, `compile-plan`, `obligations`, `plan-notebooks`.
- **Verification & replay:** `verify-bundle --bundle-dir <dir>` (never `--dir`), `replay-bundle --bundle-dir <dir>`, `verify-archive --archive <zip>`, `replay-archive --archive <zip>`, `replay-v91 <zip>`, `explain-error --code <CODE>`.

### Path 2 — New Architecture / New Environment / New Loss
When existing arms or trainers cannot express new science, use a typed plugin or custom standalone module governed by the **6-Rule Zero-Degradation Specification** (preserve the scientific question, treatment, matched controls, hard cases, compute budget, and decision rule; compile/validate via `CampaignDesignSpec` / `compile_campaign_plan` or `ExperimentModule`, check scope with `diff_planned_vs_resolved_scope`, and run `replay_archive` + `verify.py` for independent cold replay).

---

## 4. Quality-First Override Law

- **HARD SCIENTIFIC LAWS (Never Break):** Preserve matched controls, seeds, negative results, failures, and held-out splits (`pending_confirm_jobs == []`). Run genuine `Independent confirmation` via `GauntletBridge.execute_independent_confirmation` + `ConfirmLock` before promotion. Only the owner authorizes costly GPU training, private evaluation, or promotion.
- **SOFT ENGINEERING DEFAULTS (Override When Needed):** If a helper or default weakens the experiment, wrap or bypass it cleanly. Log overrides in `PALANTIRI_GAPS_AND_OVERRIDES` and append a structured `PALANTIRI_FEEDBACK` block (alone on its own header line, followed by `experiment_id`, `component`, `gap_or_bug`, `rule_overridden`, `local_workaround`, and `suggested_upstream_fix`) to the study feedback file so `index_platform_feedback` surfaces it automatically for the next agent.

### Closed Feedback Loop (Palantiri + GAUNTLET)
1. **Capture on every run:** On every finished, interrupted, or blocked run, the Execution Agent records what worked vs. what bypassed `anra_v5.palantiri` in `PALANTIRI_FEEDBACK` (or a single-line "no platform gaps" note) and routes evaluator/scorer findings to `GAUNTLET_FEEDBACK`. Verify indexing with `index_platform_feedback`.
2. **Surface before building:** Every next agent starts with `python -m anra_v5.palantiri brief --focus core <module>`, which automatically surfaces indexed `PALANTIRI_FEEDBACK` gaps and tested workarounds before code generation.
3. **Triage & harden upstream:** After verifying custody (`FINAL_STATUS.json`, `pending_confirm_jobs == []`), the Orchestrator/maintainer distinguishes engineering bugs from scientific falsifications, reproduces any platform gap on a minimal fixture, adds a failing test, fixes it in `anra_v5/planthir/`, and verifies on a second compatible task without mutating historical runs or `gauntlet/`.

---

## 5. MANDATORY PALANTIRI BUILDER CONTRACT & Gotchas

### Runtime & Confirmation Checks
- Check `python -m anra_v5.palantiri doctor`, `shield`, `scientific-shield` (`PLANTHIR_LEVEL = 8`), and `python -m gauntlet selfcheck`. Verify `pending_confirm_jobs == []` and execute real evidence through `ScientificObligationLedger` and `GauntletBridge`.
- Check `verify_full_mode_dispatch` before `run_registered_plan` or `run_adaptive_waves`, and compare submitted custom `job.worker_id` values against registered specs.
- Use `admit_slice` / `plan_remaining_updates_wave` for bounded resumable slices, `reconcile_verified_resume` + `verify_recovery_next_step_parity` for crash continuation, and `verify_session_archive` against `archive_sha256` after `export_session_archives`.
- At `u0000`, smoke-test every architecture on target hardware; whenever `supports_fp16` is enabled, run `validate_fp16_autocast_forward_backward` via `u0000_fp16_autocast_fn` and cast `bmm`/`matmul`/`einsum` attention scores to `.float()` outside FP16 autocast before `-1e9` masking (`c10::Half` max `65504` overflows otherwise).

### Gotchas & Exact Core Contracts
- **Model init & shared backbones:** Use `v5_model.core.initialize` with explicit `vocabulary` and check `optimizer_spec_sha256`; compare shared parameter overhead using `verify_shared_backbone_and_head_overhead`.
- **Environments, leaks & tokens:** Use `StaticPromptKernel` and reset stateful policies with `policy.reset_episode()`. Validate `SubgoalProbeSpec` inputs to reject `forbidden_metadata_key` truth leaks. Frame `TokenSample` answers using `UTF8.special(SpecialToken.ANSWER)`.
- **Safe byte decoding & JSON:** Use `UTF8.decode` only on guaranteed valid inputs; for unconstrained neural predictions use `decode_generated_bytes` or `UTF8.decode_lossy`. Always write JSON telemetry and `CRASH_RECEIPT.json` via `dump_json_safe` / `write_json_safe`.
- **Multi-GPU & X1 helpers:** Map `job.worker_id` cleanly to `CUDA_VISIBLE_DEVICES`. Use `build_x1_spec`, capture `train_loop` metrics inside `post_step_hook` with `.detach().cpu()`, and investigate `DEGENERATE_ZERO_VARIANCE` before reporting uncertainty.
- **Checkpoints & notebooks:** Do not call `trainer.save()` twice on the same update (triggers `"cannot publish faulted or repeated update"`); save custom mechanism state via `StateProviderRegistry` / `save_exact_checkpoint_with_providers`. Pin notebook commits via `build_pinned_kaggle_notebook(..., owner_authorized=True)` only when owner-authorized, read source bundles via `git archive --format=zip` + Python `zipfile`, and keep local unit tests fast using `in_process_runner` rather than blind `pytest -n auto` everywhere.

### Fast Test Budget & Anti-Slowdown Rules
Prefer targeted, fast unit fixtures (`in_process_runner`, fresh-subprocess recovery probes, `smoke`/`canary` GAUNTLET profiles) over slow heavy sweeps during local iteration. Do not treat historical 2,500–3,200 source-line counts as a quality target; keep scientific design, clean verification, and honest receipts paramount.

---

## 6. Cross-Branch Sync (When Another Branch Lacks Level-8 Palantiri)

- **Bash:** `git fetch origin <src> && git checkout origin/<src> -- anra_v5/planthir anra_v5/palantiri anra_v5/planter agent.md orchestrator_agent.md execution_agent.md research/planthir && python -m anra_v5.palantiri doctor`
- **PowerShell:** `git fetch origin <src>; git checkout origin/<src> -- anra_v5/planthir anra_v5/palantiri anra_v5/planter agent.md orchestrator_agent.md execution_agent.md research/planthir; python -m anra_v5.palantiri doctor`
