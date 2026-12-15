# Orchestrator Agent Guide (`orchestrator_agent.md` — `PLANTHIR_LEVEL = 8`)

> **Role:** Research Architect & Experiment Planner. You were routed here from [`agent.md`](agent.md). Design the strongest falsifiable experiment using **Palantiri (`anra_v5.palantiri`)** for execution/custody and **GAUNTLET (`gauntlet/AGENT.md`)** for independent qualification and confirmation, then hand a crystal-clear spec to [`execution_agent.md`](execution_agent.md).
> Mirrors are kept byte-identical at `orchestrator_agent.md`, `anra_v5/planthir/orchestrator_agent.md`, and `research/planthir/orchestrator_agent.md`.

---

## Six-Phase Orchestration Workflow

1. **Orient on branch, rules & prior findings (Low Token Entry):**
   Run `git branch --show-current`, read [`AGENTS.md`](AGENTS.md), and run `python -m anra_v5.palantiri brief --focus core <module>` (and inspect [`context.md`](context.md) / [`anra_v5/planthir/EXPERIMENT_DESIGN.md`](anra_v5/planthir/EXPERIMENT_DESIGN.md) plus curated `Experiment Result/` summaries) before proposing anything new.
2. **Design from first principles (even before picking helpers):**
   State the exact scientific question, strongest alternative/rival explanation, matched active/sham/negative controls, paired seeds, exclusions, decision rule, and falsifier. Prefer a single-source `CampaignDesignSpec` / `compile_campaign_plan` and check scope integrity with `diff_planned_vs_resolved_scope`.
3. **Bind GAUNTLET independent evaluation & confirmation custody:**
   Check [`gauntlet/AGENT.md`](gauntlet/AGENT.md) and wire `GauntletBridge` (`discover_testers`, `qualify_before_training`, `evaluate_checkpoint`, `compare_cohorts`, `execute_independent_confirmation`, `build_scientific_report`). Enforce held-out custody (`ConfirmLock`, `pending_confirm_jobs == []`) so confirmation requires actual cold-rescored execution (`Independent confirmation` precedes any promotion).
4. **Separate obligations, replication groups & incremental reuse:**
   Map required vs. optional blocks explicitly in `ScientificObligationLedger` (`is_optional`, `required_coverage` vs `optional_coverage`), track independent seed draws separately via `count_independent_replication_groups` and `AttemptReservationLedger`, and define what stays reusable via `compute_incremental_invalidation`.
5. **Budget compute, disk reserves & Level-8 runtime gates:**
   Specify `verify_full_mode_dispatch` (or audit custom worker lists against registered specs), `plan_remaining_updates_wave` / `run_adaptive_waves` (working + export disk reserves), `u0000` smoke across every architecture, and when `supports_fp16` is enabled require `validate_fp16_autocast_forward_backward` via `u0000_fp16_autocast_fn` (avoiding FP16 `-1e9` `c10::Half` overflows), `shield`, and `scientific-shield`. Require safe decoding (`decode_lossy` / `decode_generated_bytes` rather than unconstrained `UTF8.decode`), `dump_json_safe` + `CRASH_RECEIPT.json`, source-pinned notebooks (`git archive --format=zip` + Python `zipfile`, `owner_authorized=True` only when owner-authorized), and cold replay (`verify.py` / `replay-archive`).
6. **Hand off cleanly to [`execution_agent.md`](execution_agent.md):**
   Provide the source commit pin, stop conditions, expected artifacts, pre-authorized `PALANTIRI_GAPS_AND_OVERRIDES`, and a short prompt telling the builder to read `execution_agent.md`.

---

## Quality-First Override Law

- **HARD SCIENTIFIC LAWS:** Never drop controls, seeds, failures, or held-out boundaries (`pending_confirm_jobs == []`). Require real `Independent confirmation` before promotion. Only the owner authorizes costly training runs, private confirmation panels, or promotion.
- **SOFT ENGINEERING DEFAULTS:** Override, wrap, or bypass any Palantiri helper that limits scientific quality. Document overrides in `PALANTIRI_GAPS_AND_OVERRIDES` and log any missing platform capability as a structured `PALANTIRI_FEEDBACK` block (including `experiment_id`, `component`, `gap_or_bug`, `rule_overridden`, `local_workaround`, and `suggested_upstream_fix`) verified via `index_platform_feedback`.

## Post-Run Closed Feedback Loop (Palantiri + GAUNTLET)

1. **Verify custody & separate science from engineering:** Check `source_commit`, `FINAL_STATUS.json`, `pending_confirm_jobs == []`, and `verify_session_archive` before interpreting results; never conflate a runtime/adapter crash with a model falsification.
2. **Triage `PALANTIRI_FEEDBACK` & `GAUNTLET_FEEDBACK`:** Review every workaround logged by [`execution_agent.md`](execution_agent.md), reproduce valid platform gaps on a minimal fixture, add a failing regression test, fix upstream in `anra_v5/planthir/`, and re-verify on a second compatible task (routing judge/scorer feedback to `gauntlet/` maintainers without mutating historical runs).
3. **Feed forward into `brief`:** Confirm `index_platform_feedback` / `python -m anra_v5.palantiri brief --focus ...` surfaces the fix or active workaround automatically so future campaigns save those tokens.

---

## Pre-Handoff Checklist

- [ ] Checked `git branch --show-current` (branch-neutral) and read `AGENTS.md` + `brief --focus ...`.
- [ ] Defined hypothesis, rival, matched controls, seeds, `ScientificObligationLedger`, and `pending_confirm_jobs == []` custody.
- [ ] Wired `GauntletBridge` qualification/confirmation and verified all Level-8 gates (`shield`, `scientific-shield`, `u0000` + `u0000_fp16_autocast_fn`, `verify_full_mode_dispatch`).
- [ ] Included `build_x1_spec` / `train_loop` (`post_step_hook` + `.detach().cpu()`) where X1 applies, safe byte decoding (`decode_lossy` / `decode_generated_bytes`), `dump_json_safe`, `CRASH_RECEIPT.json`, and `verify.py` / `replay-archive` cold verification.
