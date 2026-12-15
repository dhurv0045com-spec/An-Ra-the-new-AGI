# V9.2 | Feedback for Palantiri

Codex · 2026-12-14 · Elendril source 0eac8a11 · CPU qualification only

Keep the independent workers, scientific obligation ledger, Gauntlet replay and archive verifier. They were useful together. The most valuable next change is a way to verify a custom experiment through its actual launch path without rewriting its science.

## 1. Check dispatch before spending GPU time

PALANTIRI_FEEDBACK
experiment_id: V9.2
component: dispatch
gap_or_bug: Doctor returned GREEN_SIGNAL with zero CUDA devices. This is valid for installation health. It does not establish that a custom scheduler will issue every registered job exactly once.
rule_overridden: V9.2 uses IndependentWorkerScheduler directly instead of the standard full-mode runner.
local_workaround: tests/test_v92.py test_dispatch_all_registered intercepts actual worker specifications and checks 102 unique IDs and both logical GPU assignments.
suggested_upstream_fix: Accept a callback that emits worker specs. Compare the flattened IDs with registry minus verified completions. Return missing, duplicate, foreign and already completed IDs separately. Show hardware qualification as pending until actual GPU canaries pass.

Acceptance test — remove one job, duplicate another and preserve the total count. Reject the plan and name both IDs. Repeat after restoring a partial archive.

## 2. Make recovery a reusable test

PALANTIRI_FEEDBACK
experiment_id: V9.2
component: checkpoint recovery
gap_or_bug: A readable checkpoint alone cannot demonstrate that the next optimizer update consumes the same data and produces the same state.
rule_overridden: Custom worker parity checks supplement the checkpoint manifest.
local_workaround: worker.canary compares model state after two uninterrupted updates with a one-update save, restore and second update. test_fallback_generation corrupts the newest slot and then both slots. test_archive_resume_and_replay exercises FULL restore.
suggested_upstream_fix: Supply one optional parity test accepting build, step, save and restore callbacks. Compare input IDs, optimizer tensors, RNG cursor and model state. Report the first difference.

Acceptance test — shift only the restored microbatch cursor. Detect the mismatch even when model weights and checkpoint hashes are valid. Repeat with AdamW and Muon.

## 3. Make feedback discoverable

PALANTIRI_FEEDBACK
experiment_id: V9.2
component: briefing
gap_or_bug: The original V9.2 README contained a bold inline feedback label. The parser requires the exact standalone marker, so the next agent could miss the workaround.
rule_overridden: None. This was an authoring error in the V9.2 handoff.
local_workaround: Write structured entries in research/v92/PALANTIRI_FEEDBACK.md and verify discovery through index_platform_feedback.
suggested_upstream_fix: Add a feedback writer and a postflight warning when a handoff mentions feedback but produces zero indexed records. Print the file and parsed count. Never block a scientifically valid run over formatting.

Acceptance test — the old inline note should generate a warning. These three entries should be discoverable by experiment ID. Leave verified_fix_version empty until a native fix passes on a second campaign.

## Evidence limits

53 targeted CPU tests passed. Kaggle timing, CUDA parity and uninterrupted cloud delivery remain unmeasured. Token savings are unknown. Benchmark two agents on the same frozen specification and count discovery, implementation, retries, review and handoff. Compare cost only after the same scope and evidence checks pass.

## Owner run · 15 December 2026

PALANTIRI_FEEDBACK
experiment_id: V9.2
component: cross-runtime replay
gap_or_bug: Python 3.11 rejected a saved memory mean one rounding step away from sequential addition. Observation costs also depend on summation order.
local_workaround: Recompute both exact reductions for these fields. Keep all original hashes and per-case checks. The FULL archive passed replay.
suggested_upstream_fix: Record Python version and reduction method. Use integer counts and fee units until final division. Test replay across Python versions and reject edited costs.

The owner run recorded 68 successful recovery probes on two T4s. No fresh VM restore was demonstrated.
