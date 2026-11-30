# AN-RA V8-Y7 readiness — repair revision

The historical Avendi file names are retained. Production authorization defaults to FALSE.

## Evidence already observed

- GitHub CPU qualification on `130ae6f9`: passed.
- GitHub CPU qualification on `4c254eb9`: **22 tests passed**, compilation and registered preflight passed.
- [CPU check](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/actions/runs/46295886361/job/141449642177).

## Changes after the initial audit

Corrected graph counterfactuals, matched depth/condition marginals, independent transition training and stopping, public terminal certificates, actual post-query scoring, batch-local memory edits, disjoint demonstrations, task-routed adapters, real replay and a subsequent compatible adaptation episode. Named SHA-verified historical checkpoints, strict restoration, dependency-aware two-device subprocess scheduling, genuine gated public two-turn integration and raw family-score replay. The 87 registered jobs remain; the redundant supplied-depth training arm and the frozen integration arm are now evaluation-only.

## Required qualification before FULL

1. Latest pinned revision must pass the targeted CPU workflow, including all one-seed arms and in-place continuation.
2. Run the pinned notebook with OWNER_AUTHORIZED=False on Kaggle 2xT4. It runs the registered preflight and the two-device engineering smoke; failure prevents launch.
3. Mount all three original registered FULL ZIPs (Y4, Y5, Y6). Donor-preflight checks archive SHA-256 and fails closed when any are missing or changed.
4. Only after successful preflight and owner approval, change OWNER_AUTHORIZED=True and rerun the notebook. FULL will use independent development gates and preserve excluded jobs with explicit reasons.

## Limits

No owner T4 execution or original donor archives were available during this repair. CPU tests are engineering evidence, not proof that scientific hypotheses hold. Frozen historical replay on new graphs is not original-fixture numerical parity. The integrated comparison shares a public protocol but uses differing training supervision and compute; superiority under matched compute is not established. Explicit task-tag routing is not autonomous task identification. The finite three-state information policy transfers as a query veto, not a proof of graph-optimal decision making. Raw family scores are reconstructed; full independent qualification of all scientific contrasts remains incomplete. Runtime is capped for resumable sessions, not promised to finish within a fixed time. No GPU training was launched by the assistant.

## Owner preflight failure (2026-11-30)

The owner dual-T4 smoke produced 21/29 development receipts, five worker crashes and zero confirmation receipts. F-adapter, F-adapter_replay and three learned X2 arms hit the inherited strict AdamW constructor. The CPU lifecycle CI reproduced the same failure (job 141451231612). The repair opts Y7 partial-freeze runs into trainable-only optimizer ownership; all legacy callers retain strict defaults. Ownership receipts bind frozen parameter names; checkpoint model payloads remain complete. Regression tests check unchanged frozen weights and actual trainer save/resume. Full launch remains disabled until the revised lifecycle and CUDA smoke succeed. Do not reuse old preflight state with the new source identity.

## Owner relaunch revision (2026-11-30)

Use the newest pinned notebook. The two older Downloads copies point to different source commits. This revision isolates preflight state by source SHA, checks both visible GPUs before running the engineering smoke, and writes Y7_PREFLIGHT_FAILURE.json on a failed gate. It strictly loads and evaluates the registered historical checkpoint paths after archive hash verification. A session cutoff checkpoints unfinished training and lists it in PENDING_QUEUE.json. Worker crashes retain their logs and fail the run.

The Y4 and Y5 local archive hashes matched. The original Y6 FULL archive was unavailable in Downloads. Attach all three original ZIPs in Kaggle. Run once with OWNER_AUTHORIZED=False to qualify the two-device launch before starting FULL. Use a same-revision FULL archive for continuation.
