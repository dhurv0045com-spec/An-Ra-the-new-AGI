# PALANTIRI_GAPS_AND_OVERRIDES

Kept Palantiri's notebook generator, session identity, worker scheduler, checkpoint checks and archive verification. The following behavior belongs in reusable infrastructure.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: scheduler
gap_or_bug: Lane totals can match even if one ID is duplicated and another dropped.
local_workaround: Compare the final worker argument multiset to the pending IDs and pin V94_VOLUME on both workers.
suggested_upstream_fix: Verify the dispatch multiset after formatting worker commands, including a one-job resume.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: recovery
gap_or_bug: An S50 training state with moments can exceed the 512 MiB archive member limit.
local_workaround: Chunk state into ordered 256 MiB members and reassemble under checkpoint verification.
suggested_upstream_fix: Support authenticated chunk manifests and test missing, reordered and truncated members without lifting the safety limit.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: analysis
gap_or_bug: Comparing endpoints alone confounds treatment with extra updates.
local_workaround: Join scale and geometry only at common horizons by seed. Return no mean until all three pairs exist.
suggested_upstream_fix: Require the pairing key, measurement horizon and resource counters in comparison templates.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: interventions
gap_or_bug: A sham pathway can accidentally preserve information if a suffix replay bypasses its reset.
local_workaround: Exercise the same transition in replay and require self transport to reproduce the uninterrupted prediction.
suggested_upstream_fix: Make identity, destructive control and changed-target tests reusable for state interventions.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: notebook
gap_or_bug: Multiple volumes need isolated output roots and independent resume discovery.
local_workaround: Use an immutable checkout under temporary storage, a distinct volume ID and strict FULL selection per volume.
suggested_upstream_fix: Add first-class volume identifiers, explicit parent inputs, saved-output crash receipts and an owner-disabled cold-test mode.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: cold replay
gap_or_bug: Python 3.11 rejected CORE on 13 last-decimal regret differences. Python 3.12 reproduced all four reports exactly.
local_workaround: Use the Python 3.12 review command in the four-volume report.
suggested_upstream_fix: Record interpreter versions and use numerically stable sums across every scorer. Test exact replay on both interpreters before release.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: memory measurement
gap_or_bug: The final two key-matched events alone solve 1152/1152 memory probes.
local_workaround: Restrict the claim to local conditional edits.
suggested_upstream_fix: Require a truncated-history baseline and paired worlds with identical recent edits and different answers.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: partial delivery
gap_or_bug: Both BILLION jobs paused with 60,335 updates and five scored probes, yet the analysis summary had zero scores and no progress curves.
local_workaround: Extract and replay probe observations from verified FULL checkpoints using tools/v94_billion.py.
suggested_upstream_fix: Save per-job update, remaining work, measured seconds per update, exposure, checkpoint runtime and probe counts in ANALYSIS on every pause. Keep partial scores distinct from endpoints. Require explicit resume selection after a pause to avoid a silent new run.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: resume launch budget
gap_or_bug: Preflight passed and both states restored before campaign.main rejected the session budget. The log omitted the effective value.
local_workaround: Set and print the required 600 minutes at the campaign call. Refuse cursors older than the latest owner log.
suggested_upstream_fix: Validate the effective launch budget in preflight. Test nondefault inherited budgets through campaign dispatch and preserve a resume floor per saved session.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: remaining quota
gap_or_bug: The fixed training launch budget does not accommodate a shorter remaining GPU allowance.
local_workaround: Cap the dispatch deadline independently of the protocol using SESSION_MINUTES, including setup and 25 minutes for saving.
suggested_upstream_fix: Support shorter per-session deadlines without changing scientific exposure or resume identity. Verify both worker commands.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: checkpoint selection
gap_or_bug: AdamW solved 379 traces at 75% and 370 at the end. The archive contains only final weights.
local_workaround: Replayed both sets of predictions. Kept the registered final endpoint.
suggested_upstream_fix: Retain one validation-selected checkpoint alongside final weights and keep a separate untouched test split.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: evidence coverage
gap_or_bug: Fixed-width scores obscured failure at eight steps. The GPU time series and Gauntlet coverage were absent from final bundles.
local_workaround: Added paired prefix interventions and post-hoc live CPU checks. GPU utilization remains unknown.
suggested_upstream_fix: Bundle per-session device telemetry and a coverage record. Offer length controls and a live adapter when appropriate. Test batch parity without cross-call memoization.

PALANTIRI_FEEDBACK
experiment_id: V9.4
component: paired ablation panels
gap_or_bug: Decision accuracy stayed flat despite every Muon choice changing under bypass.
local_workaround: Paired Gauntlet A03 with exact native traces and a norm control.
suggested_upstream_fix: Retain per-case flips and native control results alongside the generic panel.
