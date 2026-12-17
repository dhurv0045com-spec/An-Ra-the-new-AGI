# V9.3 | Palantiri feedback

Codex · 2026-12-15 · CPU validation. T4 execution pending.

## PALANTIRI_GAPS_AND_OVERRIDES

Keep the archive ceiling, two worker lanes, obligation ledger, source pin and Gauntlet decision replay. The study owns its training loop, matched streams and endpoints.

PALANTIRI_FEEDBACK
experiment_id: V9.3
component: archive recovery
gap_or_bug: A roughly 50M parameter FP32 model plus two Adam moments needs about 597 MB before metadata. A single exact resume file can exceed the 512 MiB extraction ceiling even when final weights fit.
local_workaround: Split active slots at 256 MiB. Verify member order and the reconstructed checkpoint digest before accepting the cursor. Exercise this path with a reduced part size and resume the next update.
suggested_upstream_fix: Accept a logical file with an ordered part manifest, total byte bound and whole file digest. Test interruption, missing parts, swaps and disk exhaustion. Keep the per-member guard.

PALANTIRI_FEEDBACK
experiment_id: V9.3
component: parent imports
gap_or_bug: A multi-GB archive may supply just one frozen teacher or a subset of inference weights. A successful extraction alone cannot establish lineage.
local_workaround: Pin 15 SHA-256 digests and check the V9.2 job and source before using any state. Support intact archives and an expanded weights directory. Keep parents distinct from resume slots.
suggested_upstream_fix: Offer a select-by-job packer and loader. Record parent role, digest and protocol. Reject ambiguous inputs and expose the required members in disabled preflight.

PALANTIRI_FEEDBACK
experiment_id: V9.3
component: scientific controls
gap_or_bug: Matching job counts and updates did not catch an early direct control that omitted the fourth training word. A fitted composition can also look like successful transfer when averaged with novel words.
local_workaround: Compare the actual curricula to V9.2, exclude B training words from novel panels and report practiced accuracy separately. Check all paired seeds before aggregation.
suggested_upstream_fix: Add optional experiment callbacks for intervention invariants. Print the intended difference and the first mismatch in prompts, support, supervision or inherited state. Leave the scientific decision with the experiment author.
