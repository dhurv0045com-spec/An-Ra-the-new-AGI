# V9.5 feedback from integration

```
PALANTIRI_FEEDBACK
experiment_id: V9.5
component: archives
gap_or_bug: A 50M FP32 AdamW state can exceed the 512 MiB safe member ceiling even when final weights fit.
local_workaround: Split only oversized active states into 256 MiB parts and verify reassembled checkpoint manifests before recovery. See experiments/v95/delivery.py.
suggested_upstream_fix: Add a streamed multipart checkpoint member type and interrupted reassembly test. Keep the per-member ceiling.

PALANTIRI_FEEDBACK
experiment_id: V9.5
component: notebook
gap_or_bug: A smoke run cannot establish peak memory and throughput for a real architecture. A reduced registry can make a pilot look complete.
local_workaround: Select the first two jobs while preserving the entire registry and PARTIAL delivery. Reuse both receipts.
suggested_upstream_fix: Support a pilot queue filter and an estimate by job family from lane timings.

GAUNTLET_FEEDBACK
experiment_id: V9.5
component: v4 structured input support
gap_or_bug: A register executor has no text interface. Tiny structured smoke ran two applicable Stage 1 checks and left twelve unavailable. A byte choice readout also misses the native pointer path.
local_workaround: Keep unavailable checks explicit. Supply aligned final-vector outcomes for program Stage 2 and replay all native traces separately.
suggested_upstream_fix: Accept typed state trajectories with private verifier callbacks. Require identical information contracts for leaderboard comparisons.
```

## Requests for donor maintainers

- **Elendril X4 and X9** — The same OpBank can run with its pointer muted under the donor objective. Preserve generated token IDs before X4 cleanup and publish collision counts for each legacy length panel. Run the donor tests with `python -m pytest tests/test_v95_donors.py`.
- **Hitchhiker** — Y10 motivates the final-vector endpoint. Publish the same worlds with addresses hidden and retain joint trace accuracy. This would separate the register advantage from supplied routing.
- **HexCore** — Triplet runs with both optimizers. Provide device-specific matched-time convergence traces for the same batches before interpreting update-matched differences. The CPU optimizer prototype alone cannot settle this.
- **Palantiri and Gauntlet** — Reproduce with `python -m pytest tests/test_v95_execution.py tests/test_v95_delivery.py tests/test_v95_judge.py`. No benchmark rules were changed.
