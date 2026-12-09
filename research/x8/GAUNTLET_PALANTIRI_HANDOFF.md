# X8 Gauntlet → Palantiri handoff

Gauntlet scores and recommends. Palantiri’s X8 launcher verifies the input receipts,
gates dispatch, and records the exact verdict on the resulting job and checkpoint.
The feedback policy requires all 21 H-FACT and 9 H-INT evidence jobs. A missing
receipt, old scoring contract, or wrong executed configuration defers feedback.
`GAUNTLET_HANDOFF.json` binds the sorted evidence receipts and checkpoint hashes
to the verdict. Resume accepts a corrective receipt only if both that decision
and the resolved training spec match. An incompatible receipt is preserved, not
treated as a completion or silently overwritten. If the selected job duplicates
an existing registered configuration at the same seed, it is deferred rather
than represented as a new corrective fit.

The scorer compares enabled and ablated runs on the same examples, uses exact
output equality, and gives every arm the same answer-only dev and transfer prompts
and decode budget. Training inputs and objectives are unchanged in this patch.
The known original train/dev/confirm overlap is not repaired by this scoring
change. An unlocked holdout without predictions is labeled pending scoring;
it does not substantiate a confirmation claim.

## Replay X8 weights without training

Use an **extracted** checkpoint volume, not a mounted ZIP alone. Point
`--input` at the directory containing the original job receipts and checkpoints
and `--output` at a separate audit directory.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.x8.launch \
  --feedback-audit --input /path/to/extracted-x8 --output /path/to/x8-audit
```

The replay checks checkpoint file hashes, embedded job metadata, and strict
state-dict loading. It also saves per-case text, expected answers, and decoder
termination details. The resulting `GAUNTLET_FROZEN_REPLAY.json` is a read-only
audit of the 30 H-FACT and H-INT decision inputs from both partitions; it does not authorize additional fits or
overwrite the original receipts. It does not run confirmation or repair prior
training contamination. Keep the existing 69 checkpoint artifacts separate and
do not run the full campaign merely to get corrected scores.
