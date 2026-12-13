# Y8B release and evidence

**2026-12-13** · [Completed 465-job GPU run and scientific conclusions](owner-run/RESULTS.md) · [Verified metrics](owner-run/verified.json)

## Earlier intake and frozen evaluations

The immutable Y8, Y7 and Y4 archives passed their pinned SHA-256 checks. Of the historical 63 pending jobs, 57 name the available Y7 donor, three name the available Y4 archive and three name the missing optional Y6 archive. A present file establishes input availability. Historical stage gates and learned outcomes still require execution. See [intake evidence](INTAKE.json).

Frozen Y8 retrieval retained the correct binding at 32 slots on 384/384 cases across seeds 7, 19 and 41. Overwriting an existing value and erasing an irrelevant key also scored 384/384. Appending a conflicting duplicate and requesting the newest value scored 221/384. Erasing the queried key scored 0/384 because the archived readout always predicts an entity. Equal performance on 4-slot and 32-slot clean reads would not establish update ordering, absence detection or learned erasure. The tests directly edit the public key/value bank. See [frozen memory measurements](FROZEN_MEMORY.json).

## How to run

Use [the new Y8B notebook](../../notebooks/AVENDI_V8_Y8B_T4X2.ipynb) with Internet enabled and two T4 GPUs. Attach AVENDI_Y8_FULL.zip and AVENDI_Y7_Y4_Y5_FULL.zip. Keep each shard ending in FULL.zip and attach all earlier Y8B shards for each new allocation. Each verified finished job can then be skipped. A partially finished scaling worker can recover its last atomic update. Some other workers restart an unfinished job.

Use [the separate historical continuation notebook](../../notebooks/AVENDI_Y8_HISTORICAL_CONTINUATION.ipynb) for the original 63 pending IDs. It requires the same two archives. Add Y4 or Y6 FULL to make the corresponding historical comparisons available. Preserve each allocation's output before continuing.

## Verification and boundaries

The Y8B registry contains 588 development jobs, including matched-width scaling controls, a 54-job fixed-function width probe, reader and program workers, developmental selection, and a typed-graph capacity surface. Obtain the exact configuration with `python -m experiments.avendi_y8b.campaign --inventory`. Historical continuation and locked evaluation have separate accounting.

The CPU checks covered a real optimizer update, verified archive export and restore, independent family rescoring, checkpoint tamper rejection, missing siblings, failed-lane recovery, numerical gradients and notebook syntax. The archived small categorical donor expanded to width 3,091 and completed one CPU engineering update. The Palantiri cartridge replay verified its reader baseline. A mocked dual-device test exercised partial completion and resume.

Full GPU training, measured dual-T4 time and memory, stopped-session salvage on real Kaggle hardware, and new locked confirmation results remain outstanding. The supplied-depth structured benchmark measures execution with a public step budget. The integrated reader run derives a budget from the parsed graph. Autonomous stopping, the historical unified cohort, retention and added capacity each require their own receipts. A successful notebook launch alone qualifies none of these.

See the [scientific design and root-cause register](../../research/avendi/Y8B_EXECUTION_CONTRACT.md) and [owner mandate](../../research/avendi/AVENDI_V8_Y8B.md).
