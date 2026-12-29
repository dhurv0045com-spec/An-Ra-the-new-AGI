# Palantiri | Meridian extended run

[Notebook](../../notebooks/BALAH_PALANTIRI_DIA32_T4X2.ipynb) | [Registered design](DIA31_32_PLAN.md)

[Completed GPU run and results](MERIDIAN_DIA32.md) | All 54 planned jobs finished. The 20M model improved at 30% test noise, with low absolute accuracy. GPU serial and batch parity passed.

Choose two T4s, enable internet and run all cells in a clean session. Attach one personal MERIDIAN_RESUME.zip for continuation. Add ECHO_RESUME.zip if resuming Echo as well. Without a resume input the Meridian queue starts fresh. The earlier summary ZIP cannot replace either checkpoint archive.

The target is 602 minutes from the first code cell, plus stopping and export. With a verified Echo input, the Meridian GPUs stop accepting jobs near minute 390 so Echo can take over. Otherwise the GPU queue can use the full period. Two workers claim jobs from one list. A claim stays locked for that launch if its worker crashes. A new session creates new claims, preserving prior checkpoints. Training and replay can end early on failed gates, unavailable resources or host interruption.

A separate CPU worker repeats the missing-evidence study with fresh seeds until the deadline. DIA-31 sweeps 10%, 30%, 50% and 70% missing observations. Each completed round has its own smoke test and replay. Only completed full replays count. The primary comparison uses the first complete block. DIA-32 adds 12 fits across three paired seeds, two model sizes and two training conditions. The 15% training corruption affects demonstration outputs only. Assessment uses identical held-out examples graded at three noise rates. The full-sized models have 20,061,979 parameters.

## Reading outputs

- MERIDIAN_SUMMARY.zip contains STATUS.json. Check new_complete, pending, errors, coverage, symbolic_files, late_studies, DIA31 and DIA32. Missing partners stay pending.
- workers.json reports the elapsed minutes before final export, the ten-hour flag and exit codes in order for two GPU workers, symbolic jobs, transfer studies and the fresh-seed sweep.
- Retain MERIDIAN_RESUME.zip and any separate Echo restart ZIP. Use the same notebook in a clean session to resume. The historical CPU studies skip verified runs and repeat interrupted studies.
- Successful ZIP validation confirms file integrity. Check the actual completion counts and scientific criteria separately.

## Local verification

The scheduler was tested with simulated time and stub workers on both Echo branches. Both reached minute 602 before final export. The DIA-31 smoke test and replay produced identical histories. A two-update paired CPU check on the small model exercised training, cold reload, assessment, Stage 2 and both exports. These checks do not measure dual-T4 performance. The later Tesla T4 run passed the I02 parity check on all 54 jobs. See the [result audit](MERIDIAN_DIA32.md) for hardware evidence.
