# DIA-30 | Learning a changed cycle length

[Registered plan](DIA30_PLAN.md) | [Metrics](../../Experiment%20Result/BALAH/DIA30.json) | [Kaggle notebook](../../notebooks/BALAH_PALANTIRI_DIA30_T4X2.ipynb)

DIA-29 allowed a clock to invert, while keeping its run length fixed. The new learner reallocates 5% of probability each step to a fresh cycle with unknown length and initial state. It also retains the 2% inversion chance. We tested a switch at task 33, with and without missing demonstrations. The simulator concealed all purchased labels for 1,241 of 4,096 tasks in the missing condition. We retained old pairs, set the likelihood to neutral and scored all queries.

| Three demonstrations where available | Reset | DIA-29 | DIA-30 | Gain over DIA-29 in percentage points, paired 95% interval |
|---|---:|---:|---:|---:|
| After change, 16,384 queries | 7,463 | 7,286 | 7,593 | +1.874 [1.227, 2.551] |
| After change with gaps, 16,384 queries | 6,626 | 6,474 | 6,689 | +1.312 [0.702, 1.935] |
| Intact cycles, 32,768 queries | 14,806 | 15,411 | 15,327 | -0.256 [-0.394, -0.125] |

DIA-30 passed the registered screen. Its 84-answer cost on intact cycles stayed inside the half-point limit. The new seeds also reproduced DIA-27 and DIA-29. DIA-26's advantage over timing on the four nonperiodic panels had an interval crossing zero. DIA-28 again missed its joint criterion.

Both smoke and full histories replayed exactly on CPU. This is exploratory evidence from 64 synthetic lifetimes with frozen Unified B seed 307, independent of the unfinished GPU training. GAUNTLET recorded nine Stage 0 passes, four Stage 1 passes and two Stage 2 passes. Two Stage 2 checks were unavailable. The source ID in the metrics belongs to the local offline reconstruction of the pinned source and embedded modules. A replay uses identical seeds and does not establish independent confirmation.

## Notebook and recovery

Use Kaggle with internet and two T4s. Attach the original personal MERIDIAN_RESUME.zip and optionally ECHO_RESUME.zip. The summary alone has no optimizer state. The previous configuration, runtime, device and version must match. Prior completed receipts keep their original tags. Migrated interrupted checkpoints record their source tag and update position. Preserve both archives for follow-up sessions.

Palantiri compiles the CPU campaigns and records per-study plans. Check Meridian/late/status.json and each verified.json for replay status. The notebook retries unfinished CPU studies from the beginning and skips verified ones. Historical repeats are reproducibility checks. The 42 GPU jobs keep their existing queue, checks and handoff format. The ten-hour target includes startup and export. Completion depends on throughput.

## PALANTIRI_FEEDBACK

Serial and batched numeric probes failed exact parity on both large GPU arms in the original run. The numeric adapter now pads independent rows to a fixed batch shape. It retains the real serial versus batched model check and uses the unmodified GAUNTLET integrity checks before training and after evaluation. CPU parity passed on the large architectures. CUDA verification remains pending.
