# Avendi V8-Y10 | Owner run, 17 December 2026

**All 152 fits and their evaluations finished. The primary hypothesis failed.** On register programs, supervising every intermediate state achieved 62.04% complete families. Supervising only the final register vector achieved 62.76%. Both were substantially ahead of answer-only training at 28.08%. For the next study, use the final vector as the reference and spend the extra supervision budget on the first step where execution goes wrong.

[Machine-readable results and verification](METRICS.json) include all 19 groups, eight seeds, per-depth counts, contrasts, intervals and decision flags. This report supersedes the earlier launch estimate for this run. It does not alter the source archive or grant promotion.

## Which experiment ran?

| Field | Recorded value |
|---|---|
| Owner archive | `AVENDI_V8_Y10_RUN_FULL.zip`, 168,474,964 bytes |
| Archive SHA-256 | `ef92cf193f805bb06c6414004c46eceb9ed73da0c61e0df2abb7ac0a5fa38491` |
| Source recorded by the run | `2072717ace2afe086c21c73aad28b657b3a55309` |
| Protocol SHA-256 | `325647a80ed8e35a1d33ef9b27270abe8f3723553660e4afd6df2fdb024d4b23` |
| Mode and seed order | Full, smoke false. 7, 19, 41, 59, 83, 101, 127, 149 |
| Session | 3,435.88 seconds, about 57m 16s. Zero failed, pending, blocked or unscored jobs |
| Work | 112 base fits × 1,024 updates + 16 recovery fits × 256 + 24 interface fits × 128 = 121,856 updates |
| Confirmation | Lock unlocked for 152 completed jobs. Confirmation executed. Ledger coverage 5/7. Promotion false |

**Version warning.** The earlier public build receipt and notebook at `fb62c975` describe 128 fits and 118,784 updates. The executed revision added three interface arms across eight seeds. This report-only publication does not replace the old notebook or publish the local implementation history. Use the source and protocol above to identify compatible evidence. The original public plan discussed interface transfer as future work. Treat block D as exploratory.

## How to read the measurements

An ordinary family contains a base case, a renaming, a legal reordering, an irrelevant edit, a decisive edit and a renamed decisive edit. The family passes only if all six answers are correct. A case score is the fraction of individual answers correct. A full trace requires every decoded state slot at every instruction to match the oracle for one case. The monolithic GRU has no comparable slot trace.

Each group has eight independently trained seeds. Each seed has 512 families per scored depth. Familiar depth 8 is separate. Confirmation pools depths 12 and 16, and long transfer pools 24 and 32. Each pooled score therefore covers 8,192 families or 49,152 cases per group. Development uses 128 families at each of depths 4, 8 and 12 per seed. Development is excluded from all decisions below. The same depth can occur in different splits.

## Decision record

| Decision | Outcome | Evidence against the registered requirement |
|---|---|---|
| A · Dense register supervision | Failed | Needed ≥75% confirmation and ≥15 points over both final-vector and sham, with multiplicity control. Dense reached 62.04% and trailed final-vector by 0.72 points. |
| A_SWAP · Causal state use | Unresolved | Same-value controls changed 3.66% of predictions, exceeding the 2% damage limit. Preservation and long transfer also missed their targets. |
| B · Graph replication | Failed superiority criterion | Dense and final-vector each reached 100%. No 15-point margin was possible against that reference. |
| ORDER · Staged batches | Failed | Dense gained 2.51 points on registers and 0.00 on graphs. Required ≥10 in each world. |
| C · Recovery policy | Failed | Corrective utility trailed the strongest registered comparator by 0.04155. Required a gain of 0.10. |
| D · Interface adaptation | Failed | Familiar retention was 100% relative to the donor. New-interface family accuracy was 0.23%, below both controls. |

The five false decisions and one unresolved decision are separate from the ledger's seventh item, SEALED. A failed superiority claim does not establish equivalence or show that both models failed the task.

## All arms and depth curves

All numbers are percentages. The five depth columns, Confirm and Long use complete families. The final column uses individual confirmation cases. Recovery rows show ordinary clean execution here. Their fault-policy scores appear below. The last three register groups use the unfamiliar interface.

| Group | 8 | 12 | 16 | 24 | 32 | Confirm | Long | Cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| graph-dense | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| graph-dense-shuffled | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| graph-endpoint | 69.75 | 70.75 | 65.11 | 62.67 | 62.65 | 67.93 | 62.66 | 72.26 |
| graph-final-vector | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| graph-final-vector-shuffled | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| graph-sham | 99.93 | 98.93 | 96.80 | 86.40 | 75.05 | 97.86 | 80.73 | 99.20 |
| register-bypass | 41.70 | 30.98 | 22.75 | 11.91 | 6.71 | 26.87 | 9.31 | 64.70 |
| register-clean | 85.96 | 71.34 | 58.98 | 35.86 | 19.95 | 65.16 | 27.91 | 83.56 |
| register-corrective | 85.01 | 70.04 | 55.15 | 30.30 | 16.24 | 62.60 | 23.27 | 82.60 |
| register-dense | 82.91 | 68.14 | 55.93 | 32.45 | 20.02 | 62.04 | 26.23 | 82.40 |
| register-dense-shuffled | 83.57 | 66.77 | 52.27 | 27.78 | 14.60 | 59.52 | 21.19 | 81.60 |
| register-endpoint | 42.33 | 31.98 | 24.17 | 12.35 | 7.15 | 28.08 | 9.75 | 64.85 |
| register-final-vector | 82.71 | 68.48 | 57.03 | 37.55 | 23.66 | 62.76 | 30.60 | 82.66 |
| register-final-vector-shuffled | 81.35 | 64.65 | 51.27 | 29.05 | 17.90 | 57.96 | 23.47 | 80.95 |
| register-gru | 1.27 | 1.34 | 1.12 | 1.22 | 1.10 | 1.23 | 1.16 | 52.01 |
| register-sham | 57.47 | 39.87 | 25.29 | 10.11 | 4.20 | 32.58 | 7.15 | 68.39 |
| register-transfer-adapt | 0.54 | 0.27 | 0.20 | 0.10 | 0.10 | 0.23 | 0.10 | 49.95 |
| register-transfer-random-core | 1.22 | 0.73 | 0.07 | 0.00 | 0.00 | 0.40 | 0.00 | 50.14 |
| register-transfer-scratch | 3.08 | 1.12 | 0.59 | 0.02 | 0.00 | 0.85 | 0.01 | 50.97 |

## What the contrasts establish

### 1. Register state labels help, but dense labels did not earn their extra cost

The endpoint arm learns the answer alone. Final-vector adds the terminal values of all registers. Dense supervises the trajectory. Sham deliberately misaligns auxiliary labels. The core arms matched on initialization, sorted batch-content digests and instruction counts within each seed and world. This check does not establish equal wall time.

The primary comparison uses paired seeds. Each seed has 1,024 confirmation families. The interval is the run's 4,000-draw hierarchical paired bootstrap, resampling seeds and family outcomes. The one-sided sign test compares seed differences with **+15 points**, not zero. Holm adjustment covers the two primary contrasts.

| Dense minus comparator | Mean difference | 95% interval | Seeds above +15 | Adjusted p |
|---|---:|---:|---:|---:|
| Final-vector | −0.72 pp | −5.07 to +4.32 pp | 0/8 | 1.0000 |
| Sham | +29.46 pp | +19.74 to +38.05 pp | 7/8 | 0.0703 |

The large descriptive advantage over sham missed the corrected 0.05 threshold. Dense beat final-vector on only two seeds. The familiar-depth difference was +0.20 points, within the allowed two-point regression. The final-vector advantage widened descriptively to 4.37 points on long transfer. The register result is stronger evidence for supervising state than for supervising it at every step. No direct annotation-cost savings were measured.

| Correct families out of 1,024 | 7 | 19 | 41 | 59 | 83 | 101 | 127 | 149 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense |589|644|635|671|699|613|646|585|
| Final-vector |653|665|648|534|708|571|664|698|
| Endpoint |323|278|276|267|283|297|267|309|
| Sham |297|174|266|267|283|563|428|391|

State fidelity tells a different story from final answers. Full confirmation traces were correct on 37.97% of dense cases, 38.81% of final-vector cases, 3.92% of sham cases and 0.08% of endpoint cases. Dense case accuracy was 82.40%. A correct answer frequently coexisted with an incorrect intermediate or irrelevant slot. Trace scores alone cannot tell which error mattered.

Staging raised dense confirmation by 2.51 points relative to shuffling the same batches. Its interval was −2.69 to +7.59 points. Final-vector gained 4.80 points. The schedule interaction was −2.28 points. This result does not directly replicate Y9 because the world and comparison changed.

### 2. Graph execution reached the ceiling

All four aligned dense and final-vector schedules were perfect across the five scored depths. Endpoint reached 67.93% confirmation. Sham reached 97.86% confirmation despite only 36.54% exact traces. At depth 32 sham fell to 75.05%. A short endpoint panel would hide much of that difference.

Graph models receive structured permutation tables and explicit entity tags. The implementation supplies candidate transitions, and the learner selects routes and writes memory. Registers instead require learned multi-slot updates. The worlds differ in available operations and difficulty. The 100% graph score cannot establish general reasoning or isolate the benefit of dense supervision.

### 3. What the state transplant actually showed

The experiment exchanged a learned slot at a cut between paired executions and checked both resulting answers against hybrid oracle labels. Confirmation includes 256 pairs per depth and seed, half of each type. Both directions must succeed.

| World | Answer should change | Answer should stay | Changed pairs with both originals correct |
|---|---:|---:|---:|
| Register | 1,680/2,048 (82.03%) | 1,927/2,048 (94.09%) | 1,669/1,674 (99.70%) |
| Graph | 2,048/2,048 | 2,048/2,048 | 2,048/2,048 |

The earlier 99.69% was the equal-weight mean across seed-depth panels. The pooled conditional fraction above excludes 374 changed pairs with at least one incorrect original. It cannot substitute for the unconditional 82.03%. The register self-swap changed 0%, the unused slot 0.20%, and a different history with the same symbolic value 3.66%. The last control exceeded the 2% ceiling. It suggests history dependence or mismatch between donors, without identifying the cause. Register preservation fell below 95% and long transfer reached 26.23% against 60% required. Graph swaps met these absolute checks.

### 4. The recovery target was unreachable on the recorded trajectories

Across 24,576 injected faults and 24,576 clean cases per arm, utility equals correct-answer credit minus 0.05 per restart. Higher is better. The oracle chooses the better recorded outcome on each fault after cost. It is a retrospective upper bound for those two actions.

| Training | Learned utility | Never | Always | Random | Oracle | Clean accuracy | False restart |
|---|---:|---:|---:|---:|---:|---:|---:|
| Corrective | 0.73369 | 0.68933 | 0.77524 | 0.73451 | 0.85203 | 78.35% | 3.48% |
| Clean replay | 0.69259 | 0.69259 | 0.78492 | 0.69259 | 0.85993 | 78.94% | 0.00% |

Corrective training met the clean regression and false-restart limits. The gain gate required 0.87524, exceeding the corrective model's oracle by 0.02321. Even perfect selection on these outcomes could gain at most 0.07679 over always restarting. The learned selector also trailed random and missed 2,044 beneficial corrections. In the next protocol, measure available headroom on public fixtures first and preregister a fraction of recoverable utility. Preserve the original failed decision.

### 5. Preserving an old interface did not teach a new one

Block D remapped opcodes and inverted the input bits. The adaptation arm trained a new interface against a frozen donor. Original-interface accuracy remained 62.04%, a retention ratio of 1.00. On the new interface, adaptation solved 19/8,192 confirmation families, versus 33 for a random frozen core and 70 for scratch. The respective case scores were 49.95%, 50.14% and 50.97%. This is a failure under 128 updates and answer-level supervision. It does not distinguish an alignment problem from insufficient training or an unusable core.

## Integrity, custody and reproducibility

1. The directory contained 1,387 archive entries with no duplicate names. All 1,385 supplied checksums matched. The internal index agreed with the checksum list. These are consistency checks against the supplied archive, not external authentication.
2. The registered, completed and cohort ID sets matched. Each of the 152 model payloads matched both its completion receipt and cohort digest. Every confirmation and transfer record pointed to that model. Checkpoint verification here means byte-level matching. This review did not load weights or rerun inference.
3. All 456 compressed prediction files matched the evidence and replay hashes. Recomputing equality of predictions and targets, then taking all six siblings per family, reproduced correct counts and family outcomes for 2,684,928 ordinary cases across development, confirmation and transfer. Hybrid swap counts were independently recomputed. Labels, gradient diagnostics, recovery policy outputs and statistical intervals came from the supplied run. No fresh oracle labels or independent training replication were produced.
4. The lock recorded all 152 jobs. Both scores.json and REPLAY.json exist and passed digest checks. The executed campaign calls evaluate_completion without passing verified_evidence. The ledger checks that mapping, so it reports missing evidence for SEALED even though the files exist. Pass the two verified evidence entries to a separate re-audit and retain the original receipt. Resolving bookkeeping alone cannot settle A_SWAP. The recorded scientifically_complete, independent_replication_eligible and promotion_eligible flags are false.

To reproduce this review, verify the archive digest first. Join registry.json rows to jobs/&lt;id&gt;/DONE.json and COHORT.json. For each split follow the evidence filename from the split JSON. In each NPZ compare dN_pred with dN_y, reshape into six columns and require all six correct. Pool depths 12 and 16 separately from 24 and 32. For swaps compare both columns of swap_actual with swap_expected and condition on swap_original_y only for the explicitly conditional analysis. METRICS.json stores correct counts per seed and depth, with denominators of 512 families and 3,072 cases per depth. Trace entries are fractions or null.

## Next decision for Y11

Keep final-vector supervision as the reference. First compare dense, final-vector and a matched-budget schedule that labels the first incorrect transition. Measure errors on live dependencies separately from errors in unused slots. Use the same programs and seeds. Next, cross learned versus supplied candidate transitions on both worlds to separate routing from computation. For transfers, include an exact inverse-remapping control and a one-step reader probe before training long programs. For swaps, match donors on the live dependency context as well as the target value. Require a clean sham before interpreting causal gains. Freeze new decisions on fresh held-out worlds.
