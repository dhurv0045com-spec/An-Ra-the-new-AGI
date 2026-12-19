# V9.4 | The operator that changed identity

16 December 2026 · Elendril · [Seed-level results and archive hashes](metrics.json) · [Protocol](../../research/v94/README.md)

**Decision.** Preserve the shared transition model with replay as a candidate. Investigate why it damages earlier decisions before advancing it. The four supplied volumes closed 210 jobs. **[BILLION final audit, 20 December](BILLION.md)** closes both remaining jobs. Across five volumes that makes 170 fits, 42 frozen evaluations and 603,566 updates. Section 7 records the earlier pause. None of 32 nonterminal configurations passed the full three-seed screen.

**Update after RETENTION FULL.** All six final dense checkpoints retained the correct discrete mappings for G, T and U. A uniform readout of their learned operator-specific parameters recovered 576/576 cross cases and 384/384 longer cases without retraining or consulting earlier predictions. This revises the interpretation of forgetting. The default readout suppressed usable information in these checkpoints. How training produced that conflict remains unresolved.

## 1. CORE | Where the computation diverged

Phase A taught expressions involving G and T. Phase B taught G and U. Each phase lasted 768 updates. The dense student receives a parsed sequence and displayed starting state. Its contextualized transformer produces learned 16 × 16 transition matrices. An engineered loop applies them. A terminal comparator predicts answers from prompts.

All six dense students without replay had perfect T at the boundary, perfect final U and perfect final practiced B answers. They failed on new combinations containing T. The first sampled T decline greater than ten percentage points occurred by B+16 in every run.

| Size | Seed | First observed drop | Final T behaves as | Cross correct /96 | Substitution predicts /96 |
|---|---:|---:|---|---:|---:|
| S20 | 701 | +16 | U | 0 | 96 |
| S20 | 727 | +16 | U | 0 | 96 |
| S20 | 751 | +4 | G | 6 | 96 |
| S50 | 701 | +16 | U | 0 | 96 |
| S50 | 727 | +16 | U | 0 | 96 |
| S50 | 751 | +16 | U | 0 | 96 |

I chose the substitution solely by comparing the 16 single-operator responses. I then computed each of UT, TU, UGT, TGU, GUT and TUG with that substitution. This predicted **576/576** recorded outputs, including the six accidentally correct answers. The last good probes were +4 or +1 respectively. The exact intervening update is unknown. Five models learned the same wrong substitution across two sizes. The evidence gives little reason to blame a single unlucky seed.

### Controlled checkpoint repair, performed after inspecting results

I reloaded the three final S20 dense checkpoints on CPU, verified their identities and reproduced every saved word prediction. For each seed I replaced the T transition at inference with a one-hot table assembled from that student's own A-end predictions in displayed coordinates. No weights were trained. The original B endpoint remained fixed.

| Inference intervention | Cross /288 | Longer words /192 | Practiced B /288 |
|---|---:|---:|---:|
| Unmodified | 6 | 5 | 288 |
| Make current T deterministic | 6 | 5 | 288 |
| Restore earlier G instead | 6 | 5 | 288 |
| Rotate earlier T by one input row | 54 | 87 | 288 |
| Restore earlier T correctly | **288** | **192** | **288** |

Correct correspondence matters. Hardening the wrong map did nothing. B does not use T, so unchanged B performance is a locality check. This intervention stores the entire finite T table externally. It cannot demonstrate autonomous recovery, a general representation, or the cause of parameter drift. The later S50 weight test replicated the intervention on seeds 701, 727 and 751. Restoring T improved cross from 0/288 to 288/288 and longer cases from 3/192 to 192/192. Restoring G or hardening the original T left both scores unchanged. Rotating the earlier T table yielded 54/288 cross and 87/192 longer. All five conditions preserved 288/288 practiced B cases.

### Where the correct answers survived

The [student](../../experiments/v94/operators.py) adds two sets of logits for each symbol before softmax. One comes from the contextual transformer through a shared projection. The other is a learned symbol-specific 16 by 16 parameter matrix. I separated those contributions at inference on the same six final dense checkpoints. Each size contributes three seeds. The controls below do not use earlier predictions to build transitions.

| Readout | S20 cross /288 | S50 cross /288 | S20 long /192 | S50 long /192 |
|---|---:|---:|---:|---:|
| Original sum | 6 | 0 | 5 | 3 |
| Shared path alone for T | 6 | 0 | 5 | 3 |
| Local matrix alone for T, softmax | 288 | 288 | 144 | 144 |
| Local matrix alone for T, row argmax | 288 | 288 | 192 | 192 |
| Same argmax with rows shifted | 66 | 66 | 46 | 46 |
| Local row argmax for all three symbols | 288 | 288 | 192 | 192 |

The final row applies one rule uniformly without selecting T as the known failure. It bypasses the transformer for transition lookup, takes the highest-scoring destination in each learned row and uses the existing state loop. All 288 primitive responses, 576 practiced A and 576 practiced B answers across the six models were correct. The local T matrix already ranked all 16 destinations correctly per run. Soft propagation still lost a quarter of longer cases. Sharpening the original sum failed, so the source of the scores matters.

**Boundary of the finding.** The registered models still failed their original screen. This is an exploratory inference intervention on familiar finite tables with full state coverage, parsed operators and engineered iteration. It establishes that the local mappings remained readable and that removing the shared contribution was sufficient for short recovery here. It does not establish that the transformer was unnecessary during learning, identify which upstream weights changed, demonstrate novel-rule induction, or repair old decision regret. All six checkpoints use the same algebra. The S50 intervention repeats a protocol selected after seeing S20 and the recorded S50 outcomes.

## 2. RETENTION | What prevented or reversed forgetting

Final three-seed means. Cross contains 96 cases per seed, long contains 64. Order requires both UT and TU correct on the same initial state. Regret is the increase in cents on the older decision task from before A to the end of B. Lower is better.

| Student | T % | U % | Cross % | Long % | Order % | Regret change |
|---|---:|---:|---:|---:|---:|---:|
| S20 terminal, dense prefixes | 4.17 | 100 | 4.17 | 8.33 | 0 | +11.73 |
| S20 terminal, primitive replay | 100 | 100 | 11.81 | 4.17 | 0 | +10.26 |
| S20 shared, final supervision | 33.33 | 100 | 33.33 | 34.38 | 33.33 | +12.48 |
| S20 shared, dense prefixes | 2.08 | 100 | 2.08 | 2.60 | 0 | +41.46 |
| S20 shared, primitive replay | 100 | 100 | 100 | 100 | 100 | +5.34 |
| S20 shared, whole replay | 100 | 100 | 100 | 100 | 100 | +9.43 |
| S20 shared, mixed replay | 100 | 100 | 100 | 100 | 100 | +5.32 |
| S50 shared, dense prefixes | 0 | 100 | 0 | 1.56 | 0 | +41.48 |
| S50 shared, primitive replay | 100 | 100 | 100 | 100 | 100 | +30.92 |

**The decisive comparison** is between the two S20 primitive-replay students. Both recalled T and U perfectly. The terminal student solved 34/288 new compositions and the shared student solved 288/288. The state interface and iteration are supplied to the latter, so the advantage belongs to the combined design. Replay adds 384 auxiliary losses. Whole and mixed replay tie on composition, so the particular choice of primitive replay is not uniquely supported.

For shared primitive replay at each size, swapping the first live state caused the appropriate changed answer in 213/213 eligible pairs. Recomputing recovered the original answer every time. The detector compares against an intact state and has privileged information. These are engineering probes. The state space is exhausted in training and seeds recode the same algebra.

**Where the apparent win fails.** The allowed regret increase was 2 cents in every seed. In seed order 701, 727, 751, S20 primitive replay changed regret by −6.69, +29.035 and −6.34 cents. S50 changed by +30.9575, +3.265 and +58.5475. These failures alone disqualify both. Seed 751 also temporarily lost T under replay, recovering by B+16 at S20 and B+32 at S50. Final accuracy hides this instability. Regret measures the entire A+B continuation, so attributing all damage to B would be premature.

Freezing almost everything retained T but left U at 0% on S20 and 4.17% on S50. Resetting moments alone left S20 cross at 2.08%. Staged ordering reached zero cross at both sizes. Exchange training matched S20 dense at 2.08%. The reset sham reached 7.29%. No reliable forward-transfer claim follows from eventual mastery.

### Memory shortcut audit

The recurrent key-matched reader scored 1,152/1,152 across erase, keep, delete and overwrite. Attention scored 62.15%, 41.32%, 100% and 29.17% respectively. Recency achieved 27.78%, 90.28%, 100% and 100%.

A new deterministic check using **only the final two matching events** also scored 1,152/1,152. The generator always places a write immediately before the decisive edit in the queried key's history. No earlier event is required. Treat this as a local edit result. Next randomize the decisive write position, chain conditional edits with no intervening overwrite and include never-written keys. Require the two-event baseline to fail.

## 3. SCALE | More training changed the comparison

Mod13 short is the equally weighted accuracy across depths 1–5. Long averages 6, 8 and 10. The same seed and horizon are compared throughout. These tasks differ from the 16-state operator benchmark.

| AdamW combo steps | S20 short / long % | S50 short / long % | S20 / S50 regret, cents |
|---:|---:|---:|---:|
| 2,560 | 11.38 / 7.52 | 9.84 / 7.64 | 19.70 / 18.63 |
| 5,120 | 42.55 / 11.57 | 33.25 / 7.99 | 19.37 / 17.22 |
| 8,192 | 74.47 / 18.40 | 71.61 / 15.05 | 17.42 / 18.23 |

At 2,560, S50 base, balanced data, digit weighting and combined scored 6.52%, 6.70%, 8.17% and 9.84% short. Only combo continued to 8,192. The long-horizon advantage of the data changes remains untested. S50 depth 6/8/10 ended at 32.64%, 9.03% and 3.47%. Uniform guessing among 13 answers gives 7.69% in expectation. Depth 10 remains weak.

At 2,560, MuonV3 reduced decision regret on all six matched size/seed pairs. S20 fell from 19.70 to 13.37 cents and S50 from 18.63 to 11.69. S50 joint accuracy rose to 46.70%, but short composition fell from 9.84% to 7.36%. Carry Muon forward as a decision competitor. No long-run Muon results on this task exist here.

The frozen historical audit used a different high-stakes panel. Tuned S20 numeric combo regret fell from 49.81 to 39.95 cents. S50 byte combo stayed at 97.79 and S50 raw combo worsened from 183.03 to 204.04. A cutoff change cannot account for all failures. S50 byte combo gradient cosines at the sampled projection were −0.052, −0.012 and −0.009. These small local measurements do not establish destructive interference.

## 4. GEOMETRY | The strongest S50 correction

Matched at 5,120 updates with the same combo data and AdamW.

| S50 treatment | Short % | Long % | Regret, cents |
|---|---:|---:|---:|
| Learning rate 0.00003 | **67.57** | **16.32** | **15.59** |
| Fixed cosine gain | 48.76 | 11.81 | 18.25 |
| Reference 0.0001 | 33.25 | 7.99 | 17.22 |
| Scaled residual initialization | 12.85 | 6.71 | 17.24 |
| Learning rate 0.0003 | 5.54 | 6.94 | 21.98 |

The lower rate improved both accuracy measures against S50 reference in all three seeds. Its 34.32 percentage point short gain is the clearest S50 optimization result. Regret improved on average but worsened slightly in two seeds. Against S20 it won long depth in two of three seeds. At depth 10 it reached only 5.90%. The size comparison is still open because S20 did not receive the corresponding learning-rate sweep.

## 5. Next decisions in priority order

1. **Test whether the shared path helps learning.** Train a table-only baseline and a joint student on identical streams. Precommit full, local-only and shared-only readouts with both soft and discrete transitions. Repeat on new algebras and withheld state transitions. Compare restoring the A-end operator bias, contextual vector, shared projection and complete map separately. Capture B+2 through B+16. Reject a proposed internal cause if its isolated restoration cannot recover T while retaining U.
2. **Protect old decisions.** Cross operator replay with old-decision rehearsal in a cost-matched factorial. Include a shuffled-label control. Measure regret before A, after A and throughout B. Keep the existing two-cent limit in every seed. Require a held-out rule family before claiming reuse.
3. **Replicate S50 at the lower rate.** Run the same rate grid on both sizes to 8,192 with extra depth 8–12 worlds. Include the optimizer comparison at equal exposure. Report depth and regret separately. BILLION tests another distribution and cannot settle this comparison.

## 6. Audit trail

| Volume | Completed | Recorded T4×2 time | Weight files verified |
|---|---:|---:|---:|
| CORE | 93 | 1h 28m 35s | 51 |
| RETENTION | 75 | 2h 01m 41s | 75 |
| SCALE | 30 | 4h 24m 05s | 30 |
| GEOMETRY | 12 | 2h 31m 56s | 12 |

The sessions overlapped. Their durations sum to 10h 26m 18s through the final worker waves, excluding packaging. 42 frozen evaluations and 168 fits recorded 359,424 optimizer updates. All 136 saved canary receipts passed. All 168 final weight hashes matched their receipts. RETENTION FULL and ANALYSIS had identical shared content except the two archive manifests. They represent the same 75 jobs, counted once. BILLION's two jobs are outside this evidence.

The pinned reviewer checked all four archives against source df5efe94e58f42f071e3af1711cb654f0f635143 and reproduced their reports exactly under Python 3.12. Python 3.11 had rejected CORE with 13 rounding differences at the eighth decimal place in regret statistics. No tolerance was added. Replay scores recorded outputs. The three S20 and three S50 dense endpoints were also regenerated on CPU. Every recorded word prediction matched before intervention.

From the repository root with the four original ZIPs in the current directory, run

```sh
uv run --no-project --python 3.12 --with torch==2.11.0 --with numpy python -m experiments.v94.review df5efe94e58f42f071e3af1711cb654f0f635143 combined.json ELENDRIL_V94_CORE_FULL.zip ELENDRIL_V94_RETENTION_FULL.zip ELENDRIL_V94_SCALE_FULL.zip ELENDRIL_V94_GEOMETRY_FULL.zip
python -m tools.v94_patch ELENDRIL_V94_CORE_FULL.zip
python -m tools.v94_patch ELENDRIL_V94_RETENTION_FULL.zip
```

The post-hoc [patch tool](../../tools/v94_patch.py) applies inference-only substitutions in memory. The archived weights are unchanged. In metrics.json, rates are fractions, regret is measured in cents and first_t_drop of −1 means no observed drop. Seeds share the same underlying rules and are insufficient for broad inference. No promotion.

## 7. BILLION | First saved session, 17 December 2026

> Historical recovery notes. Both models have since finished. No further resume is needed.

**PARTIAL, 0/2 endpoints.** Two Tesla T4 workers ran for 34,470 seconds of session time through the worker wave. Both next-update canaries passed, both checkpoints are active and no failures were recorded. FULL means the export includes training state. Its empty REPORT.json scores reflect the lack of completed runs. The five scheduled intermediate observations below were recovered from checkpoint history and rescored against the independent solver.

| Optimizer, seed 701 | Updates /122,071 | Next-byte targets | State targets | Seconds/update | Projected hours left |
|---|---:|---:|---:|---:|---:|
| AdamW | 37,587 | 307,912,704 | 57,733,632 | 0.913 | 21.4 |
| HexCoreMuonV3 | 22,748 | 186,351,616 | 34,940,928 | 1.511 | 41.7 |

Each model has 49,764,480 parameters. Each update scores 8,192 bytes, including 1,536 state bytes. These are separate runs on overlapping streams. No individual model has reached one billion. Estimates extrapolate recorded training seconds and exclude evaluations, exports and downtime. With both running in parallel, allow roughly five additional sessions at the observed slower rate. The original 8–16 hour estimate understated the measured cost.

### Registered evaluations

Each family has 96 held-out prompts. A trace counts only when all 12 states are correct under greedy decoding. Last-state accuracy is a weaker criterion. Loss is the final 256-update mean over all bytes.

| Optimizer | Updates | Modular | Bitwise | Memory | Routing | Full traces /384 | Last state /384 | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 2,560 | 0 | 0 | 89 | 94 | 183 | 194 | 2.2930 |
| MuonV3 | 2,560 | 0 | 0 | 2 | 0 | 2 | 56 | 2.5369 |
| AdamW | 8,192 | 0 | 74 | 95 | 96 | 265 | 273 | 2.0977 |
| MuonV3 | 8,192 | 0 | 0 | 1 | 0 | 1 | 87 | 2.4513 |
| AdamW | 30,518 | 16 | 95 | 96 | 96 | 303 | 311 | 1.9227 |

At 67,108,864 targets each, AdamW solved 69.01% of traces and MuonV3 0.26%. Neither solved a complete modular trace. MuonV3 improved from 864 to 1,131 correct state positions out of 4,608 while its exact traces fell from two to one. The next matched comparison is at update 30,518. AdamW's 303/384 there cannot yet be compared with a corresponding MuonV3 observation. The largest remaining AdamW difficulty at that probe was modular arithmetic, accounting for 80 of 81 failed traces.

### Additional CPU evaluation of saved weights

The same public 384 prompts were decoded from each paused checkpoint. These are exploratory readings at **different training budgets**. No updates or private evaluation were performed.

| Optimizer | Updates | Modular | Bitwise | Memory | Routing | Full traces /384 | Last state /384 | Positions /4,608 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adamw | 37587 | 44 | 95 | 96 | 95 | 330 | 333 | 4244 |
| muon_v3 | 22748 | 0 | 0 | 41 | 96 | 137 | 183 | 2231 |

AdamW solved 330/384 traces (85.94%). Modular arithmetic accounted for 52 of the 54 failures. MuonV3 solved 137/384 (35.68%), including every routing trace after zero complete routing traces at 8,192. This late improvement makes an early stop based only on the first two probes risky. The current endpoints differ by 121,561,088 supervised bytes, so use the matched probes for optimizer comparisons.

### Recovery and decision

The [audit tool](../../tools/v94_billion.py) verified the archive and source, reassembled five checkpoint chunks, loaded both model and optimizer states on CPU and checked history continuity, cursor, RNG presence and target counts. No training was performed. These checks cannot prove a subsequent CUDA update matches an uninterrupted GPU run. Archive SHA-256 and the checkpoint results are in [metrics.json](metrics.json).

For the first saved archive use the [original resume notebook](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/517cb65b8fde06c52be3ae6e601050d7df854c0c/notebooks/ELENDRIL_V94_BILLION_RESUME_T4X2.ipynb). For session 2 outputs or later use the [updated resume-only notebook](../../notebooks/ELENDRIL_V94_BILLION_RESUME_T4X2.ipynb) in a fresh private Kaggle T4 x2 session with Internet enabled. Attach exactly one latest ELENDRIL_V94_BILLION_FULL.zip or its complete expanded folder and Run All. No path or switch edits. It verifies each pending checkpoint before dispatch, skips completed models and refuses a fresh start. The initial training notebook remains unchanged. Keep the new FULL, FINAL_STATUS.json, RESUME_PROGRESS.json and GPU_USAGE.csv in V94/billion. The CSV samples utilization and memory approximately every 30 seconds when nvidia-smi is available. Both GPUs were assigned separate workers in session one. That archive did not record utilization percentages. Once one model finishes only one worker remains.

The original runtime was PyTorch 2.11.0+cu130, CUDA 13.0, Tesla T4. A mismatched runtime fails exact resume. The later Kaggle log shows AdamW at 75,209 and MuonV3 at 49,040 before a budget mismatch stopped launch. The revised launcher enforces 600 minutes and rejects earlier cursors. The next expected updates from that input are 75,210 and 49,041. These counters come from the log, not an additional scored archive. Keep the original until its successor is verified. Reproduce the intake with `python -m tools.v94_billion ELENDRIL_V94_BILLION_FULL.zip`.

Finish the registered comparison before choosing an optimizer. One seed, a single optimizer configuration, repeated development probes and procedural byte streams cannot establish an optimal data budget or general optimizer superiority. The next useful diagnostic is to compare one-step prediction with the correct preceding state against free-running trajectories to separate local arithmetic errors from propagation.
