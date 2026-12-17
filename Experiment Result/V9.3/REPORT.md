# V9.3 | A student can learn the examples and miss the operation

16 December 2026 · Elendril · Owner Kaggle run · [Study](../../research/v93/README.md) · [Per-run evidence](metrics.json) · [Review tool](../../tools/v93_review.py)

**87/87 jobs completed. Operator transfer failed.** A purchase threshold fixed part of the earlier decision failure without retraining. Byte Value was the only design to meet the mixed-task replication screen at both sizes. No promotion. **CAUSE UNRESOLVED** for the failure to reuse operations.

## One input explains the main finding

Take the final donor student, seed 601, displayed input 02. The correct answer for U is 03. For UT it is 02 and for TU it is 03. The student answered **08 on all three**. That is exactly the answer to UU, a sequence it practiced. Symbols apply left to right. This example comes from the final predictions in transfer-S20-donor-601.

Across 33 students, all four practiced phase B sequences scored **2,112/2,112**. U alone scored **13/528 (2.46%)**. The four new combinations scored **84/2,112 (3.98%)**. Per seed, the new combinations scored 30, 26 and 28 out of 704. These are repeated probes across related students on 16 states. They do not represent thousands of independent trials.

### Post hoc check for practiced answers

For each query and starting state, compare the output to each of the four practiced transformations applied to that same state. Each row contains 528 predictions. Columns can overlap.

| Asked | Correct | Matches UG | Matches GU | Matches UU | Matches UGG |
|---|---:|---:|---:|---:|---:|
| U | 13 | 85 | 83 | 359 | 31 |
| UT | 6 | 103 | 57 | 452 | 4 |
| TU | 4 | 51 | 105 | 430 | 6 |
| UGT | 39 | 3 | 2 | 7 | 474 |
| TGU | 35 | 10 | 30 | 14 | 422 |

U and UU disagree on every state. So all 359 UU matches on U were errors. Reversing UT to TU changes the correct answer on every state, yet the prediction stayed fixed in **411/528** comparisons and both orders were correct in **0/528**. For UGT versus TGU, 448/528 outputs stayed fixed and only three pairs were fully correct.

This is evidence of repeated use of a familiar answer pattern. Word length, symbol similarity, position and interference remain confounded. Only one three-symbol sequence was taught in B. We cannot infer an internal lookup algorithm from these outputs.

## When did learning break?

The 33 students started from shared Value S20 parents. A taught combinations of G and T. B introduced U through UG, GU, UU and UGG. The teacher was absent during B. Each number below counts correct T answers across three seeds and 16 inputs. The last column measures U at the end.

| Condition | T at 768 | T at 769 | T at 960 | T at 1536 | Final U /48 |
|---|---:|---:|---:|---:|---:|
| Catalyst | 3 | 3 | 0 | 0 | 1 |
| Direct T | 48 | 48 | 1 | 1 | 0 |
| Correct prefixes | 48 | 48 | 5 | 4 | 1 |
| Finite teacher | 48 | 48 | 1 | 1 | 1 |
| Replay | 3 | 3 | 6 | 5 | 0 |
| Clear optimizer | 3 | 4 | 3 | 3 | 1 |
| Restore original student | 3 | 0 | 3 | 1 | 1 |

- **Extraction failed before forgetting could explain it.** At 768 Catalyst solved every TG example, yet recovered T on zero of the 36 cases distinguishing T from its rival. The data made the distinction available. The unconstrained student failed to exploit it.
- **Aligned supervision worked in A.** Hard prefixes and the aligned teacher each recovered G and T on 48/48. On the 36 distinguishing T cases, the shifted teacher scored 0, rotated labels 6 and histogram supervision 12. Hard labels matched the teacher, so the teacher has no demonstrated advantage here.
- **Retention then failed.** Direct, prefix and teacher retained T after one B update. The first observed collapse was at 960, after 192 B updates. The interval between those observations remains unresolved. All 33 students also increased regret on the old public decision probe. The smallest increase was 4.05 cents.
- **Rehearsal protected practiced words.** Replay retained perfect GG, GGG, TTT and TG performance and reached 9.38% on new combinations. It solved zero U probes. Replay replaced a quarter of B microbatches and rehearsed no isolated T labels. This does not test replay of independently supervised primitives.
- **No early transfer advantage.** At 960, clearing optimizer moments while keeping A weights yielded 1/48 on U versus 2/48 after restoring the initial student. Carrying both weights and moments gave 1/48. The finite-model benefit from V9.2 did not reproduce in this student.

## Frozen decision repair

Only the Split Value purchase cutoff changed. It was selected using 125 and 225 cent prizes across four fee levels. The test prize was 400 cents. At the original fee the model bought on 75/192 optimal purchases before calibration and 141/192 after calibration. All 141 predicted purchases were optimal on this panel. Joint accuracy rose from 32.29% to 39.32%.

| Seed | Cutoff | Original regret ¢ | Calibrated ¢ | Improvement ¢ |
|---|---:|---:|---:|---:|
| 601 | −0.782 | 35.64 | 27.66 | 7.97 |
| 617 | −0.816 | 56.99 | 35.39 | 21.60 |
| 643 | −0.882 | 48.26 | 32.31 | 15.95 |
| Mean | | 46.96 | 31.79 | 15.17 |

Regret fell in all 12 seed × fee comparisons. At 1×, purchase regret fell from 15.64 to 4.27 cents. The remaining 27.52 cents of fallback regret accounts for about 87% of the residual. The fallback ranking stayed fixed. Changing which examples reached it changed its average contribution.

Numeric scored 32.37 cents, Value 36.50 and Raw 50.36 on the same test. Calibrated Split lost to shared Value on seed 643. The cutoff intervention shows a correctable decision problem on this panel. It cannot explain how training produced the bias or establish a universal cutoff.

## What did scaling buy?

Fresh fits used 2,560 updates each. Combo balances Mod13 targets and weights target digits sixfold. The two changes travel together. Each cell shows baseline → combo. Composition is exact answer accuracy averaged equally over five depths. Joint requires both paired decisions. Lower regret is better.

| Scale and design | Composition % | Joint % | Regret ¢ | Depth 5 % |
|---|---:|---:|---:|---:|
| S20 Byte Value | 8.45 → 18.43 | 27.43 → 35.07 | 24.24 → 19.52 | 6.25 → 11.20 |
| S20 Numeric | 5.72 → 12.37 | 28.30 → 26.39 | 24.89 → 24.34 | 5.21 → 10.42 |
| S20 Raw | 7.75 → 9.89 | 35.07 → 32.81 | 25.56 → 25.12 | 5.99 → 8.07 |
| S20 Value | 4.75 → 17.23 | 32.29 → 28.47 | 19.22 → 21.26 | 5.99 → 11.20 |
| S50 Byte Value | 5.62 → 9.06 | 31.94 → 33.33 | 21.10 → 19.28 | 5.47 → 9.90 |
| S50 Raw | 5.52 → 8.47 | 36.81 → 25.52 | 24.40 → 28.58 | 6.25 → 8.07 |
| S50 Value | 6.71 → 8.72 | 33.16 → 32.64 | 18.20 → 18.91 | 5.99 → 7.55 |

**Replicate Byte Value.** At S20, every seed gained on all three primary metrics. The most frequent answer fell from 73.86% to 26.74% of outputs while syntax stayed at 100%. At S50, all seeds improved on composition and regret but two lost joint accuracy. The positive mean joint effect depends on seed 617. One seed gained only about 0.1 percentage point in composition. Treat the S50 signal as fragile.

**Keep distinct objectives separate.** S50 Value baseline achieved the lowest mean regret, S50 Raw baseline the highest joint accuracy, and S20 Byte Value combo the highest composition. S50 Byte Value combo lost composition to its S20 counterpart on every seed. This was equal exposure with a common learning rate. The experiment cannot establish a capacity ceiling or an optimal S50 schedule. S50 was never tested on the operator curriculum.

Each seed used 192 decision pairs and 440 composition problems. The 11 and 45 shortest-depth cases recur across seeds, with 128 each at depths three through five. Short depths therefore carry substantial weight. S20 Byte Value combo scored 18.56% pooled and 18.43% depth-balanced. Scores here are development evidence.

## Next experiment

1. **Disentangle order from familiarity.** From identical S20 parents, teach both orders of matched words at each length. Counterbalance which same-length transformation is frequent. Reserve new noncommuting pairs and identical-symbol controls. Record both-order correctness and the full practiced-map match table before looking at scores. If the dominant wrong mapping switches with frequency, that favors a familiarity explanation.
2. **Test the mechanism.** Compare the current terminal head with a shared one-operation state update applied once per symbol. Give both matched intermediate supervision, a shuffled-label control and equal examples. Score each intermediate state and both orderings. Require improved unseen pairs across seeds without losing primitive retention. A win on trained words alone fails.
3. **Locate forgetting.** Repeat the direct and prefix arms with probes at B updates 0, 1, 4, 16, 32, 64, 128 and 192. Compare primitive replay, whole-word replay and no replay. Match B exposure and report the additional replay compute. Check the old decision probe throughout.
4. **Keep an independent decision track.** Freeze the calibration rule before a new prize range. Audit wrong fallback choices. Replicate Byte Value at both scales with new seeds and a longer S50 schedule alongside the original budget. Require stable joint accuracy as well as lower regret.

## Audit trail

The 8,127,965,527-byte FULL archive contained 87 receipts, 75 matching weight digests, 12 frozen evaluations and 158,208 optimizer updates. The single session recorded 17,125.62 seconds (4 h 45 min 26 s) through the final worker wave on two Tesla T4s. This excludes final packaging. Summed training-step time was 28,929.57 worker-seconds. All 50 next-update checks and eight frozen replay checks passed. The export listed no failures or pending jobs.

The manifest and registered coverage passed. Python 3.11 default replay differed in 37 report entries by at most approximately 0.000000001. Recomputing floating sums using math.fsum reproduced the entire report exactly. No tolerance was added. All 33 final transfer checkpoints regenerated their recorded panels exactly on CPU. Other endpoints and intermediate probes were rescored from stored evidence. The FULL ZIP arrived without a separate owner digest. Its local SHA-256 and source pin are in metrics.json.

Run `python -m tools.v93_review ELENDRIL_V93_FULL.zip review.json --neural` from the repository root. Omit the flag for receipt and weight verification alone. The raw ZIP and private weights remain outside Git.
