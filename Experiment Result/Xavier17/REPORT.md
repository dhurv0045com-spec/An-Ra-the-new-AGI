# Xavier 17 full results and matched Xavier 18 comparison

**Recommendation.** Use Xavier 17 mixed practice as the baseline for noisy adaptation. Keep the isolated branch as the retention control. For the eight-bit task, use the smaller Xavier 18 predictor unless the same deployment needs the older logic and text skills. More training on text did not reliably improve text accuracy.

## What was verified

The uploaded XAVIER17_RESULTS.zip is the full Tesla T4 study, containing 109 files. It reports three seeds (1701, 1709, 1721), three strategies per seed, 16,384 updates per run and 147,456 updates in total. No weights are included. All nine local RTX 4050 runs have also completed. They used the same source fingerprint, plan and evaluation inputs.

Both archives passed CRC checks. The audit matched the saved halfway weights and case records across strategies within each seed, confirmed the expected log steps, checked replay and reload records, reconstructed the program scores from 448 cases per run, and checked the six native panel totals. All 18 runs reported nine applicable stage 0 passes and four stage 1 passes both before and after training. Each campaign had two stage 2 passes and two inapplicable checks (G03 and G04). Technical validation does not establish external benchmark performance. The T4 results are validated from receipts. The local checkpoints were reloaded and independently rescored.

## Uploaded T4 study

Mean across training seeds. Logic and text are numbers of solved programs. Losses count previously solved logic cases that became wrong, even if other cases improved. The last column includes all six native panels, so it differs from the three-panel transfer test below.

| Strategy | Logic / 320 | Lost | Gained | Text / 128 | All panels at 15% |
|---|---:|---:|---:|---:|---:|
| Before text adaptation | 234.67 | — | — | 119.33 | 22.08% |
| Mixed practice | 232.67 | 10.00 | 8.00 | 118.67 | 22.86% |
| Text only | 221.67 | 20.33 | 7.33 | 118.00 | 20.79% |
| Isolated adapter | 234.67 | 0.00 | 0.00 | 117.67 | 22.08% |

Mixed practice beat text-only training by 11 logic cases on average and 2.07 percentage points on the noisy six-panel test. The corresponding local gains were 17 cases and 2.15 points. The text advantage reversed direction across devices. Isolation preserved the earlier logic and native results by construction but ended 1.67 text cases below the common T4 starting point.

No T4 strategy improved mean text accuracy over the earlier checkpoint. The library contained the correct text answer among its last eight options in only 122 of 128 cases. Even a perfect ranker could therefore recover just 2.67 more cases over the starting score without changing retrieval. For logic, 300 of 320 targets survived. That leaves 20 unreachable cases and about 65 remaining ranking errors at the starting point.

## Comparing the same test problems

I re-created the Xavier 17 evaluation from its pinned generator and checked all nine local checkpoints against all 18 saved panel-by-noise counts and the saved first-query flags. Each matched. I then scored Xavier 18 using the same generator, seeds, first three purchases, error sequence and query budget. The T4 archive only includes aggregate native totals and the first answer per history. Accordingly, the paired uncertainty calculation uses locally replayed models. Across architectures, evaluation problems are shared but training costs and supervision differ.

The transfer score averages rare, third-rule and alternating histories. Each row uses 384 histories with eight queries each. The Xavier 17 T4 entries are from the uploaded file. The other columns are local. No active question selection was used.

| Noise | T4 mixed | T4 text only | T4 isolated | RTX mixed | Solver alone | Xavier 18 shared | Xavier 18 compact approach |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 53.23% | 54.10% | 54.81% | 52.79% | 72.92% | 73.34% | 73.38% |
| 15% | 15.78% | 15.23% | 15.66% | 15.62% | 39.84% | 42.26% | 42.19% |
| 30% | 6.07% | 6.17% | 6.55% | 5.91% | 19.11% | 20.63% | 20.64% |

At 15% noise, Xavier 18 exceeded the strongest T4 strategy on this row by about **26.5 percentage points**, or **2.68 times the accuracy**. The paired gap versus local mixed training was +26.64 points with a 95% bootstrap interval from +24.23 to +29.08. Against the solver alone, the learned adjustment added +2.42 points, interval +1.35 to +3.57. Against features only, the shared system added +0.08 points, interval −0.13 to +0.30. There is no clear large-backbone advantage.

The same comparison on the separate Xavier 18 test set used 768 transfer histories. At 15% noise the local Xavier 17 strategies scored 15.70% mixed, 15.99% text only and 16.40% isolated. Xavier 18 scored 42.14% shared and 42.18% features only. This replicates the main result on a second set of inputs. Models were averaged over seeds before 4,096 paired bootstrap draws of whole histories. These intervals only reflect variation across test histories.

## Remaining gap

On the original six-panel evaluation at 15% noise, Xavier 18 scored 40.14% overall against the uploaded mixed strategy's 22.86%. Xavier 18 scored 89.94% when the rule stayed the same but only 21.06% after a switch. At 30% corruption it still missed nearly four in five transfer queries. The independent control has no reliable evidence for the current mapping and should not be treated as a learnable target.

The solver explicitly considers 40,320 permutations. The reported advantage is specific to that known operation family. It is not evidence of general intelligence or of outperforming unrelated language models. The strongest next test would hold search cost fixed and require a learner to propose unseen transformations, detect switches and decline to act when the available evidence cannot identify a rule. Compare with a tuned probabilistic baseline and report rule coverage separately from selection accuracy.

## Files

- runs.csv and averages.csv contain the uploaded and local strategy results, family breakdowns, losses, gains and controls.
- contrasts.csv and matched.json contain paired results and per-history counts. x17 and x18 identify evaluation datasets, not training devices.
- audit.json contains file hashes and campaign metadata. audit.py, rescore.py and contrast.py record the calculations. Rescoring uses the local checkpoints and existing Xavier 18 runtime.
