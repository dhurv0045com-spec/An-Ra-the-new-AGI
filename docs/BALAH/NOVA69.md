# Janus Nova | What changed when the network grew?

**DIA-64–68 archive audit and DIA-69 experiments · BALAH · 31 December 2026 · HOLD**

On one machine, only switches 11, 12 and 3 mattered. Continue20 predicted 35 of 64 answers directly. Grown50 got all 64. Then the symbolic investigator, with no neural weights, got all 64 too. On a different machine four switches mattered. Both networks were close to chance. Twelve questions let the investigator recover all four.

Those are archived cases 680000400 and 680000902, training seed 6401. They explain why measuring only the final answer hides what the network learned.

**The strongest result concerns the evidence the network received.** Removing the third-order inputs from the trained Grown50 cost 531 correct direct answers across two passes over the primary worlds. Bypassing all 15 new residual blocks cost 13. The matched training comparisons point in the same direction. Keep the small model, the symbolic investigator and the interaction model as controls. Do not scale this architecture again on the strength of this run.

**Coverage warning.** GAUNTLET measured no C01–C07 cognitive benchmarks. The numeric adapter marked all seven inapplicable. The following are Nova's native binary tasks. Neither the GPU run nor this audit establishes general intelligence.

[Registered GPU protocol](NOVA_KAGGLE_PLAN.md) · [DIA-69 plan](DIA69_PLAN.md) · [DIA-69B plan](DIA69B_PLAN.md) · [Curated evidence](../../Experiment%20Result/BALAH/NOVA69.json) · [Reproduction and custody](#reproduction-and-custody)

## The primary result

Each world has 48 public examples and 64 unseen test inputs. The investigator spends 12 questions and 12 audit labels. A perfect run gets all 64 right. Both training seeds were tested on the same 88 world IDs. Percentages average the two runs, with exact counts shown separately. Rank is descriptive within this panel. Parent20 is a halfway reference.

| Active system | Parameters | 6401 bit % | 6413 bit % | Mean % | Perfect /88, by seed | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Symbolic | 0 learned | 89.986 | 89.950 | **89.968** | 58 / 58 | .06972 |
| Grown50 | 49,352,993 | 88.210 | 88.867 | **88.539** | 49 / 50 | .07983 |
| Moments20 | 19,726,913 | 88.210 | 88.299 | 88.255 | 49 / 49 | .08063 |
| Continue20 | 19,724,929 | 88.352 | 87.997 | 88.175 | 50 / 50 | .08180 |
| Scratch50 | 49,921,249 | 88.352 | 87.891 | 88.121 | 51 / 50 | .08084 |
| Compact | 57,169 | 88.121 | 88.104 | 88.113 | 47 / 50 | .08280 |
| Twin50 | 49,351,009 | 87.926 | 87.979 | 87.953 | 49 / 51 | .08225 |
| Halfway Parent20 | 19,724,929 | 88.690 | 88.743 | 88.716 | 49 / 51 | .07944 |

The registered screen required a positive lower bound **in each training seed** and no family decline exceeding two points. The original 3,000-resample paired task intervals and worst family deltas reproduced from receipts. All eight seed-level comparisons failed.

| Change in percentage points | 6401 [95% interval] | Worst | 6413 [95% interval] | Worst |
|---|---:|---:|---:|---:|
| Extra depth, Twin50 − Continue20 | −0.426 [−1.545, 0.266] | −5.664 | −0.018 [−0.320, 0.266] | −1.171 |
| Extra depth with moments, Grown50 − Moments20 | 0 [0, 0] | 0 | +0.568 [−0.338, 1.794] | −1.953 |
| Combined change, Grown50 − Continue20 | −0.142 [−0.923, 0.444] | −4.492 | +0.870 [−0.426, 2.486] | −1.953 |
| Scratch50 − Continue20 | 0 [−0.586, 0.515] | −3.515 | −0.107 [−1.012, 0.657] | −3.710 |

### What reached the solver?

Each variable becomes one token with 14 statistics. A shared network uses the other tokens' mean and emits **one relevance logit per variable**. The training loss adds supervised relevance cross-entropy to prediction cross-entropy. Direct prediction uses a fixed similarity-weighted average of observed labels. It is a neural readout with a supplied retrieval rule.

The hybrid clips each logit to [−5, 5] and multiplies by 1.5. This contributes at most 7.5 units per variable to a conditional split and a description-length score. Code selects up to six variables, estimates a probability table, asks questions, repairs forced choices and decides whether to switch. The loss never sees the final program, questions, audit decision or exact score. More depth changes the relevance estimates. It cannot add another kind of decision to this interface.

| Primary bit % | Direct 48 | Initial program 48 | Random 72 | Forced 60 | Repaired 60 | Audited 72 | Shuffled 48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Symbolic | — | 75.43 | 81.40 | 89.42 | 90.98 | 89.97 | 54.35 |
| Compact | 77.10 | 75.78 | 82.36 | 88.99 | 90.92 | 88.11 | 52.97 |
| Continue20 | 77.33 | 76.08 | 82.93 | 88.93 | 90.81 | 88.17 | 52.96 |
| Twin50 | 77.27 | 75.94 | 82.79 | 88.76 | 90.63 | 87.95 | 52.89 |
| Moments20 | 81.22 | 79.38 | 86.69 | 89.03 | 90.94 | 88.25 | 52.66 |
| Grown50 | 81.31 | 79.38 | 86.64 | 89.00 | **91.08** | 88.54 | 52.70 |
| Scratch50 | 77.10 | 75.43 | 82.99 | 89.10 | 91.03 | 88.12 | 52.96 |

Forced uses one-bit differences as mandatory inputs. Repair compares it with an unconstrained fit by leave-one-out log loss. Audit accepts the repair only if it makes at least two fewer mistakes than the initial program on 12 fresh labels. Shuffling permutes initial labels before induction. Naive Bayes, five neighbors and a constant scored 62.12%, 65.84% and 54.34%. Random gets all 24 extra examples for fitting. Equal label budgets do not imply equal computation or equal examples used for fitting.

### Where the lead went

| Primary family | Width | Continue direct | Grown direct | Continue active | Grown active | Symbolic active |
|---|---:|---:|---:|---:|---:|---:|
| Branch | 8 | 100 | 100 | 100 | 100 | 100 |
| Reuse | 8 | 94.82 | 96.00 | 97.95 | 97.95 | 100 |
| Reuse | 16 | 92.48 | 92.48 | 94.14 | 94.14 | 97.27 |
| Cascade | 16 | 73.14 | 73.24 | 80.47 | 82.52 | 76.07 |
| Three-way parity | 16 | 54.30 | **95.12** | 96.19 | 99.22 | 100 |
| Copied column | 16 | 79.39 | 78.81 | 100 | 100 | 100 |
| Reuse, 15% flips | 16 | 77.05 | 77.93 | 74.71 | 77.05 | 83.59 |
| Reuse | 32 | 93.07 | 93.65 | 95.90 | 95.90 | 100 |
| Majority of differences | 16 | 75.20 | 75.29 | 75.00 | 75.59 | 71.68 |
| Four-way parity | 16 | 50.20 | 50.29 | 97.17 | 94.14 | 100 |
| Reuse, 30% flips | 16 | 60.94 | 61.62 | 58.40 | 57.42 | 61.04 |

Eight worlds per row. Three-way parity alone accounts for **418 of the 449 additional direct hits** for Grown50 versus Continue20 across both runs. The overall direct advantage of 3.99 points contracts to 0.36 after search and verification. The final program changes meaningfully for some tasks. The clean parity and copied-column results leave very little room for a better final score. Cascades and noisy tasks have ample room.

## The larger follow-up sample

The index has 232 jobs for seed 6401 and 231 for 6413. The common 231 blocks contain 22 worlds each, or **5,082 paired worlds**. The last 22 are a separate single-seed tail. The 10,186 follow-up case records therefore describe 5,104 worlds. Each block cycles noise and rotates widths across the family labels. Five labels (reuse, reuse16, noise, wide and heavy) now implement the same repeated-input formula under that schedule. This weights one formula 5/11. There are seven distinct rule templates.

![Follow-up paired differences and uncertainty](NOVA69_EFFECTS.svg)

Intervals resample whole blocks 4,000 times, averaging paired differences across training seeds inside each block first. They describe variation over this scheduled mixture conditional on two fitted seeds. They do not estimate variation over future training runs. These are exploratory, unadjusted comparisons. The primary decision remains fixed.

| Follow-up system | 6401 % | 6413 % | Direct | Initial | Random 72 | Forced | Repair | Active | Perfect runs 6401 / 6413 | Active Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Moments20 | 72.24 | 72.13 | 68.26 | 67.78 | **74.68** | 68.95 | 72.78 | **72.18** | 1077 / 1078 | .17690 |
| Grown50 | 72.20 | 71.95 | 68.24 | 67.75 | 74.64 | 69.01 | 72.73 | 72.08 | 1075 / 1073 | .17759 |
| Continue20 | 71.49 | 71.80 | 66.89 | 66.36 | 72.64 | 68.87 | 72.22 | 71.65 | 1007 / 1073 | .17771 |
| Twin50 | 71.48 | 71.78 | 66.90 | 66.39 | 72.70 | 68.93 | 72.25 | 71.63 | 1007 / 1064 | .17765 |
| Scratch50 | 71.53 | 71.43 | 66.90 | 66.02 | 72.57 | 68.90 | 72.22 | 71.48 | 1004 / 1067 | .17687 |
| Compact | 71.16 | 71.34 | 66.78 | 65.62 | 72.31 | 68.96 | 72.21 | 71.25 | 987 / 1003 | .17544 |
| Symbolic | 70.45 | 70.45 | — | 62.91 | 69.32 | 67.74 | 70.79 | 70.45 | **1271 / 1270** | .18583 |
| Halfway parent | 71.48 | 71.98 | 66.96 | 66.27 | 72.67 | 69.16 | 72.42 | 71.73 | 1036 / 1020 | .17541 |

Moments20 beat Continue20 by 0.539 points [0.335, 0.736]. The two seed estimates were +0.749 and +0.330. Depth alone gave −0.014 [−0.090, 0.066]. Grown50 beat symbolic by 1.625 [1.205, 2.052] on bits while solving fewer whole tasks. Scratch50 beat Compact by 0.231 [0.072, 0.388] with a second-seed interval crossing zero. There is evidence for a small conditional gain. There is no reliable depth law.

Bayes, five neighbors and the constant scored 57.73%, 57.74% and 53.88%. Shuffled Grown50 scored 51.76%. Block 232 alone, 5% noise, gave Moments20 83.45%, symbolic 83.17%, Grown50 82.24%, Compact 81.32% and Continue20 79.12%. It contributes to the audit and its own table only.

| Follow-up label | Symbolic | Compact | Continue20 | Moments20 | Grown50 | Grown random |
|---|---:|---:|---:|---:|---:|---:|
| Branch | 77.58 | 77.37 | 78.46 | 78.67 | 78.66 | 82.72 |
| Reuse | 76.11 | 77.27 | 77.09 | 77.59 | 77.46 | 80.41 |
| Reuse16 | 74.37 | 75.91 | 76.43 | 76.82 | 76.85 | 80.33 |
| Cascade | 59.28 | 58.98 | 59.83 | 60.16 | 60.23 | 61.46 |
| Three-way parity | 68.08 | 68.11 | 68.06 | 71.03 | 70.77 | 70.41 |
| Copied column | 78.50 | 77.62 | 78.48 | 78.44 | 78.51 | **92.72** |
| Noise | 75.59 | 77.00 | 77.52 | 77.72 | 77.47 | 81.10 |
| Wide | 75.17 | 76.63 | 76.86 | 77.62 | 77.36 | 80.35 |
| Majority of differences | 55.00 | 58.51 | 59.04 | 59.47 | 59.19 | 61.62 |
| Four-way parity | 59.52 | 60.12 | 59.86 | 60.13 | 60.09 | **50.25** |
| Heavy | 75.76 | 76.23 | 76.47 | 76.39 | 76.23 | 79.71 |

| Width | Symbolic | Compact | Continue20 | Moments20 | Grown50 | Grown random |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 73.44 | 74.46 | 74.64 | 75.44 | 75.32 | 78.14 |
| 32 | 70.49 | 71.32 | 71.78 | 72.22 | 72.36 | 74.66 |
| 48 | 69.48 | 70.63 | 71.13 | 71.45 | 71.37 | 73.80 |
| 64 | 68.40 | 68.59 | 69.04 | 69.63 | 69.26 | 71.98 |

These are marginal rates. The width schedule rotates task labels, so the width slope also reflects the realized mix.

## A single wrong label can invent a cause

![Accuracy by corruption rate for active and passive Grown50](NOVA69_NOISE.svg)

If two rows differ in just one irrelevant bit, their true answers agree. Independent flips with probability p make the observed answers disagree with probability 2p(1−p). At p = .15 that is 25.5%. Searching specifically for disagreements further selects misleading pairs. The table counts witnesses outside the known generating support, including redundant distractors. This is a judge-only measurement.

| Label noise | Worlds | Grown active | Random | Active − random, 95% interval | Forced | False / all witnesses | Harmful / accepted revisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0% | 1,034 | 90.97 | 87.71 | +3.26 [2.61, 3.88] | 93.78 | 0 / 2,701 | 23 / 814 |
| 5% | 1,012 | 83.10 | 85.49 | −2.39 [−3.13, −1.60] | 78.30 | 3,834 / 6,132 | 48 / 560 |
| 15% | 1,012 | 71.26 | 77.14 | −5.88 [−6.61, −5.17] | 64.03 | 5,129 / 7,071 | 101 / 474 |
| 25% | 1,012 | 59.43 | 63.99 | −4.56 [−5.36, −3.75] | 55.27 | 5,827 / 7,331 | 156 / 469 |
| 30% | 1,012 | 55.21 | 58.61 | −3.40 [−3.98, −2.82] | 53.12 | 6,020 / 7,388 | 185 / 474 |

Case 680000600, seed 6401, depended on inputs 0, 1 and 6. The investigator implicated 13, 12, 9, 2, 11 and 1. The forced program fell from 64 to 30 correct. Repair restored 64. In cascade case 680000300 the repair improved 33 to 43, yet a 4–4 tie on audit errors kept the inferior program. These failures need different fixes.

### What the audit protects and what it costs

Counts below are **policy runs**, two per common world. Harm means fewer correct test bits than the incumbent. Imperfect means at least one test error after acceptance and includes improvements. Missed gains are rejected candidates that would have improved. These retrospective labels cannot be used to make the decision.

| Follow-up policy | Accepted /10,164 | Improved | Harmed | Imperfect accepted | Missed gains |
|---|---:|---:|---:|---:|---:|
| Symbolic | 3,463 | 2,833 | 558 | 2,204 | 2,455 |
| Compact | 3,050 | 2,510 | 478 | 1,870 | 2,637 |
| Continue20 | 3,001 | 2,411 | 513 | 1,855 | 2,677 |
| Moments20 | 2,798 | 2,229 | 500 | 1,796 | 2,751 |
| Grown50 | 2,791 | 2,211 | 513 | 1,781 | 2,766 |

On the primary panel Grown50 accepted 56 of 176 proposals, improved 53, harmed three and missed 30 gains. The unconditional repair did 2.54 points better. Across follow-ups that advantage shrank to 0.657 [0.393, 0.925]. At 30% noise audit did slightly better. Blindly accepting all changes would be a poor universal rule.

For each stored table I also checked true functional equality. Every essential variable must be present. Once present, the judge can enumerate all selected addresses, at most 64, even at width 64. Of Grown50's 2,148 perfect follow-up runs, 2,142 were globally correct. Symbolic had 2,537 globally correct out of 2,541 perfect. In 7,158 runs Grown50 omitted an essential input. Unseen addresses accounted for 12,442 errors in 24,693 queries. With 181,647 errors overall, empty cells alone cannot explain the problem.

### Reliability changes with the environment

Risk is the error rate among answers kept. Confidence is max(p, 1−p) from the selected table. The .82 row uses the actual check-cost rule min(p, 1−p) ≤ .18, including its floating-point boundary.

| Grown50 cutoff | Primary coverage | Primary risk | Follow-up coverage | Follow-up risk | Follow-up mean confidence |
|---|---:|---:|---:|---:|---:|
| All | 100% | 11.46% | 100% | 27.92% | 76.86% |
| .70 | 86.07% | 5.99% | 66.04% | 18.25% | 86.38% |
| .82 | 73.62% | 3.11% | 45.89% | 11.86% | 91.18% |
| .90 | 56.38% | 1.20% | 31.15% | 8.06% | 93.86% |
| .95 | 20.63% | 1.08% | 11.51% | 5.51% | 96.32% |

At the operating threshold, primary mean confidence was 92.08% against 96.89% accuracy. Follow-up confidence exceeded accuracy by 3.04 points. The table smooths labels within a selected cell while ignoring uncertainty over which variables belong there. A low risk on the easier mixture offers no guarantee under shift. Brier mixes calibration and separation. Following the distinction in [Guo et al.](https://arxiv.org/abs/1706.04599), report confidence against realized correctness separately. No test-set calibration was fitted.

### Context and composition

Four shared returning-context streams contribute 160 predictions in the first 20 steps of two unannounced returns per stream. Four composition tasks contribute 256 answers. Each primitive received 64 additional labeled examples before fitting the composition. Shuffling breaks feature alignment. Direct here means inducing a program from the raw variables.

| Model | One slot /160 | Four slots /160 | Direct /256 | Reused /256 | Shuffled /256 |
|---|---:|---:|---:|---:|---:|
| Symbolic | 78 | 87 | 181 | 190 | 123 |
| Compact | 74 | 111, 109 | 225 | 251 | 114, 133 |
| Parent20 | 74 | 109 | 225 | 251 | 133 |
| Continue20 | 74 | 109, 111 | 225 | 251 | 133 |
| Twin50 | 74 | 109, 111 | 225 | 251 | 133, 114 |
| Moments20 | 74 | 111, 109 | 223, 230 | 251 | 133, 104 |
| Grown50 | 74 | 109 | 223 | 251 | 133, 104 |
| Scratch50 | 74, 76 | 109, 111 | 225, 197 | 251 | 133 |

Pairs list 6401 then 6413. Identical totals appear once. These small primary-only summaries favor keeping memory and taught features. No depth advantage appears. The archive lacks full stream transcripts for independent step-by-step rescoring. Composition and memory were not rerun in every follow-up.

## DIA-69 | Do the weights matter?

[Protocol](DIA69_PLAN.md) · [Implementation](../../tools/nova_contribution.py)

Two new blocks, 80 common worlds, 5,120 answers per policy. Width 16, five equally weighted families, clean or 15% flip probability. The question budgets and test rows match across **all** arms, including both training seeds. No training. Each compact initialization is an exact reconstruction frozen before learning. A fixed random permutation per world reassigns relevance logits across variables at every call. A simple statistic uses absolute centered feature-label covariance times √n minus two. Zero logits reproduced the pure symbolic programs, purchases, scores and decisions exactly.

| Investigator | Active % | Perfect /80 | Direct % | Clean active % | Noisy active % |
|---|---:|---:|---:|---:|---:|
| Symbolic or zero | 76.60 | 24 | — | 90.23 | 62.97 |
| Marginal statistic | 74.10 | 22 | — | 87.07 | 61.13 |
| Frozen Compact 6401 | 74.30 | 23 | 59.08 | 90.16 | 58.44 |
| Frozen Compact 6413 | 75.80 | 22 | 58.36 | 88.83 | 62.77 |
| Shuffled Compact 6401 | 74.86 | 25 | — | 90.98 | 58.75 |
| Shuffled Compact 6413 | 75.21 | 24 | — | 91.41 | 59.02 |
| Trained Compact 6401 | 74.84 | 23 | 63.20 | 89.96 | 59.73 |
| Trained Compact 6413 | 74.75 | 22 | 63.32 | 88.67 | 60.82 |
| Grown50 6401 | 78.59 | 26 | 70.18 | 89.10 | 68.09 |
| Grown50 6413 | 77.13 | 23 | 69.63 | 87.62 | 66.64 |

| Trained contrast | Different question sequences /80 | Different serialized tables /80 | Flipped answers /5,120 | Changed check flags | Paired gain [95%] |
|---|---:|---:|---:|---:|---:|
| Compact − own initial, 6401 | 74 | 64 | 878 | 658 | +0.55 [−1.91, 2.97] |
| Compact − own initial, 6413 | 71 | 60 | 820 | 847 | −1.05 [−4.20, 1.88] |
| Compact − symbolic, 6401 | 70 | 55 | 718 | 746 | −1.76 [−4.82, 1.07] |
| Compact − symbolic, 6413 | 69 | 56 | 779 | 770 | −1.86 [−5.08, 0.98] |
| Grown50 − symbolic, 6401 | 74 | 63 | 796 | 912 | +1.99 [−1.37, 5.33] |
| Grown50 − symbolic, 6413 | 73 | 60 | 743 | 936 | +0.53 [−2.48, 3.32] |

**Dependence is clear. Benefit failed the registered criterion.** A table difference includes counts or wire order, so answer flips are the stronger behavioral test. The intervals use 4,000 paired task resamples. Even the larger model lost to symbolic in one block per seed. A same-shape untrained 50M active control was outside this bounded screen. For the large checkpoint, use the paired training arms and these separately measured lesions.

### Why representation beats size here

On all 64 six-bit inputs, consider parity of the first three inputs versus the last three. With balanced independent bits every lower-order correlation with either label cancels. The 14-feature tensors were identical, as were both compact models' logits. Third-order features differed by up to 8 and the two trained Grown50 models changed logits by up to 12.05 and 15.04. For parity of the first four versus last four inputs **both** feature sets and all tested logits were identical. For any deterministic network f, E₁ = E₂ implies f(E₁) = f(E₂). More layers after that compression cannot identify which support generated the observations. This proof concerns the relevance path. Direct prediction and symbolic search also access the original observations.

| Frozen primary probe | 6401 direct hits /5,632 | 6413 direct hits /5,632 | Exact top-k support /88, by seed |
|---|---:|---:|---:|
| Continue20 | 4,343 | 4,367 | 34, 25 |
| Moments20 | 4,591 | 4,558 | 38, 29 |
| Grown50 intact | 4,596 | 4,563 | 40, 30 |
| Grown50 bypass all twin blocks | 4,586 | 4,560 | 40, 31 |
| Grown50 omit third-order projection | 4,321 | 4,307 | 34, 29 |

Only the judge knows k. Lesions skip one path while keeping the rest frozen. They can cause distribution shift. The matched training contrasts are independent evidence about the same mechanism. The parameter hashes were unchanged. Among common follow-up runs, Moments20 and Grown50 differed on 1,076 question sequences, 1,129 serialized programs and 18,389 of 650,496 executed bits. Identical outputs are common, but the systems are distinguishable.

A diagnostic table given the true support and only the initial 48 observations got 4,536/5,120 (88.59%). Even correct inputs leave noisy counts and empty addresses. A separate complete noiseless table represented all 80 functions exactly. The six-wire limit fits these targets by construction. This does not establish sufficient expressivity for larger rules.

### Separate the cost of verification from the quality of questions

On DIA-69's 15% noise subset, Grown50 active scored 68.09% and 66.64%. Giving the same gate 12 random rows instead yielded 66.25% and 62.62%. Giving a passive fit all 24 rows yielded 70.82% and 65.39%. Pooling all active and audit rows and fitting from scratch reached 73.12% and 69.84%, yet fell to 80.78% and 79.88% on clean cases versus 89.10% and 87.62% active. Thus the archive's passive advantage combines question quality, forced choices, and how the verification labels are used. It cannot be attributed entirely to active sampling.

## DIA-69B | Use the labels after the vote

[Protocol](DIA69B_PLAN.md) · [Implementation](../../tools/nova_refit.py)

A rejected revision leaves the original 48-example table untouched. An accepted one uses 60 labels. **Keep the winning ordered inputs and update only their table using all 72 labels.** For each occupied address with n examples and c positive labels, predict (c + ½)/(n + 1). Unseen addresses retain the original nearest-cell interpolation. Once used, audit data cannot certify this new table. Score it only on the separate test rows.

Retrospective Grown50 rose from 88.54 to 88.96% primary and 72.08 to 73.26% follow-up. There were 1,629 improved and 914 worsened follow-up runs. At 15% noise it reached 73.02%, still behind random at 77.14%. Symbolic primary slipped from 89.97 to 89.90%.

Two new blocks supplied 240 more worlds, balanced over the same five families and 0%, 15%, 30% noise. Each policy answered 15,360 times. The intervention adds one small table rebuild and zero questions.

| Policy | Original | Refit 60 | Refit 72 | Change [95%] | Perfect before → after | Passive 72 | Repair then refit 72 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compact 6401 | 66.88 | 67.55 | 68.13 | +1.25 [0.70, 1.86] | 40 → 43 | 64.79 | 69.03 |
| Compact 6413 | 67.07 | 67.54 | 67.88 | +0.81 [0.31, 1.33] | 41 → 44 | 64.47 | 69.08 |
| Symbolic | 66.32 | 66.62 | 67.34 | +1.02 [0.57, 1.50] | 44 → 46 | 61.30 | 69.46 |

Both compact seeds met the development rule. Gains in block one were 1.77 and 1.59 points. Block two gave 0.73 and **0.026**. Brier fell from .1967 to .1895 and .1992 to .1917. At 15% noise the refits reached 60.55% and 60.74% while passive got 66.15% and 66.04%. The ungated repaired refit was stronger overall and warrants a prospective comparison. Keep refitting experimental. No deployed policy or benchmark changed.

## Training, cost and unresolved causes

![Second-phase loss samples](NOVA69_LOSS.svg)

Curves nearly coincide within each pair. Losses are individual training minibatches. The 256-step stride always catches the same observation count (32) and rotates widths. Below are the first and last 16 logged samples averaged within each job. Time is recorded fit seconds including end checks and excluding early restart tests. Peaks are PyTorch allocated memory rounded to MiB. Children also require the shared parent.

| Arm | Width × base blocks | Extras | Loss 6401 | Loss 6413 | Seconds by seed | Peak MiB |
|---|---|---|---|---|---:|---:|
| Compact | 48 × 3 | — | .508 → .487 | .522 → .462 | 526, 526 | 71 |
| Parent20 | 496 × 10 | — | .511 → .486 | .531 → .467 | 597, 598 | 527 |
| Continue20 | 496 × 10 | — | .497 → .486 | .470 → .460 | 596, 601 | 525 |
| Moments20 | 496 × 10 | third order | .486 → .463 | .459 → .431 | 628, 631 | 525 |
| Twin50 | 496 × 10 | 15 twins | .498 → .486 | .470 → .460 | 1,981, 1,968 | 1,205 |
| Grown50 | 496 × 10 | both | .485 → .464 | .459 → .432 | 1,910, 1,906 | 1,205 |
| Scratch50 | 624 × 16 | — | .518 → .486 | .524 → .459 | 2,404, 2,455 | 1,227 |

**Stability.** All 1,188 logged losses were finite with complete cursors. All fits reported full preflight parameter reachability. Maximum microbatch gradient difference was below 5 × 10⁻⁷. Training clipped global gradient norm at 1 and raised on nonfinite norms. There is no longitudinal gradient or clip-frequency log. L01 tests a small fixture. Useful signal through every layer remains unverified.

**Compute.** Two Tesla T4 lanes completed in 18,928.15 scheduled seconds. Fit time summed to 17,329 seconds across lanes. Each primary panel took about 175 seconds including auxiliaries. Moments20 adds 1,984 weights but triple statistics cost O(nd³) work versus O(nd²) for ordinary evidence. Dense work is roughly 8dw² times the sum of base and twin block counts, excluding statistics and small layers. At 16 input columns this gives about 0.88M multiply-accumulates for Compact and 787M for Grown50 per forward. Search calls the network repeatedly. In single-thread CPU DIA-69 the 80 proposals and repairs per arm took about 1.49 seconds symbolic, 2.38 Compact and 38.5–38.7 Grown50. Timings exclude scoring and loading. Numeric adapter timings are separate in the evidence.

**Distribution.** Training uses 6, 8 or 10 columns, 24–64 observations, seven supplied rule types, up to four relevant inputs and corruption below 18%. A fresh CPU draw of 192 training-style histories (seed 6971) gave 2,132–2,141 correct of 2,304 across all checkpoints. Sampling with replacement repeated 507 query rows within support. Grown50 6401 got 488 of those and 1,650 of 1,797 unseen rows correct. No primary query repeated its support. This suggests saturation on familiar tasks. Memorization of common templates remains possible. Training batches were not retained for an exact overlap scan.

**Optimization.** AdamW used weight decay .01, 256-step warm-up and cosine decay to one quarter per phase. Peak rates were .0012 for Compact and .00016 otherwise. The halfway parent was competitive. Phase two lowered sampled loss without a reliable primary gain. A rate sweep, longer training and an objective rewarding final decisions remain untested. The matched comparison controls examples, not FLOPs. No new training was launched.

## Reproduction and custody

The unchanged 3,236,442,212-byte ZIP passed streaming SHA-256 checks for all 5,731 listed entries with no duplicates or extras beyond the inventory. The Lite notebook payload hashes to `6825e1902326870e725bbba69ab5f626a963aaaf59926275614faa956d9c9a2a`. Its recorded base `19087b2f` predates packaging commit `0688f6e5`. Eleven modules matched the local syntax trees after removing docstrings as the Lite builder does. All 14 embedded model and training snapshots, handoff checkpoint bytes, tensor digests, shapes, counts, job tags and plan identities checked out. This verifies consistency with the delivered source. There is no independent archive signature.

Windows initialization first disagreed with Kaggle for newly sampled layers. Reconstructing the uniform transform with one final float32 rounding reproduced **all 14 initial hashes**, including growth on each archived parent. The emulation is scoped to the audit. The source run checked exact initial logits after expansion, early next-step loss and model-plus-optimizer hash after restart, and a cold reload. All 14 parity records are present at local step two. Final weights are weights-only. No retained restart snapshots permit a new optimizer replay or an arbitrary mid-run continuity claim.

### Why G01 failed

The [orchestrator](../../tools/nova_session.py) passes `fit["updates"]` for attempted and successful updates. The [trainer](../../tools/nova_gpu.py) records end minus begin. Both a reporting error and a real halfway cohort are present.

| Per seed | Local updates | Inherited | Lifetime | Histories at batch 64 |
|---|---:|---:|---:|---:|
| Parent20 | 16,896 | 0 | 16,896 | 1,081,344 |
| Continue20, Moments20, Twin50, Grown50 | 16,896 | 16,896 | 33,792 | 2,162,688 |
| Compact, Scratch50 | 33,792 | 0 | 33,792 | 2,162,688 |

Full lineages traverse indices 0–33,791 on a stateless stream shared within each seed. Child optimizers start fresh at 16,896. Independent fits reset AdamW there too. New parameters receive only second-phase updates. The parity probe repeats an update after rollback and the pilot is discarded. G01 here compares retained training trajectories. Physical attempts including retries were never logged separately. Attempted counts are inferred under the source's no-skipped-step assumption. No unequal effective histories were found among full-budget lineages.

| GAUNTLET v4 scope | PASS | FAIL | NOT_APPLICABLE | ADAPTER_ERROR | Coverage and warnings |
|---|---:|---:|---:|---:|---|
| Stage 0 per fit and pilot | 8 | 0 | 2 | 0 | 8/10 measured. A01 and L02 unavailable |
| Stage 1 per fit | 4 | 0 | 10 | 0 | 4/14 measured. Zero cognitive, seven cognitive unavailable |
| Stage 2 original and replay | 1 | 1 | 2 | 0 | 2/4 measured. G01 failed. Empty warnings list |
| Lifetime counts, still mixed | 1 | 1 | 2 | 0 | 2/4 measured. G01 failed |
| Two halfway parents alone | 2 | 0 | 2 | 0 | 2/4 measured. Empty warnings list |
| Twelve full lineages alone | 2 | 0 | 2 | 0 | 2/4 measured. Empty warnings list |

Stage 0 used an XOR fixture, separate IVIL-ARCH05 temporal isolation and real-model gradient checks. A01 expects token logits and L02 needs a weighted-loss hook. Stage 1 passed I01, I02, E01 and E02. I03, A03, A04 and C01–C07 were unavailable. Saved stage 0/1 cards lack top-level warning lists. Coverage above is reconstructed from verdicts. G02 passed on exact outcomes, G03 lacked shared cognition scores and G04 lacked sealed cases. The corrected cohorts are diagnostic replays with unchanged Gauntlet rules. The original failure remains in the ZIP. No adapter errors appeared.

Local Palantiri Level 10 boot, Gauntlet selfcheck and calibrations (28 v4 testers and 36 IVIL probes) passed. The quick T0 archive check passed I01 and I02. I08 and I09 were observational. Strict verification succeeded but explicitly lacked primary predictions. It cannot certify behavior or lineage. No sealed confirmation, third training seed, full IVIL capability suite or certified scientific campaign bundle is claimed.

### Independent checks and limits

- Rebuilt all 465 results, 11 family panels per job, 58 policy score aggregates, paired comparisons, exact ledgers and both indexes. One nearest-neighbor Brier rounding discrepancy disappeared with compensated summation. The audit regenerated inputs, noisy labels and purchased replies, checked disjointness, recomputed clean targets and executed **82,896 selected programs** on 64 queries each. It checked decisions against archived candidate scores and selected audit errors. Unselected tables and most individual baseline probabilities are absent. Their scores were aggregated from receipts.
- Cold CPU inference reproduced every primary direct per-world correct count for all 14 checkpoints. Direct probability arrays are absent. A separate recheck reproduced every fresh active table's predictions and independently recomputed all fresh 72-label refit scores.
- Matched seeds shared the hidden inputs and initial evidence. The generator rejects the union of each lane's purchases before drawing later rows. Seven of 88 primary and 48 of 5,082 shared follow-up query sets differ across lanes. Audit sets differ in 0 and 16, passive sets in 1 and 27. Within each lane the same queries serve all policies. Restricting to identical query sets leaves symbolic ahead of Grown50 on 81 primary worlds (90.82 vs 89.59%) and Moments20 ahead of Grown50 on 5,034 follow-ups (72.01 vs 71.91%). This also explains how the deterministic symbolic control got different aggregate scores.
- Training and evaluation use distinct generator seeds. Related templates, repeated worlds, two trained seeds and exploratory multiple contrasts limit conclusions. No benchmark, checkpoint or notebook changed.

### Run locally

Use the repository root, Python 3.11, PyTorch 2.11, NumPy and one CPU thread. The audit never imports the embedded payload. The summary command regenerates the curated JSON including local timing fields. Graphics generation writes three SVGs.

```powershell
$python = '../.venv-cuda/Scripts/python.exe'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$archive = '../../NOVA_RESUME.zip'
$out = '../Nova69-replay'
New-Item -ItemType Directory -Path $out -ErrorAction Stop
& $python -c "from pathlib import Path; from tools.nova_offline import boot; boot(Path('../Nova69-replay/platform'))"
if ($LASTEXITCODE) { throw 'Platform checks failed' }
foreach ($name in 'custody','receipts','probe','contribution','refit','recheck','summary') {
    & $python -m "tools.nova_$name" $archive $out
    if ($LASTEXITCODE) { throw $name }
}
& $python -m tools.nova_figures
& ../.venv/Scripts/python.exe -m pytest -q tests/test_nova.py tests/test_nova69.py
```

Raw logs, cases, comparisons and the full per-seed × family × width × noise × policy cross-tab are in `../Nova69-20261231` on the original workstation. The archived `stage2.json` and `GAUNTLET_GPU_SCORECARD.md` and `.json` are in `as_exported/stage2` there and in the ZIP. Replays have their own `original`, `lifetime_mixed`, `half` and `full` directories.

## Next experiment

**DIA-70 should test which observations survive compression.** Use the six-bit collisions as a diagnostic, then unseen sparse histories. Compare Moments20 with a compact encoder that preserves row identity long enough to exchange messages between observations and variables. [Deep Sets](https://arxiv.org/abs/1703.06114) motivates permutation symmetry. [Set Transformer](https://arxiv.org/abs/1810.00825) suggests learning interactions before pooling. Keep the same direct readout and symbolic search first. Measure support recovery, direct bits, questions, final solutions and total computation separately. Hold out entire rule structures. A richer encoder should beat fixed moments on clean four-way interactions and noisy changing supports before further scaling.

Separately compare keeping the gate, refitting after it, and always refitting the repair with identical purchases. Include independent versus source-correlated errors and a passive option. Account explicitly for reuse of audit labels. If the neural path improves estimates yet still cannot propose missing structure, a later program-generator study can borrow the separation of learned proposals and executable abstractions from [DreamCoder](https://arxiv.org/abs/2006.08381). No claim about that architecture follows from these results.
