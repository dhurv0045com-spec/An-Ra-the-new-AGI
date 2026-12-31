# Xavier 19 | Experiment review

**Keep 20M uniform replay as the development baseline. Keep Xavier 18 shared for noisy transfer.** The most promising result is a learned one-step graph operation that can be repeated reliably. The most urgent problem is that the model confidently answers unfamiliar combinations incorrectly. The next experiment should test whether it can choose and verify its own sequence of actions.

## What completed

The 133-entry results archive passed integrity checks. The plan, six common training runs, 18 post-split results, stage checks, recorded cold reloads, per-case masks and three distinct evidence purchases per history agree. Each Tesla T4 logged 19,440 seconds of training loops including batch preparation. Together they logged 10.80 GPU-hours. This excludes setup, evaluation and checkpoint time. All three policies within each size and seed shared the same foundation. The 18 final models came from six independent training starts.

The source digest of the local runtime matches the archive plan. I recomputed the summary and replay coverage from the records and independently regenerated test inputs for the simple baselines. The archive contains metrics only. The training program recorded cold reload agreement on the skills tests. Independent inference with the trained weights remains unverified. Preserve the 18 final and six common .pt files separately in Kaggle output. For a quick diagnostic, start with x19-20-1913/uniform.pt and its common.pt. This was the highest observed standard score at 75.86%, selected on an open test.

## The six policies

All scores are percentages averaged over seeds 1901, 1913 and 1931. Old covers native transfer, logic, binding, graph and strings. New covers causal inference, tools, command execution, shift and source trust. Balanced gives each of those ten standard panels equal weight. It is a descriptive score for this review. It excludes stress tests. Lost counts previously correct answers that became wrong among 640 old cases, averaged over seeds.

| Size | Policy | Old before | Old after | New after | Balanced | Lost | Tool goals |
|---|---|---:|---:|---:|---:|---:|---:|
| 20M | New only | 68.91 | 13.07 | 85.00 | 49.04 | 358.3 | 2.08 |
| 20M | Uniform | 68.91 | 66.30 | 82.03 | **74.17** | 31.0 | **2.34** |
| 20M | Adaptive | 68.91 | 43.59 | 83.23 | 63.41 | 170.7 | 1.30 |
| 50M | New only | 46.30 | 14.90 | 77.14 | 46.02 | 203.7 | 0.78 |
| 50M | Uniform | 46.30 | 42.81 | 75.00 | 58.91 | 30.7 | 1.30 |
| 50M | Adaptive | 46.30 | 39.17 | 74.69 | 56.93 | 53.3 | 1.30 |

Uniform replay gave up 2.97 points of new-task performance against new-only training at 20M while protecting 53.23 points on old tasks. Its balanced score won across all three 20M seeds (72.66%, 75.86%, 73.98%). Old accuracy still fell by 2.60 points. Newly correct answers partially offset 31 lost answers per run. Claims of no forgetting would overstate this result.

The 20,158,754-parameter model averaged 88,943 updates along a training path. The 50,100,386-parameter model averaged 32,628. The smaller model had 2.73 times the updates at the same time budget. The size comparison answers which configuration worked best within this budget. It leaves equal-update scaling unresolved.

## Replay scheduling defect

Each replay policy spends one update in four on old skills. Uniform uses 48 fresh examples. Adaptive uses 24 fresh and 24 sampled from a rolling bank of 256 high-loss examples per domain. Adaptive also redirects every other cycle toward a low-scoring domain. This changes coverage and freshness together.

In runtime/train19.py, graph is old domain index 3. Its uniform replay turns occur at t = 15 + 20j. In all six runs the recorded adaptive graph count equals the mandatory turns at t = 15 + 40j. No additional graph turns were selected. In runtime/tasks19.py, a graph batch has depth two only when (seed // 4) % 4 equals zero. The replay seed offset is divisible by 16. For adaptive graph turns the expression alternates between 3 and 1. The standard evaluation seed 770000003 always selects depth two.

| Fresh graph replay | Two-hop batches | Total batches |
|---|---:|---:|
| 20M uniform | 1,313 | 5,249 |
| 20M adaptive | 0 | 2,625 |
| 50M uniform | 480 | 1,917 |
| 50M adaptive | 0 | 959 |

Common training and bank samples can still contain two-hop cases. The defect affects fresh generation after the split. At 20M the standard graph scores were 91.67% uniform and 0.52% adaptive. Graph contributes 18.23 of the 22.71 points separating their old-task averages, or 80.3%. Excluding graph leaves 59.96% versus 54.36%. This decomposition cannot establish the effect of fixing the schedule. The 50M uniform model also got 0% on graph despite receiving two-hop batches.

**Correction to test.** Use a separate graph counter per policy, choose depth two every fourth graph batch and pass depth explicitly to world(). Save counters on resume. A dry run in analyze.py gives 654 fresh depth-two batches for 20M adaptive and 239 for 50M adaptive across the three seeds. These are coverage predictions. No corrected model was trained. In the next comparison separate the effects of the memory bank and domain selection using a two-by-two design. Match total old updates and log fresh and bank exposure by depth.

## What the 20M uniform model can do

| Probe | Result | Interpretation |
|---|---|---|
| Graph | 100% one hop, 3.65% direct at 12 hops, 100% with a 12-step loop | Repeatable local operation. The evaluator supplies the number of steps and feeds the output back. This is an opportunity to train a controller. |
| Commands | 100% one command, 2.34% three commands | These are four symbolic operations modulo 16. At confidence at least 0.8 the model accepted all 384 three-command predictions and got 9 right. The same 128 inputs appear across seeds. This cannot establish conversational skill. |
| Tools | 40.62% standard first action, 59.90% stress first action, 2.34% goal reached | Four synthetic bit toggles. Always choosing tool zero scores 43.75% and 74.22% on those first-action labels. All six policy means fall below that stress baseline. |
| Source reversal | 95.05% with feedback, 26.56% with four recent outcomes hidden | The model uses recent evidence. Selecting the source with the best last four outcomes gets 96.88% on these inputs. |
| Causal | 100% with interventions and paired flips, 48.96% with interventions hidden | Evidence matters. A single intervention also identifies the answer perfectly in this two-candidate task. |
| Strings | 98.44% standard, 10.94% changed symbol classes | Weak extrapolation to a new transformation. |
| Binding | 100% standard, 19.27% stress | Stress changes both overwrite frequency and depth. Separate them before attributing the drop. |
| Logic and shift | 17.97% and 79.17% standard, 0.52% and 0% stress | The stress tests change width and rule together. Measure both bitwise and whole-output accuracy. |

**Tool baseline.** I reconstructed each of the 128 stress worlds from the pinned generator and enumerated all 64 three-action sequences using only the displayed before and after states. A goal counts at the start or after any action, as in the evaluator. Uniform random actions with replacement reach 9.89% of goals in expectation. Sampling three different tools reaches 25.46%. All 128 are solvable. The model learned a weak proxy for success. The training target rewards the first index in a canonical shortest subset and can penalize equally valid orders. There are no desktop or real-world computer tasks in this benchmark.

**Useful component.** Disabling the learned relation path at inference reduced standard graph accuracy from 91.67% to 11.20%, strings from 98.44% to 0.78%, and shift from 79.17% to 0%. Tool first-action accuracy moved from 40.62% to 41.67%. This measures reliance on that path. A retrained ablation is still needed to assign the gain to the architecture.

## Matched transfer comparison

These percentages use exact eight-bit answers on rare, third and alternating histories. Each method buys three pieces of evidence. Fixed uses the first three, random samples three distinct questions and active chooses questions from the model's predictions. The earlier local comparison supplies Xavier 17 rehearsal and Xavier 18 shared. All 18 solver reference vectors matched across six panels and three noise levels. These are system comparisons. Xavier 18 includes an explicit permutation solver and Xavier 19 uses a learned direct predictor. Training recipes differ.

| Noise | X17 rehearsal | X18 solver | X18 shared | X19 uniform fixed | X19 random | X19 active |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 52.79 | 72.92 | 73.34 | 19.55 | 20.69 | 24.22 |
| 15% | 15.63 | 39.84 | 42.26 | 9.72 | 11.35 | 11.97 |
| 30% | 5.91 | 19.11 | 20.63 | 5.26 | 6.42 | 6.41 |

With 15% noise the fixed-policy deficit to Xavier 18 shared is 32.54 points (95% paired interval 29.95 to 35.10). Active minus random is +3.53 points with clean evidence (2.25 to 4.83), +0.62 at 15% noise (−0.58 to 1.82) and −0.01 at 30% (−0.88 to 0.84). Only the clean gain is clear here. Intervals resample 128 histories separately in each of three panels 10,000 times, keeping each history's eight queries together and averaging seeds first. They measure case uncertainty conditional on the trained models. Three seeds and open evaluation limit broader conclusions.

## Next experiment in priority order

1. **Repair measurement before scaling.** Decouple difficulty from the global step. Test each depth and width explicitly with multiple independent evaluation seeds. Verify coverage after restart. Reserve a separate set for final scoring and retain older per-case outcomes.
2. **Train for goal completion.** Start with 20M uniform. Supervise all valid next moves from the observed effects, predict the successor state, replan from the observed result and learn when to stop. Train on short trajectories. Hold out longer ones and shuffled tool identities. Compare against random, random without replacement and explicit search. Require the paired lower bound to beat the strongest random policy on new worlds.
3. **Make mistakes visible.** Evaluate calibrated confidence, coverage and accepted error on unseen command chains. Train on failed rollouts with feedback and score recovery after a wrong action. Test a learned graph stopping rule without supplying the hop count as a loop bound.
4. **Restore noisy transfer.** Compare the pure learner, the Xavier 18 solver, solver distillation and a confidence-gated hybrid at equal evidence cost. Keep the solver visible in reporting. Target the prior 42.26% at 15% noise on the matched panel, then confirm on unseen histories. Require active selection to beat random under noise.
5. **Protect prior skills.** Compare corrected replay variants on identical initial weights, match updates, track both gains and losses and inspect the worst domain. Only then compare 50M at matched updates and report time separately. Use the same unseen probes across all candidates.

## Reproduction

Run python analyze.py PATH_TO_XAVIER19_RESULTS.zip with NumPy. The bundled matched_history.json contains the relevant vectors from Xavier17/verified-comparison/matched.json. Use python baselines.py in the original analysis19 directory with PyTorch and the matching Xavier19/runtime source. The latter checks the source digest before generating cases. No code is loaded from the result archive. The CSV files use fractions for accuracy and integer counts for cases. The matched comparison in audit.json uses percentages. The original results and training source remain unchanged.
