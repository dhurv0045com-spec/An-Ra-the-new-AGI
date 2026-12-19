# V9.2 | What survived testing

15 December 2026 · Owner Kaggle run · [Registered decisions](../../research/v92/README.md) · [All arms and seeds](metrics.json)

**Keep the shared Value head as the cost baseline. Reject this split implementation.** Balancing answer frequencies together with weighting digits improved composition at S20 on all three seeds. Test that intervention with Value next. The finite operator study also shows a large benefit from prior training, but its strongest apparent mechanism result survived a deliberately broken control. No promotion.

## What ran

The FULL archive contains all 102 registered fits, 145,920 updates and 102 matching final weight hashes. Two Tesla T4s ran 51 jobs each. The scheduler recorded 10,018.8 seconds (2 h 47 min), excluding final packaging. That is about 5.57 allocated GPU-hours over that interval, not a utilization measurement. All 68 per-lane recovery probes recorded parity. No pending jobs or worker failures. The run did not establish recovery on a new Kaggle VM.

Three seeds in the tables are 421, 463 and 509. Differences are paired within scale. S9 used 1,024 updates and S20 used 2,560. Scale and duration changed together. All panels are public. The word “confirm” in a receipt names a data split. Independent confirmation remains open.

## 1. Buying information

Each seed has 192 fresh-stake confirmation pairs, two offers each. Joint accuracy requires both actions to be correct. Regret is expected cents lost per offer compared with the best available action. Lower is better.

| Arm | S9 joint | S9 regret | S20 joint | S20 regret | S20 purchase loss | S20 fallback loss |
|---|---:|---:|---:|---:|---:|---:|
| Numeric | 27.08% | 23.88 | 30.21% | 21.52 | 9.65 | 11.87 |
| Value | 32.12% | 18.59 | 35.42% | **15.04** | 4.44 | 10.59 |
| Raw | **39.06%** | 20.23 | **40.80%** | 16.11 | 5.16 | 10.95 |
| Byte Value | 34.03% | 20.05 | 34.55% | 18.46 | 5.86 | 12.60 |
| Split CE | 22.74% | 31.47 | 23.96% | 31.28 | 12.62 | 18.66 |
| Split Value | 26.39% | 27.75 | 24.65% | 28.43 | 12.46 | 15.97 |

The registered rule required a mean reduction of at least 0.25¢ against Numeric with no seed worse, no lower mean joint accuracy and at most one fewer exact composition case on average. Split Value increased regret by **3.87¢ at S9 and 6.91¢ at S20**. Its S20 penalties by seed were +6.39, +7.53 and +6.81¢. Both purchase and fallback errors increased. Shared Value reduced S20 regret versus Numeric in every seed. Raw won more pairs, but a wrong decision can cost very different amounts.

**Where it diverged.** Across 1,152 S20 fresh offers per arm, purchasing was optimal 288 times. Split Value bought in 27 of these cases, Numeric in 63, Value in 165 and Raw in 170. Split Value solved just 6.25% of query/answer pairs and 4.86% of query/abstain pairs. For the high-cost dominated family it solved 69.44%, ahead of Value at 48.61%. The difficulty concentrates in changing action when evidence becomes worth buying.

**Cause unresolved.** The split changes training loss, target scaling and inference rule. Its binary zero threshold may be miscalibrated. Replay frozen logits on a new calibration grid, fit one threshold there, then evaluate once on disjoint worlds. If recall improves while regret stays high, inspect the fallback ranking. If the threshold fails, compare the objectives with the same readout. The archive saves actions, so a threshold sweep requires new inference.

## 2. Composition and repeated answers

| Numeric training variant | S9 exact | S20 exact | S20 most common output share |
|---|---:|---:|---:|
| Original | 7.81% | 9.90% | 34.38% |
| Balanced residues | 5.21% | 11.46% | 25.00% |
| Sixfold digit weighting | 5.73% | 12.50% | 33.85% |
| Both | 5.73% | **21.35%** | **21.35%** |

At S20 the combined intervention moved from **8 to 14, 4 to 15 and 7 to 12** correct out of 64. Concentration fell on each seed. The interaction (both minus each single treatment plus baseline) is +7.29 percentage points. S9 did not replicate the gain.

An exploratory depth breakdown locates 21 of the 22 additional hits in three-operation prompts (11 to 32 out of 135 seed-case observations). Two-operation performance stayed at 8/45. Only four distinct one-operation prompts were available. The same 64 prompts repeat across seeds. These counts cannot establish a depth advantage. Balancing by rejection can change which operation sequences appear. Match sequence frequencies and use a new, depth-balanced evaluation before claiming rule learning.

## 3. Reusable operators

| Arm | T at update 512 | U at 640 | Final cross-task | Final long |
|---|---:|---:|---:|---:|
| Bound hidden | 25.00% | 100% | 25.00% | 37.50% |
| Bound catalyst | 43.75% | 95.83% | 43.75% | 25.00% |
| Free hidden | 25.00% | 100% | 25.00% | 37.50% |
| Free catalyst | 58.33% | 100% | 66.67% | 83.33% |
| Direct | 100% | 100% | 100% | 100% |
| Correct prefix | 100% | 100% | 100% | 100% |
| Mispaired prefix | 100% | 100% | 100% | 83.33% |
| Replay | 43.75% | 100% | 64.58% | 42.71% |
| Reset | 43.75% | 18.75% | 5.73% | 0% |
| MuonV3 | 27.08% | 47.92% | 14.58% | 0% |

The catalyst makes T identifiable in principle. Binding failed its registered architecture test. Its interaction with catalyst exposure was **−14.58 points**. I reloaded the 30 final operator checkpoints on CPU. Each reproduced the archived predictions. The bound catalyst learned G on all 16 inputs in every seed, yet solved T and even the training word TG on only 8, 8 and 5 inputs at the endpoint. The final model still fails a demonstrated relation. Intermediate TG predictions are unavailable.

Prior training passed the narrow transfer screen. At update 640 the retained model solved U on 15, 16 and 15 inputs versus 0, 9 and 0 after reset. T accuracy stayed unchanged from update 512 to the endpoint. This comparison carries shared G and optimizer history together. Replay improved final T from 43.75% to 64.58% while replacing 25% of B microbatches. One learning rate cannot rank optimizers generally.

**The broken control matters.** Rolling prefix labels across a batch preserves the output histogram for the same operator. It still yielded perfect primitive and cross-task scores. Correct prefixes therefore cannot take sole credit. Test matched histogram supervision, independent random labels and entropy regularization on freshly permuted maps. Cross weights-only carryover with optimizer reset. These 768-parameter instruments do not establish transfer inside the S20 backbone.

## 4. Memory and paid observation

On unseen query keys the learned reader reached 81.25%, ahead of dense attention (50.69%), scrambled keys (34.03%) and uniform pooling (19.44%). Fixed recency with explicit key equality reached **98.61%**. When the only relevant write came first, learned attention retained 61.81% versus 100% for recency. The learned reader fails the registered comparison. Keep recency as a baseline and introduce cases where the latest matching edit is unreliable.

The adaptive controller beat never buying, always buying and shuffled purchases on every seed. Mean utility was **0.7133** versus 0.6792, 0.6587 and 0.6611. It corrected 763 mistakes and spoiled 288 correct decisions across three runs of the same 2,048 worlds.

The original shuffle matched purchase count but changed total spend. As a post hoc check, randomizing purchases within each fee tier in expectation yielded **0.6982**. The advantage shrinks to 0.0151 and remains positive on all seeds. A simple rule buying when sensor reliability exceeds prior confidence plus price reached **0.7265** using the same recorded potential answers. The controller learns useful selection on this bank. It has yet to beat a transparent rule or demonstrate multi-step reasoning.

## What to run next

1. **Frozen first.** Calibrate split purchase thresholds on separate worlds. Compare against shared Value and Raw with identical cost grids. Save logits and fee-response curves.
2. **Smallest new training comparison.** At S20 cross Numeric and Value with ordinary and combined composition training on new seeds. Fix update count, operation mix and world support. Require lower concentration and higher exact accuracy on unseen maps without worsening expected decision cost. The combined treatment has only been tested with Numeric.
3. **Mechanism control.** Repeat operator learning on independent maps with the histogram and optimizer controls above. Do this before increasing scale.

## Reproduction

Run `python -m tools.v92_review ELENDRIL_V92_FULL.zip review.json` from the repository root with the trusted owner archive. The tool checks the manifest, protocol, source, coverage, receipt replay, report and weight digests. It regenerates operator predictions. The other 72 fits were checked from recorded behavior. No training was rerun. The FULL archive was supplied alone, so there is no separately supplied owner hash for comparison.

The original Python 3.11 replay stopped at learned memory seed 421. Sequential averaging gave 0.8098958333333333 and compensated averaging gave 0.8098958333333334. The compatibility check accepts only the two exactly recomputed reductions for memory and observation costs. It keeps the original data and all per-case checks. The final archive passed. See [review code](../../tools/v92_review.py) and [curated metrics](metrics.json) for provenance and post hoc diagnostics.
