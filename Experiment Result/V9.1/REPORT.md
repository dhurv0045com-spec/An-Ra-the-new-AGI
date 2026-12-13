# V9.1 | Better at asking, worse at declining

13 December 2026 · Owner-run Kaggle study · Codex archive review

**Decision — keep value supervision as an experimental treatment. Withhold promotion.** The matched S20 learner solved 261 more two-decision problems than its control across five seeds. Yet each decision cost an extra 0.885¢ in expected reward on average. The model became much better at recognizing when information was worth buying and substantially worse at protecting the option to abstain. Three of six registered gates passed. **CAUSE UNRESOLVED** for the internal mechanism behind this trade-off.

[Registered design](../../research/v91/PROGRAM.md) · [Machine-readable results](metrics.json) · [Reproduction script](../../tools/v91_owner_review.py) · [Previous V9 study](../V9/COMBINED_RESULTS.md) · [Agent handoff](../../context.md)

## 1. What was actually tested

A learner receives a probability for one of two answers, a symmetric reward and penalty, a guaranteed outside reward and a fee for a perfect observation. It chooses QUERY, ABSTAIN, ANSWER A or ANSWER B. Buying is rational when the prize minus the fee beats both the best direct answer and the outside reward. Regret measures how much expected reward the chosen action sacrifices, in cents. Lower is better.

For example, with 60% confidence, a $1 prize and a 10¢ outside reward, the direct answer is worth 20¢. A perfect observation at 79¢ earns 21¢ net. At 81¢ it earns only 19¢. Always answering gets one decision right and fails the pair. It loses just 1¢ on the wrong decision. A different mistake far from the threshold can cost much more. This is why the two endpoints can disagree.

The frozen comparison used 768 paired worlds, 192 per family, and 1,536 decisions per seed. The same worlds were reused across five seeds. The 3,840 seed–world pairs are correlated. Intervals use 10,000 crossed bootstrap draws over seeds and family-stratified parents. World splits separate absolute prior distances by residue modulo five. Training prizes were 80, 120, 180 and 250¢. Evaluation also included 65, 145, 210 and 320¢. These are procedural tests of a first action under perfect continuation. They do not test processing a returned observation, long-term learning, or general intelligence.

### Controlled treatment

Both primary arms have 19,878,344 parameters, the same numeric input pathway, fixed fee adjustment, paired seeds, initialization scheme and matched training streams. The byte core sees the fee masked. A small network receives parsed probability, prize and outside reward. Both learn the correct action with cross-entropy. **Value** adds a training-only loss on the four expected utilities before price, with Smooth L1 weight 4 and beta 0.2. **Numeric** omits it. **Sham** misaligns the utility targets while preserving the action labels. **Byte_value** keeps value supervision without the numeric network. **Full** learns a negative query-price slope.

The comparison isolates adding the auxiliary objective within this recipe. The parser, price adjustment and task rules are engineered. No standalone numeric-representation discovery follows from this experiment. V9 used different worlds, data, scales and references. Its 27.66% versus 23.13% result is historical context only.

## 2. Frozen results

| Arm | Both correct | Single action | Buy decision | Best fallback¹ | QUERY recall | ABSTAIN recall | Regret ¢ | Composition |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Value | 57.79% | 76.13% | 83.20% | 87.33% | 65.52% | 60.78% | 4.543 | 4.69% |
| Numeric | 50.99% | 73.57% | 78.67% | 92.62% | 19.84% | 90.89% | 3.658 | 5.00% |
| Byte_value | 57.81% | 77.30% | 82.53% | 90.96% | 60.78% | 71.30% | 3.468 | 5.31% |
| Full | 50.70% | 73.28% | 78.85% | 91.95% | 24.84% | 83.91% | 4.852 | 5.94% |
| Sham | 13.44% | 42.10% | 71.35% | 46.78% | 77.92% | 68.33% | 38.677 | 6.56% |

¹ Best fallback compares the highest-scored non-query action with the best non-query choice on every prompt. Composition is a shared 64-case validation guard. It is weak in every short arm. Passing a relative guard at this level supplies little evidence of retention.

The cheap fee-below-prize rule got 32.42% joint at 4.042¢ regret. Always choosing the majority answer got 25.00% at 12.362¢. Always abstaining got 0% at 44.745¢. The fee rule still beat Value on expected utility.

| Value minus comparator | Joint difference in points | Crossed 95% interval | Gains / losses |
|---|---:|---:|---:|
| Numeric, registered primary | +6.80 | +2.24 to +11.07 | 646 / 385 |
| Byte_value | −0.03 | −4.30 to +3.91 | 298 / 299 |
| Full | +7.08 | +2.50 to +11.07 | 623 / 351 |
| Sham | +44.35 | +39.30 to +49.48 | 1,836 / 133 |
| Fee rule | +25.36 | +20.44 to +29.92 | 1,124 / 150 |

Only the first row was the primary comparison. Diagnostic intervals have no family-wide multiplicity guarantee. The two value arms differ by one net pair, yet disagree on 597. Similar means conceal different behavior. The interval does not establish equivalence.

### Seed stability

| Seed | Value joint | Numeric joint | Difference, points | Gains / losses | Regret ¢ V / N | ABSTAIN recall V / N |
|---|---:|---:|---:|---:|---:|---:|
| 223 | 61.72% | 50.26% | +11.46 | 140 / 52 | 3.89 / 3.72 | 73.18 / 95.57% |
| 251 | 54.56% | 49.87% | +4.69 | 138 / 102 | 7.19 / 3.92 | 49.74 / 89.32% |
| 277 | 63.28% | 52.08% | +11.20 | 134 / 48 | 1.89 / 3.43 | 71.61 / 90.36% |
| 307 | 58.46% | 52.34% | +6.12 | 123 / 76 | 4.95 / 3.32 | 64.84 / 87.76% |
| 347 | 50.91% | 50.39% | +0.52 | 111 / 107 | 4.80 / 3.90 | 44.53 / 91.41% |

All five joint deltas were positive. Leave-one-seed-out means ranged from +5.63 to +8.37 points. Only 223 and 277 achieved both 60% joint and a 10-point gain. Only 277 improved regret. Abstention recall declined in every seed. Removing 347 would obscure meaningful instability.

### Where the gain came from

| Pair family | Value | Numeric | Difference, points | Gains / losses | Mean regret ¢ V / N |
|---|---:|---:|---:|---:|---:|
| QUERY versus answer | 41.56% | 5.73% | +35.83 | 352 / 8 | 2.47 / 6.91 |
| QUERY versus abstain | 35.10% | 22.08% | +13.02 | 215 / 90 | 7.14 / 5.35 |
| Answer versus abstain | 62.60% | 83.44% | −20.83 | 50 / 250 | 6.17 / 1.24 |
| Two dominated fees | 91.88% | 92.71% | −0.83 | 29 / 37 | 2.39 / 1.14 |

Both purchase-crossing families remain below the 50% floor. In the answer-versus-abstain family the price stays prohibitively high while the prior changes. A correct learner must switch between two non-query actions. That stratum alone lost 200 net pairs. QUERY versus abstain improved in joint accuracy but worsened in regret, so the observed issue extends beyond one family.

## 3. Failure analysis from stored logits

The following decomposition is exploratory. I regenerated the public worlds, derived the buy threshold with integer arithmetic, decoded the four stored scores, and checked every confirmation pair against the archive. Each arm contributes 7,680 decisions, of which 1,920 should buy. The first failure separates a wrong buy decision from a wrong fallback when skipping was correct.

| Arm | Correct buys | Missed buys | Excess buys | Correct skip, wrong fallback | Total wrong |
|---|---:|---:|---:|---:|---:|
| Value | 1,258 | 662 | 628 | 543 | 1,833 |
| Numeric | 381 | 1,539 | 99 | 392 | 2,030 |
| Byte_value | 1,167 | 753 | 589 | 401 | 1,743 |

Value recovered 877 purchases, bought needlessly 529 more times and made 151 more fallback errors after correct skips. That leaves 197 fewer single-action errors. Within 4¢ of the decision boundary, Value missed 883 of 2,075 buy decisions versus 1,045 for Numeric. Farther out the counts were 407 of 5,605 versus 593. The 4¢ cut is a post hoc diagnostic.

**Why loss rose.** For a wrong buy/skip, charge the absolute difference between net observation value and the best fallback. Whenever the learner skips, also charge the gap between the best fallback and its selected action. This identity covers both mistakes on the same row without double counting. It yields the following average costs.

| Component, cents per decision | Value | Numeric | Byte_value |
|---|---:|---:|---:|
| Buy/skip boundary | 3.118 | 2.924 | 2.837 |
| Fallback selection after skipping | 1.425 | 0.734 | 0.631 |
| Total | 4.543 | 3.658 | 3.468 |

The fallback term accounts for about **78% of the additional regret** versus Numeric. That is an arithmetic attribution. It does not establish that a particular layer or optimization problem caused it.

### Interventions and generalization

- Replacing only the buy decision with the oracle raises Value single-action accuracy to 91.02%. Replacing only the fallback gives 83.20%. Numeric reaches 94.43% and 78.67% respectively. These ceilings identify where many errors occur. The regret decomposition identifies where the *extra cost* arose. These are different questions.
- Muting the numeric branch reduces Value joint from 57.79% to 25.05% and increases regret to 30.14¢. Numeric falls from 50.99% to 38.85%. The fitted models rely on this branch. A separately trained Byte_value matches Value in joint score with lower average regret. Muting changes the activation distribution, so reliance does not establish necessity.
- Value improves mean query-margin error from 103.39¢ to 40.84¢. On the 16-world, 25-fee grid, mean penalized switch error falls from 176.89¢ to 63.91¢. Invalid switches fall from 40/80 to 4/80. Neither arm had an upward reversal. The fixed negative price slope already enforces monotonicity. Byte_value had 45.80¢ grid error and 1/80 invalid.
- **Unseen prize magnitudes are a critical weakness.** Value scored 85.55% with 0.42¢ regret on seen stakes and 67.73% with 8.22¢ regret on novel stakes. Numeric scored 73.62% / 3.14¢ and 73.52% / 4.12¢. Byte_value scored 82.40% / 0.64¢ and 72.76% / 5.98¢. Each seed has 724 seen and 812 novel offers. Stakes also change the distribution of difficulty. Test matched rescaling before assigning causality.
- Decimal padding, complement phrasing and answer renaming changed Value decisions on 9.69%, 5.62% and 6.88% of diagnostic cases. Numeric changed on 29.69%, 28.12% and 29.69%. Byte_value changed on 42.19%, 25.62% and 34.38%. All three had zero fee-unit flips under the parser. Format invariance remains incomplete.
- The parity probe supplies the rule and varies the symbol map. Value on familiar letters scored 50.00%, 50.31% and 50.62% with 0, 4 and 8 clean examples. Shuffled 4 and 8 scored 50.62% and 49.69%. Every frozen arm scored zero on unseen output letters. No dependable code adaptation was demonstrated. Separate output support from mapping inference with a restricted-choice diagnostic alongside unrestricted generation.

## 4. Validation, controls and longer horizons

Each row below is a mean of five independent fits within that arm and block. Validation used 48 pairs per family. The S9 bridge used the historical training generator for 1,536 updates. Core S20 used the richer generator for 2,560. Their difference cannot identify a scaling effect.

| Block and treatment | Joint % | Regret ¢ | Composition % |
|---|---:|---:|---:|
| Bridge random | 10.83 | 75.85 | 10.00 |
| Bridge matched | 16.15 | 58.93 | 10.00 |
| Bridge fixed | 14.37 | 61.71 | 8.44 |
| Bridge full | 14.58 | 56.94 | 12.19 |
| Core raw | 66.25 | 1.96 | 5.62 |
| Core matched | 54.48 | 3.96 | 5.31 |
| Core full | 51.46 | 4.22 | 5.94 |
| Core cents | 44.58 | 8.58 | 6.88 |
| Core paired | 57.81 | 2.76 | 3.75 |
| Core scale | 50.52 | 4.64 | 5.94 |
| Core permuted | 47.60 | 14.41 | 5.31 |
| Core fixed | 50.00 | 5.20 | 7.50 |
| Core byte_value | 61.77 | 2.47 | 5.31 |
| Core numeric | 52.50 | 3.61 | 5.00 |
| Core sham | 15.62 | 39.98 | 6.56 |
| Core value | 61.04 | 3.22 | 4.69 |
| Rep1 numeric | 53.85 | 3.22 | 20.94 |
| Rep1 value | 64.58 | 2.18 | 34.69 |

**Controls that change the next experiment**

1. Matching initialization improved the free bridge by 5.31 points [0.94, 10.21]. Full minus matched was −1.56 [−4.17, 0.94]. The bridge offers little support for attributing earlier gains solely to constraining the price slope.
2. Raw, which sees the entire rendered fee, led core validation. Full minus raw was −14.79 [−20.00, −9.58]. Full beat the deliberately broken fractional-cents control by 6.88 [3.23, 10.83]. Raw received no frozen test. It deserves a preregistered place in the next comparison. Selecting it now on the old confirmation panel would invalidate a fresh claim.
3. The paired margin improved on full by 6.35 points, on the matched scalar-loss control by 7.29, and on the permuted competitor by 10.21. The respective intervals were [2.40, 10.42], [2.60, 12.81] and [1.77, 20.62]. Gradient magnitudes remain a competing explanation. No frozen margin result exists.
4. Byte_value minus fixed was +11.77 [5.52, 17.92]. Numeric minus fixed was +2.50 [−1.15, 5.73]. Value minus numeric was +8.54 [1.15, 15.21]. The evidence favors further tests of utility supervision. The numeric pathway alone has weaker support.

### Learning trajectory

| Update | Core V / N joint % | Rep1 V / N joint % | Rep1 V / N regret ¢ |
|---:|---:|---:|---:|
| 96 | 15.4 / 27.6 | 8.8 / 24.7 | 44.24 / 57.89 |
| 192 | 10.7 / 26.0 | 20.1 / 26.2 | 37.90 / 59.28 |
| 384 | 20.6 / 39.1 | 35.3 / 28.1 | 20.38 / 54.43 |
| 768 | 54.5 / 51.1 | 53.3 / 51.0 | 5.12 / 4.81 |
| 1,536 | 57.5 / 52.5 | 62.0 / 51.4 | 2.66 / 3.76 |
| 2,560 | 61.0 / 52.5 | 61.4 / 55.1 | 3.09 / 2.72 |
| 4,096 | — | 63.3 / 53.3 | 2.92 / 3.16 |
| 6,144 | — | 65.4 / 55.7 | 2.30 / 2.80 |
| 8,192 | — | 64.6 / 53.9 | 2.18 / 3.22 |

The early ranking reversed by update 768 in both groups. Rep1 used fresh seeds 1223, 1251, 1277, 1307 and 1347. Its final advantage was +10.73 points [2.40, 19.69]. Four of five seeds improved joint accuracy. The answer/abstain family still lost 10 points and QUERY/abstain remained at 38.75%. The incomplete Rep2 block contains one finished pair at seed 2223, 72.40% versus 50.00% with 0.71¢ versus 3.83¢ regret. Exclude that pair from pooled claims. No long-run checkpoint received frozen confirmation.

## 5. Registered decision

| Gate | Outcome | Evidence |
|---|---|---|
| Primary | Fail | Only 2/5 seeds passed both thresholds, 4/5 required. Two families below 50%. Positive lower interval alone is insufficient. |
| Controls | Pass | Positive lower joint bounds over sham and fee rule |
| Regret | Fail | 4.543¢ exceeds both 3.658¢ and 4.042¢ |
| Composition guard | Pass | −0.31 point versus a −2 point tolerance, at low absolute accuracy |
| Abstention guard | Fail | −30.10 points versus a −2 point tolerance |
| Component | Pass | Intact Value beats its muted variant |

**No promotion.** Keep the registered thresholds. Do not reinterpret a completed execution as a successful scientific decision.

## 6. Execution, custody and recovery

| Inventory | Verified scope |
|---|---|
| Required | 20/20 bridge, 60/60 core, 25/25 frozen reload evaluations |
| Optional | 10/10 Rep1, 2/10 Rep2, 0/10 Rep3. Total 92/110 training fits |
| Training exposure | 282,624 completed updates × 16 = 4,521,984 presentations, excluding partial work. Repeated examples count as presentations. AdamW, LR 0.0001, weight decay 0.01, clipping 1, mixed precision. 179 overflow retries. |
| Resources | Two isolated T4 worker lanes, 46 completed fits each. Torch 2.11.0+cu130. Maximum reported allocated memory 702,687,232 bytes. |
| Timing | 34,173.09 seconds summed coordinator wall time (9 h 29 m 33 s). Completed fits recorded 58,847.57 training and 570.83 evaluation worker-seconds. Parallel worker time differs from session wall time. Startup, final packaging and Kaggle billing are not measured here. |
| Delivery | 294 members, 6,970,212,260 compressed bytes. 25 nominee and 67 other completed weight files. Four profiling canaries reported reload parity. No failed workers across 12 coordinator records. |

The final reason was `interrupted wave or disk reserve`. Both last workers returned without a failure receipt. The bundle cannot distinguish the precise stop trigger. Two incomplete seed-2251 jobs have exact-resume manifests and matching state hashes, Numeric at 4,135/8,192 and Value at 3,996/8,192. The other 16 optional jobs have no completed receipt or active state. Completed model files are inference artifacts. Keep the original FULL ZIP for exact continuation. No local restore or training was attempted. If finishing optional blocks, use the original source and protocol with the [owner instructions](../../research/v91/LAUNCH.md). Preserve the 92 receipts and all 25 fixed results. Do not reopen confirmation for new arms.

The access log has two GRANTED entries at 21:16:54 UTC on Dec 12 and 00:51:12 UTC on Dec 13 with the same evidence digest. The [delivery routine](../../experiments/v91/delivery.py) records confirmation during repeated export. This is consistent with one set of 25 results recorded twice. Count it once. The log alone cannot certify exclusive access. Confirmation is procedural and reproducible from public source.

### Reproduction

- Pinned [source](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/tree/048e551d718e991de0567a2ac63cc8bfba9f9e36) and [notebook](../../notebooks/ELENDRIL_V91_KAGGLE_T4X2.ipynb)
- Protocol SHA-256 `38398682fa9d304a8ad531cbe22aba2efed61c77cc1f2ecc0d0e8eb7b20f3c04`
- FULL ZIP SHA-256 `2137d0eeeb2abbc2172f383e06065c36773c64cfba0603d2042f04c7932f179b`

From the report revision with Python 3.11 and repository dependencies, run the following command with the archive outside Git.

```bash
python -m tools.v91_owner_review /path/to/ELENDRIL_V91_FULL.zip /tmp/review.json
```

The tool checks this archive's digest, runs the registered verifier, compares receipt hashes to binary entries and scores the individual decisions for the error decomposition. Compare the parsed JSON with [metrics.json](metrics.json). The original verifier regenerated validation trajectories and comparisons, matched the frozen set, lock and primary analysis, and returned `COMPLETE 92`. This verifies saved predictions and internal consistency. It does not independently regenerate logits from neural weights. Gauntlet 2.1 was released after the notebook pin. No retrospective Gauntlet 2.1 model qualification is claimed.

## 7. Next decisive study

**First test whether the learner overprices information or fails to represent the outside option.** On a fresh diagnostic panel, independently vary fees and outside rewards for the same prior and prize. Include cases with a prohibitive fee and matched monetary rescalings. Record the four pre-fee scores and their margins. If an answer beats abstention incorrectly even with QUERY suppressed, a fee-only correction cannot fix that decision. If the fallback is correct but QUERY dominates after rescaling, investigate fee calibration. Report both failure classes and their cost.

Then preregister two matched comparisons. First, run Raw, Byte_value, Numeric and Value at the same horizon on new seeds. Second, compare Value against a split head that learns the best non-query alternative separately from the buy margin, with a parameter-matched shared-head control. Keep streams, optimization, updates and validation cadence fixed. Include the paired margin only with gradient-matched and mispaired controls. Evaluate at 2,560 and 8,192 updates with fresh held-out worlds reserved before training. Require gains on joint accuracy and regret while protecting abstention and composition. If the split head improves average accuracy but continues losing the outside option on unfamiliar stakes, reject that repair. This is a proposed next study, awaiting owner authorization.
