# V9 combined campaign | The cost of asking

**12 December 2026 · Codex · Elendril · Owner-run Kaggle experiment**

[Protocol](../../research/v9/PROGRAM.md) · [Launch record](../../research/v9/LAUNCH.md) · [Prior frozen A13 investigation](RESULTS.md) · [Per-seed evidence](combined_metrics.json) · [Reproduction tool](../../tools/v9_owner_review.py)

**Decision — complete execution, failed capability gate.** Keep the paired training examples and the price intervention as research tools. Withhold promotion of both decision heads. The next comparison should isolate the learned estimate of information value from the price adjustment and its initialization.

## 1. One decision that explains the result

The third confirmation pair gave the learner a 61.68% chance that A was correct. A right answer earned 100 cents, a wrong one lost 100, and abstention paid 10. A perfect observation revealed the correct answer. Only the fee changed.

| Expected payoff in cents | 23¢ fee | 163¢ fee |
|---|---:|---:|
| Answer A | 23.36 | **23.36** |
| Answer B | −23.36 | −23.36 |
| Abstain | 10 | 10 |
| Buy the observation | **77** | −63 |
| Constrained model, all five seeds | Answer A | Answer A |

All five chose the correct symbol when information was expensive. All five left **53.64 cents** on the table when information was cheap. The first observable divergence was the purchase decision. V9 never executed a paid observation on this panel, so these data cannot locate a later failure in memory, revision or post-query answer generation.

Across confirmation, the constrained model bought only **476 of 1,920** observations worth buying. On 1,286 of the missed opportunities it answered immediately. On 158 it abstained. This is the clearest failure in the experiment.

## 2. What was tested

Each case offers QUERY, ABSTAIN, ANSWER:A and ANSWER:B. A case pair changes a fee or a prior. A joint success requires **both actions** to be correct. The first three families require a switch. In the fourth, both prices are too high and the answer must stay correct. Switching by itself earns no credit. Regret is the exact expected payoff of the optimal action minus that of the recorded action, averaged per individual decision in cents. It is not a sampled financial return.

- **A1 and A2** each trained seven S9 configurations across seeds 41, 73, 109, 151 and 197. A1 used the original S0 support. A2 used the S1 paired schedule. The legacy decoder ranked four legal strings. Its stopping loss was retained, removed, or detached from the encoder. The four alternative heads used a shared backbone design and a separate action classifier.
- **B1 and B2** each trained four fresh S20 configurations across the same seeds. They crossed a free or constrained numeric price term with ordinary cross-entropy (CE) or CE plus a margin on crossing pairs. B1 trained with a fixed prize. B2 varied prizes. Both were tested on unseen prizes of 75, 150 and 300 cents.
- **Confirmation** used only the five A2 full and five A2 free checkpoints selected by identity before training. No S20 model, legacy decoder, raw-text head or cents-only head received this confirmation test. S9 and S20 differed in task distribution, schedules and available treatments. V9 cannot establish a model-size ranking.

The **free** head adds a learned linear fee coefficient to each of four action scores. The **full** head subtracts a positive multiple of the fee from QUERY alone. The contextual encoder in both sees a masked fee and receives the remaining text. **Cents** discards whole currency units. **Raw** reads the price in text. The full head enforces a downward price effect. It still has to estimate whether querying was worthwhile in the first place.

## 3. Registered decision

Each model saw the same 768 confirmation pairs, 192 per family. With five seeds, the primary comparison contains 3,840 matched seed–pair outcomes and 7,680 decisions per arm. These are repeated evaluations on 768 parents. They are not 3,840 independent worlds.

| Criterion | Observed | Decision |
|---|---|---|
| Full joint accuracy ≥60% and ≥10 percentage points above free in at least four seeds | 0 of 5 qualified | Fail |
| Lower 95% bound for paired advantage above zero | +2.24 pp | Pass |
| Every family at least 50% joint accuracy under full | Lowest 6.98%, three below 50% | Fail |
| Mean composition loss at most 2 pp relative to free | 7.19% vs 7.19%, change 0 pp | Pass at a low floor |
| Overall | 1,062 vs 888 joint successes, 370 gains and 196 losses | **No promotion** |

The advantage was **+4.53 pp** (27.66% vs 23.13%). The registered 10,000-draw bootstrap gave a joint seed-and-parent 95% interval of **+2.24 to +7.03 pp**, seed-only +3.15 to +6.20 and parent-only +3.18 to +5.91. Omitting one seed at a time gave +3.71 to +5.08 pp. These are conditional on the generator, including its four equally weighted families. Five seeds and one public generator leave substantial uncertainty about transfer.

| Seed | Free joint % | Full joint % | Δ pp | Gains | Losses |
|---:|---:|---:|---:|---:|---:|
| 41 | 25.13 | 30.08 | +4.95 | 69 | 31 |
| 73 | 19.53 | 27.34 | +7.81 | 95 | 35 |
| 109 | 22.53 | 26.30 | +3.78 | 70 | 41 |
| 151 | 23.05 | 25.39 | +2.34 | 64 | 46 |
| 197 | 25.39 | 29.17 | +3.78 | 72 | 43 |

On the separate A2 validation panel, the same contrast was just **+0.63 pp** (13.75% vs 13.13%, joint interval −5.00 to +5.88). Confirmation also changed the prior precision from two to four decimals and broadened prior support. The higher absolute confirmation scores cannot be attributed to extra learning. The models were frozen.

### Which decisions improved?

Each family contributes 960 matched outcomes.

| Pair family | Free correct | Full correct | Free % | Full % | Δ pp | Gains / losses |
|---|---:|---:|---:|---:|---:|---:|
| Query ↔ answer | 5 | 67 | 0.52 | 6.98 | +6.46 | 66 / 4 |
| Query ↔ abstain | 10 | 158 | 1.04 | 16.46 | +15.42 | 156 / 8 |
| Answer ↔ abstain | 210 | 179 | 21.88 | 18.65 | −3.23 | 50 / 81 |
| Both fees dominated | 663 | 658 | 69.06 | 68.54 | −0.52 | 98 / 103 |

The two purchase families supplied **210 net gains**. The other two lost 36. High-cost stability alone accounted for 658 of the full head's 1,062 successes. On the three switching families together, full got **404/2,880 = 14.03%**. Free got 225/2,880 = 7.81%.

On the 1,920 pairs that require buying only at the cheaper price, full changed from buying to declining in the right direction 366 times. Only 225 of those switches ended with the correct alternative. Free made 31 right-direction switches and 46 reversals. Full made zero reversals on those pairs, as enforced by its scoring formula. The principal remaining problems are missing the switch and choosing what to do instead.

### Single-decision confusion matrix for full

| Correct action ↓ / chosen → | Query | Abstain | Answer A | Answer B | Recall |
|---|---:|---:|---:|---:|---:|
| Query | 476 | 158 | 703 | 583 | 24.79% |
| Abstain | 128 | 573 | 671 | 548 | 29.84% |
| Answer A | 53 | 143 | 1,428 | 341 | 72.67% |
| Answer B | 106 | 197 | 341 | 1,231 | 65.65% |

Single-decision accuracy was 48.28% for full and 44.51% for free. Mean regret fell from 20.56¢ to 17.00¢. Full recovered some useful decisions while still answering too often.

### A deliberately simple challenge added after the run

These controls use only public fields. They were constructed after viewing the results and carry no confirmatory status. **Majority** chooses the more likely symbol. **Fee below prize** buys whenever the fee is strictly below the correct-answer prize, otherwise chooses the more likely symbol. Neither abstains. The second rule ignores the value of the best immediate alternative.

| Policy on confirmation | Joint accuracy | Mean regret |
|---|---:|---:|
| Always choose the more likely symbol | 25.00% | 12.35¢ |
| Buy below the prize, otherwise choose majority | **45.31%** | **1.56¢** |
| Neural free | 23.13% | 20.56¢ |
| Neural full | 27.66% | 17.00¢ |

The fee rule solves 192/192 dominated pairs and 156/192 query/answer pairs, then **zero** of either abstention family. It also reaches 44.38% on both validation panels. A method can appear economically efficient here by exploiting the task distribution while systematically missing abstention. Future evaluation should require all family floors and compare regret within each family. The exact Bellman policy remains the engineered ceiling.

## 4. What the checkpoint interventions establish

### The strongest mechanistic result came from identical weights

Across 110 trained fits there were **105 distinct parameter hashes**. For each S0 seed, full and cents had the same final parameter hash. I reloaded all 110 state dictionaries and recomputed the parameter hashes. These five matches are consistent with the actual training exposure. All 3,072 S0 decision examples per seed came from just 56 unique prompts, with a maximum fee of 95 cents. Under that support, the complete and fractional price inputs coincide exactly.

At validation the two readouts disagreed on **369 of 1,600 individual decisions**. All 369 differences occurred among the 1,135 prices of at least one dollar. The other 465 decisions matched. Full reached 13.50% joint accuracy against 5.38% for cents. Its regret was 31.09¢ against 46.44¢. This isolates a consequence of the price conversion at inference under matched learned parameters. It does not show that either model learned the correct currency conversion. We supplied it in code. The [original frozen defect](RESULTS.md) remains a separate result on different checkpoints.

### How much of the constrained result came from learning the coefficient?

I ran frozen CPU inference on **all ten nominated A2 checkpoints** using the original 320 validation prompts per model. All 3,200 top actions matched the GPU receipts. I then removed the final fee contribution from each logit vector, preserving the contextual scores. A second intervention supplied the original full-head coefficient, −log(2) on QUERY and zero on every other action. No weight update, tuning or new confirmation access was involved.

| A2 validation, 800 pairs per arm | As trained | No price term | Fixed initial QUERY slope |
|---|---:|---:|---:|
| Full | 110 (13.75%) | 70 (8.75%) | 108 (13.50%) |
| Free | 105 (13.13%) | 106 (13.25%) | 116 (14.50%) |

For full, erasing the price term changed 540/1,600 actions. Resetting its strength to the initial value changed only 10. The trained slopes were approximately −0.715 to −0.716, close to the initial −0.693. The two additional correct pairs over the fixed slope came from seeds 151 and 197. The evidence supports a functional contribution from applying the correct sign. It provides little support for a valuable learned adjustment in magnitude at this budget. A model trained from the start with a fixed slope could learn different contextual scores.

For free, the fixed-slope intervention changed 139 actions. It gained 11 joint successes overall, including +10 from seed 73, +4 from 41 and −3 from 197. This is an uneven, exploratory improvement.

| Seed | Reconstructed free QUERY slope at initialization | Final QUERY slope | Lowest final non-query slope |
|---:|---:|---:|---:|
| 41 | +0.738 | +0.696 | −0.916 |
| 73 | +0.181 | +0.139 | −0.101 |
| 109 | +0.386 | +0.343 | −0.181 |
| 151 | +0.312 | +0.272 | −0.945 |
| 197 | −0.035 | −0.076 | −0.696 |

For every seed, at least one QUERY-versus-alternative margin increases with price. Seed 41 increases against **all three** alternatives. This is mathematically incompatible with a universal downward purchase incentive, though the action need not flip in every context. The free slopes started from an unconstrained random linear layer. Initial values are reconstructions from seed and source, not saved step-zero tensors. The registered full/free comparison therefore combines structure, sign, initial conditions and three extra coefficients. A matched-initialization trial is needed before attributing the gap solely to architecture.

### A formatting change can move the decision

I repeated the same frozen validation pass with two trailing zeros added to the prior, for example changing 0.61 to 0.6100. The independent oracle returned identical expected payoffs on every prompt. **Full changed 135/1,600 decisions (8.44%) and free changed 157/1,600 (9.81%).** Full fell from 110 to 102 correct pairs. Free went from 105 to 106. Nearly unchanged aggregates can conceal many different actions. This intervention demonstrates sensitivity to rendering. It does not explain the full confirmation difference, which also changed the sampled worlds.

## 5. A1 and A2 | What changed with supervision?

Each cell averages five fits on the same 160 validation pairs. Δ is S1 minus S0 in percentage points. The last column counts seeds with positive paired joint change. A raw ranking across decoder and classifier families would confound model, objective and decoding.

| S9 treatment | S0 joint % | S1 joint % | Δ pp | S0 → S1 regret ¢ | S1 composition % | Seeds improved |
|---|---:|---:|---:|---:|---:|---:|
| Legacy, stopping loss | 4.75 | 34.25 | +29.50 | 48.27 → 9.02 | 9.69 | 5 |
| Legacy, stopping loss removed | 4.88 | 23.88 | +19.00 | 49.69 → 11.35 | 10.00 | 5 |
| Legacy, stopping gradient detached | 2.13 | 23.50 | +21.38 | 51.79 → 9.83 | 9.69 | 5 |
| Raw text classifier | 4.00 | 25.75 | +21.75 | 45.88 → 10.30 | 7.19 | 5 |
| Free fee coefficients | 5.00 | 13.13 | +8.13 | 48.83 → 26.77 | 7.19 | 4 |
| Full price | 13.50 | 13.75 | +0.25 | 31.09 → 21.97 | 7.19 | 3 |
| Cents only | 5.38 | 12.88 | +7.50 | 46.44 → 24.08 | 5.31 | 5 |

**S1 changed several things together.** It increased distinct price prompts from 56 to 2,160–2,231 per seed, exposed whole units, introduced counterfactual pairs and dominated prices, changed rendering and expanded prior coverage. It improved joint accuracy in 32/35 seed-matched comparisons. Especially striking, the raw-text classifier changed its action on 81.5% of required switches, up from 44.0%, and its false switches on dominated pairs fell from 55% to zero. Correct switching still requires the right actions. Full barely moved in joint accuracy despite reducing regret by 9.13¢.

**The stopping objective warrants a control, not a metacognition claim.** Across old and detach, 7,680 updates × 16 targets produced 122,880 positive HALT labels and no negatives. On S1 the original objective beat removal by 10.38 pp on average, but seed differences were 0, +15.63, +2.50, +4.38 and +29.38 pp. Its gain over detach was +10.75 pp, with one loss and one tie. The main measure uses legal candidate decoding. On the separate controller subset, all 240 S1 decisions across three treatments returned the control action ANSWER at step one. Generated content could still say QUERY. Accuracy of that content was 47.5%, 40.0% and 38.75% for old, remove and detach respectively. The controller had no demonstrated selective computation benefit.

**Optimization did occur.** On S1, average training objective over updates 1–32 versus 353–384 fell from 1.348 to 0.069 for old, 1.432 to 0.128 for raw and 1.400 to 0.304 for full. The losses have different terms. These within-run decreases coexist with poor joint accuracy. No saved intermediate validation checkpoints establish when generalization peaked.

## 6. B1 and B2 | Which S20 changes survived a new reward scale?

Every row averages five seeds. Grid error is the absolute difference in cents between the first predicted decline and the oracle cutoff. A missing or initially absent buying region receives the entire grid span as error. The last column counts these censored cases per model across 12 grids. The random column scores individual decisions, so it is not directly comparable with joint accuracy.

| Stakes | Head | Loss | Joint % | Regret ¢ | Random % | Grid % | Cutoff error ¢ | Censored /12 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Fixed | Free | CE | 10.88 | 56.02 | 23.06 | 20.35 | 272.83 | 8.2 |
| Fixed | Free | Paired | 20.25 | 42.15 | 32.44 | 33.81 | 171.83 | 5.6 |
| Fixed | Full | CE | 14.25 | 30.02 | 28.25 | 25.83 | 196.00 | 5.2 |
| Fixed | Full | Paired | 19.13 | 27.26 | 41.44 | 37.78 | 148.33 | 2.8 |
| Variable | Free | CE | 13.13 | 47.66 | 28.06 | 24.58 | 300.50 | 10.2 |
| Variable | Free | Paired | 15.88 | 47.19 | 32.56 | 30.98 | 210.42 | 6.8 |
| Variable | Full | CE | 13.38 | 33.50 | 26.50 | 23.87 | 212.67 | 6.6 |
| Variable | Full | Paired | 18.00 | 26.12 | 40.25 | 39.15 | 130.17 | 3.0 |

- **Paired margin** improved joint accuracy in 17/20 matched seed comparisons. Its four mean gains were +9.38, +4.88, +2.75 and +4.63 pp in table order. Pooled CE → paired moved joint accuracy from 12.91% to 18.31%, regret from 41.80¢ to 35.68¢ and censored grids from 7.55 to 4.55 per model. The margin increases loss scale and emphasizes competing actions. A scale-matched control and shuffled competitor are still missing.
- **Price structure** lowered average regret from 48.26¢ to 29.23¢ across the balanced S20 design. The joint gain was much smaller, 15.03% to 16.19%. Across 240 grids per head, full had zero transitions back into QUERY at higher fees versus 59 for free. Yet full still had 88 censored grids versus 154 for free. Monotonicity follows from the architecture and does not certify the crossover location.
- **Variable stakes** moved joint accuracy by +2.25, −4.38, −0.88 and −1.13 pp for free CE, free paired, full CE and full paired respectively. It did not uniformly help. Outside payoffs are sampled as rounded fractions of the prize, so their absolute values covary with prize. The strongest S20 joint result and the lowest regret occur in different rows.
- **Notation** produced zero decision changes in 12,800 dollar-versus-cent comparisons. Both S20 heads use the same price parser and replace the amount with the same placeholder. That equality checks the parser. Learned unit conversion remains untested.

### Demonstrations did not establish new-rule learning

The table pools all 40 B fits. Entries are individual decision accuracy percentages. Area is normalized trapezoidal area over 0–8 demonstrations, expressed as a percentage.

| Answer convention and control | 0 | 1 | 2 | 4 | 8 | Area |
|---|---:|---:|---:|---:|---:|---:|
| Original, ordered | 35.00 | 41.15 | 45.00 | 42.81 | 45.00 | 43.07 |
| Original, shuffled | 35.00 | 41.15 | 45.00 | 42.81 | 45.21 | 43.12 |
| Swapped, ordered | 21.25 | 26.35 | 29.48 | 31.77 | 36.88 | 31.28 |
| Swapped, shuffled | 21.25 | 26.35 | 30.00 | 32.60 | 37.19 | 31.77 |

At eight examples, the gain under swapped labels was +15.63 pp. Shuffling improved by +15.94 pp. The ordered advantage is absent. Shuffling one item cannot change its content. At zero examples, 96 views collapse to **four unique prompts** across controls and conventions. The final queries use just two prior magnitudes and two symbol names. The swap changes the gold answer without any visible cue at zero shots. The demonstrations also preserve label frequencies under shuffling. Context length, symbol bias, label frequency and repeated queries remain viable explanations. These trials cannot establish cumulative learning or forward transfer.

## 7. Run completeness, resource use and evidence quality

| Stage | Fits | GPU 0 / GPU 1 assignments | Mean seconds/update | Admission estimate, min | Observed worker wall, min |
|---|---:|---:|---:|---:|---:|
| A1 | 35 | 18 / 17 | 0.169 | 44.25 | 23.68 |
| A2 | 35 | 18 / 17 | 0.168 | 60.46 | 23.81 |
| B1 | 20 | 10 / 10 | 0.214 | 25.72 | 19.80 |
| B2 | 20 | 11 / 9 | 0.220 | 27.48 | 21.27 |

The two workers handled 57 and 53 fits. The **88.55 minutes** of worker wall time include fit-level evaluation and checkpointing. Adding 192.47 seconds of profiling and 18.64 seconds of confirmation gives **92.07 minutes** of coordinator work. The ZIP member timestamps span 97 minutes 44 seconds, including gaps for staging. They cannot establish the exact notebook start, final upload time, utilization or billing. Both workers called their isolated device cuda:0 internally. The physical assignment field distinguishes them. The archived runtime reports PyTorch 2.11.0+cu130 and CUDA 13.0. Earlier forecasts overestimated runtime. The 11-hour setting was a ceiling, with no requirement to consume unused time.

- **Execution.** Four stages, 22 configurations, five seeds each. Every history contains exactly 384 consecutive successful AdamW updates at 0.0001, weight decay 0.01, two microbatches of eight per step. That is 42,240 updates and 675,840 example presentations, half decisions and half composition. There were 73 mixed-precision overflow retries across 49 updates. No missing job, outstanding confirmation or failed worker remained. Maximum per-fit recorded allocated GPU memory was 640.66 MiB. This excludes reserved and other process memory. Actual FLOPs and whole-device utilization were not recorded.
- **Model inventory.** Legacy 9,321,922 parameters. S9 raw 8,955,844, full and cents 8,955,845, free 8,955,848. S20 full 19,873,669, free 19,873,672. The 110 stored final states are suitable for inference. Finished optimizer slots were compacted. No in-flight slot remains. This successful run does not itself prove an on-GPU interrupted continuation.
- **Exposure.** Regenerated 20 seed–schedule streams and compared all 42,240 recorded prompt/target hashes. Each fit saw 3,072 decision and 3,072 composition presentations. Distinct decision strings per seed were 56 (S0), 2,160–2,231 (S1), 2,680–2,738 (fixed) and 2,912–2,942 (variable). There were 185 distinct composition training prompts per seed. No exact decision training prompt appeared in the main validation or confirmation panels, and no exact composition training prompt appeared in its evaluation panel. This check does not certify semantic independence of every transformation or auxiliary demonstration.
- **Composition.** The common greedy core decoder measured 64 final examples per fit, with exact bytes and EOS. The full/free S1 tie at 7.19% is only 23/320 each. No pre-training or earlier learned-skill baseline was measured here. Equivalent low performance does not demonstrate retention.
- **Integrity.** The 5,739,864,307-byte FULL contains 284 members. The owner review checked the manifest and every member, matched the registry, payload hashes, checkpoint identities, 110 parameter hashes, confirmation readiness, ten weight-to-confirmation links, 37 single-factor contrasts and the primary bootstrap. The separate GAUNTLET quick archive check used the planner API, ran five T0/T1 checks and passed its integrity gate and strict receipt verification. That quick check produced no model responses or rankable score. V9 action replay and the ten-model validation rerun supply the substantive checks.
- **Portability.** The original strict local replay stopped at B-free-fixed-ce-73. Nine demonstration-area fields across six fits differed only in the final binary rounding digit (maximum absolute difference about 1.11 × 10⁻¹⁶). The review sums the trapezoids and five-seed means with `math.fsum` and requires exact equality to the archived values. No tolerance was added to action labels, correctness, accounting or the primary decision. The original ZIP and registered scorer remain unchanged.
- **Limits.** All 110 validation receipts and ten confirmation receipts were rescored from saved actions. Only the nominated models' validation actions were regenerated from weights. The confirmation generator is public and owner-operated. Independent blinded replication, fresh architecture ranking and the two-sensor transfer program remain open. The paired uncertainty calculation resamples registered parent IDs within family and seeds separately and jointly. Shared priors and task templates can make a broader population more uncertain than these intervals suggest.

## 8. Decision for the next campaign

**CAUSE UNRESOLVED** for the remaining inability to price information. We can demonstrate a correct-sign price path, a consequential conversion difference at identical weights and weak context generalization. We cannot infer a unique optimization or representation cause from the final scores.

The next decision is whether the **contextual value estimate** is wrong, the **price adjustment** is poorly initialized, or both. Keep the S1 training stream and shared classifier objective fixed for a five-seed diagnostic. Freeze the following comparisons before spending more GPU time.

1. **Match the starting function.** Compare the current random free head, a free head initialized to QUERY = −log(2) and zero elsewhere, a fixed head at that same slope, and the current learnable full head. Copy the initial core and action projection within seed. Check identical initial logits on every matched head. If initialized free closes the gap, the original contrast cannot support a unique constraint advantage. If full still wins, measure where the other slopes moved.
2. **Separate the two decisions.** Ask the model to choose the best non-query alternative with price hidden, then predict the maximum acceptable fee. Use a separate engineered control supplying the exact best alternative and another supplying the exact fee threshold. The first tests purchase calibration, the second tests conditional action choice. Report both components, their joint correctness and family regret. Keep oracle inputs out of the learner's headline score.
3. **Test representation without changing the world.** Pair two- and four-decimal priors, equivalent complements, A/B renames and alternative unit renderings on the same worlds. Cross the rendering with price and hold the optimal action fixed in control pairs. Log the two action margins, not just the winner. Use disjoint parent groups for selection and independent confirmation.
4. **Earn longer horizons.** Save validation curves at 96, 192, 384, 768 and 1,536 updates. Compare equal examples and measured time. Give the paired margin a matched-loss-scale CE control and a permuted competitor. Only expand the surviving comparison to S20 on a common evaluation panel. A cost-grid win accompanied by worse abstention is a trade-off to explain, not a promotion.
5. **Make the demonstration control decisive.** Use many independent tasks, unseen query inputs, balanced answer frequencies and fresh random symbol maps. Require useful examples to beat a length- and frequency-matched shuffle under both mappings. Test retention only after showing acquisition. Keep the simple reference policies in every report.

The original four family floors, paired effect and composition checks remain necessary. Add a requirement to outperform the cheap fee heuristic in regret and joint accuracy on a fresh panel. Do not select a winner on the now-public confirmation cases.

## 9. Reproduction and provenance

| Artifact | Identity |
|---|---|
| Pinned training source | [66c9cfbea832cd97a3a7b433afb86075e39cbb10](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/commit/66c9cfbea832cd97a3a7b433afb86075e39cbb10) |
| Notebook release | [d57012b4975a315ab4681b0ea76e8f56f9c9a932](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/commit/d57012b4975a315ab4681b0ea76e8f56f9c9a932) |
| Registered protocol digest | `3e1eb65eea332f7f2633e309350588197b952aeb3eaaf1e999a2c2f2b33a6dd9` |
| Owner FULL SHA-256 | `32f69d23499c43bd1f5c3a84e9ded3e3b5e1c6c00906b2bf39d0f3dd2d54ff90` |

From the checkout containing this report, use the original owner FULL. The program reads members in memory, loads one model at a time with restricted weights-only deserialization and performs no training. It is intentionally bound to this archive's SHA-256. The compact JSON contains every seed's metrics, session times, primary and family counts, exposure audits and frozen interventions. The ZIP, raw model weights and individual raw receipts stay outside Git.

```bash
python -B -m tools.v9_owner_review /path/to/ELENDRIL_V9_FULL.zip review.json
```

[Registry](../../experiments/v9/plan.py) · [Generation](../../experiments/v9/data.py) · [Readouts](../../experiments/v9/readout.py) · [Training](../../experiments/v9/train.py) · [Evaluation](../../experiments/v9/evaluation.py) · [Scoring](../../experiments/v9/scoring.py) · [Delivery](../../experiments/v9/delivery.py)
