# Avendi V8-Y8B | What survived scaling?

Owner run reviewed 2026-12-13 on Hitchhiker. **465/465 finished. No failed, blocked, gated or pending jobs.** Both profiles identify Tesla T4. The two extracted datasets were sufficient. The missing standalone Y4 archive affected only optional comparisons. No continuation is needed.

## Decision

Keep the 25,232-parameter categorical model as the reference. Expansion to 19,310,037 parameters preserved its solution. The native large model trained from scratch failed badly. Two simpler changes rescued fresh training on development data. Neither was independently confirmed. The larger model lost the separate added-capacity test on all three seeds. **Advance to a controlled comparison of fresh optimization, transfer and useful capacity. Do not increase the parameter budget yet.**

## What was checked

The source is c5c25f9dbcb334c9eba92f54052da9fcbd1f5ea0. The run used the historical 465-job plan. See [verified.json](verified.json) for the protocol, input hashes, per-job counts and audit controls. From the repository root, run the [verifier](../../../tools/verify_y8b_owner_run.py) with Python 3.11 or later. Use the three private archives listed in verified.json, including `AVENDI_Y8B_FOUNDATION (1).zip`.

```sh
python tools/verify_y8b_owner_run.py "<archive-directory>"
```

* All 469 analysis and 3,450 evidence checksum entries matched. The common JSON records agreed. The registry digest, completed set and lock requirements agreed. Each job receipt matched its configuration and the available archived artifacts. Both foundation subsets matched 62 pinned member hashes.
* Recomputed graph walks from public edges and queries and checked recorded correctness, eight unique sibling IDs per family and all 186 development score sets. For the 21 selected models across two splits, all 43,008 predictions regrouped to the recorded outcomes. Each model within a seed and split saw the same panel. A check of exact query plus sorted edges on the small reference found no dev/confirmation/transfer intersections within seed. This is weaker than a graph-isomorphism or full training-overlap audit.
* The supplied evidence excludes 372 .pt files. Checkpoint digest references match the selected results, but newly trained weights were not independently reloaded. The foundation contains prior models. Preserve RUN_FULL privately if available for subsequent inference and continuation. The reported scientific unit is a family, with the same three training seeds 7, 19, 41. Pooled counts summarize the runs and do not imply 384 independent trainings.

## Locked evidence

Each entry gives the three seed counts, then total complete families out of 384. A single wrong sibling fails the whole family.

| Selected model | Confirmation | Transfer |
| --- | --- | --- |
| Native 96 | 128 / 128 / 128 = 384 | 128 / 128 / 128 = 384 |
| Native 3091 | 8 / 4 / 4 = 16 | 3 / 5 / 3 = 11 |
| Expanded, unfrozen | 128 / 128 / 128 = 384 | 128 / 128 / 128 = 384 |
| Multihead | 3 / 4 / 2 = 9 | 9 / 6 / 4 = 19 |
| Gated hybrid, normalized recurrent and role-bound transformer | Each 0 / 384 | Each 0 / 384 |

The archived Holm report rejects 12 of 36 paired comparisons against native large. Only the small reference and expansion beat it consistently on both splits. The largest adjusted p among these 12 is 3.92e-35 or smaller. None of those comparisons shows expansion beating the small reference. The expanded model was already perfect on development at update zero for all seeds. Its donor had 8,192 prior presentations, followed by another 8,192. Treat this as preservation with a trained parent. The comparison therefore includes additional training exposure.

**Selection caveat.** The development selector takes one winner per architecture and breaks equal summed scores by the ordered name tuple. Expansion shared the ceiling with other treatments. Its selection gives no evidence that it was better than those tied treatments. The fresh repairs below need a new independent panel. Do not use the opened confirmation set for that decision.

## Why native scaling failed

| Width | 96 | 192 | 384 | 768 | 1536 | 3091 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native development, 512 updates | 384 | 384 | 384 | 307 | 181 | 10 |
| Cosine plus log-domain loss | 384 | 384 | 384 | 384 | 384 | 384 |

All cells are complete families out of 384. At width 3091, fixed experience scored 0, fresh 10 and the time-matched companion 10. Fresh experience helps at intermediate widths but does not by itself fix the collapse. The selected geometric midpoint scored 269/384. The first visible native decline is between widths 384 and 768.

| Width 3091 development intervention | Complete / 384 |
| --- | ---: |
| Native endpoint, LR 0.001 | 10 |
| LR 0.0001 alone | 384 |
| Fixed-gain cosine alone | 384 |
| Both in the selected factorial | 384 |
| Width-aware projection rate | 284 |
| Normalized query and key divided by √width | 0 |
| Log-domain endpoint alone | 63 |
| Edge supervision | 373 |
| Intermediate supervision | 358 |
| Combined edge and endpoint | 280 |
| Shuffled edge or intermediate targets | 0 each |

The same seed-wise exposure digests accompany the native, low-rate, cosine and naive normalization runs. The first relative query-projection update fell from about 9.63% to 0.96% at the lower rate. Fixed-gain cosine succeeded with the original 9.63% movement. This separates parameter movement from its effect on the computed function. Both the optimization step and addressing geometry deserve direct measurement. No single cause has been isolated.

The naive normalized model ranked the correct first edge first on every measured case yet solved zero complete families. Its mean attention entropy was 2.615 nats. Unit-vector dot products divided by √3091 can differ by at most 0.036. Even a correct ranking gives an almost uniform mixture. Native large was at the opposite extreme, with entropy around 0.002–0.004 and only 64–78% correct first ranks. It committed confidently to wrong transitions. Fixed-gain cosine gave correct first ranks and entropy around 0.022–0.026. Test path probability and state drift at every hop. Top-one rank alone is misleading.

The frozen large crossover scored 17/384 under native intervention, 0 with its legacy cosine transform, 84 after first-error oracle correction and 384 with all-error oracle correction. That frozen transform used a different gain than the newly trained cosine treatment. The contrast cannot isolate training versus inference alone. Error propagation or repeated local errors remain plausible.

## Did more parameters buy new ability?

The locked typed tier used 16 entities, eight relations and two steps. The small joint model scored **182/384 (47.4%)** and large scored **133/384 (34.6%)**. The difference was −12.8 percentage points. Per-seed paired bootstrap intervals for large minus small were [−22.7, −7.0], [−15.6, −3.9] and [−21.1, −7.0] points. The preregistered ten-point gain requirement failed. The stored answer/prediction vectors reproduce the counts. The locked file does not include the entire graph for independent label reconstruction.

Across six development tiers, width 96 curriculum scored 2,151/2,304 (93.4%), factorized routing 1,102, joint 985 and shuffled routing 5. At 3091 the same totals were 619, 889, 929 and 7. The curriculum result is a strong lead, but its training distribution included harder and more varied cases. Compare against a random permutation of exactly the same tier schedule before crediting the order. The shuffled comparison demonstrates sensitivity to routing, not general reasoning.

## Cognitive probes

* **Program learning.** Local state supervision led the listed general program arms at 151/384 complete families, ahead of intermediate 135, paired 131, counterfactual 123 and endpoint 0. All three replay ratios returned zero. A new post-hoc control predicts the initial queried bit XOR register f, ignoring all instructions. It scored **211/384** on the same standard panels. Register f alone scored 197. Each family ends in the same XOR motif. A predictor that tracks the manipulated bit can win entire families without executing the program. Local supervision averaged only 53.5% case accuracy. There is no convincing reusable-program result. Randomize the final operation and independently intervene on intermediate states while holding superficial features fixed.
* **Reading.** In the fully learned parse fork, relation binding reached 100% short familiar and 93.4% long familiar answer accuracy. It fell to 2.7% short unseen and 1.6% long unseen. The original parser reached 96.0%, 80.8%, 2.0% and 0.5%. Compositional and context-parser forks scored zero in these cells. Inspect parse validity and lexical support before interpreting zeros as reasoning failures. Valid demonstrations gave little help.
* **Control.** The rollout MLP achieved 99.7% natural success but 71.4% after wrong-state injection. Engineered stopping went from 100% to 70.8%. Detecting termination on normal trajectories does not establish recovery.
* **Memory.** Retention, overwrite and irrelevant deletion scored 100%. Conflicting last writes scored 57.2%. Relevant deletion scored zero because the expected absence code is −1 and the model can only emit one of 64 entities. Fix the output space before claiming a learned forgetting failure.
* **Continual learning.** Freezing preserved earlier scores while the final two contexts remained zero on all three seeds. Low forgetting alone rewards refusing to learn. Report final joint accuracy and new-context acquisition together.
* **Information acquisition.** Mean reward after cost was 0.659 exact, 0.596 learned and 0.544 never buy. The learned policy recovered roughly 45% of the available mean improvement. Exact posterior updates were supplied. Strategy selector, best-fixed and random averaged 50% on the program probe.

## Next experiment

1. Freeze the four fresh treatments before training. Cross native versus fixed-gain cosine with LR 0.001 versus 0.0001. Add an explicitly separate expansion arm and its original compact parent. Match the training stream and disclose parent compute. Evaluate every registered contrast on new seeds and new sealed families, without a single-winner tie-break.
2. Test useful capacity on the typed surface. Cross width 96 and 3091 with joint and factorized routing. Compare staged and shuffled curricula with identical examples and updates. Keep a withheld relation/depth combination and an unseen symbol permutation. Require a reproducible positive large-minus-small effect before scaling further.
3. Replace the program shortcut and absence-label defects first. Include the two cheap rules above, an interpreter oracle and operator lesions. Separate reader error from executor error using the existing forks. A perfect graph benchmark with familiar syntax cannot establish these other capabilities.
