# DIA-71 | Learning to shortlist relationships

31 December 2026. Local CPU development study following [DIA-70](DIA70.md). No default change or sealed evaluation.

## Before training

Train a permutation-equivariant network on the same histories, seeds, batch size, 600 updates and optimizer as DIA-70. Read only unary and pair evidence. Learn feature scores from oriented pairs and pool messages per input. Compare ordinary Nova prediction and relevance loss (Pair) to the same loss with a shortlist penalty (Cover). Penalize the weakest true input falling below the first distractor that would exclude it from the top half. Give neither support nor arity at inference. Keep the same initial weights within a seed.

At width 16, test every singleton and pair plus all 56 triples and 70 quadruples among the eight highest scoring columns. Count 262 distinct groups including the 136 used for routing. Also report routing work and CPU time. No dense higher-order tensors or ranking all group proposals in sparse inference. Reuse the DIA-70 Bayesian inclusion rule with the original group prior restricted to visited groups and common Nova prediction. Compare identical verification after fixed marginal, fixed unary/pair maximum, untrained and random shortlists, plus exhaustive Bayes. Compare with frozen Mirror4, Static4, W4 and archived leaders on the final screen. Keep each seed separate until averaging within world. No test labels for selection.

Use 96 development worlds starting at 810000000 with six DIA-70 families plus fresh asymmetric maps, clean or 15% flips. All use 48 rows, 16 inputs and 64 unseen queries. Measure exact group visits when possible, shortlist coverage, support recovery, direct bit accuracy, Brier error and CPU time. A training advantage requires better accuracy and proposal recall than fixed and random routes. Expect low recall on parity. Allow registered revisions on development only. Lock final comparisons and thresholds before opening fresh worlds. Save evidence externally and retain failed comparisons.

## Integrity correction before measuring accuracy

The first run stopped on Cover 7013, I02 3/4. The same third input produced numeric outputs differing by 2.98e−8 under float32, with a discrepancy already visible at the first linear layer. Keep the partial run in `fits`. Refit all six into `models` with double accumulation during inference and float32 outputs, preserving training precision, weights, data and gates.

## DIA-71B | Before a second development pass

The corrected six fits cleared I02. A shape error when setting the one-column address matrix stopped the first evaluation before a complete row. With the indexing fixed, Pair reached 70.68% and Cover 70.47% versus 80.16% dense. Neither learned shortlist covered a single parity case. Retain Pair as primary. Add a complementary route. Index singles and pairs by their XOR on ten rows, folding complements. Ask which other key matches after XOR with the label. Repeat on ten fixed slices. Verify at most 64 additional triples or quadruples with full evidence, total ≤326. Track partial matches and probes separately. Compare the same augmentation for all controls. Reuse development worlds. No refitting.

## DIA-71C | Before the third development pass

A malformed index during setup produced invalid masks. Use flattened, equal-length writes and check against a scalar reference. With valid masks the 10-slice lookup raised Pair to 79.14%, average 306 groups, 3.77 ms vs dense 2.65 ms. On novel maps the third and fourth relevant input ranked 6.3 and 10.6 on average. Test a route leaving one slot open. Enumerate triples with at least two of the top four, quadruples with at least three of the top five, plus the same retrieval index. This gives 76 triples, 115 quadruples, 136 lower groups and ≤64 additional, at most 391. Use an equivalent single-pass likelihood kernel for this route and its exhaustive control. Compare equal policy budgets and time inference, including routing.

## DIA-71D | Before combining the two routes

Open-slot Pair raised hit rate to 74.07% but accuracy fell to 78.57%. On the fork task it fell 2.47 points. Retain the eight-column core. For each outside column also try every combination with two of the first three or three of the first four. Count 262 + 56 + at most 64 = 382. Use the same verifier. Profile a packed CPU implementation of the frozen network and index, retaining Torch as the parity reference. Evaluate on development before the independent screen.

## Independent comparison locked before opening blocks

Mixed Pair recovered 74.07% of eligible groups with 78.90% accuracy. Retain indexed Pair (eight-column core plus ten-slice retrieval, ≤326) for best development accuracy. Report Mixed as a secondary recall intervention. Use the packed network and single-pass verification for both. Evaluate 2 × 144 fresh worlds starting 821000000 and 823000000, nine per family and noise cell, doubling the weight of novel maps as in development. Each block uses the same routing rules. No world ID, family, support, noise, arity or query reaches selection. Compare Pair, Cover, initialization, random eight, marginal, max, fixed root sum of squared unary and strongest pair, retrieved groups alone, matched unindexed Pair, Mixed Pair, optimized dense, original Bayes, Mirror4, Static4, W4, Moments20 and Grown50. Use all three local seeds and both archived seeds.

Require positive lower paired 95% world bootstrap bounds on accuracy and group hit rate over random and fixed routes for a learned advantage. Test one-point noninferiority to exhaustive Bayes and Mirror4, positive point differences vs random in each block and each seed, and lower median time than optimized dense. Report partial probes, unique full groups, ranking and perfect tasks. Use paired averages over fits per world, 5,000 resamples. Keep negative comparisons. Later timing engineering must preserve selected groups and predictions.

## Inference engineering

Block one Pair 2.64 ms vs optimized dense 2.44. Vectorize across independent histories. Preserve all probes, shortlisted groups and decisions from the primary method. Time batches of 16 in randomized order against precomputed dense addresses (input-independent codes cached), including selection, verification and prediction. Check predictions and group sets against saved rows. Report throughput separately from single-case latency. This is a post hoc engineering benchmark.

## DIA-71E | Before an independent unfamiliar-rule screen

On the 72 novel main worlds Mixed improved hit rate over Pair by 15.28 points. Pair's accuracy gain over Energy remained uncertain. Use 160 new asymmetric four-input rules (831000000–831000159), paired clean and 15% noise, with the same 48 observations and 64 queries within base world. Test whether adaptive proposals help. Begin with the eight-column core. Rank the 56 core triples by integrated evidence. Extend the best seven by all eight outside inputs (56 new groups), then add retrieval as before. Keep a 382 distinct group cap like Mixed and report the additional 56 repeated triple calculations for adaptive. No hidden arity or noise flag at inference. Treat Adaptive as primary for this follow-up. Compare with Mixed, unextended and fixed Energy alternatives, random Mixed and exhaustive Bayes. Use all three Pair seeds, same readout, average within base world before bootstrapping. Require positive lower bounds on exact group visits and accuracy against Mixed and fixed adaptive at equal work for a gain. Do not infer a general win from this focused panel.
