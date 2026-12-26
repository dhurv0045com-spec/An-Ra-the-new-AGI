# Avendi Y11 | Final dual T4 screen

## Decision
Keep both induction checkpoints as a candidate one-step lookup module. Reject the claim that it solved direct multi-hop composition. No promotion. Independent confirmation is still absent.

All four 49,955,328-parameter fits reached 15,246 successful updates each. Across the four fits this is 3,996,647,424 target exposures. Both seeds used matched data within each pair. Session 3 took 7 h 08 min 46 s. The archive reports SCREEN_COMPLETE with zero pending or unscored jobs.

At 12 hops, feeding predictions back into the induction models raised accuracy from 5/256 to 230/256 on seed 7 and from 8/256 to 256/256 on seed 19. The external loop supplies the number of steps. The primary screen requires direct composition in one pass.

[Per-model metrics and hashes](METRICS.json) | [Design and recovery](../../../research/avendi/AVENDI_Y11_T4X2.md) | [Decision code](../../../experiments/y11_t4/study.py) | [Feedback protocol](../../../experiments/y11_t4/rollout.py)

## Primary test on 256 graph families per depth
A family passes only if all four combinations of query and destination swap are correct. Training loss is the final logged answer cross-entropy. The toggle disables induction for induction models and enables it for plain models. The compact view shortens the context and removes unrelated edges together, so it cannot isolate the cause of failure.

| Model | Final training answer CE | One-hop random family | Three-hop random family | Eight-hop random family | Twelve-hop random family | One-hop compact cell | One-hop random cell after toggle |
|---|---:|---:|---:|---:|---:|---:|---:|
| induction-19 | 2.5812 | 100.00% | 0.00% | 0.00% | 0.00% | 43.85% | 1.66% |
| induction-7 | 2.5850 | 97.27% | 0.00% | 0.00% | 0.00% | 41.60% | 0.98% |
| plain-19 | 3.8711 | 0.00% | 0.00% | 0.00% | 0.00% | 40.72% | 1.56% |
| plain-7 | 3.8719 | 0.00% | 0.00% | 0.00% | 0.00% | 42.97% | 1.76% |

The two induction models reduced final training answer cross-entropy by about 33%. The one-hop family score collapses to zero on compact inputs for both. Neither seed clears the required five-point depth-3 family gain. Turning off induction has no measurable depth-3 family effect because both scores are at zero. Sham damage reaches 6.25% and 5.88%, above the 2% ceiling. Both seeds fail repair, advantage and mechanism criteria.

## Secondary test on separate graphs
At each depth the same 64 families (256 questions) are used for direct and feedback comparisons within a seed and across models. The external loop sets depth to one, leaves the graph in place and supplies the previous predicted symbol as the next query. Only the oracle control supplies correct intermediate keys. The loop knows the required step count. This comparison changes inference compute and question format. It does not show autonomous planning or learned stopping.

| Model | Hops | Direct correct /256 | Feedback correct /256 | All four correct /64 with feedback | Oracle final /256 | Swapped initial query /256 |
|---|---:|---:|---:|---:|---:|---:|
| induction-19 | 1 | 256 | 256 | 64 | 256 | 0 |
| induction-19 | 3 | 0 | 256 | 64 | 256 | 0 |
| induction-19 | 8 | 10 | 256 | 64 | 256 | 0 |
| induction-19 | 12 | 8 | 256 | 64 | 256 | 0 |
| induction-7 | 1 | 256 | 256 | 64 | 256 | 0 |
| induction-7 | 3 | 9 | 252 | 62 | 256 | 0 |
| induction-7 | 8 | 3 | 240 | 57 | 254 | 0 |
| induction-7 | 12 | 5 | 230 | 51 | 256 | 0 |
| plain-19 | 1 | 6 | 6 | 0 | 6 | 6 |
| plain-19 | 3 | 4 | 5 | 0 | 4 | 5 |
| plain-19 | 8 | 11 | 3 | 0 | 8 | 3 |
| plain-19 | 12 | 3 | 2 | 0 | 4 | 2 |
| plain-7 | 1 | 3 | 3 | 0 | 3 | 3 |
| plain-7 | 3 | 0 | 0 | 0 | 1 | 3 |
| plain-7 | 8 | 2 | 3 | 0 | 1 | 5 |
| plain-7 | 12 | 0 | 8 | 0 | 5 | 7 |

For induction seed 7 at depth 12, the number of trajectories still entirely correct after each step was 252, 246, 242, 240, 240, 240, 238, 236, 232, 230, 230, 230. With the correct penultimate key it got 256 final answers right. Seed 19 maintained 256 correct trajectories throughout. Swapping the initial query gives zero correct against the original target on both seeds. The plain models with the same loop got only 8 and 2 final answers right. This is strong evidence for repeated use of a learned lookup on this graph format. Questions within each family are correlated and two seeds are insufficient for a reliability claim.

## Gauntlet caveats
All four models failed serial versus batched parity. They matched on 1/4 cases for plain 7 and 0/4 for each other model. Investigate this before interpreting the cognitive probes. Both induction models failed all seven cognition thresholds. Stage 2 flagged seed 7 for 15,248 attempted induction updates versus 15,246 plain, including two retries despite equal successful updates. Seed 19 regressed on C06 and C07. No sealed confirmation was run.

## Next experiment
First reuse the saved weights. Repeat identical examples singly and in batches at fixed padding and precision. Record predicted classes and logit margins. Independently vary padding, graph size and the query position. Test the frozen loop on unseen graphs and longer paths with branching, distractors and cycles. Compare against equal-compute repeated calls with an unchanged query, a swapped query, and a symbolic solver. Then train a controller to choose the next key and stop without being given the hop count. Report exact paths, family success and cost per correct answer across new seeds. Keep the new assessment separate from the original decision.

## Audit trail
Source c07f48166931f70910dfa4bf20f717cfbfa69d28. File AVENDI_Y11_T4X2_FULL (1).zip. All 56 listed SHA-256 digests matched, including all four weights and their training receipts. The project verifier reproduced the native metrics, rollout metrics and decisions from saved prediction arrays. This checks scoring and consistency. It does not rerun inference or independently confirm the experiment.

## Reproduce the audit
Use the original FULL archive locally. Match its SHA-256 against [METRICS.json](METRICS.json) before replay. From the repository root at the source revision above, run the following command with the archive path adjusted as needed.

```sh
python -m experiments.y11_t4.verify "AVENDI_Y11_T4X2_FULL (1).zip"
```

Expect both_repaired, both_advantage and both_mechanism to be false. The last session duration excludes sessions 1 and 2. The published metrics include the final session decisions, all native views, intervention scores, checkpoint digests and stepwise feedback survival. Preserve the FULL archive separately for future inference checks.
