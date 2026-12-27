# DIA-06 and DIA-07 | When should AnRq trust an earlier lesson?

26 December 2026 · local CPU study on BALAH 8564e8a5

**The strongest result concerns the order of questions.** Earlier paid answers helped the learner find a useful new example faster when a hidden rearrangement persisted. Learning became unreliable when the relationship changed every lesson. The program family, search space and fallback rules were designed by the developer. There is no evidence here of general intelligence or independent invention of a new representation.

## What carries over

[Scholar](DIA05.md) predicts a question from an ordered history of learned procedures. Each history first receives 16 lessons of 160 answers. In each of the following 16 trials it receives one more source lesson of 160 answers. The source is a different four-symbol string on every trial. The teacher then responds only to questions about a hidden eight-symbol trigger, which must occur at the start or end of the input. Prefix and suffix trials alternate.

Each strategy gets the same starting program bank at each step. Only the strategy's feedback memory carries forward across scored trials. The new target procedure is checked after reload, then discarded to isolate strategy learning. This is a controlled experiment, not a continuous lifetime. There is no signal for a change of regime. A candidate is useful only when it elicits a different response from the empty string. The learner gets no hidden trigger or judge feedback.

Each trial permits up to 128 answers and 1,024 input symbols. Exact means equivalent to the hidden machine over every finite string as checked by traversal of reachable state pairs. Incomplete and deferred lessons are failures. The old bank must remain unchanged and a mid-lesson reload must produce the same pending question.

## DIA-06 · Learning when earlier suggestions work

[Trust](../../experiments/dia03/trust.py) tracks hits and misses from tested rotations and reversals of the old prediction. It smooths each rate with one initial hit and miss, and discounts previous observations by 0.75 per lesson. Equivalent suggestions share evidence. Untested ones receive no extra hit or miss. The fixed competitor has the same suggestions in a fixed order.

- Seeds 901–906. Ranking achieved 74/96 exact versus 72/96 fixed. In the shifted segment, useful answers arrived within six questions on 20/24 versus 4/24. A simple threshold on the highest score produced the same outcomes as ranking. Keeping all past observations without discounting also scored 74/96.
- Seeds 951–958. Independent tasks now immediately precede shifted ones. A pause rule tests only the leading suggestion for two lessons following two complete sets of unsuccessful suggestions. A hit restores full search.

| Second screen | Exact of 128 | Useful by question six | Suggested inputs seen | Total labels |
|---|---:|---:|---:|---:|
| Original prediction alone | 65 | 62 | 120 | 15,779 |
| Fixed order | 86 | 65 | 615 | 15,599 |
| Learned ranking | 92 | 76 | 477 | 15,593 |
| Ranking and pause | 91 | 75 | 387 | 15,593 |

All six extra exact solves over fixed order occurred under a shifted mapping. Pausing lost two successes there and gained one independent success. Suggested inputs seen includes coincidentally matching questions from ordinary exploration. The apparent reduction did not save overall labels. Keep the learned ranking as a baseline. Reject automatic pausing as a default.

## DIA-07 · Can a learned question go beyond those rotations and reversals?

[Copies](../../experiments/dia03/positions.py) uses a larger pool of all distinct rearrangements. With eight binary symbols this is at most 70 possibilities. A successful same-length contrast can provide an input and output example, even if the learner never completes the entire procedure. It retains up to 16 such pairs. For each output position, the input positions with the fewest errors on these pairs vote for the next symbol. This ranking does not receive alignments or the hidden ordering. Votes need not identify a unique underlying permutation.

Each history has eight initial lessons followed by eight test lessons. In one fork the ordering persists. In another fork a new random ordering is used on each later trial. The initial summaries must agree. These are correlated trials from six histories per screen. The fractions below concern the later lessons only.

| Screen and policy | Stable, exact of 48 | Changing, exact of 48 |
|---|---:|---:|
| Original rotations and reversals | 13 | 9 |
| Full pool in fixed order | 18 | 18 |
| Learned ordering, first screen | 48 | 16 |
| Randomized full pool, fresh histories | 16 | 15 |
| Learned ordering, fresh histories | 48 | 20 |
| Backoff after two misses, fresh histories | 48 | 15 |

Seeds 1001–1006 included 35 stable cases where the true target lay outside the rotations and reversals of the true source transformation. The learned ordering solved all 35. Fixed full search solved five. The subset is defined by the judge, and a learner's own forecast can itself be wrong. On 40 such changing cases, learned ordering got eight versus ten for fixed full search.

Seeds 1101–1106 repeated the stable result with a randomized full-pool competitor. The learner solved 35/35 outside the old menu versus 12/35 shuffled. Stable learned search used 48,989 total input symbols versus 48,104 shuffled. After two failed first predictions, the backoff arm kept one learned suggestion and shuffled the rest until that prediction worked again. This cost five changing-task solves compared with learned ordering. The benefit under drift was inconsistent between screens. Neither fallback is ready for automatic adoption.

**Next test.** Keep the earlier education fixed, allow targets that change symbol counts or length, and measure when the learner should leave the rearrangement pool altogether. A success on the current pool cannot establish that capability.

## Branch evidence and decisions

The three requested GitHub heads matched the previous review. No models were imported or retrained from those branches.

- [Elendril V10, 08f771d6](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/08f771d6/Experiment%20Result/V10/V10_FINAL_REPORT.md) recorded near-perfect demonstration fit and only 8.3–15.6% unseen-query accuracy on T3. Measure first useful evidence separately from final executable correctness.
- [Hitchhiker Y11, c308be19](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/c308be19/Experiment%20Result/Avendi-V8-Y11/owner-run/RESULTS.md) recorded a large 12-hop gain when a driver supplied iteration. Count both teacher calls and symbol costs. The externally supplied budgets and search pools remain part of the design.
- [Anra-Hexcore Xavier 13, 0e4f8690](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/0e4f8690/Experiment%20Result/Gauntlet/XAVIER13_HYBRID.md) demonstrated the effect of an explicit grammar and controller with frozen weights. Compare against the same full pool in fixed and random order before crediting memory.

## Reproduction

Use a fresh scratch directory. Four curated JSON files in [the results folder](../../Experiment%20Result/BALAH/) retain ordered outcomes. A plus means exact, x means an incorrect saved program and a dash means no write. Outcomes follow seed then lesson order. Totals for symbols and labels include every trial in that group. The initial screen predates the additional limited counter. Gauntlet selfcheck, v4 and IVIL calibrations and Palantiri checks through Level 9 passed. These are engineering checks, with no general benchmark score claimed.

```sh
mkdir scratch06
python -m experiments.dia03.trust_study 901 6 scratch06/DIA06.json
python -m experiments.dia03.trust_study 951 8 scratch06/DIA06B.json --stress
python -m experiments.dia03.position_study scratch06/DIA07.json
python -m experiments.dia03.position_study scratch06/DIA07B.json --repeat
python -m pytest -q tests/test_dia06.py
```
