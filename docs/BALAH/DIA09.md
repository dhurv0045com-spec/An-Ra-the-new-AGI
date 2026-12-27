# DIA-09 | When should AnRq separate conflicting memories?

27 December 2026 · local BALAH, parent ad665dc1

[Offline experiment](../../notebooks/BALAH_SELECTOR.ipynb) · [Grouping code](../../experiments/dia03/grouping.py) · [Trial outcomes](../../Experiment%20Result/BALAH/DIA09.json)

**Keep the two-group learner for further research.** On fresh histories with two hidden rules, it learned 116 of 128 procedures exactly. A comparable learner that kept the memories together learned 82. In a separate control both learners started every trial with identical evidence. Grouping gained 25 exact solves and lost none. Its advantage disappeared with three hidden rules.

The experiments support a specific conclusion. A learner can use conflicts in earlier observations to decide when a single explanation is inadequate and make better use of its question budget. The developer supplied the family of position mappings, the option to split into two groups and the search algorithm. The learner does not yet invent new representations, infer an arbitrary number of groups or demonstrate general intelligence. These are symbolic experiments. Neural weights were unchanged.

## The decisive comparison

Each hidden rule rearranges an eight-symbol string. Neither its length nor its symbol counts reveal which rule generated the next lesson. Each history contains 16 scored lessons. For the two-rule condition the teacher uses each rule eight times, in shuffled order, without passing a rule identifier. The old source forecast and paid binary responses are the only evidence available for learning the correspondence.

| Condition and first seed | Trials | Without grouping | With grouping | Difference |
|---|---:|---:|---:|---:|
| Two rules, 2301 | 96 | 56 | 66 | +10 |
| Two rules, fresh histories, 2601 | 128 | 82 | 116 | +34 |
| Two rules, identical prior examples, 2801 | 96 | 50 | 75 | +25 |
| One rule, 2401 | 48 | 47 | 47 | 0 |
| Three rules, 2701 | 64 | 41 | 40 | −1 |
| New random ordering each lesson, 2501 | 48 | 23 | 22 | −1 |

In the 2601 repeat the grouped learner improved in all eight histories, winning 36 paired trials and losing two. It solved 52/64 in the first half and 64/64 in the second half. The unsplit comparison scored 44/64 and 38/64. Useful feedback arrived by question six on 79 versus 30 trials. Total label costs were 15,444 versus 15,627. Total input symbols were 130,234 versus 129,713. The benchmark caps teaching cost, not CPU search time. Trials within a history are correlated.

In the 2801 control, each subsequent trial uses the unsplit learner's previous examples for both arms, discarding the grouped learner's update. They can still choose different questions during that trial. The result rules out a better prior teaching history as the sole explanation for the improvement. The judge measures behavior, not whether the learner recovered the teacher's particular grouping. Other groupings can make equivalent predictions.

## How the mechanism works

1. Store a new input-output pairing only when exactly one observed word with the original symbol counts changes the answer relative to the empty input. This can miss evidence and does not guarantee a correct pair.
2. Read the accumulated examples as rows. A shared reordering exists precisely when the input and output columns have the same multiset of patterns across the rows. Columns with the same pattern can substitute for each other.
3. If the examples conflict, try dividing them into two internally consistent groups. Reject a partial group as soon as it contradicts every possible mapping. Never use the hidden group labels. If even two groups cannot explain the evidence, fall back to the earlier single-rule voting method.
4. Weight each possible division by the number of compatible pairs of mappings. Assume equally likely groups, rank informative questions and buy actual teacher answers. A high-ranked suggestion is never a substitute for feedback.

The count of divisions can grow exponentially. The learner keeps at most 16 examples. The fallback can discard useful structure under noise. Both are important constraints on scaling. The unsplit control uses the same consistency test and the same fallback, skipping step 3. A separate cold comparator ignores the acquired pairs and scored 58/128 in the repeat.

## Earlier controller experiments

The initial problem mixed eight-symbol rearrangements with seven-symbol rules that also flip one symbol. The controller could divide examples by symbol counts. That shortcut motivated the harder test above.

- Seeds 1601–1606. Giving more weight to recently useful strategies solved 73/96 in blocks. Equal interleaving solved 76/96. On a shuffled schedule beginning at 1701 both solved 68/96.
- A second approach ranked questions by the prefix and suffix hypotheses they could test per input symbol. In development at 1901, eight- and nine-symbol versions each solved 67/96 versus 64/96 for equal interleaving.
- On fresh block histories at 2001 coverage scored 71/96 versus 68/96 for equal interleaving. On shuffled histories at 2101 the figures were 74/96 and 76/96. The coverage strategy without cross-lesson examples scored 18 and 25. On independent triggers at 2201 both learned strategies scored 9/48. Neither recent-success weighting nor coverage reliably beat the simpler combination.

## Verification and reproduction

Use the notebook on CPU with Python 3.11+. Its default is one demonstration history. To reproduce the fresh repeat use mixed, seed 2601, count 8. To reproduce the shared-history check use mixed, seed 2801, count 6 and SHARED enabled. The notebook embeds the local modules and runs them in a temporary directory. It needs no downloads or GPU.

All tests inherit the [DIA-08](DIA08.md) source education and position forecast. Prior to scoring, each history uses 16 lessons of 160 answers. Each scored lesson has another 160-answer source lesson plus at most 128 target answers and 1,024 target symbols. Only examples and strategy state carry between scored targets, while the base program bank is restored from the corresponding source snapshot. Each learner is restarted mid-lesson. The runner checks the old program bank and compares the reloaded target machine to the hidden machine over all reachable state pairs. An incomplete lesson or a deferred write counts as a failure. No wrong writes occurred in the recorded screens.

Run from the repository root with a fresh scratch directory. Files in the evidence bundle are keyed by starting seed. Outcomes in each group follow seed then lesson order. A plus means exact, a dash is a failure to store a procedure and x indicates a wrong write. The early count inside each result is a positive reply by question six. The early and late groups are the first and last eight lessons of each history.

```sh
mkdir scratch09
python -m experiments.dia03.group_study 2301 6 mixed scratch09/a.json
python -m experiments.dia03.group_study 2401 3 fixed scratch09/b.json
python -m experiments.dia03.group_study 2501 3 unrelated scratch09/c.json
python -m experiments.dia03.group_study 2601 8 mixed scratch09/d.json
python -m experiments.dia03.group_study 2701 4 three scratch09/e.json
python -m experiments.dia03.group_study 2801 6 mixed scratch09/f.json --shared
python -m experiments.dia03.selector_study 2001 6 blocks scratch09/g.json --confirm
python -m experiments.dia03.selector_study 2101 6 shuffle scratch09/h.json --confirm
python -m experiments.dia03.selector_study 2201 3 independent scratch09/i.json --confirm
python -m pytest -q tests/test_dia09.py
```

Gauntlet selfcheck and both calibrations passed, along with Palantiri doctor and the three shields through Level 9. They validate the infrastructure. These results are from the local finite-machine judge.

**Next decision.** Test whether evidence can justify adding a third explanation at a bounded search cost. Compare against a fixed two-group learner and include isolated erroneous examples before claiming that a new group represents a genuine skill.
