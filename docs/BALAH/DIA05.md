# DIA-05 | Can the learner infer what lesson comes next?

26 December 2026 · local CPU study · BALAH cbf45e10

[Learning code](../../experiments/dia03/induce.py) · [Independent judge](../../experiments/dia03/scholar_study.py) · [Outcomes](../../Experiment%20Result/BALAH/DIA05.json)

**A stored procedure can help AnRq choose a question about the next procedure.** Across eight histories, Scholar predicted a longer target from a sequence of earlier skills. To learn what the target meant, the learner also had to test where it mattered. Transferring the right question could otherwise produce a confident error.

## What the learner was given

Each earlier lesson asks whether a string ends with a hidden word. A teacher answers one binary question at a time. The schedule alternates short source words with transformed words. For each history the generator shuffles the transformation table and chooses a reading direction. Source words are length three. A new length-four source skill comes before the scored lesson.

The learner receives stored finite machines in order. It extracts a shortest input that changes each machine's initial response. It searches for a compact mapping between adjacent inputs, considering both alternating phases, forward or reversed reading, current-symbol or adjacent-symbol context, and one to three output symbols per step. It tries different segment boundaries. A candidate needs three distinct supporting sources. Consistency earns credit and larger tables cost more. The resulting rule proposes questions. No predicted answer becomes a teacher label.

I supplied the alternating structure as a hypothesis, the mapping language, the scoring rule and the later boundary check. This is evidence of program induction in a designed family. It leaves open whether AnRq can develop its own representation for an unforeseen task.

## Failure and repair

- Seeds 511–518. The first proposal hit the hidden trigger in all 24 cases. All 24 suffix machines were exact. When the same trigger applied at the beginning of a string, 23 wrong machines were saved and one was deferred. Insertion and empty controls each solved 2/24 suffix cases.
- Seeds 611–618. Checking extensions only when they contradicted the candidate's expected label failed. Both the original and modified learners saved 22 wrong prefix machines. For example, one accepted `srrsrssrr` because it had merged an initial s with the empty state. The true rule required `rrsrssrr` at the beginning.
- Seeds 711–718. The repaired learner now buys each one-symbol extension on both sides of the first informative word. If a formerly indistinguishable prefix gives a different response, that word becomes a distinguishing test before more states merge. It solved 24/24 prefix and 24/24 suffix trials over the same 24 triggers. The original scored 1 and 24. On unrelated endings the repair got 3/24 versus 5/24 for empty memory. This correction was made by the developer after inspecting failure.

The judge traverses the reachable product of target and learned machines. Passing requires agreement on all finite strings after reload. A consistent but incorrect write counts as wrong. Unfinished or uniformly answered lessons do not count as solved. Three cases share each prior education. Prefix and suffix are paired alternatives. These are exploratory trials.

## Harder check with variable output lengths

Seeds 811–818 use pieces of lengths 1, 2, 2 and 3. The first proposal hit 18/24 triggers. One trigger duplicated an earlier lesson in its history. The table excludes that case for related tasks. The independent row includes all 24 draws.

| Exact procedures | Standard | Double | No history, standard | Mispaired history, standard |
|---|---:|---:|---:|---:|
| Suffix | 10/23 | 19/23 | 3/23 | 3/23 |
| Prefix | 10/23 | 20/23 | 1/23 | 2/23 |
| Unrelated | 2/24 | 5/24 | 3/24 | 3/24 |

Standard permits 128 answers and 1,024 input symbols. Double repeats identical cases with twice both limits. Prior education costs 16 lessons of 160 answers plus another 160 for the source skill. It uses the earlier loop strategy, and missing procedures keep their chronological slots without supplying a contrast. No-history and mispaired arms use the same boundary procedure. Mispaired rotates earlier transformed skills one slot while preserving the sources. The experiment does not price CPU search against querying.

The larger budget helped all strategies. Across all 24 prefix trials the boundary learner solved 21 with no wrong writes. With the same budget but no boundary check, Scholar solved nine and saved eleven incorrect machines. On unrelated endings the empty control still beat the repaired learner, six to five. A useful forecast alone does not explain the result.

**Next question.** Can the learner select its own counterexample tests when a familiar trigger has a new meaning? Preserve this hand-designed check as a comparison and test rules that depend on internal position or ordering. The existing neural model and owner notebooks are unchanged.

## Reproduction

Use an existing scratch directory for raw rows. The current evaluator includes controls added after the early screens. Their extra columns will appear on replay. The archived evidence retains only arms actually run.

```sh
python -m experiments.dia03.scholar_study 511 scratch/scholar.json
python -m experiments.dia03.scholar_study 611 scratch/scholar2.json
python -m experiments.dia03.scholar_study 711 scratch/scholar3.json
python -m experiments.dia03.scholar_study 811 scratch/scholar4.json --variable
python -m experiments.dia03.scholar_study 811 scratch/scholar5.json --variable --double
python -m experiments.dia03.scholar_report scratch scratch/DIA05.json
python -m pytest -q tests/test_dia05.py
```

In the evidence, + means exact, x means wrong write and - means no write. Each string follows seed then case order. The counts for labels and symbols are totals across all 24 trials. The CPU judge is specific to these finite machines. The unchanged Gauntlet and Palantiri infrastructure passed its earlier local checks. No general benchmark score or neural training is claimed.
