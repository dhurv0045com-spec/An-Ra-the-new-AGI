# Milestone IV | DIA-39 | Can one more answer hurt?

**Keep Active as the interview default.** Our proposed final question
did not beat a balanced split twice. With a verifier that makes an
independent error one time in four, Isolate gained 3.01 percentage
points in study and lost 3.24 in repeat. It also discarded many correct
rules when the first 35 answers were clean.

[Plan](DIA39_PLAN.md) | [Correction](DIA39_CORRECTION.md) | [Metrics](../../Experiment%20Result/BALAH/DIA39.json) | [Audit](../../tools/audit_dia39.py)

## Decisions under one shared ceiling

There were 216 new Boolean functions in two cohorts of 108, each with
36 four-, five- and six-input functions. An additional nine smoke
tests are excluded throughout. The learner saw 24 examples, bought
eight fixed answers, then used Guard for three adaptive questions.
All six policies shared these observations and four searches of 5,420
proposals. They never received the true function or error location.
Success means matching all 256 outputs. We separately checked the 96
inputs never in the query pool.

Hold accepts the current decision. Split seeks an even vote. Isolate
seeks a reply that would single out a different rule. Random takes
the first shuffled unused input and Repeat rechecks a recent answer.
A verification changes the rule only when exactly one candidate
agrees. Guard buys a fresh label and runs a fifth search. Every
policy receives at most 36 labels, counting rechecks. We committed
each action before scoring both possible replies. Fractional counts
below are **expected exact recoveries** over the same 216 worlds.

| Policy | Clean prefix | One late error | Early and late errors | Last answers bought, late | Late with reliable check | Late with echo |
|---|---:|---:|---:|---:|---:|---:|
| Hold | 173 | 114 | 74 | 0 | 114 | 114 |
| Random | 170.25 | 114 | 74.25 | 152 | 116 | 114 |
| Repeat | 164.25 | 119.25 | 79 | 152 | 128 | 102 |
| Split | 165.50 | 116.75 | 78.50 | 152 | 126 | 116.75 |
| Isolate | 149 | 116.50 | 76.75 | 151 | 136 | 116.50 |
| Guard | 169.50 | 113.50 | 79.75 | 216 | 140 | 113.50 |

The first three columns assume an independent 25% error on the final
answer. Reliable means zero. Echo returns the previous answer for
rechecks, retaining 25% error on fresh questions. Echo changes both
dependence and the marginal error rate on rechecks. The two effects cannot be separated by this comparison.

## What failed

| Isolate minus Split on late errors | Study | Repeat |
|---|---:|---:|
| Expected gain in points | +3.01 | −3.24 |
| Paired 95% interval | −0.69 to +7.41 | −5.79 to −0.46 |
| Better / worse / tied worlds | 8 / 11 / 89 | 2 / 20 / 86 |
| Worst reserved change in points | −1.58 | −1.93 |

Each interval resamples 108 paired worlds 10,000 times. Better and
worse compare each world's expected exact recovery. No verification
policy earns promotion from this comparison. On late errors Isolate
repaired an expected 16.5 incorrect decisions and damaged 14 correct
ones. Of 151 purchases, 96.75 left the decision unchanged. On clean
prefixes, 25.5 damaged decisions overwhelmed 1.5 repairs.

At 35 labels, Guard identified the erroneous reply 60 times, missed
156 and made one false accusation in the late condition. It raised
three false alarms on clean data. Under mixed errors it localized 47
and missed 169 with 17 false accusations. An erroneous accusation
counts as a miss too. The correct rule survived in 184 late and
110 mixed cases. It was absent from the surviving set in 98 of the
142 mixed failures at 35. Reordering that set alone cannot fix them.

## Checks and limitations

The first implementation shared a random stream between input order
and the early error position. We recorded the defect, separated the
streams and reran everything. The audit compared all 225 clean and
late transcripts and both final outcomes against the first version.
They were unchanged. Only corrected mixed outcomes are used.

Palantiri and GAUNTLET preflights, direct ARCH05, Stage 0, scalar
parity and resume passed. Both campaigns and smoke replayed exactly
apart from timing. The scalar audit reconstructed the choices,
checked each answer and rescored both possible outcomes. The two
full executions used 66.70 process seconds in the trial loop, with
3,456 distinct searches including counterfactual replies. The
16,200 logical searches count one realized answer per policy.

**G01 failed across all six arms** because stopping changes exposure.
G01 passed on Split, Random and Repeat, which bought answers in
exactly the same cases. G02 passed on the reliable late sample.
No adapter errors occurred. G03 and G04 lacked neural training
metrics and sealed cases. This is symbolic evidence only.

Palantiri should preserve actual mean label cost in addition to the
declared ceiling. GAUNTLET should report matched and variable
exposure groups separately so an early stop remains auditable.

## Reproduce and use

Use a separate folder outside Git for each of smoke, study and repeat.
For the optional comparison with pre-correction data, pass the matching
original cohort folder to the audit with `--original`.

```powershell
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh39 --verification --cohort study
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh39 --verification --cohort study --replay
../.venv-cuda/Scripts/python.exe -m tools.audit_dia39 ../fresh39
../.venv/Scripts/python.exe -m tools.interview_dia37 examples.json --policy split --checkpoint ../split39.json
```

The CLI accepts 24 or 32 input-answer pairs. Pass `--pool` to limit
access to allowed inputs and a distinct checkpoint for each policy.
Use `hold`, `random`, `split`, `repeat` or `isolate` for the new options.
Repeat keeps both answers. Guard and its optional 37th answer from
DIA-38 remain separate.

**Next experiment.** Learn how much weight to assign each source of
evidence from older cases, freeze that ranking rule and test it on
new functions with identical answers and search budgets.
