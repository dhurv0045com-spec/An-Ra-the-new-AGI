# Milestone IV | DIA-40 | Can older corrections improve a new decision?

**Yes, in a specific noisy simulator.** An eight-coefficient model
trained on DIA-39 increased expected exact recovery from 53.97% to
62.62% on 216 new Boolean functions. It passed all three registered
comparisons in both cohorts. It also lost ground on clean prefixes.
Keep it available as an opt-in policy and leave Active as the default.
Active was not evaluated here.

[Plan](DIA40_PLAN.md) | [Frozen coefficients](../../experiments/dia40_weights.json) | [Results](../../Experiment%20Result/BALAH/DIA40.json) | [Independent audit](../../tools/audit_dia40.py)

## What was learned

Each interview starts with 24 examples. Guard buys eight fixed
answers and four adaptive answers. It searches at observations 32
through 36. Its final decision, its decision one step earlier and
the remaining rules from the first search form a common list of
candidates. The four policies see identical replies and options.

The new ranker learns eight weights. It counts disagreements separately
on the first 32 replies, the next three and the final answer. It also
uses rule length, membership in the surviving set, agreement with each
of Guard's two decisions and perfect consistency through 35. The
programmer supplied the search, these measurements and the simulator.
Only the ranking weights were fitted. A second model used shuffled
supervision. A fixed comparator minimizes twice the total errors plus
the number of gates.

Calibration used both corrected DIA-39 cohorts with access to the old
simulator's exact answer keys. From 1,296 possible reply outcomes,
700 offered a choice containing the correct rule, 288 had only the
correct option and 308 lacked it. Only the 700 informative outcomes
trained the conditional logit. Calibration required 432 search
reconstructions and 7.45 process seconds. Repeating calibration in a
new process produced identical weights. Both weight vectors were
frozen before generating DIA-40 results. No fitting took place during
the new interviews.

## Primary comparison

Each cohort contains 108 new functions, equally split across four,
five and six relevant inputs. Every function is evaluated in three
conditions. Clean supplies 35 correct answers. Late flips one of
answers 33 to 35. Mixed also flips one earlier answer. Each branch
gets one final reply after committing to the same question. We weight
the correct final reply by 0.75 and the wrong one by 0.25. The paired
bootstrap resamples whole functions, retaining their conditions and
both possible answers together. Exact recovery requires all 256
outputs to match.

| Learned advantage in percentage points | Study, 95% interval | Repeat, 95% interval |
|---|---:|---:|
| Against Guard | +8.95 [5.63, 12.50] | +8.33 [5.48, 11.27] |
| Against the fixed penalty | +8.80 [5.48, 12.35] | +8.02 [5.17, 10.96] |
| Against shuffled supervision | +20.60 [14.97, 26.39] | +18.83 [12.35, 25.62] |

All six lower bounds are positive. The worst regression on the 96
reserved inputs was 1.10 points, inside the two-point limit. This
guardrail measures individual outputs. It can miss regressions in
whole-rule recovery, as the clean results show.

## Where it helped and where it hurt

Expected exact functions out of 216 in each condition, with a 25%
independent error on the last reply. The two final answers are
counterfactuals for a single question. Fractions denote expectations.

| Prefix | Guard | Fixed penalty | Shuffled | Learned | Correct option available |
|---|---:|---:|---:|---:|---:|
| Clean | 160.75 | 160.75 | 103 | 152.75 | 182.75 |
| Late | 104.75 | 105.50 | 94 | 138 | 179 |
| Mixed | 84.25 | 85 | 81 | 115 | 130 |

The learned policy repaired 34 decisions and damaged 0.75 in Late.
In Mixed it repaired 33.25 and damaged 2.50. On clean prefixes it
repaired four and damaged twelve. Even a perfect choice among these
options would miss an expected 86 mixed cases. Better selection alone
cannot eliminate that shortfall.

### How much noise justifies using it?

The following reweighting is exploratory. Among noisy prefixes it
assumes equal shares of Late and Mixed. With a 25% final error,
the change in expected exact counts versus Guard is −8 for an all-clean
population and +32 for an all-noisy population of the same size.
The estimated crossover is 20% noisy prefixes. The paired 95% interval
for the gain there spans −2.51 to +2.37 points. Treat that estimate
as uncertain.

With a reliable final reply, the clean loss grows to 15, the late gain
falls to 13 and the mixed gain to 14. The crossover rises to 52.6%.
The equal-condition gain is then only 1.85 points with a descriptive
95% interval of −0.31 to +4.17. The registered result depends on the
error distribution. It does not give a universal deployment rule.

### An attempted fix

After study, before seeing repeat, we [registered a separate check](DIA40_VETO_PLAN.md).
Keep Guard's rule whenever it fits every observed answer. At 25%
final error, this recovered 5.5 and 3.75 additional clean cases in
study and repeat. It lost 11 and 8.25 late cases, respectively, and
left Mixed unchanged. A wrong rule can fit a misleading reply exactly.
The safeguard failed in both cohorts and stays out of the CLI.

## Verification and use

Palantiri preflights, direct ARCH05, Stage 0, scalar parity, resume
and GAUNTLET G01 and G02 passed. G03 and G04 lacked neural training
metrics and sealed cases. The smoke and both full executions replayed
exactly except for timing. After a workspace disconnection, the repeat
replay restarted against saved histories. An independent scalar audit
reused the original Guard search and reconstructed all 5,184 choices
across the full cohorts, including both possible replies. It checked
answers, order, features, selections, predictions and totals.
The two cohort commits differ only in the safeguard registration and
progress log. Code and weights are identical.

The fresh trials used 77.52 process seconds, sharing 3,456 distinct
searches across alternatives and counterfactuals. Counting one
realized reply per policy gives 12,960 logical searches. This is
evidence about supervised transfer between related symbolic tasks.
No neural checkpoint changed and no sealed confirmation was run.

Use the learned option with 24 or 32 input-answer pairs. The result
includes the Guard rule for comparison. Give it a separate checkpoint
and an ordered pool of permitted questions.

```powershell
../.venv/Scripts/python.exe -m tools.interview_dia37 examples.json --pool pool.json --policy learned --checkpoint ../learned40.json
```

To reproduce, use a new directory for each of smoke, study and repeat.
Use a new file when rebuilding calibration from the corrected DIA-39
archive. The tracked weights are sufficient for inference and evaluation.

```powershell
../.venv-cuda/Scripts/python.exe -m tools.train_dia40 ../M4-53cd3006 ../rebuilt40.json
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh40/study --transfer --cohort study
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh40/study --transfer --cohort study --replay
../.venv-cuda/Scripts/python.exe -m tools.audit_dia40 ../fresh40/study
../.venv-cuda/Scripts/python.exe -m tools.veto_dia40 ../fresh40/study
../.venv-cuda/Scripts/python.exe -m tools.veto_dia40 ../fresh40/study --replay
../.venv-cuda/Scripts/python.exe -m tools.compare_dia40 ../fresh40
```

Create the parent directory first. Run the final comparison once both
full cohorts exist. Palantiri should record historical calibration cost
alongside current purchases. GAUNTLET should distinguish whole-rule
recovery from accuracy on a sampled answer.

**Next for DIA-41.** Test whether earlier, observable feedback about
a source's reliability can help select a rule when the error rate
changes. Compare against always using Guard and always using the
frozen ranker. Include a test where the source changes without warning.
