# Milestone IV | DIA-38 | Can AnRq recover after a misleading answer?

**Guard identified the exact bad reply in 53 of 144 late-error
interviews and pointed to the wrong reply once.** It recovered eight
more exact functions than Active, but neither paired interval excluded
zero. Keep Active as the default. A separate exploratory comparison
found that an extra reliable answer helped when chosen to distinguish
the remaining rules.

[Main registration](DIA38_PLAN.md) | [Extra-answer plan](DIA38_VERIFY_PLAN.md) | [Metrics](../../Experiment%20Result/BALAH/DIA38.json) | [Independent audit](../../tools/audit_dia38.py)

## Design

Two cohorts each contained 72 fresh read-once Boolean functions,
24 each with four, five and six relevant input bits. No function
repeated across the two cohorts, 12 smoke cases or DIA-35 through
DIA-37. The learner gets 24 initial labels, buys eight fixed labels,
then asks four questions from a pool of 128 unused inputs. The judge
reserves another 96 inputs. Exact recovery requires agreement on all
256 possible inputs.

Clean interviews have no wrong answers. Late interviews flip a single
answer among the last four, with 36 cases per turn across both cohorts.
Mixed interviews also flip one earlier label. Each policy experiences
the same error timing but can select different inputs. No policy sees
the error positions or target. All five run Repair at 32 through 36
observations, with 5,420 proposed rules per checkpoint. Identical public
fits are shared within worlds. The 10,800 logical searches required
4,920 distinct fits across the full cohorts.

## Exact rules recovered out of 144

| Policy | Clean | Late | Mixed |
|---|---:|---:|---:|
| Fixed, shuffled questions | 94 | 74 | 59 |
| Last, one adaptive question | 102 | 74 | 62 |
| Active, four adaptive questions | 119 | 86 | 67 |
| Review, Active transcript with correction | 119 | 90 | 73 |
| Guard, changes both questions and selection | 119 | 94 | 72 |

Review and Guard retain distinct rules with the fewest errors at the
32-label checkpoint. A rule survives one later disagreement. When a
single rule remains, it overrides the ordinary winner and can flag
a specific contradictory reply. Guard chooses questions that divide
these candidates, giving more weight to ones with no disagreement yet.
When that cannot distinguish them, it uses Active's ordinary vote.
The one-error tolerance and the voting rule were supplied by design.

Guard versus Active on Late showed six wins and one loss in the study,
then six wins and three losses in the repeat. The gains in percentage
points were 6.94 [0.00, 13.89] and 4.17 [-4.17, 12.50] using the
registered paired 95% bootstrap. None of the five fixed-budget
comparisons met the full criteria in both cohorts.

## What the flags mean

- On Late, Guard flagged 54 cases. It located the correct turn in 53,
  and in 52 of those 53 the final rule was also exact. The other 90
  interviews received no flag. High precision leaves many errors missed.
- On Clean it raised no final flags. On Mixed it identified 51 bad
  late answers and flagged seven correct replies. Only 43 of the 51
  correctly localized cases also recovered the full rule.
- In 64 Late interviews the rule was wrong immediately after the bad
  reply and there was at least one question left. Guard finished with
  the correct rule in 25. In the narrower subset where it was correct
  just before the error and wrong just after, it recovered in 21 of
  28 cases. Final-turn flips are excluded from both recovery counts.
  These are descriptive subsets selected by each policy's own trajectory.

## One extra verification

After examining the first fixed-budget study and before reviewing the
repeat, we registered a separate test. For ambiguous Guard interviews,
choose an additional input where the remaining rules split most evenly.
Compare it with the first remaining input in shuffled order. Both pay
for a **37th, reliable observation** in the same cases. Change the
decision only when the answer leaves one candidate.

| Late outcomes | Study | Repeat |
|---|---:|---:|
| Extra answers used per 72 | 46 | 44 |
| Guard at 36 observations | 47 | 47 |
| Random verification | 47 | 47 |
| Targeted verification | 51 | 52 |
| Paired gain in points | 5.56 | 6.94 |
| 95% interval | 1.39 to 11.11 | 1.39 to 13.89 |

The targeted check recovered nine additional late-error cases without
an exact regression. It also improved Mixed from 72 to 79 and left
Clean at 119. Both exploratory checks passed. The first cohort informed
the design, and the verifier never gave a wrong answer. Neither result
establishes that a further unreliable observation is worth buying.

**Next for DIA-39.** Test the value of verification under a strict
36-label limit. Let the learner reserve a question when uncertain.
Vary whether the verifier is independent, occasionally wrong, or
repeats an earlier mistake. Measure exact recovery, missed errors,
false alarms and unnecessary purchases against the same budgets.

## Verification and use

The Palantiri preflight and calibrations passed. Direct ARCH05, Stage 0
data checks, scalar parity, interrupted resume, G01 and G02 passed.
The audit checked the timing of reply corruption, prediction curves,
flag consistency, recovery counts and reserved scores. All histories
and summaries replayed deterministically apart from timing. This is a
parameter-free symbolic study. Neural INFRA02 needs a positive
parameter count, G03 lacked neural Stage 1 metrics and G04 lacked
sealed cases. There is no neural or sealed confirmation.

The [interview tool](../../tools/interview_dia37.py) accepts 24 or 32
integer input and binary label pairs. The same examples, seed, pool and
checkpoint resume an interrupted interview. Use a new checkpoint for
Guard because it can ask different questions. Review can use saved
Active answers. A flag reports the purchase number, input, observed
value and predicted alternative. It preserves the answer as given.
Pass `--verify-extra` with Guard only if a reliable additional reply
is available. Supply an explicit `--pool` of allowed unseen inputs
when protecting a private test set.

```powershell
../.venv/Scripts/python.exe -m tools.interview_dia37 examples.json --policy guard --checkpoint ../guard38.json
```

To reproduce use a fresh directory outside Git for each cohort
(smoke, study, repeat).

```powershell
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh38 --recovery --cohort study
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh38 --recovery --cohort study --replay
../.venv-cuda/Scripts/python.exe -m tools.audit_dia38 ../fresh38
../.venv-cuda/Scripts/python.exe -m tools.verify_dia38 ../fresh38
../.venv-cuda/Scripts/python.exe -m tools.verify_dia38 ../fresh38 --replay
```
