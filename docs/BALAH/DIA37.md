# Milestone IV | DIA-37 | Which evidence should survive?

**Choosing the final four questions recovered 46 additional rules when
two initial labels were wrong.** Both methods used 36 observations. The
adaptive policy spent five searches instead of one. This is an exploratory
result on fresh four-, five- and six-input Boolean rules. The original
fixed-question comparison did not clear its two-cohort criterion.

[Fixed plan](DIA37_PLAN.md) | [Question plan](DIA37_QUERY_PLAN.md) | [Curated metrics](../../Experiment%20Result/BALAH/DIA37.json) | [Independent audit](../../tools/audit_dia37.py)

## Test design

Each cohort used 96 distinct eight-bit truth tables, 32 per size. Every
rule uses AND, OR and XOR. We excluded previous DIA-35 and DIA-36 targets.
The 12 smoke cases are outside both totals. The search receives no target
size, panel, noise positions or clean labels. It starts with 24 labels,
buys 12 from a pool of 136 and cannot buy any of the 96 reserved inputs.
Exact recovery requires all 256 clean outputs to match.

Each fixed comparison uses the same 36 inputs in all conditions.
The first two initial labels or the first two purchased labels are
flipped in the respective noise conditions. All remaining labels are
accurate. The original DIA-36 study used adaptive acquisition, so its
raw scores are not a baseline for these fixed interviews.

| Exact rules out of 192 | Clean | Two initial errors | Two purchase errors |
|---|---:|---:|---:|
| Flex, contradictory pairs | 124 | 59 | 63 |
| Repair, minimum label changes | 123 | 70 | 81 |
| Trust, triple purchase weight during pruning | 123 | 75 | 49 |
| Rerank, triple weight during pruning and selection | 126 | 80 | 10 |
| Repair with four adaptive questions | 164 | 116 | 121 |
| Adaptive with all earlier proposals retained | 164 | 114 | 122 |

## What changed during search

A single wrong observation can disagree with many correct ones. Within
each group sharing the same partial output and remaining input values,
Flex counts all disagreeing pairs. Repair counts the smaller label group.
For example, nine positives and one negative cost nine contradictions
but require just one repair. The beam keeps 16 distinct predictions.
Neither method is given the true number of relevant inputs.

On initial noise, Repair proposed the true function in 120 of 192
worlds versus 94 for Flex. It recovered 70 versus 59. The paired study
gain was 2.08 points (95% interval -4.17 to 8.33), and the repeat gain
was 9.38 (2.08 to 16.67). Only the repeat cleared the registered rule.

The trust assumption broke when paid evidence was unreliable. Giving
purchases triple weight during pruning cost 32 exact rules versus
Repair. Applying it again to final selection cost 39 more, even though
Trust and Rerank considered identical candidates. Leave this disabled.

## A separate test of the last four questions

After the first fixed study, we registered a follow-up before inspecting
the repeat. It uses the identical first 32 observations. After each new
answer, Repair ranks distinct candidate predictions by fit and complexity.
Of the remaining inputs, the learner asks where the top 64 candidates'
weighted vote is closest to an even split. The ordinary final search uses
only the proposals generated after answer 12.

| Initial noise | Study | Repeat |
|---|---:|---:|
| Fixed Repair | 36 / 96 | 34 / 96 |
| Adaptive Repair | 57 / 96 | 59 / 96 |
| Gains / regressions | 24 / 3 | 26 / 1 |
| Exact improvement in percentage points | 21.88 | 26.04 |
| Paired 95% bootstrap interval | 12.50 to 31.25 | 16.67 to 35.42 |
| Reserved accuracy change in points | +3.32 | +4.50 |

The adaptive comparison cleared both secondary checks. Keeping the
union of every earlier search did not. Gains apply to this synthetic
family and this corruption schedule. The final four answers were always
correct, even in the purchase-error panel. There is no evidence yet
that this policy survives errors arriving while it adapts.

**Next for DIA-38.** Randomize when erroneous answers arrive, including
the final four purchases. Compare the four-question policy with a
single adaptive question and a matched-compute fixed control. Score
how often an early misleading reply sends later questions off course.

## Costs and verification

Each fixed refit considered 5,420 proposals. Rerank reused the Trust
beam. The four-question policy required five refits or 27,100 proposals.
Across three conditions in 96 worlds, fixed Repair took 6.125 / 6.36 CPU
seconds. The exploratory comparison including acquisition, both final
selections and judging took 39.80 / 42.23 seconds. Timing scopes differ.
Every fixed arm stayed inside the registered CPU allowance.

Palantiri preflight and GAUNTLET calibrations passed. Direct ARCH05,
Stage 0 data checks, scalar parity, resume after six purchases, G01 and
G02 passed. The independent audit checks noise positions, purchases,
feature sensitivity, the full truth table, reserved outcomes and final
costs. Smoke, study, repeat and the exploratory runs replayed exactly
apart from timing. Neural INFRA02 requires positive parameter counts.
G03 lacked shared neural metrics and G04 lacked sealed cases. This is
symbolic evidence only. No Janus weights were trained.

## Try the interview

The [interview tool](../../tools/interview_dia37.py) accepts a JSON
list of 24 integer input and binary output pairs. With 32 pairs it
treats the last eight as purchases and asks only four questions. An
optional `--pool` file restricts queries to an ordered list of permitted
unseen inputs. Supply the same examples, seed and pool on restart.
Without a pool the tool samples unseen inputs, so supply one when
specific test inputs must remain private.

```powershell
../.venv/Scripts/python.exe -m tools.interview_dia37 examples.json --checkpoint ../answers37.json
```

For reproduction use fresh external directories for smoke, study and
repeat. Run each command from the BALAH repository.

```powershell
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh37 --reliability --cohort study
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh37 --reliability --cohort study --replay
../.venv-cuda/Scripts/python.exe -m tools.query_dia37 ../fresh37
../.venv-cuda/Scripts/python.exe -m tools.query_dia37 ../fresh37 --replay
../.venv-cuda/Scripts/python.exe -m tools.audit_dia37 ../fresh37
```
