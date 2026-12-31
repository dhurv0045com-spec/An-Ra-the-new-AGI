# Milestone IV | DIA-35 | Keeping useful partial explanations

**Context recovered 482 of 512 functions (94.1%) at the same proposal
count as Wide, which recovered 322 (62.9%).** It cleared the registered
criteria in both cohorts. Changing only the last question in a separate,
exploratory test raised recovery to 503 of 512 (98.2%). That intervention
uses an additional search. Keep the original refit available for comparison.

[Registration](DIA35_PLAN.md) | [Last-question plan](DIA35_LAST_PLAN.md) | [Metrics](../../Experiment%20Result/BALAH/DIA35.json) | [Search](../../experiments/dia35.py)

## Why the change worked

A partial rule can predict the final answer poorly and still be essential.
Consider a candidate that combines two of five relevant bits. If its
output and the remaining three bits are identical in two examples, the
final answer must be identical too. Context tries every possible set
of remaining bits and counts contradictory public pairs. It keeps
distinct functions with the fewest unavoidable contradictions, breaking
ties by the existing score. No teacher catalog enters the learner.

Each world uses five distinct bits out of eight and all three of AND,
OR and XOR. The three shapes are a chain, two pairs joined before the
last leaf (fork), and a triple joined to a pair (split). Stress restricts
split to a final XOR with all three operators below it. Functions are
unique across all 528 worlds including smoke. They are new instances
inside a supplied grammar. No model was trained across worlds.

The four arms see exactly the same 24 initial examples and 12 answers
chosen by DIA-34's frozen policy. Another 96 inputs are reserved. Exact
recovery means the predicted rule agrees on all 256 inputs.

| Exact rules, study / repeat | Current | Wide | Distinct | Context |
|---|---:|---:|---:|---:|
| Chain | 59 / 61 | 59 / 61 | 59 / 61 | 60 / 59 |
| Fork | 30 / 28 | 31 / 34 | 31 / 36 | 59 / 60 |
| Split | 19 / 28 | 26 / 35 | 27 / 37 | 58 / 58 |
| Stress | 36 / 32 | 39 / 37 | 39 / 37 | 64 / 64 |
| Total per 256 | 144 / 149 | 155 / 167 | 156 / 171 | 241 / 241 |

Current keeps 16 candidates. Wide keeps 32. Distinct keeps the 32
best unique predictions. Context changes their ranking. Each width-32
arm generated 8,732 forward proposals and attempts, or 10,868 with
reverse search. Current used 4,412 and 6,548 respectively. Only Context
reached 80% exact by the forward checkpoint. Its final exact count
equaled the forward count in both cohorts.

- Context beat Wide by 33.59 percentage points in the study (paired
  95% bootstrap interval 27.73 to 39.45) and 28.91 in the repeat
  (23.44 to 34.77). Context won 87 / 76 worlds and lost 1 / 2.
- Against Distinct, gains were 33.20 points (27.34 to 39.06) and
  27.34 (21.88 to 33.20). Removing duplicates alone explains little.
- Reserved accuracy improved by 6.70 / 6.29 points versus Wide. On
  repeat chains Context lost two exact matches and 0.23 reserved points,
  inside the two-point limit. Most gains came from branching rules.
- CPU cost matters. For 256 clean and 64 corrupted refits per cohort,
  Context took 22.77 / 22.23 CPU seconds versus 10.66 / 9.94 for Wide
  in the first executions. These timings exclude acquisition and judging.
  The proposal counts do not charge the extra pair comparisons.

## What still failed

Context retained every one of the 768 target subtrees at the relevant
pruning steps in each cohort. It proposed the target in 256 / 256 worlds
versus 168 / 178 for Wide. The remaining 30 errors were final selection
errors. None had a strictly better target by cost and gate count.

After the runs, a separate [audit](../../tools/audit_dia35.py) enumerated
141,120 distinct functions in the teacher family. The initial answers
uniquely determined 103 / 122 targets within that family. After the
purchases that rose to 231 / 234. Of the 30 Context errors, 22 had
multiple consistent teacher functions. The other eight were unique in
that family, while the learner's grammar also allows other rules.

On matched subsets, flipping two initial labels after acquisition
reduced Context from 61 to 54 and 63 to 58 correct out of 64.
Wide dropped from 37 to 28 and 41 to 35. This tests refit robustness.
It does not test the effect of corrupt answers on acquisition.

## One more iteration with the same label budget

After the first study and before reviewing the repeat, we registered
[an intervention](../../tools/last_dia35.py). Keep the first 11 purchases.
Search among the public examples for distinct rules with zero errors.
Choose the last input that most evenly divides these rules. Fall back
to the original question when there is no disagreement. This adds
10,868 proposal attempts per world, including fallbacks, for a total
of 21,736 across the two refits.

| Clean worlds | Study | Repeat |
|---|---:|---:|
| Questions changed | 38 | 30 |
| Exact gains / losses | 9 / 0 | 12 / 0 |
| Exact recovery | 250 / 256 | 253 / 256 |
| Gain in points and paired 95% interval | 3.52 [1.56, 5.86] | 4.69 [2.34, 7.42] |

Both secondary checks passed. The first cohort informed the design.
Use these as exploratory results. The smoke sample changed no questions
and did not meet either improvement criterion.

**Next test for DIA-36.** Hide the number of relevant inputs. Compare
the current five-bit assumption with a search over multiple possible
sizes on new four-, five- and six-bit rules. Extend the grammar equally
for every arm. Match CPU time as well as labels, and test the last
question independently under both clean and noisy acquisition.

## Verification and use

Palantiri Level 10 preflight and both calibrations passed. The direct
IVIL ARCH05 check, causal Stage 0, scalar versus packed evaluation and
resume after six questions passed. This parameter-free policy cannot
satisfy neural INFRA02. GAUNTLET measured four Stage 0 data checks
and passed G01 and G02. G03 lacked neural Stage 1 metrics, and G04
lacked sealed cases. All three cohorts and the follow-up replayed
exactly apart from CPU timings. The repeat commit added the audit,
progress entry and intervention plan without changing experiment code.
This is a symbolic result without Janus training or sealed confirmation.

Use the optional Context refit on a public JSON list of integer input
and binary label pairs, or on a completed DIA-34B interview. Reuse the
original policy, pool seed, budget and checkpoint. A completed interview
requires no new answers. The exploratory last question is a separate
research tool.

```powershell
../.venv/Scripts/python.exe -m tools.discover_dia33 docs/BALAH/DIA33_example.json --refit context
../.venv/Scripts/python.exe -m tools.query_dia34b docs/BALAH/DIA33_example.json --checkpoint ../interview35.json --refit context
```

For reproduction use a fresh directory outside Git for each cohort,
replacing study with smoke or repeat as needed. The last-question tool
writes one new file and checks it on replay.

```powershell
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh35 --pruning --cohort study
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh35 --pruning --cohort study --replay
../.venv-cuda/Scripts/python.exe -m tools.audit_dia35 ../fresh35
../.venv-cuda/Scripts/python.exe -m tools.last_dia35 ../fresh35
../.venv-cuda/Scripts/python.exe -m tools.last_dia35 ../fresh35 --replay
```
