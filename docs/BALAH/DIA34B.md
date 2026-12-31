# Milestone IV | DIA-34B | When better questions are insufficient

**Keep the original DIA-34 policy as the default.** Rebuilding the
candidate list helped on average, but neither variant met the registered
criteria. A separate diagnostic recovered all 20 missed parity rules
from the same answers by expanding the final search.

[Registration](DIA34B_PLAN.md) | [Diagnostic plan](DIA34B_REFIT_PLAN.md) | [Metrics and provenance](../../Experiment%20Result/BALAH/DIA34B.json) | [Teacher tool](../../tools/query_dia34b.py)

## The controlled comparison

Each world supplies 24 initial labels, 136 possible questions and 96
reserved inputs. Each arm asks 12 questions. Frozen keeps the original
64 candidate rules and updates their weights. Refresh replaces those
rules after questions four and eight. Explore adds a random fallback
when every minority vote is below 1%. Random takes the first 12 inputs
in shuffled order. All arms use identical refit budgets. Each cell
gives exact recoveries in the study / fresh-seed repeat. Exact recovery
requires agreement on all 256 inputs.

| Panel | Frozen | Refresh | Explore | Random |
|---|---:|---:|---:|---:|
| Chain | 62 / 62 | 64 / 64 | 64 / 64 | 47 / 47 |
| Balanced | 62 / 63 | 62 / 63 | 62 / 63 | 47 / 51 |
| Two initial errors | 44 / 53 | 52 / 56 | 52 / 56 | 16 / 23 |
| Five-way parity | 51 / 59 | 50 / 58 | 50 / 60 | 53 / 60 |
| Total per 256 | 219 / 237 | 228 / 241 | 228 / 243 | 163 / 181 |

Refresh won 15 worlds and lost six against frozen in the study. It
won ten and lost six in the repeat. The paired 95% bootstrap intervals
for improvement were **+3.52 points [0.00, 7.03]** and **+1.56
[-1.56, 4.69]**. Both lower bounds had to exceed zero. Refresh also
trailed random on reserved parity inputs by 3.24 points in the study
and 1.12 points in the repeat. The allowed loss was two points.

Explore used the fallback 641 / 749 times out of 3,072 questions.
Its gains over frozen were +3.52 [0.00, 7.03] and +2.34 [-0.78, 5.47].
Its first parity loss was 3.92 points. Neither policy qualifies.

## What changed during the interview

| Refresh measure | Initial | 4 questions | 8 questions | 12 questions |
|---|---:|---:|---:|---:|
| Exact recovery | 116 / 121 | 165 / 183 | 216 / 224 | 228 / 241 |
| Truth present among candidates | 184 / 196 | 214 / 225 | 231 / 239 | Final refit |

All three disagreement policies first reached 80% exact at the
eight-question checkpoint, after 32 observations. Random never reached
it. Of the 28 / 15 refresh failures, 25 / 14 started without the true
function among the candidates. On matched copies of the noise panel,
refresh recovered 63 / 63 clean rules and 52 / 56 corrupted rules out
of 64. The resulting 17.19 / 10.94 point gaps measure sensitivity to
two bad initial labels. They do not establish a specific shortcut.

## A second test isolated a search failure

An independent scalar audit found that the true program beat the
returned program on the learner's own cost in all 14 / 6 missed
refresh parity cases. The true expression is legal in the original
grammar. A search that evaluated it at the final refit would have
preferred it.

After seeing the study, we registered two 630-expression libraries
before inspecting the repeat. The refit reads only the same public
labels and the incumbent. It retains the incumbent on equal cost.
Each library covers the same subsets of two to five input bits.
One repeats a single operator within each rule. The other cycles
operators within a rule.

| Final search on refresh transcripts | Study | Repeat | Exact total | Reserved correct out of 49,152 |
|---|---:|---:|---:|---:|
| Original | 228 | 241 | 469 | 47,896 |
| Mixed operators | 228 | 241 | 469 | 47,896 |
| Uniform operators | 242 | 247 | 489 | 48,851 |

Uniform recovered every missed parity rule, with zero exact regressions
and no gains on other panels. This library explicitly supplies every
five-way XOR target. The result shows that the existing observations
were sufficient to select those rules when offered. The same test
cannot establish discovery of an unfamiliar rule family.

**Next experiment.** Test whether a search that preserves distinct
partial explanations can recover unseen mixed-operator compositions
under a fixed proposal budget. Compare against the current beam and
an equally expensive wider beam. Exclude the uniform library. Track
when the correct partial rule is dropped and whether the final
selection would prefer it. Keep the question transcript fixed first
so an improvement can be attributed to search.

## Verification and limits

The study ran at `a9e491e5` and the repeat at `8a3975ab`. Only tools,
tests, the follow-up plan and the progress log changed between them.
The smoke run and both cohorts replayed with identical plans,
histories and reports. The scalar audit covered 2,560 full-cohort
sessions including matched clean copies. Refit decisions replayed after
clearing caches. Palantiri checked scalar versus packed execution and
exact policy recovery from a six-answer transcript. Future answer
changes did not affect earlier choices in the ARCH05 probe.

The general IVIL subject validator rejected the zero parameter count
at INFRA02. The symbolic policy has no neural weights. The applicable
ARCH05 hook was checked directly and the IVIL Stage 0 kill gate passed.
GAUNTLET v4 Stage 0 passed four data checks. G01 and G02 passed on
the sampled reserved outcome. G03 lacked shared neural Stage 1
metrics and G04 lacked sealed cases. The study is exploratory.
No Janus training or sealed confirmation was performed.

## Reproduce

Use a fresh folder outside Git. Run again with `--replay` and repeat
with `--cohort repeat` in a separate folder. The final command starts
an interactive interview. Rerun it with the same checkpoint to resume.

```powershell
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh34b --refresh --cohort study
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh34b --refresh --cohort study --replay
../.venv-cuda/Scripts/python.exe -m tools.refit_dia34b ../fresh34b
../.venv/Scripts/python.exe -m tools.query_dia34b docs/BALAH/DIA33_example.json --policy refresh --checkpoint ../interview.json
```
