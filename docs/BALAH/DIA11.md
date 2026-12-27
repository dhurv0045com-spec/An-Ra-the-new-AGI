# DIA-11 | What does a one-off observation buy?

**Decision** Keep DIA-10 adaptive voting. A second active group after a single exception was a diagnostic concern. The paired test found no measurable loss on subsequent common tasks from keeping it available. Suppression lost rare solves.

## Local acquisition study

Each entry compares adaptive / provisional in that order. Exact means a saved machine equivalent on all inputs. Early means a first positive within six questions. Hit cost sums first-positive question numbers with misses charged 129. This is a censored latency score, separate from actual label use.

| Slice | Lessons per arm | Exact | Early | Hit cost | Labels used |
|---|---:|---:|---:|---:|---:|
| Three shuffled mappings | 96 | 81 / 79 | 27 / 27 | 1609 / 1616 | 11603 / 11599 |
| Last half of three | 48 | 45 / 45 | 15 / 15 | 523 / 528 | 5784 / 5786 |
| After single exception | 60 | 47 / 47 | 46 / 46 | 1729 / 1729 | 7282 / 7282 |
| First return | 6 | 4 / 3 | 1 / 1 | 346 / 389 | 746 / 751 |
| Following two returns | 12 | 9 / 8 | 1 / 1 | 392 / 394 | 1441 / 1441 |
| Common after return | 18 | 15 / 15 | 15 / 15 | 372 / 372 | 2158 / 2158 |

No incorrect saves. Failures were abstentions. Three-rule seeds 3401–3406 repeat the adaptive arm on fresh histories. Seeds 3501–3506 use mapping A except for lesson 6 (B), with B also on 11, 13 and 16 in the return condition. The first ten lessons have identical recorded outcomes across forks, checked at runtime. Slices overlap and lessons within a history are dependent. Two of six first returns lacked a source forecast. These are small screens.

Both arms retain the same kind of evidence and use the same 32-partition beam. Provisional withholds a singleton's direct vote inside any partition containing a group with at least two observations. It preserves that observation for future reassignment and the existing tie breaker. With only singletons it votes normally. The learner sees no schedule. After the isolated exception, the highest-weight partition had multiple voting groups on 40 of 48 forecastable trials under adaptive and zero under provisional. Twelve more trials had no forecast. This diagnostic describes one partition, while ranking combines the beam.

## Same-evidence control

For each of 128 fresh seeds (3601–3728), supply nine correct A pairs and one B pair at lesson 6. Use distinct nonconstant binary words of length eight. Rank one new query before checking both possible answers. This idealized test removes source prediction and teacher acquisition errors. Both arms placed A first all 128 times. B's mean rank went from 11.55 to 16.16 under suppression. It improved on 14, worsened on 49 and tied on 65. B appeared in the first six candidates 54 versus 49 times. Candidate ranks and actual teacher question indices differ.

Next test whether a learner can *choose* a cheap example that distinguishes competing predictions when the input is selectable. Compare against equal-budget random selection and reserve unseen queries for evaluation. The current result is limited to a programmed family of position permutations and says nothing yet about open-ended neural skill acquisition.

## Reproduction

Run from the BALAH checkout with CPU thread limits set to one.

```powershell
python -m experiments.dia03.provisional_study 'Experiment Result/BALAH/DIA11.json'
python -m experiments.dia03.provisional_control 'Experiment Result/BALAH/DIA11_control.json'
```

The [DIA-10](DIA10.md) query limits, restart and bank retention checks apply. The raw logs include trial costs and misses. No GPU or external service was used.
