# DIA-10 | How many explanations does AnRq need?

27 December 2026 · local CPU pilot · [implementation](../../experiments/dia03/adaptive_groups.py) · [results](../../Experiment%20Result/BALAH/DIA10.json)

**The adaptive learner solved 76 of 96 three-rule lessons.** The previous two-group learner solved 56. The gain was largest in the last eight trials per history, 44/48 versus 27/48. Six histories supplied these trials. This first screen needs a fresh repeat.

| Hidden environment | First seed | DIA-09 exact | DIA-10 exact | Preferred number of groups during later lessons |
|---|---:|---:|---:|---|
| Three recurring rules | 2901 | 56/96 | 76/96 | Three in 43/48 |
| Two recurring rules | 3001 | 41/48 | 42/48 | Two in 24/24 |
| Single rule | 3101 | 46/48 | 46/48 | One in 24/24 |
| One rule with a single exceptional lesson | 3201 | 37/48 | 37/48 | Two in 19/24, no forecast in five |
| Independent order each lesson | 3301 | 10/48 | 12/48 | Three to seven |

The most probable retained assignment gives the reported count. The learner averages across assignments to choose questions. The five missing counts arose when the upstream source learner offered no primary forecast. All failures were deferred or unfinished lessons. None were incorrect writes.

## What changed

The [DIA-09](DIA09.md) observations and exact finite-machine judge stay fixed. The new controller considers assigning each observed example to a compatible old group or starting a new one. It assumes uniform position orders within a group and uses the Chinese restaurant process with concentration one. An existing group of size n receives weight n times the fraction of its possible orders still compatible after adding the example. A new group receives the fraction of all orders fitting that example.

The controller retains the 32 highest-weight partial assignments at each step. It rebuilds from at most 16 retained examples, so previous assignments can be reconsidered. This bounded search can discard a correct explanation. The learner never receives the hidden count, episode label or order. The programmer provided the grouping mechanism, prior and position-mapping family. This result concerns model selection in that family.

## Failure that matters

One exceptional mapping in lesson six often left a second explanation active throughout the remainder. The teacher changed the rule for that lesson, not individual binary replies. The next experiment should distinguish an isolated exception from a recurring group by measuring future predictive gain. Compare a provisional group with a persistent group on matched histories, including a rule that vanishes and later returns. Track what happens to genuine rare skills before deleting any memory.

## Reproduce

Run `python -m experiments.dia03.adaptive_study dia10.json` from the checkout. Each history has 16 target lessons with at most 128 binary answers and 1,024 symbols each. Earlier source education, restart, retention checks and exact scoring follow DIA-09. Counts are recorded before teaching the current target. Each arm receives its own paid feedback, with identical underlying teachers. The five panels ran locally without GPU or network. The regression suite passed 72 tests, including exhaustive small-case partition scores. No change was made to the neural architectures.
