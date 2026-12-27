# Phase II | Predicting interventions in unfamiliar worlds

**Keep adaptive probing. Hold the wiring repair policy.** A second trial
confirmed that adapting the second intervention helps on average. The
same learner sometimes interpreted a noisy reading as a wiring error.

## What the experiment establishes

Ten binary switches copy their parent in an unknown direction. Every
possible root gives identical all-off and all-on observations. Forcing
one switch on after reset reveals its downstream effects. The learner
sees an undirected diagram that may contain a misplaced leaf. It can try
two of five switches. It then predicts the full ten-bit outcome of
forcing each of five different switches. Each reported success requires
all ten bits. Each action starts from reset.

The researcher supplied the copy mechanism, graph family, candidate
changes and likelihoods. The learner updates a probability distribution
over these possibilities. It never receives the root, panel, actual
wiring or test outcomes. The passive states are invariant and therefore
omitted from the posterior. Planning assumes noiseless replies. Updating
assumes a 5% sensor error rate. No neural weights were trained or changed.

## First comparison

[Registration](DIA19_PLAN.md) · [Results](../../Experiment%20Result/BALAH/DIA19.json)

Across 512 worlds the repair learner scored 1,739, 1,895 and 2,023 out
of 2,560 before, after one and after two interventions. Its second
observation fixed 154 predictions and spoiled 26. It located the actual
root in only 301/512 worlds. Good predictions do not uniquely identify
the graph.

Information gain beat random probes by 3.91 points and highest degree by
1.56. Choosing to maximize predictive accuracy under fixed wiring did
not improve on information gain (−0.08 points). Allowing one leaf to move
beat fixed wiring by 2.58 points and random acquisition with the same
reader by 5.82 points. Both comparisons met the first screen's criteria.

## Fresh matched trial

[Registration](DIA19D_PLAN.md) · [Results](../../Experiment%20Result/BALAH/DIA19D.json)

Another 512 worlds, using independent seeds. Each cell counts correct
outcomes out of 640 per panel. The two middle comparisons reuse the
same interventions and replies with different interpretations.

| Actions and interpretation | Clean | Noisy | Rewired | Both | Overall / 2,560 |
|---|---:|---:|---:|---:|---:|
| Random, repair allowed | 553 | 517 | 419 | 416 | 1,905 |
| Fixed diagram for both | 598 | 569 | 406 | 416 | 1,989 |
| Fixed actions, repair allowed when reading | 597 | 549 | 447 | 435 | 2,028 |
| Repair actions, fixed diagram when reading | 595 | 562 | 406 | 416 | 1,979 |
| Same first action, preplanned second, repair allowed | 586 | 535 | 457 | 438 | 2,016 |
| Adaptive actions and repair | 594 | 542 | 466 | 438 | 2,040 |

The adaptive policy changed the second action in 139 worlds versus the
matched preplanned pair. Accuracy rose by 0.94 points (paired 95%
bootstrap interval +0.27 to +1.60). The second reply corrected 170
predictions and broke 41. The full policy identified 318/512 roots.

With the repair reader held fixed, choosing probes under the richer
belief gained 12 outcomes (+0.47 points, interval −0.31 to +1.25).
With the actions held fixed, the richer reader gained 61 outcomes but
lost 20 on noisy sensors with correct wiring. Against the entirely fixed
policy it lost 27 on that panel, or 4.22 points. This breached the
registered two-point guard. Intervals resample worlds, not individual
switches, and are exploratory without adjustment for multiple comparisons.

## Verification and next question

Both full runs and both smoke runs replayed exactly. Palantiri compiled
the study designs. GAUNTLET Stage 0 passed, G01 and G02 passed on each
run. G03 and G04 lacked neural cognition metrics and sealed cases.
A separate simulator propagated values along parent edges. All 102,400
single-action results across roots and main worlds agreed with the
component-based calculation. The raw histories remain outside Git.

Use the branch health gates and single-thread CPU settings. At source
6be586f7 run the first study. At 7dbb9174 add --matched for the second.
For each run use a separate smoke folder with --smoke before the full run.
Use the current reporting checkout for the final recount.

~~~powershell
python -m experiments.dia19_campaign ../first
python -m experiments.dia19_campaign ../first --replay
python -m experiments.dia19_campaign ../second --matched
python -m experiments.dia19_campaign ../second --matched --replay
python -m tools.verify_dia19 ../first ../second
~~~

Next compare persistent changes with transient noise by learning sensor
reliability and allowing a repeated measurement at the same action cost.
Use fresh layouts before connecting this mechanism to Janus.
