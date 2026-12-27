# Milestone 3 | Choosing how to learn

**Keep the evidence check for replication.** Experience helped when the
type of environment persisted. A learner that never reconsidered its
strategy failed when the type changed. Reconsidering after three new
demonstrations recovered most of that loss. A neutral prior remained
better under reversal.

[First protocol](MILESTONE3_PLAN.md) and [revision](MILESTONE3B_PLAN.md).
[First results](../../Experiment%20Result/BALAH/MILESTONE3.json) and
[revision results](../../Experiment%20Result/BALAH/MILESTONE3B.json).

## Experiment

Each round used 64 independent histories of 100 practice tasks. In half,
the old wiring was still valid but new readings had 15% independent bit
errors. In the rest, new wiring replaced old wiring and readings were
accurate. Every practice task used fresh permutations. The learner saw
four old examples, six yes/no checks, then demonstrations chosen by the
same frozen Janus Unified B model. Only after predictions did it see eight
clean answers for that practice task. The lowest average bit Brier loss
selected one of four strategies, separately for one and three purchases.
Selection froze before testing. No gradients updated Janus.

Each panel has 16 new tasks per history, eight targets each. Fan-out lets
multiple outputs copy the same input. Reversal also switches the type of
environment. Scores below are exact eight-bit words out of 8,192 in the
second round. Bootstrap intervals resample entire histories.

| Strategy after three purchases | Permutations | Fan-out | Reversal |
|---|---:|---:|---:|
| Frozen Janus | 4,224 | 1,244 | 1,299 |
| Equal mixture before practice | 4,344 | 3,319 | 3,300 |
| Select after ten tasks | 4,836 | 4,136 | 1,022 |
| Select after 100 | 4,837 | 4,630 | 934 |
| Current evidence with neutral odds | 4,737 | 4,607 | 4,612 |
| Current evidence with learned preference | 4,776 | 4,655 | 4,478 |

### DIA-20 | Trusting evidence

In round one the selector rose from 3,203 to 4,638 on fan-out but dropped
to 918 on reversal. Round two added a likelihood comparison of persistent
noisy wiring and replacement wiring. The 4 to 1 preference and assumed
error rates are supplied. The direction comes from the selected strategy.
The evidence check recovered 3,544 answers on reversal (+43.26 points,
95% interval +40.71 to +45.86). Practice added only 48 answers over
neutral odds on matching fan-out (+0.59 points, +0.29 to +0.92). It cost
134 answers against neutral odds on reversal. Both effects matter.

### DIA-21 | Learning without the diagram

Correlation over recent labels recovered 4,962/8,192 input parents on
fan-out. The single-parent copy mechanism is supplied. Wiring is hidden.
The full selector with one purchase beat frozen Janus with three by
21.03 points. It did not beat the initial mixture with one purchase
(2,967 versus 2,975). The experiment does not establish a general reduction
in the examples needed to learn new tasks.

### DIA-22 | Planning

Simulate all 64 two-flip plans with a transition after each flip. Greedy
uses the same predictions but chooses the first flip by immediate reward.
Using the 100-task reader, lookahead raised matching final goal bits from
5,439 to 6,053 out of 8,192 on fan-out (+7.50 points, +6.67 to +8.31).
These are bits, not solved tasks. The planner uses expected states.

### DIA-23 | Janus integration

Janus selected every purchased example. Its own output was chosen in
only one of 64 lifetimes at three purchases in round two. The others
selected recent or pooled correlations. The benefit comes from a
strategy selector around frozen Janus. No unified neural training or
20M checkpoint was involved. The prior separate Janus 3 pilot stopped
on a GAUNTLET serial parity failure and contributes no results here.

## Verification and reuse

Both smoke and main runs replayed identically. GAUNTLET Stage 0 uses
the inherited interface fixture. Stage 1 checks numeric model integrity.
G01 and G02 cover exposure and first-query outcomes. Shared cognition
and sealed cases remain unavailable. Palantiri compiles the plans. Reader
costs differ despite identical input and intervention budgets.

Use f14fcab4 for round one and 5b9d6dd7 for round two. Use a new external
directory per round. Run the platform gates first. The runner verifies
the original Unified B checkpoint digest.

~~~powershell
$w = '../J2U-5a3cc6b2-study/conditioned-307/weights.pt'
python -m experiments.milestone3_run ../pilot $w --smoke
python -m experiments.milestone3_run ../pilot $w --smoke --replay
python -m experiments.milestone3_run ../study $w
python -m experiments.milestone3_run ../study $w --replay
~~~

Next test gradual drift and mixed reliability within lifetimes without
giving the learner the simulator's noise rate.
