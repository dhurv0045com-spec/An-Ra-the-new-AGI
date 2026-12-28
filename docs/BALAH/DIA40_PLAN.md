# DIA-40 | Can old corrections teach a new choice?

## Question

Learn how to rank competing programs after a noisy interview. Compare
the same 36 answers, five searches and candidate set on every arm.
Can a small model calibrated on old worlds use those answers better
than Guard or a fixed penalty for errors? The search and public
features are supplied. This is supervised transfer from simulator
outcomes to a frozen decision rule. The calibration set includes
privileged teacher judgments on old functions.

## Freeze before the new worlds

Use only the two corrected full DIA-39 cohorts. Reconstruct each
32-label minimum-error set and retain programs consistent with all
but at most one of the next three replies. Add the 35-label decision
and Guard's final 36-label decision. Deduplicate truth tables with final
Guard first, then the 35-label decision, then
survivors in search order. No truth table enters the learner as a
feature. Fit only when there are alternatives and the correct program
is present. Count excluded cases. Both possible fresh final Guard
replies are weighted 0.75 for correct and 0.25 for incorrect under
each prefix condition. None of the new outcomes are used for fitting.

Use eight public features per candidate. Count mistakes on the first
32, the next three and the last reply separately. Include gate count,
membership in the survivor set, equivalence to the 35-label decision,
equivalence to the final Guard decision, and a bit for perfect
agreement with the first 35. Fit a linear conditional logit by
minimizing summed weighted negative log likelihood with a unit L2
penalty (half the squared norm). Use deterministic full-batch Newton
updates with backtracking. Fit a negative control by independently
permuting the correct index uniformly within each candidate set
with random seed 40. Freeze both weight vectors and the input hashes
before running any new cohort. No tuning on new worlds.

## New evaluation

Use the DIA-39 design with base seed 1110000. Exclude all functions
through DIA-39. Draw the late turn and early error from separately
named DIA-40 streams. Each size gets 3 smoke and 36 study and 36
repeat worlds. Use Guard to select all four paid adaptive questions.
For each transcript compare Guard, an equal-error rule minimizing
twice the total observed mistakes plus gate count, the shuffled
control and the learned score. Break ties by the fixed order above.
All four evaluate the same candidate set. Count recovery, damage,
missing correct rules, reserved accuracy and both possible outcomes.
Treat each world as one unit under all three prefix types. Report
reliable and 25% independent final errors. GAUNTLET uses reliable
late cases. No rechecks, abstention or extra purchases.

## Decision

Primary is learned minus Guard on exact recovery at 25% independent
final error, averaged equally across clean, late and mixed within
world. Use a paired world bootstrap with seed 40 and 10,000 draws in
each cohort. Require a positive 95% lower endpoint against Guard,
the fixed penalty and shuffled labels separately, and no drop greater
than two points in any size by prefix by verifier reserved accuracy
against any comparator. Require both full cohorts. Show gains and
harms per prefix even if the aggregate passes. Report calibration
cost separately. The fixed policies never saw the prior labels.
Do not infer neural or sealed confirmation.
