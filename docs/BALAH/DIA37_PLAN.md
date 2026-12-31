# DIA-37 | Does counting label repairs preserve useful partial rules?

Register before execution. DIA-36 lost correct candidates when several
contradictions came from the same bad observation. Separate the effect
of counting label repairs from the effect of trusting later observations.

## Frozen evidence

Use new DIA-36-style mixed rules on four, five and six of eight inputs.
Alternate chains and a chain joined to a pair. Reject functions seen in
DIA-35, DIA-36 or earlier DIA-37 worlds in smoke, study, repeat order.
Seeds start at 810000 + 1000 times panel index + world index. Smoke
adds 10000 and repeat adds 20000. Use four smoke and 32 full worlds
per size per cohort.

Shuffle inputs as in DIA-35. Take 24 initial observations and the first
12 of the 136 available questions regardless of labels. Use the same
36 inputs and last 96 reserved queries across all arms and conditions.
This removes adaptive acquisition as a confound. Test clean labels,
two flips at initial positions 0 and 1, and two flips at purchase
positions 0 and 1. The learner sees the public mask, observed labels and
purchase membership only, without ordering or any corruption metadata.
No cross-world fitting.

## Controlled interventions

Use the DIA-36 Flex grammar, width 16, proposal order, tie breaks and
5,420 attempts for every refit. For each candidate, hypothetical total
size 4 through 6 at least as large as the candidate, and each legal set
of remaining inputs, group public examples by candidate output and
remaining input values. Score a grouping by summing the following costs
over its cells, then minimize twice that cost plus hypothetical size.

- Flex uses positives times negatives, the DIA-36 contradictory pair
  count. Verify equivalence against the original implementation.
- Repair uses the smaller of positives and negatives. This is the
  minimum number of labels to change to make the grouping consistent.
- Trust uses the smaller of the two weighted counts. Purchases have
  weight three and initial observations weight one.
- Rerank uses the identical Trust proposals. Change only the final
  score to charge purchased mistakes three times as much.

The first three arms use the original unweighted final score. Give each
the same CPU allowance of 0.25 seconds per refit averaged within the
cohort. Report actual process time and count shared work once. Rerank
is an ablation on the Trust beam. Report its incremental scoring cost.

## Decision

Primary is Repair versus Flex with noisy initial labels. Secondary
contrasts are Trust versus Repair and Rerank versus Trust. For each,
require a strictly positive lower 95% paired bootstrap bound on exact
recovery of all 256 inputs under initial noise (10000 world resamples,
seed 37), and no loss over two percentage points of reserved accuracy
in any size or condition. Require both fresh cohorts and CPU checks.
Report exact gains and losses, target availability, errors after the
target was proposed, relevant bit recovery and the change in error
when purchases are unreliable. Record replay and independent scalar
checks. No neural or sealed confirmation claim.
