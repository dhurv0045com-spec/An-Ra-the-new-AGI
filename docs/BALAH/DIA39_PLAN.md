# DIA-39 | What is the last answer worth?

Freeze before execution. Test whether a learner can choose when to
verify and which question can actually change its decision. No 37th
observation is available.

## Worlds and noise

Keep the DIA-36 generator, excluding all functions in DIA-35 through
DIA-38 and earlier cases here, in smoke, study, repeat order. Use study
seeds 1010000 + 1000 times size index + world index, adding 10000 for
smoke and 20000 for repeat. Three smoke or 36 full cases for each of
four, five and six relevant bits. Each case has eight possible input
bits, 24 starting labels, 136 purchasable and 96 reserved. Use the
DIA-35 shuffle and take the first eight purchases in pool order.

Use three DIA-38 Guard questions to reach 35 labels. Test clean
answers, one error in those three (late), and one late plus one
random error in the first 32 labels (mixed). Balance the late turn
by shuffling 1, 2, 3 independently per block of three within each
panel. Do not expose condition, teacher, future answer, seed or true
input count to the learner.

## Actions

Share the same 35-observation transcript and four Repair searches.
Retain the original prefix predictions with minimum public errors
that disagree with at most one of the three new answers. Start from
Guard's reviewed decision at 35. The decision rule for verification
is to switch only if exactly one survivor agrees with the last answer.
Do not erase previous replies.

- Hold always stops at 35.
- Random takes the first fresh input in shuffled order when at least
  two survivors can be distinguished somewhere in the remaining pool.
- Repeat checks the one of the three recent questions that maximizes
  minority vote, earliest on ties. Use the same purchase gate as Random.
- Split uses that gate and maximizes minority vote on fresh inputs.
- Isolate chooses a fresh input that maximizes the number of binary
  replies that would single out a rule different from the incumbent.
  Stop if the maximum is zero. For all fresh choices use pool order
  on ties. Each verification policy uses four searches and at most
  one additional answer. No further fit is used.
- Guard continues the unchanged DIA-38 policy through 36 with five
  searches. Report the extra search cost as a separate reference.

Every new label or recheck costs one. Compute both possible final
answers without exposing either during selection. Report exact
expectations for a reliable verifier, independent 25% error, and
echo. Echo repeats the earlier supplied answer on a repeated input
and has independent 25% error on fresh inputs. This isolates the
effect of dependence. Weight the two branches exactly, never count
them as independent trials. Also report sensitivity over error rates
from 0 to 50%. Retain all verification attempts, including no-change
and harmful switches.

## Decision

Primary is Isolate versus Split on late exact clean function recovery
at 25% independent verifier error. Secondary comparisons are Isolate
versus Hold, Random, Repeat and Guard. Require a positive paired 95%
bootstrap lower bound (10000 paired worlds, seed 39) and no loss over
two percentage points in reserved accuracy in any size by condition
by verifier regime, separately in both full cohorts. Require no more
queries or searches than each comparator for a cost-saving claim.
Report exact wins and losses, missed errors, false alarms on the
first three questions, wasted purchases (same decision), recovery,
coverage and CPU cost. Report verifier outcomes as expected counts
or rates. GAUNTLET's binary sampled case uses the reliable late
branch. Verify causal isolation, matched exposures, scalar programs,
interruption and deterministic replay. No sealed or neural claim.
