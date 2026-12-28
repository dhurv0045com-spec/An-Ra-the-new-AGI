# DIA-35 | Can public observations guide pruning of partial rules?

Freeze before execution. The earlier uniform library supplied every parity
target. Exclude that library and all family-specific proposals. Compare on
mixed compositions of five distinct inputs, using all three of AND, OR,
XOR in every world. No learning across worlds. This tests symbolic search,
not neural transfer. Use fresh functions across smoke, study and repeat.

## Worlds and exposure

Use chain ((((ab)c)d)e), fork (((ab)(cd))e), split (((ab)c)(de)) and
stress (split with XOR at the root and all three operators below it).
Choose leaves in random order from eight bits and random legal operator
assignments. Reject duplicate truth tables across this campaign in smoke,
study, repeat order. Seed 610000 + 1000 times panel index + world index,
adding 10000 for smoke and 20000 for repeat. Four smoke and 64 full
worlds per panel per cohort. Use the DIA-34 input shuffle, 24 clean
initial labels, a single frozen adaptive transcript of 12 purchases and
96 reserved inputs for all arms. For the first 16 worlds per panel also
refit on the same transcript with the first two initial labels flipped.
Exclude corrupted copies from the primary test.

## Arms

Use DIA-33 forward grammar, sizes two through five, and the same
DIA-33B reverse proposals and final score in every arm. No access to
panel, target, reserved labels or teacher during refit.

- Current is the DIA-34 refit with width 16.
- Wide uses width 32 ranked by current score.
- Distinct uses 32 different full Boolean tables ranked by that score.
- Context keeps 32 distinct tables, ranked first by the minimum number
  of contradictory public pairs, then by current score. For a partial
  rule with k inputs, try each set of 5-k unused bits. A contradiction
  is a pair with different labels but identical partial output and
  identical values on those residual bits. A true subtree admits zero
  contradictions on clean data. This is necessary, not sufficient.

Count every generated forward and reverse proposal, including duplicates.
Require equal proposal counts among all three width-32 arms. Record CPU
time separately. At each pruning step measure how many actual internal
target functions were proposed and kept, using the judge only after
selection. Record whether the full truth was proposed and whether the
target strictly outranked a wrong final answer by cost and gate count.

## Decision

Primary comparison is Context against Wide on exact truth tables over all
256 inputs. Require the paired 95% bootstrap lower bound above zero
(10000 paired world resamples, seed 35) and no panel losing more than
two percentage points of reserved accuracy versus Wide in either cohort.
Report secondary contrasts to Distinct and Current. Require the same
criterion versus Distinct to attribute an advantage to the contradiction
test. Report exact recovery at the forward and combined search budgets,
first checkpoint reaching 80%, and clean versus corrupted exact gaps.
Keep failures and unsupported gates. Require identical deterministic
replays, excluding timing. No sealed or scientific completion claim.
