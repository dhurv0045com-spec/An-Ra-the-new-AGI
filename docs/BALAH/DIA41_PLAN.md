# DIA-41 | Can past feedback identify a change in source reliability?

## Freeze before execution

Use the frozen DIA-40 weights and public Guard interview. Test 18
independent streams per full cohort, six each with four, five and six
relevant bits. One smoke stream per size. Each stream contains two
sources and 12 rounds. Each round gives one fresh world from each
source, in randomized order. In each stream randomly assign a clean
source and a noisy one. Silently exchange their roles after round
5, 6 or 7, chosen uniformly per stream. Reset all memory between
streams. The learner is given only the current source name and
previously released feedback when choosing which rule selector to use.
It does not see round, phase, target, seed, current audit or source
type. Both sources share the same final verifier.

Use the DIA-36 mixed Boolean generator, excluding all functions from
DIA-35 through DIA-40 and earlier in this experiment. Start at
1210000 plus 1000 times the size index, plus the DIA-35 cohort offset.
Consecutive runs of 24 seeds form a stream. Use separate named
random draws for schedule, ordering, corruption and auditing.

Each world uses 24 initial answers and eight fixed purchases followed
by four Guard queries, five searches and 96 reserved inputs. Clean
gives 35 correct answers. Noisy flips one uniformly chosen answer
among 33 through 35. Independently, half the noisy worlds in
expectation also flip one of the first 32 at random. Use a reliable
last reply as primary. Also compute exact expectations for an
independent 25% last-reply error from the same questions. Exact
recovery requires agreement on all 256 inputs.

## Decisions and cost

Commit the selector before asking the current questions. All arms
share the same 36 answers and five searches. After committing both
counterfactual decisions, an external judge checks one uniformly
random reply among 33 through 35 and reveals one disagreement bit.
This costs one additional check on every world for every arm. The
learner never receives the target, overall correctness or the
corrected program. Fixed policies can operate without this feedback,
so also report the incremental cost. Count a verification separately
from the 36 answers. The experimental judge knows all outcomes.

- Guard always uses the original final rule.
- Learned always uses the frozen DIA-40 choice.
- Recent uses Learned if either of the last two checks on this
  source failed and Guard otherwise, including cold start.
- Pooled uses the same two-check rule without source identity.
- Lifetime uses Learned after any previous failure on this source
  and never forgets it within the stream.

As a separate higher-cost diagnostic simulate Recent with all
three late answers checked after every decision. Keep it outside
the matched comparison. Also report a privileged reference choosing
Learned on noisy sources and Guard on clean sources. Neither reference
is a deployable matched-cost result.

## Decision

Require Recent to improve exact reliable recovery over Guard,
Learned and Pooled in both full cohorts. Use 10,000 paired bootstrap
draws of whole 24-world streams with replacement, stratified by
size, seed 41. Require strictly positive 95% lower endpoints against
all three, and no reserved accuracy drop greater than two points for
any size by source type by final error regime versus those controls.
Lifetime is a secondary comparison. Record routing accuracy, incorrect
switches, audit hits, exact repairs and damage against the fixed
policies, and routing in the first two versus later post-change rounds.
Report stress outcomes even on failure. The supplied detector is a
heuristic. No weight update, neural claim or sealed confirmation.

Run Palantiri and GAUNTLET including the reliable first reserved
answer as a sampled diagnostic. Require temporal and source isolation,
matched exposure, serial parity, interrupted restart, full campaign
replay and independent reconstruction from public replies.
