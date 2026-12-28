# DIA-34B | Does replacing the candidate set improve experiment design?

Freeze the DIA-34 worlds and budgets. Use new seeds 510000 + 1000
times panel index + world index, in chain, balanced, noise and parity
order. Smoke adds 10000 (four worlds each), repeat adds 20000.
Study and repeat each use 64 worlds per panel. There are 24 initial
observations, 136 selectable inputs, 12 purchases, 96 reserved queries.

At 0, 4 and 8 purchases generate the 64 best distinct predictions
using DIA-33B. All arms call the same synthesizer at those checkpoints
and after question 12. Share deterministic searches only on identical
public data. Use the same final refit for all. Compare:

- Frozen. Reweight the first committee after every answer. Discard
  intermediate searches for question choice. Match DIA-34 adaptive.
- Refresh. Replace the committee at 4 and 8. Score every observation
  exactly once. Otherwise use DIA-34 weighted disagreement.
- Explore. Refresh as above but take the first remaining input in
  randomized pool order whenever all minority votes fall below 1%.
- Random. Buy the first 12 items in pool order regardless of votes.

Primary test: refresh versus frozen, exact clean function recovery
across all four panels. Require a positive paired bootstrap 95% lower
bound and no more than two percentage points loss on any panel in
reserved accuracy vs random, including parity. Require both cohorts.
Apply the same rule to explore separately as a secondary comparison.
10000 paired world resamples with seed 34. Keep all negative effects.

Report exact recovery at 0, 4, 8 and 12, first checkpoint at 80% exact
recovery, candidate coverage, and failures after initially missing the
truth. On each noise world score a matched clean copy without the two
initial flips to estimate shortcut gap. Exclude copies from primary
counts. Record per-turn votes and decisions. Evaluate truth membership
only after acquisition. These are symbolic probes without neural updates
or sealed confirmation.
