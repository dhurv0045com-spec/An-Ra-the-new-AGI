# DIA-34 | Which observation should come next?

Use DIA-33B synthesis on four fresh panels, base seed 430000, plus
1000 times panel index, plus 10000 for smoke and 20000 for replication.
Use 64 worlds per panel, four for smoke. Keep the same target generator.
Randomly partition inputs into 24 initial, 136 selectable and 96 reserved.
In the noisy condition flip two initial labels. Purchased observations
are clean. Never let the learner request or see the reserved outcomes.

Keep up to 64 semantically distinct proposals from the initial forward
and reverse searches ranked by DIA-33B score. Pick the query closest to
an even vote using weights proportional to two raised to negative score.
Update those weights after each purchase. Compare against a fixed ranking
using the initial votes, and uniform sampling without replacement.
Use the same randomized tie order and 12 distinct purchases for each.
Refit the same synthesizer from scratch after 12 labels, with no panel
or schedule information. Also report the initial zero-purchase baseline.

Require positive lower 95% paired bootstrap bounds on exact recovery over
all 256 clean inputs against both controls, pooling all panels, in each
cohort. Require no more than two percentage points observed loss in
reserved accuracy vs random in any panel. Use 10000 world draws, seed 34.
Report separate panel effects, disagreement histories and failures. No
claim that the supplied grammar or query strategy was learned.
