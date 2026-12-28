# Milestone IV | DIA-33 | Generating a testable explanation

Question: can observation-guided composition recover unseen rules more often
than selecting a ready-made rule or blind composition under the same proposal budget?

Supply only eight binary features, AND, OR and XOR, with each feature
used at most once per formula. Start with the eight features and 84
one-gate rules. For sizes 2, 3 and 4 retain 16 candidates of that size.
Extend each with every unused feature or disjoint two-feature rule up to
five leaves. Rank by twice observation mistakes plus gate count, with
deterministic ties. A blind control uses random retention and the same
final score. Count every proposal including equivalent constructions.
Also compare selecting from the original 92, an ID3 decision tree, and
a negative control trained on shuffled labels. No target rule or panel
is available to the learner.

Draw 48 distinct observations uniformly from 256 possible inputs.
Predict all 208 remaining inputs once. Four panels use a four-feature
chain, two balanced pairs, a five-feature chain with two flipped training
labels, and a five-way XOR stress test. All features are distinct.
Operators are sampled uniformly except for the parity panel.

Use 64 worlds per panel at 330000 + panel index times 1000 + index.
Smoke uses four per panel with offset 10000. Repeat the unchanged design
at offset 20000. No threshold tuning. Report exact recovery on all 256
clean inputs, predictive accuracy on the 208, rule size and search cost.
Use the two clean panels pooled as primary. Require positive lower bounds
for exact recovery against blind search, fixed rules and ID3, and higher
held-out accuracy than shuffled labels, in both cohorts. Report 95%
paired percentile intervals from 10000 world resamples with seed 33.
Report noise and parity separately regardless of outcome. No claims
about unbounded invention, neural learning or sealed confirmation.
