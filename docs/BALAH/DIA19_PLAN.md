# DIA-19 | Active causal discovery in resettable worlds

Register before execution. A uniformly chosen root drives ten binary
switches along a random undirected tree. Each child copies its parent.
Passive all-off and all-on observations cannot reveal direction. A probe
forces one switch on after reset. The teacher returns all ten bits.
Only nodes 0 through 4 can be probed. After two distinct probes predict
the complete outcome of each action at nodes 5 through 9 without feedback.

Use 128 independent seeds per panel starting at 191000, 192000, 193000,
194000. Clean, noisy (10% independent sensor flips except the commanded
switch), rewired (one randomly chosen leaf reattached elsewhere), both.
Do not reveal panel, root, actual connections, targets or noise. All
policies share the public graph, passive examples and potential replies.
Eight smoke cases per panel start at 195000 plus 100 times panel index.

A uses expected information about the root with fixed wiring. B maximizes
expected exact prediction accuracy on the five target actions. C extends B
to a mixture with half prior mass on one leaf relocation. All belief updates
assume 5% sensor noise. Planning uses idealized noiseless future replies.
Include random and highest-degree controls with identical readers, a
random consumer of the extended model, and an observation-only forecast.
Report before, after one and after two replies, exact outcomes, root accuracy
and first-action outcomes. Measure whether updating the second question
helps against a precommitted pair chosen for joint predictive accuracy.

Require strictly positive 95% paired bootstrap lower bounds on pooled
whole-world differences against both simple controls for A, A for B,
and B plus extended random for C. Require at most two percentage points
loss per panel against each named comparator. Report all misses. An
advance qualifies for independent replication only. The family and priors
are supplied. No neural or sealed confirmation claim.
