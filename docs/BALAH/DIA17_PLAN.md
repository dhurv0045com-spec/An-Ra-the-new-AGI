# DIA-17 | Can replies teach a memory policy?

Before evaluation, fit a mixture on the 336 DIA-16B histories using only
four public prior pairs and three purchased exchanges from the frozen
filter arm. Never fit on seed, panel, true rule, held-out question, target
or score. Freeze weights before testing. Record a digest of training inputs.

Use ten designer-supplied explanations. A single rule, two equally frequent
groups with stay or either change time, and a three-to-one split with each
choice of starting group and the same three schedules. Average uniformly
over compatible assignments and permutations within each explanation,
including the probability of prior examples. Estimate mixture weights by
64 expectation-maximization iterations with one pseudo-observation per
component. Compare against uniform component weights using identical code.
Out-of-family cases with no supported mapping fall back to DIA-15.

Use 48 histories each starting at 91001 + 100 times the zero-based index
in rare, repeat, recurring, stable, independent, switch, switch_repeat,
to_rare, early. Preserve DIA-16 teacher timing, 21 replies, 144 submitted
symbols and eight hidden questions. All arms see identical first two turns.
DIA-17A keeps the third purchase fixed and compares learned versus uniform
and the old filter. DIA-17B chooses the third purchase by posterior expected
accuracy over the ten public candidates and compares learned versus uniform
active inference and DIA-16 value. Include last-only as a stress control.

For each revision require strictly positive paired 95% lower bounds against
both controls across all histories and at most two points loss versus either
control on each pooled rare, late switch and stationary (recurring and stable)
subset. Use the DIA-13 history bootstrap convention. Report per-block losses,
fallback rates and confidence calibration. Compare high versus low shift
mixtures descriptively. Hold on any miss. A pass is a replication candidate.
These are symbolic screens with known families and no sealed confirmation.
