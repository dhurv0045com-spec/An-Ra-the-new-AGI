# DIA-13 | Can a missed guess teach a returning skill?

Freeze the DIA-12 within-group teacher policy. Generate three purchases once per
history and give every arm the identical 21 replies and 144 submitted symbols.
The learner gets four prior examples, the purchased transcript and unlabeled
queries. No active or inactive rule IDs enter the learner.

Compare DIA-12 positive-only memory, conditioning on purchased positives under
one current mapping, and conditioning on all purchased replies under the same
assumption. Compare the latter two to isolate the value of negative evidence.
Use the DIA-10 beam over the four prior examples. Within each group enumerate
compatible permutations uniformly. Reweight by the surviving fraction and
fall back to the original positive-only forecast if no mapping survives.
Always preserve prior memory. Report fallbacks and CPU time separately.

Use rare seeds 5101–5164 and 5201–5264 as independent primary blocks.
Use recurring 5301–5364, stable 5401–5464 and independent 5501–5564 as
controls. Score first guesses on all eight hidden queries, before feedback.
For rare and recurring histories also score a return to the inactive mapping
after discarding temporary evidence, using the same prior and queries.
Compare against the unchanged prior for this retention check.
Use paired 95% bootstrap intervals over histories (10,000 resamples,
seed 13013). Require positive lower bounds against both baselines on both
rare blocks, no loss greater than two percentage points against DIA-12 on
recurring or stable, and unchanged prior retention. Report independent-rule
failures separately. Even a pass warrants independent replication only.

This is a symbolic screen. Engineering fixtures use disjoint seeds. Full
execution requires registered platform checks and separate result custody.
