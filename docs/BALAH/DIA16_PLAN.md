# DIA-15B and DIA-16 | Can a question resolve a change of mind?

Use DIA-15's completed public histories as development data only. For the new
screen use 64 histories each, starting at 71001 + 100 times the zero-based
index in rare, repeat, recurring, stable, independent, switch, switch_repeat,
to_rare, early. Do not tune on these blocks. Preserve DIA-15's generator,
switch timing, 21 paid bits, 144 submitted symbols and eight held-out queries.
Each strategy receives just its own third reply. Share the first two purchases.

DIA-15B iterations on the original transcript:
1. Increase the old filter's renewal probability from 20% to 50%.
2. Use partition evidence to predict a switch to a different old group, with
   one possible change before purchase two or three. Average over partitions.
3. Compare equal group priors with group-size weighting. Equal is primary.
Use prior probabilities 50%, 25%, 25% for stay, early and late respectively,
moving all mass to stay if only one group exists. A teacher may violate this
assumption. If support vanishes, fall back to the original filter.
Compare against last-only and the old filter on both late-switch blocks.
Require a positive lower 95% paired bound over both rivals in both blocks
and at most two percentage points loss versus the filter on each of rare,
repeat, stable and recurring. Otherwise hold.

DIA-16 uses the equal-group posterior before purchase three. Compare
reranking the guesses alone, maximizing reply entropy, distinguishing
late change from continuation by mutual information, and maximizing expected
first-guess accuracy over the remaining public pool including the candidate
itself. Use six guesses and the all-miss outcome. Use the same pool and
posterior for the three selectors. Never use the hidden queries for choice.
Expected accuracy is primary. Require positive paired lower bounds versus
the frozen choice on both late-switch blocks, a combined advantage over
reranking and entropy, and the same stationary tolerance versus frozen.
Report all losses, including rare and independent rules. Use DIA-13's
10,000 paired history bootstrap draws. Report CPU cost separately from
teacher information. Exploratory symbolic evidence only.
