# DIA-38 | Exploratory extra verification

Freeze after study and before inspecting repeat. Preserve all DIA-38
decisions. On each completed Guard interview reconstruct the initial
minimum-error candidate set from 32 public labels. Filter out functions
with over one disagreement among the final four replies. Report exact
recovery by final survivor count (zero, one or multiple).

If at least two survive and they disagree somewhere in the remaining
pool, buy one further reliable answer. Compare the first unused input
in shuffled order with an input maximizing the unweighted minority vote.
Break ties in pool order. Reuse the original Guard answer if the result
does not leave exactly one candidate. Otherwise return that candidate.
Both arms spend the same number of labels on the same cases and perform
no new search beyond reconstructing the cached initial set. No test
input can be queried. Score agreement on the original 96 reserved inputs
and the full clean function. Record exact gains and regressions over
Guard and the direct comparison with random verification.

Require the lower bound on the late targeted-minus-random paired exact
gain to exceed zero (10000 world draws, seed 38) and no panel in any
condition to lose more than two reserved points versus random, in both
cohorts. Check reproducibility and changed verification answers. The
assumption of a reliable additional source limits interpretation.
