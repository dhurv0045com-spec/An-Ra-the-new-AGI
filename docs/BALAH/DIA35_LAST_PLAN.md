# DIA-35 | Exploratory last-question intervention

Registered after seeing study results and before reading repeat results.
The main comparison is frozen. In the study the Context search proposed
the correct function 256 times but 15 final decisions were wrong. Test
a change to the last question using the same total count of 36 labels.

Replay the original first 11 purchases. Run Context on these public
labels and retain each unique function consistent with every answer from
its forward proposals plus five-input reverse proposals and all leaves.
The independent teacher catalog is forbidden. Choose the unused pool
input closest to an even split of these votes, breaking ties by supplied
pool order. If no disagreement remains, use the original twelfth choice.
Obtain its true label only after selection, then rerun Context with all
36 labels. Compare against the original twelfth question with the same
final refit. Charge the additional search at turn 11 even on fallback.
No extra labels or reserved queries. Restrict to clean transcripts.

Report changed questions, exact wins and losses and reserved accuracy
in both full cohorts. As a secondary decision require paired bootstrap
95% lower bound above zero (seed 35, 10000 draws) and no panel losing
over two reserved points in both cohorts. Require identical reruns and
a check that changes to the unavailable answer cannot alter the choice.
This is exploratory and cannot replace an independent new study.
