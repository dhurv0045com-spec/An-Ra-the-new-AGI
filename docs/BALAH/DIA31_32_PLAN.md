# Palantiri extension | Reliability and robust acquisition

DIA-31 repeats the DIA-30 protocol on fresh worlds. Consecutive rounds
hide purchased responses on 10%, 30%, 50% and 70% of tasks respectively,
then cycle with independent seeds. Use offset 10,000,000 + 10,000,000
times the round index on top of DIA-30. The first complete four-round
block is primary. Later blocks estimate stability. Retain every result.
Measure renew minus compact and renew minus reset over 64 lifetimes,
with paired bootstrap intervals as in DIA-30. Require both lower bounds
positive at 30% after the change. Report all levels separately. Do not
select rounds by outcome. Count only replayed full rounds.

DIA-32 tests three paired seeds (401,409,419) and two widths (0,512).
Compare clean with randomly corrupted purchased bits (15% independent)
during 4096 matched updates. Keep prompts, query targets, initialization
and training examples paired. Evaluate all six Janus scenarios with
three fixed demonstrations at 0%, 15% and 30% flipped bits, plus the
original active-acquisition controls. The primary endpoint is exact
eight-bit accuracy on rare, third and alternating histories at 30%.
Require all three positive paired seed differences within each width
and no more than one percentage point pooled loss on the clean endpoint.
No scale or generality claim from incomplete pairs.

The minimum wall time target is ten hours from the first code cell.
Reserve additional time for final export. Preflight failures, integrity
violations, unavailable resources and host interruption override timing.
A limit is not evidence that all planned jobs completed.
