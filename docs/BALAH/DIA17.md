# DIA-17 | Learning when to trust old evidence

**Hold both proposals.** The strongest result was in deciding which question
to buy. Learning from public replies helped when the policy could choose its
third purchase. The evidence is insufficient to replace DIA-16.

[Protocol](DIA17_PLAN.md) registered in 3ada0ffd. Source 1ed91755 froze ten
weights fitted on 336 earlier DIA-16B histories. A second fit reproduced
the file exactly. The learner saw public examples and paid filter exchanges.
The designer supplied the possible schedules and permutation family. This
is a CPU symbolic screen, separate from neural training and Meridian.

## Fresh histories

432 histories, seven policies, eight hidden questions each. Every policy
bought three exchanges with 21 replies and 144 submitted symbols. The
intervals below resample paired histories. Positive differences favor
the learned policy. Each row compares 3,456 predictions per side.

| Third purchase | Control | Learned correct | Control correct | Difference in points | Paired 95% interval |
|---|---|---:|---:|---:|---:|
| Fixed | DIA-15 filter | 1,344 | 1,306 | +1.10 | −0.09 to +2.26 |
| Fixed | Uniform | 1,344 | 1,348 | −0.12 | −0.72 to +0.49 |
| Active | DIA-16 value | 1,448 | 1,409 | +1.13 | −0.43 to +2.78 |
| Active | Uniform active | 1,448 | 1,368 | +2.31 | +1.19 to +3.41 |

The fixed policy lost 22/768 on pooled rare returns against the filter.
The active policy gained 55/768 on late changes against DIA-16, lost 3/768
on rare returns and lost 19/768 on stationary cases. The last loss of
2.47 points exceeds the registered two-point limit. All 19 came from
recurring rules. Both got 384/384 stable cases right. On independent
rules the learned active policy got only 13/384 right.

Across the four high-shift blocks the active policy led DIA-16 by 62/1,536.
Across the four low-shift blocks it trailed by 22/1,536. These are
descriptive regroupings of the same histories.

## Which part helped?

Exploratory crossover using the existing paid replies. Rows select the
third exchange. Columns interpret the resulting history. Each diagonal
prediction had to match the saved answer exactly.

| Buyer / reader | DIA-16 | Uniform | Learned |
|---|---:|---:|---:|
| DIA-16 | 1,409 | 1,411 | 1,407 |
| Uniform | 1,371 | 1,368 | 1,387 |
| Learned | 1,422 | 1,422 | 1,448 |

Keeping the learned reader and changing the buyer from uniform to learned
added 61 correct answers. Keeping the learned buyer and changing the reader
from uniform to learned added 26. These comparisons overlap. With DIA-16
purchases, the learned reader lost two answers versus DIA-16.

## Reliability and limits

The learned active policy changed 349 of 432 purchases versus DIA-16.
It corrected 227 guesses and spoiled 188. Its mean confidence was 44.32%
against 41.90% accuracy. Brier loss was 0.1314 versus DIA-16's 0.1304
and uniform active's 0.1369. All predictions had confidence estimates.
The learned fixed and active policies each fell back on 31/432 histories.
Uniform fixed fell back on 31 and uniform active on 30.

All 126 smoke jobs and 3,024 study jobs replayed exactly. An overlapping
execution reused the same study folder and produced the same digest.
Count each history once. The separate rescorer checked teacher timing,
paid replies, predictions against gold and aggregates. Stage 0 passed.
G01 passed. G02 flagged last-only losing 9.5 points on first questions
versus the filter. No adapter errors. G03 and G04 lacked shared cognitive
metrics and sealed cases. No independent confirmation.

Next test a buyer that scores each purchase under both the learned and
DIA-16 beliefs and maximizes the worse expected accuracy. Keep the reader
fixed and use new histories to test whether recurring losses shrink.

## Reproduction

Use the single-thread CPU settings and platform preflight in [DIA-16](DIA16.md).
Use a fresh folder outside Git for execution. Refit requires the earlier
336 histories. The committed weights suffice for evaluation.

~~~powershell
python -m experiments.dia17 ../round2
python -m experiments.dia16_campaign ../round3 --learned
python -m experiments.dia16_campaign ../round3 --learned --replay
python -m tools.dia17_diagnostics ../round3
python -m tools.dia17_cross ../round3
~~~
