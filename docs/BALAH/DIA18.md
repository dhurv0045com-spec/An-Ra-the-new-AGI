# DIA-18 | Can one question protect both outcomes?

**Hold all three proposals.** On fresh histories the learned DIA-17 policy
still scored highest overall. All three alternatives recovered recurring
answers and gave up more after late changes. The earlier DIA-17 deficit
against DIA-16 on recurring rules shrank from 19 to one answer here.
The size of that earlier loss did not repeat.

## Registered screen

[Plan](DIA18_PLAN.md) at bdcc2a12, execution source ae5731c9. Frozen
DIA-16 and DIA-17 beliefs each proposed six guesses per public input.
Each scored the expected accuracy of both sets of proposals using its
own ideal reader. The final answer reader stayed fixed at DIA-17 except
for the original filter and complete DIA-16 controls. Every history used
three exchanges, 21 replies and 144 submitted symbols per policy.

| Policy | Overall / 3,456 | Recurring / 384 | Late / 768 | Rare pair / 768 |
|---|---:|---:|---:|---:|
| DIA-15 filter | 1,202 | 279 | 190 | 168 |
| DIA-16 | 1,350 | 280 | 236 | 193 |
| DIA-16 choice with DIA-17 reader | 1,370 | 283 | 242 | 201 |
| DIA-17 active | 1,419 | 279 | 299 | 203 |
| A · Highest minimum accuracy | 1,383 | 290 | 260 | 201 |
| B · Lowest maximum regret | 1,397 | 282 | 261 | 208 |
| C · Highest average accuracy | 1,407 | 284 | 265 | 212 |

Paired 95% history bootstrap intervals in percentage points against DIA-17
were −2.14 to +0.03 for A, −1.71 to +0.38 for B and −1.33 to +0.61 for C.
All three exceeded the two-point loss limit on late changes. C beat full
DIA-16 by 1.65 points (+0.32 to +2.98), but its interval against DIA-16
choice with the learned reader included zero (−0.06 to +2.26).
All policies scored 384/384 on stable rules and at most 19/384 on
independent rules.

## Exploratory paired endings

For each of 144 recurring and late-change histories, rerun with the opposite
ending. Check that prior examples, two exchanges, test inputs and each
policy's third input and six guesses match across endings. Score replies
under the corresponding ending. The original histories contribute once to
each pair. This diagnostic reuses the study and provides no confirmation.

| Policy | Stay / 1,152 | Change / 1,152 | Different reply / 144 |
|---|---:|---:|---:|
| DIA-17 | 876 | 408 | 139 |
| A | 917 | 356 | 138 |
| B | 924 | 369 | 142 |
| C | 922 | 373 | 140 |

C recovered 46 answers on stays and lost 35 on changes. B most often
elicited different replies under the two endings. A different reply alone
does not identify the new mapping to the learner.

On changed endings DIA-17 got a positive third reply in 98/144 histories.
It answered 322/784 follow-ups correctly on those histories. On stays
it got 132 positives and answered 829/1,056 correctly on those histories.
The subsets differ. These conditional rates cannot establish causality.
Next isolate ambiguity after a hit by counting how many compatible rules
remain and testing a question that separates their predictions.

## Checks and reproduction

C changed 127 inputs and only the guesses on another 92 histories relative
to DIA-17. It corrected 94 predictions and spoiled 106. A corrected 87 and
spoiled 123. B corrected 100 and spoiled 122. All three used the same reader
as DIA-17 on the same purchases. Their fallback counts were 37, 34 and 34.

126 smoke jobs and 3,024 study jobs replayed exactly. A separate rescorer
checked teacher timing, budgets, replies, scores and aggregates. Stage 0,
serial parity, G01 and G02 passed. G03 and G04 lacked shared cognition
metrics and sealed confirmation. Palantiri compiles the jobs and contrasts.
The local runner evaluates symbolic policies and applies the registered
decision rules. GAUNTLET first-query checks do not measure the eight-answer
tradeoff. No neural model training or notebook changes.

Use the DIA-16 single-thread settings and platform preflight. Run with
a new folder outside Git. Repeat the first two commands with --smoke
in a separate folder first.

~~~powershell
python -m experiments.dia16_campaign ../round4 --robust
python -m experiments.dia16_campaign ../round4 --robust --replay
python -m tools.dia18_changes ../round4 ../changes.json
python -m tools.dia18_twins ../round4 ../twins.json
~~~
