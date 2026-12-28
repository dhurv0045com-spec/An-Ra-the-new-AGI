# Milestone IV | DIA-36 | How many inputs matter?

**Keep Flex optional.** It recovered 168 of 192 clean rules, compared
with 137 for Five and 164 for Six. It gained on six-input rules but
lost too much reserved accuracy on noisy five-input rules. None of
the registered comparisons passed in both cohorts.

[Plan](DIA36_PLAN.md) | [Exploratory question plan](DIA36_QUESTION_PLAN.md) | [Results and provenance](../../Experiment%20Result/BALAH/DIA36.json) | [Search](../../experiments/dia36.py) | [Independent audit](../../tools/audit_dia36.py)

## What the learner saw

Each of two cohorts contains 32 four-input, 32 five-input and 32
six-input functions. All 192 full cases and 12 smoke cases are distinct
from one another and from DIA-35. They use eight-bit inputs, read-once
AND, OR, XOR rules and either a chain or a chain joined to a pair.
The learner knows the grammar and the range of sizes. It receives no
target size, relevant bit positions or panel name.

Each world starts with 24 labels, allows 12 purchases from 136 inputs
and reserves 96. The corrupted interview flips two initial labels
**before** acquisition. Its subsequent purchases are reliable. Exact
recovery means agreement with the clean rule on all 256 inputs.

All refits keep 16 distinct functions per layer, use the same forward
grammar through six inputs and generate 5,420 proposals. Five and Six
use their assumed input count only to rank partial rules. Flex tries
four, five and six, minimizing twice the number of contradictory
example pairs plus assumed size. All three compute the same scores
on the same transcript. Their final program can use fewer bits.
The common question policy is the older DIA-34 one. This experiment
changed the beam width and omitted reverse search, so DIA-35 accuracy
is not a directly comparable baseline.

## Exact recovery

Entries give study / repeat, each out of 96. Last uses one additional
Flex search to choose the twelfth question. Tolerant is the subsequent
noise-aware variant. Both cost 10,840 proposals including the final refit.

| Method | Clean | Two wrong initial labels |
|---|---:|---:|
| Five | 67 / 70 | 55 / 52 |
| Six | 79 / 85 | 58 / 55 |
| Flex | 81 / 87 | 58 / 55 |
| Last | 90 / 90 | 58 / 55 |
| Tolerant | 90 / 90 | 63 / 58 |

On clean data Flex's final program had the correct number of inputs
in 183 cases, the correct set in 182 and the exact function in 168.
With noise those counts fell to 149, 138 and 113. The independent
audit flipped each input bit across the truth table to check relevance.

- **Flex versus Five.** Clean gains were 14.58 points (paired
  bootstrap 95% interval 8.33 to 21.88) and 17.71 (10.42 to 26.04).
  All 31 extra recoveries were six-input functions. On noisy five-input
  cases reserved accuracy fell by 2.54 and 2.73 points. Both exceed
  the registered two-point loss limit.
- **Flex versus Six.** The clean gain was 2.08 points in each cohort.
  Both intervals included zero [0.00, 5.21]. Their aggregate noisy
  exact scores were identical.
- **Last versus Flex.** Splitting zero-error candidate votes added
  9.38 points [4.17, 15.62] on clean study cases but only 3.13
  [-1.04, 8.33] in the repeat. It changed 43 questions per clean
  cohort. On 190 noisy cases no candidate fit all 35 labels. One
  more had no informative split. Last fell back in 191 of 192 cases.

## Can the last question tolerate early errors?

After smoke and before inspecting full results, we registered a
[secondary comparison](../../tools/tolerant_dia36.py). Retain candidates
that match the first 11 purchases, then minimize initial errors among
those candidates. Ask where the surviving votes split most evenly.
The final refit is unchanged. The selector knows purchases are reliable
but never sees the corruption positions or count.

The method changed 54 / 43 noisy questions and no clean questions.
It gained seven exact matches and lost two in the study. It gained
four and lost one in the repeat. The improvement over Last was 5.21
points [-1.04, 11.46] and 3.13 points [-1.04, 8.33]. The direction
repeated, but both intervals include zero. Keep this exploratory.

**Next decision for DIA-37.** Test whether noisy labels prune the right
partial rules too early. Flex proposed the target in 190 of 192 clean
cases but only 141 noisy cases. Of 79 noisy errors, 51 lacked the
correct candidate entirely. Compare pruning with different reliability
weights for supplied and purchased observations. Freeze the interviews
first, then separately test corrupted purchases so that any trust
assumption can fail.

## Cost and verification

The first execution used 12.02 / 10.48 CPU seconds for Five, 11.98 /
10.05 for Six and 12.28 / 10.33 for Flex, each covering 192 refits
per cohort. Last used 24.28 / 20.83. All runs stayed within the same
0.25 CPU-second allowance averaged per refit. These are measured
process times, excluding shared acquisition and judging for the main
arms. Tolerant timing includes scalar scoring. Times vary by machine.

The Palantiri checks and GAUNTLET calibrations passed. Direct ARCH05,
scalar parity, exact six-question resume and four Stage 0 data checks
passed. G01 and G02 passed. Neural INFRA02 requires a positive
parameter count and cannot qualify this symbolic policy. G03 lacked
neural Stage 1 metrics and G04 lacked sealed cases. No neural training
or sealed confirmation was performed. Main and secondary histories
replayed exactly excluding timing. Between main cohort commits only
the audit, secondary plan and progress register changed.

## Use or reproduce

Use `--refit flex` on public examples or on a saved DIA-34B interview
with its original pool, policy, budget and seed. This changes only the
final fit. The returned bit indices are the learned rule's inputs.
Existing defaults are preserved.

```powershell
../.venv/Scripts/python.exe -m tools.discover_dia33 docs/BALAH/DIA33_example.json --refit flex
../.venv/Scripts/python.exe -m tools.query_dia34b docs/BALAH/DIA33_example.json --checkpoint ../interview36.json --refit flex
```

Use a separate fresh output directory outside Git for each of smoke,
study and repeat. Run the audit and secondary comparison after the main
campaign in each folder.

```powershell
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh36 --unknown-size --cohort study
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh36 --unknown-size --cohort study --replay
../.venv-cuda/Scripts/python.exe -m tools.audit_dia36 ../fresh36
../.venv-cuda/Scripts/python.exe -m tools.tolerant_dia36 ../fresh36
../.venv-cuda/Scripts/python.exe -m tools.tolerant_dia36 ../fresh36 --replay
```
