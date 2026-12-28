# Milestone IV | Which question should AnRq ask?

**Choosing informative inputs beat random sampling twice. Reordering questions after every answer did not clear the full replication criterion.** Keep the fixed ranking as a baseline.

[Registration](DIA34_PLAN.md) | [Results and paired intervals](../../Experiment%20Result/BALAH/DIA34.json) | [Interactive tool](../../tools/query_dia34.py)

## What changed

DIA-33B learned a rule from 48 supplied examples. DIA-34 starts with 24 observations and a pool of 136 possible questions. It uses the same bounded Boolean language. The learner retains 64 distinct functions from forward and backward synthesis and weights them by their fit and complexity. It can buy 12 clean answers. An independent 96-input set is unavailable for purchase.

The adaptive policy asks where weighted predictions are closest to evenly split, then reduces the weight of each incorrect candidate by a factor of four. The planned policy ranks the pool once using initial weights. Both start with the same question. The random control takes the first 12 inputs in the same shuffled pool. Each arm synthesizes a new rule after the purchases. Exact recovery means agreement on all 256 clean inputs. Reserved accuracy counts only the 96 inaccessible inputs. Neither the question strategy nor the grammar was learned by a neural network.

## Exact rules recovered

| Panel | Initial | Random | Planned | Adaptive |
|---|---:|---:|---:|---:|
| Chain | 35 / 37 | 51 / 55 | 60 / 62 | 63 / 63 |
| Balanced | 40 / 40 | 49 / 48 | 57 / 59 | 61 / 60 |
| Two noisy initial labels | 5 / 2 | 21 / 20 | 28 / 31 | 46 / 40 |
| Five-way parity | 34 / 35 | 57 / 55 | 58 / 55 | 58 / 52 |
| Total per 256 | 114 / 114 | 178 / 178 | 203 / 207 | 228 / 215 |

Each cell gives study / fresh repeat. Each panel has 64 worlds per cohort. The common evaluation sets and label budgets make comparisons within DIA-34 meaningful. DIA-33B used a different budget.

- Against random, adaptive gained 19.53 percentage points (paired 95% interval 14.06 to 25.00) and 14.45 points (9.38 to 19.92).
- Against planned, gains were 9.77 points (5.47 to 14.06) and 3.13 points (-1.17 to 7.42). The repeat did not establish an advantage.
- On repeat parity, adaptive got 5,587 of 6,144 reserved answers right versus 5,765 for random. The 2.90-point loss exceeded the two-point guard. The primary study passed, the repeat failed.

## Diagnostic and next decision

The initial 64 candidates lacked the true parity function in 29 study and 28 repeat worlds. Of the 18 failed adaptive parity recoveries, 15 began without the correct explanation. The final adaptive question had over 99% weighted agreement in 88 of 128 parity worlds. Only five of these 88 ended with an incorrect rule. High agreement alone would be a poor reason to discard a successful strategy. These are exploratory diagnostics.

For DIA-34B test regenerating hypotheses after four and eight purchases against a matched control that performs the extra searches without changing its queries. Keep fresh worlds and the original parity guard.

## Reproduce

Run from BALAH-Astra at revision 24837ad8. Use separate external directories for smoke, study and repeat. Repeat each command with --replay.

```powershell
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh34 --active --cohort study
```

All three histories reproduced exactly. All eight platform gates passed. GAUNTLET Stage 0 passed the four applicable data checks. G01 and G02 passed on the sampled reserved query in both full cohorts. Neural Stage 1 does not apply. G03 and G04 were unavailable. This is exploratory evidence without sealed confirmation.

To ask your own teacher, provide JSON pairs of integer input (0 to 255) and binary label. The interactive tool accepts a budget and uses all remaining inputs by default. A Python caller can pass a restricted pool to session. Feature x0 is the least significant bit.

```powershell
../.venv/Scripts/python.exe -m tools.query_dia34 docs/BALAH/DIA33_example.json --budget 12
```
