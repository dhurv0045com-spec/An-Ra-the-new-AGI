# Milestone IV | Discovering executable rules

DIA-33B recovered 414 of 512 hidden Boolean functions exactly across two fresh cohorts. A wider forward search recovered 195. Exact recovery means all 256 outputs agree, even if the expression is written differently. The hybrid got 103,245 of 106,496 unseen predictions right. Near misses still count as failed discoveries.

## What was supplied

The learner receives 48 distinct integer inputs with observed binary labels. It has eight binary features and three operators, AND, OR and XOR. It can use a feature once per formula and up to five features in total. It never receives the panel, target program or test labels. The simulator uses this same restricted language. This tests symbolic composition under a strong prior. No Janus weights changed.

## First experiment

[Registration](DIA33_PLAN.md) | [Metrics](../../Experiment%20Result/BALAH/DIA33.json)

A fixed library contains eight features and 84 two-feature rules. Forward synthesis ranks intermediate programs by observation errors and size, then extends the best 16. Blind synthesis retains random candidates but uses the same final scoring rule. Both consider 4,412 proposals including duplicates. We also compared an ID3 tree and shuffled-label control.

| Exact recovery on the two clean panels | Study /128 | Repeat /128 |
|---|---:|---:|
| Guided | 74 | 75 |
| Blind | 39 | 37 |
| Fixed | 0 | 0 |
| Decision tree | 35 | 34 |
| Shuffled | 1 | 0 |

The fixed library cannot represent all four required features. Blind search is the more informative comparison. Guidance recovered 57 and 58 balanced formulas but only 17 chains each time. On parity it lost to blind search twice. Partial formulas can be poor predictors even when they belong in the correct solution.

## Second experiment

[Registration](DIA33B_PLAN.md) | [Metrics](../../Experiment%20Result/BALAH/DIA33B.json)

Start with the outside of a formula. For each partial expression, fill its unknown part with both possible values. Where both completions predict the same wrong label, that error is unavoidable. Rank by these errors and a smaller penalty for unresolved cases. Collapse equivalent partial expressions. Choose between the completed backward program and the forward answer using observed labels alone.

The hybrid tried at most 6,548 proposals. The wider forward and blind searches tried 6,572 each. These counts do not guarantee equal elapsed time. The second study used fresh worlds and changed the primary outcome to the two chain panels before running.

| Exact recovery, study / repeat | Hybrid | Wider forward | Original forward | Wider blind |
|---|---:|---:|---:|---:|
| Clean chain, 64 each | 54 / 55 | 22 / 16 | 22 / 15 | 16 / 13 |
| Chain with two flipped labels, 64 each | 41 / 38 | 4 / 3 | 3 / 3 | 1 / 0 |
| Balanced pairs, 64 each | 54 / 58 | 52 / 53 | 52 / 52 | 38 / 26 |
| Five-way parity, 64 each | 58 / 56 | 24 / 21 | 14 / 15 | 33 / 22 |

The hybrid beat wider forward search on the primary outcome by 53.91 percentage points (paired 95% interval 44.53 to 62.50) and 57.81 (49.22 to 66.41). Both registered screens passed. The noisy chains remain the largest weakness. Next test whether a learner can choose a new observation that separates rival programs without seeing the answer first.

## Run the learner

From BALAH-Astra, supply JSON pairs of integer inputs 0 to 255 and labels 0 or 1. Feature x0 is the least significant bit. The output includes the expression, training mistakes and predictions for every unseen input.

```powershell
../.venv/Scripts/python.exe -m tools.discover_dia33 docs/BALAH/DIA33_example.json
```

In this [example](DIA33_example.json) from seed 392001 the learner returned `((((x2 ^ x7) ^ x5) | x3) ^ x4)`. It disagreed with two corrupted observations and got all 208 unseen predictions right. Wider forward search got 152. The public interface reproduced the selected program and unseen scores in all 512 DIA-33B worlds.

## Evidence and reproduction

Use revision e2fb598b for DIA-33 and d9bd8676 for DIA-33B. From the repository run the command below with distinct external output folders for smoke, study and repeat. Add --reverse for DIA-33B and repeat each invocation with --replay.

```powershell
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh33 --cohort study
```

All six histories reproduced exactly. Stage 0 originally blocked a lowest-index diagnostic with 90.62% majority labels. Seeded uniform sampling within each split repaired that probe without changing training inputs, the 208 unseen cases or GAUNTLET. Four applicable Stage 0 checks passed. These CPU symbolic studies have no neural Stage 1. Stage 2 G01 passed. G02 failed in both studies and repeats because it used the leading learner as reference and weaker controls regressed on one sampled query per world. G03 and G04 were unavailable, with no shared neural metrics or sealed confirmation. The registered outcomes remain exploratory.
