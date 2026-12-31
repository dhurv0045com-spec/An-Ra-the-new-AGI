# Janus United | Scores by DIA study

Block 2 includes three paired seeds per training condition. Each column pools the same test inputs across those three checkpoints. The denominator is per checkpoint. Scores are percentages. See [the interpretation and limits](DIA42.md) before comparing studies.

| DIA | Test | N | Method / control | Clean training | Noise training |
|---:|---|---:|---|---:|---:|
| 01 | Unseen GF(23) inputs | 30 | direct / lookup | 2.22% / 100.00% | 0.00% / 100.00% |
| 02 | Diagnostic vs passive inputs | 320 | direct / lookup | 7.29% / 100.00% | 7.29% / 100.00% |
| 03 | Meter | 7968 | bank / majority | 90.14% / 77.80% | 91.01% / 77.80% |
| 04 | Exact lock | 7968 | bank / majority | 97.70% / 97.41% | 97.70% / 97.41% |
| 05 | Suffix | 7968 | bank / majority | 89.29% / 85.20% | 90.54% / 85.20% |
| 06 | Suffix to prefix | 7968 | bank / majority | 80.32% / 82.08% | 83.30% / 82.08% |
| 07 | Stable rearrangement | 1024 | uncertain / fixed | 100.00% / 94.89% | 100.00% / 96.09% |
| 08 | Changed mapping, fixed width | 1024 | uncertain / fixed | 67.29% / 39.91% | 69.40% / 40.53% |
| 09 | Two rules | 1024 | uncertain / fixed | 97.53% / 76.14% | 97.46% / 75.85% |
| 10 | Third rule | 1024 | uncertain / fixed | 69.66% / 41.44% | 69.56% / 43.10% |
| 11 | Singleton return | 1024 | uncertain / fixed | 72.04% / 45.41% | 74.22% / 47.43% |
| 12 | Recurring rules | 1024 | uncertain / fixed | 89.75% / 60.25% | 90.30% / 61.95% |
| 13 | Positive replies only | 1024 | uncertain / fixed | 73.08% / 45.96% | 74.06% / 48.08% |
| 14 | All replies | 1024 | uncertain / fixed | 73.80% / 48.50% | 74.09% / 50.81% |
| 15 | Switch before last purchase | 1024 | uncertain / fixed | 3.55% / 3.12% | 4.69% / 4.17% |
| 16 | Active selection | 1024 | uncertain / fixed | 76.76% / 46.94% | 78.48% / 48.73% |
| 17 | Independent history | 1024 | uncertain / fixed | 0.46% / 0.65% | 1.07% / 1.82% |
| 18 | Switch before second purchase | 1024 | uncertain / fixed | 4.69% / 2.99% | 11.85% / 8.85% |
| 19 | Causal intervention masks | 320 | balanced / vote | 51.25% / 66.88% | 49.17% / 66.88% |
| 20 | permutation | 512 | janus / history | 60.09% / 19.14% | 72.20% / 19.14% |
| 21 | fanout | 512 | hundred / birth | 56.84% / 41.08% | 42.58% / 40.89% |
| 22 | fanout | 512 | lookahead / greedy | 72.27% / 64.78% | 68.49% / 61.46% |
| 23 | reversal | 512 | override / equal | 49.67% / 51.76% | 56.84% / 57.36% |
| 24 | gradual | 1024 | adaptive / cold | 47.20% / 48.37% | 44.04% / 45.77% |
| 25 | periodic | 1024 | periodic / cold | 47.88% / 45.05% | 50.46% / 47.66% |
| 26 | variable | 2048 | cautious / periodic | 46.32% / 46.14% | 47.27% / 47.15% |
| 27 | broken | 2048 | fallback / periodic | 46.94% / 45.61% | 47.61% / 46.21% |
| 28 | long | 2048 | template / cold | 45.85% / 45.87% | 47.09% / 47.15% |
| 29 | offset | 2048 | compact / template | 47.23% / 47.67% | 47.95% / 48.10% |
| 30 | change | 1024 | renew / compact | 50.91% / 48.76% | 52.44% / 49.28% |
| 31 | missing | 1024 | renew / compact | 45.35% / 45.12% | 45.83% / 45.38% |
| 32 | 30% noisy demonstrations | 1024 | uncertain / fixed | 1.11% / 0.68% | 6.05% / 4.20% |
| 33 | Balanced | 15936 | hybrid / vote | 65.50% / 65.73% | 65.38% / 65.73% |
| 34 | Parity | 15936 | hybrid / vote | 63.50% / 61.33% | 64.74% / 61.33% |
| 35 | Mixed operators | 15936 | hybrid / vote | 52.55% / 51.91% | 52.88% / 51.91% |
| 36 | Six inputs | 15936 | hybrid / vote | 65.35% / 64.72% | 64.92% / 64.72% |
| 37 | Active coverage | 15936 | hybrid / vote | 67.74% / 68.16% | 68.30% / 68.16% |
| 38 | Late error | 15936 | hybrid / vote | 62.47% / 63.17% | 60.97% / 63.17% |
| 39 | Echoed errors | 15936 | hybrid / vote | 53.50% / 53.51% | 52.81% / 53.51% |
| 40 | Early and late errors | 15936 | hybrid / vote | 60.41% / 61.01% | 59.68% / 61.01% |
| 41 | Source change | 15936 | hybrid / vote | 61.36% / 60.87% | 60.41% / 60.87% |
| 42 | Intermittent sources | 15936 | hybrid / vote | 65.02% / 65.67% | 65.25% / 65.67% |

## Additional permutation trials

Blocks 4 and 5 include six checkpoints on each of two sets of 128 histories, with eight queries per history. The final two policies spend the same additional observations. Wins count checkpoint and block pairs where guarded selection beat the matched fixed control.

| DIA | Uncertainty | Count only | Fixed extra | Selected extra | Extra per history | Wins / 12 |
|---:|---:|---:|---:|---:|---:|---:|
| 07 | 99.89% | 99.98% | 99.98% | 99.98% | 0.000 | 0 |
| 08 | 65.06% | 65.23% | 65.23% | 65.23% | 0.000 | 0 |
| 09 | 97.66% | 97.72% | 97.72% | 97.72% | 0.000 | 0 |
| 10 | 71.30% | 71.49% | 71.49% | 71.49% | 0.000 | 0 |
| 11 | 73.53% | 73.58% | 73.58% | 73.58% | 0.000 | 0 |
| 12 | 89.62% | 89.74% | 89.74% | 89.74% | 0.000 | 0 |
| 13 | 72.06% | 72.15% | 72.15% | 72.15% | 0.000 | 0 |
| 14 | 73.27% | 73.37% | 73.37% | 73.37% | 0.000 | 0 |
| 15 | 2.48% | 2.91% | 35.60% | 51.27% | 1.680 | 12 |
| 16 | 77.37% | 77.51% | 77.51% | 77.51% | 0.000 | 0 |
| 17 | 0.98% | 2.62% | 2.90% | 2.75% | 1.857 | 5 |
| 18 | 7.71% | 10.33% | 36.76% | 51.40% | 1.616 | 12 |
| 32 | 3.06% | 6.41% | 6.30% | 6.27% | 0.052 | 3 |

## Program search follow-up

Exact recovery requires agreement on all 256 inputs. Each panel has 48 worlds across two cohorts. Coverage and the two nonneural controls are shared. The last column averages the six checkpoints.

| DIA | Correct program available | Fixed | Committee | Janus mean |
|---:|---:|---:|---:|---:|
| 33 | 45 | 40 | 44 | 39.00 |
| 34 | 48 | 48 | 48 | 48.00 |
| 35 | 7 | 7 | 7 | 7.00 |
| 36 | 0 | 0 | 0 | 0.00 |
| 37 | 3 | 2 | 2 | 2.00 |
| 38 | 2 | 1 | 2 | 1.00 |
| 39 | 3 | 2 | 3 | 2.00 |
| 40 | 2 | 1 | 2 | 1.00 |
| 41 | 3 | 2 | 2 | 2.00 |
| 42 | 1 | 1 | 1 | 1.00 |

### With additional DIA-36 Flex proposals

Same inputs and label budget, more search computation.

| DIA | Correct program available | Fixed | Committee | Janus mean |
|---:|---:|---:|---:|---:|
| 33 | 48 | 42 | 47 | 40.17 |
| 34 | 48 | 48 | 48 | 48.00 |
| 35 | 48 | 48 | 48 | 48.00 |
| 36 | 20 | 15 | 20 | 12.00 |
| 37 | 40 | 26 | 36 | 22.00 |
| 38 | 20 | 11 | 16 | 11.00 |
| 39 | 16 | 10 | 14 | 9.00 |
| 40 | 16 | 12 | 15 | 11.00 |
| 41 | 28 | 26 | 27 | 23.00 |
| 42 | 29 | 23 | 27 | 20.00 |
