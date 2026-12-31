# Meridian results across DIA-03 to DIA-32

The December 29 review used the 54-job `MERIDIAN_RESUME.zip`. The first report focused on [DIA-31 and DIA-32](MERIDIAN_DIA32.md). The same archive also contains the earlier experiments. No matching DIA-01, DIA-02 or DIA-33 onward results were identified in this ZIP.

## DIA-15 to DIA-18 | Where the scores live

The [notebook builder](../../tools/build_meridian.py) defines these four GPU tests. Each of 24 Meridian runs has a `result.json` next to its checkpoint bundle. For example, open `full-512-701-mixed/result.json` and look inside `metrics`. The original symbolic [DIA-16](DIA16.md) and [DIA-17](DIA17.md) use different protocols. This archive does not establish a new run of either standalone selector study.

The main comparison below uses the 19,216,392-parameter Meridian model with full feedback and mixed training, seeds 701, 727 and 751. Extended runs use seeds 829, 853 and 877. Janus United has its own separate results.

### DIA-16 | Choosing examples

After four initial examples, the model chose three demonstrations by uncertainty or at random with equal network calls. Each run scored 128 histories with eight fresh queries each. Values come from `metrics.active`. I checked all 48 sets of per-history totals and the three distinct choices per history. Each row below pools 3,072 queries per method. Wins count seeds where uncertainty beat random.

| Width | Training feedback | Course | Random | Uncertainty | Gain in points | Wins |
|---:|---|---|---:|---:|---:|---:|
| 192 | full | mixed | 39.65% | 45.64% | +5.99 | 2/3 |
| 192 | positive | mixed | 51.79% | 62.60% | +10.81 | 3/3 |
| 512 | full | blocked | 29.82% | 31.54% | +1.73 | 1/3 |
| 512 | full | extended | 34.86% | 41.24% | +6.38 | 3/3 |
| 512 | full | interleaved | 21.74% | 27.34% | +5.60 | 3/3 |
| 512 | full | mixed | 36.13% | 44.30% | +8.17 | 3/3 |
| 512 | positive | extended | 29.17% | 27.73% | -1.43 | 1/3 |
| 512 | positive | mixed | 46.81% | 50.62% | +3.81 | 2/3 |

On the main comparison, correct answers went from 492 to 582, 287 to 379 and 331 to 400. That adds 251 correct answers across the three seeds. Across configurations uncertainty won 18 of 24 runs. The positive-only extended course lost on average. Runs share training and evaluation designs, so these wins are descriptive.

### DIA-17 | Which answers to trust

At the 80% confidence threshold, the main model accepted 10,601 of 21,504 answers. Of those, 527 were wrong. Coverage is the accepted share of all queries. Accepted accuracy uses only accepted queries. Wrong accepted uses all queries as its denominator. Confidence multiplies marginal bit probabilities. Lower Brier scores indicate smaller probability errors.

| Width | Training feedback | Course | Exact | Coverage | Accepted accuracy | Wrong accepted | Bit Brier | Confidence Brier |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 192 | full | mixed | 56.95% | 54.04% | 96.23% | 2.04% | 0.10526 | 0.05150 |
| 192 | positive | mixed | 56.14% | 52.92% | 95.38% | 2.45% | 0.11017 | 0.06025 |
| 512 | full | blocked | 45.35% | 51.55% | 76.97% | 11.87% | 0.21488 | 0.22269 |
| 512 | full | extended | 54.99% | 51.25% | 94.44% | 2.85% | 0.11255 | 0.06784 |
| 512 | full | interleaved | 53.79% | 48.54% | 95.22% | 2.32% | 0.10971 | 0.06513 |
| 512 | full | mixed | 54.02% | 49.30% | 95.03% | 2.45% | 0.11055 | 0.06496 |
| 512 | positive | extended | 54.65% | 50.72% | 93.94% | 3.07% | 0.11751 | 0.07280 |
| 512 | positive | mixed | 54.41% | 49.50% | 94.99% | 2.48% | 0.11359 | 0.06847 |

### DIA-15 and DIA-18 | Changes of rule and training order

When the mapping switched before the third purchase, the main model recovered only 71 of 1,536 answers. Masking negative feedback gave 69, shuffling history gave 26, keeping only recent history gave 3 and removing history gave 1. The confidence rule accepted zero answers on this panel.

The first three numeric columns show the main model under full evaluation history. The final three compare matched blocked and interleaved curricula at width 512, also with full feedback. Each panel contains 512 queries per seed. The aggregate weights panels equally. A dash means no accepted answers.

| Panel | Mixed exact | Coverage | Accepted accuracy | Blocked exact | Interleaved exact | Gain in points |
|---|---:|---:|---:|---:|---:|---:|
| prefix | 100.00% | 100.00% | 100.00% | 83.46% | 100.00% | +16.54 |
| suffix | 100.00% | 100.00% | 100.00% | 82.29% | 99.93% | +17.64 |
| transform | 99.35% | 93.82% | 99.93% | 92.97% | 98.63% | +5.66 |
| rare | 2.73% | 0.00% | - | 1.63% | 2.67% | +1.04 |
| two | 6.51% | 0.00% | - | 3.78% | 6.51% | +2.73 |
| stable | 21.29% | 0.07% | 100.00% | 8.20% | 20.77% | +12.57 |
| drift | 76.56% | 56.71% | 98.28% | 10.81% | 73.57% | +62.76 |
| elastic | 88.22% | 75.46% | 95.86% | 98.37% | 86.33% | -12.04 |
| three | 2.73% | 0.00% | - | 2.99% | 2.86% | -0.13 |
| independent | 1.17% | 0.07% | 0.00% | 1.17% | 0.46% | -0.72 |
| switch | 4.62% | 0.00% | - | 3.26% | 4.56% | +1.30 |
| reversal | 80.66% | 96.55% | 81.79% | 74.02% | 82.55% | +8.53 |
| long | 92.51% | 98.50% | 93.13% | 76.50% | 92.97% | +16.47 |
| new_length | 79.95% | 69.01% | 91.70% | 95.38% | 81.32% | -14.06 |
| All | 54.02% | 49.30% | 95.03% | 45.35% | 53.79% | +8.45 |

## DIA-03 to DIA-14 | Symbolic results

The first nine studies have 42 result files under `symbolic/`. These are selected comparisons using the stored arm names. Each study has its own task and scoring rules.

| Study | Saved comparison |
|---|---|
| DIA-03 | On new periods at budget 80, all six arms scored 0/12. |
| DIA-04 | On varied tests, adaptive recovered 12/18, static 10/18, transfer 6/18 and reset 4/18. |
| DIA-05 | On suffix cases, boundary recovered 34/48 and no history 9/48. |
| DIA-06 | Rank recovered 85/128, fixed 79/128 and raw 62/128. |
| DIA-07 | Learn recovered 69/96, switch 66/96 and shuffle 34/96. |
| DIA-08 | Learn recovered 63/96, the DIA-07 control 36/96 and cold 29/96. |
| DIA-09 | Select recovered 50/96 and equal 51/96. |
| DIA-10 | Adaptive recovered 71/96 and group 70/96. |
| DIA-11 | Provisional recovered 70/96 and adaptive 71/96. |

DIA-12 through DIA-14 share 320 histories across five scenarios. The following counts come from `STATUS.json` under `panels`. Each scenario has 512 queries. Both rare blocks favored all replies. The independent scenario showed a small loss.

| Scenario | All replies | Positive only | Gain in points | Reported 95% interval in points |
|---|---:|---:|---:|---:|
| rare | 110 | 88 | +4.30 | +0.78 to +7.81 |
| repeat | 133 | 88 | +8.79 | +4.88 to +13.28 |
| recurring | 430 | 411 | +3.71 | +1.37 to +6.45 |
| stable | 512 | 512 | +0.00 | +0.00 to +0.00 |
| independent | 19 | 22 | -0.59 | -2.73 to +1.37 |

## DIA-19 to DIA-32 | Later studies

For each of eight groups in `late/status.json`, the digest in `late/<group>/verified.json` matched the selected run's `study/report.json`. These reports all mark scientific completion false. A passed check applies only to its stated test.

| Study | Recorded outcome |
|---|---|
| DIA-19 | Entropy beat degree by 1.56 points and random by 3.91. In DIA-19D, repair beat extended random by 5.27 points but failed both matched-reader checks. |
| DIA-20 to DIA-23 | The combined report passed its reader, planning and override checks. |
| DIA-24 | Override, equal and hard passed. Grid, fixed and cold failed. |
| DIA-25 | Periodic beat adaptive and cold. Partial beat adaptive but missed the cold comparison. |
| DIA-26 to DIA-28 | The original group passed 26 and 27. It missed 28. The later DIA-30 report also missed the DIA-26 check. |
| DIA-29 and DIA-30 | Both passed their own checks. DIA-28 still failed in both follow-ups. |
| DIA-31 | 213 verified rounds. At 30% missing observations the primary round favored Renew by 1.37 points over Compact and 0.90 over Reset. One interrupted round excluded. |
| DIA-32 | At 30% test noise, training with noisy examples lifted 20M Janus United from 1.39% to 8.16% and the small control from 2.24% to 7.57%. |

See [the detailed GPU audit](MERIDIAN_DIA32.md) for checkpoint integrity, Janus United, Janus 2 and recovery limits. This review reads saved results only. No models were retrained or rescored.
