# Growth and execution pilot tables

Means over six matched seeds. Accuracy and deltas are in percent and percentage points respectively. Forward introduces shared tasks first. Reverse introduces the two novel tasks first.

## Forward

| Arm | Accuracy | Shared | Novel | Forgetting |
|---|---:|---:|---:|---:|
| early_fresh | 90.06 | 97.01 | 69.21 | 2.18 |
| early_prefix | 87.68 | 95.12 | 65.36 | 3.14 |
| early_rotate | 89.65 | 95.68 | 71.55 | 2.72 |
| fixed_fresh | 67.22 | 72.72 | 50.72 | 0.56 |
| fixed_prefix | 66.37 | 72.33 | 48.50 | 1.02 |
| fixed_rotate | 68.26 | 74.50 | 49.54 | -1.13 |
| late_fresh | 84.33 | 82.81 | 88.87 | 1.80 |
| late_prefix | 81.38 | 80.01 | 85.48 | 4.00 |
| late_rotate | 82.52 | 81.16 | 86.59 | 1.28 |
| matched_fresh | 89.88 | 92.97 | 80.60 | 1.92 |
| matched_prefix | 88.61 | 91.86 | 78.84 | 2.66 |
| matched_rotate | 88.66 | 93.32 | 74.67 | 1.62 |
| residual_rotate | 81.38 | 79.51 | 86.98 | 1.40 |
| sham_rotate | 82.29 | 80.69 | 87.11 | 1.15 |
| wide_rotate | 87.40 | 94.10 | 67.32 | 0.17 |

| Contrast | Mean | Positive seeds | Minimum | Maximum |
|---|---:|---:|---:|---:|
| early_rotate minus wide_rotate | +2.25 | 5/6 | -0.10 | +4.20 |
| early_fresh minus late_prefix | +8.68 | 6/6 | +4.00 | +14.36 |
| early_fresh minus late_fresh | +5.73 | 6/6 | +3.03 | +9.67 |
| early_rotate minus late_rotate | +7.13 | 6/6 | +2.83 | +10.16 |
| late_rotate minus late_prefix | +1.14 | 4/6 | -0.98 | +4.20 |
| late_rotate minus late_fresh | -1.81 | 1/6 | -5.18 | +0.20 |
| late_rotate minus matched_rotate | -6.14 | 1/6 | -12.79 | +3.12 |
| late_rotate minus fixed_rotate | +14.26 | 6/6 | +11.72 | +18.75 |
| residual_rotate minus late_rotate | -1.14 | 1/6 | -5.57 | +1.95 |
| residual_rotate minus sham_rotate | -0.91 | 3/6 | -4.49 | +0.68 |

## Reverse

| Arm | Accuracy | Shared | Novel | Forgetting |
|---|---:|---:|---:|---:|
| early_fresh | 87.45 | 91.21 | 76.17 | 1.49 |
| early_prefix | 86.96 | 92.06 | 71.68 | 3.24 |
| early_rotate | 84.54 | 84.44 | 84.83 | 0.24 |
| fixed_fresh | 55.70 | 50.02 | 72.72 | 0.69 |
| fixed_prefix | 54.96 | 49.13 | 72.46 | 1.99 |
| fixed_rotate | 56.38 | 50.69 | 73.44 | 0.37 |
| late_fresh | 77.39 | 78.95 | 72.72 | 1.82 |
| late_prefix | 76.56 | 77.93 | 72.46 | 3.01 |
| late_rotate | 77.07 | 78.28 | 73.44 | 1.25 |
| matched_fresh | 84.10 | 87.91 | 72.66 | 1.13 |
| matched_prefix | 80.70 | 82.94 | 73.96 | 4.13 |
| matched_rotate | 80.11 | 79.75 | 81.18 | 2.38 |
| residual_rotate | 76.61 | 77.67 | 73.44 | 1.12 |
| sham_rotate | 76.40 | 77.39 | 73.44 | 1.49 |
| wide_rotate | 90.89 | 96.96 | 72.66 | 0.33 |

| Contrast | Mean | Positive seeds | Minimum | Maximum |
|---|---:|---:|---:|---:|
| early_rotate minus wide_rotate | -6.35 | 0/6 | -11.52 | -0.49 |
| early_fresh minus late_prefix | +10.89 | 6/6 | +4.30 | +20.02 |
| early_fresh minus late_fresh | +10.06 | 6/6 | +5.76 | +17.29 |
| early_rotate minus late_rotate | +7.47 | 6/6 | +3.03 | +11.62 |
| late_rotate minus late_prefix | +0.50 | 5/6 | -1.56 | +2.34 |
| late_rotate minus late_fresh | -0.33 | 3/6 | -4.10 | +2.15 |
| late_rotate minus matched_rotate | -3.04 | 2/6 | -11.23 | +0.20 |
| late_rotate minus fixed_rotate | +20.69 | 6/6 | +15.92 | +24.80 |
| residual_rotate minus late_rotate | -0.46 | 3/6 | -1.95 | +0.49 |
| residual_rotate minus sham_rotate | +0.21 | 6/6 | +0.10 | +0.49 |

## Operator learning at length 64

| Mode | Reversible | Local | Soft | Hard | Path survived | Wrong start scored against original | Changed targets | Both correct on changed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| terminal | True | 40.91 | 24.58 | 33.11 | 11.78 | 21.19 | 3072 | 407 |
| first | True | 68.93 | 24.77 | 61.78 | 49.54 | 12.24 | 3072 | 1569 |
| random | True | 55.99 | 31.77 | 62.57 | 49.54 | 13.05 | 3072 | 1597 |
| step1 | True | 72.22 | 24.77 | 64.36 | 53.45 | 11.85 | 3072 | 1687 |
| terminal | False | 50.87 | 50.29 | 54.39 | 17.02 | 54.00 | 6 | 2 |
| first | False | 67.86 | 64.32 | 66.37 | 51.37 | 67.61 | 6 | 4 |
| random | False | 60.79 | 65.82 | 65.76 | 51.37 | 66.31 | 6 | 4 |
| step1 | False | 70.35 | 65.85 | 67.87 | 51.37 | 68.10 | 6 | 4 |
