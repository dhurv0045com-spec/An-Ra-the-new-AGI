# Curriculum and composition results

## Growth on twelve shuffled curricula

| Arm | Accuracy | Shared | Novel | Forgetting | Active steps |
|---|---:|---:|---:|---:|---:|
| online | 91.04 | 91.27 | 90.36 | 1.44 | 3776.0 |
| yoked | 88.69 | 93.01 | 75.72 | 1.14 | 3776.0 |
| early | 86.62 | 89.16 | 79.00 | 3.08 | 3968.0 |
| shuffle | 86.83 | 90.41 | 76.11 | 2.72 | 3914.7 |
| wide | 87.35 | 95.08 | 64.16 | 1.71 | 5120.0 |

## projected

All-start accuracy in percent. Each row pools eight seeds and 256 program presentations per seed. Duplicate programs may occur.

| Input | Training | Length | Program | Soft | FP64 | Sharp | Hard | Assignment | Wrong assignment code |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| factor | random | 16 | collapse | 44.53 | 44.53 | 50.10 | 50.39 | 0.00 | 0.00 |
| factor | random | 16 | independent | 41.21 | 41.21 | 50.00 | 50.00 | 57.08 | 29.30 |
| factor | random | 16 | mirror | 40.87 | 40.87 | 50.00 | 50.10 | 61.23 | 36.23 |
| factor | random | 16 | repeat | 38.43 | 38.43 | 50.00 | 50.29 | 72.75 | 48.78 |
| factor | random | 64 | collapse | 11.23 | 11.23 | 50.00 | 50.10 | 0.00 | 0.00 |
| factor | random | 64 | independent | 4.54 | 4.54 | 50.00 | 50.00 | 56.10 | 29.59 |
| factor | random | 64 | mirror | 4.05 | 4.05 | 50.00 | 50.00 | 59.96 | 37.70 |
| factor | random | 64 | repeat | 5.52 | 5.52 | 50.00 | 50.20 | 72.75 | 48.88 |
| factor | random | 128 | collapse | 0.44 | 0.44 | 50.05 | 50.44 | 0.00 | 0.00 |
| factor | random | 128 | independent | 0.05 | 0.05 | 50.00 | 50.00 | 55.37 | 28.86 |
| factor | random | 128 | mirror | 0.00 | 0.00 | 50.00 | 50.00 | 59.96 | 36.82 |
| factor | random | 128 | repeat | 0.00 | 0.00 | 50.00 | 50.15 | 73.19 | 48.73 |
| factor | step1 | 16 | collapse | 41.41 | 41.41 | 50.10 | 50.10 | 0.00 | 0.00 |
| factor | step1 | 16 | independent | 40.67 | 40.67 | 50.00 | 50.20 | 59.72 | 11.13 |
| factor | step1 | 16 | mirror | 37.11 | 37.11 | 50.05 | 50.54 | 67.77 | 21.68 |
| factor | step1 | 16 | repeat | 36.04 | 36.04 | 50.15 | 50.88 | 73.05 | 31.54 |
| factor | step1 | 64 | collapse | 0.39 | 0.39 | 50.00 | 50.00 | 0.00 | 0.00 |
| factor | step1 | 64 | independent | 0.00 | 0.00 | 50.00 | 50.20 | 58.79 | 11.13 |
| factor | step1 | 64 | mirror | 0.00 | 0.00 | 50.00 | 50.39 | 63.09 | 22.66 |
| factor | step1 | 64 | repeat | 0.00 | 0.00 | 50.00 | 50.88 | 72.80 | 30.37 |
| factor | step1 | 128 | collapse | 0.00 | 0.00 | 50.00 | 50.05 | 0.00 | 0.00 |
| factor | step1 | 128 | independent | 0.00 | 0.00 | 50.00 | 50.15 | 59.23 | 11.18 |
| factor | step1 | 128 | mirror | 0.00 | 0.00 | 50.00 | 50.49 | 62.70 | 20.36 |
| factor | step1 | 128 | repeat | 0.00 | 0.00 | 50.00 | 51.03 | 74.12 | 32.81 |
| factor | terminal | 16 | collapse | 1.86 | 1.86 | 6.45 | 6.54 | 0.00 | 0.00 |
| factor | terminal | 16 | independent | 6.93 | 6.93 | 18.75 | 18.75 | 27.25 | 12.30 |
| factor | terminal | 16 | mirror | 7.62 | 7.62 | 18.75 | 18.75 | 33.64 | 18.31 |
| factor | terminal | 16 | repeat | 7.42 | 7.42 | 18.75 | 18.75 | 63.72 | 51.03 |
| factor | terminal | 64 | collapse | 0.00 | 0.00 | 6.25 | 6.40 | 0.00 | 0.00 |
| factor | terminal | 64 | independent | 1.95 | 1.95 | 18.70 | 18.75 | 27.39 | 12.16 |
| factor | terminal | 64 | mirror | 2.39 | 2.39 | 18.65 | 18.75 | 35.40 | 19.14 |
| factor | terminal | 64 | repeat | 2.64 | 2.64 | 18.07 | 18.75 | 62.99 | 50.73 |
| factor | terminal | 128 | collapse | 0.00 | 0.00 | 6.25 | 6.49 | 0.00 | 0.00 |
| factor | terminal | 128 | independent | 0.00 | 0.00 | 15.43 | 18.75 | 28.22 | 12.74 |
| factor | terminal | 128 | mirror | 0.00 | 0.00 | 15.43 | 18.75 | 35.55 | 18.70 |
| factor | terminal | 128 | repeat | 0.00 | 0.00 | 14.50 | 18.75 | 62.74 | 52.15 |

## pairs

All-start accuracy in percent. Each row pools eight seeds and 256 program presentations per seed. Duplicate programs may occur.

| Input | Training | Length | Program | Soft | FP64 | Sharp | Hard | Assignment | Wrong assignment code |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| factor | step1 | 16 | collapse | 36.43 | 36.43 | 50.00 | 50.10 | 0.00 | 0.00 |
| factor | step1 | 16 | independent | 33.40 | 33.40 | 51.07 | 56.25 | 76.51 | 5.66 |
| factor | step1 | 64 | collapse | 1.42 | 1.42 | 50.00 | 50.00 | 0.00 | 0.00 |
| factor | step1 | 64 | independent | 0.00 | 0.00 | 50.00 | 56.25 | 75.83 | 5.37 |
| factor | step1 | 128 | collapse | 0.00 | 0.00 | 50.00 | 50.00 | 0.00 | 0.00 |
| factor | step1 | 128 | independent | 0.00 | 0.00 | 50.00 | 56.25 | 76.27 | 5.37 |
| factor | terminal | 16 | collapse | 6.25 | 6.25 | 12.60 | 12.89 | 0.00 | 0.00 |
| factor | terminal | 16 | independent | 6.25 | 6.25 | 12.16 | 12.79 | 17.68 | 7.37 |
| factor | terminal | 64 | collapse | 6.25 | 6.25 | 9.62 | 12.79 | 0.00 | 0.00 |
| factor | terminal | 64 | independent | 6.25 | 6.25 | 9.33 | 12.65 | 17.38 | 7.47 |
| factor | terminal | 128 | collapse | 4.98 | 4.98 | 8.35 | 12.94 | 0.00 | 0.00 |
| factor | terminal | 128 | independent | 4.25 | 4.25 | 7.18 | 12.79 | 16.85 | 6.84 |
| pair | step1 | 16 | collapse | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 |
| pair | step1 | 16 | independent | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 4.69 |
| pair | step1 | 64 | collapse | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 |
| pair | step1 | 64 | independent | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 3.81 |
| pair | step1 | 128 | collapse | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.00 |
| pair | step1 | 128 | independent | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 3.91 |
| pair | terminal | 16 | collapse | 59.38 | 59.38 | 62.79 | 63.13 | 0.00 | 0.00 |
| pair | terminal | 16 | independent | 59.52 | 59.52 | 75.00 | 75.00 | 80.03 | 5.62 |
| pair | terminal | 64 | collapse | 50.05 | 50.05 | 62.50 | 62.74 | 0.00 | 0.00 |
| pair | terminal | 64 | independent | 50.00 | 50.00 | 72.46 | 75.00 | 79.98 | 6.01 |
| pair | terminal | 128 | collapse | 50.00 | 50.00 | 62.50 | 62.70 | 0.00 | 0.00 |
| pair | terminal | 128 | independent | 50.00 | 50.00 | 70.70 | 75.00 | 80.81 | 4.64 |
