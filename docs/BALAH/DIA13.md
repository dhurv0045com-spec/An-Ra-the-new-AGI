# DIA-13 | Rejected guesses carry information

**Decision — replicate.** On two new rare-return blocks, using all paid replies
improved first guesses over conditioning only on hits by 41 and 42 answers out
of 512. The improvement survived the [registered criteria](DIA13_PLAN.md).
This is a public symbolic screen. No sealed confirmation or neural transfer.

| Block | DIA-12 | Hits only | All replies | All minus hits, paired 95% interval in percentage points |
|---|---:|---:|---:|---:|
| Rare | 85 | 122 | 163 | +4.10 to +12.30 |
| Rare repeat | 81 | 113 | 155 | +4.49 to +12.11 |
| Recurring | 348 | 365 | 386 | 0.00 to +8.40 |
| Stable | 512 | 512 | 512 | 0.00 to 0.00 |
| Independent | 10 | 12 | 9 | −2.15 to +1.17 |

Each row covers 64 histories with eight queries each. Intervals resample
histories. Each history has one shared transcript of 21 binary replies costing
144 submitted symbols. The [learner](../../experiments/dia13.py) enumerates
position mappings consistent with each prior group and removes mappings
contradicted by paid replies. It assumes one returning rule across purchases.
With independent rules it fell back to DIA-12 in eight of 64 histories.

On the combined rare blocks the three arms scored 166, 235 and 318 out of
1,024. Only the 83-answer difference between the last two isolates misses.
In an exploratory split, the 46 histories without a hit scored 19, 19 and 32
out of 368. With a hit the 82 histories scored 147, 216 and 286 out of 656.
Even the best arm missed 706 rare queries.

All arms restored identical prior predictions after clearing temporary
evidence. On the inactive mapping they scored 203, 213 and 106 out of 512
on rare, repeat and recurring respectively. This checks reset integrity.
It says nothing about retaining new skills after further training.

## Cost and verification

Shared acquisition took 9.81 CPU seconds. Prediction and inference took
3.53, 10.00 and 8.84 CPU seconds respectively over all 320 histories.
Costs exclude validation and reporting. Stage 0 passed four checks and
Stage 2 passed two, with eight unavailable across both. No GPU Stage 1.
The Stage 2 case outcome covers the first query per history. The table uses
all eight. [Curated metrics](../../Experiment%20Result/BALAH/DIA13.json)
include the full contrasts, fallback counts and timing.

The study used local b25d18bc1268a69446897d47ba769258dd03d07a, published
as 3fa50eb042b9b9b6acb4950ebe563c4caacf1fe9 with the same Git tree
87aa9a37068c2d9b4f12f3e3f3c42c2da04c45f5. A new checkout must use a fresh
output folder because the plan binds the local commit ID. From that checkout,
after platform checks, run these commands in separate CPU processes.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m experiments.dia13_campaign ../DIA13-repeat
python -m experiments.dia13_campaign ../DIA13-repeat --replay
~~~

Next, replicate on fresh histories with a compute-matched rival. Then change
the rule between purchases to measure how quickly old misses become harmful.
