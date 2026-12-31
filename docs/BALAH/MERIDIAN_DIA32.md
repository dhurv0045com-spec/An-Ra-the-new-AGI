# Meridian | DIA-31 and DIA-32 GPU results

**All 54 planned fits completed.** The later `MERIDIAN_RESUME.zip`
contains the extended DIA-32 run. It supersedes the earlier
`MERIDIAN_SUMMARY.zip` for these questions. The older file covers a
different 42-job plan and records only two completed fits. Do not
combine their counts.

[DIA-03 to DIA-32 coverage](MERIDIAN_COVERAGE.md) | [Plan](DIA31_32_PLAN.md) | [Run guide](DIA32.md) | [Verified metrics](../../Experiment%20Result/BALAH/MERIDIAN_DIA32.json) | [Archive audit](../../tools/audit_meridian.py)

## Janus United | DIA-32

Training with 15% random bit errors in the three purchased demonstrations
improved exact eight-bit answers across all three seeds at 30% test
corruption. Both model sizes passed the registered criterion. The table
pools rare, third-rule and alternating histories, with 9,216 scored
words per cell. The same test examples are paired within each seed.
Here the learner received three fixed demonstrations.

| Parameters | Training | Clean test | 15% errors | 30% errors |
|---|---|---:|---:|---:|
| 20,061,979 | Clean | 53.18% | 3.32% | 1.39% |
| 20,061,979 | 15% errors | 54.97% | 18.20% | 8.16% |
| 1,731 | Clean | 50.25% | 4.81% | 2.24% |
| 1,731 | 15% errors | 51.77% | 17.56% | 7.57% |

At 30% test noise the large model gained 167, 190 and 267 correct
words out of 3,072 per seed. Combined it rose from 128 to 752.
The small model gained 153, 147 and 192, rising from 206 to 698.
Clean accuracy also rose by 1.79 and 1.52 percentage points respectively.
The larger model's advantage after noise training was just 54 words
at 30% test noise. Robustness remains weak in absolute terms.

### Separate active acquisition test

A different experiment let the trained model select three demonstrations.
The 20M model recovered **7,438/9,216 (80.71%)** and the 1,731-parameter
model recovered 7,252 (78.69%). The larger model gained 58, 55 and 73
correct words across the three seeds. Its random-purchase control
recovered 4,908 (53.26%). Hiding negative feedback recovered 7,446,
eight more than keeping it. Always refining tied the full policy.
The active and fixed demonstrations use different evaluation protocols
and seeds. Their absolute scores do not estimate the effect of noise.

## Missing observations | DIA-31

213 rounds had full replay receipts, covering 53 complete four-rate
blocks and one additional 10% round. Round index 213 started but stopped
after replaying 24 of 64 study lifetimes. It is excluded. The registered
primary round at 30% missing observations passed. After a change, Renew
beat Compact by 1.37 percentage points (paired 95% interval 0.93 to
1.84) and Reset by 0.90 points (0.56 to 1.26).

| Missing observations | Verified rounds | Mean gain over Compact | Mean gain over Reset | Positive lower bound vs Reset |
|---|---:|---:|---:|---:|
| 10% | 54 | +1.845 pp | +0.862 pp | 54/54 |
| 30% | 53 | +1.371 pp | +0.463 pp | 31/53 |
| 50% | 53 | +0.731 pp | +0.026 pp | 3/53 |
| 70% | 53 | +0.149 pp | +0.020 pp | 5/53 |

The later rounds show why a single primary pass needs context. The
advantage over resetting nearly disappeared as feedback grew scarce.

## Other comparisons

- Meridian's interleaved curriculum improved drift by 62.76 points
  and long histories by 16.47 against blocked training. It lost
  12.04 points on elastic schedules and 14.06 on unseen lengths.
  Each of those directions held for all three seeds.
- Janus 2 completed all 12 fits. Echo was absent from this notebook
  session. A separate comparison with `ECHO_RESUME.zip` recovered
  50 of 60 intended model pairs. At width 96, Janus 2 reduced the
  mean six-panel Brier error versus Echo by 0.001905 on stationary
  training and 0.003744 on changing training. It beat the recurrent
  control on only two of three seeds per course. Echo width 192
  lacked seed 751 for both courses. Treat these as post hoc results.
- The archive records 362 symbolic outputs and eight late-study
  replay groups through DIA-30. It contains no DIA-33 through DIA-41
  runs. Those have separate local evidence.

## Integrity, limits and recovery

The five worker exit codes were zero. Wall time before final export
was 602.26 minutes. The 54 Tesla T4 job records matched their planned
configurations and 589,824 total optimizer steps. Every result recorded
a successful cold reload. All 54 Stage 0 and Stage 1 scorecards had
zero failures and adapter errors. The I02 serial/batch check passed,
including the large GPU models. All 42 applicable pre-training checks
were present. Janus 2 skips this extra check by design.

The five paired Stage 2 reports each had two passes and two inapplicable
tests. The three broad family reports each had four inapplicable tests.
The archive marks scientific completion false. These are results from
the specified simulator and training seeds. Sealed confirmation remains open.

The local audit verified 25,068 ZIP entries, 54 distinct checkpoint
hashes and 14,484 DIA-31 lifetime records against the saved digests.
It checked the archive without executing its code or loading pickle
objects. Cold reload and GPU parity are recorded results from Kaggle.
The local audit did not retrain the models or run GPU inference.

Keep the original ZIP. It contains final evaluation checkpoints in
each job's `handoff.zip`. The runner deletes `resume.pt` after a
completed fit, so there is no optimizer state for continuing those
fits step for step. No planned GPU job needs to be repeated. A further
session could rerun the unverified sweep round or complete Echo
separately. No new session was launched.

To reproduce from the BALAH repository with the two archives in Downloads,
run the following read-only command. Omit `--echo` for Meridian alone.

```powershell
python -m tools.audit_meridian ../../MERIDIAN_RESUME.zip --echo ../../ECHO_RESUME.zip --deep
```
