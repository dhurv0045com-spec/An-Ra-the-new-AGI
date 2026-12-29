# Milestone IV | DIA-41 | Can AnRq tell when a source changes?

**A targeted check found 360 of 432 incorrect late replies. A random
check found 146.** Detecting errors was much easier than using that
information to choose better rules on the next interview. The registered
source-specific policy fell short of the frozen DIA-40 ranker in both
cohorts. Keep the new policies experimental.

[Main plan](DIA41_PLAN.md) | [Audit costs](DIA41_SENSITIVITY_PLAN.md) | [Targeted check](DIA41_TARGET_PLAN.md) | [Exploratory cost screen](DIA41_COST_PLAN.md) | [Results](../../Experiment%20Result/BALAH/DIA41.json)

## The experiment

Two fresh cohorts each contain 18 streams of 24 different Boolean
functions. Each stream includes 12 interviews with each of two
sources, randomly ordered within rounds. One source answers reliably.
The other gives exactly one wrong reply among observations 33 through
35, with a 50% chance of also corrupting one earlier observation. The
sources silently exchange roles after round five, six or seven.
Each stream starts with empty memory. The 936
functions, including 72 smoke cases, are distinct from one another
and from DIA-35 through DIA-40.

A policy selects Guard or the frozen DIA-40 ranker **before** the
current interview. Both work from the same 36 answers, four adaptive
questions and five searches. After the rule is committed, the judge
checks one of replies 33 to 35 and returns a single disagreement bit.
The current decision cannot be revised. Every matched arm receives
that feedback. Fixed policies can omit it outside this comparison.

Recent uses the ranker if either of the last two checks on this
source uncovered an error. Otherwise it uses Guard. Pooled ignores
source identity. Lifetime remembers any previous error by this source
until the end of the stream. We supplied these memory rules. No new
weights were fitted. The privileged reference knows which source is
noisy. It does not know which program is correct.

## Exact recovery on new functions

A rule must match all 256 outputs. Study and repeat use a reliable
36th reply. The last column integrates both possible final replies
assuming independent 25% error. Fractional values are expectations.
The 72 smoke cases are excluded.

| Selector | Study / 432 | Repeat / 432 | Total / 864 | Final error stress / 864 |
|---|---:|---:|---:|---:|
| Guard | 305 | 289 | 594 | 529 |
| Frozen Learned | 310 | 306 | 616 | 599.75 |
| Pooled | 305 | 290 | 595 | 542.25 |
| Lifetime | 305 | 298 | 603 | 563.50 |
| Recent, one random check | 308 | 298 | 606 | 558.50 |
| Recent, three checks | 315 | 308 | 623 | 588.75 |
| Privileged reference | 317 | 311 | 628 | 599.00 |

The registered test resamples complete streams, with six streams
per size and 10,000 paired draws. Each entry below is a change in
percentage points with its 95% interval.

| Recent compared with | Study | Repeat |
|---|---:|---:|
| Guard | +0.69 [0.23, 1.16] | +2.08 [0.93, 3.47] |
| Learned | −0.46 [−2.55, 1.39] | −1.85 [−4.17, 0.69] |
| Pooled | +0.69 [−0.23, 1.62] | +1.85 [0.93, 3.01] |
| Lifetime, secondary | +0.69 [0.00, 1.39] | 0.00 [−0.93, 0.93] |

All registered losses on the 96 reserved inputs stayed within the
two-point limit. The exact-recovery criterion failed. Relative to
Learned, Recent fixed 16 wrong rules and discarded 26 correct ones.
Knowing the source name alone was insufficient when audits missed
most errors.

The largest routing problem came just after the hidden change.
Recent matched the privileged choice in 309/426 interviews before
the swap, 57/144 in the first two rounds after it and 234/294 later.
These are agreements with a heuristic reference. Neither reference
choice guarantees correct recovery. Across all streams, 27 of 121
selector changes moved away from that reference.

## Which answer should be checked?

The follow-up was specified after study and before inspecting repeat.
After making the current decision, compare the last three source
replies with both predicted rules. Give two votes for a disagreement
with Learned and one for Guard. Check the highest score with the
random baseline as the starting position for cyclic ties.

With one check per interview, this caught 182/216 late errors in
study and 178/216 in repeat. Random checking caught 78 and 68.
Targeting improved the number of exact rules from 606 to 620,
repairing 17 and damaging three. Relative to Learned, the gains were
only 0.69 points [−0.46, 2.08] and 0.23 points [−1.39, 2.08].
Neither interval excludes zero. Targeting failed the promotion rule.

To separate luck from the number of checks, we integrated every
random audit choice. If the last two encounters included k noisy
ones and each audit checks b different replies, the chance of using
Learned is one minus (1 − b/3) raised to k. Only the offline judge
uses the hidden error count. For zero, one, two and three checks per
world the expected totals are 594, 608.33, 618 and 623. These are
alternative analyses of the same observations.

## Can external checks be avoided?

This cost screen was designed **after seeing both cohorts**. All
policies select the same candidate input as Targeted. A warning
affects future interviews only. Any warns on either disagreement.
Both needs two. Selective checks every conflict. Triage checks a
single disagreement and warns without checking when both conflict.

| Feedback | Paid checks | Correctly flagged bad replies | Wrong flags | Exact / 864 | Stress / 864 |
|---|---:|---:|---:|---:|---:|
| Targeted | 864 | 360 | 0 | 620 | 584.67 |
| Any | 0 | 345 | 90 | 621 | 587.13 |
| Both | 0 | 282 | 24 | 617 | 575.38 |
| Selective | 435 | 345 | 0 | 621 | 584.86 |
| Triage | 129 | 345 | 24 | 620 | 585.73 |

Any and Triage met the exploratory cost screen in both cohorts.
Any's advantages over Learned were 0.93 points [−0.23, 2.08] and
0.23 points [−0.93, 1.62]. Forty-five of its 90 false warnings
occurred on clean prefixes. When the final verifier made errors,
Learned beat all these policies. Do not treat a disagreement as a
verified correction. For the stress test, a bad final reply can
alter today's check and the next two choices on that source. The
analysis propagates those probabilities and was tested against
exhaustive enumeration of short histories.

## Verification

Palantiri preflight, direct ARCH05, Stage 0, serial parity, restart
and G01/G02 passed. G03 and G04 lacked neural training measurements
and sealed cases. The full cohorts used 31,104 public answers and
864 delayed checks per matched policy. The trial loops consumed
235.89 process seconds combined. Sharing searches across policies
required 5,184 fits including both final outcomes. Replays matched
all histories and summaries apart from timing.

The [audit](../../tools/audit_dia41.py) independently reconstructed
the schedule and every memory decision from earlier replies. It used
the existing Guard search and a separate scalar implementation of
ranking and scoring. It checked all 4,320 matched selector choices
and 3,456 program selections across the full cohorts. This is a narrow
test of symbolic decision-making. No neural checkpoint changed.

Palantiri should expose whole-stream resampling and delayed feedback
costs. GAUNTLET's exposure check sees matched counts. Its sampled
answer score does not by itself test chronology or exact recovery.

## Run a source-aware interview

Use a separate directory outside Git for each stream and mode, one
writer per directory. Provide 24 or 32 input-answer pairs and an
ordered list of permitted unseen inputs. Keep the case ID and source
stable when resuming. The default is a random check. For a targeted
one, run the following example from the repository root.

```powershell
../.venv/Scripts/python.exe -m tools.trust_dia41 ../trust41 case01 predict sourceA examples.json --pool pool.json --mode targeted
```

If `requires_audit` is true, obtain the trusted binary answer for
`audit_input`. For example, if the trusted answer is 1, submit it with

```powershell
../.venv/Scripts/python.exe -m tools.trust_dia41 ../trust41 case01 audit 1
```

A repeated submission does not duplicate the observation. Conflicting
answers are rejected. Modes `any`, `both`, `selective` and `triage`
can finish without a trusted check. Their `unverified_warning`
field is never recorded as a confirmed audit result. The existing
single-interview default is unchanged.

## Reproduce

Use a new folder for each of smoke, study and repeat. The first
two commands require the same experiment source for exact replay.
The recorded full-cohort commit is 9464551f. Subsequent additions
are analysis tools, tests, CLI integration and documentation.

```powershell
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh41 --trust --cohort study
../.venv-cuda/Scripts/python.exe -m experiments.dia33_campaign ../fresh41 --trust --cohort study --replay
../.venv-cuda/Scripts/python.exe -m tools.audit_dia41 ../fresh41
../.venv/Scripts/python.exe -m tools.sensitivity_dia41 ../fresh41
../.venv/Scripts/python.exe -m tools.target_dia41 ../fresh41
../.venv/Scripts/python.exe -m tools.cost_dia41 ../fresh41
```

**Next for DIA-42.** Freeze Any and Triage and test them on fresh
worlds with intermittent source failures, unequal source frequencies,
and a stable-source control. Vary verifier reliability independently.
Measure false accusations and additional correct rules per trusted
check. A fixed ranker remains the strongest baseline under stress.
