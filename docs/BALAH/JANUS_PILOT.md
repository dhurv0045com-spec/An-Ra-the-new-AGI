# Janus · What a correction teaches

**Decision on 26 December 2026 · exploratory, no promotion.** A small learner can reuse a pattern of corrections across contexts with different numbers of sensors. When the pattern changes, experience can make it worse. Hold onto the former explanation until new evidence distinguishes a mistaken label from a changed rule.

[Protocol and teaching console](JANUS.md) · [Research lineage](JANUS_LINEAGE.md) · [Pilot metrics](../../Experiment%20Result/BALAH/JANUS_PILOT.json) · [Follow-up metrics](../../Experiment%20Result/BALAH/JANUS_JOINT.json) · [CPU notebook](../../notebooks/BALAH_JANUS.ipynb)

## 1. Matched educational histories

Four seeds (81–84) each followed four different histories. A learner saw 1,920 labeled observations across 24 six-sensor contexts. The histories use identical inputs and the same collection of rules. They differ in how rules change within each context. In disposable copies, a new ten-sensor comparison was taught using 48 examples. The learner then received a single contradiction. Scoring used 64 separate inputs per probe, with two draws per seed and target. Accuracy ties count as half. These are four independent seed groups, not thousands of independent trials.

**One correction after 24 changes, with history and target matched**

| What changed | Janus | Fixed signature prior | Flat restart | Brier gain ± seed SE vs fixed |
|---|---:|---:|---:|---:|
| Reversed the order | 100.0% | 97.6% | 61.3% | +0.107 ± 0.003 |
| Kept the left sensor | 79.7% | 37.3% | 52.5% | +0.170 ± 0.012 |
| Kept the right sensor | 81.6% | 37.8% | 55.7% | +0.183 ± 0.017 |
| Replaced both sensors | 60.7% | 53.5% | 62.9% | +0.027 ± 0.007 |

The fixed control has the same history and candidate rules but ignores transition counts. At birth all matched Brier gains were zero. After six changes they were +0.094, +0.130, +0.124 and +0.023 respectively. The flat control surpassed Janus on replacement of both sensors. The exact scores for all 60 cells, including mismatched histories, are in the first metrics file. Its fields array maps to each row in order.

**The failure is measurable.** After a reversal history, Janus scored 30.9% on left-preserving changes and 35.5% on right-preserving changes. With the very same support and first feedback it scored 100% on a true reversal and 0% on a spurious contradiction. That pair is provably undecidable from one label under equal odds. The history supplies a preference, not information about which event just occurred.

All 16 learners identified 24 transitions and retained 100% on the first six final comparisons. This is expected with separate context storage below its cap. Largest serialized parent was 3,174 bytes. The job timers sum to 14.99 seconds excluding boot, checkpoint writes and orchestration. Per-stage history includes state digests for final parents and edit counts over time.

**First repair.** Spending one follow-up on a challenge and rolling back when the old answer agrees recovered every planted mistake. A random check also reached 100%. Thus this pilot does not establish an advantage for selecting the challenge. Hard rollback cost accuracy on real changes. This motivated the next experiment.

## 2. A second explanation instead of immediate rollback

The [follow-up](../../experiments/janus_joint.py) reopens each final parent, checks its identity and digest, and samples new worlds using a different random stream. All arms receive the same setup, first contradiction, candidate pool and budget of three additional labels. The next three answers are reliable. The learner receives no change-type field.

The joint arm initially places 20% mass on the old belief and 80% on the changed belief when a contradiction eliminates all previous candidates. It asks questions with maximal predictive entropy under this mixture, then eliminates inconsistent candidates. The 20% is a design choice, not a fitted estimate. Repeat at 50%, randomize the question order, and remove the learned prior in separate controls. A provisional fork never updates the parent.

**After three follow-ups, averaged equally across all four educational histories**

| Actual event | Immediate update + entropy | Hard rollback | Joint 20% | Joint random | Joint 50% | Joint flat |
|---|---:|---:|---:|---:|---:|---:|
| Mistaken label | 62.82% | 100% | 100% | 94.58% | 100% | 100% |
| Reversal | 97.46% | 82.71% | 90.82% | 93.21% | 82.86% | 71.78% |
| Kept left | 77.66% | 67.36% | 77.64% | 69.09% | 77.93% | 73.34% |
| Kept right | 81.25% | 73.39% | 78.44% | 71.09% | 79.83% | 72.07% |
| Replaced both | 66.06% | 56.64% | 67.24% | 57.96% | 60.89% | 69.14% |

Joint 20% improves mistake recovery by 37.18 points over immediate updating, while losing 6.64 points on reversals. Flat has the best result on replacing both sensors. Random questions beat entropy on reversal in this sample. The two studies use different probe draws. Compare arms within each study. Follow-up Brier scores and seed-level standard errors are reported independently. Its job timers sum to 4.51 seconds excluding setup and I/O.

## What to test next

Estimate teacher reliability from prior feedback instead of assigning 20%. Vary the frequency of corruptions independently of change type, allow repeated mistakes, and charge for each question. Test whether an adaptive policy beats both static mixtures at equal interaction and search budgets. The current experiment has hand-specified comparison rules, addressed contexts, engineered question selection and a teacher-selected first contradiction. It supplies no evidence of open-ended rule invention or autonomous goal formation.

## Reproduction and evidence status

Run the [pilot command](JANUS.md) and then `python -m experiments.janus_joint ../janus-pilot` from the same checkout and Python environment. Run both test files with `python -m pytest -q tests/test_janus.py tests/test_janus_joint.py`. The notebook runs both studies with 32 fresh seeds, outputs janus.zip and joint.zip, and needs the preserved output directory for restart. The parent pilot and follow-up completed locally. Both summaries were recomputed from their respective per-history outputs. The source-pinned notebook passed format, code compilation and embedded file checks locally. Colab execution, the larger screen and independent confirmation are pending.

CPU preflight passed Gauntlet selfcheck, v4 and IVIL calibrations, the Level 9 doctor and all three shields. The Stage 0 fixture initially lacked parent IDs. The corrected fixture uses paired swaps and requires all four dataset verdicts to pass, so an empty all-inapplicable report is rejected. Six neural checks were inapplicable. The local tests cover malformed inputs, split contamination, frozen state, evaluation mutation, custody, exact continuation, mixture mass and paired-question parity.
