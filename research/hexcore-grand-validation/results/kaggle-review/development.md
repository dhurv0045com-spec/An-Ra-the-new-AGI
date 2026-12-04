# Kaggle follow-up development review

Reviewed `hexcore_results.zip` directly without extracting it or running training. The archive identifies implementation commit `755320b6013a61286f1b42240a4b30064131da90`. The notebook records two Tesla T4 GPUs; mechanism-fit cache keys record PyTorch `2.11.0+cu130`. Python 3.13 is indicated by emitted Kaggle package paths. The archive contains no dependency lock or environment freeze.

## Decision

**No scaling candidate clears the development promotion gates. Retention promotion is not testable: all nine R jobs were stopped before adaptation because their parent old-skill scores were far below the 85% eligibility floor.** The sealed review says `NO_NOMINATED_CANDIDATE`; the cohort lock has no winners and no required confirm/transfer jobs. These are development results, not confirmation evidence.

The follow-up contains 30 job receipts: 21 complete (3 G-qios, 18 S comparisons) and 9 `GATED_PARENT_COMPETENCE` (finetune, fixed-null, and DSR, each on seeds 7/19/41). There are no `failure_*` artifacts. The other registered campaign rows are not covered by this targeted follow-up.

## Scaling: QIOS versus RoPE

The primary is the mean renderer-conjoined (“both” renderings correct) composition L32 score over register, pointer, and prose. The table reports paired-seed means. Retrieval is the mean over those families at depths 2/16/32. Efficiency is first examples seen at which the candidate reaches the control’s final primary score, compared with the control’s own first hit of that score. The stated requirements are a 3 percentage-point mean primary gain **or** 20% fewer examples, positive on at least two seeds, while retrieval stays within 2 points and perplexity stays within 2% relative.

| Scale | QIOS primary | RoPE primary | Mean gain | Mean sample-efficiency gain | Retrieval delta | PPL ratio QIOS/RoPE | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S3 | 6.26% | 5.03% | +1.23 pp | −11.1% | +0.17 pp | 1.055 | Fail |
| S9 | 5.96% | 5.59% | +0.37 pp | −50.0% | +0.18 pp | 1.061 | Fail |
| S20 | 6.26% | 4.71% | +1.55 pp | −33.3% | +0.00 pp | 0.960 | Fail |

Primary gain is below 3 pp at every scale. No paired seed has positive sample-efficiency gain; QIOS ties the first-hit count on six of nine comparisons and is slower on three. The retrieval safeguard passes all nine comparisons. The perplexity safeguard fails at S3 seeds 7 and 19, S9 seeds 19 and 41, and S20 seed 19. Thus no scale qualifies through either primary gain or efficiency, and the mixed-objective guard also fails at each scale.

Absolute L32 conjunction is only 5.96–6.26% for QIOS and 4.71–5.59% for RoPE by scale. These scores are well below the study’s competence targets. Every learning curve has eight points, at 2,048-example increments from 2,048 through 16,384; all 18 curves fluctuate rather than rise monotonically. The 2,048-example grid is coarse for detecting a 20% gain at early first-hit thresholds. Curves reuse the same development panel. Their per-checkpoint scalar scores are archived, but the worker overwrites one `curve_predictions.jsonl` on each checkpoint; the archived point-by-point curve predictions and hashes are therefore unavailable for independent rescoring.

There is also an exact-output anomaly to investigate before interpreting scale effects: QIOS seed 7 has byte-identical full development prediction files at S3, S9, and S20; QIOS seed 41 is byte-identical at S3 and S20. The model checkpoint sizes differ by scale and perplexity also differs, so this is exact identity of answer predictions rather than all model outputs. It may reflect the answer path or artifact handling; this archive alone does not distinguish those causes.

## Retention and old/new learning

Each R arm points to the same QIOS acquired parent for a given seed. I independently rescored the nine `old_before_predictions.jsonl` files on automata composition/retrieval at L16 and L32. All nine rescored old-competence values match `acquired_metrics.json` exactly; the three seeds are 6.54%, 5.99%, and 6.52%. Each is far below the 85% entry gate. Each R receipt is correctly marked `GATED_PARENT_COMPETENCE`, with adaptation/new-task endpoints absent. Consequently there is no R evidence for forgetting reduction, retained old skill after adaptation, or new learning, and the 3 pp forgetting rule cannot be evaluated.

The separate G-qios adaptation arm did reach its registered 500-step adaptation endpoint, but it does not substitute for the matched R comparison. Its old-score changes (after minus before) are −0.73 pp, +1.45 pp, and −0.98 pp for seeds 7/19/41. Mean new_a/new_b accuracy across depths is 6.05%/6.32%, 5.66%/7.16%, and 6.25%/5.27%, respectively. These new-task scores do not approach the 90% target. They are single-arm development outcomes, not an estimate of DSR’s forgetting benefit.

## Mechanism follow-up

The separate mechanism sweep has 12 fresh fits (2 architectures × 2 alignment settings × 3 seeds), each with 512 paired observations after 64 updates. I recomputed renderer conjunction, raw/guided/sham accuracy, certificate coverage, and the architecture-by-alignment interaction from the saved observations; the recomputed summaries match the saved summaries, with no duplicate observation keys.

The per-seed interaction is +0.78 pp, −0.39 pp, and +0.39 pp (mean +0.26 pp; positive in 2/3 seeds). The QIOS alignment main effect is only +0.13 pp. These effects are too small and inconsistent to support an alignment claim on three seeds. Mean renderer conjunction is about 6.8% raw accuracy; the verifier raises mean guided accuracy to 15.6% versus 5.7% for the sham. Certificates cover 45.7% of cases and were correct on the certified subset in this panel, while candidate recall is 26.4%. Treat this as a limited public-table verifier result: it uses only 32 worlds/four cases, and the implementation falls back to the model’s top answer when none of four candidates passes. Its component ablations are frozen interventions, not retrained ablations. Disabling state transport changed none of 6,144 QIOS top-answer decisions and changed no renderer-conjunction score in any of the six QIOS runs. These results do not establish robust learned transport dependence.

## Integrity, biases, and next steps

- All 255 packaged source objects match both their manifest SHA-256 and Git blob identities. The 21 archived development prediction files were independently rescored: endpoint accuracies and paired-renderer conjunctions match saved metrics exactly, prediction hashes match, and no duplicate or unpaired renderer rows were found. The nine retention gate prediction files also rescore to their saved values. Independent scaling gates match `promotion.json`.
- The comparison is limited to QIOS versus RoPE at the three scales. Seeds 7/19/41 are development seeds, including the initial screening seed; no independent fresh-seed confirmation cohort ran. There are no confidence intervals or confirm/transfer results. Repeated use of the same dev set for eight curve checks makes these curves useful for screening, not a final claim.
- Before another promotion attempt, diagnose the identical cross-scale QIOS predictions and preserve/hash per-checkpoint curve predictions. If retention is the goal, first produce a parent that passes the 85% old-skill gate; then run matched R and control jobs so forgetting and both new skills can be compared. Any proposed scaling candidate still needs a fresh locked cohort and the stated LM/retrieval safeguards.

## Supporting files

- [promotion_audit.json](promotion_audit.json): archive checks, independent rescoring, gate recomputation, receipt statuses, and retention precondition evidence.
- [scaling.csv](scaling.csv): paired scale/seed metrics and first-hit efficiency calculations.
- [learning_curves.csv](learning_curves.csv) and [learning_curve_summary.json](learning_curve_summary.json): saved curve points and cadence/volatility summary.
- [receipts.csv](receipts.csv) and [retention.csv](retention.csv): job completion/gating ledger.
- [retention_rescore.json](retention_rescore.json): independent rescore of all old-before retention gate panels.
- [mechanism_runs.csv](mechanism_runs.csv), [mechanism_interactions.csv](mechanism_interactions.csv), and [mechanism_summary.json](mechanism_summary.json): independent mechanism follow-up review.
