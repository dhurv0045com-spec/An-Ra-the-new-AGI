# Hexcore Magneto I–III | Full Kaggle results

**Decision** Keep the compact overwrite learner as the baseline. Diagnose execution and purchase behavior before funding a larger model. Run the sparse memory comparison again only after identifying the source of its long-sequence errors.

[144 configurations](Hexcore_arms.csv) · [121 matched comparisons](Hexcore_comparisons.csv) · [18 flagged pairs](Hexcore_flags.csv) · [Scale and domain analysis](scale.csv) · [Verification](verification.json)

The two Tesla T4 workers completed 432 jobs, including 420 fits of 1,024 updates and 12 fixed evaluations. All three seeds (7, 19, 41) finished. The 430,080 updates are recorded optimizer steps. The earlier four-hour failure belongs to a different source revision. These results come from the repaired [60e1e673 campaign](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/tree/60e1e673fa09b3fa4e7608d65de3dcfdfc23193f).

## Where scaling failed

Equal-weight seed means from the joint arms. Correct binding means the saved binding prediction equals the target. Both correct requires the original and edited answer to be right. A price flip means the decision changes between the cheap and expensive probes.

| Model | Accuracy | Accuracy given correct binding | Both correct | Purchase rate | Price flip |
|---|---:|---:|---:|---:|---:|
| Compact | 68.36% | 68.36% | 60.22% | 15.39% | 26.87% |
| S20 | 53.91% | 53.87% | 43.92% | 7.64% | 24.98% |
| S50 | 32.14% | 32.04% | 17.71% | 1.82% | 7.38% |

The S50 learner retrieved 4,490 of 4,608 bindings correctly. Even if every binding error were repaired and each repair converted a wrong answer to a correct one, the direct gain on those rows could reach only 2.56 percentage points. The observed compact-to-S50 gap is 36.22 points. This bound applies to changing those rows alone. Retraining could affect other rows. S50 bought zero observations and never changed decisions under price edits on seeds 7 and 19. Inspect the operator decoder and purchase policy separately. Conditioning on observed correctness alone cannot establish causality.

Joint S20 versus fixed S20 changed by +3.26, +12.24 and −50.07 points. The mean of −11.52 points is dominated by seed 41. Check the two trajectories at the domain switches before claiming a general fixed-capacity advantage. Removing whitening hurt S20 by 4.95 points and helped S50 by 5.75. Noise and condition change together in the original panel.

## Findings by experiment

Each difference below is the candidate minus the named control, averaged over matched seeds. Differences are percentage points except for E06 utility. These are exploratory comparisons across different tasks. Treat ties at displayed precision cautiously.

| Block | Result | Decision |
|---|---|---|
| Mcore | Joint beat additive by 13.22 points, with gains of 13.54, 12.50 and 13.61. Removing replay cost 7.29. Retrained scramble beat joint by 0.87. | Keep overwrite and replay. Test unseen remappings to rule out relearning a fixed scramble. |
| Mscale, Mwide | S50 joint trailed fixed by 2.58 points. Correct bindings often preceded wrong answers. | Prioritize the scale experiment below. |
| Mtransfer | Active beat trace by 35.81 and zero anchor by 11.15 but trailed random anchors by 0.56. | Evidence favors access to anchors. Match count and cost before attributing value to active selection. |
| Mstack | Typed beat recurrent by 65.5 and no-delete by 38.8. Terminal training tied typed. | Retain deletion. Stress generalization beyond the event grammar. |
| Mlift | Learned beat no-label by 53.7 and ridge by only 0.9. | Match supervision and readout calibration. |
| Mgrow | Growth with replay lost to random growth by 8.66 across three consistent losses. | Keep random growth as the required baseline. |
| Malloc | Pareto beat fixed by 13.8, tied uniform and lost to doubling by 2.0. | Compare actual rebuild cost at matched capacity. |
| Mthink | Adaptive tied direct and spent zero on all three seeds. | Test whether any controlled instances actually reward extra computation. |
| Mpolicy | Pooled beat myopic by 4.68 and trailed neural by 1.70 and oracle by 11.40. | Compare net utility and regret against neural. The oracle sees privileged information. |
| My8 | Tombstone tied recency and beat disabled erase by 38.9. | Construct conflicts where recency and explicit deletion disagree. |
| Mx7 | CDCE trailed parent and sham by 1.30 each. | Hold the donor pending evidence on harder matched prompts. |
| acquire | Tied executor beat RoPE by 82.3 and shuffled witness by 84.0. | Test new symbol systems for shortcut reliance. |
| E01 | Prefix beat terminal-only by 19.8 and trailed bijective by 1.4. | Isolate prefix information from encoding. |
| E02 | Lift beat BPTT by 23.3 and tied shuffled catalyst. | Challenge catalyst specificity. |
| E03, E03-reverse | Transfer versus scratch changed from +0.8 forward to −24.5 reverse. | Report both curriculum orders and prior training cost. |
| E04 | Combined method beat joint CE/value by 30.3 but trailed pre-projection by 0.3. | Separate replay effects from projection order. |
| E05 | Sparse delta lost to attention by 37.96 across all seeds. | Inspect exact sequence success alongside marginal per-step errors at 64 and 128. |
| E06, E06-large | Factored decisions gained about 0.050 and 0.018 utility over MLP. Gains versus myopic were about 0.005 and −0.001. | Test two-hop cases where myopia has measurable cost. |
| X6, G7 | X6 trailed parent by 2.8. G7 beat language by 1.0 on average despite a flagged seed. | Hold promotion until replication. |

## Next controlled experiment

1. **Locate the failure after binding.** On the three original joint models per scale, replay the same worlds with the true binding supplied, then with true operator transitions, then with both. Cross these four settings with learned, forced and disabled observation. This gives 108 evaluation settings across nine checkpoints. Use the original weights if available. Otherwise refit just those nine jobs. Keep edited targets hidden from the model. Report binding, terminal accuracy, both-correct rate, purchase decisions and utility by seed, domain and length.
2. **Separate scale from optimization.** Compare S20 and S50 at the original and one-third learning rate with fixed and staged capacity. Run three fresh paired seeds for 24 fits at 1,024 updates each. Log gradient norms, operator accuracy, gain predictions and purchase rates before and after each domain switch. Vary shear and noise independently at evaluation. Predeclare an exploratory advance rule of at least two points better both-correct performance in every seed with no utility loss against the original matched recipe.
3. **Test the two most consequential controls.** Compare active and random anchors at identical observation budgets. Compare learned and random growth with identical activation counts and replay examples. Keep the cheaper baseline if the gain fails to repeat. Separately review E05 length-specific errors before another broad sweep.

These are proposed follow-ups. Only the saved-case diagnostic above has run. No new GPU training was launched.

## Verification and limits

The [replay script](../../tools/report_hexcore.py) checked 3,006 member hashes against the embedded manifest, scanned 416,496 rows, recomputed all 432 registered primary scores and matched all 121 seed-averaged contrasts. Run from the repository root with Python 3.11 or later using `python tools/report_hexcore.py GREEN_FULL.zip output`. The CSV deltas use native units. The script checks saved predictions against recorded targets. It does not regenerate every target or run model inference. Preserve the external jobs directory for all 432 final weight files.

Gauntlet recorded zero adapter errors. Across 351 live pairs Stage 2 recorded 630 passes, 18 G02 failures and 756 inapplicable verdicts. These flags are per-pair checks. The runner evaluates each pair separately, so its Holm adjustment does not control the error rate across the entire study. Three seeds give limited replication. Paired edits and repeated views share worlds. Generic C01–C07 cognition and sealed confirmation remain unmeasured. No result establishes an unrestricted theorem or a general capability.
