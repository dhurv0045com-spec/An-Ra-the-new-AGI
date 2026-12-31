# Xavier 18 | Recovery from noisy changes

**Use the compact version for this eight-bit task. Keep the shared model for experiments that also need the Xavier 17 logic and text pathways.** On the main test the two were within 0.05 percentage points of one another. When active questions were used, the smaller approach led by 0.36 points. There is no evidence here that a 20-million-parameter backbone is necessary for this task.

## What actually ran

All six fits finished on the local NVIDIA RTX 4050 Laptop GPU under PyTorch 2.11.0+cu128. Each arm used seeds 1801, 1811 and 1823, 512 updates and batches of 32 new histories. The study used the same verified Xavier 17 pilot reference for all seeds. The shared model has 20,253,953 parameters with 92,038 trainable during this update. The standalone predictor retains 41,766 learned parameters and the same explicit inference procedure. This is a local run. The packaged Kaggle notebook also completed a separate local smoke run from scratch.

Each evaluation setting contains 768 fresh histories and 6,144 complete eight-bit answers across the rare, third-rule and alternating panels. Test labels were never passed to the new optimizer. The earlier reference had supervised training. The new component learned by maximizing the probability of three observations, integrating over possible rules. It received neither the final answers nor the true noise rate. The development cases used different seeds from the reported main evaluation.

## Exact word accuracy

| Bit noise | Three questions | Xavier 17 pilot | Joint solver | Xavier 18 shared | Features only |
|---|---|---:|---:|---:|---:|
| 0% | Fixed | 58.79% | 72.14% | 72.33% | 72.43% |
| 0% | Random | 57.52% | 72.01% | 72.04% | 72.10% |
| 0% | Active | 87.34% | 95.02% | 95.16% | 95.10% |
| 15% | Fixed | 18.38% | 39.05% | 42.14% | 42.18% |
| 15% | Random | 19.45% | 42.32% | 45.38% | 45.39% |
| 15% | Active | 25.94% | 50.13% | 52.82% | 53.18% |
| 30% | Fixed | 7.47% | 18.95% | 20.84% | 20.88% |
| 30% | Random | 8.22% | 19.84% | 22.01% | 21.82% |
| 30% | Active | 9.80% | 22.43% | 23.99% | 24.06% |

All models see the same questions within each comparison. Active selection uses a programmed posterior-disagreement rule, with no access to private replies before purchase. It is possible to score more highly by asking better questions even if the neural weights never change. Do not compare an active score to a fixed baseline to attribute a gain to training.

The primary 15% fixed result was **+23.76 percentage points** over the Xavier 17 pilot, with a paired 95% interval from +21.97 to +25.64. Of that improvement, 20.67 points came from the joint solver. The learned shared prior added 3.09 points to that solver, interval +2.37 to +3.84. The shared minus features contrast was −0.04 points, interval −0.24 to +0.15. The corresponding active contrast was −0.36 points, interval −0.60 to −0.15. Intervals use 4,096 resamples of histories with model seeds averaged first. They measure case variation, not training-seed uncertainty.

**An important control** is the solver with the bit-error likelihood fixed at 15%. It scored 41.93% at the matching test rate. The trained model's advantage of +0.21 points had an interval from −0.40 to +0.83. Beating an untuned solver does not establish superiority to a correctly specified noise model.

The shared fixed scores by seed were 41.63%, 42.72% and 42.06%. The shipped models use seed 1801, selected before inspecting outcomes. The shared checkpoint itself scored 41.63% fixed and 52.31% active. Disabling its frozen backbone at evaluation yielded 42.77% and 53.53%. The compact checkpoint scored 41.91% fixed and 52.64% active. The compact export produced identical learned scores to the full features-only implementation. Both exported models reproduced the stored per-query correctness records on 12,288 fixed and active decisions each.

## Which mechanism helped?

On the primary test, using only recent demonstrations scored 23.14%. Keeping the full posterior but deciding each bit separately scored 25.15%. The joint solver returned a complete word consistent with one possible permutation. It considered all 40,320 possible assignments and 52 possible groupings of four previous examples with the current context. Those are strong task-specific assumptions. The procedure becomes expensive very quickly with increasing width.

The first 16,384-update Xavier 17 comparison, seed 1701, was separately rescored on these same fixed cases. The text-focused, isolated and rehearsal variants scored 15.58%, 15.82% and 16.10%. This single comparison is preliminary. It is excluded from the paired headline contrast. The separate nine-run Xavier 17 campaign was still training as this report was prepared.

## Changing environments

Across eight consecutive blocks of 96 histories, the adaptive filter averaged 49.40% versus 45.40% for the reset version, 47.35% with cumulative evidence and 46.58% for the learned single-episode policy. The filter tracks 102 weights over current-context explanations and noise levels, and allows a 6% probability of change between histories. It uses the likelihood of observed replies, without hidden corruption flags, block boundaries or final answers. The 768 histories repeat across seeds and the single block order limits generalization. This test includes stable histories, so compare scores within this test only.

| Additional 15% corruption | Xavier 17 | Solver | Shared | Features only |
|---|---:|---:|---:|---:|
| Same error positions across replies | 29.04% | 45.93% | 47.36% | 47.31% |
| Whole reply flips | 40.51% | 50.76% | 51.07% | 51.17% |
| Neighboring bits flip together | 24.76% | 42.37% | 44.69% | 44.81% |

The same average bit error rate can yield very different information content. None of these stress tests resolves the poor performance at 30% independent noise.

## Checks and limits

The first live probe exposed an invalid probability when a missing or impossible old example left no supported mapping. The corrected procedure ignores absent observations and falls back to the current evidence when no old explanation has support. Tests cover this, direct enumeration, CPU/GPU probability agreement, causality, future-answer isolation, matching the BALAH data generator, and preventing gradients from reaching protected weights. All 13 tests passed. The bundled notebook was executed through its final preview in smoke mode.

Palantiri reported level 10 and a green doctor check. Calibration covered 28 Gauntlet v4 testers and 36 IVIL probes. Each trained arm passed nine applicable stage 0 tests and four stage 1 tests. Campaign stage 2 passed two applicable checks with two inapplicable. The technical adapter uses numeric predictions. No sealed or general-intelligence certification is claimed. Earlier weights were byte-for-byte unchanged in all six fits, and the shared model reproduced the earlier 239/320 logic and 119/128 text records. Freezing protected parameters establishes retention for those paths only.

The strongest next test is a new operation family with a larger input width where the solver cannot enumerate every hypothesis. Compare a learned proposal mechanism against a fixed search budget, evaluate independent streams with unannounced changes, and score abstention separately. An early development comparison of noise-aware question similarities yielded small, inconsistent gains, so the registered disagreement policy was retained.

## Research trail

The inherited world comes from [BALAH Janus](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/tree/7a9c41d6a3ca57a1d8af393c11f0e1db1561464d/experiments/janus_unified). Local work through DIA-55 motivated the explicit solver controls. [Elendril V10](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/1f771785/Experiment%20Result/V10/V10_FINAL_REPORT.md) motivated separate retention tests. [Hitchhiker Y11](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/765e6cb1/Experiment%20Result/Avendi-V8-Y11/owner-run/RESULTS.md) motivated distinguishing direct prediction from extra inference work.

The online mixture draws on the idea of a change hazard in [Adams and MacKay](https://arxiv.org/abs/0710.3742). The possibility of returning to earlier contexts was motivated by [Heald and colleagues](https://www.nature.com/articles/s41586-021-04129-3). The noisy-question controls were motivated by [Golovin, Krause and Ray](https://arxiv.org/abs/1010.3091). The implemented filter and disagreement strategy are experiment-specific and do not inherit guarantees from those papers.
