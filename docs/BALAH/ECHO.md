# Janus Echo · Can a learner tell a changing rule from an unreliable teacher?

**26 December 2026 · exploratory screen** | [Pilot measurements](../../Experiment%20Result/BALAH/ECHO_PILOT.json) · [Implementation](../../experiments/echo/) · [Previous correction experiment](JANUS_PILOT.md)

## Why this experiment

The first Janus pilot used an explicit 20% probability for a misleading teacher. Echo asks whether experience can replace that choice. A system sees a stream of binary reports about successive objects. A contradiction could be an observation error or a real change. We train only on predicting the next public report. The underlying state and both rates stay with the simulator and judge.

Elendril's Briareus V4 separated evidence handling from the ability to answer new queries. Hitchhiker Y11 showed that a supplied iteration loop can dominate a reasoning result. Xavier 13 showed the effect of an engineered execution layer around frozen weights. [Earlier audit](JANUS_LINEAGE.md). Echo therefore measures a conventional recurrent learner, engineered memory and a fully specified mathematical filter separately. The analytical experiment runs beside the persistent Janus console. Neither system has been integrated with a conversational model.

## Run one combined Kaggle campaign

1. Import [BALAH_ECHO_T4X2.ipynb](../../notebooks/BALAH_ECHO_T4X2.ipynb) into Kaggle. Select **GPU T4 ×2**, enable **Internet** for the pinned public source and choose **Save Version → Save & Run All**. No dataset or secret is needed for the first run.
2. The notebook checks the pinned commit, both GPUs, Palantiri doctor and shields, Gauntlet selfcheck, v4 and IVIL calibrations, and the Echo tests. Each worker independently checks Stage 0 before fitting. A failure is logged separately from performance. The notebook expects Python 3.11+, PyTorch with CUDA, NumPy and pytest.
3. The two workers have a 325-minute training budget after preflight, plus 20 minutes reserved for export. This is a budget, not a measured T4 duration. Each worker prints projected training time at 512-update intervals. The 36 fits per lane need roughly 44 ms per update or faster for a single session, before per-fit overhead. Smaller widths come first. No filler work is scheduled.
4. Return **Echo/ECHO_SUMMARY.zip** from the output. Keep **Echo/ECHO_RESUME.zip**. The summary contains per-arm curves, test metrics, preflight and live scorecards, Stage 2 comparison, failure receipts and pending jobs. Resume contains full in-progress checkpoints and completed handoff bundles. Each **result.json** records the model fingerprint and replay result.
5. If partial, attach one matching resume archive as input in the next session and run the same notebook. It accepts either the ZIP or its expanded directory. Restore only your own outputs. Keep the same source, accelerator type and PyTorch version. Completed results are skipped, and unfinished jobs load model, AdamW, RNG and step cursor. An interrupted open interval may repeat. After an abrupt kernel termination before export, recovery depends on what Kaggle persisted.

Pinned source is `4252b88dc2a41e433dbf66dbf22ee3d3e4644fb7`. The notebook passed Palantiri byte and parsed-content checks, nbformat validation, cell compilation and a dry run of the launch sequence with the two devices and external calls simulated. Dual-T4 performance is unmeasured.

## Two worlds with identical one-step disagreement

Let X be a hidden sign that reverses independently with probability h at each step. The public sign Y is X multiplied by independent noise, negative with probability e. At each public 16-report object boundary, redraw X uniformly. Both rates are shared across objects until a regime switch. For positive lag k within an object, independence gives

    C(k) = E[Y(t) Y(t+k)] = (1−2e)² (1−2h)^k.

Each intervening flip contributes one factor of 1−2h, and the two independent observation errors contribute the square. For 0 ≤ e,h < 1/2, positive C1 and C2 give

    1−2h = C2/C1
    e = (1−sqrt(C1²/C2))/2.

The two rates become unidentifiable from these moments when either rate is 1/2. Sampling error can make inversion unstable. The estimator clips persistence to [0.02,1], floors the C1 denominator at 0.01, bounds the estimated squared reliability to [0,1] and uses 0.15 for each rate before evidence. These are modeling choices. Only completed objects contribute to the moments.

In the stable world h = 0.01 and e = 0.12. In the volatile world h = 0.216976 and e = 0. Both have C1 = 0.566048 and disagreement probability 0.216976. Their higher-order structure differs. The temporal formula concerns population moments. A finite-sample first-lag estimator may still differ in variance or carry information about the world.

## Local RTX 4050 pilot

Six single-seed fits, each with 16,849 trainable parameters, width 48, 512 AdamW steps, 32 independent lives per batch and eight objects per life. Each saw 1,966,080 prediction targets. Testing used 256 lives with 16 objects per condition. The main outcome is next-report Brier loss over the final quarter, lower is better. The counterfactual fixes the last object's prefix at 00001 and measures the probability of another 1. Earlier objects differ across regimes. This isolates use of earlier evidence while holding the immediate contradiction fixed.

| Learner | Stable loss | Volatile loss | P(1) stable | P(1) volatile |
|---|---:|---:|---:|---:|
| Local GRU | .14333 | .17876 | .525 | .525 |
| Continuous GRU | .13796 | .17512 | .495 | .583 |
| Lag 1 only | .14419 | .17667 | .564 | .564 |
| Echo, both lags | .14152 | .17537 | .566 | .583 |
| Recent three objects | .14293 | .17651 | .564 | .579 |
| Estimated rates + GRU | .13963 | .17467 | .559 | .598 |
| Estimated rates + exact state update | .13101 | .17178 | .238 | .743 |
| Adaptive mixture of filters | .13126 | .17306 | .260 | .723 |
| Oracle given true rates | .12459 | .16891 | .188 | .783 |

The conventional continuous GRU made the largest distinction among trained models. Echo's explicit memory failed to beat that baseline on either stationary condition. Giving the same moment-derived rates to a prescribed binary state filter produced much stronger separation than a neural readout. This is evidence for a useful computational bias in this simulator. The filter knows the assumed family of processes. The neural learners are trained on a broader distribution of rates and receive no latent labels. These results cannot distinguish undertraining from representational limitations.

The first five runs used local Git snapshot 9d7051ed. The rates arm used 9f9f9022. All six handoffs were reloaded on the same GPU. Prior scores were checked for equality before augmenting the judge with additional analytical baselines. These are local snapshot IDs. The Kaggle notebook pins the later consolidated source. Training took 77.56 summed job seconds including pacing. Peak PyTorch allocation was 526 MiB, excluding driver overhead. Observed temperature samples reached 50°C. Local training was capped at 18% of GPU memory and paced with a 70°C stop. No large local sweep was run.

## Follow-up from the failure

A lifetime mean assumes teacher reliability persists. In a halfway switch it can become stale. We added three plug-in filters using the last three objects, the last nine and the full history. Each predicts the next report by marginalizing a binary hidden state. The mixture starts uniform. At an object boundary update each score with 0.65 times its previous value plus the sum of log probabilities assigned to the reports just observed. Apply softmax to these scores for the next object. Floor and cap probabilities at .001 and .999 when computing log scores. No future labels participate. The discount and horizons were selected after observing the pilot, so the comparison needs fresh replication.

| Change midway | Lifetime filter | Adaptive filter | True rates |
|---|---:|---:|---:|
| Stable → volatile | .18212 | .17698 | .16891 |
| Volatile → stable | .15141 | .13880 | .12459 |

Shortening memory improved both transitions on this seed, at a small cost on stationary regimes. The most informative follow-up is whether a learner can choose how much history to keep without knowing when reliability changed. Test correlated errors and gradual drift before generalizing beyond independent noise.

## Frozen scope for the next screen

- **72 fits** cover six neural arms × widths 96 and 192 × stationary and changing curricula × seeds 701, 727 and 751. One process per T4. Each fit has 12,288 updates at batch 192 and 16 objects. Within a seed the public data stream is matched across architectures and widths. Each update draws fresh lives, so cross-object learning here occurs within a life, with weights optimized across lives. Long-term identity across sessions is tested separately in Janus.
- A uniform training draw selects h in [0,.32) and e in [0,.21). The changing curriculum redraws rates once between one quarter and three quarters of the sequence. Six evaluation conditions include the two matched worlds, (.11,.08), unseen noise (.025,.29), and both midway switches. Evaluation uses 1,024 lives of 32 objects per condition. Training skips prediction across boundaries.
- The GRU input uses local relative signs, within-object position, their product, a running mean and two channels carrying local features plus optional memory. Global sign inversion flips logits by construction. Local recurrence resets at every object, except in the continuous GRU. The supplied boundaries, symmetry and moment estimators are strong biases. No agent chooses its own labels. The original Janus question policy is outside this study.
- **Decision rule.** Compare paired per-seed changes in Brier loss and contradiction probabilities. Keep the full-memory Echo hypothesis only if it beats both local and continuous GRU on both matched regimes across seeds and the benefit degrades when histories are swapped. Inspect lag-2 removal and erase interventions. For the adaptive filter require positive mean gains on both switches, and report stationary costs separately. Count an analytical stream once per seed. No best-seed selection, composite intelligence rating or automatic promotion.
- Reports keep true-rate, estimated-rate, adaptive and copy baselines separate. The holdout labels are generated independently of learner predictions by the same world specification. A second independent generator and sealed confirmation are pending. Stage 0 uses the real gradient parity test and binary loss. Weighted loss L02 does not apply. Gauntlet numeric readout uses the parity of supplied bytes solely for interface checks. For each pilot Stage 1 passed four tests, ten were inapplicable, and all four Stage 2 tests were inapplicable. No Gauntlet cognition claim follows. The benchmark files were left intact.
- CPU checks cover causal prefixes, global inversion, batched parity, gradients, identifiability, split execution, checkpoint equivalence, archive restore and scorecard packaging. Handoff replay checks weights and measurements on the same device. These are engineering checks, not independent confirmation.

The existing Python and PyTorch stack already dispatches the numerical workload to compiled kernels. A separate C++ or Rust backend would add another implementation to qualify before a profiling result justifies it.
