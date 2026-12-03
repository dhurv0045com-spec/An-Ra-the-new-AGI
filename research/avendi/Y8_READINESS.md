# Y8 owner handoff

**Release level: locally exercised research campaign.** Start the pinned notebook on Kaggle with two T4s and internet access. Attach `AVENDI_Y7_Y4_Y5_FULL.zip` to enable restored-executor, information-policy, memory and retention studies. The standalone Y4 FULL enables the historical byte probe. The standalone Y6 FULL enables the historical reader comparison. Y5 FULL has no required role in Y8. A fresh session discovers a single `AVENDI_Y8_FULL.zip` automatically; for multiple matches set `RESUME_INPUT` to the exact desired path. The training session length is a budget. Completion time needs actual GPU profiling.

## What has been measured

* On the three named Y7 checkpoints, fresh CPU inference reproduced 2,560 X1 raw development outcomes, 2,560 X2 outcomes and 20 X4 policy rows per seed. X2 engineered uses the X1 weights. These are replications on the old development evidence. Fresh confirmation has its own lock. [Checkpoint identities and evidence](Y8_DONORS.md)
* The original split checker missed a true entity renaming. With 12 seed-7 reader families per split, the new exact rooted-graph checker found four training shapes, six development shapes and six transfer shapes. All six development shapes recurred in transfer. The old transfer test provides evidence about new instances of familiar shapes.
* Each of six large models was instantiated on CPU and ran a backward pass. All exceeded 99.9% parameter coverage measured **by tensor size for tensors containing at least one nonzero gradient**. This measure cannot establish that every scalar was useful. No 20M architecture was trained to convergence here.

| Candidate | Scale width | Trainable parameters | Interpretation or weakness |
|---|---:|---:|---|
| Categorical | 3,091 | 19,310,037 | Learned edge addressing, explicit categorical state update |
| Continuous recurrent | 1,563 | 19,755,381 | GRU state can accumulate transition error |
| Dense | 1,563 | 19,750,692 | Dense learned transition without categorical identity preservation |
| Multihead categorical | 3,087 | 19,272,701 | Related to categorical; gain measures the addressing change |
| Conventional Transformer | 512 | 19,071,040 | Six encoder layers over the same public relational tokens |
| Hybrid | 1,189 | 19,956,800 | Dense transition with a recurrent correction |

**The five winners are unselected.** Eighteen small-model jobs supply the ranking. Each candidate sees the same registered seeds. Rank by the mean of five development family scores: supplied-depth reasoning, one-hop binding, reordered rows, a displaced memory edge, and old-task retention after four actual updates. Break ties with development family accuracy, case accuracy, elapsed time and name. This is a structured-input ranking. Report candidate costs and limitations alongside it. The Transformer remains a reference if ranked sixth. The 24 factorial jobs independently select a data/objective recipe. A lock binds the complete selection before independent scaling confirmation. The time-matched arm uses the median small Transformer training time across the three screen seeds. It measures synchronized training time and excludes data generation, evaluation and export.

## What will run

The initial roster has 327 job IDs including conditionally eligible arms. The registry is generated from the source. Print it using `python -m experiments.avendi_y8.campaign --inventory`. Development, selection, confirmation, historical replay and component-gated integration have distinct dispositions.

| Question | Executable evidence |
|---|---|
| Can a public-byte reader recover graph edges? | Y7-derived span/link losses plus an independent direct relation reader using candidate mentions, a bidirectional encoder and constrained bipartite assignment. The direct reader crosses oracle roles/links on identical mention positions, includes a shuffled-link control and an eight-family overfit arm. Four held-out syntax/size cells, 128 families × eight cases. |
| Was stopping failure caused by training on the wrong states? | Separately trained heads on a frozen X1 donor compare teacher/rollout states, confidence, nonlinear and shuffled controls. Raw steps cover cycles, conflict, missing facts, unavailable tools and legitimate terminals. A QUERY here measures requesting; the acquisition worker measures consumption and reward. |
| Does storage actually change the answer? | Cross reference/learned retrieval with two controllers at capacities 1, 2, 4 and deliberate overflow. Hide the interior edge, erase the correct or irrelevant key, edit/overwrite, clear the writing context and score the resulting answer. Record storage, retrieval and execution separately. Writes and eviction are engineered. |
| How does a policy pay for information? | Two-channel horizon-two decision policy with continuous prices, sampled reliability and varying priors. DP expected value, realized reward/cost, presampled observations, baseline outcomes and expected policy regret are distinct records. Bayesian posterior updates and MAP readout are engineered. |
| Does changing data or learning improve generalization? | Matched small factorial, plus conditional-copy/swap/register programs with exact forward and reverse-slice solvers, opposing answers inside each family, and split assignment invariant to register renaming. Fixed/fresh, paired, adaptive, curriculum, extra unique data and fewer update arms. |
| What survived from prior work? | Exact donor replay, 320 D1 cases and 320 D2 pairs per seed, optional Y4 byte and Y6 original reader. Frozen Y7 two-turn oracle-substitution diagnosis shares prompts with two conventional byte losses, including complete-answer/EOS supervision. |
| Can adaptation and integrated use be measured? | Six retention forks from qualified X4, four evaluation timepoints with actual parameter deltas. A separate component-gated delayed-edge task combines public parsing, paid query, store, cleared context, frozen execution and a newly adapted response head. Wrong or missing prerequisite evidence leaves the integrated result unqualified. |

## Engineering coverage and remaining limits

Level-7 doctor, shield and calibration passed locally. The Y8 engineering cartridge passed fresh-process initialization, validation, execution, bundle verification and replay. CPU tests exercise archive import, changed protocol rejection, missing donors, tampered receipts, confirmation prerequisites, direct model gradients and frozen inference. Actual Y7 weights also exercised memory, both controller modes, five frozen pipeline substitutions and the integrated worker on bounded cases. These runs exercise the code paths; they are not new scientific scores.

The full run uses FP32 and profiles the six large configurations on each actual CUDA device at notebook startup. This workstation has CPU-only PyTorch. Simultaneous T4 behavior, maximum GPU memory, sustained throughput, multi-session transfer at production size, and substantive scientific results await the owner run. A session timeout saves complete jobs; scale training also saves periodic optimizer state. Other interrupted workers restart that job on the next session. A registered campaign can complete with a negative score or a gated integration. A missing optional archive keeps its own historical job pending.

**Scope boundaries.** The auxiliary memory retrieval experiment learns addressing; creating, editing and evicting slots are explicit store operations. The direct reader gets a public entity-name lexer, so its exact spans measure binding of candidate mentions. Heterogeneous channel reliability is given to the sequential policy; latent reliability inference remains open. The scale ranking covers public graph reasoning and the registered probes, not unrestricted language modeling. The integrated response head learns a small public mapping from feedback. It does not establish general self-improvement. The two-turn byte baseline shares the historical diagnostic prompts; an independently runnable byte GRU sees the same delayed-edge worlds, public mapping feedback and tool replies as the integrated arm. Its supervised request/endpoint targets and training cost must be reported separately. Historical Y6 weight replay is unavailable without its FULL archive.

## Outputs and interpretation

`CAMPAIGN.json` lists each completed, excluded, pending or failed ID. Per-job results record scientific gates separately. `selection.json` contains ranks, recipes and input receipt hashes. `comparisons.json` reconstructs paired factorial and confirmation scale contrasts from family predictions. `python -m experiments.avendi_y8.rescore <state-root>` recomputes supported additional endpoints and explicitly identifies unsupported ones. SUMMARY is the first file to read; ANALYSIS and EVIDENCE carry increasing detail; FULL contains frozen weights and resumable state. Historical donor ZIPs are external inputs and are not copied into output bundles.

**PALANTIRI_FEEDBACK.** The cartridge structural-disjointness gate correctly rejected a first version of the engineering fixture with shared shape across partitions. The revised fixture uses distinct depth strata. Independent cohort locking prevents a missing historical ZIP from delaying unrelated comparisons. Our checks found two other easy-to-miss defects: Y7's engineered stopping needs its learned head removed when switching modes, and the X4 noiseless gate requires an explicit reliability-1 control in the new grid.
