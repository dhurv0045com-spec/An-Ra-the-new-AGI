> **V8-Y8B | 2026-12-12**  See the [active reconstruction and Run All instructions](Y8B_RECONSTRUCTION.md). Earlier launch instructions are historical. [The owner run completed all 465 jobs on 2026-12-13](../../Experiment%20Result/Avendi-V8-Y8B/owner-run/RESULTS.md).

# Avendi V8-Y8B execution contract

Branch `hitchhiker`. The immutable historical source is `8fcfd9c3788a4ea6398c7e666ff69bf0ff3579fd`. The reviewed owner report is commit `722881066bf1dac582985f8b9951bdb23edbc92d`. The owner mandate is preserved in [AVENDI_V8_Y8B.md](AVENDI_V8_Y8B.md).

## What counts as a repair

The historical categorical reference used 512 updates, 16 presentations per update, fresh procedural graphs and endpoint labels. The benchmark supplies the step budget. Three separate claims require different evidence.

| Claim | Evidence required |
|---|---|
| The addressing intervention fixes some frozen predictions | Native replay parity on six checkpoints, paired cases, first divergence, repairs and regressions; no optimization |
| A 20M training method recovers existing structured reasoning | Freeze selection on development, all seeds 7/19/41, at least 122/128 complete eight-sibling families per seed on a newly generated panel, at least 99% local addressing accuracy, finite stable trajectories |
| Extra capacity helps | Independently select the first development difficulty tier on which small accuracy is 20–80%. On locked fresh worlds require ≥10 percentage-point gain per seed, positive paired interval and a measured compute cost. If no tier qualifies, the evidence is inconclusive. |

An engineered oracle supplies the upper bound for each endpoint. Correct-state transitions, logits, conditional accuracy and oracle substitution cannot by themselves qualify a learned end-to-end mechanism. Register severe regressions, numerical faults and missing donors in the same ledger as successful cases.

## Why the width test can distinguish causes

For 64 entity embeddings let Q and K be the 64 projected queries and keys. With one-hot input the entire raw score operator is M = Q Kᵀ / √d, with at most 4,096 independent entries. Its rank is at most min(64,d). Beyond d=64, increased factorization width alone cannot increase the maximum rank of this fixed-vocabulary operator. It can change inductive bias, training dynamics, conditioning and sample requirements. The argument does not apply to every pathway of the hybrid, continuous or Transformer architecture.

For independent zero-mean projection coordinates, Var(q·k/√d) is the product of their coordinate variances. The general expression is the sum of Cov(qᵢkᵢ,qⱼkⱼ) over all i,j divided by d. Shared embeddings and trained projections can violate independence. Compare empirical logits, norm distributions, gradient norms and confidence across time. A positive temperature preserves edge rank for a single query. It can change free-running endpoints by changing destination probability mass and therefore the next query.

At width D, embedding both projected vectors with gain (D/d)^(1/4) preserves their dot product after the new square-root divisor. Equivalently rescale only one factor by √(D/d). Verify logits and recursive states before training. Measure actual function drift after one optimizer update and ablate newly trained capacity. A change in weight norm alone does not show that useful capacity grew.

## Root-cause register at launch

| Location | Observation or hypothesis | Decisive test |
|---|---|---|
| Y8 scale.run_job and _answer_loss | Confirmed collapse under matched presentations. Relative AdamW step size as a cause remains open. | Width ladder, actual update-to-weight ratios, frozen-function expansion and width-aware updates |
| Y6 categorical _step and _to_logits | Frozen large models can concentrate nearly all probability on an incorrect edge. Clamping may suppress gradients. | Entropy-matched frozen interventions, correct-state vs free-running, float64 gradient fixtures, log-space endpoint comparison |
| Y8 MultiHeadExecutor._step | Head scores are averaged before one softmax. Independent computational specialization is unestablished. | Separate per-head distributions, common parameter budget, individual head removal |
| Y8 large-parameter coverage metric | An entire tensor was counted when any scalar received gradient. | Scalar counts of nonzero gradient and changed values, plus functional perturbations |
| Y8 program predictions | Copy/parity shortcuts surpassed the learner. | Balanced four-cell siblings, independently reconstructed results, unseen program compositions and instruction lesions |
| Historical reader and retrieval | Parsing unfamiliar syntax remains difficult. Y8 retrieval used four slots with the requested key present. | Separate parsing from execution and test absent keys, conflicting writes and capacities to 32 |
| Historical continuation | 63 registered jobs awaited donors. | Verify archive identities then resume with original source in its own notebook and work root |

## Running and reviewing

1. Use the Y8B notebook for new development. Attach the original Y8 FULL, Y7/Y4/Y5 FULL and previous Y8B FULL shards when resuming. Retain every distinct shard. Use the separate historical notebook to continue Y8 and optionally attach Y4/Y6 alongside its required donors.
2. Profile on actual two-T4 hardware. Reserve time for export and keep training checkpoints outside Git. About 19.31M FP32 weights plus Adam moments require 221 MiB before gradients, activations or serialization overhead. Measure the real archive footprint and session throughput.
3. Inspect SESSION.json, job DONE.json and the confirmation lock. Raw rows live in EVIDENCE/FULL. Recompute endpoints from public graphs and group all eight siblings before calculating paired discordance. An allocation with pending jobs is partial.
4. Treat future resource projections as estimates. A dense FP32 50M/100M/500M/1B model requires approximately 0.56/1.12/5.59/11.18 GiB for parameters and Adam moments alone. Activations, gradients, precision, memory access, parallelism and data diversity must be measured separately. No ≥100M training is part of Y8B.

## PALANTIRI_FEEDBACK

The plugin canary exercises the shared observable-reader baseline. The campaign composes Palantiri's wave scheduler and archive verification with experiment-specific development decisions and incremental immutable shards. A native primitive for selective recovery of partial optimizer checkpoints and cross-shard parent selection would simplify this workflow. The historical notebook uses the original runner because changing the source would invalidate the Y8 resume identity.
