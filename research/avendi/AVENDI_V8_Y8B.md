# AN-RA V8-Y8B
## Fundamental Scaling Reconstruction, Algorithmic Learning and Cognitive Advancement

**Repository:** `dhurv0045com-spec/An-Ra-the-new-AGI`
**Branch:** `hitchhiker`
**Version:** V8-Y8B
**Previous reviewed evidence:** Y8 result commit `722881066bf1dac582985f8b9951bdb23edbc92d`

---

# SECTION 0 — YOUR MANDATE

We have reached a critical point in AN-RA's development.

Y8 produced a 25,232-parameter categorical reasoning model that achieved 192/192 complete confirmation families. Its 19.31-million-parameter counterpart achieved only 6/192.

This is unacceptable as a long-term architectural foundation.

Our eventual objective is to construct increasingly general, computationally efficient intelligence and eventually scale it toward one billion parameters. Before that becomes scientifically justified, we must understand why our current models collapse at approximately 20 million parameters.

Y8B must investigate and repair the fundamental causes of this failure.

The campaign has six mandatory objectives:

1. Discover and repair fundamental scaling failures.
2. Improve data-centric learning.
3. Discover and validate better learning algorithms.
4. Strengthen architecture and representation.
5. Repair general program learning.
6. Complete unfinished Y8 investigations.

Scaling is the highest priority. Allocate approximately 55% of the research effort to scaling and its underlying causes.

This is not a request to conduct superficial hyperparameter tuning, add arbitrary modules, or generate another enormous registry of weak experiments.

It is a request to perform deep, iterative scientific research.

## Limits on your discretion

You may improve experimental methods, propose additional hypotheses and invent scientifically justified mechanisms.

You may not:

- Remove mandatory research objectives.
- Change the experiment name.
- Silently reduce registered evaluation coverage.
- Replace failed learned mechanisms with engineered solutions and claim learned capability.
- Remove difficult evaluation cases.
- Modify confirmation criteria after examining confirmation results.
- Retrain or overwrite successful historical checkpoints unnecessarily.
- Introduce privileged information into learned evaluations.
- Declare a mechanism qualified based only on training accuracy.
- Substitute implementation claims for actual experimental evidence.
- Abandon an investigation merely because its first implementation fails.

Think independently within these boundaries.

---

# SECTION 1 — COMPLETE SCIENTIFIC AUDIT

Before implementing Y8B, review the complete Y8 source, numerical results, follow-up analysis, permanent failure register and relevant historical results from Y1–Y7.

Verify the current branch HEAD.

Read the actual implementation rather than relying exclusively on previous research summaries.

Construct a permanent Y8B root-cause register.

For each problem, document:

- Exact source location.
- Observed behavior.
- Supporting experimental evidence.
- Competing causal hypotheses.
- Whether the issue is confirmed or suspected.
- Smallest decisive experiment.
- Proposed repair.
- Verification status.
- Consequences for other mechanisms.

Distinguish implementation defects, optimization failures, architectural limitations, insufficient data, numerical instability, defective supervision and fundamental identifiability limitations.

Explicitly investigate the following existing concerns:

- Identical AdamW learning rate across drastically different widths.
- Query-key projection growth from width 96 to approximately 3,091.
- Saturated attention on incorrect relationships.
- Probability clamping before logarithmic endpoint loss.
- Redundant parameterization over only 64 entities.
- Shared-score averaging in the purported multihead architecture.
- Insufficient evidence of meaningful scalar-level parameter utilization.
- Limited training-duration comparisons.
- Fresh-data exposure versus fixed-example repetition.
- Reader failures under unfamiliar syntax.
- General program-learning shortcuts.
- Pending donor-dependent investigations.

Do not assume that any single hypothesis explains the entire scaling collapse.

---

# SECTION 2 — PRESERVE THE SUCCESSFUL FOUNDATION

Recover and independently verify the original Y8 checkpoints.

Required inputs include:

- `AVENDI_Y8_FULL.zip`
- `AVENDI_Y7_Y4_Y5_FULL.zip`

Optional historical inputs:

- `AVENDI_Y4_FULL.zip`
- `AVENDI_Y6_FULL.zip`

Verify archive hashes, source identities, manifests, checkpoint names, model configurations and original prediction parity.

Preserve immutable copies of all successful models, especially:

- Small categorical executor.
- Small multihead categorical executor.
- Small continuous recurrent executor.
- Small hybrid executor.
- Sequential information-acquisition policy.
- Learned memory retrieval mechanism.
- Successful historical engineered controller.

The small categorical executor remains the structured reasoning reference.

The Y8 scaling confirmation already contains 60 completed evaluations. Do not repeat all of them unnecessarily.

A reproduction should verify historical results. New experiments should answer new questions.

---

# SECTION 3 — SCALING INVESTIGATION S0: REPRODUCTION AND LOCALIZATION

Begin by reproducing the original small-versus-large scaling contrast using the exact Y8 configuration.

The primary models are:

- Categorical width 96, approximately 25K parameters.
- Categorical width 3,091, approximately 19.31M parameters.

Use identical ordered training streams within each paired seed.

Primary seeds: 7, 19 and 41.

Inspect performance before training and throughout optimization.

At selected checkpoints, record:

- Training loss.
- Training accuracy.
- Held-out complete-family accuracy.
- First incorrect reasoning step.
- Correct-edge rank.
- Correct-edge probability.
- Correct-versus-incorrect score margin.
- Query and key vector norms.
- Attention entropy.
- Attention logit distributions.
- State probability distributions.
- Gradient norms by parameter group.
- Parameter update norms.
- Update-to-weight norm ratios.
- Frequency of gradient clipping.
- Probability-clamping frequency.
- Numerical underflow and overflow.
- Actual parameter utilization.

Use checkpoints at initialization and approximately updates 1, 8, 32, 64, 128, 256, 512 and subsequent registered milestones.

Determine whether the large model:

1. Never learns correct addressing.
2. Initially learns correct addressing and subsequently loses it.
3. Learns locally correct operations but fails during composition.
4. Enters a saturated optimization regime.
5. Suffers from a combination of these mechanisms.

This investigation must precede claims about the effectiveness of any proposed repair.

---

# SECTION 4 — S1: CONSTRUCT THE COMPLETE SCALING LADDER

Do not jump directly from 25K to 20M again.

Build categorical models at approximately these widths:

- 96.
- 192.
- 384.
- 768.
- 1,536.
- 3,091.

Add intermediate widths where a significant transition occurs.

Record exact trainable and frozen parameter counts.

The purpose is to locate where learning dynamics begin to deteriorate.

For each width, measure:

- Initial score distributions.
- Convergence speed.
- Sample efficiency.
- Optimization stability.
- Local addressing accuracy.
- Free-running reasoning accuracy.
- Complete-family generalization.
- Training time and memory usage.
- Estimated and measured computational costs.

Compare both matched exposure and matched compute.

Matched exposure must use identical ordered examples and supervision.

Matched compute must report actual useful computation, synchronized training time, and the limitations of the compute-matching method.

Do not interpret equal update counts as equal computational expenditure.

Use small development pilots before expanding promising or diagnostically important conditions across all three seeds.

---

# SECTION 5 — S2: REPAIR THE MATHEMATICS OF ADDRESSING

The Y8 follow-up demonstrated that normalizing queries and keys improved frozen large-model correct-edge ranking from approximately 69.7% to 78.8%.

This is evidence that vector magnitude contributes to the regression.

It does not establish a complete solution.

Investigate:

## S2.1 Original scaled dot-product attention

Reproduce the original score calculation exactly.

Retain it as the reference condition.

## S2.2 Key-only normalization

Normalize candidate key vectors while leaving query magnitude unchanged.

Determine whether unequal key magnitude is distorting relationship selection.

## S2.3 Full query-key normalization

Use normalized query and key vectors with an explicitly controlled score scale.

Separate changes in ranking from changes in attention confidence.

## S2.4 Temperature-controlled addressing

Investigate fixed and learned bounded temperatures.

Record whether reduced saturation improves gradients and full reasoning.

Temperature alone cannot change the ranking of existing logits. Do not confuse softened probabilities with corrected key selection.

## S2.5 Width-aware parameterization

Investigate whether square-root-width normalization remains appropriate for the actual learned projection statistics.

Derive the expected score variance under the model's initialization assumptions.

Measure whether those assumptions remain valid during training.

## S2.6 Direct relation-matrix reference

The categorical system has 64 entities, so one-hot query-key scores are fully described by a 64×64 matrix.

Implement a direct learned addressing-matrix reference.

Compare it against the large factorized projection system.

Investigate whether the large architecture adds useful expressivity or merely redundant parameterization.

Do not claim general reasoning from a fixed entity-pair lookup table. Explicitly test vocabulary expansion, entity reassignment and unseen identities.

## S2.7 Combined treatments

Only combine addressing repairs after measuring their separate effects.

If several repairs improve different failure mechanisms, test their interaction.

Require end-to-end complete-family improvement before advancing a treatment.

---

# SECTION 6 — S3: DEVELOP A SCALE-STABLE OPTIMIZATION METHOD

Our previous implementation applies the same learning rate of 0.001 across dramatically different model sizes.

This must be investigated scientifically.

## S3.1 Learning rate

Cross representative widths with a preregistered learning-rate range.

Include the original rate and substantially lower rates.

Measure whether the optimal rate changes systematically with width.

Do not select learning rates using confirmation results.

## S3.2 Initialization

Study:

- Embedding initialization.
- Query and key projection initialization.
- Orthogonal initialization.
- Fan-in and fan-out scaling.
- Recurrent state initialization.
- Residual pathway initialization.

Determine how initialization affects score magnitude, gradient magnitude and training stability.

## S3.3 Width-aware updates

Investigate Maximal Update Parameterization and related width-aware learning principles.

Do not assume standard μP formulas apply unchanged to our recurrent categorical architectures.

Derive or empirically validate the required parameter-group scaling.

Measure whether useful feature updates remain comparable across widths.

The objective is to discover a reproducible procedure for transferring effective training configurations from small models to larger models.

## S3.4 Gradient clipping

The existing training uses global gradient clipping.

Investigate whether increasing parameter count changes clipping frequency or disproportionately suppresses useful updates.

Compare global and carefully justified parameter-group clipping.

Record unclipped gradients and actual applied updates.

## S3.5 Training schedules

Investigate whether larger models require different warmup, learning-rate decay, training duration or data diversity.

Use registered learning curves and compute budgets.

Do not explain away failure by indefinitely increasing the number of training updates.

Find whether the model is learning slowly, learning incorrectly, or has entered a regime where additional training has little effect.

---

# SECTION 7 — S4: REPAIR THE LOSS AND GRADIENT PROPAGATION

The existing categorical output path includes a logarithm of clamped state probabilities.

This may create regions where useful gradients disappear.

Investigate whether confidently incorrect large-model attention causes the correct state probability to fall below the clamp threshold.

Measure:

- Fraction of correct-state probabilities below the clamp.
- Gradient contribution from correct and incorrect states.
- Relationship between clamping and subsequent error correction.
- Frequency of saturated attention.
- Gradient propagation through multiple reasoning steps.

Compare the original endpoint loss against:

1. Numerically stable log-space state propagation.
2. Direct correct-edge ranking supervision.
3. Intermediate-state supervision.
4. Combined local-transition and endpoint objectives.
5. A justified alternative objective if the existing formulations are inadequate.

For log-space propagation, explicitly handle duplicate destinations, missing edges, masked rows and zero-probability states.

Verify forward and backward numerical correctness with independent reference implementations.

Use finite-difference gradient checks on miniature cases where practical.

Study teacher-forced and free-running trajectories separately.

A model must be capable of recovering from its own intermediate errors rather than only behaving correctly when supplied perfect internal states.

Investigate whether intermediate supervision improves true algorithmic acquisition or merely introduces privileged information.

Report differences in supervision and computational cost.

---

# SECTION 8 — S5: FUNCTION-PRESERVING SCALING

This is a mandatory investigation.

Can we expand a successful smaller network into a larger one without destroying the computation it already learned?

Develop an architecture-specific function-preserving expansion method.

For categorical addressing, derive the necessary compensation for changes in projection width and attention normalization.

Investigate embeddings of small projection matrices inside larger matrices, replicated features and additional computational pathways.

Before training expanded models, establish numerical equivalence with the original models on registered evaluation cases.

Measure:

- Raw logits.
- Attention weights.
- Internal reasoning states.
- Exact answer parity.
- Complete-family parity.

Record acceptable numerical tolerances in advance.

Then investigate:

1. Randomly initialized large model.
2. Function-preserving expanded model.
3. Expanded model with preserved core temporarily frozen.
4. Expanded model with controlled gradual unfreezing.
5. Expanded model with newly activated computational capacity.

New parameters must acquire meaningful gradients and demonstrate a measurable functional contribution.

A model containing millions of inactive parameters is not a successful scaling result.

Avoid constructions in which all new multiplicative pathways initialize to zero and consequently cannot learn.

Test whether the expanded model can acquire harder capabilities while preserving the small model's existing reasoning.

Study retention, new-task acquisition and interference.

This investigation must connect scaling with continual learning.

---

# SECTION 9 — S6: SCALE INTELLIGENCE, NOT PARAMETER REDUNDANCY

Increasing the width of a single addressing operation may be the wrong way to increase intelligence.

Investigate several distinct scaling axes:

- Representation capacity.
- Entity vocabulary.
- Number of reusable operations.
- Number of relation types.
- Recurrent computational depth.
- Number of independently operating computational heads.
- Memory capacity.
- Executive-control capacity.
- Depth of learned transformations.
- Ability to compose previously learned skills.

Build harder evaluation distributions that genuinely require additional capacity.

Include:

- Larger entity sets.
- Multiple relationship types.
- Branching and merging graphs.
- Conditional transitions.
- Variable binding.
- Distractor-heavy environments.
- Partial observations.
- Longer and more complex programs.
- Reusable suboperations.

Separate the experiments in which model size changes from those in which task complexity changes.

The 25K model's existing saturated benchmark cannot establish whether a larger model is more capable.

We need a capability-versus-complexity scaling surface.

Find the smallest model capable of reliably acquiring each additional level of complexity.

Study whether increased computation, data or memory can substitute for additional parameters.

---

# SECTION 10 — S7: REPAIR THE FIVE Y8 ARCHITECTURES

Retain the five architectures selected by Y8:

1. Categorical.
2. Multihead categorical.
3. Continuous recurrent.
4. Hybrid.
5. Conventional Transformer.

Do not silently replace unsuccessful candidates.

Each architecture must receive an appropriate scaling investigation.

## Categorical

Focus on addressing saturation, categorical probability propagation, redundant projection width and scale-stable optimization.

## Multihead categorical

The current model averages multiple score calculations before a single softmax.

This does not demonstrate independent computational heads.

Investigate genuine independent heads with separate attention distributions, useful specialization and principled aggregation.

Measure whether each head makes a distinct causal contribution.

Compare against parameter-matched single-head controls.

## Continuous recurrent

Fresh procedural training rescued the small continuous model in Y8.

Investigate why the large version nevertheless failed.

Measure recurrent-state drift, representation norms, gate saturation, accumulated transition error and gradient propagation.

Test normalized recurrent states and justified state-transition improvements.

## Hybrid

Investigate whether dense transition computation and recurrent correction interfere with one another.

Use component ablations, gradient-flow diagnostics and frozen-path interventions.

Determine whether the correction mechanism improves or damages already correct computations.

## Transformer

Both the small and 20M references failed the complete-family benchmark.

Investigate whether this is caused by:

- Inadequate query binding.
- Insufficient exposure.
- Unsuitable learning objectives.
- Positional shortcuts.
- Failure to discover reusable relational operations.
- Inadequate computational depth.

Use local reasoning probes, intermediate supervision and controlled recurrent computation where scientifically appropriate.

Retain a conventional Transformer reference rather than changing every baseline into an AN-RA-specific hybrid.

## Required outcome

Test repaired approximately 20M versions of all five architectures.

Use matched information, registered development selection, paired evaluation and independent confirmation.

Report every failed architecture honestly.

Do not declare that all scaling problems are solved merely because one architecture improves.

---

# SECTION 11 — S8: ITERATIVE REPAIR PROTOCOL

This section is mandatory and should govern the entire Y8B campaign.

Do not design a single static experiment campaign, execute it once and stop.

Conduct multiple bounded development iterations.

## Iteration I0

Historical reproduction and checkpoint verification.

## Iteration I1

Scaling ladder and localization of the first failure.

## Iteration I2

Addressing mathematics and normalization.

## Iteration I3

Learning-rate, initialization and update scaling.

## Iteration I4

Loss-function and gradient-propagation repair.

## Iteration I5

Combine supported treatments and evaluate interactions.

## Iteration I6

Function-preserving expansion and acquisition of additional capacity.

## Iteration I7

Transfer supported scaling principles to all five architectures.

## Iteration I8

Freeze selected configurations and perform independent confirmation.

After each development iteration, produce a structured scientific decision.

The decision must contain:

- What was predicted.
- What actually happened.
- Which hypothesis gained support.
- Which hypothesis lost support.
- Remaining uncertainty.
- Next decisive experiment.
- Remaining compute budget.

Implement bounded, preregistered development branches in the Kaggle campaign where practical.

A failed treatment may trigger a registered follow-up. It must not trigger unlimited random searches.

For discoveries outside the registered branches, produce a new versioned development proposal without accessing confirmation data.

Separate the autonomous experimental decision system from any claim of autonomous scientific reasoning by the model.

Do not stop at the first modest improvement.

Iterate until the registered hypotheses are resolved, the repair passes qualification, or the allocated budget is exhausted.

---

# SECTION 12 — DATA: FRESH PROCEDURAL LEARNING

Fresh procedural data must become a central Y8B research direction.

Y8 established that the small continuous architecture moved from zero complete families on fixed-data endpoint training to 192/192 with fresh procedural training.

Investigate why.

Develop a reusable procedural learning engine.

The engine should generate independently verifiable environments with controllable:

- Entity count.
- Entity identity.
- Graph topology.
- Reasoning depth.
- Operation vocabulary.
- Relation types.
- Surface grammar.
- Memory requirements.
- Distractors.
- Missing information.
- Conflicting evidence.
- Task complexity.

Compare:

### D0 — Fixed data

Original repeated-example baseline.

### D1 — Fresh procedural data

New certified worlds throughout training.

### D2 — Fresh paired counterfactuals

Generate related worlds that require different correct answers.

### D3 — Adaptive failure sampling

Increase exposure to diagnosed weaknesses using training or development feedback only.

### D4 — Curriculum learning

Increase difficulty according to a registered schedule or development competence criterion.

### D5 — Fresh experience plus replay

Combine new experience with previously acquired knowledge.

### D6 — Combined adaptive learning

Combine only individually justified improvements.

A provisional mixture for investigation may use:

- 65% fresh procedural experience.
- 35% replay.

Compare this against alternatives, including targeted failure sampling. This mixture is a proposed starting configuration, not a scientifically established optimum.

Measure unique semantic examples, unique structural families, repetition, target balance, difficulty and actual exposure.

Do not simply count newly generated strings as genuinely new knowledge.

Investigate whether fresh experience helps because it prevents memorization, improves coverage, diversifies gradients, or exposes previously unseen computational structures.

Cross the strongest data treatments with representative small and 20M architectures.

---

# SECTION 13 — ALGORITHM: DEVELOP BETTER LEARNING PRINCIPLES

We must improve how AN-RA learns, not merely increase its number of parameters.

Investigate whether current learning failures occur because conventional endpoint prediction does not adequately identify reusable internal computation.

Compare:

- Endpoint supervision.
- Local transition supervision.
- Full intermediate-state supervision.
- Counterfactual consistency.
- Corrective learning from model-generated failures.
- Adaptive data selection.
- Learning through reusable operation composition.
- Experience replay and consolidation.

Do not implement unrelated speculative losses without a causal hypothesis.

Investigate how the model learns a reusable computational operation and whether that operation remains usable under novel compositions.

Require evidence of:

- Generalization.
- Sample efficiency.
- Correct intermediate behavior.
- Recovery from errors.
- Meaningful parameter updates.
- Transfer across problem families.

Explore bounded learning-strategy adaptation.

Allow a limited set of registered learning strategies to be selected using development feedback.

Evaluate whether strategy selection improves subsequent learning on fresh tasks rather than merely improving previously observed scores.

Do not claim recursive self-improvement from ordinary hyperparameter selection.

---

# SECTION 14 — GENERAL PROGRAM LEARNING

The Y8 program benchmark is defective as evidence of general computation.

The paired learner solved 107/384 families.

Copying the initial queried register solved 130/384.

A parity rule that ignored every program instruction solved 193/384.

Therefore, Y8 did not demonstrate reliable program learning.

## P1 — Reconstruct the benchmark

Cross:

- Input parity preserved versus changed.
- Correct answer preserved versus changed.

Construct all four counterfactual conditions.

Balance target orientation, operation distribution, query identity and difficulty.

Use exhaustive enumeration where feasible.

Require the reference interpreter and an independently implemented backward solver to agree.

## P2 — Certify resistance to shortcuts

Before training, evaluate:

- Majority answer.
- Initial queried-register value.
- Input parity.
- Register majority.
- Last instruction.
- First instruction.
- Instruction-count heuristics.
- Query-only prediction.
- Program-only prediction.
- Input-only prediction.

Include invariant cases and answer-changing cases.

Do not claim success merely because a shortcut achieves less than 100%.

The learned model must meaningfully outperform strong shortcut controls on complete families.

## P3 — Primitive operation acquisition

First test individual operations:

- Copy.
- Swap.
- Conditional assignment.
- Simple Boolean transformations.
- State updates.

Establish that each operation is learned correctly.

## P4 — Variable binding

Generalize operations across unseen register assignments and entity identities.

Test renamed and reordered inputs.

## P5 — Composition

Compose previously learned operations into unseen program sequences.

Hold out structural program families rather than merely text variants.

## P6 — Computational-depth generalization

Train on short programs and evaluate on substantially longer programs.

Measure both intermediate register states and exact final answers.

## P7 — Reusable computational abstractions

Where earlier stages qualify, investigate whether the model can acquire reusable multi-operation subprograms.

Do not supply hidden program segmentation in learned-discovery evaluations.

Compare architectures and learning methods at matched exposure.

A successful result must depend causally on executing the instructions.

---

# SECTION 15 — READER AND SEMANTIC REPRESENTATION

The Y8 reader partially recovered familiar-format performance but remains ineffective on unseen syntax.

Its reported complete-family accuracy was approximately:

- 84.9% on short familiar graphs.
- 18.2% on longer familiar graphs.
- 0% on unfamiliar syntax.

We must identify the fundamental representation failure.

## R1 — Exact decomposition

Measure separately:

- Entity detection.
- Mention boundaries.
- Source roles.
- Destination roles.
- Query recognition.
- Direction recognition.
- Relationship binding.
- Graph reconstruction.
- Downstream reasoning.

## R2 — Oracle crossover

Cross learned and reference:

- Entity spans.
- Semantic roles.
- Relationship links.
- Reasoning executor.

Identify the first component responsible for each failure.

## R3 — Controlled generalization

Use matched graphs rendered across familiar and unfamiliar syntax.

Independently vary graph size, relationship structure, entity names, rendering conventions and semantic complexity.

Do not mix all forms of generalization into one unexplained failure score.

## R4 — Architecture investigation

Compare the original reader with:

- Improved relation-binding reader.
- Compositional relation extractor.
- Context-conditioned graph parser.

Use justified architectural improvements rather than arbitrary additional layers.

Investigate attention saturation and scaling stability in the reader as well.

## R5 — Data strategy

Apply fresh procedural training to perception.

Construct varied representations expressing identical relationships.

Include negative examples where superficially similar text expresses different relationships.

Distinguish genuinely learnable unseen conventions from fundamentally ambiguous arbitrary symbols without demonstrations.

Use valid, irrelevant and incorrect demonstrations as separate treatments.

## R6 — Integrated evaluation

Feed only the learned reader's predicted relationships into the qualified executor.

No ground-truth graph fallback is permitted.

Report reader success, executor success conditional on correct parsing, and end-to-end success.

---

# SECTION 16 — COMPLETE THE UNFINISHED Y8 INVESTIGATIONS

The original Y8 run left 63 jobs pending.

These must not be abandoned.

Recover the original Y8 notebook and source identity.

Resume the original campaign using its existing FULL archive and the required donor inputs.

Maintain an independent continuation cohort.

Do not mix historical continuation results with newly designed Y8B results.

Complete all eligible investigations involving:

- Historical checkpoint recovery.
- Independent Y7 foundation confirmation.
- Controller comparisons.
- Persistent memory.
- State-reset diagnostics.
- Suffix-twin diagnostics.
- Continual learning.
- Component integration.
- Historical reader and byte-model comparisons.

Any remaining excluded investigation must have an exact reason.

Missing optional historical archives must not block independent Y8B scaling research.

If an archive is unavailable, document it and continue independent work.

---

# SECTION 17 — EXECUTIVE CONTROL AND METACOGNITION

Preserve the engineered stopping controller as a reference.

Investigate the learned controller's inability to match it.

Separate the ability to execute reasoning from the ability to determine when reasoning is complete.

Compare:

- Teacher-forced state supervision.
- Actual generated-state supervision.
- Calibrated evidence-aware decisions.
- Nonlinear learned controllers.
- Joint CONTINUE, ANSWER, QUERY and ABSTAIN policies.

Include:

- Certified terminals.
- Missing relationships.
- Cycles.
- Incorrect intermediate states.
- Contradictory observations.
- Information acquisition.
- Computational budgets.

Measure premature stopping, excessive computation, incorrect abstention, unnecessary queries and final correctness.

Investigate whether the model can detect a wrong state and recover from it.

Do not supply the true required reasoning depth to an autonomous stopping mechanism.

Do not equate confidence or numerical stability with correctness.

---

# SECTION 18 — MEMORY AND CONTINUAL LEARNING

Preserve the successful isolated learned retrieval mechanism.

Extend it beyond four-slot binding.

Investigate:

- Increased memory capacity.
- Selective retrieval.
- Relevant and irrelevant erasure.
- Overwriting.
- Conflicting memory.
- Long-term persistence.
- Interference.
- Memory-dependent reasoning.
- Learning from feedback.

Use crossed reference and learned memory controls.

Establish that changing relevant stored information changes the appropriate answer.

For continual learning, use independently qualified parents.

Do not make all adaptation experiments dependent on the reader.

Compare:

- Unrestricted learning.
- Replay.
- Selective freezing.
- Adapters.
- Function-preserving expansion.
- A justified consolidation mechanism.

Evaluate multiple successive learning episodes.

Measure old-task retention, new-task acquisition, backward transfer, forward transfer and capacity growth.

Investigate whether increasing model capacity makes continual learning easier or merely creates additional interference.

---

# SECTION 19 — INFORMATION ACQUISITION

Preserve Y8's successful two-channel information policy.

Extend it to:

- More candidate observations.
- Varying priors.
- Uncertain information reliability.
- Different acquisition costs.
- Sequential decisions.
- More complex hidden states.

Where feasible, remove the assumption that channel reliability is fully known.

Compare learned and exact reference decision policies.

Measure realized reward, expected regret, acquisition cost, unnecessary information requests and final correctness.

Keep engineered Bayesian updates distinct from learned decision-making.

Use identical hidden worlds and sampled observations across paired treatments.

---

# SECTION 20 — UNIFIED INTELLIGENCE

Once relevant components qualify, construct a unified AN-RA investigation.

The model should demonstrate cooperation between:

READ → REPRESENT → REASON → CONTROL → ACQUIRE → REMEMBER → ADAPT.

Do not merely place independently successful modules beside one another.

Establish actual information transfer and causal dependency.

For each failed integrated case, perform component substitution to identify the bottleneck.

Compare against the corresponding conventional reference using equivalent public information.

Report total parameter count, trainable parameter count, computational cost, learned mechanisms, engineered mechanisms and external supervision.

The unified model is not qualified unless its individual claimed capabilities contribute to complete end-to-end behavior.

---

# SECTION 21 — STATISTICAL AND SCIENTIFIC QUALIFICATION

Use independent development and confirmation partitions.

Separate semantic identity, structural identity and rendering identity.

Train and select on development evidence only.

Use three registered seeds for primary scientific conclusions.

Evaluate adequately sized complete families.

Preserve all counterfactual siblings.

Report:

- Exact family numerators and denominators.
- Individual-case accuracy.
- Per-seed results.
- Paired discordant outcomes.
- Appropriate confidence intervals.
- Effect sizes.
- Failure distributions.
- Computational cost.

Account for dependence between cases from the same family.

Do not treat repeated variants, repeated depths or repeated seed-specific panels as independent observations.

Reconstruct scientific scores from raw predictions and independent reference solvers.

Distinguish retrospective diagnostics from preregistered confirmation.

Record negative results permanently.

---

# SECTION 22 — SCALING QUALIFICATION GATES

A repaired scaling method must satisfy meaningful scientific gates.

## Gate A — Foundation preservation

Preserve the independently confirmed small-model structured reasoning capability.

## Gate B — Local addressing

Achieve reliable correct-edge selection on held-out graphs.

## Gate C — Full reasoning

Demonstrate substantial recovery of complete-family accuracy at approximately 20M.

Target at least 95% on the existing well-posed structured benchmark, across registered seeds.

This is a target, not permission to modify the benchmark until it passes.

## Gate D — Stability

No unexplained numerical instability or catastrophic degradation as width increases.

## Gate E — Useful additional capacity

Demonstrate an improvement on sufficiently demanding tasks that the smaller model cannot already solve perfectly.

## Gate F — Generalization

Maintain performance on independently constructed held-out families and harder compositions.

## Gate G — Efficiency

Report whether the increased capability justifies its data and computational cost.

Do not qualify scaling merely because the large model matches the small model on an easy saturated benchmark.

Our long-term objective requires larger models to acquire genuinely additional capabilities.

---

# SECTION 23 — FUTURE ROAD TO ONE BILLION PARAMETERS

Y8B must establish a scientifically justified scaling methodology.

The future roadmap is approximately:

- 25K reference.
- 100K.
- 300K.
- 1M.
- 5M.
- 20M.
- 50M.
- 100M.
- 500M.
- 1B.

Do not launch 100M, 500M or 1B training in Y8B.

The immediate objective is to understand the transition through 20M.

Investigate whether the learned scaling principles predict useful behavior at larger widths.

Develop theoretical parameter, activation-memory and compute estimates for future models.

Report how data requirements and optimization requirements are expected to change.

Explicitly distinguish extrapolations from measured scaling results.

A billion parameters is a long-term engineering and scientific objective, not a guarantee of AGI.

---

# SECTION 24 — IMPLEMENTATION AND EXECUTION

Prepare a comprehensive resumable Kaggle 2×T4 campaign.

The campaign should be divided into independently executable research packages.

Suggested organization:

- Y8B-S: Fundamental scaling.
- Y8B-D: Procedural data.
- Y8B-A: Learning algorithms.
- Y8B-P: General program learning.
- Y8B-R: Reader and representation.
- Y8B-C: Unfinished cognitive mechanisms and integration.

The scaling package receives scheduling priority.

Use actual GPU profiling to determine feasible session budgets.

Do not arbitrarily constrain scientific coverage to one notebook session.

If necessary, organize multiple resumable allocations without repeating completed work.

Every registered experiment must be identifiable by:

- Source commit.
- Protocol hash.
- Configuration.
- Seed.
- Data identity.
- Checkpoint identity.
- Evaluation split.
- Treatment.
- Runtime disposition.

Use both T4 devices effectively.

Support interruption, checkpointing and continuation.

Never run substantial training on my laptop or local CPU/GPU.

The owner authorizes substantive GPU training.

---

# SECTION 25 — ENGINEERING QUALIFICATION

Before declaring Y8B ready:

- Compile and import every implementation.
- Run real forward and backward passes.
- Run real optimizer updates for every distinct training mechanism.
- Test frozen parameter ownership.
- Test numerical stability.
- Test function-preserving expansion parity.
- Test all model sizes.
- Test both actual CUDA devices during owner preflight.
- Verify independent worker scheduling.
- Verify interrupted training and checkpoint restoration.
- Verify archive import and export.
- Verify independent confirmation locking.
- Verify raw-evidence reconstruction.
- Verify missing-input handling.
- Verify that intentionally introduced historical defects are detected.

Perform a complete miniature lifecycle.

Unit tests alone are insufficient.

Do not conceal errors through exception suppression, silent fallback or automatic treatment substitution.

If readiness cannot be established, report the exact blocker.

Do not issue a green light without evidence.

---

# SECTION 26 — REQUIRED DELIVERABLES

Publish the following in the repository:

1. Complete Y8B scientific protocol.
2. Comprehensive Y8 scaling root-cause audit.
3. Updated permanent failure register.
4. Mathematical analysis of addressing and parameter redundancy.
5. Scaling ladder implementation.
6. Scale-stable optimization investigation.
7. Numerically stable objective comparisons.
8. Function-preserving expansion mechanism.
9. Five repaired 20M architecture candidates.
10. Procedural learning engine.
11. Corrected general program benchmark.
12. Reader and representation improvements.
13. Independent Y8 continuation plan.
14. Iterative development controller.
15. Exact experiment registry.
16. Independent evidence rescorer.
17. Engineering qualification tests.
18. Pinned Kaggle notebook.
19. Runtime and storage estimates based on profiling.
20. Complete readiness report.

After owner execution, preserve raw predictions, model checkpoints, optimizer states, failure records, experimental logs, numerical metrics and reproducibility manifests.

Save results under:

`Experiment Result/Avendi-V8-Y8B/`

Do not overwrite previous Y8 or Y7 results.

---

# FINAL DIRECTIVE

Codex,

Think deeply before writing the implementation.

Our most important question is not whether you can make one larger model achieve a better score.

It is whether you can discover why our existing intelligence fails when its capacity increases, repair the underlying mechanism, and establish a scientifically defensible method for continued scaling.

Work through the mathematics.

Inspect the gradients.

Inspect the internal representations.

Inspect the learning process.

Inspect the data.

Inspect every failure.

Do not mistake more parameters for more intelligence.

Do not mistake lower training loss for generalization.

Do not mistake engineered computation for learned computation.

Do not mistake implementation completion for scientific success.

When an investigation fails, determine why. Design the next decisive test. Repair it and investigate again.

ITERATE. ANALYZE. REPAIR. VERIFY. REPEAT.

Maintain strict experimental integrity throughout.

You have permission to think independently and discover stronger scientific solutions, but the mandatory objectives, evidence requirements and experimental boundaries in this document must be preserved.

Make Y8B the strongest fundamental research campaign AN-RA has conducted so far.

Begin with the scaling audit, produce the complete scientific design, implement the campaign, verify every execution path, and publish the pinned notebook for owner-authorized experimentation.
