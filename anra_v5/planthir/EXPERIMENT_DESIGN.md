# Palantiri experiment design

Before coding, read the core and choose sections by the claims you intend to make. Before execution, check each selection against actual code and a cheap canary. The agent owns this choice. Ask the owner only when authorization or a substantive decision is missing.

Run `python -m anra_v5.palantiri design --focus decisions mechanism training` for a focused checklist. Use the same focus with scaffold or preflight. Sections are guidance, never evidence that a diagnostic ran.

## core | Every experiment

1. Write one decision per hypothesis. Name the proposed operation, strongest competing explanation, matched comparison, independent unit, minimum useful effect, unacceptable regression and a result that would change your mind. Specify what success, failure, a tie and missing data would each imply.
2. Map each question to job IDs, intervention, metric, raw evidence path, independent check and next action. Register separate ScientificObligation entries where warranted. A cohort's job count cannot substitute for its claims. Separate required work from optional replications. Cut redundant arms before cutting decisive controls.
3. Choose the relevant sections below. In the existing plan record selected checks and why any relevant omitted check limits the claim. Skip unrelated sections freely. Estimate wall time, storage and recovery cost. Never remove a registered obligation after seeing results to declare success.
4. Before launch, run one positive control and one deliberate failure through the actual scorer and export. Confirm both are distinguishable after reload. Identify exactly what Gauntlet covers and which custom measurements need separate validation. Resource admission alone cannot approve scientific design. Respect owner launch permissions.
5. After execution, report coverage, instrument validity, hypothesis outcomes, remaining causes and promotion separately. Link each conclusion to evidence, report costs and negative results, and preserve competing explanations. If evidence cannot separate them, write CAUSE UNRESOLVED and propose the cheapest discriminator.

## decisions | Choosing actions, abstaining or buying information

Cross true and chosen actions by seed, milestone, stakes and familiar versus unfamiliar inputs. Report denominators and expected cost. Partition lost reward between asking and choosing the alternative. Test answer-label swaps, matched rescalings and prohibitive fees. A first-action test supports no claim about using a returned observation. For multi-turn claims store the exact observation and compare forced, missing and irrelevant evidence.

## mechanism | Architecture or causal claims

Identify the component, prediction and rival explanation. Pair an intact run with a capacity-matched alternative, sham and selective intervention. Save branch contributions and per-action scores around the first divergence. Check if the intervention creates an out-of-distribution state. Separate reliance after training from benefit after retraining. Use MECHANISM_AUDIT and CAUSAL_INTERVENTION where appropriate.

## training | Objectives, optimization or learning dynamics

Match initialization, stream hashes, successful updates, exposure and compute accounting. Retain early, middle and final trajectories. Budget selected restorable states before training. Where objectives compete, sample separate gradient norms and cosine similarity on fixed batches before clipping. Compare with loss-scale and misalignment controls. Verify an interrupted next update against uninterrupted execution.

## transfer | Generalization, memory or retention

Split by latent parent before rendering. Match difficulty and include nuisance edits. Evaluate old skills before and after new learning. Compare acquisition on fresh tasks with a matched learner lacking prior experience. Reset state and isolate retrieval, prompt context and weight updates. Preserve both absolute accuracy and change.

## measurement | Gauntlet or custom evaluation

Use GauntletBridge.plan_for_subject and qualify_before_training for supported subjects. Record selected test IDs, versions, exclusions and actual denominators. Use evaluate_checkpoint and compare_cohorts when applicable. For a custom scorer, independently regenerate labels, test corrupted and missing evidence, and replay exported predictions. Calling a solver alone does not establish full Gauntlet coverage. Keep the evaluator independent of candidate selection.

## confirmation | Multiple arms, seeds or promotion

Freeze the primary contrast, seeds, world splits, margins, stopping rules, correction for multiplicity and access policy before outcomes. Pair by seed and world. Show wins, losses, tails and leave-one-seed-out results. Mark exploratory slices. Keep confirmation independent and report incomplete blocks separately. Never select new winners on an exposed holdout.

## delivery | Long sessions, multiple workers or recovery

Use Palantiri preflight, isolated worker scheduling and verified session archives. Budget for export and interruption. Distinguish inference weights from exact resume. Demonstrate checkpoint fallback and independent extraction before scaling. Preserve the pinned source, protocol, completed and pending IDs, canary evidence, failure receipts and archive digest.
