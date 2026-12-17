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

Verify `python -m gauntlet selfcheck` and `python -m gauntlet calibrate-v4` (`28/28`) before trusting evaluation scores. For live GPU runs, bind a typed `IOContract` (`GauntletBridge.build_live_adapter`) and run Stage 0 (`run_v4_stage0_preflight(..., fail_fast=True)`), Stage 1 hot-VRAM evaluation (`run_v4_stage1_checkpoint`), and Stage 2 cross-arm scorecard (`run_v4_stage2_campaign`), plus v2/v3 `plan_for_subject`, `qualify_before_training`, `evaluate_checkpoint`, and `compare_cohorts` where deep cohort/panel profiles apply. Never treat `ADAPTER_ERROR` as `0%` model performance; fix wiring/device/schema errors separately and route only verified scientific `FAIL` hints. Record selected test IDs, versions, exclusions, and actual denominators. For a custom scorer, independently regenerate labels, test corrupted and missing evidence, and replay exported predictions. Keep the evaluator independent of candidate selection.

## confirmation | Multiple arms, seeds or promotion

Freeze the primary contrast, seeds, world splits, margins, stopping rules, correction for multiplicity and access policy before outcomes. Pair by seed and world. Show wins, losses, tails and leave-one-seed-out results. Mark exploratory slices. Keep confirmation independent and report incomplete blocks separately. Never select new winners on an exposed holdout.

## delivery | Long sessions, multiple workers or recovery

Use Palantiri preflight (`CampaignDesignSpec` / `compile_campaign_plan`), `run_adaptive_waves`, isolated worker scheduling (`job.worker_id`), verified session archives (`export_session_archives` + `verify_session_archive`), and universal GAUNTLET v4 handoff archives (`export_v4_handoff_archive` / `EVALUATION_HANDOFF_MANIFEST.json` + `model_snapshot/` so `gauntlet eval-bundle` / `gauntlet-v4-eval-bundle` runs across branches). For Kaggle TPU v5e-8 campaigns, follow `research/planthir/TPU_V5E8_GUIDE.md`: pass `run_tpu_u0000_preflight_gate` + `tpu-preflight --strict-hygiene`, put `XLA_PERSISTENT_CACHE_PATH` in `/tmp/xla_cache`, use `StaticShapeBucketer` + `XlaCompileGuard`, choose `SWEEP_8WAY` (`TpuCampaignLauncher` + stale-claim recovery) or `SPMD_8CHIP` (`TpuStepEngine`), and export CPU-portable `exact_resume` checkpoints + `build_tpu_gauntlet_adapter`. Budget working + export disk reserves for interruption. Distinguish `inference_only` weights from `exact_resume` (`save_exact_checkpoint_with_providers` + `verify_recovery_next_step_parity`). Demonstrate recovery and cold replay (`replay-archive` / `gauntlet-v4-eval-bundle`) before scaling. Preserve the pinned source, protocol, completed and pending IDs, canary evidence, failure receipts, `GAUNTLET_GPU_SCORECARD.md`, and closed `PALANTIRI_FEEDBACK` digest.
