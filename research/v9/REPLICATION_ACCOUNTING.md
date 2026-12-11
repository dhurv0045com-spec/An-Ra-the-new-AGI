# Palantiri V9 • Count independent evidence separately from completed work

12 December 2026 · Codex · review base ceec62e0 · specialist research note

[Elendril evidence and reproducible CPU procedure](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/202936cb9060cfda6db06899acc9aeb9116ad3d5/Experiment%20Result/V9/RESULTS.md) · [Cross-branch protocol](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/202936cb9060cfda6db06899acc9aeb9116ad3d5/research/v9/PROGRAM.md)

## Observed counterexample

X9A reports 54 jobs completed. That accounting can coexist with fewer independent draws. In Elendril experiments/x9/plan.py, G-CORR jobs reuse seeds 7 and 19. The worker constructs the model from job.seed, uses x9_training_batch(seed, step × grad_accum + micro, recipe, batch_size, task_id) and builds a common evaluation panel with seed 90901. The executed patches ended on Triplet, MuonV3, curator_v2 and the residual objective, already present as A15. The reruns and originals have distinct binary hashes. Their floating-state relative distances are 4.171×10⁻⁵ and 4.452×10⁻⁵. All four length scores are 3/12. Even identical scores need not mean identical case successes. The aggregate alone cannot prove paired concordance.

Count four completed jobs, two paired training seed groups, one evaluation panel and zero additional independent randomized replications from these reruns. Preserve both attempts as evidence of repeatability. Do not retroactively invalidate the entire campaign. A15's difference from AdamW still warrants fresh seeds and larger panels.

## The mathematical error a ledger must prevent

Suppose m runs per seed have common variance σ² and within-seed correlation ρ, with n independent seed groups. The mean variance is σ²[1+(m−1)ρ]/(nm), by summing all within-group covariances. Treating four jobs as four independent samples underestimates standard error by √2 when n=m=2 and ρ=1. Nearness of final weights cannot estimate ρ. Use actual experimental assignments to define inference units, never a distance cutoff. Different algorithms may deliberately share a seed as a variance reduction device. Pair them, do not deduplicate them.

The existing ScientificObligationLedger.evaluate_completion checks IDs and required evidence keys. Those checks establish presence. A replication claim also needs a declared independence dimension. GauntletBridge.route_corrective_action can legitimately dispatch an arm already sampled. Classify after resolution and before allocating GPU time.

## Proposed contract

A receipt carries these separately versioned identities. Hash canonical typed fields and include the schema in every digest. Never include timestamps, absolute paths or attempt ID inside the scientific identities.

| Identity | Minimum fields | Why |
|---|---|---|
| treatment | executed architecture and active parameter map, loss terms and coefficients, optimizer groups, recipe, curriculum, precision, exposure, source | Resolve patches first |
| stochastic ancestry | initial parameter digest, initialization RNG, data-order and augmentation streams, parent and fork update, world generator and draw IDs | Shared initialization and shared data are different dependencies |
| sampling | latent world, parent, renderer orbit, intervention group, original and transformed input commitments | Detect rewritten duplicates |
| evaluation | public prompts, private task commitment, decoder, scorer and budget | Different gold or parsing changes the estimand |
| execution | job, attempt, worker, restart chain, hardware and wall clock | Preserve retries and costs |
| selection | decision rule, consulted panels, chooser digest and nomination time | Identify adaptive reuse |

Define comparison keys per estimand. For optimizer effects pair on initialization, example sequence and panel. For independently initialized replication require distinct init lineage and report data reuse. For new-world transfer require distinct world roots. For exact continuation reject a changed optimizer owner, stream cursor, accumulation position or RNG. For a recovered partial result keep the parent identity. Distinct paths do not reset lineage.

### Resolution algorithm and failure semantics

1. Materialize final configuration, compute identities, validate required anchors. Unknown provenance produces UNKNOWN_DEPENDENCE and blocks only the affected claim. An older weights-only archive supports frozen testing.
2. Atomically reserve (campaign, treatment, randomization, exposure, evaluation). If already held, relate the new job as retry, intentional repeatability or previously executed reuse. Preserve independent workloads. Never silently substitute a new seed. A preregistered reserve list may be consumed in order before seeing its results.
3. Publish immutable attempt receipts. Make a single compare-and-swap select the successful attempt after verifying checkpoint and export. Crash after artifact write but before selection must reconcile from validated content on restart. A retry with a divergent state is a repeatability observation, not another draw.
4. Compute training_complete, delivery_verified, scientific_obligations_resolved and independent_replication_eligible separately. Deduplicate only for each claim's statistical denominator. Log spent and avoided compute separately. Attach the identical source of truth to notebook output, analysis ZIP and FULL bundle.
5. Derive effective support again after any input repair. A13's two caps edited 88 or 89 rows apiece, yet only 32 distinct transformed texts in total per seed required fresh inference. Cache by checkpoint, precision, decoder and full transformed observation. Preserve each original charge and parent for scoring. Never use cache size as sample size.

## Acceptance fixtures for the specialist agent

- A15/G-CORR replay must yield 4 completed, 2 seed groups, 1 common panel. Changing job IDs or archive compression cannot increase the independent count. Distinct AdamW treatments remain a paired comparison.
- Fork one checkpoint into two data orders. Report one initialization group and two future streams. Vary data order with fixed seed names, then vary seed names with copied initial states. Detect both.
- Resolve the same correction on simultaneous workers, interrupt between publish and ledger update, then resume. Require one winning attempt, two traceable attempts, zero double-billing of updates, complete raw cost accounting.
- Swap only a task key, parent or decoder. Require incompatible comparison or an explicit new evaluation. Prove no earlier confirmation is inherited. Abort on duplicate confirmation access or incomplete cohort.
- Recompute all group counts from exported receipts in a fresh process. Drop one required lineage field and verify the claim becomes unresolved, rather than guessing uniqueness. Preserve historical readers and emit migrations as sidecars.

Report acquisition efficiency as independently resolved hypotheses per GPU-hour with denominator and unresolved count, not a reward to optimize. An agent token-saving claim additionally needs paired implementations, task order randomization, complete tool context costs, blinded review and time to recover injected faults. Lines of code alone cannot validate an 80% saving.
