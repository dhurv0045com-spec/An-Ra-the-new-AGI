# Magneto and Hexcore | Evidence and experiment plan

**Implementation update.** The [Kaggle notebook](../../notebooks/MAGNETO_192_KAGGLE.ipynb) runs 192 development jobs within a resumable 11-hour session budget. The [lineage review](campaign/lineage_update.md) covers Elendril and Hitchhiker. The notebook uses separate Palantiri Level 8 and Gauntlet pins. Read the [execution guide](campaign/README.md) for the intervention details and recovery procedure. The review below records the earlier design stage and pre-repair findings at d8970767.

**First implement an identifiable public task and a tied executor at S3.** Keep the explicit state machine as an oracle. Test whether the token model can recover its operations before paying for a larger model or testing retention. In parallel, replace the decision benchmark with matched reliability reversals. Both changes follow from new negative controls below.

This is a public development review of anra-hexcore at d8970767. [Inventory](inventory.csv) records Git content hashes for all 165 changed paths since the [two-campaign review](../hexcore-grand-validation/results/kaggle-review/README.md), including all 21 Magneto files. The inventory tracks scope. A file listed there has no implied experimental pass. The original training campaigns were not repeated.

| Evidence | What to use it for |
|---|---|
| [Magneto claim audit](certificates.md) and [outputs](certificates.json) | Six suites reproduced the certificate digest. The 23 rows include 19 named theorem checks, one counterexample group and three bridges. See per-claim assumptions and tests for T01–19. |
| [Gen C V3–10](generations.md), [numerical checks](generations.json), [full public V10 replay](v10_replay.json) | 30 earlier examples reproduced. Nine V10 gate verdicts matched. Two new numerical counterexamples limit the conclusions. |
| [Research lineage](lineage.md) and [donor ledger](lineage.json) | Ten earlier fixtures, XFactor, Avendi, Neon, V9 decisions, native integration and notebooks. Seven of 27 donor references require external source resolution. Covers the research queue beyond the six Magneto proposals. |
| [Luna’s independent critique](luna_review.md) | Matched controls, alternative explanations and falsifiers for all six [proposals](../../Magneto/ELENDRIL_NEURAL_IMPLEMENTATION_MANDATE.md). |
| [Palantiri design](development_plan.json) | 192 proposed arm-seed runs and 54 treatment-control contrasts across ten blocks. Scope passed. No nominee, launch or new GPU result. |

## What changed after inspecting the original predictions

The main run completed 33 of 259 entries, with eight gated, 12 pending and 206 conditional. The follow-up had no eligible nominee. Mean QIOS gains over RoPE at S3, S9 and S20 were 1.23, 0.37 and 1.55 percentage points. The three-point or 20% sample-saving gate failed. Old-skill scores near 6% left all nine retention comparisons gated. Shared cases and identical predictions across archives count once for inference.

[Public execution](public_execution.py) read 503,808 saved prediction rows. For each prompt it followed the visible transition clauses, then separately tried unique missing-image completion for automata permutations. All fully traceable outputs matched gold. The [complete table](public_execution.csv) keeps each job and condition separate. Examples below use the seed-7 G jobs, 2,048 rows apiece.

| Bucket 32 | Directly traceable | Including permutation rule | Saved model correct on direct rows | Total model hits | Maximum hits by exact prompt lookup |
|---|---:|---:|---:|---:|---:|
| QIOS random composition | 488 | 948 | 20 | 130 | 1,498 |
| Full twin composition | 1,116 | 2,048 | 81 | 139 | 2,048 |
| QIOS random retrieval | 2,048 | 2,048 | 84 | 84 | 2,048 |

For each identical token string, count its most frequent gold label and sum these counts. This gives an optimistic **73.14% ceiling** for any deterministic prompt-only predictor on that particular random composition slice. Even a memorizer cannot reach 85% there. The bound does not apply to new samples, extra inputs, other slices or the retention task. Direct tracing is a sufficient test, so a missing trace alone cannot establish impossibility. Random and twin presentations confound architecture comparisons. Pair the same renderers across arms.

Retrieval in this bucket requires one operation. Its 84 hits despite complete visibility reveal a second problem with acquisition. In the [mechanism study](../hexcore-grand-validation/results/kaggle-review/mechanisms.md), switching transport off changed 0/6,144 top answers. Verification improved 6.84% to 15.61%, but random rankings with that verifier expect 14.82%. Keep the verifier as a control. Require the learned path to change correct answers under relevant interventions.

## How far the Magneto engine transfers

[Reference checks](reference_checks.py) reproduced the [engine](../../Magneto/reference_kernel/mck4_reference_engine.py) receipt. [Raw counts](reference_checks.json) include the following challenges.

* The published length-64 program maps all four starts to state 3. Exact dynamic programming over the induced maps counts 99.999299% of uniformly sampled length-64 words as constant across starts. The constant can differ between words. This test barely measures retention of the input state.
* I fixed 64 permutation programs and 64 with exactly one merge. With a known orthonormal embedding, all four starts on GG, GGG, HG and TG and discrete snapping, the engine solved 1,536/1,536 evaluations across embeddings 7, 19 and 41. The last four operations alone solved 143/512 per embedding and reverse order solved 203/512. The stronger result is exact for this fitted snapped machine. It passed all 12 single transitions, so induction gives the correct state after every finite word starting in the codebook.
* Omitting input 3 from every demonstration map reduced performance to 392/1,536 (25.52%). This tests this recovery procedure. It does not prove that no alternative learner can recover missing states. Separate coverage, noise, embedding recovery and execution in the next trial.
* Trace fingerprints coincide for a star and chain that are not conjugate. Keep the permutation-domain restriction and test actual alignment. Erasing a correlated key leaves coefficient 1 − ρ² on the surviving value, so measure collateral loss. Expansion retained old outputs yet new-task MSE was 3.98–4.00 on contradictory labels for identical inputs. Require a usable task context or identify the conflict before allocating capacity.
* The 1,664-bit figure counts canonical FP32 operators and a program. Storing three dense 12×12 FP32 operators plus that program costs 13,952 bits before the encoder, memory, readout, replay and optimizer. Report compressed description, resident storage and active cost separately.

## A decision test the original score could not distinguish

The historical seed-223 comparison had 17 distinct price pairs after deduplication, with both systems recalling 12/17 queries. The reference purchase rule also incurred regret in 20/48 constructed cases when the purchased answer was noisy and binding. These are different decision environments.

I refitted the public V10 G8 system at each original seed using 240 training pairs, 120 CE epochs and 220 second-phase epochs. A post-hoc rule queries when price divided by correct reward is below 0.435. Otherwise it abstains when |2p−1| is below 0.25 and chooses the more likely answer elsewhere. It never reads reliability. Both policies got both first actions right on every original pair.

[Stress test](sensor.py) holds prior, cost and payoffs fixed within each pair and changes reliability from 0.55 to 0.96. It draws 96 distinct pairs with different oracle actions and margins ≥0.03, using the public exact action function. No training triple recurs. The same panel is reused across fits. The [receipt](sensor.json) includes model hashes checked before and after scoring.

| Both first actions correct | Seed 7 | Seed 19 | Seed 41 |
|---|---:|---:|---:|
| Original, fitted or shortcut | 96/96 | 96/96 | 96/96 |
| Reliability flip, fitted | 12/96 | 26/96 | 7/96 |
| Reliability flip, shortcut | 0/96 | 0/96 | 0/96 |

The fitted system solves 15.63% of these paired evaluations. This shows limited transfer and an easy shortcut on the original distribution. It does not identify the internal rule the model used. The intervention deliberately selects hard reversals and includes a distribution shift. Only initial actions count. The template outcome and observation are placeholders for this test. Resample them from each world's generative law for any utility study. Do not treat the three fits as 288 independent worlds.

## Implementation order and stop conditions

### 0. Repair the measurement path

1. Extend [curation](../../training/hexcore_curator.py) with a public task manifest containing canonical world, operator tables, input coverage, observable ambiguity, renderer and split. Hold out worlds before rendering. Require deterministic agreement on identifiable inputs plus intentional collisions correctly flagged. Preserve the original ambiguous slice for calibrated abstention. Fix the historical X2 exact/correct field mismatch using the 80 saved first decisions. Require 30/40 and 29/40 before testing full six-view and five-hop traces.
2. In [native state](../../anra/core/hexcore_state.py) and [transformer](../../anra_brain.py), trace each proposed route to logits with hooks and task-only gradients. Place the gated update before the feed-forward layer. Test initialization parity and gradients again after the gate opens. Keep probability states continuous. Compare tied steps with a bypass, shuffled evidence and an oracle receiving exactly the public clauses.
3. Fix the V10 scan by evaluating interval decay products without dividing by clamped tiny prefixes. At decay 0.5 the FP64 discrepancy rose from roundoff at chunk 16 to 0.42754 at 32. Require scalar forward and backward parity at boundaries, zero decay and long sequences before timing. Replace the all-ones spectral estimate as a safety bound. It can return zero for true norm 2. Compare [optimizer](../../training/hexcore_muon.py) updates including decay and resume against exact SVD on small adversarial matrices.
4. The V4 runtime suite originally failed seven imports. I updated [the tests](../../tests/test_gen_c_v4_pytorch_runtime.py) to use current optimizer, state, cache, trajectory and migration APIs. The parity fixture forces an open gate and lifecycle tests force expansion separately from shift detection. These tests exercise a fresh instance in one process. Add cold-process replay before claiming portability. No training implementation changed. The selected suite now has **72 passed, one CUDA skip**.

### 1. Establish acquisition before scaling

Use the compiled S3 block first. Give all arms identical worlds, token budgets, output heads and exposure. Report one-step accuracy, complete transition tables, depth 2/16/32 conjunction, both renderer results, ambiguity, calibration and public-only baseline. Proposed development threshold is 85% on identified retrieval and depth 2 per seed, with measurable loss under true-route removal beyond sham removal. Failure at one step sends work back to parsing and supervision. Failure only at depth sends it to tied recurrence and error accumulation. Preserve the historical scaling test separately, including retrieval within two points and perplexity within 2%.

### 2. Run the decisive comparisons in dependency order

| Block | Build and compare | Decision |
|---|---|---|
| E01 S9 | Prefix readout with true, deranged, colliding, non-isometric, terminal-only, inverse-adapted and shuffled labels. Compare bottleneck-only and full readouts. | Both true and bijective must acquire IID. Check collision loss, depth +1/+2 and cross-operator transfer. Equivalence within a proposed ±2 points on both transfer tests rejects the predicted deficit. Rescue by an inverse points to coordinate mismatch. |
| E02 S9 | Factor learned maps from coprime powers and catalyst pairs. Cross four- and six-state tasks with odd/even permutations, merges, missing states and ill-conditioned bases. Include exact oracle and parity-free fits. | Require ≥25 points over backpropagation and rotation-only fits on both unseen single steps and (HT)⁴, plus the predicted parity split. If the oracle fails, repair identification first. |
| E03 S9 and reverse | Compare canonical reuse, scratch, rescrambling, low rank and frozen permutation in both orders. Record time to two consecutive 85% checks, censoring and total samples including pretraining. | Require ≤0.6× scratch steps, negative transfer on the low-rank rival and lower cumulative samples basis-first. A failed scratch crossing leaves the ratio unresolved. |
| E04 S20 | After ≥85% parent acquisition, compare joint and phased value learning, pre/post projection, 15% replay and asymmetric expansion with component removals. Rebuild the protected basis after expansion. | Task A within one point, ≥90% Task 0 after three switches, zero immediate expansion drift and superiority over pre-projection and dead expansion. Require new-task learning too. Log the actual applied update. |
| E05 S20 | Compare sparse spillover, delta-only, attention, recency and additive sham at 64/128. Cross occupancy above dimension, key correlations and repeated erasure. Define occupancy by measured rank before using a trace trigger. | ≥10 points over recency on both deep stack and multi-hop erase, ≤1.5× synchronized T4 FP16 update time. A separate matched timing pass is required after FP32 screening. |
| E06 S9 then S20 | Train independent estimation and evaluation banks. Execute two-sensor purchases and refinement with shared draws within comparisons. Include fixed price, myopic, MLP, stale prices and component removals. | Require positive paired utility advantage over transparent and learned rivals in reversal cases, correct unit flips and invariances, and proposed mean excess stopping regret ≤0.01 normalized reward above stationarity. Test nonstationary violations separately. |
| X6 S20 | Replicate graft, parent, sham and dense on new matched seeds. Remove the donor after fitting. | Historical 206/352 versus parent 189/352 warrants replication. Require consistent joint gain and no utility regression. Dense tied supported success at 2/8 and had lower regret. |

For E06 use at least 96 new unique pairs per panel. Include no-flip controls, fee-stratified waste, realized net reward and final action after payment. For all blocks show effects per seed and 10,000 paired resamples by independent world, preserving renderers and trajectories. Three seeds are exploratory. Treat intervals crossing a gate as unresolved. Freeze endpoints, tolerances, multiplicity handling and fresh confirmation seeds before selection. No post-hoc panel above is eligible for confirmation.

### 3. Delivery and reproduction

I read the [branch guide](../../agent.md), [integration instructions](../../GAUNTLET_INTEGRATION.md) and the separate Palantiri checkout's agent guidance at fedaea5f. Palantiri doctor returned GREEN_SIGNAL, shields passed 5/5 and 10/10, Gauntlet public selfcheck passed and v4 calibration passed 28/28. These test the infrastructure. V10 G9 is a local score. Independent candidate grading remains open.

The [compiler](compile_plan.py) declares seeds 7, 19 and 41, effective batch 16, FP32 and 1,024 updates per screen as proposed defaults. Fixed rules should be scored on the same cases without fictitious optimizer steps. The 192 rows are a comparison budget including controls. Implement adapters and lock actual compute accounting before dispatch. Stage 0 must reject missing IO contracts, source or split mismatches, broken controls and incomplete records. Preserve source, protocol, data, initialization, environment and checkpoint identities. Stage 1 should emit live per-case predictions, intervention deltas, resource usage and failed comparisons. Stage 2 requires fresh-process restoration, verified archives and independent owner-controlled confirmation. Stop after any failed prerequisite.

Run from the pinned branch with this review and test patch applied, Python 3.11 and CPU PyTorch. Use the separate pinned platform checkout with its own dependencies. The export contains the review and test patch as a full file. Repository-relative links and replay inputs require the source checkout.

~~~powershell
$d = "research/magneto-validation"
foreach ($name in "certificates","generations","lineage","reference_checks","public_execution","v10_replay","sensor") {
    python -B "$d/$name.py"
    if ($LASTEXITCODE) { throw $name }
}
$tests = (Get-ChildItem tests/test_gen_c*.py).FullName
python -B -m pytest -q @tests tests/test_hexcore_integration.py tests/test_research_knowledge_registry.py
# Set $platform to the Palantiri root and $out to a new output directory.
python -B "$d/compile_plan.py" $platform
python -B "$d/package_review.py" $platform $out
~~~
