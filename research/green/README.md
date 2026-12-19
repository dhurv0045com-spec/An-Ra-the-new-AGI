# HEXCORE GREEN | Historical 204-job release

**Current release** · [Magneto I–III guide](MAGNETO.md) · [432-job Kaggle notebook](../../notebooks/HEXCORE_MAGNETO.ipynb)

[Import this notebook](../../notebooks/HEXCORE_GREEN.ipynb) · [204-job plan](green204.json) · [Branch evidence](lineage.md) · [Source index](../../HEXCORE.md)

## Release verification

**GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED** applies to this smoke receipt. The generic C01–C07 panels are unavailable. Read the [machine-verifiable receipt](smoke.json) with the native outcomes below.

| CPU engineering run | PASS | FAIL | NOT_APPLICABLE | ADAPTER_ERROR |
|---|---:|---:|---:|---:|
| Stage 0 | 339 | 0 | 1,581 | 0 |
| Stage 1 | 768 | 0 | 1,920 | 0 |
| Stage 2 across 159 pairs | 262 | 2 | 372 | 0 |

| E01 native endpoint, seed 19 | Four-update score |
|---|---:|
| True prefix | 9.375% |
| Bijective control | 18.403% |
| Terminal-only control | 17.708% |

Both G02 failures are saved. These comparisons concern the reduced run only. No inference about full training follows. A fresh GitHub checkout executed all five notebook cells with MODE changed to SMOKE and the working path redirected to a local directory. Both ZIPs verified. The independent checker counted 77,544 cases, 768 optimizer updates, 204 completed jobs and 57 contrasts. Full-size admission ran on CPU before that reduced sweep.

[Recovery injection](check_recovery.py) reproduced exact CPU weights and case records at four updates for both E04 controls tested, X6 graft and all four G7 recipes after a forced interruption at step two. A separate failed-worker simulation stopped the peer within five seconds. [Eight finite proof reruns](proof_audit.json) matched their saved JSON. All 27 Magneto checks and both reference engines ran. The five Avendi panels reproduced 43,668 archived rows with zero metric discrepancies.

## Run

1. Create a fresh Kaggle notebook, import HEXCORE_GREEN.ipynb, enable **Internet** and select **GPU T4 ×2**. One GPU is supported. No token, dataset or old Magneto result is needed. Run All. Source comes from a public pinned Git checkout. Do not use the old MAGNETO_192_KAGGLE file.
2. Keep MODE set to FULL. SMOKE runs the engineering suite on CPU or CUDA with four updates and reduced panels. The two modes write separate files. The new source does not accept a previous Magneto archive as an exact continuation.
3. Download **GREEN_FULL.zip**, **GREEN_SUMMARY.zip**, and both SHA-256 files. Read STATUS.json, coverage.json, REPORT.md and paired_stage2.json. Completion requires 204 jobs, zero pending and 57 three-seed contrasts. An achieved score, a successful job and scientific confirmation are different outcomes.
4. If partial, attach your intact trusted GREEN_FULL.zip to a new session with the same device configuration and software versions. Set RESUME to its mounted file path. Use the same notebook. The runner verifies the source, protocol, device list, code and evidence hashes, then continues from completed jobs and complete 128-update checkpoints. Do not resume an incompatible archive. Abrupt VM loss before export can still lose work.

The 660-minute clock starts at the owner controls. Dispatch ends at minute 625. A worker can finish its current job until minute 635. The remaining 25 minutes are reserved for rescoring and export. Actual export time depends on storage. A shorter successful run exits early. There is no measured full T4 duration yet. With two GPUs, 204 jobs would have about 368 seconds per job on average before subtracting checkout, preflight and smoke. Decisions use the measured ETA. A second fixed notebook would duplicate work without a measured need.

## Failure audit and admission

The supplied log shows X6-X6_graft-7 rejected at Stage 0 at 572.3 seconds. The parent reported worker exit codes [1,0] at 959.2 seconds. Papermill then reported the child error. The excerpt lacks the original stage0.json verdict. **Cause unresolved.** Neither the notebook byte count nor a particular CUDA kernel is established as the cause.

The launcher checks both selected devices at actual S20 shape for the X6 graft and G7 autonomous model before the reduced training sweep. X6 numeric evaluation uses one unpadded prompt at a time and the CUDA math attention backend. Training retains its original batching. No failed tester is converted into a pass. Failed checks print the raw verdict, save crash evidence and stop work. A failed worker now stops its peer promptly. Keep GREEN_LAUNCH.json, GREEN_ADMISSION.json, CRASH_RECEIPT.json and admission/*/*/stage0.json if admission stops. Later failures are recorded under jobs/ or smoke_jobs/ alongside the ZIP if export succeeds.

Checkout restores two numerical repairs lost in consolidation. The scan uses products without division by underflowed prefixes. The reference spectral guard uses an FP64 SVD on the exact-check path. Preflight exercises hard resets, gradients, adversarial and invalidated spectral bounds, 80 earlier X2 verdicts, the clause oracle and next-step optimizer recovery. Palantiri doctor, both shields, Gauntlet selfcheck, calibration and discovery are compulsory.

## What is being tested

The [NB1–NB4 synthesis](../../Experiment%20Result/Hexcore-GenC-Grand-Synthesis/GRAND_SYNTHESIS_REPORT.md) provides historical evidence. The development sweep preserves the [previous intervention definitions](../magneto-validation/campaign/README.md) except where described here. Each of 68 arms runs with seeds 7, 19 and 41. Twelve fixed-policy jobs receive no optimizer updates. The 192 trained jobs request 1,024 updates each, 196,608 in total. S9/S20 describe different implementations by block. Decision calibration is a small estimator, not a 20-million-parameter language model.

| Research question | Jobs | Main comparison and discriminator |
|---|---:|---|
| Can a serialized world be executed after reordering and editing? | 21 | Tied executor vs six controls. Two renderings, state-off, crossed query and first-hop rewiring, last-row copying. |
| Do identified operators compose outside training? | 21 | E01 true prefixes vs terminal-only, collisions, inverse adaptation, shuffled and other controls. |
| What does a catalyst identify? | 18 | E02 direct lifting vs fitted powers, parity controls, shuffled catalyst and sham. Two finite groups per update. |
| Does an acquired representation improve both transfer directions? | 30 | E03 and reverse. Scratch, rescrambling, low rank and frozen controls. Include pretraining cost and censored crossings. |
| Can a trunk retain old tasks while acquiring new ones? | 27 | E04 projection before/after the update, expansion, replay and dead expansion. After switch one each arm processes three extra examples. Controls use fresh current-task draws instead of prior-task replay. |
| What survives deletion and long horizons? | 15 | E05 delta, sparse, attention, recency and additive controls. Read joint accuracy and measured latency separately. |
| Does buying information improve realized utility? | 48 | E06 at two scales. Cost swaps, reliability reversals, no guard, no common randomness, no planning and fixed policies. |
| Does the donor affect the actual byte route? | 12 | X6 parent, graft, sham and dense controls on matched four-view groups. Portable handoff on graft seed 7. |
| Does latent execution help without intermediate supervision? | 12 | G7 S20 HexBlockV8, residual competence router and internalized CDCE. Autonomous AdamW vs language only, trace supervision and independent Muon V3. Train lengths 3–6. Test 8, 16 and 32 with a final-operator edit. Require both answers. Re-evaluate state-off and shuffled across examples. |

Each contrast is treatment minus control. The primary summaries use seed-level effects. Repeated worlds, edits, deterministic controls and additional views are not independent replications. Use signals.json for a two-point exploratory margin on every seed and leave-one-out means. Ties, missing seeds and mixed signs do not justify promotion. For G7 require gains over language-only and inspect both state-off and shuffled controls. A loss under the switch alone cannot establish a useful mechanism. Trace and optimizer comparisons answer separate questions. No automatic winner enters confirmation.

## Additional evidence

GREEN_REFERENCES.json keeps the HX01–HX19 dual controls, V10 G1–G9 fixtures, all seven Magneto certificate suites, MCK-4 and noisy MCK-4.1, and independent recomputation from the five Avendi saved panels. It also contains three paired seeds of affine scan equivalence, low-rank Adam anchor enforcement, 32-task shared-basis saturation and ambiguous routing, overwrite/erase, noisy sheared lifting, homomorphism recovery, calibrated information purchase and shift-dependent capacity growth. Synthetic labels and oracle task IDs are disclosed in those records. The separate [proof audit](audit_proofs.py) reruns the C4 and V3–V9 finite scripts locally in isolated copies.

**GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED.** Numeric specialist interfaces cannot answer C01–C07. The live coverage report lists those as NOT_APPLICABLE. X6 uses the canonical numeric testers. Other specialist arms use numeric transport overrides for I02, I03 and E02. Stage 2 runs independently per matched live pair. G02 sees binary domain cases only. Use native contrasts for utilities, partial-credit outcomes and fixed policies. G03 lacks shared generic cognitive axes and G04 lacks sealed cases. Summary archives include stage2.json, both GAUNTLET_GPU_SCORECARD files and the leaderboard. The native table is in REPORT.md. Inspect scientific FAIL separately from ADAPTER_ERROR.

This is a development campaign. It does not replay every historical GPU training run, recover absent X7B owner weights, reproduce Y11 TPU workloads, or demonstrate a general solution to the open problems. Exact owner checkpoint comparisons, raw natural-language heap transfer, unbounded-stream behavior and sealed confirmation remain separate studies.

## Verify locally

Run `python -B research/green/verify.py PATH/TO/GREEN_FULL.zip` with both ZIPs and their sidecars together. The checker uses the standard library. It verifies artifact hashes, actual paired coverage, G7 and crossed targets, handoff integrity and scope. To rebuild from the notebook source commit use `python -B research/green/build.py 56da9655` in a matching checkout. For recovery tests prepare a fresh runtime with `python -B research/green/prepare.py RUNTIME`, set HEX_GREEN=1 and put RUNTIME, the repository root and research/green on PYTHONPATH in that order. Then run check_recovery.py.

**PALANTIRI_FEEDBACK** The generic checkout can download unnecessary history. This launcher initializes an empty repository and fetches only the pinned source and required upstream commits. Test from a clean directory. **GAUNTLET_FEEDBACK** Combining unrelated training units in one G01 exposure test and using transport outcomes for G02 can mislead. Run a single registered pair per integration call and clear transport outcomes when no binary task endpoint exists.
