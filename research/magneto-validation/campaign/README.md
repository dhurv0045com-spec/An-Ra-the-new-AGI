# Magneto 192 · Kaggle execution

[Download the notebook](../../../notebooks/MAGNETO_192_KAGGLE.ipynb) · [Research rationale](../README.md) · [Registered jobs](../development_plan.json) · [Luna review](../luna_review.md)

## Run on Kaggle

1. Import the IPYNB into a new Kaggle notebook. Select a GPU accelerator, preferably two T4s. Internet and input datasets are unnecessary for a fresh run. The notebook contains the Python sources, X6 task generators, plan, saved X2 verdict fixture and Palantiri package. It uses the installed PyTorch and NumPy.
2. Use **Run All**. The default FULL setting runs the platform checks and a reduced four-update wiring sweep first. The independent GPU workers then process the registered plan. The two workers have disjoint job lists. With one GPU the runner uses one worker. To test installation alone, change MODE to SMOKE. Smoke can use CPU.
3. Keep the **MAGNETO_192_FULL.zip**, its SHA-256 sidecar, and **MAGNETO_192_SUMMARY.zip** from the working directory. The similarly named SMOKE files contain test data. Check STATUS.json inside the full or summary ZIP. The expected totals are 192 completed jobs, zero pending and 54 comparisons. A PARTIAL archive includes a pending list. Keep the full archive for recovery.
4. The default 660-minute budget starts at the owner controls, including all checks. At minute 625 workers stop accepting jobs. At 635 the supervisor terminates remaining workers to reserve 25 minutes for cold scoring and export. Export duration depends on the hardware. A finished run exits immediately. Shorter budgets scale the reserves down. A single session is not guaranteed. For a subsequent session, attach the previous full ZIP as a Kaggle input and set RESUME to its mounted ZIP path. Use the same notebook, device configuration, CUDA and torch versions. A ZIP that Kaggle automatically unpacks must be supplied as an intact file, for example inside another archive.

Completed jobs are verified against their file digests and exact registered identities. Every 128 updates the runner saves optimizer, model, random streams, cursor, curve and task state in a new checkpoint directory. An interrupted fit resumes at the newest complete cursor or its initial seed if none exists. Only use your own trusted archives. Checkpoint verification detects corruption and does not authenticate the producer. An abrupt VM loss before export can lose work. A failed worker stops new dispatch and preserves the error under STOP.json. Use a fresh output directory after fixing a failed run. Keep the original evidence.

## Upstream versions and launch checks

The [lineage review](lineage_update.md) explains which evidence transfers. Full Git IDs live in notebook metadata under `magneto_revisions` and in the archive's identity.json. The notebook carries separate pins for each source.

| Branch | Commit | Applied here |
|---|---|---|
| palantiri | fedaea5f | Level 8 builder, doctor, shields, checkpoint providers, parity test, obligation ledger and archive verification |
| gauntlet-v3 | 0c74e1b6 | Independent Gauntlet package, v4 discovery, calibration of 28 testers, live checks and portable handoff |
| Elendril | b5f8426a | X6 source closure, grouped decoding and export reserve |
| hitchhiker | aa669b83 | Visible GPU admission receipt, split offline cells and crossed-query diagnostic adapted for the six-state GPU task |

`MAGNETO_LAUNCH.json` records the device and mode before startup. Dispatch interleaves blocks. Progress reports use measured job times, so the early projection can shift substantially. A partial run raises an error *after* export. Retrieve the ZIP from the working directory even if the final links cell is skipped.

## What runs

All 64 arm entries have seeds 7, 19 and 41. The full budget is 1,024 logical updates per trainable job. Twelve deterministic price and myopic controls are evaluation-only. That leaves 180 fits and 184,320 scheduled training updates. The fits use AdamW and batches of 16. E02 fits the finite tables directly. E04 adds weighted replay and E05 separately times a copy of its trained model on CUDA. Fixed policies have zero optimizer updates. This is an exploratory campaign. To preserve the requested full scope, later screens run even if an earlier scientific prediction fails. The qualification table keeps unsupported claims pending. Runtime failures stop the campaign.

| Block | Jobs | Primary score and controls |
|---|---:|---|
| [Acquisition](acquire.py) | 21 | Native S3 backbones, complete shuffled public clauses, held-out first-map parity, lengths 1/2/16/32. Both renderings must be correct. A tied executor receives a fixed token grammar. The RoPE-only bypass duplicates the RoPE reference intentionally for a null comparison. It is not another independent draw. |
| [E01](operators.py) | 21 | S9 program-token transformer and shared prefix operators. Measure mean length +1, +2 and alternating-operator accuracy. Record IID and readout diagnostics separately. Inverse adaptation restores canonical labels by construction. |
| E02 | 18 | S9 operator fits on four- and six-state worlds. Test single transitions and mixed fourth powers, parity and noisy singular products. The lift uses an explicit solve. The two-parity control receives the parity class. |
| E03 and reverse | 30 | Frozen and perturbed representations vs scratch. Transfer arms spend half the budget on the source task. Score final sign accuracy and sustained 85% crossings separately. Missing crossings remain censored. This tests two related subspace tasks in opposite orders. |
| [E04](memory_screen.py) | 27 | S20 HexBlockV8, four tasks and three switches. Mean task accuracy plus parent competence, drift, value quality, projected update leakage and 15% weighted reservoir replay. Expansion activates reserved capacity at the first switch. It tests the intervention separately from any learned expansion trigger. |
| E05 | 15 | S20 readout, horizon 32 to 64/128. Joint accuracy on 33-key reverse order and pointer-following deletion/rewrite. Sparse cache uses measured rank. FP16 timing on a separate copy requires a T4 for the speed gate. |
| [E06 and larger](decision.py) | 48 | Mean realized normalized utility over 96 reliability reversals. Separate 96 cost swaps, unit invariance, fee waste, stationary and shifted revision. S9/S20 here change estimator bank size, simulation budget and MLP width. The factored controller remains a two-parameter calibrator with explicit planning. |
| [X6](historical_graft.py) | 12 | Pinned X4 R-Ref S20 with parent, ARCT graft, null donor and dense control. Four microbatches of four examples per update. Joint typed byte match over 22 families × 16 groups × four views. The donor-off pass removes the intervention. The supporting score counts correct ANSWER views and regret is the view error fraction. They are diagnostics, distinct from executing the historical tool environment. |

## Additional evidence

* Acquisition depth-two cases store a separate `crossed` record. Read the four entries as original, start +1, first-hop rewired, then both. Using maps 1 and 2, the rewire rotates first-map input indices by two modulo six. The four distinct targets come from the oracle. Compare `crossed_joint` with `crossed_copy_joint` for last-row copying. This secondary test leaves the registered primary score unchanged.
* Read `obligation_ledger.json` for missing jobs and evidence by block. Check `decision_diagnostics.json` for decision regret and error slices by panel, view and step. These are exploratory summaries.
* For external evaluation, extract the graft seed 7 job's `GAUNTLET_X6_HANDOFF.zip` from the full ZIP. Its loader includes the X6 runtime and the checkpoint digest. Evaluate separately on the pinned Gauntlet branch. Tiny untrained probes can fail the byte-output handshake. The handoff alone establishes no model capability.

## Evidence and boundaries

[run.py](run.py) invokes Palantiri's bridge and archive verifier. [preflight.py](preflight.py) checks exact prompting, deliberate ambiguity, scan gradients and outputs, adversarial SVD guards and the X2 schema on 80 archived verdicts. It does not rerun historical X2 training. The sweep exercises reduced networks, four steps and smaller panels. Use the ordinary FULL mode to estimate effects.

* Stage 0 uses a numeric callable around each task and fails fast. The acquisition block additionally exposes the data split and loss, weighting and gradient accumulation probes. Unsupported byte-language, generic gradient and other inapplicable tests are retained as such. Training hooks record which parameters receive gradients. Stage 1 rechecks live parameter immutability and numeric batch consistency. Numeric prompt projections exercise transport only. Use the native held-out task cases for competence.
* The campaign performs a development audit. Sealed Gauntlet Stage 2 remains closed. A fresh process verifies per-job artifacts, recomputes primary outcomes from saved decisions and checks paired IDs. It does not claim a fresh inference replication. The [screening rules](qualification.py) report exploratory gates per seed. Cold case replay, training completion and scientific confirmation are separate fields. No private nominations are made.
* Each job stores cases, metrics, timing, curves and CPU state. Learned jobs add gradient and stage receipts. Compare contrasts.json, metrics.json and development_gates.json. The 10,000 bootstrap draws resample three seed effects. For E06 a second interval resamples shared pairs after averaging fits. Small seed counts preclude strong population claims.
* The original protocol digest identifies the job layout, not a frozen independent confirmation protocol. New public data, backbone choices, controls and thresholds are implemented in the pinned source. No comparison pools the old Kaggle numbers with these results.

## Verify a download

Keep the archive and its .sha256 sibling together. From this repository run the following command with the appropriate path.

~~~powershell
python -B research/magneto-validation/verify_192.py MAGNETO_192_FULL.zip
~~~

The [independent archive checker](../verify_192.py) uses the Python standard library. It checks the registered identities, job inventory, individual evidence hashes, reported update counts, duplicate cases, adapter errors and comparison scope. See the [CPU smoke receipt](../smoke_192.json) for the published notebook. Run the notebook to produce full-budget evidence.

## Rebuild and provenance

Use an anra-hexcore checkout at the notebook metadata field planthir_source_commit, the four Git objects listed in magneto_revisions, and a separate Palantiri checkout at fedaea5f79a4b401cb8b65efaa6896f319e763ec. Run the following from the Hexcore root with Python 3.11, PyTorch and NumPy.

~~~powershell
python -B research/magneto-validation/campaign/build.py $platform
~~~

[build.py](build.py) uses the Palantiri notebook builder, replaces the network checkout with a SHA-256 checked offline snapshot, then verifies serialized notebook bytes. [x6_source.py](x6_source.py) isolates historical imports and includes only the runtime dependencies used by this trial. X6 supplies its own public generation bounds. Unused registry supplements are excluded. The platform checkout remains unchanged. For local testing, set PYTHONPATH to the unpacked notebook snapshot containing anra_v5, gauntlet and x6vend. Run `python -B research/magneto-validation/test_resume_11.py` from the repository root. It compares one interrupted four-update fit per block with an uninterrupted CPU fit.

**PALANTIRI_FEEDBACK** — At this revision the I02 and I03 numeric path attempts to parse an ANSWER-prefixed string as a float. The runner uses the supported tester overrides to retain numeric parity and truncation checks on numeric gold. Regression case: run a numeric readout against the first eight compositional examples and assert no conversion error. The offline shield also requires tools/elendril_v6_export.py. That dependency is explicitly packed.
