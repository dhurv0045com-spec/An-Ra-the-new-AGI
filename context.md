# Hitchhiker research handoff

## V8-Y11 dual T4 owner results | 2026-12-26

**4/4 S50 fits completed.** [Detailed owner report](Experiment%20Result/Avendi-V8-Y11/owner-run/RESULTS.md) | [Metrics and provenance](Experiment%20Result/Avendi-V8-Y11/owner-run/METRICS.json) | [Run All notebook](notebooks/AVENDI_Y11_T4X2.ipynb) | [Design and recovery](research/avendi/AVENDI_Y11_T4X2.md)

The primary direct-composition screen failed on both seeds. At 12 hops the induction models answered 5/256 and 8/256 questions correctly in one pass. Repeating one-step queries with the previous prediction raised those counts to 230/256 and 256/256. The loop supplied the step count. Independent confirmation remains open.

No training jobs remain. Preserve the four weights outside Git. Recheck serial versus batched predictions before interpreting Gauntlet scores. Test context length and edge position separately, then compare feedback with equal-compute controls on fresh graphs. No promotion.

## V8-Y10 owner results | 2026-12-17

**152/152 fits completed.** [Detailed owner report](Experiment%20Result/Avendi-V8-Y10/owner-run/RESULTS.md) · [Per-seed metrics and verification](Experiment%20Result/Avendi-V8-Y10/owner-run/METRICS.json)

Final-state supervision scored 62.76% on register confirmation, versus 62.04% for every-step supervision and 28.08% for answer-only training. Both aligned state objectives reached 100% on graphs. The primary superiority claim failed. Register swap controls and confirmation bookkeeping remain unresolved.

The run used source `2072717a` with 121,856 updates, including 24 interface-transfer fits. The earlier 128-fit release at `fb62c975` has different scope. Check the embedded source before using the [notebook](notebooks/AVENDI_V8_Y10_T4X2.ipynb) or [plan](research/avendi/AVENDI_V8_Y10_PLAN.md) for replication.

Start with the report and preserve the original ledger. Verify the two evidence digests before passing scores.json and REPLAY.json into a separate ledger audit. A_SWAP exceeded the sham damage threshold. No promotion or independent replication is established. Use final-vector as the next reference, test first-error supervision and check recovery oracle headroom before freezing a new margin. Keep Y9 and Y10 artifacts separate.

## V8-Y9 owner results | 2026-12-15

**198/207 jobs completed. Sealed confirmation did not run.** [Owner report](Experiment%20Result/Avendi-V8-Y9/owner-run/RESULTS.md) and [metrics](Experiment%20Result/Avendi-V8-Y9/owner-run/METRICS.json).

At width 3,091, lowering the learning rate or using cosine addressing raised development family accuracy from 3.1% to 100%. Staged training scored 93.4% versus 53.6% for shuffled tiers. Every growth donor started at zero complete-family accuracy, leaving retention unresolved.

Next, reproduce six FP16 mask failures and three relation-index failures on GPU. The source pin is `110e6b7e`. Preserve the original archive separately. Validate the patched protocol before reusing results and report sealed evaluation separately. For curriculum replication, shuffle fixed batches. For control, measure final task success after restart.

## V8-Y8B owner results · 2026-12-13

**465/465 jobs completed on Kaggle T4 ×2.** All registered jobs finished with zero failures, blocks or gates. No continuation is needed. The [detailed report](Experiment%20Result/Avendi-V8-Y8B/owner-run/RESULTS.md) and [verified counts and hashes](Experiment%20Result/Avendi-V8-Y8B/owner-run/verified.json) document Y8B.

| Categorical model | Confirmation | Transfer |
| --- | ---: | ---: |
| Small, 25,232 parameters | 384/384 | 384/384 |
| Large, 19,310,037 parameters trained from scratch with the original recipe | 16/384 | 11/384 |
| Large, expanded from the trained small model | 384/384 | 384/384 |

Each count pools three seeds with 128 graph families each. A family passes only when all eight versions are correct. **Expansion preserved the small model’s solution.** On the separate typed capacity test the small model won 182/384 to 133/384. The larger model lost on every seed.

### Reconstruct the run

* The notebook release was `41de50d2`. It ran [source c5c25f9d](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/tree/c5c25f9dbcb334c9eba92f54052da9fcbd1f5ea0/experiments/avendi_y8b). The [protocol](research/avendi/Y8B_RECONSTRUCTION.md) identifies the historical plan. The separate 393-job input-free mode has no results from this run.
* The two extracted folders were `AVENDI_Y8_FULL` and `AVENDI_Y7_Y4_Y5_FULL`. Both verified. Standalone Y4 was absent and affects only optional comparisons. The foundation pack contains historical parents. Preserve RUN_FULL privately for new checkpoint inference. The supplied evidence omits 372 weight files.
* From the repository root run `python tools/verify_y8b_owner_run.py "<archive-directory>"` with Python 3.11 or later. Use the exact three names and digests in verified.json. The verifier checks receipts, panel matching, public graph walks, 186 development sets, 42 held-out sets and the two post-hoc program controls. It does not rerun trained models.
* The lock opened after 465 completions. Keep the 43,008 held-out predictions as historical evidence. Use fresh seeds and panels for the next decision. The earlier [CPU qualification](research/avendi/Y8B_QUALIFICATION.md) and [frozen audit](Experiment%20Result/Avendi-V8-Y8B/RESULTS.md) describe earlier stages.

### What to test next

1. **Separate training stability from capacity.** Native development totals at widths 96, 192, 384, 768, 1536 and 3091 were 384, 384, 384, 307, 181 and 10 out of 384. The expanded model began at perfect development accuracy. Its parent already had 8,192 presentations. A deterministic tie-break selected it over fresh repairs. Do not count the tied repairs as confirmed.
2. **Preregister the four fresh comparisons.** Cross native and fixed-gain cosine addressing with learning rates 0.001 and 0.0001. Keep exposures matched. Score every arm on new families. Log first-edge rank, entropy and per-hop state drift. Naive normalization had perfect measured first-edge rank but zero complete families. The attention distribution was too diffuse for reliable traversal.
3. **Require a harder capacity win.** Compare widths 96 and 3091 on matched typed tasks. Shuffle the same curriculum examples to isolate order. Small curriculum reached 2,151/2,304 development families. The locked capacity result above concerns the joint scorer, a different comparison.
4. **Repair evaluation before claiming program learning.** An initial queried bit XOR register f scored 211/384 while local supervision scored 151/384. Randomize the final operation and include the shortcut and an interpreter oracle. Add an explicit absent-memory output before interpreting the relevant-deletion failure.
5. **Investigate transfer.** Relation binding dropped from 93.4% on long familiar syntax to 1.6% on long unseen syntax. Separate parser errors from executor errors. Measure new-context acquisition alongside forgetting because freezing left both newest contexts at zero.

The [owner report](Experiment%20Result/Avendi-V8-Y8B/owner-run/RESULTS.md) contains per-seed results, control comparisons, statistical limits and the recommended experiment. No new training or rerun is implied by this handoff.

## Earlier campaigns and historical plans

The dated entries below preserve previous decisions. References to upcoming runs apply to their original dates.

**2026-11-27.** [Y5 foundation campaign](research/avendi/Y5_FOUNDATION.md) and [owner readiness and launch](research/avendi/Y5_READINESS.md).

**2026-11-25.** **Avendi V8-Y4 Level-7 readiness:** [Avendi V8-Y4 specification](research/avendi/GEMINI_AVENDI_V8_Y4.md), `experiments/avendi_y4/`, and [notebooks/AVENDI_V8_Y4_T4X2.ipynb](notebooks/AVENDI_V8_Y4_T4X2.ipynb) are synced onto **Planthir / Palantiri Level 7 (`PLANTHIR_LEVEL = 7`)** with non-throwing unconstrained byte decoding (`UTF8.decode_lossy`), FP32 attention masking before `-1e9` across `AvendiY4ByteModel` and all 3 `Y4TypedCompositionModel` architectures, `OWNER_AUTHORIZED = True` + `try/except BaseException (CRASH_RECEIPT.json)/finally` `/kaggle/working` salvage mirroring, and CPU verification (`18 passed` across `test_avendi_y4.py` + `test_planthir_level7.py` + `test_planthir_two_agent_manuals.py`, `shield` `4/4`, `doctor` `GREEN_SIGNAL`); owner Kaggle 2×T4 FULL 126-job GPU execution remains pending.

**2026-11-21.** [Avendi Y3 partial GPU audit](Experiment%20Result/Avendi-V8-Y3/y3-partial-57of88/RESULTS.md) covers 57 of 88 jobs. The margin objective improved four-cell development accuracy at all three seeds, but missed the registered improvement and row-order qualification gates.

**Next owner campaign.** [Avendi V8-Y3 executable Gemini handoff](research/avendi/GEMINI_AVENDI_V8_Y3.md) specifies 50 scientific studies and 54 main training jobs. The plan generator and exact reference fixtures are implemented and CPU-tested. The Y3 learned plugin and owner notebook are pending.

**Latest owner results (2026-11-19).** [Avendi V8-Y2 frozen audit](Experiment%20Result/Avendi-V8-Y2/avendi-frozen-63c10bbd2f/RESULTS.md). All six Y1 S3 checkpoints were restored in the owner run. Every checkpoint solved 0/256 complete one-hop and 0/256 complete three-hop families. F00 seed 7 chose the last rendered value on 1,020/1,024 one-hop cases. The next diagnostic permutes row order on the same facts before P3 acquisition.

**Original protocol and CPU intake (2026-11-18, branch `hitchhiker`).** [Avendi V8-Y2 Registry](research/avendi/REGISTRY.json) (`design_sha256: 13f8f46c9065115b9bbdecb2884edba2ff88a3bf9e01cba2afd613739c344fbd`), [Y1 Discovery Register](research/avendi/Y1_DISCOVERY_REGISTER.md), [CPU P0 & frozen intake report](Experiment%20Result/Avendi-V8-Y2/avendi-frozen-0acbe87814/RESULTS.md), `anra_v5/elendril/avendi/{protocol,worlds,oracle,render,frozen,metrics,objectives,transition,correction,module}.py`, `tools/{avendi_campaign,build_avendi_notebook,analyze_avendi}.py`, and [AVENDI_V8_Y2_T4X2.ipynb](notebooks/AVENDI_V8_Y2_T4X2.ipynb) are implemented and CPU-qualified.

**Earlier Y1 results (2026-11-18).** [V8-Y1 audited results](Experiment%20Result/V8-Y1/y1-all-9c80885013/RESULTS.md). Replayed 464,880 recorded episodes from 39 prediction jobs; no outcome mismatches, and the failed T1 gate reproduces. The 12-run S3 screen found no winner; the six-run S20 follow-up did not establish a capacity benefit. New fixture audits expose a perfect timestamp-rank shortcut and terminal-answer placement after queries. Repair those controls before interpreting new gains. Full Y1 checkpoint restoration remains unverified; source, evidence limits and next diagnostic are in the report. Earlier prospective text below is historical where superseded.

**Latest prospective protocol (2026-11-16, branch `hitchhiker`):** [V8-Y1 Registry](research/v8-y1/REGISTRY.json) (`3809785b27aa4feca1c0abfc8c81e9ed6dd69e48ff3c4bc0093481a647322cac`), [Checkpoint Intake](research/v8-y1/CHECKPOINT_INTAKE.json), `anra_v5/elendril/y1_{protocol,data,diagnostics,training,evaluation}.py`, `tools/elendril_y1_{campaign,worker,export}.py`, `tools/analyze_elendril_y1_results.py`, and [ELENDRIL_V8_Y1_KAGGLE_T4X2.ipynb](notebooks/ELENDRIL_V8_Y1_KAGGLE_T4X2.ipynb) (`PHASE = "auto"` -> `"all"` single-session `diagnose -> core -> followup` with milestone exports and 2-generation checkpoint pruning) are implemented on baseline `64ed23a433ebb1ce2f620e0db8dcc24f4d8c23be` (with historical Hitchhiker Stage 1 S3 weights from `6859904a02c8083c4a0ab320c9c4a511899f73e4`; historical S20 low-lr weights marked `NOT_AVAILABLE`).

**Prior owner results (2026-11-15):** [Stage 1 S3 results](Experiment%20Result/Hitchhiker/hh-stage1-4bfe3a806e3b/RESULTS.md) completed all 15 jobs; no intervention passed the screen. C seed 7’s apparent four-hop success follows a last-fact positional shortcut on the tested row-order cohort. Stage 0 and follow-up/scale training remain unexecuted; checkpoint restore and final dual-export completion are not certified from the analysis-only ZIP. Earlier future-tense planning below is historical and superseded where it conflicts with these results.

Updated: 2026-11-16. Branch: `hitchhiker`.

## Purpose and requested workflow

The user proposed mechanisms A–H for compact cognitive generalization and asked for a technical, evidence-producing experiment design before implementation. The first deliverable is complete: [conclusion and experiment design](research/hitchhiker/CONCLUSION_AND_EXPERIMENT_DESIGN.md). The [original supplied proposal](research/hitchhiker/USER_ARCHITECTURAL_PROPOSAL.md) is preserved byte-for-byte, with its hypotheses and reported numbers unchanged.

The documentation deliverable established the reviewed design ([conclusion and experiment design](research/hitchhiker/CONCLUSION_AND_EXPERIMENT_DESIGN.md)) alongside the [original supplied proposal](research/hitchhiker/USER_ARCHITECTURAL_PROPOSAL.md). The full Hitchhiker harness and Kaggle T4x2 campaign tooling — 7-factor counterfactual suite + structural holdouts, 4 health probes, Stage 0 raw/availability/grammar 260-way logit diagnostics & evidence sidecar packaging, deterministic static vs fresh/relabeled Stage 1–3 streams & trainer, episode-level fail-closed statistical gates, isolated 2-GPU worker/coordinator, dual verified bundle export/restore, and source-pinned notebook generator — are implemented and CPU-mechanically verified locally. Stage 1 S3 ran on the owner GPUs; Stage 0 and Stage 2–3 executions remain pending, and final dual-export completion is not certified.

## Source identities

| Item | Identity |
|---|---|
| Branch base, from `Elendril` | `2affffb806b7f73b00bc21aa90538019f37ce904` |
| Audited V7.17 ancestor (merged on `hitchhiker`) | `0c9cb284d2c8c949e17ac342959c6f2bf351bd30` |
| Merged pre-fix `hitchhiker` tip | `6a8d58caba692a1e79613aa22e0db597a603022e` |
| Recorded V7.17 optimization run source | `724af4cb508173e0eb3f4397d5dcb4a42a66712f` |
| Recorded V7.17 optimization run | `f443d3f4141b4163bbc130d46ebd7395` |

The audited V7.17 source (`0c9cb284d2c8c949e17ac342959c6f2bf351bd30`) is committed on `hitchhiker` and bound in `anra_v5/elendril/hitchhiker_protocol.py`. Existing V6/V7 documents retain their historical context.

The audited [V7.17 result report](https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI/blob/0c9cb284d2c8c949e17ac342959c6f2bf351bd30/Experiment%20Result/V7.17/f443d3f4141b4163bbc130d46ebd7395/RESULTS.md) records earlier execution and replay. This document does not claim those experiments were run again for Hitchhiker.

## Findings that govern implementation

1. Lower LR improved mean confirmation from 62.80% to 84.52%, but novel one-hop and three-hop remained 0/48 pooled seed/case observations. These are three seeds on shared worlds, not 48 independent worlds.
2. UTF8 is a byte tokenizer. Novel aliases do not allocate new entity embedding rows. Formatting, sequence length, positions, and task wording are competing explanations.
3. Training randomizes entity associations across worlds, then repeats a fixed corpus. Freshness is testable, but static global entity-to-answer lookup is not an established generator defect.
4. Chain diagnostics jointly change wording, timestamps, distractors, and row order. Matched counterfactuals are needed to isolate causes.
5. Full grammar decoding already failed to rescue lower-LR three-hop results. An availability-only mask is a separately attributed diagnostic, not a demonstrated solution.
6. The six unrun representation jobs are baseline versus row reversal at 3e-4, not slot or binding training. Amendments need new protocol identities.
7. Registered model scales are S3, S8, S20. A new S9 requires an explicit architecture and parameter receipt.
8. External canonicalization, action masks, and algorithmic verification must remain distinguishable from learned representation formation.

## Next execution sequence

1. Integrate the reviewed implementation and establish source/protocol provenance.
2. Locate and verify original frozen checkpoints. The committed report says weights were absent from the supplied analysis ZIP; availability of the external FULL archive remains unestablished here.
3. Run matched frozen-checkpoint diagnostics with raw, availability-only, and existing grammar decoders. Log complete first-byte distributions and complete outcomes.
4. Register a five-arm S3 screen across seeds 7, 19, 41: static baseline, fresh worlds, entity relabeling, fresh-plus-relabeling, and targeted availability/task-coverage supervision. Total: 15 runs.
5. Add justified interaction and slot-control experiments; promote the selected recipe to matched S8/S20 comparisons. Keep recurrent reasoning and associative-memory changes as subsequent attributable experiments.
6. Evaluate fresh confirmation worlds, causal answer changes, renaming consistency, distractors, revisions, missing bridges, and independently acquired retention/transfer. Publish failures and inconclusive outcomes as well as successes.

The full design specifies proposed thresholds, compute matching, uncertainty, falsifiers, and an implementation prompt. Freeze final counts and criteria before new runs. Passing engineering tests does not establish cognition.

## Current handoff state (AN-RA V8-Y1)

- Complete (code, registry, orchestration, tests): `anra_v5/elendril/y1_{protocol,data,diagnostics,training,evaluation}.py`, `research/v8-y1/{REGISTRY.json,CHECKPOINT_INTAKE.json}`, `tools/elendril_y1_{campaign,worker,export}.py`, `tools/analyze_elendril_y1_results.py`, `tools/build_elendril_y1_notebook.py`, `notebooks/ELENDRIL_V8_Y1_KAGGLE_T4X2.ipynb`, and `tests/test_elendril_y1_{data,diagnostics,training,campaign,export}.py`.
- Verified locally (CPU only): `tests/test_elendril_y1_*.py` (`11 passed in 214.71s`, including real `ELENDRIL_HITCHHIKER_FULL.zip` verification and `S3-C-s7` checkpoint restoration, D0/D1 260-way `.npz` binary logit sidecars, optional D2 L2=1 probe/patching, Group-CE gradient equivalence, cumulative budgets, 5 MiB SUMMARY enforcement, and CPU canary E2E + offline replay) and focused existing checkpoint/export/cloud/foundation tests (`89 passed, 1 skipped in 13.67s`).
- Kaggle T4x2 staged execution (`notebooks/ELENDRIL_V8_Y1_KAGGLE_T4X2.ipynb`, default `PHASE="auto"` -> `diagnose` when verified `ELENDRIL_HITCHHIKER_FULL.zip` is mounted under `/kaggle/input/`, failing closed if absent):
  - `diagnose` (90m ceiling): `--phase diagnose --checkpoint-archive <ELENDRIL_HITCHHIKER_FULL.zip>` (emits compact `SUMMARY.zip` + `EVIDENCE.zip`).
  - `core` (360m cumulative ceiling): `--phase core --owner-enabled` (+ `--handoff-archive <diagnose-EVIDENCE/SUMMARY.zip>`, runs `T0` + seed-balanced 12-job `T1` + locked `T2` + `T3` bottleneck admission -> emits `SUMMARY.zip`, `EVIDENCE.zip`, `FULL.zip`, and external `FINAL_STATUS.json`).
  - `followup` (240m cumulative ceiling): `--phase followup --owner-enabled --handoff-archive <core-FULL.zip> --selection-receipt <selection_receipt.json>` (admits `targeted_group_ce` or `capacity_s20` or `DEFERRED`).
- Pending (not yet executed): physical Kaggle T4x2 GPU qualification, `diagnose` D0/D1 across all 15 restored historical S3 checkpoints, `core` T0/T1/T2 training/confirmation, and conditional `followup` T3. No capability promotion is claimed.
