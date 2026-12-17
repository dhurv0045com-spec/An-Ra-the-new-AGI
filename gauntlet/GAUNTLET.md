# GAUNTLET — Permanent Scientific Constitution (`GAUNTLET_VERSION = 2.0.0`, `GAUNTLET_V4_VERSION = 4.0.0`)

## GAUNTLET v4.0 live-GPU engine (`gauntlet/v4/`)

v4.0 is the lean evaluation path for trained models while they are still hot in GPU memory, and for any checkpoint bundle. It does not replace the v2 registry (archives, datasets, algorithms, branch diffs) or the v3 knowledge-extraction engine. It adds, under the same independence rules:

1. **28 curated testers in 3 stages.** Stage 0 pre-train (`H01`, `D01`-`D04`, `L01`-`L03`, `A01`-`A02`), Stage 1 live checkpoint (`I01`-`I03`, `A03`-`A04`, `C01`-`C07`, `E01`-`E02`), Stage 2 campaign (`G01`-`G04`).
2. **Strict 4-state accounting.** Every registered tester appears in every report as `PASS`, `FAIL`, `NOT_APPLICABLE` or `ADAPTER_ERROR`. `FAIL` carries a structured `root_cause` (`code`, `subsystem`, `detail`, `next_action`). `ADAPTER_ERROR` marks wiring, device, schema, non-finite or OOM faults. A format or wiring mismatch is never reported as zero capability. Each tester is crash- and OOM-isolated.
3. **Typed `IOContract` and handshake.** `byte_lm`, `choice_scorer`, `action_policy` and `numeric_readout` interfaces are validated by a 3-probe handshake (`H01`) before any scoring. The strict parser rejects substring answers (`ANSWER:10` is not `ANSWER:1`) and detects truncation.
4. **Task logic is separate from prompt rendering.** `C07` compares the native renderer (`compact_kv_v2`) with an unseen one (`unseen_prose_v2`), so native-format capability and format transfer are different measurements.
5. **Self-calibrated judge.** `python -m gauntlet calibrate-v4` must report `28/28`: each tester passes an oracle or sound subject, fails a defective subject with the right `root_cause.code`, and raises `ADAPTER_ERROR` on a malformed one. A tester that cannot be calibrated is not a valid instrument.
6. **Universal checkpoint bundle.** `EVALUATION_HANDOFF_MANIFEST.json` (`gauntlet-handoff-manifest-v1`) with checkpoint SHA-256 verification and optional `model_snapshot/` replaces per-experiment adapters (`python -m gauntlet eval-bundle`).
7. **Owner scorecard.** `GAUNTLET_GPU_SCORECARD.md` / `.json` (`gauntlet-gpu-scorecard-v4`) and an optional append-only `GAUNTLET_LEADERBOARD.jsonl`.

Independence is unchanged: the judge never weakens a scoring rule to help a model pass, and Palantiri owns orchestration while GAUNTLET owns measurement. CPU hosts report `GPU_RUNTIME_UNMEASURED_ON_CPU_HOST`; TPU-trained models are evaluated on a CPU mirror and carry `training_metadata["accelerator"]`. Exact API, schemas and the TPU contract: [`docs/PALANTIRI_V4_GPU_HANDOFF_SPEC.md`](docs/PALANTIRI_V4_GPU_HANDOFF_SPEC.md). Operating procedure: [`AGENT.md`](AGENT.md).

## Reading scorer 2.1 results

The registry API remains 2.0.0. Scorer 2.1 and scorecard 2.1.0 are a new evidence boundary. Use the producing commit for older archives. Run the same weights on both versions before attributing a score shift to learning. [Operator commands](AGENT.md) and [public validation report](../Experiment%20Result/Gauntlet/V2_1_PUBLIC/REPORT.md) describe the current contract.

Separate the decisions. Verification checks bundle consistency and recorded predictions. Qualification covers test execution. Review eligibility also checks evidence coverage, panel quality and provenance. Scientific promotion requires a separate decision. Profile rankability describes the budget. A scorecard can still be unrankable under that budget.

The `transfer_v1` public diagnostic has 16 underlying problems per family at standard settings. Each has two evidence states in two renderers. Half the problems require a response change. Half require the same answer. Families test 4–6 edge graph traversal, key-specific overwrites and deletion, dictionary composition, and decisions across information-price thresholds. The sensor task evaluates the first action under known utilities. Neither that task nor the public panel demonstrates interactive learning. Keep these scores separate from the historical macro.

Report marginal and all-views accuracy together. Use the latter for paired parent McNemar tests with Holm adjustment across candidates. Renderer-specific pairs in the change tables are descriptive. Paired family and seed bootstraps answer different questions. A seed interval is withheld below three pairs. Frozen public panels cannot establish unseen-world transfer. Publicly reconstructable confirmation seeds provide access accounting only. A confidential evaluation requires independently held cases.

## 1. Mission
GAUNTLET is an independent, permanent, versioned scientific measuring instrument for AN-RA research across Elendril, HEXCORE, Hitchhiker, and Palantiri Level-8 (`anra_v5.planthir`). It is NOT an experimental X-series branch, NOT a training campaign, and NOT an adaptive hyperparameter tuner. Its purpose is to judge architectures, learning algorithms, datasets, frozen checkpoints, complete models, experiment archives, and branch diffs against an invariant scoring contract (`67` versioned testers across 7 categories and `9` explicit `0–100` rating profiles) and return:
1. Reproducible numerical measurements with uncertainty bounds.
2. Verified raw prediction and artifact custody (`SealedPanelCustody` + `EVIDENCE.jsonl`).
3. Evidence-backed fault diagnoses with structured routing (`target_layer`, `blocking`, `action_code`, `numerical_evidence`, `confidence`) that explicitly separate confirmed defects from unresolved causes.
4. The smallest discriminating next test worth running, or a schema-valid `T4ExperimentProposal` (`backend_id="v8"`, `canary=True`).

## 2. Separation of Responsibilities: Gauntlet vs Palantiri
- **Palantiri (`anra_v5.palantiri` / `anra_v5.planthir`)** is the experiment execution, instrumentation, custody (`ConfirmLock`), checkpoint-store (`CheckpointCatalog`), statistical tooling (`bootstrap_paired_families`, `holm_bonferroni_adjust`), and multi-GPU training orchestration platform.
- **Gauntlet (`gauntlet/`)** is the stable `67`-tester registry, Kahn/heapq topological test selector (`TestPlanner`), adapter layer (`TorchByteModelAdapter`, `CheckpointArtifactAdapter`, `DatasetAdapter`, `PalantiriPolicyAdapter`, `ObjectiveAlgorithmAdapter`, with `SubjectAdapter.with_checkpoint(...)`), invariant panel suite (`build_external_panel(...)`), `9`-profile scorecard, diagnostic graph, X8 archive auditor (`audit-x8`), and independent read-only cold verifier (`verify_run(..., write_receipt=False)`).
- Gauntlet reuses Palantiri Level-7 and Level-8 primitives (`detect_truth_leaks`, `score_typed_output`, `decode_generated_bytes`, `validate_byte_decoder_resilience`, `validate_fp16_autocast_forward_backward`, `validate_end_to_end_lifecycle`, `verify_split_disjointness`, `exact_mcnemar_test`, `holm_bonferroni_adjust`, `bootstrap_paired_families`, `ConfirmLock`, `CheckpointCatalog`, `audit_matched_exposure`, `dump_json_safe`, `measure_process_memory_bytes`, `init_spec_template`, `synthesize_scientific_interpretation`) without duplicating them.
- Gauntlet runs standalone via `python -m gauntlet ...` and never requires an active training campaign.

## 3. Five Execution Tiers (Strict Cost & Mutability Policy)
| Tier | Mutability | Permitted Work | Forbidden Work |
|---|---|---|---|
| **T0** | Read-only | Static manifests, schema, leakage, duplicates, lineage, hash & cold-rescore checks | Forward/backward passes, weight modification, training |
| **T1** | Disposable tiny tensors | Deterministic analytic/math fixtures, exact oracle checks, tiny forward/backward gradient & FP16 checks | Training S20/S50 models; mutating subject checkpoints |
| **T2** | Frozen weights | Load checkpoint once, run batched inference once into `EvaluatedContext`, score `C01`–`C14`, run frozen interventions | Updating checkpoint weights (verified via pre/post SHA-256) |
| **T3** | Isolated clone only | Opt-in bounded micro-adaptation (`<= budget.max_updates`), pre/post retention probes (`L09`, `L10`, `C13` Mode 3) | Mixing T3 scores with frozen T2 scores; mutating original weights |
| **T4** | Matched scientific training | Preregistered `T4ExperimentProposal` or owner-authorized Palantiri run | Silent auto-escalation from T0–T3 to T4 |

## 4. Profiles & Rankability Law
- **`smoke` / `canary`**: sub-10s CPU CI / preflight subset (`smoke_canary_v1`, 4 families × 4 views = 16 cases, still `verified == True` & `weights_mutated == False`), explicitly `rankable=False`.
- **`quick`**: fast triage (`parents_per_family=1`), explicitly `rankable=False`. Never cite `quick`, `smoke`, or `canary` as a leaderboard rank.
- **`standard`**: stable comparable anchor (`parents_per_family=2`, `rankable=True`). Default for cross-checkpoint comparison.
- **`deep`**: full diagnostics, challenge probes, interventions, and opt-in T3 (`parents_per_family=4`, `rankable=True`).
- **`research`**: emits preregistered `T4ExperimentProposal` specs alongside `deep` checks (`owner_authorization_required=True`).

## 5. Panel Classes, Custom External Panels & Leakage Control
1. **`public_anchor_v1`**: reproducible developer anchor spanning all 22 historical Elendril families (`X01`–`X12`, `C01`–`C10`) with 4 views per parent (`base/edit` x `compact_kv_v1/structured_prose_v1`). Disjoint from X4–X7B training seeds.
2. **`smoke_canary_v1`**: fast 4-family (`SMOKE_FAMILIES`) 16-case subset for `smoke` / `canary` CPU CI profiles.
3. **`sealed_confirm_v1`**: separate seed epoch (`900001`), protected by `SealedPanelCustody` (`ConfirmLock` + `SEALED_ACCESS_LOG.jsonl`). Blocks incomplete cohorts (`PENDING_CONFIRMATION`) and flags repeated opens (`SEALED_REPEATED_ACCESS`). Never commit sealed gold answers into training corpora.
4. **`challenge_probe_v1`**: rotating disjoint diagnostic probes (`CH01`–`CH05`) targeting operator identifiability, final-row traps, absent-from-input computation, memory override, and open-world metacognition gaps.
5. **Custom External Panels (`build_external_panel(panel_id, cases)`):** wraps domain-specific `GauntletCase` or dict rows (eagerly validating `value_kind in {"exact", "tokens", "grid", "rational_unit"}`) into a hash-verified `PanelManifest` eligible for native `verify_run`, `Scorecard`, and `rating_profiles`.

## 6. Scoring, 9 Rating Profiles & Comparability Contract
- **67 -> 73 Permanent Testers (`GAUNTLET_ENGINE_VERSION = 3.0.0`, preserving `GAUNTLET_VERSION = 2.0.0`):** Integrity (`I01`–`I09`), Data (`D01`–`D12`), Architecture (`A01`–`A18`), Algorithm (`L01`–`L11`), Cognition (`C01`–`C16`), Integration (`G01`–`G03`), and Efficiency (`E01`–`E04`). Includes Gen C-V5/V6/V7 mechanisms (`A14`–`A17`, `D11`, `C14`) AND promoted Gen C-V8/V9 HEXCORE `D20`–`D23` / `HX14`–`HX19` permanent testers (`I09` D23 effective sample size & duplicate-hash guard, `D12` semigroup catalyst identifiability barrier, `A18` policy observability guard, `L11` two-class stopping balance & `N08` weight cancellation guard, `C15` 2-sensor Bellman active information acquisition, and `C16` unbounded LIFO stack & shuffled multi-hop graph memory).
- **9 Separate `0–100` Rating Profiles (`Scorecard.rating_profiles`):** `architecture_quality`, `algorithm_quality`, `data_quality`, `cognitive_capabilities`, `generalization`, `memory_and_adaptation`, `integration_quality`, `computational_efficiency`, and `engineering_integrity`. Unmeasured profiles stay `None` (`UNKNOWN_UNMEASURED`) — never coerced to `0.0`.
- **X8 Regression Guarantees:** Strict typed parsing rejects dict-stringification and substring false positives (`ANSWER:10` vs `ANSWER:1`, `I04`); actual training-stream overlap against held-out splits fails even when declared catalogs look disjoint (`D10`); unpaired ablations & evaluator truncation are blocked (`I07`); unmatched S20/S50 exposure arms fail (`I08`); and disconnected stopping controllers are caught (`A13`).
- **No renormalization after missing tests:** Missing or blocked tests remain `NOT_RUN_BUDGET`, `NOT_RUN_UNSUPPORTED`, `NOT_RUN_TIER_CAP`, `SEALED_REPEATED_ACCESS`, or `BLOCKED_MISSING_ARTIFACT`.
- **Integrity gate:** Hard failures in `I01`–`I04` automatically mark dependent learned cognition/integration tests `INVALID_INSTRUMENT`.
- **Comparability law (`gauntlet compare --require-compatible` & `compare_cohorts`):** Runs are comparable ONLY when `gauntlet_version`, `scorer_version`, `profile`, `rankable=True`, `panel_id`, `panel_digest`, and test denominators match identically, with matched-exposure audits attached (`I08`). When a major benchmark version changes, retain the previous version and run a bridge on shared checkpoints.

## 7. Epistemic Anti-Fabrication Law
- **Source checks** prove engineering wiring, not learned competence.
- **Frozen T2 checks** measure behavior on a defined distribution, not how it was learned.
- **Causal learning claims** require matched training evidence (`T4`) or controlled interventions.
- **Anti-fabrication:** Low capability without discriminating intervention/lesion/gradient evidence MUST be reported as `OBSERVED_LIMITATION_CAUSE_UNKNOWN` with multiple competing hypotheses and ranked discriminating next tests. Never invent a causal explanation from a low score alone.
- **Five learning modes (`C13`) & L0–L5 ladder:** Frozen ICL, persistent state, cloned-weight adaptation, acquired retention, and cross-domain transfer are always reported separately; `L0` requires verified `training_exposure`, otherwise `UNVERIFIED_EXPOSURE`.

## 8. GAUNTLET v3.0 Universal Intelligence & Knowledge Extraction (`gauntlet.v3`)
- **9-State Missingness & 18-Axis Profiles:** Explicitly distinguishes `MEASURED`, `MEASURED_ZERO`, `UNSUPPORTED`, `NOT_APPLICABLE`, `NOT_EVALUATED`, `INSUFFICIENT_EVIDENCE`, `INVALID`, `INCOMPATIBLE`, and `BLOCKED`. Missing or unsupported axes remain `None` (never `0.0`).
- **Source-Pinned Multi-Generation Hydration (`gauntlet/v3/adapters.py`):** Evaluates frozen `.pt` / FULL ZIP checkpoints across **V9.1** (`Utility`), **V9** (`PriceReadout` / `X9-Metacog`), and **X9A** (`X9` byte LMs) via strict `load_state_dict(..., strict=True)` and canonical parameter SHA-256 deduplication (`I09`).
- **Staged Benchmarks & Engineered Baselines (`gauntlet/v3/benchmarks.py`, `gauntlet-v3.2-anchor`):** Permanent anchor `v3_decision_fresh_v2` (zero duplicate prompts, balanced 4 actions, `fresh_unseen` stakes `(70, 110, 165, 230, 380)` cents strictly separated from `seen_contrast`, 4-view format invariance, exact rational Bellman oracle and heuristic controls), compositional ladder `v3_comp_reuse_ladder_v2` (100 cases) and few-shot ladder `v3_fewshot_ladder_v2` (100 cases with clean, shuffled, corrupted, length-matched and unseen-symbol controls). The historical `*_v1` panels stay in `Experiment Result/Gauntlet/V3_1_REPLAY` as evidence and are not rescored under v2 identities. Scoring is strict: prediction rosters must match the case roster exactly, and mismatched lengths, keys or format rosters raise `ValueError`.
- **Causal evidence ceiling:** a single same-norm random sham on one layer supports only `MECHANISTIC_SENSITIVITY`. It never establishes a directional causal claim or general internal computation.
- **Detailed Specs (`gauntlet/docs/`):** See [GAUNTLET_MASTER_SPEC.md](docs/GAUNTLET_MASTER_SPEC.md), [SCIENTIFIC_EVALUATION_FOUNDATIONS.md](docs/SCIENTIFIC_EVALUATION_FOUNDATIONS.md), [UNIVERSAL_ADAPTER_AND_CHECKPOINT_CONTRACT.md](docs/UNIVERSAL_ADAPTER_AND_CHECKPOINT_CONTRACT.md), and [KNOWLEDGE_EXTRACTION_AND_INTEGRATION_SPEC.md](docs/KNOWLEDGE_EXTRACTION_AND_INTEGRATION_SPEC.md).
