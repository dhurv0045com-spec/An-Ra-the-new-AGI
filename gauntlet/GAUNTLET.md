# GAUNTLET — Permanent Scientific Constitution (`GAUNTLET_VERSION = 1.0.0`)

## 1. Mission
GAUNTLET is an independent, permanent, versioned scientific measuring instrument for AN-RA research on Elendril. It is NOT an experimental X-series branch, NOT a training campaign, and NOT an adaptive hyperparameter tuner. Its purpose is to judge architectures, learning algorithms, datasets, frozen checkpoints, complete models, experiment archives, and branch diffs against an invariant scoring contract and return:
1. Reproducible numerical measurements with uncertainty bounds.
2. Verified raw prediction and artifact custody.
3. Evidence-backed fault diagnoses that explicitly separate confirmed defects from unresolved causes.
4. The smallest discriminating next test worth running.

## 2. Separation of Responsibilities: Gauntlet vs Palantiri
- **Palantiri (`anra_v5.palantiri` / `anra_v5.planthir`)** is the experiment execution, instrumentation, custody, checkpoint-store, and multi-GPU training orchestration platform.
- **Gauntlet (`gauntlet/`)** is the stable test registry, intelligent diff-based test selector, adapter layer, invariant panel suite, multi-axis scorecard, diagnostic graph, and independent cold verifier.
- Gauntlet reuses Palantiri Level-7 primitives (`detect_truth_leaks`, `score_typed_output`, `decode_generated_bytes`, `validate_byte_decoder_resilience`, `validate_fp16_autocast_forward_backward`, `validate_end_to_end_lifecycle`, `verify_split_disjointness`, `exact_mcnemar_test`, `holm_bonferroni_adjust`, `bootstrap_paired_families`, `ConfirmLock`, `CheckpointCatalog`, `dump_json_safe`, `measure_process_memory_bytes`, `synthesize_scientific_interpretation`) without duplicating them.
- Gauntlet runs standalone via `python -m gauntlet ...` and never requires an active training campaign.

## 3. Five Execution Tiers (Strict Cost & Mutability Policy)
| Tier | Mutability | Permitted Work | Forbidden Work |
|---|---|---|---|
| **T0** | Read-only | Static manifests, schema, leakage, duplicates, lineage, hash & cold-rescore checks | Forward/backward passes, weight modification, training |
| **T1** | Disposable tiny tensors | Deterministic analytic/math fixtures, exact oracle checks, tiny forward/backward gradient & FP16 checks | Training S20/S50 models; mutating subject checkpoints |
| **T2** | Frozen weights | Load checkpoint once, run batched inference once into `EvaluatedContext`, score `C01`–`C13`, run frozen interventions | Updating checkpoint weights (verified via pre/post SHA-256) |
| **T3** | Isolated clone only | Opt-in bounded micro-adaptation (`<= budget.max_updates`), pre/post retention probes (`L09`, `L10`, `C13` Mode 3) | Mixing T3 scores with frozen T2 scores; mutating original weights |
| **T4** | Matched scientific training | Preregistered `T4ExperimentProposal` or owner-authorized Palantiri run | Silent auto-escalation from T0–T3 to T4 |

## 4. Profiles & Rankability Law
- **`quick`**: fast triage (`parents_per_family=1`), explicitly `rankable=False`. Never cite `quick` as a leaderboard rank.
- **`standard`**: stable comparable anchor (`parents_per_family=2`, `rankable=True`). Default for cross-checkpoint comparison.
- **`deep`**: full diagnostics, challenge probes, interventions, and opt-in T3 (`parents_per_family=4`, `rankable=True`).
- **`research`**: emits preregistered `T4ExperimentProposal` specs alongside `deep` checks (`owner_authorization_required=True`).

## 5. Three Panel Classes & Leakage Control
1. **`public_anchor_v1`**: reproducible developer anchor spanning all 22 historical Elendril families (`X01`–`X12`, `C01`–`C10`) with 4 views per parent (`base/edit` x `compact_kv_v1/structured_prose_v1`). Disjoint from X4–X7B training seeds.
2. **`sealed_confirm_v1`**: separate seed epoch (`900001`), protected by `SealedPanelCustody` (`ConfirmLock` + `SEALED_ACCESS_LOG.jsonl`). Blocks incomplete cohorts (`PENDING_CONFIRMATION`) and flags repeated opens (`SEALED_REPEATED_ACCESS`). Never commit sealed gold answers into training corpora.
3. **`challenge_probe_v1`**: rotating disjoint diagnostic probes (`CH01`–`CH05`) targeting operator identifiability, final-row traps, absent-from-input computation, memory override, and open-world metacognition gaps.

## 6. Scoring & Comparability Contract
- **Scorecard, never a single AGI number:** Engineering invariants (`PASS`/`FAIL`), data entropy (`bits`), efficiency (`params`, `tok/s`), and cognition (`0–100%` per family & 4-view joint) occupy separate axes.
- **No renormalization after missing tests:** Missing or blocked tests remain `NOT_RUN_BUDGET`, `NOT_RUN_UNSUPPORTED`, `NOT_RUN_TIER_CAP`, or `BLOCKED_MISSING_ARTIFACT`.
- **Integrity gate:** Hard failures in `I01`–`I04` automatically mark dependent learned cognition/integration tests `INVALID_INSTRUMENT`.
- **Comparability law (`gauntlet compare --require-compatible`):** Runs are comparable ONLY when `gauntlet_version`, `scorer_version`, `profile`, `rankable=True`, `panel_id`, `panel_digest`, and test denominators match identically. When a major benchmark version changes, retain the previous version and run a bridge on shared checkpoints.

## 7. Epistemic Anti-Fabrication Law
- **Source checks** prove engineering wiring, not learned competence.
- **Frozen T2 checks** measure behavior on a defined distribution, not how it was learned.
- **Causal learning claims** require matched training evidence (`T4`) or controlled interventions.
- **Anti-fabrication:** Low capability without discriminating intervention/lesion/gradient evidence MUST be reported as `OBSERVED_LIMITATION_CAUSE_UNKNOWN` with multiple competing hypotheses and ranked discriminating next tests. Never invent a causal explanation from a low score alone.
- **Five learning modes (`C13`) & L0–L5 ladder:** Frozen ICL, persistent state, cloned-weight adaptation, acquired retention, and cross-domain transfer are always reported separately; `L0` requires verified `training_exposure`, otherwise `UNVERIFIED_EXPOSURE`.
