# GAUNTLET Agent Manual (`gauntlet/AGENT.md`, `GAUNTLET_VERSION = 2.0.0`, `GAUNTLET_V4_VERSION = 4.1.0`, `GAUNTLET_IVIL_VERSION = 3.1.0`)

## Start here for GAUNTLET v4.1 (`32` calibrated testers) & IVIL v3.1 (`41` calibrated probes)

Run these checks from the repository root before training. Follow the [Level 8 manual](../agent.md) for the remaining platform gates.

```bash
python -m gauntlet selfcheck
python -m gauntlet calibrate-v4
python -m gauntlet calibrate-ivil
python -m anra_v5.palantiri gauntlet-v4-discover
```

### 1-Page Hook Contract Reference (`IvilSubject` & `LiveModelAdapter`)

#### `IvilSubject` Optional Hooks (Exact Dict Keys & Types)
| Hook | Probe(s) | Required Return Keys & Types |
|---|---|---|
| `native_selftest_fn()` | `IVIL-ALG01` | `{"min_cos": float}` |
| `loss_step_fn()` | `ALG01/02/03/06` | `{"loss": Tensor, "params": list[Parameter], "eval_loss_fn"?: ()->Tensor, "components"?: dict, "probe_lr"?: float, "backward_ctx"?: ()->ContextManager}` |
| `continual_probe_fn()` | `IVIL-ALG04` | `{"u_orth_err": float, "sfpe_max_drift": float, "post_adamw_drift": float, "precision_dtype"?: str}` |
| `kv_memory_probe_fn()` | `IVIL-ALG05` | `{"retrieval_err": float, "erasure_residual": float, "unrelated_interference": float}` |
| `hessian_probe_fn()` | `IVIL-ALG06` | `{"lambda_max": float, "eta_lambda_max": float, "edge_of_stability_lr_bound"?: float}` |
| `grad_conflict_fn()` | `IVIL-ALG07` | `{"min_cosine": float, "conflict_fraction": float, "magnitude_ratio": float}` |
| `optimizer_audit_fn()` | `IVIL-ALG08` | `{"accum_max_diff": float, "zero_grad_wd_drift": float, "scale_step_cosine": float}` |
| `objective_audit_fn()` | `IVIL-ALG09` | `{"weight_grad_cosine": float, "target_entropy": float, "cancels_after_norm": bool}` |
| `trajectory_probe_fn()` | `IVIL-ALG10` | `{"trajectory_points": [{step, examples, flops, train_loss, eval_acc, train_acc?}]}` OR `{"train_loss_drop", "eval_gain", "mem_gen_gap"}` |
| `plasticity_decay_fn()` | `IVIL-ALG11` | `{"task_accs": list[float], "retention_curve": list[float]}` OR `{"n_tasks", "last_3_mean_acc", "plasticity_decay", "final_retention"}` |
| `post_selection_fn()` | `IVIL-ALG12` | `{"selected_brier": float, "random_brier": float, "selected_abstain"?: float, "random_abstain"?: float, "selected_mean_conf"?: float, "random_mean_conf"?: float}` |
| `hidden_states_fn()` | `ARCH01/11` | `list[Tensor]` (finite `[B, ..., D]` tensors) |
| `ablation_fn()` | `IVIL-ARCH02` | `{"mute_delta": float, "sham_delta": float, "clean_acc"?: float, "mute_acc"?: float, "sham_acc"?: float, "pathway_attribution"?: dict}` |
| `attribution_fn()` | `IVIL-ARCH03` | `{"causal_grad_norm": float, "distractor_grad_norm": float, "causal_flip_rate"?: float}` |
| `halting_fn()` | `IVIL-ARCH04` | `{"coupling_delta": float, "k1_vs_kmax_delta": float, "steps_vary": bool}` |
| `causal_mask_fn()` | `IVIL-ARCH05` | `{"max_future_leak": float, "future_sensitivity"?: float}` (accepts `nn.Module` or `lambda x: ...`) |
| `signal_prop_fn()` | `IVIL-ARCH06` | `{"min_fwd_ratio": float, "max_fwd_ratio": float, "min_bwd_ratio": float, "max_bwd_ratio": float}` |
| `noncomm_sep_fn()` | `IVIL-ARCH07` | `{"mean_rel_sep": float}` |
| `memory_horizon_fn()` | `IVIL-ARCH08` | `{"max_horizon_err": float, "retention_at_max_horizon": float}` |
| `interchange_fn()` | `IVIL-ARCH09` | `{"mediation_score": float, "flip_toward_target_rate": float}` |
| `context_scaling_fn()` | `IVIL-ARCH10` | `{"latencies_by_len": dict[int, float], "acc_by_len"?: dict[int, float], "expect_linear"?: bool}` |
| `isotropy_probe_fn()` | `IVIL-ARCH11` | `{"mean_abs_cosine": float, "min_erank_ratio": float}` (auto-falls back to `hidden_states_fn`) |
| `head_specialization_fn()` | `IVIL-ARCH12` | `{"head_task_matrix": list[list[float]]}` OR `{"specialization_score", "redundant_head_frac"}` |
| `ood_calibration_fn()` | `IVIL-ARCH13` | `{"ece": float, "ood_abstain_rate": float, "id_false_abstain_rate": float}` (or raw `id_confidences/id_correct/ood_abstained/id_abstained`) |
| `high_order_shortcut_fn()` | `IVIL-ARCH14` | `{"task_accuracies": dict[str, float]}` OR `{"mean_acc", "min_task_acc"}` |
| `interactive_info_fn()` | `IVIL-COG06` | `{"query_precision": float, "post_query_acc": float, "expected_utility_gain": float}` |
| `self_verify_fn()` | `IVIL-COG07` | `{"error_detect_rate": float, "repair_acc": float, "false_revision_rate": float}` |
| `subroutine_reuse_fn()` | `IVIL-COG08` | `{"isolated_acc": float, "nested_acc": float, "reuse_retention": float}` |
| `epistemic_humility_fn()` | `IVIL-COG09` | `{"bernoulli_acc": float, "bernoulli_brier": float, "bernoulli_abstain"?: float, "perm_acc": float, "perm_brier": float, "perm_base_rate": float}` |
| `continual_interference_fn()` | `IVIL-COG10` | `{"returning_acc" | ("phase1_retention_delta"+"phase2_acquisition_acc"), "novel_false_recall_rate": float, "negative_transfer": float, "rollback_recovery_rate"?: float, "belief_revision_acc"?: float}` |
| `concept_drift_fn()` | `IVIL-COG11` | `{"drift_recovery_gain" | "post_switch_acc", "stable_false_alarm_rate": float}` |
| `batch_bench_fn(bs)` | `IVIL-INFRA01` | `{"latency_ms": float, "samples_per_sec": float}` |
| `memory_profile_fn()` | `IVIL-INFRA02` | `{"leak_mb_after_loop": float, "max_leak_mb"?: float}` |
| `determinism_parity_fn()` | `IVIL-INFRA03` | `{"repeat_max_diff": float, "batch_serial_max_diff": float, "cross_backend_max_diff"?: float}` |
| `checkpoint_roundtrip_fn()` | `IVIL-INFRA04` | `{"hash_exact": bool, "output_max_diff": float, "format"?: str, "bytes"?: int}` |

#### `LiveModelAdapter` Callbacks (GAUNTLET v4.1)
- `stopping_diag_fn(cases, renderer)` → `{"coupling_delta": float, "steps_vary": bool, "mean_steps"?: float}`
- `ablate_fn(mode, cases, renderer)` → `list[raw_prediction]` (`mode` in `"mute" | "sham"`)
- `domain_axes_fn()` → `dict[str, float]` (enables `G03` regression matrices on `numeric_readout` / non-LM models)
- `epistemic_humility_fn()`, `continual_interference_fn()`, `concept_drift_fn()` → same schemas as IVIL `COG09..11`
- **Stage 2 Baseline Role Requirement:** Every `run_stage2_campaign` call MUST pass either `baseline_model_id=...` OR explicit `"role": "baseline" | "candidate"` on arm reports (omitting both raises `ADAPTER_ERROR: MISSING_BASELINE_ROLE`).

#### Critical Engineering Warnings
- **`grad_checkpointing=True` + SDPA (`S50/S100`):** Always pass `"backward_ctx": lambda: sdpa_kernel(SDPBackend.MATH)` inside `loss_step_fn` bundles so checkpoint recomputation never switches to Flash/MemEfficient SDPA and throws `CheckpointError`.
- **FP32 Finite-Difference Noise Floor:** `IVIL-ALG01` uses 4-direction Rademacher directional FD with adaptive step sizing and ULP SNR gating (`g_norm * delta >= 50 * ulp * |L|`). Never revert to fixed 4-coordinate `eps=1e-3` FD on deep 20M–100M FP32 models.
- **Sham-Control Design Note for `A02`:** Parameter-matched memoryless shams must preserve gradient reachability into the tested gate/projection parameters (e.g., feed `h_{t-1}=0` into a pointwise gate or diagonal self-match `q_t · k_t`) so `A02` verifies parameter liveness without breaking the sham control.

## Start here for GAUNTLET v4.0 trained-model evaluation

Run these checks from the repository root before training. Follow the [Level 8 manual](../agent.md) for the remaining platform gates.

```bash
python -m gauntlet selfcheck
python -m gauntlet calibrate-v4
python -m anra_v5.palantiri gauntlet-v4-discover
```

Require **32/32 calibrated testers** in `gauntlet/v4/` (`41/41` in `gauntlet/ivil/`). Use the three `GauntletBridge` hooks in order.

1. **Before training**, call `run_v4_stage0_preflight(..., fail_fast=True)`. Stop if `preflight_passed` is false. H01 checks the adapter and its typed `IOContract`.
2. **At the checkpoint**, call `run_v4_stage1_checkpoint` while the model is still in GPU memory. Preserve each verdict and route failures using `root_cause.code` and `g_corr_hint`.
3. **At campaign close**, call `run_v4_stage2_campaign` across arms. Write the scorecard and export a portable bundle with `export_v4_handoff_archive` or `GauntletBridge.export_v4_handoff_bundle`.

For offline evaluation, keep `EVALUATION_HANDOFF_MANIFEST.json`, its checkpoint and any `model_snapshot/` together. Run either command on the same trusted archive.

```bash
python -m gauntlet eval-bundle ../bundle.zip --out ../gauntlet-results --device auto
python -m anra_v5.palantiri gauntlet-v4-eval-bundle --bundle ../bundle.zip --out ../gauntlet-results
```

Read `GAUNTLET_GPU_SCORECARD.md` and its JSON counterpart. A single bundle covers stages 0 and 1. Campaign comparisons require stage 2. Keep `PASS`, `FAIL`, `NOT_APPLICABLE` and `ADAPTER_ERROR` separate. Repair and rerun isolated adapter errors before interpreting affected scores. Never count them as zero capability.

- **Typed `IOContract`** (`byte_lm`, `choice_scorer`, `action_policy`, `numeric_readout`) is checked by the 3-probe `H01` handshake before any score. Task logic (`StructuredTaskCase`) is separate from prompt rendering, so `C07` separates native-format reasoning from unseen-renderer transfer.
- **Output:** `GAUNTLET_GPU_SCORECARD.md` and `.json` (`gauntlet-gpu-scorecard-v4`) list every tester with its status, ranked failure root causes and `g_corr_hint` routing tokens, and optionally append to a persistent `GAUNTLET_LEADERBOARD.jsonl`.
- **Honesty rules:** CPU hosts report `GPU_RUNTIME_UNMEASURED_ON_CPU_HOST`. No GPU speed or memory claim is made without a CUDA measurement. `ADAPTER_ERROR` is an instrumentation fault and must be fixed before reading any capability number.

See the [Palantiri v4 handoff specification](docs/PALANTIRI_V4_GPU_HANDOFF_SPEC.md) for schemas, the Kaggle TPU v5e-8 CPU mirror and the canonical v3.2 reference. For the **28-probe first-principles Algorithm, Architecture & Infrastructure engine**, run `python -m gauntlet calibrate-ivil` and see [GAUNTLET_IVIL.md](docs/GAUNTLET_IVIL.md). The following instructions cover the older registry workflow.

## Start here for scorer 2.1

From the repository root, run `python -m gauntlet selfcheck`. This takes no model, uses only public fixtures, and returns nonzero on a failed control. See the [measured controls](../Experiment%20Result/Gauntlet/V2_1_PUBLIC/REPORT.md).

For a transparent dry run, substitute a new output directory outside Git.

```bash
python -m gauntlet plan --subject model --policy oracle --panel transfer_v1 --tests I01,I02,I03,I04,I05,C12
python -m gauntlet run --subject model --policy oracle --panel transfer_v1 --tests I01,I02,I03,I04,I05,C12 --strict --out ../gauntlet-example
python -m gauntlet verify --run ../gauntlet-example --strict
```

1. Replace `--policy oracle` with the candidate's `--checkpoint` or `--manifest`. Check the adapter, declared exposure and weight digest. A fixture can solve the entire public panel and supplies no learned evidence.
2. Save the printed `bundle_sha256` separately with your job receipt. Supply it to `verify --digest HEX` after transport. A hash stored only beside the files cannot authenticate their origin.
3. Read `REVIEW.json` first. Check coverage and warnings, then inspect `family.*.changes`. Read `REPORT.md` for tests and `DIAGNOSTICS.json` for competing explanations. A zero denominator is unknown.
4. CLI test selection includes prerequisites. Python callers can pass `include_dependencies=True` to the planner or runner. Exact subsets remain available for registered Palantiri jobs. `QUALIFIED` covers the selected, eligible tests only. Use `run --strict` to fail if explicit requests went unmeasured. A successful verification can describe an incomplete run.
5. Run the historical anchor separately. Keep exposure, test selection, budgets and task digests matched. For paired training comparisons call `compare_cohorts` with one row per run ID containing integer `seed`, `attempted_updates`, `successful_updates` and `effective_batch_size`. Treat unverified training provenance as unresolved. For custom cases retain the source panel and pass `external_panel=panel` when verifying or comparing.

> Permanent self-contained operating procedure for any AI agent evaluating AN-RA subjects with GAUNTLET (`GAUNTLET_ENGINE_VERSION = 3.0.0`, `GAUNTLET_VERSION = 2.0.0`, `73` permanent native testers, `9` rating profiles, `18`-axis v3 cognitive profiles, `smoke`/`canary` CI profile, `QualificationVerdict` gate).
> Companion constitution: [`GAUNTLET.md`](GAUNTLET.md). Platform manual: [`../agent.md`](../agent.md). Specs: [`docs/GAUNTLET_MASTER_SPEC.md`](docs/GAUNTLET_MASTER_SPEC.md).

---

## 1. Mandatory 9-Step Evaluation Procedure

Whenever asked to evaluate, audit, compare, or diagnose any AN-RA component, branch, dataset, algorithm, architecture, checkpoint, or archive:

1. **Identify the research claim and changed subject:**
   Classify whether the subject is `data`, `algorithm`, `architecture`, `checkpoint`, `model`, `recipe`, `archive`, or a `branch` diff. Record any missing provenance honestly in `unknown_reasons` (never invent exposure or parent hashes).
2. **Select the appropriate suite & budget (`gauntlet plan`):**
   Use `gauntlet plan` before running anything. Let the planner select minimal sufficient tests (e.g. data-only changes run `I*` + `D*`, NOT `L*`/`C*` and NEVER training).
3. **Reuse existing artifacts — do NOT train unnecessarily:**
   Run `python -m gauntlet discover` to locate existing checkpoints, archives, and modules. Never construct or train S20/S50 models unless an explicit owner-authorized T4 campaign is requested.
4. **Validate the test instrument and adapter first:**
   Check integrity gates `I01`–`I05`. If `I01`–`I04` fail, stop attributing scores to the model (`INVALID_INSTRUMENT`) and report the instrument/adapter defect first.
5. **Execute selected tests within bounded resources (`gauntlet run`):**
   Enforce `--max-tier` (`T0`/`T1`/`T2`; opt-in `T3` only when testing learning/retention on an isolated clone) and `--budget-seconds`. Never ignore `NOT_RUN_BUDGET` or convert errors into `0.0`.
6. **Independently verify evidence records (`gauntlet verify`):**
   Always run `python -m gauntlet verify --run <run-dir> --strict` to confirm `RUN_MANIFEST.json`, `SCORES.json`, `EVIDENCE.jsonl` cold rescore parity, and `weights_mutated=false`.
7. **Compare only compatible runs (`gauntlet compare --require-compatible`):**
   Never compare `quick` (non-rankable) runs on a leaderboard or compare runs with mismatched `panel_digest`, `scorer_version`, or denominators without running a version bridge.
8. **Report scores, limitations, skipped tests, and diagnostic feedback:**
   State clearly: (a) what was measured, (b) which tests were skipped/blocked and why, (c) whether the subject is a fixture vs trained model, (d) confirmed defects vs `OBSERVED_LIMITATION_CAUSE_UNKNOWN`. Never confuse running Gauntlet with passing Gauntlet.
9. **Propose the minimum next discriminating step:**
   Follow `DIAGNOSTICS.json` priority ranking. Emit a `T4ExperimentProposal` only when the research claim strictly requires matched training evidence, and await owner authorization before heavy GPU training.

---

## 2. Worked CLI Recipes

### A. Discover local subjects and list registered tests
```bash
python -m gauntlet discover
python -m gauntlet list --category data
python -m gauntlet list --tier T2 --json
```

### B. Branch diff workflow (dry-run planning)
```bash
python -m gauntlet plan --subject branch --ref Elendril --base HEAD~1 --profile quick
```
*Verifies which files changed and ensures data-only edits do not trigger algorithm tests or training.*

### C. Data-only audit (`T1`, zero training)
```bash
python -m gauntlet run --subject data --profile standard --max-tier T1 --out /tmp/gauntlet_data
python -m gauntlet verify --run /tmp/gauntlet_data --strict
```
Or with a custom manifest JSON (`{"subject_kind": "data", "subject_id": "...", "splits": {...}}`):
```bash
python -m gauntlet run --subject data --manifest path/to/data_manifest.json --profile standard --max-tier T1 --out /tmp/gauntlet_data
```

### D. Learning algorithm / objective audit (`T1`, zero S20/S50 training)
```bash
python -m gauntlet run --subject algorithm --profile standard --max-tier T1 --out /tmp/gauntlet_algo
python -m gauntlet verify --run /tmp/gauntlet_algo --strict
```

### E. Architecture-only white-box audit (`T1`/`T2`)
```bash
python -m gauntlet run --subject architecture --arch P-Ref+ --scale tiny --profile standard --max-tier T2 --out /tmp/gauntlet_arch
```

### F. Checkpoint evaluation, diagnosis & verification (`T2`, weights immutable)
```bash
python -m gauntlet run --subject checkpoint --checkpoint path/to/model.pt --profile standard --max-tier T2 --out /tmp/run_a
python -m gauntlet diagnose --run /tmp/run_a
python -m gauntlet verify --run /tmp/run_a --strict
```

### G. Compatible multi-checkpoint comparison + CSV export
```bash
python -m gauntlet compare --runs /tmp/run_a /tmp/run_b --require-compatible --out /tmp/cmp --csv /tmp/cmp/table.csv
```

### H. Archive / existing run independent rescore (`I06`) & V8-X8 audit (`audit-x8`)
```bash
python -m gauntlet run --subject archive --archive /tmp/run_a --profile standard --max-tier T0 --out /tmp/rescore_check
python -m gauntlet verify --run /tmp/run_a --strict
python -m gauntlet audit-x8 --archive path/to/X8_ALL_69_RESULTS.zip --out "Experiment Result/Gauntlet/V2_0_X8_QUALIFICATION"
```
*Note: `verify` defaults to read-only (`--write-receipt` is opt-in), and `audit-x8` reports `BLOCKED_MISSING_ARTIFACT` rather than retraining when `.pt` weights are absent.*

### I. Universal Knowledge Extraction, Checkpoint Inventory & Incremental Research Atlas (`gauntlet v3`)
```bash
python -m gauntlet inventory --archives path/to/ELENDRIL_V91_FULL.zip path/to/ELENDRIL_V9_FULL.zip --out /tmp/inventory.json
python -m gauntlet extract --archives path/to/V91_FULL.zip path/to/V9_FULL.zip path/to/X9A_FULL.zip --out "Experiment Result/Gauntlet/V3_0_KNOWLEDGE_EXTRACTION" --max-eval-models 16
python -m gauntlet atlas --atlas-path "Experiment Result/Gauntlet/V3_0_KNOWLEDGE_EXTRACTION/RESEARCH_ATLAS.json" --summary
```
*Supported `extract --mode` values: `full`, `inventory`, `qualify`, `screen`, `benchmark`, `deep_diagnostics`, `historical_compare`, `report`, `resume`. Never launches model training.*

---

## 3. Hard Non-Negotiable Rules for Agents
1. **Never fabricate causes:** If `DIAGNOSTICS.json` reports `OBSERVED_LIMITATION_CAUSE_UNKNOWN`, preserve that uncertainty and propose the next discriminating test (`A02`, `A03`, `A10`, `A13`, `L09`, or `T4`).
2. **Never claim training competence from T0/T1/fixture passes.**
3. **Respect X8 & L8 custody contracts:** Reject dict-stringification/substring scoring (`I04`), check actual training-stream overlap (`D10`), reject unpaired ablations/truncation (`I07`), check matched exposure (`I08`), and respect `SealedPanelCustody` (`--allow-repeated-access` only for intentional authorized re-runs).
4. **Never touch pinned running campaigns** (such as `experiments/x7b/` or active owner notebooks) unless explicitly instructed.
5. **Keep raw artifacts (`EVIDENCE.jsonl`, `.pt`, `.zip`, `.gauntlet_cache/`) outside Git;** commit only curated Markdown and summary JSON under `Experiment Result/Gauntlet/`.
