# VX9.5 · Briareus feedback for Palantiri and Gauntlet

**Branch:** `Elendril` | **Protocol:** `ELENDIL-VX9.5-BRIAREUS-v1` | **Platform pins:** `palantiri` `4d6d8d2a`, `gauntlet` `d78c5957`  
**Boilerplate cost observed:** Integrating `anra_v5.planthir.v95_campaign` and `gauntlet.v95` required ~1,050 lines of campaign-side glue across `experiments/vx95/{campaign,worker,delivery,notebook,importer,judge}.py`. No upstream `anra_v5/planthir/` or `gauntlet/` files were modified.

```text
PALANTIRI_FEEDBACK
id: PF-1
experiment_id: VX9.5
component: anra_v5/planthir/v95_campaign.py (save_exact_training_snapshot / restore_exact_training_snapshot)
gap_or_bug: save_exact_training_snapshot accepts any cursor dict without validating required keys, while restore_exact_training_snapshot fails closed with STALE_CURSOR_REJECTED (update_index=-1) if "update_index" is missing. A caller that writes cursor={"update": n} saves silently and only crashes on resume.
local_workaround: Standardized all save/restore calls in experiments/vx95/worker.py to cursor={"update_index": n}.
suggested_upstream_fix: Validate cursor["update_index"] is a non-negative int inside save_exact_training_snapshot (fail fast at save time, not resume time).

PALANTIRI_FEEDBACK
id: PF-2
experiment_id: VX9.5
component: anra_v5/planthir/v95_campaign.py (reconstruct_campaign_from_exports)
gap_or_bug: reconstruct_campaign_from_exports returns only summary counts (job_count, recorded_states_count) instead of parsed manifest, job_states, and resolved extracted checkpoint paths. Auto-resume callers are forced to couple directly to internal archive layout (stage_dir/resume/job_states.json and checkpoints/{jid}/exact_resume.pt).
local_workaround: experiments/vx95/campaign.py::_restore_from_resume_archive and experiments/vx95/importer.py manually read stage_dir/resume/job_states.json after verification.
suggested_upstream_fix: Export a load_resume_state(resume_zip, extract_dir) helper returning verified (manifest, job_states, checkpoint_paths) so campaigns never hardcode internal archive paths.

PALANTIRI_FEEDBACK
id: PF-3
experiment_id: VX9.5
component: anra_v5/planthir/v95_campaign.py & build_pinned_kaggle_notebook
gap_or_bug: schedule_dual_t4_waves returns worker_queues and build_pinned_kaggle_notebook emits a minimal shell skeleton, but Palantiri provides no reusable dual-GPU LPT worker executor, no standard env-knob contract (PILOT_ONLY, EXPORT_ONLY, SESSION_MINUTES, PRIOR_SELECTION, /kaggle/input auto-resume discovery), and no --depth 1 --single-branch clone default. Every experiment (v94, v95, vx95, x9) duplicates ~600-900 lines of nearly identical orchestration, notebook, and importer glue.
local_workaround: Re-implemented dual-GPU ThreadPoolExecutor lane dispatch, env-knob parsing, auto-resume lookup, and --depth 1 --single-branch patch inside experiments/vx95/campaign.py and experiments/vx95/notebook.py.
suggested_upstream_fix: Ship a generic run_dual_gpu_campaign(...) runner plus native pilot_only, export_only, session_minutes, prior_selection, and resume_input_root options in build_pinned_kaggle_notebook.

PALANTIRI_FEEDBACK
id: PF-4
experiment_id: VX9.5
component: anra_v5/planthir/v95_campaign.py (build_v95_campaign_manifest / validate_preflight_inputs)
gap_or_bug: build_v95_campaign_manifest only encodes a static 147-node example graph. It has no native hook for consuming a verified selection receipt (e.g. PRIOR_SELECTION.json) to dynamically populate Wave 4/5 job lists while preserving protocol SHA custody.
local_workaround: experiments/vx95/campaign.py checks PRIOR_SELECTION.json for status == "CANDIDATES_QUALIFIED" and fails closed on gated waves, but Wave 4/5 recipe hydration from selected IDs still needs wiring.
suggested_upstream_fix: Support a signed SelectionReceipt input in build_v95_campaign_manifest and validate_preflight_inputs so open qualification integrates natively without ad-hoc wave overrides.

PALANTIRI_FEEDBACK
id: PF-5
experiment_id: VX9.5
component: anra_v5/planthir/v95_campaign.py (validate_preflight_inputs)
gap_or_bug: validate_preflight_inputs enforces a minimum usable session floor (export_reserve_minutes + min_usable_minutes), but does not enforce an upper hard cap against un-checkpointed runs (e.g. 480 min safe default / 600 min ceiling rejecting 11h uninterrupted sessions).
local_workaround: Added validate_session_budget() in experiments/vx95/campaign.py rejecting session_minutes > 600 and export_reserve_minutes < 25.
suggested_upstream_fix: Add optional max_session_minutes enforcement to validate_preflight_inputs so all campaigns share one wall-time safety guard.

GAUNTLET_FEEDBACK
id: GF-1
experiment_id: VX9.5
component: gauntlet/v95/ (build_v95_benchmark_suite / run_v95_stage1 / run_v95_stage2)
gap_or_bug: build_v95_benchmark_suite() ships 53 fixed fixtures across 8 tracks, but campaign-specific falsifiers (R2 edge-permuted bindings, R3 novel non-affine mod-11 quadratics, R4 B+0..+32 retention trajectories & diagnostic swaps) must be scored outside Stage 1/2 unless converted manually into CanonicalCase records.
local_workaround: experiments/vx95/judge.py runs Stage 0/1 + cold rescore on the 53 built-in fixtures and reports unsupported tracks (graph_execution, adaptive_inference) honestly as UNSUPPORTED.
suggested_upstream_fix: Export a documented register/validate helper in gauntlet.v95 for attaching versioned supplemental CanonicalCase panels into run_v95_stage1 and run_v95_stage2 with automatic split-leakage and shortcut health checks.
```

## Reproducing VX9.5 Integration Checks

```bash
python -m pytest tests/test_vx95_gauntlet_palantiri.py tests/test_vx95_notebook_and_env.py -v
```

No upstream `anra_v5/planthir/` or `gauntlet/` rules were altered.
