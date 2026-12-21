# ELENDIL V9.5 Execution & Recovery Guide (`anra_v5/planthir/v95_campaign.py`)

## 1. Upstream Fix Audit (Verified Before Changing Code)

| Upstream Source | Commit | What Already Landed | Status in `palantiri` |
|---|---|---|---|
| `origin/Elendril` | `e4a9dfff`, `fead5989` | V9.4 BILLION closed & Gauntlet audit (`tools/v94_final.py`, `tools/v94_judge.py`), 13-item `research/v94/PALANTIRI_FEEDBACK.md` | Addressed via chunked archive manifests, multiset verification, launch-budget floor, partial-progress analysis exports & outcome separation |
| `origin/Elendril` | `1173b012`, `80cfa14f` | `experiments/v95/*`, 6 pinned notebooks, `research/v95/PALANTIRI_FEEDBACK.md` | Reusable platform engine added in `anra_v5/planthir/v95_campaign.py` + `archives.py` |
| `origin/anra-hexcore` | `a243d574`, `aabeba1f` | `research/green/graft7.py` atomic `os.link` X7 warm-parent + AdamW sharing | Generalized into `publish_or_load_warm_parent` covering model, optimizer, scheduler, scaler, RNG, sampler, cursor, partial accumulation & data ownership |
| `origin/gauntlet` | `55321e89` | `gauntlet/v4/{runner,testers}.py` `numeric_readout` fix (`I02`/`I03`/`A03`/`E02`) | Synced verbatim into `palantiri` |
| `origin/gauntlet` | `a9ab811d`, `d78c5957` | `gauntlet/v95/` independent V9.5 judge (`gauntlet-v95-1.0.0`, edge-case fixes, zip-slip guard, ruff-clean v4/v95) | Synced verbatim into `palantiri` + wrapped via `GauntletBridge.run_v95_stage0_gate` / `run_v95_stage1_eval` / `cold_rescore_v95_bundle` / `run_v95_stage2_comparison` |

*(No `gauntlet/` files were modified locally; all benchmark and scoring logic remains strictly upstream-owned.)*

---

## 2. Dry-Run Dependency Map (Illustrative Planning Numbers; Graph Is Authoritative)

Default `build_v95_campaign_manifest(source_commit=..., protocol_sha256=...)` emits **147 registered nodes** (`72 S9 + 60 S20 + 12 original S50 + 2 frozen audits + 1 cold confirmation`, `legacy_s50_retraining=False`):

```text
Wave 0 (independent; optional absent legacy V9.4 parent never blocks S9):
  - audit_v94_billion_length (frozen; optional_parent=legacy_v94_billion_parent)
  - audit_v93_byte_value_baseline (frozen)
  - 72 S9 fits (discovery + donors, including matched controls; pilot subset preserves full registry)
Wave 1 (gated on discovery S9):
  - 60 S20 fits (retention + replication, including matched controls)
Wave 2 (gated on S20 replication; zero legacy S50 retraining):
  - 12 original S50 fits (including matched controls)
Wave 3 (separate cold confirmation; never implied by ConfirmLock release):
  - cold_confirmation_v95 (requires cold-rescored evidence file + SHA-256 + pending_confirm_jobs == [])
```

---

## 3. Interruption Test Matrix & Reproducibility Limits

| Interruption Point | Safeguard | Verification Test |
|---|---|---|
| Initialization | `WarmParentIdentity` + atomic `os.link` | `test_atomic_warm_parent_race_two_competing_workers` (`ThreadPoolExecutor(2)` + `Barrier(2)`) |
| Mid-update (partial accumulation) | `save_exact_training_snapshot` captures `pending_grads`, `accum_step`, `accum_target`, `cursor`, `sampler_state`, `rng`, `scheduler`, `scaler`, `data_ownership` | `test_interruption_matrix_partial_accumulation_parity_and_rejections` |
| Stale cursor / wrong parent / mismatched budget / weights-only | `restore_exact_training_snapshot` fails closed on `STALE_CURSOR_REJECTED`, `WRONG_PARENT_ID`, `WRONG_PARENT_SHA256`, `MISMATCHED_UPDATE_BUDGET`, `WEIGHTS_ONLY_OR_INVALID_EXACT_RESUME` | Same test |
| Evaluation absent after training | `evaluate_campaign_completion` emits `TRAINING_COMPLETE_EVAL_INCOMPLETE` (`scientifically_complete=False`) | `test_gauntlet_v4_numeric_fix_coverage_confirmation_and_eval_absent_rehearsal` |
| Export & clean extraction (>512 MiB active states) | 256 MiB chunked manifests (`write_chunked_member_manifest` / `reassemble_chunked_member`), `_RESUME.zip` + `<5 MiB` `_ANALYSIS.zip`, SHA-256 inventory | `test_chunked_member_manifest_and_tamper_detection` + `reconstruct_campaign_from_exports` tamper check |

**Reproducibility tolerances & limits:**
- **CPU:** Exact bitwise next-update tensor parity verified when Python, NumPy, Torch, and dtype match.
- **CUDA:** Non-deterministic atomics/cuDNN kernels may drift by `1e-6..1e-5` unless deterministic algorithms are enforced; interpreter versions (`python`, `torch`, `cuda`) are recorded inside every snapshot.
- **TPU v5e-8:** Refused unless `run_tpu_u0000_preflight_gate` and `tpu-preflight --strict-hygiene` pass first (`TPU_PREFLIGHT_REQUIRED`).

---

## 4. Exact Integration Patch Guidance for `Elendril` (`experiments/v95/`)

1. **`experiments/v95/delivery.py`:** Replace bespoke 256 MiB splitter/reassembler with `write_chunked_member_manifest` / `reassemble_chunked_member` from `anra_v5.palantiri` (keeps the 512 MiB member ceiling enforced).
2. **`experiments/v95/campaign.py`:**
   - Validate inputs, source hashes, framework versions, disk/VRAM, and `session_minutes` floor via `validate_preflight_inputs` + `verify_launcher_compatibility` before launching workers.
   - Verify the final formatted worker command multiset via `verify_dispatch_multiset(pending_ids, formatted_worker_cmds)`.
   - Replace naive FIFO wave assignment with `schedule_dual_t4_waves(..., strategy="lpt", deadline_seconds=..., export_reserve_seconds=1500)`.
   - Wrap bundle output in `export_v95_bundles(...)` + `reconstruct_campaign_from_exports(...)` so `TRAINING_COMPLETE_EVAL_INCOMPLETE` is never misreported as complete.
3. **`experiments/v95/worker.py`:** Use `publish_or_load_warm_parent` for shared parent starts and `save_exact_training_snapshot` / `restore_exact_training_snapshot` for exact mid-update recovery.
4. **`experiments/v95/judge.py`:** Wire `classify_stage_outcome` (keeping `MODEL_FAIL`, `ADAPTER_ERROR`, `INFRASTRUCTURE_ERROR`, `MISSING_INPUT`, `INCOMPLETE_EVIDENCE`, and `UNSUPPORTED` strictly distinct), `check_cold_confirmation_status`, and `gauntlet.v95` (`run_v95_stage0/1/2` + `cold_rescore_bundle`).

---

## 5. Independent Time-Saving Improvement (Zero Controls Dropped)

**DAG-aware LPT (`Longest Processing Time first`) dual-T4 lane packing** (`schedule_dual_t4_waves(..., strategy="lpt")`): on uneven S9/S20/S50 waves, naive FIFO strands the second GPU waiting on a tail S50/S20 job. LPT schedules longest jobs first onto the least-loaded lane, strictly reducing dual-T4 makespan and raising GPU utilization while executing **100% of registered jobs and matched controls** (verified in `test_forecast_multiset_lpt_vs_fifo_and_tpu_gate`).
