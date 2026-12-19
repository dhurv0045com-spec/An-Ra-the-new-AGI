# GAUNTLET v4.0 → Palantiri Live-GPU Handoff Specification

## 1. What Changed & What Was Consolidated
GAUNTLET v4 (`gauntlet/v4/`) is a lean, live-GPU-native evaluation subsystem (`GAUNTLET_V4_VERSION = "4.0.0"`) preserving full backwards compatibility with `gauntlet/` v2 (`GAUNTLET_VERSION = "2.0.0"`) and `anra_v5/planthir/gauntlet_bridge.py`.

Rather than 73 overlapping testers requiring offline `.zip` scraping and per-generation adapters, v4 curates **28 orthogonal, self-calibrated testers** across 3 natural campaign stages:
- **Stage 0 (10 testers — Pre-Train Preflight):**
  - `H01` (handshake): 3-probe CUDA & IOContract handshake (`device_and_finiteness`, `schema_and_stop_hygiene`, `determinism_and_immutability`)
  - `D01–D04` (data): oracle solvability, train/eval leakage & dedup, counterfactual validity & shortcuts, identifiability & `n_eff` replication guard
  - `L01–L03` (algorithm): autograd vs finite-diff gradient direction, algebraic cancellation guard (N08/DEF-24), microbatch & resume parity
  - `A01–A02` (architecture): causal mask invariance & finite logits, parameter gradient reachability
- **Stage 1 (14 testers — Live GPU Checkpoint):**
  - `I01–I03` (integrity): weight immutability & eval-mode hygiene, determinism & serial/batch parity, strict anti-substring parser & truncation shield
  - `A03–A04` (architecture): causal mechanism ablation vs norm-matched sham control, stopping/halting execution coupling
  - `C01–C07` (cognition): compositional depth `1..6`, shuffled multi-hop relational reasoning, non-monotonic tombstone memory revision, Bellman VOI active acquisition, 4-view counterfactual robustness, multi-control few-shot induction, unseen-renderer format transfer (`compact_kv_v2` vs `unseen_prose_v2`)
  - `E01–E02` (efficiency): parameter/VRAM/RSS footprint, batched inference throughput (explicitly emitting `GPU_RUNTIME_UNMEASURED_ON_CPU_HOST` on CPU — never fabricating GPU projections)
- **Stage 2 (4 testers — Campaign Integration):**
  - `G01–G04` (integration): matched-exposure scaling audit, paired statistical comparison (McNemar + Holm-Bonferroni + honest `SUPPRESSED_BELOW_MIN_SEEDS` when `< 3` seeds), capability regression matrix (`> 0.10` drop flag), sealed cold-rescore custody

**Self-calibration proof (`python -m gauntlet calibrate-v4`):** All `28 / 28` testers are verified against positive oracle/sound subjects (`PASS`), defective/leaked/shortcut subjects (`FAIL` with machine-readable `root_cause.code`), and malformed/device-mismatched/OOM adapters (`ADAPTER_ERROR`).

---

## 2. Live-GPU Python API (3-Stage Hooks)
All live evaluation shares `LiveEvalContext` (prompt + prediction caching across Stage 1 testers), wraps forward execution in `torch.inference_mode()` with `module.eval()` and automatic `module.training` restoration, checks parameter device consistency against `expected_device`, and isolates crashes/CUDA OOM per tester (`torch.cuda.empty_cache()` + `ADAPTER_ERROR` without aborting remaining testers).

```python
from gauntlet.v4 import (
    IOContract,
    IOContractKind,
    LiveModelAdapter,
    run_stage0_preflight,
    run_stage1_checkpoint,
    run_stage2_campaign,
)

adapter = LiveModelAdapter(
    model_id="my_run_seed7",
    architecture_id="X10_Model",
    io_contract=IOContract(kind=IOContractKind.ACTION_POLICY),  # or BYTE_LM / CHOICE_SCORER / NUMERIC_READOUT
    module=hot_cuda_nn_module,     # stays hot in VRAM; expected_device inferred from parameters
    device="auto",                 # raises ADAPTER_ERROR(DEVICE_MISMATCH) on accidental mismatch
    batch_size=32,
    predict_actions_fn=...,        # hook matching io_contract.kind (or module logits fallback)
    ablate_fn=...,                 # optional for A03
    stopping_diag_fn=...,          # optional for A04
    training_metadata={
        "attempted_updates": 4000,
        "successful_updates": 4000,
        "effective_batch_size": 32,
        "n_seeds": 3,
    },
)

# Stage 0: Campaign start / pre-train gate (set fail_fast=True to abort before burning GPU hours)
s0 = run_stage0_preflight(
    adapter,
    dataset={"train": ..., "eval": ..., "replication_records": ...},
    loss_fn=...,
    weighted_loss_fn=...,
    train_step_fn=...,
    out_dir=run_dir / "stage0",
    fail_fast=True,
)

# Stage 1: Live GPU checkpoint evaluation (while module is hot in VRAM)
s1 = run_stage1_checkpoint(
    adapter,
    batch_size=64,
    out_dir=run_dir / "stage1",
    leaderboard_path=campaign_dir / "GAUNTLET_LEADERBOARD.jsonl",
)

# Stage 2: Campaign end across arms + sealed confirmation
s2 = run_stage2_campaign(
    [baseline_s1, candidate_s1],
    sealed_cases={"cases": sealed_list, "predictions": pred_map, "contract": adapter.io_contract},
    out_dir=campaign_dir / "stage2",
    leaderboard_path=campaign_dir / "GAUNTLET_LEADERBOARD.jsonl",
)
```

---

## 3. Typed `IOContract` & `EVALUATION_HANDOFF_MANIFEST.json` Schema
- **`IOContract` (`gauntlet/v4/io_contract.py`):**
  - `kind`: `"byte_lm" | "choice_scorer" | "action_policy" | "numeric_readout"`
  - `valid_actions`: tuple of allowed strings (default `("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")`)
  - `stop_tokens`: tuple of strings (default `("\n", "<|eos|>")`)
  - `max_new_tokens`: positive int (`32`)
  - `native_renderer_id`: `"compact_kv_v2"` (`C07` compares against `"unseen_prose_v2"`)
  - `dtype`: string (`"float32"`)
  - `expected_input_kind`: `"text"`

- **`EVALUATION_HANDOFF_MANIFEST.json` (`schema = "gauntlet-handoff-manifest-v1"`):**
  Required fields:
  ```json
  {
    "schema": "gauntlet-handoff-manifest-v1",
    "model_id": "v10-core-seed19",
    "architecture_id": "X10",
    "source_commit_sha": "<40-char git sha>",
    "checkpoint_file": "checkpoint.pt",
    "checkpoint_sha256": "<64-char sha256>",
    "io_contract": { "kind": "choice_scorer", ... },
    "loader": {
      "entrypoint": "experiments.x10.loader:load_for_gauntlet",
      "snapshot_dir": "model_snapshot",
      "init_kwargs": {}
    },
    "training_metadata": { "attempted_updates": 4000, "successful_updates": 4000, "effective_batch_size": 32 }
  }
  ```
  - `snapshot_dir` (`model_snapshot/`) enables cross-branch loading when the evaluator branch lacks the training branch's `experiments.*` module.
  - **Generic Offline CLI:**
    ```bash
    python -m gauntlet eval-bundle path/to/bundle_or_archive.zip --out out_dir --device auto --leaderboard GAUNTLET_LEADERBOARD.jsonl
    python -m gauntlet calibrate-v4
    ```

---

## 4. Strict 4-State Verdict & Scorecard Output Schema
Every Stage report and `GAUNTLET_GPU_SCORECARD.json` (`schema = "gauntlet-gpu-scorecard-v4"`) contains:
- `counts`: `{"PASS": int, "FAIL": int, "NOT_APPLICABLE": int, "ADAPTER_ERROR": int}`
- `preflight_passed`: `bool` (`True` iff `FAIL == 0` and `ADAPTER_ERROR == 0`)
- `verdicts`: list of all executed testers with:
  - `test_id`, `name`, `stage`, `category`
  - `status`: `"PASS" | "FAIL" | "NOT_APPLICABLE" | "ADAPTER_ERROR"`
  - `metric_name`, `value`, `ci95` (`[low, high]` or `null`), `n`, `elapsed_ms`
  - `reason`: explicit human explanation (mandatory on `NOT_APPLICABLE`, `FAIL`, `ADAPTER_ERROR`)
  - `root_cause`: `{"code": str, "subsystem": str, "detail": str, "next_action": str}` (non-null on `FAIL` & `ADAPTER_ERROR`)
  - `g_corr_hint`: deterministic corrective action token (e.g., `UPGRADE_MEMORY_TO_TOMBSTONE_STACK`, `ADD_COUNTERFACTUAL_MARGIN_LOSS`, `FIX_ADAPTER_DEVICE_MISMATCH`)
- `ranked_failures`: severity-ordered list (`ADAPTER_ERROR` then `FAIL`) across all arms, mirrored into `GAUNTLET_GPU_SCORECARD.md`.

---

## 5. Palantiri-Side Integration Notes
1. Existing `anra_v5/planthir/gauntlet_bridge.py` (`GAUNTLET_VERSION = "2.0.0"`, `execute_gauntlet_run`, `verify_run`, `rating_profiles`) remains **100% intact** — zero breaking changes.
2. Use the [Level 8 bridge workflow](../AGENT.md) for live GPU campaigns.
   - Call `run_stage0_preflight(..., fail_fast=True)` right after optimizer/model/dataset setup; abort training before burning GPU hours if `not s0["preflight_passed"]`.
   - Call `run_stage1_checkpoint(adapter, ...)` immediately after final evaluation while `module` is still in CUDA memory, routing any `FAIL` `g_corr_hint` tokens cleanly into job receipts and treating `ADAPTER_ERROR` as an engineering instrumentation failure rather than `0%` model intelligence.
   - Optionally call `write_handoff_bundle(..., as_zip=True)` alongside `_FULL.zip` export so any cross-branch GAUNTLET agent can evaluate new model architectures via `python -m gauntlet eval-bundle` with zero custom adapter code.
   - Call `run_stage2_campaign(arm_reports, sealed_cases=...)` at campaign completion to emit the unified `GAUNTLET_GPU_SCORECARD.md` and `GAUNTLET_LEADERBOARD.jsonl`.

## 6. Kaggle TPU v5e-8 handoff

Use [`anra_v5.planthir.tpu.build_tpu_gauntlet_adapter`](../../anra_v5/planthir/tpu.py) for TPU-trained models.

1. Flush pending XLA work with `tpu_mark_step()` before handing the trained module to the builder. The caller owns this boundary. The builder also calls `tpu_mark_step()` after each wrapped inference callback.
2. With a module supplied, the builder deep-copies it to a CPU mirror and compares source and mirror state SHA-256 digests. A mismatch aborts with `TPU_CPU_MIRROR_SHA_MISMATCH`.
3. The resulting `LiveModelAdapter` uses `device="cpu"`. The builder defaults `training_metadata["accelerator"]` to `"tpu_v5e_8"` (underscores — matches `TPU_V5E_8_SPEC.accelerator`) and records `cpu_mirror_parameter_sha256` for the mirror. Preserve the accelerator as training provenance.
4. For JAX-on-TPU campaigns (e.g., `hitchhiker` Avendi Y11 `experiments/avendi_y11/judge.py`), run GAUNTLET's PyTorch CPU mirror inside an isolated subprocess outside JAX's TPU client so JAX/XLA and PyTorch do not contend for the TPU device.

Optional pass-through provenance keys in `training_metadata` (never mixed into `E02.cases_per_sec` or `E01.peak_vram_mb`): `accelerator` (`"tpu_v5e_8"`), `tpu_available` (`bool`), `tpu_honesty_tag` (`"TPU_LIVE" | "TPU_RUNTIME_UNMEASURED_ON_NON_TPU_HOST"`), `cpu_mirror_parameter_sha256` (`str`), `xla_compile_count` (`int`), `static_seq_buckets` (`list[int]`), `wall_seconds` (`float`, from queue/launcher receipts), and estimated HBM budget fields `per_chip_limit_gb` (`16.0`) / `fits_16gb_hbm` (`bool`, from `estimate_tpu_hbm_budget` — estimated, not measured HBM). G01 compares only `attempted_updates`, `successful_updates` and `effective_batch_size`.

E02 reports `GPU_RUNTIME_UNMEASURED_ON_CPU_HOST` on this path. Neither the CPU mirror nor the accelerator tag establishes TPU throughput, latency or HBM usage. Native XLA timing requires separate instrumentation.

> **Ergonomic note (deferred):** Stage 1 `case_outcomes` currently records only the built-in v4 benchmark suite. Domain campaigns (such as Avendi Y11) may override `report["case_outcomes"]` before `run_stage2_campaign` until an optional custom-panel hook is added to `run_stage1_checkpoint`.

## 7. Canonical v3 extraction reference

Use the **v3.2** tree shared by `Elendril` (`916492e9`) and `palantiri` (`8fc73832`), Git tree `fcec22cb` under `gauntlet/v3/`. It includes device-aware shams in `causal.py`, the `gauntlet-v3.2-anchor` benchmark and `v3_decision_fresh_v2`. A single random sham supports at most `MECHANISTIC_SENSITIVITY`.

The matching `test_gauntlet_findings.py` and `test_gauntlet_panel_integrity.py` exercise strict prediction rosters and `by_split` results. Keep these tests with the corresponding implementation. By agreement with Palantiri, `gauntlet-v3` (`0c74e1b6` / `02fe96a0`), `hitchhiker` (`e099026e` / `aa669b83`) and `anra-hexcore` (`2876c770`, which merged `neon/hexcore-grand-discovery` `e6b04a98`) stay frozen on v3.0.0 for historical panel replay while sharing identical `gauntlet/v4/`. Replay historical panels at their producing commits and keep v1 and v2 scores separate.
