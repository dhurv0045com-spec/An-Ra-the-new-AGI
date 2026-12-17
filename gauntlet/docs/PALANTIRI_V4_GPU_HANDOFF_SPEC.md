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
2. To adopt v4 in live GPU campaigns, `worker.py` / `GauntletBridge` should:
   - Call `run_stage0_preflight(..., fail_fast=True)` right after optimizer/model/dataset setup; abort training before burning GPU hours if `not s0["preflight_passed"]`.
   - Call `run_stage1_checkpoint(adapter, ...)` immediately after final evaluation while `module` is still in CUDA memory, routing any `FAIL` `g_corr_hint` tokens cleanly into job receipts and treating `ADAPTER_ERROR` as an engineering instrumentation failure rather than `0%` model intelligence.
   - Optionally call `write_handoff_bundle(..., as_zip=True)` alongside `_FULL.zip` export so any cross-branch GAUNTLET agent can evaluate new model architectures via `python -m gauntlet eval-bundle` with zero custom adapter code.
   - Call `run_stage2_campaign(arm_reports, sealed_cases=...)` at campaign completion to emit the unified `GAUNTLET_GPU_SCORECARD.md` and `GAUNTLET_LEADERBOARD.jsonl`.

---

## 6. Kaggle TPU v5e-8 Contract (acknowledged)
Palantiri evaluates TPU-trained models through `anra_v5.planthir.tpu.build_tpu_gauntlet_adapter`. GAUNTLET v4 accepts this contract unchanged and adds no XLA dependency:
1. The trained module is flushed with `tpu_mark_step()`, copied to a `device="cpu"` mirror, and the mirror's canonical parameter SHA-256 is checked against the source (`TPU_CPU_MIRROR_SHA_MISMATCH` aborts the handoff). GAUNTLET only ever sees the CPU mirror inside a normal `LiveModelAdapter`.
2. `training_metadata["accelerator"] = "tpu-v5e-8"` (plus `tpu_available`, `tpu_honesty_tag`, `cpu_mirror_parameter_sha256`, optional `xla_compile_count` and `static_seq_buckets`) is carried through into the stage report's `training_metadata` and the scorecard arms. `G01` ignores these extra keys and compares only `attempted_updates`, `successful_updates` and `effective_batch_size`.
3. Inference callables wrapped by Palantiri call `tpu_mark_step()` after every batch, so XLA graphs are flushed before GAUNTLET reads outputs.
4. **Honest limits.** Because the evaluated module is a CPU mirror, `E01` and `E02` measure the mirror: they report `GPU_RUNTIME_UNMEASURED_ON_CPU_HOST` and never a TPU latency, throughput or HBM figure. Native XLA-aware efficiency testers are not implemented. Until they exist, TPU speed and memory claims must come from Palantiri's own measurements (`estimate_tpu_hbm_budget` is an estimate, not a measurement). The `accelerator` tag is provenance, not a measurement.

## 7. Canonical `gauntlet/v3/` state
`Elendril` carries the canonical v3.2 engine (`gauntlet-v3.2-anchor`, `v3_decision_fresh_v2`) including the device-aware sham generator in `causal.py` and the conservative causal ceiling (`MECHANISTIC_SENSITIVITY` for a single random sham). `palantiri` has the same v3.2 files plus the reconciled `test_gauntlet_findings.py` and `test_gauntlet_panel_integrity.py`, which assert the strict roster and `by_split` contract, but its `causal.py` is an older copy and is aligned to the Elendril version. `gauntlet-v3`, `hitchhiker` and `neon/hexcore-grand-discovery` still hold the older v3.0.0 files. `gauntlet/v4/` is byte-identical on `Elendril`, `palantiri`, `hitchhiker` and `neon/hexcore-grand-discovery`; the remote `gauntlet-v3` branch (`02fe96a0`) does not contain `gauntlet/v4/` yet.
