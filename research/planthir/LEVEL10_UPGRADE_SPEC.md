# Palantiri Level 10 Upgrade Specification (`PLANTHIR_LEVEL = 10`)

- **Schema:** `anra-planthir-level10-v1`
- **Previous Level:** `PLANTHIR_LEVEL = 9` (`anra-planthir-level9-v1`)
- **Judge Compatibility:** `gauntlet/` untouched (`0` diff lines vs `origin/gauntlet` `acfbc265`: v2/v3 `73` testers, v4.0 `28` testers, v95 judge, IVIL v3.0.0 `36` probes).

## The 7 Gaps Addressed (Xavier Musk C17 + 6×20M IVIL Campaigns)

| # | Gap | Level-10 Implementation |
|---|---|---|
| 1 | Non-causal bidirectional shortcut burned full 6×20M GPU run | `GauntletBridge.run_v4_stage0_preflight(..., causal_subject=..., causal_mask_fn=..., require_causal_mask=...)` aborts before step 1. |
| 2 | Missing hook keys surfaced only post-training | `GauntletBridge.validate_ivil_subject_hooks` + CLI `check-ivil-subject`. |
| 3 | GAUNTLET v4 `E01` reported PyTorch proxy (`3,268`) vs native `124,485` | `GauntletBridge.build_live_adapter(..., true_param_count=..., param_count_fn=..., is_native_runtime=...)` + Stage-1 `native_param_audit`. |
| 4 | Flat Stage-1 counts mixed runtime, causality & learned cognition | `anra_v5/planthir/discovery_scorecard.py`: `build_three_axis_scorecard`, `compute_iso_quality_cost_to_threshold`, `compute_shortcut_gap`. |
| 5 | `c17`/`cuda_nvrtc` telemetry & unsupported precision claims (`bf16`/`fp4` on T4) | `native_runtime.py`: `c17`, `cuda_nvrtc`, `.xmsk`, `HardwareAttestation`, `NativeProfileReceipt`, `audit_hardware_precision_honesty`. |
| 6 | Cosine-LR reset & FP32 grad-order drift across interrupt/resume | `native_runtime.py`: `verify_interrupt_resume_bit_exactness` (`L10-RESUME`). |
| 7 | Export zip missing `joint_*` / `AGI_DISCOVERY_SYNTHESIS.md` | `archives.py`: `verify_campaign_bundle_completeness` + CLI `verify-campaign-bundle`. |

## GAUNTLET_FEEDBACK (Upstream Enhancements Requested Without Editing `gauntlet/`)

1. **`gauntlet/v4/testers.py` (`E01`) & `LiveModelAdapter`:** Accept an optional native `true_param_count` / `param_count_fn` attribute directly inside `E01` so GAUNTLET v4 natively reports compiled engine parameter counts without relying solely on Palantiri's `native_param_audit` overlay.
2. **`gauntlet/ivil/contracts.py` (`IvilSubject.backend_kind` / runtime-language inference):** Recognize `"c17"` and `"cuda_nvrtc"` as first-class native runtime languages alongside `"python"`, `"cpp20"`, and `"rust"` (without requiring `metadata` fallback).

## Qualification

Verified locally on CPU via `run_level10_scientific_shield_suite()` (`20/20`), `planthir_doctor()` (consolidated single-pass `20/20` check, `GREEN_SIGNAL`), `check-ivil-subject`, `verify-campaign-bundle`, `native-audit --language c17`, and `tests/test_planthir_level10.py`. Live CUDA 2×T4, Kaggle TPU v5e-8, and compiled native C17/CUDA-NVRTC hardware sweeps remain unexecuted locally.
