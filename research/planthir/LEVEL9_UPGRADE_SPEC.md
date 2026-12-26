# Palantiri Level 9 Upgrade Specification (`PLANTHIR_LEVEL = 9`)

- **Schema:** `anra-planthir-level9-v1`
- **Previous Level:** `PLANTHIR_LEVEL = 8` (`anra-planthir-level8-v1`)
- **Independent Judge:** `gauntlet/` (unchanged, synced verbatim from `origin/gauntlet` `c9bc3bb8`: v2/v3 `73` testers, v4.0 `28` live-GPU testers, v95 judge, IVIL v2.0.0 `28` probes).

## Motivation (Observed Cross-Branch Evidence)

1. **Hexcore Xavier C++20 & Rust Iron:** Compiled native runtimes (`.xirs`, `.x12s`, `ctypes` DLL/SO/EXE) introduced proxy parameter hiding (`E01=3268` vs true `124,491` params) and binary-hygiene risks in Git.
2. **Elendril V10 (Briareus V4):** Demonstrated the value of pre/post ablation weight-hash restoration across all 54/54 runs alongside anti-shortcut verification.
3. **Hitchhiker Y11:** Exposed silent serial-vs-batched parity collapse (`0/4`–`1/4`) and attempted-vs-successful FP16 overflow retry skew (`15,248` vs `15,246`).
4. **V9.5 / VX9.5 & Magneto:** Required multi-session dual-T4 scheduling, exact-resume recovery (`load_resume_state`), `SelectionReceipt` wave hydration, and `summary_first` / `ENOSPC` `STORAGE.json` delivery.
5. **GAUNTLET IVIL v2.0.0:** Emits 6 AGI primitives, 4-stage earliest causal bottlenecks, and evidence-gated `donor_hybrid_proposals` that benefit from a fail-closed hybridization compiler.

## Level-9 Additions

| Module / Surface | Key Additions |
|---|---|
| `anra_v5/planthir/native_runtime.py` | `NativeRuntimeSpec`, `audit_true_parameter_count`, `verify_native_binary_custody`, `audit_no_tracked_native_binaries`, `compute_module_weight_digest`, `verify_ablation_weight_restoration`, `audit_serial_vs_batched_parity`, `audit_attempted_vs_successful_retries`, `HybridExperimentSpec`, `compile_ivil_hybrid_plan`. |
| `anra_v5/planthir/instrument.py` | `run_level9_scientific_shield_suite()` (`15/15` shields: 10 Level-8 + 5 new Level-9 shields). |
| `anra_v5/planthir/gauntlet_bridge.py` | `GauntletBridge.compile_ivil_hybrid_plan(...)`. |
| `anra_v5/planthir/studio.py` | `PLANTHIR_LEVEL = 9`, `anra-planthir-level9-v1`, new subsystems/capabilities/CLI tips, and `Palantiri` facade methods. |
| `anra_v5/planthir/agent_tools.py` | `doctor` checks #12 (`level9_scientific_shield` `15/15`) and #13 (`v95_recovery_and_native_custody`); `platform_level: 9`. |
| `anra_v5/planthir/__main__.py` | `level9-shield`, `shield --level 9`, `gauntlet-ivil-calibrate`, `native-audit`. |
| `anra_v5/planthir/__init__.py` | Full re-export parity across `anra_v5.{planthir,palantiri,planter}`. |

## Qualification & Hardware Honesty

All Level-9 checks and shields are designed for bounded local CPU execution (`python -m anra_v5.palantiri doctor`, `level9-shield`, `pytest tests/test_planthir_level9.py`). Live CUDA 2×T4, Kaggle TPU v5e-8, and compiled native Rust/C++20 hardware sweeps remain explicitly unexecuted on CPU-only hosts.
