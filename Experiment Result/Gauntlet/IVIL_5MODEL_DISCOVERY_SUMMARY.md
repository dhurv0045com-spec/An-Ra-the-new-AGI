# GAUNTLET IVIL v2.0 + IVIL+ Deep — 5-Model (+ Control) Discovery & 20M Qualification Summary

- **Date:** `2026-12-26` | **Branch:** `anra-hexcore` | **Platform:** Palantiri Level 9 (`GREEN_SIGNAL`)
- **GAUNTLET Official Suite:** `gauntlet/` untouched (`selfcheck` PASS, `calibrate-v4` 28/28 PASS, `calibrate-ivil` 28/28 PASS)
- **IVIL+ Deep Extension:** `research/green/ivil_deep_extension.py` (8 additive probes `IVIL-EXT-ALG11..14`, `IVIL-EXT-ARCH10..13`, self-calibrated `8/8` PASS)
- **Totals:**
  - **IVIL v2.0 (6 subjects × 28 probes):** `PASS = 62` | `FAIL = 15` | `UNSUPPORTED = 91` | `ADAPTER_ERROR = 0`
  - **IVIL+ Deep (6 subjects × 8 probes):** `PASS = 33` | `FAIL = 15` | `UNSUPPORTED = 0` | `ADAPTER_ERROR = 0`
  - **Level-9 Hybrid Plan:** `NO_ELIGIBLE_HYBRIDS` (`18` proposals generated, `0` `ADAPTER_ERROR`s — honestly gated pending full 20M training verification)

## Matched ~20M Qualification & Native Binary Parity (RTX 4050 CUDA)
| Model | True Params | FP16/CUDA Smoke | Peak VRAM | Cross-Backend Parity |
|---|---:|---|---:|---|
| `xavier_iron_20m` (Rust `XIRS` mirror) | `20,204,171` | PASS (finite loss `4.9196`) | `201.8 MB` | **`4.77e-07`** vs `xavier_iron.dll` (`0.0` on probe 3) |
| `xavier_cpp_20m` (C++20 `X12S` mirror) | `20,204,165` | PASS (finite loss `5.6012`) | `343.4 MB` | **`4.77e-07`** vs `xavier12_cpp.dll` (`0.0` on probe 3) |
| `xavier10_20m` (6-expert routed) | `20,199,114` | PASS (finite loss `4.8713`) | `307.2 MB` | PyTorch native |
| `xavier12_20m` (GNP/SFPE + DeltaKV) | `20,185,860` | PASS (finite loss `5.4717`) | `338.0 MB` | PyTorch native |
| `briareus_v4_20m` (Elendril V10 `S20`) | `20,168,654` | PASS (finite loss `5.4903`) | `269.2 MB` | PyTorch native |
| `transformer_control_20m` (Elendril V10 `S20`) | `20,528,013` | PASS (finite loss `6.0936`) | `188.7 MB` | PyTorch native |

## Key Local Pre-Training Discoveries
1. **Cross-Language Speedup (AVX2+FMA vs Python CUDA):** **Xavier Iron (Rust)** led B=1 p50 latency (`0.0123 ms`, `1,458,523 sps`, **`27.51x`** faster than Python CUDA, **`1.45x`** faster than C++20); **Xavier C+ (C++20)** achieved `0.0178 ms` (`1,300,284 sps`, **`19.04x`** faster than Python CUDA).
2. **Xavier 10 μP Init Defect Caught by `IVIL-EXT-ALG12`:** Learnable `shifts` initialized to exact `0.0` caused a **`3.94e+09`** relative update-to-weight ratio spread on step 1 (all other architectures `6.15–48.1`).
3. **Xavier 12 Float32 Retraction Drift (`IVIL-ALG04`):** `3.81e-06` drift confirmed IVIL's own recommendation to keep `U_old` retraction in `float64`.
4. **Full 20M Training:** Pending execution on Kaggle 2×T4 via [`XAVIER_5MODEL_20M_IVIL_L9_KAGGLE_T4X2.ipynb`](../../notebooks/XAVIER_5MODEL_20M_IVIL_L9_KAGGLE_T4X2.ipynb).
