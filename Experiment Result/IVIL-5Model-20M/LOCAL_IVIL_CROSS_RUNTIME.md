# GAUNTLET IVIL — Cross-Language Runtime Comparison (Rust vs C++20 vs Python)

- **Generated (UTC):** `2026-12-26T13:08:30.310560+00:00` | **Schema:** `gauntlet-ivil-cross-runtime-v1`
- **Batch Sizes:** `[1, 8, 32, 64]` | **Timed Repeats:** `3`

## Latency & Throughput Summary
| Subject | Lang | Backend | B=1 p50 (ms) | B=1 p99 (ms) | B=1 Jitter (p99/p50) | Peak Throughput (samples/s) |
|---|---|---|---:|---:|---:|---:|
| `xavier_12_pytorch_cuda` | `python` | `pytorch_cuda` | 0.3640 | 0.4769 | 1.310 | 113,314.4 |
| `xavier_10_pytorch_cuda` | `python` | `pytorch_cuda` | 0.3068 | 0.3735 | 1.217 | 157,333.2 |
| `briareus_v4` | `python` | `pytorch_cuda` | 26.4096 | 29.0259 | 1.099 | 2,550.7 |
| `briareus_transformer_control` | `python` | `pytorch_cuda` | 9.3922 | 9.5200 | 1.014 | 6,564.0 |
| `xavier_c_plus` | `cpp20` | `cpp20_avx2` | 0.0163 | 0.0214 | 1.310 | 1,486,988.8 |
| `xavier_iron` | `rust` | `rust_avx2` | 0.0110 | 0.0118 | 1.071 | 1,389,491.9 |

## Language-Level Pairwise Speedups (ratio > 1.0 means numerator is faster)
| Comparison | Fast Subject | Slow Subject | Smallest-B Speedup | Largest-B Speedup | Crossover B* |
|---|---|---|---:|---:|---:|
| `cpp20_vs_python_cuda` | `xavier_c_plus` | `xavier_10_pytorch_cuda` | 18.823x | 9.451x | `none` |
| `rust_vs_cpp20` | `xavier_iron` | `xavier_c_plus` | 1.479x | 0.934x | `64` |
| `rust_vs_python_cuda` | `xavier_iron` | `xavier_10_pytorch_cuda` | 27.842x | 8.832x | `none` |

## Numerical Precision & Parity Hierarchy
| Subject | Lang | Repeat Max Diff | Batch/Serial Diff | Cross-Backend Diff | U_old Orth | SFPE Drift | Post-AdamW | KV Erase |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `xavier_12_pytorch_cuda` | `python` | 0.00e+00 | 2.38e-07 | - | 2.69e-07 | 2.86e-06 | 3.81e-06 | 6.81e-07 |
| `xavier_10_pytorch_cuda` | `python` | 0.00e+00 | 2.98e-08 | - | 0.00e+00 | 0.00e+00 | 0.00e+00 | - |
| `briareus_v4` | `python` | 0.00e+00 | 2.38e-07 | - | - | - | - | - |
| `briareus_transformer_control` | `python` | 0.00e+00 | 0.00e+00 | - | - | - | - | - |
| `xavier_c_plus` | `cpp20` | 0.00e+00 | 0.00e+00 | 2.38e-07 | 6.66e-16 | 0.00e+00 | 2.13e-14 | 6.96e-16 |
| `xavier_iron` | `rust` | 0.00e+00 | 1.19e-07 | 2.38e-07 | 4.44e-16 | 0.00e+00 | 1.94e-16 | 4.63e-16 |

## Memory & Checkpoint Custody Matrix
| Subject | True Params | Format | Bytes | Bytes/Param | Save (ms) | Load (ms) | Hash Exact | Reload Diff |
|---|---:|---|---:|---:|---:|---:|---|---:|
| `xavier_12_pytorch_cuda` | 6,420 | `pt_state_dict` | 28,821 | 4.49 | 5.93 | 5.03 | `True` | 0.00e+00 |
| `xavier_10_pytorch_cuda` | 6,386 | `pt_state_dict` | 28,261 | 4.43 | 3.68 | 4.56 | `True` | 0.00e+00 |
| `briareus_v4` | 71,854 | `pt_state_dict` | 347,768 | 4.84 | 28.56 | 66.82 | `True` | 0.00e+00 |
| `briareus_transformer_control` | 18,373 | `pt_state_dict` | 84,381 | 4.59 | 10.04 | 12.58 | `True` | 0.00e+00 |
| `xavier_c_plus` | 78,069 | `x12s_native_cpp20` | 312,324 | 4.00 | 2.55 | 3.59 | `True` | 0.00e+00 |
| `xavier_iron` | 124,491 | `xirs_native_rust` | 498,012 | 4.00 | 2.38 | 0.58 | `True` | 0.00e+00 |

## Multi-Objective Pareto Frontiers

- **`intelligence_per_parameter`** (`[['probes_passed', 'max'], ['actual_param_count', 'min']]`): `['xavier_10_pytorch_cuda', 'xavier_12_pytorch_cuda']`
- **`interactive_reasoning`** (`[['probes_passed', 'max'], ['b1_p50_ms', 'min']]`): `['xavier_10_pytorch_cuda', 'xavier_12_pytorch_cuda', 'xavier_iron']`
- **`systems_speed_vs_fidelity`** (`[['peak_samples_per_sec', 'max'], ['cross_backend_max_diff', 'min']]`): `['xavier_c_plus']`

