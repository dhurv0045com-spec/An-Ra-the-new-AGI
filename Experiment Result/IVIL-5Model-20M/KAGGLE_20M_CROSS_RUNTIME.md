# GAUNTLET IVIL — Cross-Language Runtime Comparison (Rust vs C++20 vs Python)

- **Generated (UTC):** `2026-12-26T21:05:58.162785+00:00` | **Schema:** `gauntlet-ivil-cross-runtime-v1`
- **Batch Sizes:** `[1, 8, 32, 64]` | **Timed Repeats:** `3`

## Latency & Throughput Summary
| Subject | Lang | Backend | B=1 p50 (ms) | B=1 p99 (ms) | B=1 Jitter (p99/p50) | Peak Throughput (samples/s) |
|---|---|---|---:|---:|---:|---:|
| `xavier_12_pytorch_cuda` | `python` | `pytorch_cuda` | 0.1800 | 0.1820 | 1.011 | 358,695.3 |
| `xavier_10_pytorch_cuda` | `python` | `pytorch_cuda` | 0.1337 | 0.1353 | 1.012 | 430,867.3 |
| `briareus_v4` | `python` | `pytorch_cuda` | 9.9925 | 10.2266 | 1.023 | 6,321.8 |
| `briareus_transformer_control` | `python` | `pytorch_cuda` | 4.3273 | 4.4249 | 1.023 | 13,761.1 |
| `xavier_c_plus` | `cpp20` | `cpp20_avx2` | 0.0183 | 0.0184 | 1.002 | 1,150,652.8 |
| `xavier_iron` | `rust` | `rust_avx2` | 0.0109 | 0.0112 | 1.022 | 1,343,425.8 |

## Language-Level Pairwise Speedups (ratio > 1.0 means numerator is faster)
| Comparison | Fast Subject | Slow Subject | Smallest-B Speedup | Largest-B Speedup | Crossover B* |
|---|---|---|---:|---:|---:|
| `cpp20_vs_python_cuda` | `xavier_c_plus` | `xavier_10_pytorch_cuda` | 7.291x | 2.671x | `none` |
| `rust_vs_cpp20` | `xavier_iron` | `xavier_c_plus` | 1.679x | 1.167x | `none` |
| `rust_vs_python_cuda` | `xavier_iron` | `xavier_10_pytorch_cuda` | 12.238x | 3.118x | `none` |

## Numerical Precision & Parity Hierarchy
| Subject | Lang | Repeat Max Diff | Batch/Serial Diff | Cross-Backend Diff | U_old Orth | SFPE Drift | Post-AdamW | KV Erase |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `xavier_12_pytorch_cuda` | `python` | 0.00e+00 | 2.38e-07 | - | 3.93e-07 | 0.00e+00 | 3.81e-06 | 7.36e-07 |
| `xavier_10_pytorch_cuda` | `python` | 0.00e+00 | 3.73e-08 | - | 0.00e+00 | 0.00e+00 | 0.00e+00 | - |
| `briareus_v4` | `python` | 0.00e+00 | 2.38e-07 | - | - | - | - | - |
| `briareus_transformer_control` | `python` | 0.00e+00 | 0.00e+00 | - | - | - | - | - |
| `xavier_c_plus` | `cpp20` | 0.00e+00 | 0.00e+00 | 2.38e-07 | 6.66e-16 | 0.00e+00 | 2.13e-14 | 6.49e-16 |
| `xavier_iron` | `rust` | 0.00e+00 | 2.38e-07 | 3.58e-07 | 4.44e-16 | 0.00e+00 | 2.22e-16 | 4.63e-16 |

## Memory & Checkpoint Custody Matrix
| Subject | True Params | Format | Bytes | Bytes/Param | Save (ms) | Load (ms) | Hash Exact | Reload Diff |
|---|---:|---|---:|---:|---:|---:|---|---:|
| `xavier_12_pytorch_cuda` | 6,420 | `pt_state_dict` | 28,821 | 4.49 | 31.79 | 2.92 | `True` | 0.00e+00 |
| `xavier_10_pytorch_cuda` | 6,386 | `pt_state_dict` | 28,261 | 4.43 | 1.14 | 1.77 | `True` | 0.00e+00 |
| `briareus_v4` | 71,854 | `pt_state_dict` | 347,768 | 4.84 | 14.69 | 41.95 | `True` | 0.00e+00 |
| `briareus_transformer_control` | 18,373 | `pt_state_dict` | 84,381 | 4.59 | 3.34 | 8.27 | `True` | 0.00e+00 |
| `xavier_c_plus` | 78,069 | `x12s_native_cpp20` | 312,324 | 4.00 | 0.22 | 2.22 | `True` | 0.00e+00 |
| `xavier_iron` | 124,491 | `xirs_native_rust` | 498,012 | 4.00 | 0.34 | 0.23 | `True` | 0.00e+00 |

## Multi-Objective Pareto Frontiers

- **`intelligence_per_parameter`** (`[['probes_passed', 'max'], ['actual_param_count', 'min']]`): `['xavier_10_pytorch_cuda', 'xavier_12_pytorch_cuda']`
- **`interactive_reasoning`** (`[['probes_passed', 'max'], ['b1_p50_ms', 'min']]`): `['xavier_10_pytorch_cuda', 'xavier_12_pytorch_cuda', 'xavier_iron']`
- **`systems_speed_vs_fidelity`** (`[['peak_samples_per_sec', 'max'], ['cross_backend_max_diff', 'min']]`): `['xavier_c_plus', 'xavier_iron']`

