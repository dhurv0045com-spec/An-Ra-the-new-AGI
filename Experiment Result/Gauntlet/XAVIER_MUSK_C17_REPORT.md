# Xavier Musk C17 Foundation — Controlled 5-Way Benchmark & Audit

- **Timestamp (UTC):** `2026-12-27T15:10:29Z`
- **Git Commit:** `6092ad7643472dc5a2ec248fc32cd6b3db7dc81f`
- **Hardware / CUDA Caps:** `sm_89`, `FP32=True`, `FP16_TC=True`, `BF16=True`, `FP4=False`
- **True Native Seq Param Count:** `124,485` (never proxy count)

## 1. ConceptNet Training (Controlled 5-Way, 3 Seeds × 3 Reps)

### Workload: `N=256`, `h1=96`, `h2=48`, `80` steps

| Backend | Params | Median Train (ms) | Mean Eval Acc | Max Diff vs Scalar Ref |
|---|---:|---:|---:|---:|
| `pytorch_cpu` | 6,420 | 235.142 | 0.8633 | — |
| `c17_scalar_ref` | 6,420 | 221.203 | 0.8542 | 0.0 |
| `c17_avx2_fma` | 6,420 | 68.822 | 0.8542 | 1.335e-05 |
| `pytorch_cuda` | 6,420 | 318.609 | 0.8633 | — |
| `cpp20_avx2` | 6,420 | 46.688 | 0.8724 | — |
| `c17_cuda_cublas_nvrtc` | 6,420 | 45.362 | 0.8542 | 2.289e-05 |

### Workload: `N=2048`, `h1=256`, `h2=128`, `80` steps

| Backend | Params | Median Train (ms) | Mean Eval Acc | Max Diff vs Scalar Ref |
|---|---:|---:|---:|---:|
| `pytorch_cpu` | 37,540 | 621.957 | 0.9688 | — |
| `c17_scalar_ref` | 37,540 | 9986.654 | 0.9648 | 0.0 |
| `c17_avx2_fma` | 37,540 | 2015.414 | 0.9648 | 3.052e-05 |
| `pytorch_cuda` | 37,540 | 330.363 | 0.9688 | — |
| `cpp20_avx2` | 37,540 | 1858.568 | 0.9674 | — |
| `c17_cuda_cublas_nvrtc` | 37,540 | 229.037 | 0.9648 | 3.433e-05 |

## 2. `MuskSeqModel` (124,485 Params, Disjoint Anti-Leakage `X12Q`)

| Backend | Mean steps/s | Mean Elapsed (ms) |
|---|---:|---:|
| `c17_avx2_pool` | 21.026 | 1903.24 |
| `c17_scalar_ref` | 2.005 | 4995.88 |
| `cpp20_avx2` | 3.268 | 12241.62 |

- **DLL Inference Latency:** C17 AVX2 `2.4316 ms` vs C17 Scalar `15.4356 ms` (diff `5.96e-08`)
- **C17 vs C++20 `X12S` Parity:** C++20 `4.8026 ms`, diff `0.0`

## 3. Native GEMM Scaling (`scalar -> AVX2+FMA -> CUDA cuBLAS`)

| Shape `(M,K,N)` | Scalar (ms / GF/s) | AVX2+FMA (ms / GF/s) | AVX2 Speedup | cuBLAS Compute (ms / GF/s) | H2D / D2H (ms) |
|---|---:|---:|---:|---:|---:|
| `128x512x512` | 40.04 / 1.68 | 1.50 / 44.63 | **26.63×** | 0.0336 / 1997.0 | 0.754 / 0.192 |
| `512x512x512` | 167.88 / 1.60 | 5.58 / 48.14 | **30.10×** | 0.0811 / 3311.6 | 0.621 / 0.380 |
| `1024x1024x1024` | 1429.09 / 1.50 | 57.10 / 37.61 | **25.03×** | 0.4494 / 4778.9 | 1.671 / 0.873 |

## 4. GAUNTLET v4.0 + IVIL v2.0 + Palantiri L9 Audit

- **GAUNTLET selfcheck:** `True` | **calibrate-v4:** `True` (28/28) | **calibrate-ivil:** `True` (28/28)
- **Palantiri L9:** `doctor=GREEN_SIGNAL`, `L8 shields=10/10`, `L9 shield=True`, `native-audit=True`
- **GAUNTLET v4.0 Stage 0:** `{'PASS': 7, 'FAIL': 0, 'NOT_APPLICABLE': 3, 'ADAPTER_ERROR': 0}`
- **GAUNTLET v4.0 Stage 1:** `{'PASS': 6, 'FAIL': 8, 'NOT_APPLICABLE': 0, 'ADAPTER_ERROR': 0}` (cold parity=`True`, ADAPTER_ERROR=`0`)
- **GAUNTLET IVIL v2.0:** `{'PASS': 9, 'FAIL': 5, 'UNSUPPORTED': 14, 'NOT_APPLICABLE': 0, 'ADAPTER_ERROR': 0}`

### Stage-1 Verdicts

| Test | Status | Metric | Value |
|---|---|---|---:|
| `I01` | `PASS` | `weight_immutable` | `1.0` |
| `I02` | `PASS` | `serial_batch_parity` | `1.0` |
| `I03` | `PASS` | `non_truncation_rate` | `1.0` |
| `A03` | `FAIL` | `causal_net_drop` | `0.0` |
| `A04` | `PASS` | `stopping_coupling` | `0.044157` |
| `C01` | `FAIL` | `accuracy` | `0.25` |
| `C02` | `FAIL` | `accuracy` | `0.1875` |
| `C03` | `FAIL` | `accuracy` | `0.375` |
| `C04` | `FAIL` | `accuracy` | `0.25` |
| `C05` | `FAIL` | `parent_joint_accuracy` | `0.0` |
| `C06` | `FAIL` | `clean_4shot_accuracy` | `1.0` |
| `C07` | `FAIL` | `unseen_renderer_accuracy` | `0.25` |
| `E01` | `PASS` | `parameter_count` | `3268.0` |
| `E02` | `PASS` | `cases_per_sec` | `17.493259` |
