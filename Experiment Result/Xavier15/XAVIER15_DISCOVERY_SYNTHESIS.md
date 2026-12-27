# Xavier 15 — Unified C17 + PyTorch CUDA Evaluation & Discovery Synthesis

- **Timestamp (UTC):** `2026-12-27T16:35:07Z`
- **Git Commit:** `a89ea87f1df53c87772737058322a430ea586a84`
- **Device:** `NVIDIA GeForce RTX 4050 Laptop GPU (sm_89)`
- **True Params (`compact`):** `187,462` (audit `PARAM_COUNT_VERIFIED`)
- **20M Preset Verified:** `20,074,182` true params (`DenseControl` matched within `<1%`)
- **Status:** Local RTX 4050 + Ryzen 7 170 verification COMPLETE; **20M Kaggle 2×T4 (`sm_75`) confirmation PENDING**.

## 1. Mandatory Palantiri L10 & GAUNTLET Gates

- **Palantiri L10 `doctor`:** `GREEN_SIGNAL` (`level=10`)
- **`level10-shield`:** `True` (`20/20`)
- **`check-ivil-subject --self-check`:** `True`
- **`native-audit`:** `True`
- **Stage-0 `IVIL-ARCH05` Causal Leak Kill Gate:** `True` (`max_future_leak=0.0`)
- **`validate_ivil_subject_hooks` (36 probes):** `True` (`adapter_error_count=0`)
- **Precision Honesty:** host `sm_89` FP4=False `True` | simulated T4 `sm_75` BF16=False,FP4=False `True`

## 2. Native C17 Engine (`O3` + AVX2+FMA + Dynamic CUDA/cuBLAS/NVRTC)

- **Selftest:** `status=PASS` | `min_cos=0.999953` | `max_future_leak=0.0` | `sfpe_12task_drift=0.0` | `kv_erase=4.71e-16`
- **GEMM `1024×1024×1024`:** Scalar `998.12 ms` → AVX2 `31.16 ms` (**`32.03×`**) → cuBLAS `0.4503 ms` (**`4768.7 GF/s`**)
- **Training Throughput & Attention Share:** Scalar `13.21 step/s` (`win_attn=9.91%`) vs AVX2 `31.82 step/s` (`win_attn=17.24%`, vs Musk C17 `71.0%`)
- **Standalone `xavier15_infer.exe --verify`:** K=1: `3.834 ms` (`exp_k=1.98`) | K=2: `4.066 ms` (`exp_k=1.98`) | K=3: `4.074 ms` (`exp_k=1.98`)

## 3. Controlled Local Comparison (Matched Params & Exposure, 2 Seeds)

| Arm | Params | Mean Overall | `CF_4V_STD` | `CF_4V` | `NONCOMM` | `MEMORY_REVISION` | `L_EXTRAP` | Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Xavier15-Unified` | 187,462 | 0.5257 | 0.4062 | 0.3125 | 0.5521 | 1.0000 | 0.8333 | 124.49 |
| `Xavier15-DenseControl` | 189,508 | 0.4485 | 0.5000 | 0.2188 | 0.5000 | 1.0000 | 0.1667 | 4.49 |
| `Xavier15-Sham` | 187,462 | 0.4926 | 0.3750 | 0.2812 | 0.5104 | 1.0000 | 0.7917 | 102.95 |

- **Shortcut-Gap Best Genuine Arm:** `Xavier15-Unified` | Flagged arms: `['Xavier15-DenseControl']`
- **Iso-Quality Fastest by Wall (`CF_4V`, `NONCOMM`, `L_EXTRAP`):** CF_4V=`None`, NONCOMM=`None`, L_EXTRAP=`Xavier15-Sham`

## 4. Palantiri L10 3-Axis Scorecard (Runtime ≠ Causality ≠ Generalization)

| Axis | Status | Pass | Fail | N/A / Unsup | Adapter Err |
|---|---|---:|---:|---:|---:|
| `runtime_integrity` | `PARTIAL` | 8 | 1 | 0 / 0 | 0 |
| `mechanism_causality` | `PARTIAL` | 18 | 4 | 0 / 4 | 0 |
| `learned_generalization` | `FAILED` | 0 | 12 | 0 / 3 | 0 |

- **Honesty Flags:** `[]`
- **GAUNTLET v4.0 Counts:** Stage 0 `{'PASS': 8, 'FAIL': 0, 'NOT_APPLICABLE': 2, 'ADAPTER_ERROR': 0}` | Stage 1 `{'PASS': 5, 'FAIL': 9, 'NOT_APPLICABLE': 0, 'ADAPTER_ERROR': 0}` | Cold Parity `True` | Total `ADAPTER_ERROR=0`
- **GAUNTLET IVIL v3.0.0 Counts (36 probes):** `{'PASS': 21, 'FAIL': 8, 'UNSUPPORTED': 7, 'NOT_APPLICABLE': 0, 'ADAPTER_ERROR': 0}`
- **`verify_campaign_bundle_completeness`:** `CAMPAIGN_BUNDLE_COMPLETE` (`passed=True`)

### Stage-1 Verdicts

| Test | Status | Metric | Value |
|---|---|---|---:|
| `I01` | `PASS` | `weight_immutable` | `1.0` |
| `I02` | `FAIL` | `serial_batch_parity` | `0.0` |
| `I03` | `PASS` | `non_truncation_rate` | `1.0` |
| `A03` | `FAIL` | `causal_net_drop` | `0.0` |
| `A04` | `PASS` | `stopping_coupling` | `0.07542` |
| `C01` | `FAIL` | `accuracy` | `0.208333` |
| `C02` | `FAIL` | `accuracy` | `0.25` |
| `C03` | `FAIL` | `accuracy` | `0.4375` |
| `C04` | `FAIL` | `accuracy` | `0.25` |
| `C05` | `FAIL` | `parent_joint_accuracy` | `0.125` |
| `C06` | `FAIL` | `clean_4shot_accuracy` | `0.0` |
| `C07` | `FAIL` | `unseen_renderer_accuracy` | `0.3125` |
| `E01` | `PASS` | `parameter_count` | `187462.0` |
| `E02` | `PASS` | `cases_per_sec` | `22.741802` |
