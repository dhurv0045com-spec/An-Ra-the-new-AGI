# Xavier 15 — Unified Pure C17 + Dynamic CUDA/cuBLAS/NVRTC Engine Architecture

Xavier 15 unifies the verified best mechanisms across prior AN-RA research generations into one portable C17 computational engine (`research/green/xavier15_c/`) paired with a bit-faithful PyTorch CUDA twin (`research/green/xavier15.py`) sharing the resumable **`X15M` v1** checkpoint format.

## 1. Unified Mechanisms

- **Briareus strictly left-padded causal multi-scale Conv1d stem** (`k=3, k=5`, grouped depthwise-style mixing).
- **O(T) Windowed Causal RoPE Attention** with Q/K RMSNorm (`window=32` compact/local, `window=64` 20M).
- **Multi-Head Fast Delta-KV associative state** with algebraic write/forget/query and causal ablation (`mode=0` clean, `mode=1` mute, `mode=2` sham).
- **Centroid-Routed SwiGLU MoE** with μP-safe non-zero initialization.
- **Per-Position Causal PonderNet Halting (`prefix_mix`)** guaranteeing exact zero future-token leakage (`max_future_leak == 0.0`).
- **Calibrated Confidence / Verifier Head** trained jointly under the composite objective (`L_ce + L_iso + L_spec + L_conf + L_kl`).
- **Exact `float64` Continual Core**: `NullspaceGNP` orthogonal gradient projection + dynamic `SFPE` (12+ sequential tasks) + exact `float64` `DeltaKV` tombstone erasure bank.

## 2. Repository Layout (21 Files under `research/green/xavier15_c/`)

| Layer | Files | Purpose |
|---|---|---|
| Build | `build.py` | Builds `xavier15`, `xavier15_infer` (zero trainer/CUDA linked), `xavier15.dll`/`libxavier15.so`, and `xavier15_ubsan` strictly outside Git. |
| Public Headers | `include/x15_types.h`, `x15_ops.h`, `x15_continual.h`, `x15_model.h`, `x15_trainer.h`, `x15_infer.h`, `x15_cuda.h`, `x15_capi.h` | Explicit flat structs, contiguous spans, error codes, backend dispatch, and C ABI. |
| Core & Backends | `src/x15_arena.c`, `x15_ops_ref.c`, `x15_ops_avx2.c`, `x15_cuda.c` | Bump-arena scratch allocator, FNV-1a64 hashing, scalar FP32 reference, AVX2+FMA vectorized kernels (incl. windowed attention), and dynamic `LoadLibrary`/`dlopen` CUDA/cuBLAS/NVRTC (zero `nvcc` required). |
| Model & Continual | `src/x15_continual.c`, `x15_model.c`, `x15_trainer.c` | Exact `float64` NullspaceGNP/SFPE/Delta-KV, unified forward + analytic BPTT, AdamW + cosine LR + `X15M` v1 save/resume trainer. |
| Inference & CLI | `src/x15_infer.c`, `x15_infer_cli.c`, `x15_capi.c`, `x15_cli.c` | Standalone inference engine/CLI (scoring, greedy generation, ablation, verify), shared-library C ABI, and self-test/benchmark/training CLI. |

**Python Companion Files:**
- `research/green/xavier15_bridge.py` — `ctypes` bindings (`NativeX15Lib`, `X15NativeHandle`) with automatic PyTorch `torch/lib` loader paths.
- `research/green/xavier15.py` — Bit-faithful PyTorch CUDA twin (`compact`: `187,462` true params; `local_rtx4050`: ~1.2M; `scale_20m`: `20,074,182` true params), `Xavier15DenseControl` (`DenseControl-20M`: `20,163,460`, `1.0044×` match), `Xavier15ContinualCore`, `build_xavier15_ivil_subject` (all 36 IVIL v3.0.0 probes), `build_xavier15_v4_hooks`, and `load_xavier15_bundle`.
- `research/green/xavier15_eval.py` — Bounded local evaluation + GAUNTLET v4.0 + IVIL v3.0.0 + Palantiri L10 3-axis audit harness.
- `research/green/build_xavier15_kaggle_notebook.py` — Generates `< 1 MB` pinned Kaggle 2×T4 (`sm_75`) campaign notebook `notebooks/XAVIER15_20M_L10_IVIL3_KAGGLE_T4X2.ipynb`.
- `tests/test_xavier15.py` — 7 unit/parity/L10-RESUME/kill-gate/honesty tests.

## 3. `X15M` v1 Resumable Checkpoint Format

Header (`<4sI11IfQqqQQQiid`): magic `X15M`, version `1`, full `X15Config`, `total_params`, `opt_step`, `total_steps`, `data_cursor`, `rng_s0`, `rng_s1`, `weight_hash`, and `FNV-1a64` payload integrity checksum (plus AdamW `m`/`v` state for exact training continuation). Cold-process `L10-RESUME` parity (`full 12 steps` vs `6 steps + reload + 6 steps`) verified bit-exact by `anra_v5.palantiri.verify_interrupt_resume_bit_exactness`.

## 4. Build & Verify (Always Outside Git)

```powershell
# Compile O3 + infer-only + DLL + UBSan into a scratch directory outside Git
py -3.14 -B research/green/xavier15_c/build.py --out <SCRATCH_BUILD_DIR> --with-ubsan

# Self-tests (O3 and UBSan)
<SCRATCH_BUILD_DIR>\xavier15.exe --selftest
<SCRATCH_BUILD_DIR>\xavier15_ubsan.exe --selftest

# Full unit, parity, L10-RESUME, Stage-0 ARCH05 kill gate & IVIL v3.0.0 hook suite
$env:XAVIER15_BUILD_DIR="<SCRATCH_BUILD_DIR>"
py -3.14 -B -m unittest tests/test_xavier15.py -v

# Mandatory repository binary-hygiene check before commit/push
py -3.14 -B -m anra_v5.palantiri native-audit
```

## 5. Verified Local Results (Ryzen 7 170 + RTX 4050 `sm_89`)

Curated data: `Experiment Result/Xavier15/BENCHMARK_RESULTS.json`, `Experiment Result/Xavier15/XAVIER15_DISCOVERY_SYNTHESIS.md`, `Experiment Result/Gauntlet/XAVIER15_REPORT.md`.

- **Unit Tests (`tests/test_xavier15.py`):** **7/7 OK** (`21.221s`).
- **O3 & UBSan `--selftest`:** `PASS` — `gemm_nt=7.63e-06`, `gemm_nn=0.0`, `gemm_tn=0.0`, `dot_err=9.54e-07`, `sfpe_12task_drift=0.0`, `orth_err=0.0`, `kv_erase=4.71e-16`, `kv_unrelated=5.36e-16`, `min_cos=0.999953`, `max_future_leak=0.0`, `a03_delta=0.141057`, `a04_delta=0.413312`, `hash_eq=1`, `corrupt_caught=1`, `cuda_sm=89`, `cuda_fp4=0`, `cuda_err=5.96e-07`, `cuda_compile_ms=51.18`.
- **GEMM `1024×1024×1024`:** Scalar `998.12 ms` → AVX2 `31.16 ms` (**`32.03×`**) → cuBLAS `0.4503 ms` (**`4,768.7 GF/s`**, err `2.14e-04`).
- **C17 Sequence Training & Attention Bottleneck Share:** Scalar `13.21 step/s` (`win_attn=9.91%`) → AVX2 `31.82 step/s` (**`2.41×`**, `win_attn=17.24%`, down from **`71.0%`** in Xavier Musk C17).
- **Controlled 2-Seed Local RTX 4050 Comparison (`150` steps, disjoint anti-leakage splits):**
  - `Xavier15-Unified` (`187,462` params): mean overall **`0.5257`** (`CF_4V=0.3125`, `NONCOMM=0.5521`, `MEMORY_REVISION=1.0000`, **`L_EXTRAP=0.8333`**), Shortcut-Gap #1 (`flagged=[]`).
  - `Xavier15-Sham` (`187,462` params, `ablation_mode=2`): mean overall `0.4926` (`L_EXTRAP=0.7917`; **`-3.31 pp`** overall drop vs real Delta-KV).
  - `Xavier15-DenseControl` (`189,508` params, matched `1.011×`): mean overall `0.4485` (`CF_4V=0.2188`, `L_EXTRAP=0.1667`; **`-7.72 pp`** overall, **`-66.66 pp`** `L_EXTRAP`, flagged for shortcut reliance `0.5000 -> 0.2188`).
- **GAUNTLET v4.0 (true native params, cold handoff rescore):** Stage 0 `PASS=8, FAIL=0, N/A=2, ADAPTER_ERROR=0`; Stage 1 `PASS=5, FAIL=9, N/A=0, ADAPTER_ERROR=0` (`cold_exact_parity=True`, `E01 PASS` reporting exact `187,462`).
- **GAUNTLET IVIL v3.0.0 (36 probes):** `PASS=21, FAIL=8, UNSUPPORTED=7, N/A=0, ADAPTER_ERROR=0`.
- **Palantiri L10 3-Axis Scorecard:** `runtime_integrity=PARTIAL` (`8 PASS, 1 FAIL`), `mechanism_causality=PARTIAL` (`18 PASS, 4 FAIL, 4 UNSUP`), `learned_generalization=FAILED` (`0 PASS, 12 FAIL, 3 UNSUP`).
- **Campaign Bundle Completeness:** `CAMPAIGN_BUNDLE_COMPLETE` (`passed=True`, `defects=[]`).

## 6. Honest Limitations & Open Engineering Work

1. **PyTorch Eager Loop Overhead:** On RTX 4050, `Xavier15-Unified` averaged `124.49s` for 150 steps vs `4.49s` for `Xavier15-DenseControl` because the pure-Python sequential `for t in range(T)` Delta-KV/conv loop is not yet fused into a single Triton/CUDA kernel.
2. **CUDA Serial-vs-Batched `I02` Drift:** CPU serial (`bs=1`) vs batched (`bs=32`) scoring is **bit-exact (`max_diff=0.0`)**, proving zero padding bug. On `sm_89` CUDA (even with `allow_tf32=False`), cuBLAS tiling yields `max_diff=1.9e-6`, which fails `I02`'s exact SHA-256 string match.
3. **Standalone Infer `--verify`:** In `xavier15_infer.exe`, passing `--verify` runs the full `K_max=3` verification path, so `K=1,2,3` all reported `steps_exec=3` (`exp_steps=1.9766`, `3.83–4.07 ms`).
4. **Compact Untrained Generalization & `IVIL-ALG11`:** The compact `187K` checkpoint was not trained on GAUNTLET's unseen task suite (`C01..C07`, `A03`, `IVIL-COG01..05` failed as expected), and `IVIL-ALG11` reported `plasticity_decay=0.5058` under the block-SGD probe.
5. **Scale Confirmation Pending:** Full `20,074,182`-param 4-arm Kaggle 2×T4 (`sm_75`, honest `FP16_TC=True, BF16=False, FP4=False`) confirmation has NOT yet been executed.
