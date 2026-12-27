# Xavier Musk — Portable C17 Hardware-Native Engine Architecture

Xavier Musk (`research/green/xavier_musk_c/`) rebuilds AN-RA's core computational stack from first principles in **portable C17**, with **zero Python, PyTorch, or `nvcc` required at runtime**. Existing baselines (`research/green/xavier12_cpp/`, `research/green/xavier_iron_rs/`, and `gauntlet/`) remain untouched for reproducible side-by-side comparison.

## 1. Phase 0 Baseline Inventory & Bottlenecks

Audit of `research/green/xavier12_cpp/`:
- `seq_model.hpp` performed **102 `std::vector` heap allocations** in hot forward/backward paths.
- Linear layers executed naive 1-row `lin_fwd` / `lin_bwd` loops instead of cache-blocked register-tiled GEMMs.
- Parallel micro-batch execution spawned fresh `std::thread` instances per call rather than reusing a bounded persistent thread pool.
- `X12S` v1 saved only weights and `opt_step` (omitting AdamW `m`/`v`, RNG state, and `data_cursor`), so interrupted training could not resume faithfully.
- Training and inference were coupled inside a single binary/object.

Development host audited:
- **CPU:** AMD Ryzen 7 170 (8C/16T, `AVX2+FMA`)
- **GPU:** NVIDIA GeForce RTX 4050 (`6,141 MiB` VRAM, `sm_89`, driver `591.62`)
- **Compiler:** `ziglang cc` (Clang 22.1.8) on Windows; `clang`/`gcc` supported on Linux
- **CUDA loader:** No `nvcc` installed, but `nvcuda.dll`, `cudart64_12.dll`, `cublas64_12.dll`, and `nvrtc64_120_0.dll` are dynamically loadable from PyTorch's `lib/` (and system paths on Linux).

## 2. Core C17 Engine Design

| Module | Responsibility |
|---|---|
| `include/musk_types.h`, `src/musk_arena.c` | Explicit `MuskStatus` error codes, 64-byte aligned bump arena (`MuskArena`), reproducible xoshiro128++ RNG (`MuskRng`), FNV-1a64 hashing, and persistent bounded thread pool (`MuskThreadPool`). |
| `include/musk_ops.h`, `src/musk_ops_ref.c` | Readable scalar C17 reference backend (`gemm_nt`, `gemm_nn`, `gemm_tn`, `rmsnorm`, `swiglu`, `silu`, `rope`, `cross_entropy`, `adamw_step`, `grad_sq_norm`). |
| `src/musk_ops_avx2.c` | Cache-blocked AVX2+FMA `4×2` (`gemm_nt`) and `4×16` (`gemm_tn`/`gemm_nn`) micro-kernels, vectorized RMSNorm, SwiGLU, `exp`/`sigmoid`, AdamW, and gradient norm. |
| `include/musk_continual.h`, `src/musk_continual.c` | Exact `float64` `MuskOrthLinear` (`NullspaceGNP` + `SFPE` double-pass MGS), exact `float64` `MuskDeltaKVBank` (algebraic single-pass tombstone erasure), and zero-alloc `MuskConceptNet`. |
| `include/musk_seq.h`, `src/musk_seq.c` | Flat contiguous `MuskSeqModel` (`124,485` params at `d=64, H=4, d_kv=16, d_ff=128, K=3`), zero-alloc arena forward & exact analytic BPTT (including KL halting penalty scaled consistently with `loss_scale`), `X12S` v1 + `XMSK` v1 serialization. |
| `include/musk_trainer.h`, `src/musk_trainer.c` | Standalone `X12Q` corpus trainer with persistent thread pool, **deterministic static chunking** (`b = c, c+nw, ...` -> `wgrads[c]`) for bit-exact multi-threaded resume, global-step cosine LR + 5% warmup, and per-stage profiling. |
| `include/musk_infer.h`, `src/musk_infer.c`, `src/musk_infer_cli.c` | **Separate standalone inference-only executable** (`xavier_musk_infer`) linking ZERO trainer, optimizer, continual, or CUDA code; supports `.xmsk`/`.x12s` reload, `K=1..3` reasoning budgets, early-exit threshold, ablation modes `0/1/2`, RFC-8259 safe greedy generation, and corruption rejection. |
| `include/musk_cuda.h`, `src/musk_cuda.c` | Pure C17 dynamic loader (`LoadLibraryA`/`dlopen`) for CUDA Driver + Runtime + cuBLAS + NVRTC (zero `nvcc`). Honest capability flags: `FP32=1`, `FP16_TC=(sm>=7)`, `BF16=(sm>=8)`, `FP4=0`. Includes warmed steady-state `musk_cuda_bench_gemm_nt`, NVRTC kernel self-test, and full GPU-resident `musk_cuda_cnet_train_cls` (zero per-step H2D/D2H). |
| `include/musk_capi.h`, `src/musk_capi.c` | Minimal C-ABI shared library (`xavier_musk.dll` / `libxavier_musk.so`) consumed by `research/green/xavier_musk_bridge.py`. |

## 3. Checkpoint Formats

- **`X12S` v1 (interoperable):** Compatible bit-for-bit with `xavier12_cpp` and PyTorch mirrors (`magic="X12S"`, config, `opt_step`, contiguous FP32 weights). Verified `0.0` score diff between C17 and C++20 on identical loaded weights.
- **`XMSK` v1 (exact resumable):** Stores `MuskSeqConfig`, `total_params`, `opt_step`, `data_cursor`, full `MuskRng` state, FP32 weights, AdamW first/second moments (`m_opt`, `v_opt`), and a trailing **FNV-1a64 integrity checksum** over header + all arrays. Single-byte corruption returns `MUSK_ERR_CORRUPT`.

## 4. Reproducible Build, Test & Benchmark Commands

All compiled binaries stay strictly outside Git (verified via `anra_v5.palantiri native-audit`):

```powershell
# Build all 4 targets (O3 CLI, standalone infer-only, C-ABI DLL/SO, UBSan)
py -3.14 research/green/xavier_musk_c/build.py --out <OUT_DIR> --with-ubsan

# Unit, parity, bit-exact resume, standalone inference & CUDA tests
py -3.14 -B -m unittest tests/test_xavier_musk.py -v

# Controlled 5-way benchmark + GAUNTLET v4.0 + IVIL v2.0 + Palantiri L9
py -3.14 -B -m research.green.xavier_musk_benchmark `
  --musk-build <OUT_DIR> --cpp-build <CPP_OUT_DIR> --raw-out <SCRATCH_DIR> --seq-steps 40

# Build pinned < 1 MB Kaggle 2xT4 notebook
py -3.14 -B research/green/build_xavier_musk_kaggle_notebook.py --pin <SHA> --copy-downloads
```

## 5. Verified Measurements (RTX 4050 `sm_89` + Ryzen 7 170)

Curated receipts: [`Experiment Result/Xavier-Musk-C/XAVIER_MUSK_C17_BENCHMARK.md`](../../../Experiment%20Result/Xavier-Musk-C/XAVIER_MUSK_C17_BENCHMARK.md), [`Experiment Result/Gauntlet/XAVIER_MUSK_C17_REPORT.md`](../../../Experiment%20Result/Gauntlet/XAVIER_MUSK_C17_REPORT.md).

- **Self-tests (O3 & UBSan):** `status=PASS`, `min_cos=0.999874`, `sfpe_drift=0.00e+00`, `gnp_drift=2.22e-16`, `kv_erase=4.55e-16`, `kv_unrelated=4.55e-16`, `hash_eq=1`, `corrupt_caught=1`, `cuda_sm=89`, `cuda_err=7.15e-07`.
- **ConceptNet `N=256`, `6,420` params, 80 steps (3 seeds × 3 reps):**
  - C17 CUDA/cuBLAS/NVRTC: **`45.362 ms`** (diff `2.29e-05`) vs C++20 `46.688 ms`, C17 AVX2 `68.822 ms`, C17 Scalar `221.203 ms`, PyTorch CPU `235.142 ms` (`5.18×`), PyTorch CUDA `318.609 ms` (`7.02×`).
- **ConceptNet `N=2048`, `37,540` params, 80 steps (3 seeds × 2 reps):**
  - C17 CUDA/cuBLAS/NVRTC: **`229.037 ms`** (diff `3.43e-05`) vs PyTorch CUDA `330.363 ms` (`1.44×`), PyTorch CPU `621.957 ms` (`2.72×`), C++20 `1,858.568 ms` (`8.11×`), C17 AVX2 `2,015.414 ms` (`8.80×`), C17 Scalar `9,986.654 ms` (`43.6×`).
- **`MuskSeqModel` (`124,485` true native params, anti-leakage `X12Q`, 40 steps × 2 seeds):**
  - C17 AVX2+Pool: **`21.026 step/s`** (`1,903.24 ms`) — **`6.43×` faster than C++20 `xavier12_cpp`** (`3.268 step/s`, `12,241.62 ms`) and **`10.49×` faster than C17 Scalar** (`2.005 step/s`).
  - DLL inference latency: C17 AVX2 **`2.4316 ms`** vs C++20 `4.8026 ms` (`diff=0.0`) vs C17 Scalar `15.4356 ms` (`diff=5.96e-08`).
- **GEMM Scaling (`1024×1024×1024` FP32):** Scalar `1,429.09 ms` (`1.50 GF/s`) → AVX2+FMA `57.10 ms` (`37.61 GF/s`, `25.03×`) → cuBLAS `0.4494 ms` (**`4,778.88 GF/s`**, **`3,180×`** vs scalar).
- **GAUNTLET v4.0:** `selfcheck=True`, `calibrate-v4=28/28`, `Stage 0=7/0/3/0`, `Stage 1=6/8/0/0`, `cold_exact_parity=True`, `ADAPTER_ERROR=0` (`A04=0.0442 PASS`, `E02=17.49 cases/s`; `E01` reports the Stage-0 PyTorch proxy `3,268`, whereas `IVIL-INFRA02` reports true native `124,485`).
- **GAUNTLET IVIL v2.0:** `calibrate-ivil=28/28`, `PASS=9, FAIL=5, UNSUPPORTED=14, ADAPTER_ERROR=0` (`ALG01=0.999874`, `ALG04=0.0`, `ALG05=0.0`, `ARCH02=0.2402`, `ARCH04=0.0595`, `INFRA01=503.81/s`, `INFRA02=124,485`, `INFRA03=0.0`, `INFRA04=0.0`; `COG01–05` honest FAIL after 40 steps).
- **Palantiri L9:** `doctor=GREEN_SIGNAL`, `L8 shields=10/10`, `level9_shield=True`, `native_audit=True`.

## 6. Measured Bottlenecks & Next Roadmap

1. **Vectorize causal attention (`attn_ms` hotspot):** Profiling `MuskSeqModel` C17 AVX2+Pool shows `attn_ms=7,550.75 ms` (~**71%** of worker time across threads) vs `swiglu_ms=1,320.44 ms`, `gemm_ms=1,082.18 ms`, `deltakv_ms=646.41 ms`, `loss_ms=35.22 ms`, `norm_ms=29.29 ms`, `opt_ms=5.03 ms`. Replacing scalar QK dot / PV axpy with AVX2+FMA + tiled online softmax is the highest-leverage next CPU optimization.
2. **Full GPU-resident `MuskSeqModel` BPTT:** Extend `musk_cuda.c` from ConceptNet + GEMM/norm/SwiGLU/RoPE kernels to full multi-step Delta-KV + causal attention forward/backward on GPU (starting on RTX 4050 `sm_89`, validated on Kaggle 2×T4 `sm_75`).
3. **Cognitive competence beyond runtime speed:** A fast, bug-free engine (`I01–I03` PASS, `A04` PASS, `ADAPTER_ERROR=0`) does not automatically yield strong cognitive scores (`C01–C07` remain FAIL after 40 steps). Longer multi-seed training, curriculum scaling, and Kaggle 2×T4 campaigns (`notebooks/XAVIER_MUSK_C17_CUDA_KAGGLE_T4X2.ipynb`) are required to push actual reasoning capability.
