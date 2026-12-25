# Xavier Iron — Zero-Dependency Pure Rust Continual-Learning & Sequence Engine

- **Run date (UTC):** `2026-12-25T19:58:28Z` | **Source commit:** `71301c87688c7d92d805e9fb913029c233aeebd7`
- **Toolchain:** Self-contained `rustc 1.101.0` (`x86_64-pc-windows-gnu`, `opt-level=3`, `lto="thin"`, `codegen-units=1`, `target-cpu=native`, **`AVX2+FMA`**, **zero external crates** — `std` only).
- **Crate:** [`research/green/xavier_iron_rs/`](../../research/green/xavier_iron_rs/Cargo.toml) (`xavier_iron.exe` `1,080,176` B, `xavier_iron.dll` `1,687,566` B kept outside Git).
- **Palantiri Level-8 shields:** `10/10` passed | **Unit tests (`tests/test_xavier_iron.py`):** **`6/6 PASSED` in `3.072s`**.
- **Curated JSON:** [`xavier_iron_4way_benchmark.json`](xavier_iron_4way_benchmark.json) (`X12B` shared dataset `8,775,907` B — **bit-for-bit identical** across all 4 backends).
- **GAUNTLET v4.0 reports:** [Sensor MLP (`numeric_readout` + `choice_scorer`)](../Gauntlet/XAVIER_IRON_GAUNTLET_V4.md) · [`XavierIronSeq` (`choice_scorer`, 14/14, `C03=100%` PASS)](../Gauntlet/XAVIER_IRON_SEQ_GAUNTLET_V4.md)

## Native Rust Selftests

- **`--selftest` (`AVX2+FMA`):** `gemm_err=3.021e-6`, `qr_err=4.441e-16`, `eigh_rel=2.505e-16`, `svd_err=3.997e-15`, `chol_err=1.499e-15`, **`sfpe_drift=0.000e0`**, **`gnp_drift=1.943e-16`**, **`kv_erase=4.628e-16`**, `kv_unrelated=3.041e-16`, **`status=PASS`**.
- **`--selftest-seq` (`AVX2+FMA`):** Central finite-difference BPTT across all 14 parameter spans (including Iron residual branch gates `res_gates`): 12/14 spans `1.000000`, `stem.wq=0.999997`, `thought.wq=0.999997` (**`min_cos=0.999997`**), `a03_delta=0.059348`, `a04_delta=0.232176`, `exp_steps=2.489`, `hash_eq=1`, **`status=PASS`**.

## 4-Way Bit-Identical Benchmark (`q1–q6`)

| Metric | **Xavier Iron (Pure Rust)** | Xavier 12 (Pure C++20) | PyTorch CPU | PyTorch RTX 4050 CUDA |
|---|---:|---:|---:|---:|
| **Total wall time** | **`11,438.6 ms`** | **`11,004.9 ms`** | `52,226.4 ms` | `96,833.0 ms` |
| **Rust speedup vs backend** | `1.00x` | `0.962x` (tie) | **`4.566x` faster** | **`8.465x` faster** |
| **`q1` wall time** | **`142.8 ms`** | `152.6 ms` | `4,019.4 ms` | `1,535.6 ms` |
| **`q1` SFPE / NullspaceGNP drift** | **`0.0` / `0.0`** | **`0.0` / `0.0`** | `0.0` / `3.81e-6` | `3.81e-6` / `1.34e-5` |
| **`q2` 30%-noise autonomous acc** | **`76.95%`** | `75.98%` | `76.76%` | `76.17%` |
| **`q2` Rotated transfer (`1` head)** | **`93.36%`** (`shared`) | `93.75%` (`shared`) | `94.73%` (`shared`) | `94.92%` (`shared`) |
| **`q3` wall time (12 skills)** | **`6,051.1 ms`** | `6,097.7 ms` | `30,718.6 ms` | `60,914.1 ms` |
| **`q3` 12-skill mean held-out acc** | **`93.07%`** | `93.33%` | `93.20%` | `93.95%` |
| **`q3` Exact retention / OOD FP** | **`16,896/16,896` / `0`** | `16,896/16,896` / `0` | `16,896/16,896` / `0` | `16,896/16,896` / `0` |
| **`q4` Nested / Rule rev acc** | **`96.09%` / `93.36%`** | `95.70%` / `91.99%` | `95.31%` / `92.19%` | `95.31%` / `91.80%` |
| **`q5` 4-class acc / Reg MSE** | **`92.38%` / `0.002592`** | `92.58%` / `0.002504` | `93.75%` / `0.002430` | `93.75%` / `0.002430` |
| **`q5` FastDeltaKV tombstone** | **`5.14e-16`** | `6.68e-16` | `6.22e-7` | `5.92e-7` |
| **`q5` Sleep SFPE / Anchor ret** | **`0.0` / `100%`** | `0.0` / `100%` | `0.0` / `100%` | `0.0` / `100%` |
| **`q6` 100k throughput** | **`7.36M / s`** (`1.49x` CUDA) | `11.94M / s` | `6.22M / s` | `4.94M / s` |
| **`q6` Binary reload exact** | **`true`** | `true` | — | — |

## Optimization Note

Vectorizing `silu_bwd_inplace_f` and `gemm_tn_f` with `AVX2+FMA`, fusing linear skip connections, and reusing scratch buffers cut total Rust benchmark wall time from `61.49s` to **`11.44s`** (**`5.38x` speedup**), matching C++20 (`11.00s`) and outperforming C++20 on both `q1` and `q3`.
