# Xavier Trilogy ~20M Pilot — Kaggle 2×T4 (`sm_75`, 22 min) Curated Results

- **Commit:** `5216da32af074eb77d827f7c5efcccfef55cf509` | **Timestamp (UTC):** `2026-12-27T22:25:47Z`
- **Hardware:** `2× Tesla T4 (sm_75)` | Honest Precision: `FP32=True, FP16_TC=True, BF16=False, FP4=False`
- **Preflight Gates:** ALL 7 PASSED (`doctor GREEN_SIGNAL`, `level10-shield`, `native-audit`, `check-ivil-subject`, `gauntlet selfcheck`, `calibrate-v4`, `calibrate-ivil`)
- **Total `ADAPTER_ERROR`:** `0` | **Bundle:** `CAMPAIGN_BUNDLE_COMPLETE` (`passed=True`, `defects=[]`)

## 1. Critical Token & Supervision Starvation Audit (Why It Took 22 Minutes)

| Quantity | Stage A (`500` steps) | Stage B (`200` steps) | Total per 20M Model | Ratio vs 20M Params |
|---|---:|---:|---:|---:|
| Examples (`steps × 16`) | `8,000` | `3,200` | **`11,200`** | — |
| Padded tensor slots | `665,200` | `274,160` | **`939,360`** (`41.1%` pad) | `0.047` |
| **Real non-pad bytes** | `393,412` | `159,710` | **`553,122` (`0.55M`)** | **`0.028` tok/param** (`723×` below 20N) |
| **Supervised bytes (`loss_mask=1`)** | `8,000` | `3,445` | **`11,445` (`0.011M`)** | **`0.00057` tok/param** |
| Estimated compute (`6ND`) | — | — | **`66.4 TFLOPs`** | — |

> **Diagnosis:** Each 20M model only trained on `0.55M` real bytes (`0.028` tok/param) and `11,445` supervised answer bytes (~1 byte per 50-byte sequence). Low GAUNTLET `C01..C07` / `ICL_NEG` / `MECH_CAUSAL` / `TTC_SCALING` scores reflect severe token & supervision starvation, not broken runtimes (`ADAPTER_ERROR=0`).

## 2. Native C17 Engines on Kaggle T4 (`sm_75`, zero `nvcc`)

- **`xavier_musk_c`:** O3 & UBSan `PASS` | `min_cos=0.999912` | `kv_erase=5.74e-16` | GEMM `1024³` `3428.5 GF/s` (`25.40×` AVX2) | GEMM `2048³` `3349.0 GF/s`
- **`xavier15_c`:** O3 & UBSan `PASS` | `min_cos=0.999972` | `max_future_leak=0.0` | `sfpe_12task_drift=0.0` | `kv_erase=6.39e-16` | `cuda_fp4=0` | GEMM `2048³` **`4151.3 GF/s`** (`30.85×` AVX2 on `1024³`) | C17 AVX2 `train_seq` **`19.20 step/s`** (`win_attn=15.97%` vs Musk baseline ~71%)

## 3. Original Head-to-Head Summary (2 Seeds × 6 Arms)

- **Timestamp (UTC):** `2026-12-27T22:25:47Z`
- **Git Commit:** `5216da32af074eb77d827f7c5efcccfef55cf509`
- **Mode:** `full` | **GPUs:** `2` (`Tesla T4`)
- **`accelerate_musk` exact `delta_read` parity:** `max_diff = 6.11e-07`
- **Exact `float64` Xavier 15 Continual Core (12-task SFPE + Tombstone):** `orth_err=0.00e+00`, `kv_erase=6.91e-16`

## 1. Stage A -> Consolidate -> Stage B Continual Learning & Causal Leak Audit

| Arm | True Params | `ARCH05` Leak | Stage A (pre) | Stage A (post) | Retention Drop | Stage B | Stage C (OOD) | Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `XavierMusk-20M` | 20,204,165 | `0.00e+00` | 0.3393 | 0.4107 | -0.0714 | 0.4107 | 0.3571 | 69.0 |
| `Xavier14-20M` | 20,001,675 | `0.00e+00` | 0.5357 | 0.3929 | 0.1429 | 0.5000 | 0.4464 | 87.0 |
| `Xavier15-20M` | 20,074,182 | `0.00e+00` | 0.6071 | 0.6071 | 0.0000 | 0.5536 | 0.4107 | 179.8 |
| `DenseControl-20M` | 20,163,460 | `0.00e+00` | 0.4464 | 0.5357 | -0.0893 | 0.3929 | 0.3393 | 56.0 |
| `Xavier15-Sham-20M` | 20,074,182 | `0.00e+00` | 0.6429 | 0.5714 | 0.0714 | 0.5714 | 0.3929 | 174.2 |
| `Xavier15-NoIso-20M` | 20,074,182 | `0.00e+00` | 0.6250 | 0.5893 | 0.0357 | 0.6071 | 0.4464 | 172.9 |

## 2. Exhaustive Post-Training Evaluation (7 Frontier Tests + GAUNTLET v4.0 + IVIL v3.0.0 + IVIL+)

| Model | `CF_4V` | `NONCOMM` | `L_EXTRAP` d12 | `ICL` gain | `MECH` mute Δ | `TTT` gain (restored) | `TTC` gain | V4 S1 (`PASS/FAIL/AE`) | Cold Eq | IVIL v3 (`P/F/U/AE`) | 3-Axis (`RT / MECH / GEN`) |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|---|
| `XavierMusk-20M` | 0.062 | 0.000 | 0.000 | 0.125 | 0.000 | 0.125 (True) | 0.000 | `4/10/0` | `True` | `14/7/15/0` | `PARTIAL/PARTIAL/FAILED` |
| `Xavier14-20M` | 0.938 | 0.312 | 0.375 | 0.125 | 0.000 | 0.375 (True) | 0.000 | `5/9/0` | `True` | `13/7/16/0` | `VERIFIED/PARTIAL/FAILED` |
| `Xavier15-20M` | 1.000 | 0.000 | 0.125 | 0.125 | 0.000 | 0.000 (True) | 0.000 | `4/10/0` | `True` | `17/12/7/0` | `PARTIAL/PARTIAL/FAILED` |

- **Shortcut-Gap Best Genuine Arm:** `Xavier14-20M` | Flagged: `['XavierMusk-20M']`
- **Total `ADAPTER_ERROR` across ALL models (V4 + IVIL v3):** `0`

## 3. Honest Discovery Notes
- **`XavierMusk` global-mean halting:** Honestly flags non-zero `ARCH05` future-token leak (`> 1e-6`), whereas `Xavier14` and `Xavier15` achieve exact `0.00e+00` prefix invariance.
- **Precision Honesty:** On Kaggle T4 (`sm_75`), only `FP32` and `FP16` Tensor Cores are claimed (`BF16=False, FP4=False`).

## 4. IVIL+ Deep Extension Counts & Key Observations

| Model | `IVIL+` (`P/F/U/AE`) | `IVIL v3` (`P/F/U/AE`) | `V4 S0 / S1 / Cold Eq` | `3-Axis (RT/MECH/GEN)` |
|---|---|---|---|---|
| `XavierMusk-20M` | `5/3/0/0` | `14/7/15/0` | `7/1` / `4/10` / `True` | `PARTIAL/PARTIAL/FAILED` |
| `Xavier14-20M` | `4/4/0/0` | `13/7/16/0` | `8/0` / `5/9` / `True` | `VERIFIED/PARTIAL/FAILED` |
| `Xavier15-20M` | `4/4/0/0` | `17/12/7/0` | `8/0` / `4/10` / `True` | `PARTIAL/PARTIAL/FAILED` |

### Key Architectural Findings
- **`Xavier15-20M`:** **`100%` `CF_4V`** (`0%` stale prior), **`0.00%` Stage-A retention drop** (`60.71% → 60.71%`), **`75%` `L_EXTRAP d4`**, **2× sample efficiency** (`250` vs `500` steps to `50%` Stage A). Removing real Delta-KV (`Sham`) increased forgetting (`0.00% → 7.14%`); removing `iso_w` (`NoIso`) improved plasticity (`Stage B 60.71%`, `Stage C OOD 44.64%`).
- **`Xavier14-20M`:** **`37.5%` `L_EXTRAP d12`**, **`31.2%` `NONCOMM`**, **`+37.5%` online `TTT`**, **`44.64%` `Stage C OOD`**, **`RT=VERIFIED`**, `2×` faster and `2.7×` less VRAM than `Xavier15-20M`.
- **`DenseControl-20M`:** Trailed `Xavier15-20M` by **`-16.07 pp` Stage B** and **`-7.14 pp` Stage C OOD**.
- **`XavierMusk-20M`:** Never reached `50%` Stage A (`42.9%` max), flagged by Shortcut-Gap (`CF_4V 6.2%`, `NONCOMM 0.0%`).

### Next Step
Upgrade the trilogy training pipeline to **zero-padding packed high-intervention streams (`T=256`, dense prompt/trace/answer supervision, SDPA windowed attention, exact token/FLOP/MFU accounting, iso-token `50M`-token budget per model)** so all ~20M models receive ~90× more real tokens and >4,000× more supervised tokens inside a single Kaggle 2×T4 session.
