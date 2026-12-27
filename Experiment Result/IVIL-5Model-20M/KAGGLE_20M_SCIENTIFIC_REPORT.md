# Kaggle 2×T4 6 × ~20M AGI Campaign — Full Scientific Analysis & Next-Gen Blueprint

- **Date:** `2026-12-27` | **Branch:** `anra-hexcore` | **Pinned Source Commit:** `178e2233f9daf7ff945962d8d1f072ad65fef476`
- **Source Archive (kept outside Git):** `results.zip` (`1,999` entries, `799.6 MiB` uncompressed; includes all 6 trained `.pt` checkpoints + `80.8 MB` `.xirs` & `.x12s` native binaries)
- **Completeness:** Waves 1–3 completed **all 6 ~20M models** (`summary.json`, `frontier_battery.json`, per-model `IVIL v2.0`, per-model `IVIL+ Deep`), plus Kaggle Linux `discover` (`IVIL v2.0`: **`PASS=63, FAIL=14, ADAPTER_ERROR=0`**; `IVIL+`: **`PASS=33, FAIL=15, ADAPTER_ERROR=0`**). Note: post-wave `joint_*` / `AGI_DISCOVERY_SYNTHESIS.md` files were not present in `results.zip`.

---

## 1. Master 6 × ~20M Leaderboard (3-Stage Continual `A→B→C` + 7 Frontier Stress Tests)

| Model | True Params | Train Time | Loss A / B / C | Acc A (pre) | A→C | B→C | C | Forget A | `CF_4V` | `NONCOMM` | Depth-12 | `ICL` Gain | `TTT` Gain | `TTC` Gain |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`xavier12_20m`** | `20,185,860` | `1,763s` | `1.566 / 1.828 / 0.865` | `0.406` | `0.219` | **`0.344`** | **`0.500`** | `+0.188` | **`1.000`** | `0.250` | **`0.250`** | `+0.000` | **`+0.250`** | `+0.000` |
| **`xavier10_20m`** | `20,199,114` | `283s` | `0.567 / 0.505 / 0.797` | **`0.438`** | `0.281` | `0.250` | `0.406` | `+0.156` | **`0.875`** | `0.000` | `0.000` | `+0.125` | **`+0.250`** | **`+0.125`** |
| **`xavier_iron_20m`** | `20,204,171` | `1,169s` | `1.550 / 0.681 / 1.586` | `0.406` | `0.281` | `0.219` | `0.438` | `+0.125` | `0.062` | `0.062` | **`0.250`** | `+0.250` | **`+0.250`** | `+0.000` |
| **`xavier_cpp_20m`** | `20,204,165` | `1,149s` | `0.418 / 1.775 / 1.805` | `0.281` | `0.312` | `0.125` | `0.438` | **`-0.031`** | `0.062` | **`0.312`** | `0.000` | **`+0.375`** | **`+0.250`** | `+0.000` |
| **`briareus_v4_20m`** | `20,168,654` | `83s` | `0.250 / 0.0002 / 0.250` | `0.156` | `0.344` | `0.062` | `0.125` | `-0.188` | `0.000` | `0.000` | `0.125` | `+0.000` | `+0.000` | `+0.000` |
| **`transformer_control_20m`** | `20,528,013` | `107s` | `0.250 / 0.0001 / 0.250` | `0.125` | `0.312` | `0.250` | `0.188` | `-0.188` | `0.000` | `0.000` | `0.125` | **`+0.375`** | `-0.125` | `+0.000` |

> [!WARNING]
> **Critical Discovery #1 — Non-Causal Future-Token Shortcut in `briareus_v4_20m` & `transformer_control_20m`:** Both `Briareus V4` (`RoPESpanParser.encode_sequence`) and `MatchedTransformerBaseline` use **bidirectional self-attention** (designed for full-program reading, NOT autoregressive byte LM). Under next-byte prediction they achieved near-zero training loss (`0.0001–0.0002` in Stage B!) by peeking at the target byte in the future — which immediately collapsed to **`0.000` `CF_4V`**, **`0.000` `NONCOMM`** (`100%` order collapse), and **`0.125–0.188`** Stage C causal accuracy. All `acc_mute = 1.0` readings on those two models are `_pick_best` tie-break artifacts when zeroed logits pick candidate index `0` (gold).

---

## 2. Five Major Scientific Findings

### 1. `xavier12_20m` Achieved **100% (`16/16`)** 4-View Counterfactual Joint Consistency & Best Continual Plasticity
- **`CF_4V = 1.000`** (`0.0%` stale-prior rate), lowest `NONCOMM` order collapse (`0.0625`), highest `Stage C` (`0.500`), highest `B→C` retention (`0.344`), tied-best `Depth-12` (`0.250`), and **`+0.250` online alien-rule `TTT_ADAPT` with `0.000` Stage-A retention drop** (bit-exact restore verified).
- **Float64 Nullspace Fix Verified:** `xavier12_20m` kept `IVIL-EXT-ALG11 = 0.99995`, `IVIL-EXT-ALG12 = 146.75` (PASS), and `IVIL-EXT-ALG14 = 1.547` (PASS).

### 2. `xavier10_20m` Delivered Genuine Trained Causal Expert Proof & Confirmed the μP Init Fix at 20M
- **μP Fix Verified at Full 20M:** Changing `self.shifts` from exact `0.0` to `1e-2` dropped `IVIL-EXT-ALG12` ratio spread from **`3.94e+09` (FAIL)** to **`221.38` (PASS)**.
- **Best Trained Causal Coupling (`MECH_CAUSAL`):** Only model with genuine positive mute drop (**`0.500 → 0.250`, Δ=`+0.250`**; `IVIL-ARCH02 = 0.5034`, 3×–37× higher than every rival!).
- **Strongest Fast Competitor:** **`87.5%` `CF_4V`** (`0.0%` stale prior), highest `Stage A` (`0.438`), ONLY model with positive **`TTC_SCALING` (`+0.125`)**, and **6.2× faster training** than `xavier12_20m` (`282.9s` vs `1,763.3s`).

### 3. Native C++20 (`X12S`) & Rust (`XIRS`) — Distinct Cognitive Strengths + Linux Speed & Parity Proof
- **`xavier_cpp_20m` (`X12S`, `80.8 MB`):** Led **`NONCOMM` (`0.3125`)**, tied-best **`ICL_NEG` (`0.500` clean 4-shot, `+0.375` gain, `+0.375` corruption sensitivity)**, zero Stage-A forgetting (`-0.031`), and was the **ONLY** recurrent model keeping **`IVIL-ARCH04` adaptive halting causally coupled (`0.370` PASS)**.
- **`xavier_iron_20m` (`XIRS`, `80.8 MB`):** Led **`IVIL-COG03` tombstone memory (`0.375`)**, **`IVIL-ALG01` (`1.000` PASS)**, **`IVIL-EXT-ALG14` preconditioning (`2.000` PASS)**, Stage-A long horizon (`0.469`), and Kaggle Linux native runtime speed:
  - **Xavier Iron (Rust AVX2+FMA):** **`0.0109 ms`** B=1 p50, **`1,343,426 sps`** — **`12.24×` faster than Python CUDA** and **`1.68×` faster than C++20**!
  - **Xavier C+ (C++20 AVX2+FMA):** **`0.0183 ms`** B=1 p50, **`1,150,653 sps`** — **`7.29×` faster than Python CUDA**!
- **Kaggle Linux Cross-Language Parity (`QUALIFICATION_20M.json`):**
  - C++20 `X12S` `.so`: **`max_diff = 4.77e-07`** (`0.0` on 2 of 3 probes).
  - Rust `XIRS` `.so`: **`max_diff = 9.54e-07`** (`0.0` on probe 2).

### 4. Trained 20M IVIL v2.0 & IVIL+ Deep Key Matrices
- **Trained 20M `IVIL+ Deep` (ALL 0 `ADAPTER_ERROR`s!):**
  - `IVIL-EXT-ALG11` (rank plasticity): **6/6 PASS** (`0.992–0.99996`).
  - `IVIL-EXT-ALG12` (μP ratio spread): **6/6 PASS** (`23.5–221.4`).
  - `IVIL-EXT-ALG13` (gradient noise SNR): **6/6 PASS** (`0.245–0.289`).
  - `IVIL-EXT-ALG14` (preconditioning gain): **6/6 PASS** (untrained was `0/6`! Trained led by `xavier_iron_20m = 2.00`, `xavier_cpp_20m = 1.93`).
  - `IVIL-EXT-ARCH10` (OOD horizon): **5/6 PASS** (`transformer_control_20m` failed `0.368`).
  - **`IVIL-EXT-ARCH11` (representation isotropy):** **1/6 PASS** (all 5 causal models collapsed to `0.007–0.061`, `< 0.08` threshold — **shared frontier bottleneck #1!**).
  - **`IVIL-EXT-ARCH12` (channel modularity):** **0/6 PASS** (`0.005–0.021`, `< 0.10` threshold — **shared frontier bottleneck #2!**).
  - **`IVIL-EXT-ARCH13` (ECE / OOD calibration):** **0/6 PASS** (all trained models dropped to `0.0` AUROC under overconfident softmax — **shared frontier bottleneck #3!**).
- **Shared Untrained-to-Trained Bottleneck Note:** All 6 models also failed `IVIL-COG01..05` (hard zero-shot GAUNTLET cognition suite), consistent with severe undertraining (`9,600` Stage-A examples for `20M` params).

### 5. Harness Issues Diagnosed for the Next Iteration (Zero Silent Failures)
1. **Per-worker `IVIL-ALG06` & `IVIL-ARCH05` `ADAPTER_ERROR`s (2 per model in worker path):** Worker path omitted the math-SDPA wrapper (present in `local_discover`) for `IVIL-ALG06`, and passed a `lambda` instead of an `nn.Module` to `audit_causal_future_mask` for `IVIL-ARCH05`.
2. **`_pick_best` tie-break bias:** Candidate list placed `gold` at index `0`, so zeroed/tied logits during `mute` ablation artificially scored `1.0` on non-causal models. Shuffle candidate order in evaluation!
3. **`Briareus V4` causal-LM compatibility:** Add `is_causal=True` option to `RoPESpanParser` / `MatchedTransformerBaseline` before comparing them autoregressively against causal byte-LM models.

---

## 3. Evidence-Backed Next-Gen AGI Hybrid Blueprint
1. **Backbone & Continual Memory:** `Xavier 12` **float64 `NullspaceGNP` + `SFPE`** (`CF_4V = 1.000`, `Stage C = 0.500`, `0.0` `TTT_ADAPT` forgetting).
2. **Routing & Training Speed:** `Xavier 10` **μP-fixed centroid-routed SiLU experts** (`IVIL-ARCH02 = 0.503`, `TTC +0.125`, **6× faster** than dense DeltaKV layers).
3. **Fast Working Memory & Native Runtime:** `Xavier Iron` **Rust AVX2+FMA `IronDeltaKV`** (`12.24×` faster than Python CUDA on Linux, `IVIL-COG03 = 0.375`, `ALG14 = 2.00`, `XIRS` parity `9.54e-07`).
4. **Adaptive Halting & In-Context Induction:** `Xavier C+` **mean-pooled PonderNet halting** (`IVIL-ARCH04 = 0.370` PASS, `NONCOMM = 0.312`, `ICL_NEG = +0.375`).
5. **Next Campaign Fixes (Before Scaling to 50M / Longer Steps):**
   - Fix `IVIL-ARCH05` (`model` vs `lambda`), `IVIL-ALG06` (math SDPA in workers), and shuffle candidate order in `_pick_best`.
   - Enforce `is_causal=True` in `Briareus V4` / Transformer byte-LM comparisons.
   - Add **VICReg/covariance isotropy loss** (`ARCH11`), **router load-balance + diversity loss** (`ARCH12`), **label smoothing + energy-based OOD abstention head** (`ARCH13`), and scale Stage A from `1,200 → 10,000+` steps with **multi-seed replication**.
