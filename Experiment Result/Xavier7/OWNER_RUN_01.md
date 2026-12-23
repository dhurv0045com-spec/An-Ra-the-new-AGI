# Xavier 7 (~21.9M) vs Xavier 5 (~22.1M) — Owner Run 01 (`2× Tesla T4`)

> **Status:** `OWNER_RUN_01_COMPLETED_WITH_CURATED_REPORT` (`scientifically_complete = false` — two real observatory defects honestly preserved below).

## 1. Provenance & Hardware Execution

| Field | Value |
|---|---|
| **Source archive (outside Git)** | `xavier7_kaggle_t4x2_results.zip` (`230,045` B) |
| **Archive SHA-256** | `1053d09ec979cc1d4b0632a0b90ab26a2aca73fb5ec5e4c62ef4c3581636cff3` |
| **Manifest integrity** | `25/25` files verified, `0` mismatches |
| **Timestamp UTC** | `2026-12-23T11:23:58Z` |
| **Hardware** | `2× Tesla T4` (`dual_gpu_parallel = true`) |
| **Wall time** | **`917.82 s` (`15.30 min`)**, within `450 min` budget |
| **Source notebook lineage** | `ed8cf2c4` (`notebooks/XAVIER7_KAGGLE_T4X2.ipynb`, `900,418` B; `source_commit = 000...0` inside offline unpack) |
| **Shared training stream SHA-256** | `6da2867be6a40617721d646496408d7c3798dae10698a41ee4f452805412b75e` |
| **Curated JSON** | [`owner_run_01_summary.json`](owner_run_01_summary.json) |
| **GAUNTLET v4 Handoff Bundle SHA-256** | `d421c2d4a00b23fbb3f2d4d244691c19870472e0775cbbc9d826daa84784e1ed` (`xavier5_handoff.zip` also exported) |

## 2. Exact 20M Parameter Audit

| Architecture | Core Trainable | Dual/Total Params | Memory vs Xavier 5 |
|---|---:|---:|---:|
| **Xavier 5** (`StreamEncoder` + `core`) | `22,086,149` | `44,172,298` (dual copy) | baseline |
| **Xavier 7** (unified single backbone) | **`21,932,670`** (`0.99305×`) | **`21,933,610`** | **`-50.35%`** |

## 3. Exp 1 — Exposure-Matched `~22M` Training Arena (`3` Seeds × `1,600` Steps, Batch `64`)

### 3-Seed Mean ± SD

| Arm | Pilot | Moderate | Stress | Archive | Mean Wall (s) | Mean Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `xavier5_adamw` | `90.66% ± 0.15%` | `99.25% ± 0.15%` | `90.27% ± 0.15%` | `100.00% ± 0.00%` | `48.2` | `844.6` |
| **`xavier7_muonv4`** | **`91.47% ± 0.20%`** | **`99.38% ± 0.15%`** | **`91.31% ± 0.26%`** | **`100.00% ± 0.00%`** | `272.7` | `1,067.1` |
| `xavier7_adamw` | `91.24% ± 0.46%` | `99.15% ± 0.11%` | `90.79% ± 0.44%` | `100.00% ± 0.00%` | `86.5` | `1,325.5` |

### Per-Seed Breakdown

| Seed | Arm | Pilot | Moderate | Stress | Archive | Wall (s) | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| 7101 | `xavier5_adamw` | 90.53% | 99.12% | 90.14% | 100.00% | 47.2 | 784.5 |
| 7101 | **`xavier7_muonv4`** | **91.31%** | **99.41%** | **91.60%** | **100.00%** | 268.5 | 1,004.8 |
| 7101 | `xavier7_adamw` | 91.60% | 99.22% | 90.82% | 100.00% | 83.3 | 1,263.9 |
| 7201 | `xavier5_adamw` | 90.82% | 99.41% | 90.23% | 100.00% | 48.9 | 614.7 |
| 7201 | **`xavier7_muonv4`** | **91.70%** | 99.22% | **91.11%** | **100.00%** | 276.1 | 837.3 |
| 7201 | `xavier7_adamw` | 91.41% | 99.22% | 90.33% | 100.00% | 90.3 | 1,094.6 |
| 7301 | `xavier5_adamw` | 90.62% | 99.22% | 90.43% | 100.00% | 48.6 | 1,134.5 |
| 7301 | **`xavier7_muonv4`** | **91.41%** | **99.51%** | **91.21%** | **100.00%** | 273.5 | 1,359.2 |
| 7301 | `xavier7_adamw` | 90.72% | 99.02% | 91.21% | 100.00% | 86.0 | 1,617.9 |

- **Key contrast (Seed 7101, exact McNemar, `n = 1,024`):**
  - `stress`: `X7 MuonV4` vs `X5` = **`+1.46 pp`** (`20` treatment-only vs `5` baseline-only, exact **`p = 0.00408`**, Holm-Bonferroni **`p = 0.00815`**, significant at `α = 0.05`).
  - `moderate`: `X7 MuonV4` vs `X5` = `+0.29 pp` (`4` vs `1`, exact `p = 0.375`, Holm `p = 0.375`, not significant — both near ceiling `>99%`).
- `Xavier 7 MuonV4` also beat `Xavier 7 AdamW` across all 3 metrics on mean (`+0.23 pp` pilot, `+0.23 pp` moderate, `+0.52 pp` stress) and reduced peak VRAM (`1,067` vs `1,326` MB) at higher wall time (`272.7s` vs `86.5s`, Newton-Schulz + amortized SVD).

## 4. Exp 2 — Zero-Label Unseen Sensor Drift Adaptation (`6` Regimes × `5` Arms)

| Drift Regime | X5 Frozen | X7 Frozen | X7 Naive (Ret.) | X7 Replay (Ret.) | **X7 Consolidated (Pre → Post, Ret., Viterbi Lift)** |
|---|---:|---:|---:|---:|---|
| `mild_crosstalk` | `97.27%` | `96.68%` | `96.48%` (`96.1%`) | `96.88%` (`99.6%`) | `96.68% → 95.90%` (`100.4%`, **`+34.38 pp`**) |
| **`gain_crosstalk`** | `7.03%` | `6.64%` | `5.66%` (`95.7%`) | `8.79%` (`98.8%`) | **`85.74% → 88.09%`** (`100.4%`, **`+19.79 pp`**) |
| `sign_shear` | `89.45%` | `88.87%` | `89.45%` (`97.3%`) | `89.26%` (`99.2%`) | `88.87% → 89.84%` (`100.4%`, **`+31.25 pp`**) |
| `channel_dropout` | `51.95%` | `51.37%` | `50.00%` (`96.1%`) | `51.37%` (`100.0%`) | `50.39% → 51.95%` (`100.4%`, **`+28.91 pp`**) |
| `gradual_random_walk` | `44.53%` | `41.60%` | `41.80%` (`96.1%`) | `43.36%` (`98.8%`) | `41.60% → 43.16%` (`100.4%`, **`+14.06 pp`**) |
| `adversarial_polarity_flip` | **`5.86%`** | `4.88%` | `4.30%` (`96.9%`) | `5.47%` (`99.2%`) | `0.98% → 0.98%` (`100.0%`, `+0.26 pp`) |

- **SFPE function-preserving expansion:** `+40` rank expanded with max logit drift **`1.43e-6`** (FP32 machine precision).
- **Zero archive forgetting:** `xavier7_consolidated` retained **`≥ 100.0%`** archive accuracy in all `6/6` regimes, while `naive_online` lost `2.7–4.3 pp` on every regime (`95.7–97.3%` retention).
- **Honest negative boundary:** **`adversarial_polarity_flip` (`0.98%` vs X5 `5.86%`)** failed because symmetric ZCA covariance whitening is invariant to channel sign inversions (it preserves orthogonal axes up to polarity flips) — resolving polarity flips requires a signed/prototype-anchored alignment step.

## 5. Exp 3 — Paid Active VOI Counterfactual Switching (`96` Zero-Overlap OOD Pairs)

| Policy | Both-Sides Switching | Mean Realized Utility |
|---|---:|---:|
| **`xavier7_voc`** | **`96/96 (100.00%)`** | **`0.54588`** |
| `exact_voi_oracle` | `96/96 (100.00%)` | `0.54588` |
| `fixed_answer` | `0/96 (0.00%)` | `0.52500` |
| `xavier5_confidence` | `0/96 (0.00%)` | `0.38746` |
| `always_query` | `0/96 (0.00%)` | `0.20071` |

- `firewall_zero_overlap = true` (`240` train pairs, `96` confirm pairs).
- Exact McNemar (`xavier7_voc` vs `xavier5_confidence`): `96` vs `0`, **`p = 2.52e-29`** (Holm-Bonferroni **`p = 7.57e-29`**).

## 6. Exp 4 — Unfamiliar Non-Sparse Dynamics (`8` Families × `5` Seeds) & Active EIG

| Rule Family | Split | X5 Sparse | X6 Walsh | **X7 Huber+FiLM** |
|---|---|---:|---:|---:|
| `xor_parity` | dev | `50.00%` | `87.50%` | **`88.75%`** |
| `majority_3bit` | dev | **`61.25%`** | `58.26%` | `59.32%` |
| `coupled_swap_copy` | dev | `64.06%` | `100.00%` | **`100.00%`** |
| `modular_add_carry` | dev | `60.00%` | `80.57%` | **`90.82%`** |
| `bit_permutation_cipher` | dev | `11.73%` | `100.00%` | **`100.00%`** |
| `nibble_rotate_add` | **heldout** | `20.82%` | `35.22%` | **`35.36%`** |
| `cellular_automaton_rule30` | **heldout** | `13.65%` | `61.52%` | **`63.68%`** |
| `feistel_round` | **heldout** | `4.37%` | `73.94%` | **`74.59%`** |
| **Mean across 8 families** | — | `35.73%` | `74.63%` | **`76.56%`** |

- **Family-level paired bootstrap (`2,000` resamples, X7 vs X5):** mean delta **`+40.83 pp`**, 95% CI **`[+22.59, +59.29 pp]`**, `7/8` positive / `1/8` negative (`majority_3bit`), exact sign-flip **`p = 0.01563`**.
- **X7 vs X6:** X7 matched or beat X6 on **`8/8`** families (largest gain: `modular_add_carry` **`+10.25 pp`** from the Action-FiLM residual MLP).
- **Exploration ablation (`xor_parity`):** **`active_eig`** reached **`90.63%`** (crossed `85%` by step `256`) vs **`random`** stuck at **`50.00%`** (never reached `85%`).

## 7. Exp 5 — 64-World Tombstone Memory & Compositional Planning (`Depth 2..12`)

- **Compositional planning (`12` trials/depth):** **`72/72 (100.00%)`** solved across depths `2, 4, 6, 8, 10, 12` (`12/12` each).
- **Memory capacity & tombstones (`52` distinct worlds + `12` returns + `4` explicit revocations):**
  - `x5`: `16` stored, `0/16` late worlds, `1/12` returns, `0` tombstones.
  - `x6`: `64` stored, `1/16` late worlds, `1/12` returns, `0` tombstones.
  - `x7`: `96` stored, `2/16` late worlds, `0/12` returns, **`4` tombstones, `0` ghost leaks**.
- **Honest limitation:** In the `52`-world random-walk stream (`256` steps/world), all three trackers (`x5/x6/x7`) rarely completed exact acquisition (`0–2/16` late worlds, `0–1/12` returns) because `256` unguided random transitions do not cover rare conditional bits per world; a longer or active-EIG-guided continual phase is needed to benchmark return recall cleanly.

## 8. Exp 6 — Frozen SHA-256 Causal Ablations & Sealed Confirmation (`n = 1,024`)

- **Weight custody:** SHA-256 pre/post identical (`268d15ef9026e4a3160e3d302197d287a590a3d0fd71e373bfe0fd2860e2a39e`, `weights_immutable_verified = true`).
- **Frozen causal ablations on `gain_crosstalk` (baseline = `92.58%`):**
  - `disable_whitening`: **`3.52%`** (**`-89.06 pp`**, `max_logit_delta = 12.123`) — dominant driver of zero-label drift recovery.
  - `disable_state_scan`: **`69.14%`** (**`-23.44 pp`**, `max_logit_delta = 8.215`) — proves the native `22M` `HexBlock-v8` `ContractiveStateScan` carries genuine behavioral causation!
  - `disable_subspace_adapters`: `93.36%` (`-0.78 pp`, slight positive when disabled on zero-shot frozen evaluation because `q1`-orthogonal adapters are initialized for *subsequent* online updates, not zero-shot gain shift).
- **Sealed `ConfirmLock` Confirmation (`1,024` untouched examples, cold-rescored, immutable weights):**
  - `stress`: X5 `91.70%` vs **X7 `92.29%`** (`+0.59 pp`).
  - `gain_crosstalk`: X5 `7.52%` vs **X7 `93.65%`** (**`+86.13 pp`**).

## 9. Honest Observatory Status & Two Defects to Fix Next

1. **GAUNTLET v4.0:**
   - Live `Stage 0`: X5 `PASS=7, FAIL=0, ADAPTER_ERROR=0` | X7 `PASS=7, FAIL=0, ADAPTER_ERROR=0`.
   - Live `Stage 1` (all 5 arms): `PASS=4, FAIL=0, ADAPTER_ERROR=0` (`E02 = 749.1 cases/sec` for X7!).
   - Live `Stage 2`: `FAIL=0, ADAPTER_ERROR=0`.
   - **Cold-rescore handoff (`cold_eval_x7`):** `PASS=3, FAIL=1, ADAPTER_ERROR=0` — **`I02` (`BATCH_SERIAL_PARITY_VIOLATION`, `0/4`)**, routed `G-CORR: FIX_BATCH_PADDING_MASK`. (Cause to check: `bs=1` vs `bs=32` under FP32 attention/RMSNorm accumulation or `calibrator` batch-stat gate threshold at `bs=1` vs `bs=32`!)
2. **Palantiri Level-8 Obligation Ledger:**
   - All `6/6` obligations transitioned to `COMPLETED` (`PENDING=0, BLOCKED=0, FALSIFIED=0`).
   - `evaluate_completion` returned **`scientifically_complete = false`** with a single bookkeeping defect: `OBLIGATION_UNEXECUTED_CONFIRMATION:OBL_H6_CAUSAL_AND_CONFIRM` because `OBL_H6` declares `required_job_ids=('exp6_causal_ablations', 'sealed_confirm')` while `confirmed_job_ids` only passed `('sealed_confirm',)` (wiring bug in `xavier7_campaign.py`, not missing execution).
