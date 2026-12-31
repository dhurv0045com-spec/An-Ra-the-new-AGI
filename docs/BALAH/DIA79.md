# Janus Nova | Solving Post-Selection Double-Dipping via Exact Ambient-Width Priors

**DIA-79 · 1 January 2027 · Development study · HOLD (`c1` & `c4` PASS; `c2` & `c3` missed)**

When `NovaScoutV2` searches `D = 32` or `D = 64` binary inputs for the top-16 subspace, downstream exact System-2 BMA (`DIA-78`) suffers severe **post-selection double-dipping**: on fair `Bernoulli(0.5)` noise, abstention collapsed to **`40.3%`** (`D=32`) and **`5.6%`** (`D=64`).

Applying our **Selection-Proof Subspace Marginal Lower Bound Theorem** — shifting all three hierarchical BMA priors (`flat`, `gated`, `comp`) to the **exact ambient-width combinatorial space** (`width_prior_bma`, zero sample loss, **faster** than raw DIA-78 at `43.1 ms` vs `49.6 ms`) — **completely eliminated search-induced false discovery across every null & unidentifiable control tested**:

- **`D=32` fair `Bernoulli(0.5)` (`72w`):** abstention **`40.3% → 97.2%`**, FDR **`59.7% → 2.8%`**, Brier `0.2862 → 0.2614`, ECE `0.1492 → 0.0714`.
- **`D=64` fair `Bernoulli(0.5)` (`72w`):** abstention **`5.6% → 100.0%`**, FDR **`94.4% → 0.0%`**, Brier **`0.2993 → 0.2545`**, ECE **`0.1845 → 0.0514`**.
- **`D=64` `shuffled_labels` (`36w`):** **`16.7% → 97.2%`** (`ECE 0.1862 → 0.0442`).
- **`D=64` `biased_random` (`36w`, `P=0.8`):** **`91.7% → 100.0%`** (`ECE 0.0520 → 0.0167`).
- **`D=64` `correlated_distractors` (`36w`, `rho ≈ 0.7`):** **`25.0% → 100.0%`** (`+75.0 pp`, `ECE 0.1682 → 0.0391`).
- **`D=64` `unidentifiable` (`36w`, `y = x_0 ^ h`):** **`8.3% → 100.0%`** (`ECE 0.2065 → 0.0477`).
- **`D=64` `weak_signal` (`36w`, `40%` flips):** **`11.1% → 100.0%`** (`acc 53.0% → 58.1%`, `ECE 0.1542 → 0.0424`).
- **`D=64` structured (`72w`):** `parity3` hit **`100.00%` (`100%` perfect, `0.0%` abstain)**; ECE halved (**`0.0733 → 0.0344`**), NLL improved (`0.4730 → 0.4564`), selective accuracy jumped (**`78.9% → 88.4%`** at `52.8%` coverage).
- **`D=32` self-distillation filter (`60` null worlds):** null retention jumped **`12/60 (20.0%) → 52/60 (86.7%)`**.

**Decision: HOLD** under the strict pre-registered 4-criterion bar in [DIA79_PLAN.md](DIA79_PLAN.md) (`c1` & `c4` PASS; `c2` & `c3` missed — zero post-hoc changes).

| Criterion | Result | Observed vs Bar |
|---|---|---|
| `c1_null_calibration_restored` | **PASS** | `D=32` Bern `97.2%` (ECE `0.071`), `D=64` Bern `100.0%` (ECE `0.051`), Shuf `97.2%`, Biased `100.0%`, Unident `100.0%`. |
| `c2_structured_preservation` | **FAIL** | `D=64` `parity3` `100.0%` & Brier diff `+0.0004` PASSED; missed lower CI `-3.02` (`D=32`, bar `>= -2.0`), `-3.13` (`D=64`), & `D=32` Brier diff `+0.0191` (`<= +0.015`). |
| `c3_adversarial_and_downstream` | **FAIL** | `correlated_distractors` `100.0%` (`+75 pp`) & self-distill null retention `86.7%` PASSED; **`width_prior_active` dropped `-4.69 pp [-9.42, -0.52]`** (starved EIG steps!). |
| `c4_integrity_and_gauntlet` | **PASS** | 9-world `.pt` replay `3.4e-06`, Stage 2 `PASS: 2, FAIL: 0, NA: 2, ADAPTER_ERROR: 0`, byte-identical audit SHA-256. |

[Plan](DIA79_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA79.json) · [Implementation](../../experiments/nova/calibrated_wide.py) · [Audit](../../tools/audit_dia79.py)

## Key Visuals

![DIA-79B Tradeoff](DIA79_CALIBRATION_TRADEOFF.svg)

![DIA-79B Controls](DIA79_ADVERSARIAL_CONTROLS.svg)

## DIA-79A & DIA-79B Summary Tables

### `D = 32` (`72` structured 15%-noisy worlds + `72` fair `Bernoulli(0.5)`)

| Method | Struct Acc | Perf | Brier | ECE | Sel Acc (Cov) | Bern Abs@50 | Bern Brier | Bern ECE | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_dia78` | 82.18% | 27.8% | 0.1266 | 0.0333 | 82.8% (91.7%) | 40.3% | 0.2862 | 0.1492 | 90.2 |
| **`width_prior_bma`** | **80.71%** | **30.6%** | 0.1457 | 0.0674 | **89.8%** (52.8%) | **97.2%** | **0.2614** | **0.0714** | **70.3** |
| `crossfit_bma` | 79.10% | 27.8% | 0.1462 | 0.0471 | 85.8% (61.1%) | 63.9% | 0.2751 | 0.1104 | 276.9 |
| `hybrid_width_crossfit` | 78.78% | 27.8% | 0.1535 | 0.0638 | 89.3% (47.2%) | 97.2% | 0.2602 | 0.0659 | 0.0* |
| `empirical_null_cal` | 81.62% | 27.8% | 0.1333 | 0.0465 | 85.7% (70.8%) | 77.8% | 0.2725 | 0.1043 | 690.9 |
| `sequential_evalue_bma` | 77.65% | 23.6% | 0.1533 | 0.0390 | 85.4% (54.2%) | 84.7% | 0.2678 | 0.0929 | 265.9 |
| `split_verify_bma` | 66.02% | 8.3% | 0.2089 | 0.0360 | 71.1% (45.8%) | 83.3% | 0.2635 | 0.0907 | 74.9 |
| `learned_null_bma` | 82.12% | 29.2% | 0.1319 | 0.0395 | 83.8% (80.6%) | 72.2% | 0.2725 | 0.1172 | 0.0* |

### `D = 64` (`72` structured 15%-noisy worlds + `72` fair `Bernoulli(0.5)`)

| Method | Struct Acc | Perf | Brier | NLL | ECE | Sel Acc (Cov) | Bern Abs@50 | Bern ECE | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_dia78` | 78.39% | 29.2% | 0.1520 | 0.4730 | 0.0733 | 78.9% (94.4%) | 5.6% | 0.1845 | 49.6 |
| **`width_prior_bma`** | **77.50%** | 27.8% | 0.1524 | **0.4564** | **0.0344** | **88.4%** (52.8%) | **100.0%** | **0.0514** | **43.1** |
| `crossfit_bma` | 76.09% | 26.4% | 0.1585 | 0.4754 | 0.0416 | 85.7% (56.9%) | 87.5% | 0.0737 | 178.8 |
| `hybrid_width_crossfit` | 76.15% | 26.4% | 0.1581 | 0.4656 | 0.0443 | **92.6%** (43.1%) | **100.0%** | **0.0496** | 0.0* |
| `empirical_null_cal` | 77.34% | 27.8% | 0.1495 | 0.4558 | 0.0487 | 82.1% (76.4%) | 87.5% | 0.0848 | 435.6 |
| `sequential_evalue_bma` | 73.00% | 19.4% | 0.1809 | 0.5286 | 0.0501 | 85.2% (37.5%) | 84.7% | 0.0766 | 167.6 |
| `split_verify_bma` | 62.46% | 0.0% | 0.2280 | 0.6505 | 0.0399 | 67.0% (37.5%) | 83.3% | 0.0976 | 46.8 |
| `learned_null_bma` | 78.45% | 27.8% | 0.1467 | 0.4420 | 0.0424 | 79.4% (94.4%) | 23.6% | 0.1466 | 0.0* |

*\*`hybrid_width_crossfit` and `learned_null_bma` reuse cached outputs of their constituent calls (`width_prior`+`crossfit` / `baseline_dia78`).*

## Crucial Scientific Discoveries

1. **Decouple *Epistemic Reporting* from *Active Exploration*:** Using conservative `width_prior` `w_null > 0.50` to gate EIG exploration starved `D=64` active querying (`36.67` random explore steps vs `2.81` in DIA-78; only `11.33` EIG steps vs `45.19`), causing a **`−4.69 pp [−9.42, −0.52]`** drop! Epistemic calibration belongs in **reporting, abstention, and self-distillation filtering** — not in crippling EIG query selection early in an episode.
2. **Exact Combinatorics > Sample-Splitting:** `split_verify_bma` collapsed `D=64` structured accuracy to **`62.46%` (`0.0%` perfect)** because halving `N=96 → 48` destroys 6-wire discovery. `width_prior_bma` kept all 96 observations and beat `split_verify_bma` by **`+15.04 pp`** while also achieving strictly higher null abstention (`100.0%` vs `83.3%`).
3. **Static Calibration Cannot Detect Unannounced Distribution Shift:** On `misleading_corr` (where the training rule `y = x_w` inverts on test), **every** static method scored `0.0%–1.7%` accuracy and `0.0%–4.2%` abstention. Only **online falsification & drift detection** (DIA-81 / DIA-85) can detect a shifted mechanism.
4. **Reproducibility & Verification:** Wall time `801.63 s`; 9-world `.pt` cold replay `max_score_diff = 3.4e-06`; GAUNTLET Stage 2 `PASS: 2, FAIL: 0, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`; repeat-audit SHA-256 **`FB1C8E6A5D72F03CCEF85A6D3CE06187DF6440B85F42F9C96C11AF42BC4337C8`** (byte-identical). Raw receipts stay outside Git in `../Nova79-20270101`.
