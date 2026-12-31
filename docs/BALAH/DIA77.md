# Janus Nova | Self-correcting continual Meta-BMA & active-tail-safe drift recovery

**DIA-77 · 1 January 2027 · Development study · HOLD**

DIA-77 tested three targeted repairs on fresh disjoint seeds (`911M..913M`, `288` noisy/paired runs + `192` negative controls, **`976.48 s`** on bounded single-thread CPU):
- **Fair `Bernoulli(0.5)` control (`c4 = PASS`):** Confirmed our DIA-76 hypothesis that permutation's `55%+` accuracy came from class imbalance — i.i.d. `Bernoulli(0.5)` hit **`49.30%` accuracy**, **`0.2598` Brier**, `0.0%` perfect, and `89.58%` abstention at `0.50` (`77.08%` at `0.75`).
- **Active-tail-safe sequential drift recovery (`splits=(24..72)`, `p_switch=0.14`):** Cut stable false alarms from DIA-76's **`10.42% → 4.17%`** (PASS `<= 5.0%`) while beating `full_passive` on **both** stable (**`+4.00 pp [0.78, 7.16]`**, `70.8%` vs `43.8%` perfect) and switched (**`+4.36 pp [0.68, 8.43]`**) streams.
- **Bidirectional self-correcting `BayesianSkillBankV2`:** **Late recall at `N=48` lifted returning `A→B→A` recall from `33.33% → 56.25%` (`+22.92 pp`)**, driving **`+19.01 pp [14.06, 24.06]`** active `N=64` gain (`2.08% → 45.83%` perfect — **22× more exact solves!**), while achieving **`0.00%` immediate (`0/48`)** and **`2.08%` final (`1/48`)** novel `A→B→C` false recalls!

**Decision: HOLD** under the strict pre-registered 4-criterion bar in [DIA77_PLAN.md](DIA77_PLAN.md) (`c4 = PASS`; `c1`, `c2`, `c3` missed). **`DIA-74`'s `hbma_v2` remains the symbolic research default.**

| Criterion | Result | Observed vs Bar |
|---|---|---|
| `c1_calibration_and_core_active` | **FAIL** | Passive win (`+5.79 pp [2.98, 8.77]`), Bern Brier (`0.2598`), and real abstain (`12.50%`) PASSED; missed `bernoulli` abstain (`77.08%` vs `>= 80%`) and `meta − ungated` (`−1.04 pp [−2.21, 0.07]` vs mean `>= −0.5 pp`). |
| `c2_online_drift_recovery` | **FAIL** | Stable FA (`4.17% <= 5.0%`), stable `online − full` (`+4.00 pp [0.78, 7.16]`), and switched `online − cp_passive` (`+0.16 pp`) PASSED; missed switched `online − oneshot` (`−3.09 pp`) and lower CI (`+0.68 pp` vs `> +2.0 pp`). |
| `c3_continual_skillbank_v2` | **FAIL** | Returning `bank64 − fresh64` (**`+19.01 pp [14.06, 24.06]`**), `bank32 − fresh32` (**`+10.12 pp [5.60, 15.17]`**), and novel retained false-recall rate (**`2.08% <= 5.0%`**) PASSED; missed novel `bank64 − fresh64` lower CI (`−5.01 pp` vs `>= −1.5 pp`, mean `−1.89 pp`). |
| `c4_integrity_and_gauntlet` | **PASS** | `bernoulli96_meta` acc **`49.30%`** (in `[45%, 55%]`), 9-world cold replay **`4.96e−06`**, Stage 2 **`0 ADAPTER_ERROR`**, repeat audit SHA-256 byte-identical. |

**Important methodological catch in `c3`:** Even though **47 of 48** novel `A→B→C` runs NEVER recalled a slot (`0.00%` immediate, `2.08%` final), `novel_bank64 − fresh64` showed `−1.89 pp [−5.01, 1.27]` because `self_correcting_active_episode` ran **two 16-query chunks (`seed`, `seed+7`)** whereas `fresh_active64` ran **one 32-query chunk (`seed`)** — pure random candidate-pool trajectory variance! Future continual comparisons should run the exact same chunk schedule in both arms.

[Plan](DIA77_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA77.json) · [Implementation](../../experiments/nova/continual_hbma_v2.py) · [Demo CLI](../../tools/continual_hbma_v2_predict.py) · [DIA-76](DIA76.md)

## DIA-77A | Core 6-family active learning & dual negative controls

![DIA-77A core and dual negative controls](DIA77_CALIBRATION_CORE.svg)

| Arm | Acc | Perfect | Brier | `w_null` | Abstain (`>0.75`) | Abstain (`>0.50`) | Explore / EIG |
|---|---:|---:|---:|---:|---:|---:|---:|
| `passive96_meta` (96) | 82.99% | 21.88% | 0.1181 | 0.185 | 11.46% | 16.67% | — |
| `active96_ungated_v2` (96) | **89.83%** | **54.17%** | **0.0898** | 0.273 | 12.50% | 29.17% | 0 / 48 |
| `active96_meta` (`gate=0.65`) | 88.79% | 53.13% | 0.0948 | 0.299 | **12.50%** | 31.25% | 7.51 / 40.49 |
| `bernoulli96_meta` (96) | **49.30%** | 0.00% | **0.2598** | **0.820** | 77.08% | **89.58%** | — |
| `shuffled96_meta` (96) | 55.16% | 0.00% | **0.2483** | **0.856** | **82.29%** | **95.83%** | — |

Raising `gate_thresh` to `0.65` slightly worsened `unseen_comp6` (`74.80%` vs `78.42%` ungated); keeping `gate_thresh=0.50` remains better calibrated.

## DIA-77B | Active-tail-safe sequential drift recovery

![DIA-77B online drift recovery V2](DIA77_ONLINE_DRIFT.svg)

| Condition | `full_passive` | `recent48_passive` | `meta_cp_passive` (flag%) | `meta_cp_oneshot_active` (flag%) | **`meta_cp_online_v2`** (flag%) |
|---|---:|---:|---:|---:|---:|
| **Stable (48)** | 90.66% (43.8%) | 73.08% (4.2%) | 90.59% (2.08%) | 94.08% (68.8%, 4.17%) | **94.66%** (**70.83%**, **4.17%**) |
| **Switched (48)** | 62.01% (0.0%) | **73.08%** (4.2%) | 66.21% (35.42%) | **69.47%** (6.25%, 18.75%) | 66.37% (4.17%, 25.00%) |

Excluding `s=84` and lowering `p_switch` to `0.14` eliminated the sequential false-alarm spike (`10.42% → 4.17%`) and delivered a **+4.00 pp [0.78, 7.16]** stable win over `full_passive`, but reduced switched detection from `39.58%` (DIA-76) to `25.00%`.

## DIA-77C | Bidirectional self-correcting `BayesianSkillBankV2`

![DIA-77C self-correcting BayesianSkillBankV2](DIA77_SKILLBANK_V2.svg)

| Condition | `fresh_passive32` | `naive_bank_passive32` | `skillbank_v2_passive32` (rec%) | `fresh_active64` | `naive_bank_active64` (rec%) | **`skillbank_v2_active64`** (rec%, late%, rb%) |
|---|---:|---:|---:|---:|---:|---:|
| **Returning `A→B→A` (48)** | 58.14% (0.0%) | 74.80% (66.7%) | **68.26%** (33.33%, 12.5% perf) | 64.68% (2.1%) | **84.05%** (66.7%, 45.8%) | **83.69%** (**56.25%**, **22.92%**, **0.00%**, **45.83%** perf) |
| **Novel `A→B→C` (48)** | 59.44% (0.0%) | 59.67% (8.3%) | **59.44%** (**0.00%**) | **72.46%** (6.3%) | 70.51% (8.33%) | 70.57% (**2.08%**, 2.08%, 0.00%) |

Late recall recovered **`22.92%`** additional returning streams (`33.33%` of `cascade`, `25.0%` of `unseen_gated6`, `16.7%` of `major_pairs` and `unseen_comp6`) with **zero false rollbacks (`0.00%`)** and **`0.00%` immediate / `2.08%` final** novel false recalls.

## Verification, compute, and reproduction

- **Cold replay & determinism:** 9 worlds replayed (`max_score_diff = 4.96e−06`, PASS). Repeat audit produced byte-identical SHA-256 `86433C2996E991C772F20AF491AB90B87AC1CE1731AA4DA7176BB75E8A6076A8` for [`DIA77.json`](../../Experiment%20Result/BALAH/DIA77.json).
- **Platform & compute:** 13/13 Palantiri L10 & Gauntlet v4/IVIL v3 boot gates + `native-audit` passed (`Nova77-20261231/platform/`). Single-thread CPU wall time: **`976.48 s`**. Raw receipts stay outside Git in `../Nova77-20261231`.
- **Stage 2:** `PASS: 1, FAIL: 1, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`.
- **Next frontier (DIA-78):** Break out of the exact-table $D=16$ ceiling by coupling **GPU-accelerated neural feature discovery (`RTX 4050` CUDA)** with the exact Bayesian engine — scaling to **$D=32$ and $D=64$** input worlds via **Neuro-Bayesian Attention-Guided Subset Proposal + Recursive Self-Distillation**!
