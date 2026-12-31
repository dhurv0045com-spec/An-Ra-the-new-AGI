# Janus Nova | Auditing the True Contribution of Neural Learning

**DIA-80 · 1 January 2027 · Diagnostic study · `FEATURE_ENGINEERING_DOMINANT_REDESIGN_NEEDED`**

Does `NovaScoutV2` (`244,898` params, trained via System-2 self-distillation) contribute genuine deep representation learning beyond its **18 programmer-supplied Walsh features** and exact System-2 BMA search?

**Blunt verified answer: mostly NO.** Under identical `(X, y)`, identical top-16 subspace budget, and identical calibrated `width_adjusted_meta_bma` downstream inference across **72 fresh `D = 64` worlds**:

- **19-parameter linear model (`linear_walsh_learned`):** **`74.05%`** (`WR 69.6%`, Brier **`0.1698`**) vs **`244,898`-parameter `novascout_g1`:** **`74.15%`** (`WR 70.2%`, Brier `0.1722`) — difference **`+0.11 pp [−0.48, +0.72]`**!
- **289-parameter linear readout on a frozen random backbone (`frozen_proj_scout`):** **`74.09%`** (`WR 71.2%`) — difference **`+0.07 pp [−0.41, +0.56]`**!
- **0-parameter fixed formula (`fixed_interaction_energy = c1_s^2 + p2_s^2 + p3_s^2`):** **`73.39%`** (`WR 67.7%`) — difference **`+0.76 pp [+0.11, +1.50]`**!
- **0-parameter `fixed_walsh_ev_max`:** **`72.07%`** (`WR 67.2%`); **1st-order `mi16`:** `60.89%` (`WR 31.6%`).
- **Smoking-gun layer lesions (`SHA-256` restored):** On `24` `D=64` worlds (`intact = 78.12%, WR 64.31%`), randomizing **`block_1` (`78.19%, WR 64.31%`)** and **`block_2` (`78.12%, WR 64.31%`)** had **ZERO negative effect** (bypassed via residual skip connections!), whereas randomizing `in_proj` (`62.11%, WR 18.13%`) or `support_head` (`60.48%, WR 12.57%`) collapsed accuracy!
- **Mathematical blind spot exposed (`parity4_d32`):** Because 4-way parity has zero 1st-, 2nd-, and 3rd-order Walsh marginals, **every single Walsh-fed competitor collapsed to chance (`51.4%–54.2%`, `0.0%` perfect)**!
- **Small positive OOD hint (`d96_zeroshot`):** On extreme unseen width `D=96` ($2^{96}$ states, 36w), `novascout_g1` hit **`76.35%` (`WR 67.5%`)**, modestly edging `fixed_walsh_ev_max` (`74.83%`, `WR 59.5%`) and `linear_walsh_learned` (`74.18%`, `WR 64.3%`).

**Decision: `FEATURE_ENGINEERING_DOMINANT_REDESIGN_NEEDED`** under [DIA80_PLAN.md](DIA80_PLAN.md) (`c1=False, c2=False, c3=False, c4=True, classical_matches_or_beats=True`). This is a **major positive scientific finding**: DIA-78's breakthrough over `MI16` (`+16..19 pp`) came primarily from supplying 2nd/3rd-order Walsh extreme-value features — directly mandating **autonomous raw-observation representation discovery (`DIA-82`)**!

[Plan](DIA80_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA80.json) · [Implementation](../../experiments/nova/neural_audit.py) · [Audit](../../tools/audit_dia80.py)

## Key Visuals

![DIA-80A Competitor Benchmark](DIA80_COMPETITOR_BENCHMARK.svg)

![DIA-80C OOD Stress Tests](DIA80_OOD_STRESS.svg)

## DIA-80A | Matched Competitor Tables (`72` worlds each, 15% noise)

| Arm | Trainable Params | `D=32` Acc | `D=32` WR | `D=64` Acc | `D=64` Perf | `D=64` WR | `D=64` Brier | `D=64` ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random16` | 0 | 60.79% | 48.5% | 59.29% | 1.4% | 26.0% | 0.2355 | 0.14 |
| `random_init_scout` | 0 | 58.96% | 24.1% | 58.70% | 0.0% | 9.9% | 0.2382 | 6.30 |
| `mi16` (1st-order) | 0 | 63.11% | 55.8% | 60.89% | 0.0% | 31.6% | 0.2302 | 0.83 |
| `bayes_order2_evidence` | 0 | 70.44% | 71.6% | 63.02% | 2.8% | 46.6% | 0.2192 | 4.29 |
| `fixed_walsh_ev_max` | 0 | 79.10% | 81.3% | 72.07% | 19.4% | 67.2% | 0.1751 | 2.68 |
| `fixed_walsh_z_max` | 0 | 79.41% | 81.5% | 72.46% | 19.4% | 66.2% | 0.1734 | 2.68 |
| `fixed_interaction_energy` | 0 | 79.60% | 83.4% | 73.39% | 18.1% | 67.7% | 0.1712 | 2.68 |
| `tree_walsh_learned` (32t) | 256 leaves | 80.14% | 83.4% | 73.33% | 20.8% | 69.2% | **0.1688** | 4.27 |
| `mlp_local_no_msg` | 114,145 | 80.36% | 84.1% | 73.39% | 19.4% | 70.8% | 0.1716 | 4.65 |
| **`linear_walsh_learned`** | **19** | 79.28% | 83.7% | **74.05%** | 19.4% | 69.6% | 0.1698 | 3.79 |
| `frozen_proj_scout` | 289 | 80.21% | 83.8% | **74.09%** | **20.8%** | **71.2%** | 0.1712 | 5.85 |
| `novascout_g0` | 244,898 | **80.45%** | **84.5%** | 73.76% | 19.4% | 71.0% | 0.1721 | 6.14 |
| **`novascout_g1`** | 244,898 | 80.38% | 84.1% | **74.15%** | 19.4% | 70.2% | 0.1722 | 6.22 |

## DIA-80B | Mechanistic Lesions & Top Gradient Features (`D=64`, `24` worlds)

- **Layer randomization (`SHA-256` exact restoration verified):** `intact = 78.12% (WR 64.31%)`, `block_0 = 77.08% (58.26%)`, **`block_1 = 78.19% (64.31%)`**, **`block_2 = 78.12% (64.31%)`**, `in_proj = 62.11% (18.13%)`, `support_head = 60.48% (12.57%)`, `all_weights = 71.16% (35.14%)`.
- **Feature-group removal:** Dropping `ev_only` (`[3, 8, 15]`) hurt `g1` **−10.54 pp** (`78.12% → 67.58%`, WR `39.7%`); dropping `order2` hurt **−5.20 pp**; dropping `order3` hurt **−7.61 pp**; dropping `z_only` slightly *helped* (`78.97%`, WR `65.2%`)!
- **Top input-gradient features:** `p2_ev (1.0835)`, `c1_ev (0.7259)`, `p2_top2 (0.6988)`, `p2_top2_exc (0.6099)`, `p3_ev (0.5922)`.

## DIA-80C | Out-of-Distribution Stress Tests

| Stress Regime | `mi16` | `fixed_walsh_ev_max` | `fixed_walsh_z_max` | `linear_walsh_learned` | `tree_walsh_learned` | `mlp_local_no_msg` | `novascout_g1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `d96_zeroshot` (`36w`) | 60.68% | 74.83% | 74.00% | 74.18% | 75.04% | 75.56% | **76.35%** |
| `parity4_d32` (`24w`, blind!) | 53.65% | 53.06% | 54.23% | 51.95% | 51.43% | 51.56% | 51.43% |
| `high_noise_30pct` (`36w`) | **58.68%** | 58.46% | 58.12% | 58.29% | 58.12% | 58.03% | 58.20% |
| `correlated_x_d64` (`36w`) | 64.71% | 80.38% | **80.56%** | 79.38% | 79.90% | 80.21% | 80.34% |

## Verification & Reproducibility

- Study wall time: **`189.68 s`** on RTX 4050; 9-world cold replay **`max_score_diff = 0.0`**; lesion `SHA-256` restoration exact; GAUNTLET Stage 2 **`PASS: 2, FAIL: 0, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`**; repeat-audit SHA-256 **`4E2AE84852B97BC7687DAFAD753D84E7DCC894FED718AC18224CF52C95EEADB5`** (byte-identical). Raw receipts & weights stay outside Git in `../Nova80-20270101`.
