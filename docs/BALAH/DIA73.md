# Janus Nova | Incremental exact BMA and hierarchical compositional active discovery beyond order 4

**DIA-73 · 31 December 2026 · Development study · HOLD**

Three of four pre-registered criteria in [DIA73_PLAN.md](DIA73_PLAN.md) passed decisively:
1. **Exact speedup (`c1` PASS):** Replacing repeated full-history `bincount` scans with `IncrementalBMA` using a contiguous per-order `np.einsum` fold and `int32` addressing cut median 24-step dense active discovery from **398.0 ms to 90.7 ms** (**4.005× speedup**), with **`max_eig_diff = 0.0`**, **`max_pred_diff = 3.16e-15`**, and **100.0% identical chosen rows** across 30 fresh noisy worlds.
2. **Hierarchical passive discovery beyond order 4 (`c2` PASS):** On 168 fresh worlds across seven families (`N=96`), the normalized 3-tier `hier_bma` (Flat order ≤ 4 + Gated depth-1 branch + Pair-diverse latent 2-input compositions) raised higher-order accuracy from **85.03% to 98.24%** clean (**+13.22 pp** [8.85, 17.71]; `eps_hat` dropped **10×** from `0.1137` to `0.0114`) and from **74.80% to 83.46%** at 15% label flips (**+8.66 pp** [4.95, 12.76]). Overall accuracy across all 7 families climbed **87.04% → 93.10%** (**+6.06 pp** [4.04, 8.18]), Brier error fell more than **2×** (`0.09874 → 0.04749`), and worst order-≤ 4 guard drop was **−1.30 pp** (within the −1.5 pp limit).
3. **Controls & integrity (`c4` PASS):** Both shuffled negative controls landed inside `[45%, 55%]` (`54.06%`, `52.59%`), cold replay passed (`max_score_diff = 4.9e-09`), repeat audit matched byte for byte, and GAUNTLET Stage 2 logged **0 `ADAPTER_ERROR`s**.

**Decision: HOLD (`c3` missed on statistical precision).** In DIA-73C (`N=96`, 84 main worlds), `active96_hier_eig` reached **93.60%** overall (**75.0% perfect**) versus **92.39%** (**57.1% perfect**) for `passive96_hier` and **91.52%** (**52.4% perfect**) for `active96_flat_eig`. It beat `active96_flat_eig` reliably (**+2.08 pp** [0.33, 3.81] overall; **+3.52 pp** [0.33, 6.35] higher-order), and more than **doubled perfect-world recovery at 15% noise** (**23.8% → 57.1%** overall; **8.3% → 29.2%** higher-order). However, the paired mean-accuracy CIs vs `passive96_hier` spanned zero at **15% noise** (**+2.34 pp** [−2.05, 6.21]) and **overall** (**+1.21 pp** [−1.10, 3.27]) with only 6 reps per cell. Existing repository defaults remain unchanged.

**Coverage and scope limits.** All measurements cover synthetic binary tables of width 16 (3 order-≤ 4 guard families + 4 order-6–7 families, `64` disjoint clean test queries per world). Gauntlet Stage 2 logged `PASS: 1, FAIL: 1, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`, with cognitive benchmarks C01–C07 inapplicable to the numeric adapter. No sealed confirmation, neural scaling, or general intelligence claim is made.

[Plan](DIA73_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA73.json) · [Implementation](../../experiments/nova/hbma.py) · [Demo CLI](../../tools/hbma_predict.py) · [DIA-72](DIA72.md)

## DIA-73A | Incremental exact BMA parity & speedup

![DIA-73A speedup](DIA73_SPEEDUP.svg)

Across 30 fresh `novel` worlds (`15%` flips, 24-step dense `eig_full_distinct`, single CPU thread):

| Metric | DIA-72 `active_discover_bma` | DIA-73 `IncrementalBMA` | Delta / Result |
|---|---:|---:|---:|
| Median wall time per 24-step world | 398.0 ms | **90.7 ms** | **4.005× faster** |
| Max EIG trace difference | — | **0.00e+00** | Bit-exact |
| Max final prediction difference | — | **3.16e−15** | Machine precision |
| Identical queried rows | — | **100.0%** | 30 / 30 worlds |

**What made it fast.** Replacing fancy-index `cell_to_g` broadcasting (`40.9 ms` / 24 steps) with a contiguous per-order `np.einsum("eg,egc->gc", ...)` fold cut folding time to `3.8 ms` (> 10× faster fold) with zero approximation; switching query/candidate address sums to `int32` saved another `~10 ms` per world.

## DIA-73B | Hierarchical compositional BMA across 7 families

168 fresh worlds (`7` families × `{N=48, N=96}` × `{0%, 15%}` × `6` reps). Every group prior is strictly normalized ($\sum_S P(S) = 1.0$) so tiers compete on calibrated marginal evidence. Tier 3 (`comp`) selects the single best-`|corr(f, y)|` gate among 5 equivalence classes per unordered pair (120 pairs → top 12 distinct pairs + top 4 raw inputs) and applies the conservative full-space penalty $\log\!\left(\binom{616}{k} - \binom{16}{k}\right) + \log 3$ with pure-raw groups masked.

![DIA-73B hierarchical comparison](DIA73_HIERARCHICAL.svg)

### Aggregate results at `N=96` (and `N=48` reference)

| N | Noise | Subset | `flat_bma` | `gated_bma` (T1+T2) | `comp_bma` (T1+T3) | **`hier_bma` (T1+T2+T3)** | `hier` perf | `hier` Brier | `shuffled_hier` |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 48 | 0% | Higher-4 | 77.21% | 84.96% | 80.01% | **88.09%** | 33.3% | 0.08281 | 54.30% |
| 48 | 15% | Higher-4 | 68.03% | 68.42% | 68.16% | **68.55%** | 0.0% | 0.21952 | 52.28% |
| 96 | 0% | Guards-3 | **100.00%** | 99.57% | **100.00%** | 99.57% | 94.4% | 0.00109 | 54.08% |
| 96 | 0% | Higher-4 | 85.03% | 91.99% | 90.69% | **98.24%** | **79.2%** | **0.01431** | 53.26% |
| 96 | 0% | All-7 | 91.44% | 95.24% | 94.68% | **98.81%** | **85.7%** | **0.00865** | 53.61% |
| 96 | 15% | Guards-3 | **93.06%** | 92.88% | 92.80% | 92.62% | 38.9% | 0.04946 | 56.34% |
| 96 | 15% | Higher-4 | 74.80% | 80.47% | 77.73% | **83.46%** | **25.0%** | **0.11399** | 53.13% |
| 96 | 15% | All-7 | 82.63% | 85.79% | 84.19% | **87.39%** | **31.0%** | **0.08633** | 54.50% |
| 96 | All | All-7 | 87.04% | 90.51% | 89.43% | **93.10%** | **58.3%** | **0.04749** | **54.06%** |

- **Additive synergy of Tiers 2 & 3 (`N=96`, Higher-4 pooled):** `gated_bma − flat_bma` = **+6.32 pp** [3.87, 9.05], `comp_bma − flat_bma` = **+4.30 pp** [1.79, 7.13], and combined `hier_bma − flat_bma` = **+10.94 pp** [7.98, 14.03] (**+13.22 pp** [8.85, 17.71] clean, **+8.66 pp** [4.95, 12.76] at 15% flips).
- **Guard safety (`N=96`):** `guards_hier_minus_flat_pp` = **−0.43 pp** [−1.30, 0.00] clean and **−0.43 pp** [−1.22, 0.09] noisy (worst single family: `parity4` 0% at **−1.30 pp**).

### Per-family accuracy & mean tier weights at `N=96` (0% / 15%)

| Family | Type | `flat_bma` | `gated_bma` | `comp_bma` | **`hier_bma`** | `hier` weights (0%: F / G / C) |
|---|---|---:|---:|---:|---:|---:|
| `novel` | Guard | **100.0** / **88.8** | **100.0** / **88.8** | **100.0** / 88.3 | **100.0** / **88.8** | 0.70 / 0.14 / 0.16 |
| `parity4` | Guard | **100.0** / **96.9** | 98.7 / 96.4 | **100.0** / **96.9** | 98.7 / 96.4 | 1.00 / 0.00 / 0.00 |
| `fork` | Guard | **100.0** / **93.5** | **100.0** / **93.5** | **100.0** / 93.2 | **100.0** / 92.7 | 0.57 / 0.43 / 0.00 |
| `cascade` | Higher | 84.4 / 67.5 | **100.0** / **79.7** | 84.4 / 66.7 | **100.0** / **79.7** | 0.00 / **1.00** / 0.00 |
| `major_pairs` | Higher | 75.8 / 74.5 | 74.0 / 74.2 | **100.0** / **86.7** | **100.0** / 85.9 | 0.00 / 0.00 / **1.00** |
| `unseen_gated6` | Higher | 84.6 / 75.0 | **98.7** / **85.7** | 84.1 / 75.3 | **98.7** / **85.7** | 0.00 / **1.00** / 0.00 |
| `unseen_comp6` | Higher | **95.3** / 82.3 | **95.3** / 82.3 | 94.3 / 82.3 | 94.3 / **82.6** | 0.47 / 0.01 / 0.53 |

**Model-mismatch calibration & Tier-3 blind spot.** On clean higher-order rules, `flat_bma` attributed unmodeled structure to noise (`eps_hat = 0.1137`); `hier_bma` collapsed this **10×** to `0.0114`. Conversely, `tests/test_hbma.py` exposed a clean mathematical limitation of correlation-based Tier-3 feature selection: when the outer 3-input combiner over three latent 2-input gates is pure 3-way XOR (zero marginal correlation per gate), correlation ranking fails to surface the gates (`~72%` accuracy instead of `100%`).

## DIA-73C | Echo-safe active vs passive at `N=96`

84 fresh main worlds (`7` families × `{0%, 15%}` × `6` reps, `48` init + `48` distinct queries) plus 24 higher-order `15%` echo worlds (`cascade` + `major_pairs` × `12`). Negative control `shuffled_hier96` landed at **52.59%**.

![DIA-73C active vs passive at N=96](DIA73_ACTIVE_96.svg)

| Arm | 0% All (perf) | 15% All (perf) | 15% Higher-4 (perf) | All-84 acc (perf) | All Brier | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| `init48_flat` | 85.86% (35.7%) | 68.12% (0.0%) | 65.30% (0.0%) | 76.99% (17.9%) | 0.15316 | — |
| `init48_hier` | 92.15% (50.0%) | 68.53% (0.0%) | 67.12% (0.0%) | 80.34% (25.0%) | 0.12772 | — |
| `passive96_flat` | 89.92% (47.6%) | 83.78% (19.0%) | 76.89% (0.0%) | 86.85% (33.3%) | 0.10108 | — |
| `passive96_hier` | 98.44% (90.5%) | 86.35% (23.8%) | 81.12% (8.3%) | 92.39% (57.1%) | 0.05604 | — |
| `active96_flat_eig` | 95.80% (66.7%) | 87.24% (38.1%) | 79.95% (0.0%) | 91.52% (52.4%) | 0.07587 | 288.1 |
| **`active96_hier_eig`** | **98.51%** (**92.9%**) | **88.69%** (**57.1%**) | **82.23%** (**29.2%**) | **93.60%** (**75.0%**) | **0.04954** | 1,948.9 |
| `shuffled_hier96` | 52.42% (0.0%) | 52.75% (0.0%) | 53.84% (0.0%) | 52.59% (0.0%) | 0.29409 | — |

- **Key paired contrasts (95% bootstrap):**
  - `active96_hier_eig − active96_flat_eig`: **+2.72 pp** [1.23, 4.65] clean, **+1.45 pp** [−1.67, 4.43] noisy, **+2.08 pp** [0.33, 3.81] overall (**+3.52 pp** [0.33, 6.35] higher-order).
  - `active96_flat_eig − passive96_flat`: **+5.88 pp** [2.98, 8.85] clean, **+3.46 pp** [−0.45, 6.85] noisy, **+4.67 pp** [2.14, 6.94] overall.
  - `active96_hier_eig − passive96_hier`: **+0.07 pp** [−1.71, 1.86] clean (ceiling `98.44%`), **+2.34 pp** [−2.05, 6.21] noisy, **+1.21 pp** [−1.10, 3.27] overall (missed `c3` LB > 0).
- **Higher-order echo stressor (24 worlds, `cascade` + `major_pairs`, 15% echo noise):** `active96_hier_eig` reached **90.30%** (**41.7% perfect**, `eps_hat = 0.179`) versus `passive96_hier` **83.14%** (`29.2% perfect`, `eps_hat = 0.194`) — **+7.16 pp** [−0.002, 13.80].
- **Latency tradeoff:** `active96_hier_eig` took `1,948.9 ms` median (refreshing Tiers 2/3 every 4 steps) versus `288.1 ms` for `active96_flat_eig` (`IncrementalBMA`).

## Worked standalone demos

Running `python -m tools.hbma_predict` (seeds excluded from all study panels):
- **`cascade`, 0% noise (seed `879991`):** `passive96_flat` **90.62%** → `passive96_hier` **100.00%** (`gated=1.000`) → `active96_hier` **100.00%** (`gated=1.000`, `eps_hat = 0.0026`, `0` repeats).
- **`major_pairs`, 15% noise (seed `879992`):** `passive96_flat` **65.62%** → `passive96_hier` **100.00%** (`comp=0.7899`) → `active96_hier` **67.19%** (`comp=0.1764`, `eps_hat = 0.2179`, `0` repeats) — illustrating how early noisy draws can temporarily keep Tier-3 correlation selection below threshold until more evidence arrives.

## Verification, compute, and reproduction

- **Cold replay & determinism:** `tools.audit_hbma` replayed 6 diverse `DIA-73B` worlds (`max_score_diff = 4.9e-09`, PASS). Repeat audit produced byte-identical SHA-256 `7F4700C20E6F70861AB21ECA8E59799EFF71AA56D2A78F1B098F40CE2861DA9B` for [`DIA73.json`](../../Experiment%20Result/BALAH/DIA73.json).
- **Platform & code checks:** 12/12 Palantiri L10 & Gauntlet v4/IVIL v3 boot gates passed (`Nova73-20261231/platform/`), `native-audit` passed, `pytest -q tests/test_hbma.py tests/test_bma.py tests/test_nova.py tests/test_scout.py` passed (`56 passed in 9.65s`), and `ruff check` passed across all 6 new Python modules. Wall times on bounded single-threaded CPU (`CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=1`): `73a = 15.01 s`, `73b = 55.39 s`, `73c = 266.39 s` (~**5.6 min** total). Raw receipts stay outside Git in `../Nova73-20261231`.
- **Reproduce:**
  ```powershell
  python -m tools.study_hbma ../Nova73-20261231 --part all
  python -m tools.audit_hbma ../Nova73-20261231
  python -m tools.hbma_figures
  python -m tools.hbma_predict
  ```

## Next question (DIA-74)

Two clean gaps remain before promoting hierarchical active discovery as the research default:
1. **Power & variance at `15%` noise (for `c3`):** Run a tightly focused higher-rep confirmation (`>= 24` reps/cell on higher-order noisy families + echo) and test **higher-order Tier-3 proposal** (e.g., pairwise-interaction / spectral or DIA-71 retrieval index over the 600 latent gates) to eliminate the correlation-selection blind spot on XOR-of-gates and unlucky early draws like seed `879992`.
2. **Speed for Tier 2/3:** Apply the same per-order contiguous `np.einsum` + incremental update pattern to Tier 2 (`gated`) to shrink `active96_hier_eig` from `1.95 s` toward `< 400 ms`.
