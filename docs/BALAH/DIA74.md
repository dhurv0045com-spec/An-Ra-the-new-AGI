# Janus Nova | Fast Tier-2 gating, zero-correlation 6-input retrieval, and high-power active confirmation

**DIA-74 · 31 December 2026 · Development study · ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT**

**All four pre-registered criteria in [DIA74_PLAN.md](DIA74_PLAN.md) passed.** Combining fast exact Tier-2 gating (`fit_tier2_fast`), exact 1-feature Noisy-Boolean marginal log-likelihood scoring, and complement-invariant Meet-in-the-Middle XOR retrieval (`retrieve_comp_xor`) produced the strongest verified research learner in the Janus Nova lineage to date — while breaking zero-correlation 6-input circuits and confirming strong active-over-passive gains under both independent and echo label corruption:

1. **`c1` Speed, parity & zero-correlation 6-input retrieval — PASS:** `fit_tier2_fast` matched DIA-73 `_fit_tier2_gated` to **`3.33e−16`**. End-to-end 48-step active runtime dropped from **2,191.4 ms to 1,237.2 ms** (**1.776× faster with retrieval**; **1,100.6 ms / 1.989× without retrieval**). On 48 fresh zero-correlation 6-input worlds (`parity6` + `xor_gates6`), `hier_v2_retrieved` jumped from **56.77% → 100.00% clean** (**+43.23 pp** [38.93, 47.46], 100% perfect) and **47.59% → 79.49% at 15% flips** (**+31.90 pp** [21.22, 42.71], 54.2% perfect).
2. **`c2` High-power 15%-noise active confirmation (`144` worlds, `24` reps/cell) — PASS:** `active96_hier_v2` reached **91.20%** (**54.2% perfect**, Brier **0.06628**) versus **83.11%** (**17.4% perfect**, Brier **0.11635**) for equal-label `passive96_hier_v2` (**+8.09 pp** [5.87, 10.26] — **3.1× more perfect worlds**). On the 96 higher-order worlds it reached **88.17%** (**41.7% perfect**) versus **79.96%** passive (**+8.20 pp** [5.26, 11.07]) and **79.54%** flat active (**+8.63 pp** [5.88, 11.51] — **8.0× more perfect higher-order worlds**).
3. **`c3` Higher-order 15%-echo confirmation (`48` worlds) — PASS:** `active96_hier_v2` reached **90.82%** (**56.3% perfect**) versus **81.12%** (**20.8% perfect**) for `passive96_hier_v2` (**+9.70 pp** [5.08, 14.32]).
4. **`c4` Controls & integrity — PASS:** Shuffled negative controls landed at **49.32%** (DIA-74A) and **54.11%** (DIA-74B). Cold replay passed (`max_score_diff = 3.0e−09`), repeat audit matched byte for byte, and GAUNTLET Stage 2 logged **0 `ADAPTER_ERROR`s**.

**Scope of adoption.** `ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT` designates `experiments/nova/hbma_v2.py` as the **recommended research baseline for future DIA studies** on synthetic binary rule discovery. Legacy `bma.py`, `hbma.py`, and neural checkpoints remain untouched for reproducibility.

**Coverage and scope limits.** All measurements cover synthetic binary tables of width 16 (order ≤ 7, `64` disjoint clean test queries per world). Gauntlet Stage 2 logged `PASS: 1, FAIL: 1, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`, with cognitive benchmarks C01–C07 inapplicable to the numeric adapter. No sealed confirmation, neural scaling, or general intelligence claim is made.

[Plan](DIA74_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA74.json) · [Implementation](../../experiments/nova/hbma_v2.py) · [Demo CLI](../../tools/hbma_v2_predict.py) · [DIA-73](DIA73.md)

## DIA-74A | Zero-correlation 6-input circuits & Tier-2 acceleration

![DIA-74A zero-correlation 6-input recovery](DIA74_ZERO_CORR.svg)

48 fresh worlds (`parity6` and 3-way XOR of 2-input gates `xor_gates6`, `N=96`, paired at `0%` and `15%` flips; shuffled pooled control **49.32%**):

| Noise | Family | `flat_bma` | `hier_v1_corr` (DIA-73) | **`hier_v2_retrieved`** | `active96_hier_v2` | `shuffled_v2` |
|---:|---|---:|---:|---:|---:|---:|
| 0% | `parity6` | 51.82% | 51.56% | **100.00%** (100% perf) | **100.00%** (100% perf) | 46.22% |
| 0% | `xor_gates6` | 63.28% | 61.98% | **100.00%** (100% perf) | **100.00%** (100% perf) | 47.01% |
| 0% | **Pooled** | 57.55% | 56.77% | **100.00%** (**+43.23 pp**) | **100.00%** (**+43.23 pp**) | 46.61% |
| 15% | `parity6` | 49.61% | 48.83% | **74.35%** (41.7% perf) | 57.55% (16.7% perf) | 51.56% |
| 15% | `xor_gates6` | 45.96% | 46.35% | **84.64%** (66.7% perf) | 68.62% (41.7% perf) | 52.47% |
| 15% | **Pooled** | 47.79% | 47.59% | **79.49%** (**+31.90 pp**) | 63.09% (+15.49 pp) | 52.02% |

- **Honest active-vs-passive observation on noisy zero-corr:** Under 15% flips, passive `hier_v2_retrieved` (**79.49%**) beat `active96_hier_v2` (**63.09%**). Because early noisy samples before retrieval locks onto the 6-input circuit offer zero marginal correlation, active queries driven by Tiers 1/2 skew the sample distribution away from uniform random, lowering subsequent 16-bit slice collision odds. Running retrieval on uniform exploration slices (or delaying EIG selection while `eps_hat` stays elevated and all tiers disagree) is a clean follow-up hypothesis.
- **Tier-2 acceleration (20 `cascade` 15% worlds):** `fit_tier2_fast` matched DIA-73 `_fit_tier2_gated` to **`3.33e−16`**. Median 48-step active wall time fell from **2,191.4 ms** to **1,100.6 ms** (**1.989×** without retrieval) and **1,237.2 ms** (**1.776×** with retrieval via `need_clean=False` inner folding and 24-slice retrieval every 2nd refresh).

## DIA-74B | High-power 15%-noise active confirmation (144 worlds)

24 fresh reps per family across 6 families (`48` order-≤ 4 guard worlds + `96` higher-order worlds, `48` init + `48` echo-safe distinct queries = `96` labels). Negative control `shuffled_hier_v2` landed at **54.11%**.

![DIA-74B high-power active 15% confirmation](DIA74_ACTIVE_15PCT.svg)

| Subset | `passive96_flat` | `passive96_hier_v2` | `active96_flat_eig` | **`active96_hier_v2`** | `hier_v2` perf | `hier_v2` Brier |
|---|---:|---:|---:|---:|---:|---:|
| Guards (48) | 90.27% (29.2%) | 89.39% (22.9%) | **97.82%** (83.3%) | 97.27% (79.2%) | 79.2% | 0.01926 |
| Higher-order (96) | 74.35% (1.0%) | 79.96% (14.6%) | 79.54% (5.2%) | **88.17%** (**41.7%**) | **41.7%** | **0.08978** |
| **All (144)** | 79.65% (10.4%) | 83.11% (17.4%) | 85.63% (31.3%) | **91.20%** (**54.2%**) | **54.2%** | **0.06628** |

### Per-family accuracy (and exact perfect-world rate) at 15% noise

| Family | `passive96_flat` | `passive96_hier_v2` | `active96_flat_eig` | **`active96_hier_v2`** | Δ Active vs Passive `hier_v2` |
|---|---:|---:|---:|---:|---:|
| `novel` (Guard) | 92.25% (37.5%) | 91.93% (29.2%) | **99.09%** (83.3%) | 98.11% (75.0%) | **+6.18 pp** |
| `fork` (Guard) | 88.28% (20.8%) | 86.85% (16.7%) | **96.55%** (83.3%) | 96.42% (83.3%) | **+9.57 pp** |
| `cascade` (Higher) | 74.35% (0.0%) | 81.51% (16.7%) | 79.23% (0.0%) | **90.23%** (41.7%) | **+8.72 pp** |
| `major_pairs` (Higher) | 70.18% (0.0%) | 77.60% (20.8%) | 74.80% (4.2%) | **88.54%** (**62.5%**) | **+10.94 pp** |
| `unseen_gated6` (Higher) | 72.72% (0.0%) | 79.56% (12.5%) | 82.75% (4.2%) | **89.00%** (37.5%) | **+9.44 pp** |
| `unseen_comp6` (Higher) | 80.14% (4.2%) | 81.18% (8.3%) | 81.38% (12.5%) | **84.90%** (25.0%) | **+3.72 pp** |

**Paired 95% bootstraps (5,000 resamples):**
- `active96_hier_v2 − passive96_hier_v2`: **+8.09 pp** [5.87, 10.26] all · **+8.20 pp** [5.26, 11.07] higher-order · **+7.88 pp** [4.79, 11.04] guards.
- `active96_hier_v2 − active96_flat_eig`: **+5.57 pp** [3.58, 7.56] all · **+8.63 pp** [5.88, 11.51] higher-order.
- `active96_flat_eig − passive96_flat`: **+5.98 pp** [4.04, 7.89] all.

Notice also how active experimentation unlocked **higher-order tier discovery**: on `major_pairs`, `active96_hier_v2` drove mean `comp` tier weight from `0.305` (passive) to **`0.629`**, tripling exact perfect-world recovery (`20.8% → 62.5%`).

## DIA-74C | Higher-order 15%-echo confirmation (48 worlds)

![DIA-74C echo and speedup](DIA74_ECHO_SPEED.svg)

| Family | `passive96_hier_v2` | **`active96_hier_v2`** (distinct rows) | Δ Active − Passive |
|---|---:|---:|---:|
| `cascade` (24) | 79.10% (8.3% perf) | **87.04%** (33.3% perf) | +7.94 pp |
| `major_pairs` (24) | 83.14% (33.3% perf) | **94.60%** (**79.2% perf**) | +11.46 pp |
| **Pooled (48)** | 81.12% (20.8% perf, Brier 0.137) | **90.82%** (**56.3% perf**, Brier **0.072**) | **+9.70 pp [5.08, 14.32]** |

## Worked standalone demos

Running `python -m tools.hbma_v2_predict` (excluded seeds):
- **`parity6`, 0% noise (seed `889991`):** DIA-73 `hier_v1_corr` **45.31%** → DIA-74 `hier_v2_retrieved` **100.00%** (`48` slice hits, `comp=1.000`) → active **100.00%** (`48` hits, `0` repeats).
- **`xor_gates6`, 15% noise (seed `889992`):** DIA-73 `hier_v1_corr` **59.38%** → DIA-74 `hier_v2_retrieved` **59.38%** (`2` slice hits, below `min_hits=3`, `comp=0.064`) → active **45.31%** (`2` hits, `0` repeats) — honestly illustrating a noisy draw that fell just short of the `min_hits=3` retrieval threshold.

## Verification, compute, and reproduction

- **Cold replay & determinism:** `tools.audit_hbma_v2` replayed 6 worlds (`3` zero-corr + `3` noisy `74b`, `max_score_diff = 3.0e−09`, PASS). Repeat audit produced byte-identical SHA-256 `3A3813D706961FA3E456E56747DC599F5488D8247517E88B743CF0E99F34ECF6` for [`DIA74.json`](../../Experiment%20Result/BALAH/DIA74.json).
- **Platform & code checks:** 12/12 Palantiri L10 & Gauntlet v4/IVIL v3 boot gates passed (`Nova74-20261231/platform/`), `native-audit` passed, `pytest -q tests/test_hbma_v2.py tests/test_hbma.py tests/test_bma.py tests/test_nova.py tests/test_scout.py` passed (`70 passed in 11.82s`), and `ruff check` passed across all 6 new DIA-74 modules. Wall times on bounded single-thread CPU (`CUDA_VISIBLE_DEVICES=-1`, `OMP_NUM_THREADS=1`): `74a = 174.21 s`, `74b = 262.89 s`, `74c = 68.86 s` (**8m26s** total). Raw receipts stay outside Git in `../Nova74-20261231`.
- **Reproduce:**
  ```powershell
  python -m tools.study_hbma_v2 ../Nova74-20261231 --part all
  python -m tools.audit_hbma_v2 ../Nova74-20261231
  python -m tools.hbma_v2_figures
  python -m tools.hbma_v2_predict
  ```

## Next frontier (DIA-75)

1. **Closing the noisy zero-correlation active gap:** Test **uncertainty-gated uniform exploration** (interleave random uniform rows whenever `eps_hat` is elevated and `retrieval_hits < min_hits`) to recover the passive `79.49%` vs active `63.09%` gap on noisy `parity6`/`xor_gates6` without hurting the `+8.09 pp` gain on the other six families.
2. **Transfer to neural/real-world regimes & deeper rules:** Distill the verified `hbma_v2` posterior & active query policy into a lightweight neural proposer/policy (fixing the historical Scout-vs-Energy tie), and test depth-2 trees / non-binary discrete variables / streaming concept drift under `hbma_v2`.
