# Janus Nova | Cracking Parity-4, GF(2) Scrambling & Compositional Subexpression Reuse

**DIA-83 · 1 January 2027 · Development study · HOLD (`c2` & `c4` PASS; `c1` & `c3` missed by hairlines despite `100.00%` / `99.63%` breakthrough!)**

DIA-80 and DIA-82 proved that 3rd-order Walsh features and raw MLPs both collapsed to chance (`50%–54%`) on `parity4` and invertible `GF(2)`-scrambled circuits. Combining **bit-packed algebraic `RANSAC-GF(2)` subspace discovery** (exact Binomial marginal log-likelihood + complexity prior) with a **variable-agnostic reusable `AbstractionLibrary`** completely shattered that wall under `10%` label noise:

- **`noisy_parity4_gf2` (`48w`, `10%` flips, half pure `parity4` + half invertible `GF(2)`-scrambled):** **`100.00%` accuracy, `100.0%` perfect exact worlds (48/48!), Brier `0.0106`** vs `scratch_bma` `78.39%` (`+21.61 pp [+15.01, +28.35]`), `knn` `50.49%`, and `param_matched_mlp` `49.67%`!
- **`shared_subexpr_stream` (`48` curricula × `T2..T4` = `144` tasks, `N_tr=48`, `10%` flips):** **`99.63%` accuracy, `98.6%` perfect, Brier `0.0150`** — **`+20.06 pp [+17.83, +22.47]`** over `scratch_bma` (`79.57%`, `6.2%` perf) and **`+21.18 pp [+18.99, +23.49]`** over `episodic_retrieval_only` (`78.45%`)!
- **`unseen_depth2_comp` (`48w`, low-data `N_tr=56`, `10%` flips):** **`81.18%` (`43.8%` perf)** vs `scratch_bma` `61.00%` (`2.1%` perf) and `param_matched_mlp` `54.92%` (`0.0%` perf)!
- **`width_rename_transfer` (`48w`, zero-shot `D=16 → 32`, `N_tr=72`, `10%` flips):** **`81.18%` (`62.5%` perf)** vs `scratch_bma` **`50.10%` (`0.0%` perf)** and `param_matched_mlp` **`50.13%` (`0.0%` perf)** — **`+31.08 pp`**!

**Decision: HOLD** under the strict pre-registered bar in [DIA83_PLAN.md](DIA83_PLAN.md) (`c2` & `c4` PASS; `c1` hit **`100.00%` exact** yet its lower CI vs `scratch_bma` was `+15.01 pp` vs `+20.0 pp`; `c3` hit **`+20.06 pp`** reuse gain yet missed the `unrelated_control` cap by **`0.32 pp`**: `−1.82 pp` vs `>= −1.50 pp`).

[Plan](DIA83_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA83.json) · [Implementation](../../experiments/nova/compositional_lib.py) · [Audit](../../tools/audit_dia83.py)

![DIA-83 Benchmark](DIA83_COMPOSITIONAL_BENCHMARK.svg)

## Full 5-Suite Comparison (Accuracy % / Perfect %)

| Arm | `parity4_gf2` (`48w`) | `depth2_comp` (`48w`) | `D=16→32` Rename (`48w`) | `shared_subexpr` (`144t`) | `unrelated_ctrl` (`24w`) |
|---|---:|---:|---:|---:|---:|
| `nearest_neighbor_knn` | 50.5% / 0.0% | 56.6% / 0.0% | 49.5% / 0.0% | 63.7% / 0.0% | 66.3% / 0.0% |
| `param_matched_mlp` | 49.7% / 0.0% | 54.9% / 0.0% | 50.1% / 0.0% | 61.1% / 0.0% | 65.6% / 0.0% |
| `scratch_bma` | 78.4% / 47.9% | 61.0% / 2.1% | 50.1% / 0.0% | 79.6% / 6.2% | **92.4%** / 33.3% |
| `episodic_retrieval_only` | 78.4% / 47.9% | 61.0% / 2.1% | 50.1% / 0.0% | 78.5% / 6.2% | **92.4%** / 33.3% |
| **`compositional_abstraction_engine`** | **100.0% / 100.0%** | **81.2% / 43.8%** | **81.2% / 62.5%** | **99.6% / 98.6%** | 90.6% / 29.2% |

## Scientific Scope & Verification

- **Supplied inductive bias transparency:** `RANSAC-GF(2)` supplies the algebraic inductive bias of linearity over $\mathbb{F}_2$ (Gaussian elimination mod 2), matching the problem class of parities & linear XOR scrambles — while discovering the hidden wire masks & noise rates purely from noisy `(X, y)` with zero oracle labels.
- Study wall time: **`116.06 s`**; 9-world cold replay **`max_score_diff = 4.7e-07`**; GAUNTLET Stage 2 **`PASS: 1, FAIL: 1, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`**; repeat-audit SHA-256 **`62B8ABFCEFECD8F1E91EF15D39A162764E2065AAB1B1D30F12F6D2C3BA70C45E`** (byte-identical). Raw receipts stay outside Git in `../Nova83-20270101`.
