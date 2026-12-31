# Janus Nova | Active Falsification, Unequal Costs & Decoupled Exploration

**DIA-81 · 1 January 2027 · Development study · HOLD (`c4` PASS; `c1/c2/c3` missed)**

Can maintaining an explicit rival-hypothesis committee and selecting cost-normalized falsifying counterexamples — decoupled from calibrated `width_prior` reporting and paired with a CUSUM surprise switch detector — outperform passive, standard EIG, and query-by-committee policies under unequal query costs, delayed feedback, echo traps, confounded decoys, mid-episode switches, and `D=64` scaling?

**Key verified findings:**
- **Decoupled `D=64` active recovery:** Removing `width_prior` from exploration gating while keeping it strictly for reporting recovered **`+4.03 pp`** of DIA-79C's drop (`72.66% → 76.69%`, vs DIA-78 `78.73%`), while preserving **`95.8%` abstention on `D=64` fair `Bernoulli(0.5)` active streams** (vs DIA-78's **`4.2%`**!).
- **Cost-normalized EIG dominated `unequal_cost_d16`:** `cost_norm_eig` hit **`80.89%` (`31.2%` perf, `33.9` queries)** vs cost-blind `standard_eig` (`77.02%`, `20.8%` perf, `24.0` queries) and `random_policy` (`70.96%`, `8.3%` perf) — buying **`+41%` more informative experiments** at the exact same `47.6` cost budget! (`active_falsifier`: **`79.95%`**, `+2.93 pp [-0.07, +5.76]` vs `standard_eig`).
- **Echo trap (`20%` flips):** `active_falsifier` led every policy at **`68.97%`** (**`+8.12 pp [+5.12, +11.20]`** vs `random_policy`, **`+3.61 pp`** vs `standard_eig` `65.36%`).
- **Two crisp diagnostic lessons:**
  1. On `ambiguous_rival_d16`, the 4-var decoy was already penalized below `0.05` by the order prior at step `1.0`, putting **all** policies at ceiling (`99.8%–100.0%`). Future falsification tests must use **equal-complexity** rival decoys.
  2. On `switching_mechanism_d16`, the CUSUM surprise detector (`thresh=4.2`) achieved `0.0%` false alarms on stable controls (`86.07%` acc) but was **too conservative** on noisy post-switch streams (`4.2%` detection, `+3.09 pp [-0.33, +6.61]` vs `standard_eig`), showing exact Bayesian changepoint posteriors (DIA-77/85) are stronger than fixed-threshold CUSUM.

**Decision: HOLD** under the strict pre-registered bar in [DIA81_PLAN.md](DIA81_PLAN.md) (`c4` PASS; `c1/c2/c3` missed).

[Plan](DIA81_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA81.json) · [Implementation](../../experiments/nova/active_falsifier.py) · [Audit](../../tools/audit_dia81.py)

![DIA-81 Benchmark](DIA81_FALSIFICATION_BENCHMARK.svg)

## Full Policy Comparison Table (`D=16` Stress Regimes, Accuracy %)

| Policy | Unequal Cost (`48w`) | Delayed-8 (`48w`) | Echo Trap (`36w`) | Decoy Rival (`48w`) | Mid-Switch (`48w`) |
|---|---:|---:|---:|---:|---:|
| `random_policy` | 70.96% (24.1q) | 65.62% | 60.85% | 99.80% | 56.48% |
| `max_disagreement_qbc` | 74.90% (24.1q) | 66.63% | 66.58% | **100.00%** | 57.52% |
| `expected_elim_policy` | 75.72% (23.9q) | 68.39% | 63.67% | **100.00%** | 55.18% |
| `standard_eig` | 77.02% (24.0q) | **69.79%** | 65.36% | **100.00%** | 55.73% |
| `learned_policy` | 79.04% (35.6q) | 66.44% | 66.67% | **100.00%** | 56.05% |
| `cost_norm_eig` | **80.89%** (33.9q) | **69.79%** | 65.36% | **100.00%** | 55.73% |
| **`active_falsifier`** | 79.95% (33.4q) | 67.90% | **68.97%** | **100.00%** | **58.82%** |

## Verification & Reproducibility

- Study wall time: **`451.90 s`**; 9-world cold replay **`max_score_diff = 0.0`**; GAUNTLET Stage 2 **`PASS: 1, FAIL: 1, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`**; repeat-audit SHA-256 **`9CBEF4BDFE98A7E246B94898B474B40342FE68A03C91654C85D0C09C4B9D1E31`** (byte-identical). Raw receipts stay outside Git in `../Nova81-20270101`.
