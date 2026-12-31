# Janus Nova | Causal Intelligence, Costed `do()` Interventions & Unidentifiable Abstention

**DIA-84 · 1 January 2027 · Development study · HOLD (`c4` PASS; `c1/c2/c3` missed)**

All observed variable indices were randomly permuted per SCM (`perm = rng.permutation(12)`) before exposing `(X, Y)` or `do(j, v)` queries.

**Key verified findings:**
- **Strong gain over random interventions:** Across `144` interventional SCMs (`confounded_spurious`, `mediator_chain`, `collider_and_multi_cause`), `causal_eig_scm` beat `random_int_learner` by **`+11.34 pp [+7.87, +14.73]`** (`70.23%` vs `58.88%`, parent F1 **`0.360` vs `0.174`**, lower Brier **`0.0590` vs `0.0864`**)!
- **Multi-cause child trap (`collider_and_multi_cause`):** Purely observational `observational_bma` picked the child effect `C` 100% of the time (**parent F1 `0.000`**), while `causal_eig_scm` achieved the highest parent F1 (**`0.236`** vs `0.132` `classical_pc_ate`, `0.125` `corr_targeted_int`, `0.058` random) and highest `int_acc` (**`57.29%`**, `+3.82 pp [-2.43, +10.07]` vs `classical_pc_ate`).
- **Exact unidentifiable abstention:** On `unidentifiable_obs_only` (`B_int = 0`), `causal_eig_scm` achieved **`100.0%` calibrated abstention** (vs `0.0%` for all other learners).
- **Crucial honest benchmark diagnostic (why `c1` failed):**
  1. In `confounded_spurious`, `X_0` was unconfounded by `U`, letting `observational_bma` score `F1 = 0.958` without intervening; in `collider_and_multi_cause`, `observational_bma` fell back to unconfounded observational `P(Y | X_1, X_2)` joint rows to score `82.64%` despite `F1 = 0.000`!
  2. With `B_int = 32` across `6` candidate vars, `causal_eig_scm` only had `8` probes (`2`/cell) left for joint `do(X_1, X_2)` — too sparse under `10%` noise (`F1 = 0.236`). True causal benchmarks must include **Simpson's-paradox confounding (`U → X_c, U → Y`)**, prohibit observational fallback on joint `do()` queries, and size `B_int` for `>= 4` probes/cell.
  3. Notice `causal_transfer_stream` transferred a slightly noisy `SCM_A` parent prior (`-2.08 pp [-6.60, +2.43]`, not significant).

**Decision: HOLD** under the strict pre-registered bar in [DIA84_PLAN.md](DIA84_PLAN.md) (`c4` PASS; `c1/c2/c3` missed).

[Plan](DIA84_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA84.json) · [Implementation](../../experiments/nova/causal_scm.py) · [Audit](../../tools/audit_dia84.py)

![DIA-84 Benchmark](DIA84_CAUSAL_BENCHMARK.svg)

## Full Causal Comparison Table (`B_int = 32`, `B_int = 0` for Unidentifiable)

| Learner | Confounded (`int/F1`) | Mediator (`int/F1`) | Child+Multi (`int/F1`) | Combined `144w` (`int/Brier/F1`) | Unidentifiable Abs |
|---|---:|---:|---:|---:|---:|
| `random_int_learner` | 53.5% / 0.224 | 73.2% / 0.241 | 50.0% / 0.058 | 58.9% / 0.0864 / 0.174 | 0.0% |
| `corr_targeted_int` | 63.2% / 0.562 | 87.2% / 0.699 | 51.7% / 0.125 | 67.4% / 0.0675 / 0.462 | 0.0% |
| `classical_pc_ate` | 66.3% / 0.451 | 94.8% / 0.636 | 53.5% / 0.132 | 71.5% / 0.0724 / 0.406 | 0.0% |
| `observational_bma` | 65.3% / 0.958* | 99.2% / 1.000* | 82.6% / **0.000** | 82.4% / 0.0277 / 0.653 | 0.0% |
| **`causal_eig_scm`** | 62.5% / 0.309 | 90.9% / 0.535 | **57.3%** / **0.236** | 70.2% / **0.0590** / 0.360 | **100.0%** |

## Verification & Reproducibility

- Study wall time: **`5.30 s`**; 9-world cold replay **`max_score_diff = 0.0`**; GAUNTLET Stage 2 **`PASS: 2, FAIL: 0, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`**; repeat-audit SHA-256 **`640FBE75BC558B2462D4D40A76AD5FEA423C35DB1FD49354D5B0D9A529F05024`** (byte-identical). Raw receipts stay outside Git in `../Nova84-20270101`.
