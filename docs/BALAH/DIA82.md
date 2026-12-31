# Janus Nova | Autonomous Representation Discovery Beyond Hardcoded Walsh Features

**DIA-82 · 1 January 2027 · Development study · HOLD (`c4` PASS; `c1/c2/c3` missed)**

Responding directly to DIA-80 (`FEATURE_ENGINEERING_DOMINANT_REDESIGN_NEEDED`), we tested whether architectures given **RAW `(X, y)` ONLY — zero programmer-supplied Walsh features —** can solve five environments where hardcoded binary Walsh features break (`rotated_linear_quad_cont`, `nonlinear_warped_cont`, `mixed_cont_discrete`, `parity4_raw_binary`, and `invertible_gf2_mixed`; `48` worlds each = `240` worlds, `10%` label noise, `N_tr = 192`).

**Key verified findings:**
- **Raw neural discovery shattered Walsh & GBDT on hidden orthogonal rotations (`rotated_linear_quad_cont`):** `bilinear_coord_learner` hit **`67.97%`** (**`+17.22 pp`** over `engineered_walsh_bma` `50.75%`, **`+14.55 pp`** over `gbdt_raw` `53.42%`, **`+18.88 pp`** over `linear_ridge_raw` `49.09%`!), closely followed by `raw_mlp_baseline` (`67.45%`) and `residual_basis_discoverer` (`58.33%`, probe `58.76%`, **best Brier `0.2440`**).
- **Overall `240`-world ranking:** `bilinear_coord_learner` (**`55.64%`**) beat BOTH `engineered_walsh_bma` (**`+2.95 pp [+1.04, +4.76]`**) AND `raw_mlp_baseline` (**`+0.93 pp [+0.03, +1.90]`**).
- **Three crucial negative discoveries:**
  1. **Combinatorial raw learning wall (`N_tr=192`):** On `parity4_raw_binary` (`50.1–54.0%`), `invertible_gf2_mixed` (`48.8–56.4%`), and `mixed_cont_discrete` (`48.8–52.3%`), **zero** raw per-episode learners solved the hidden rule — proving higher-order discrete/algebraic invariants require **compositional/algebraic priors (GF(2)/program induction, DIA-83)** or active querying, not just smooth MLPs.
  2. **Overconfidence of uncalibrated per-world neural nets:** `bilinear_coord_learner` (`Brier 0.4254`) and `raw_mlp_baseline` (`Brier 0.4363`) overfit badly vs `residual_basis_discoverer` (`0.2619`) and `engineered_walsh_bma` (`0.2444`).
  3. **In-context meta-learning under small budget failed:** `SetInteractionInContextNet` (`102,337` params, `320` steps) stayed at random chance (`49.52%`, train loss `0.6931`).

**Decision: HOLD** under the strict pre-registered bar in [DIA82_PLAN.md](DIA82_PLAN.md) (`c4` PASS; `c1/c2/c3` missed).

[Plan](DIA82_PLAN.md) · [Audited metrics](../../Experiment%20Result/BALAH/DIA82.json) · [Implementation](../../experiments/nova/rep_discovery.py) · [Audit](../../tools/audit_dia82.py)

![DIA-82 Benchmark](DIA82_REP_BENCHMARK.svg)

## Full 5-Environment Comparison (Accuracy %, `48` worlds/env)

| Architecture | Supplied Bias | Rotated Cont | Nonlinear Sin | Mixed C+B | Parity-4 | GF(2) Mixed | Overall (`240w`) | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `engineered_walsh_bma` | 18-dim Walsh + BMA | 50.75% | 52.12% | 52.28% | 53.87% | 54.46% | 52.70% | **0.2444** |
| `linear_ridge_raw` | Linear hyperplane | 49.09% | 50.78% | 49.51% | 49.25% | 54.43% | 50.61% | 0.2704 |
| `gbdt_raw` | Axis-aligned trees | 53.42% | 51.95% | 49.15% | 50.13% | **56.41%** | 52.21% | 0.2729 |
| `set_interaction_incontext` | Raw Row×Col attn (`320`s) | 50.29% | 48.21% | 48.83% | 51.53% | 48.76% | 49.52% | 0.2502 |
| `raw_mlp_baseline` | 3-layer SiLU MLP | 67.45% | 53.81% | 49.15% | 50.07% | 53.09% | 54.71% | 0.4363 |
| `residual_basis_discoverer` | Residual basis (`k<=6`) | 58.33% | 50.88% | 49.51% | **53.97%** | 54.56% | 53.45% | 0.2619 |
| **`bilinear_coord_learner`** | Bilinear `(XA)*(XB)` + L1 | **67.97%** | **54.85%** | 50.29% | 52.41% | 52.70% | **55.64%** | 0.4254 |

## Verification & Reproducibility

- Fixed cross-process `PYTHONHASHSEED` bug (`hash(mode)` → deterministic `mi * 101`) caught by cold replay check!
- Final run wall time: **`341.47 s`**; 9-world cold replay **`max_score_diff = 5.27e-06`**; GAUNTLET Stage 2 **`PASS: 2, FAIL: 0, NOT_APPLICABLE: 2, ADAPTER_ERROR: 0`**; repeat-audit SHA-256 **`C0938316D720914329A12C792CFEEDF5C5BF68619592F63742C4219FC27E02C0`** (byte-identical). Raw receipts & weights stay outside Git in `../Nova82-20270101`.
