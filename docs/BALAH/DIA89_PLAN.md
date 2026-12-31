# DIA-89 Pre-Registered Plan: Architecture Discovery & Computational Scaling Curves

**Status:** Pre-registered before any DIA-89 worlds are generated (`2027-01-01`, `BALAH / Janus Nova`).  
**Unmodified prior modules:** All prior DIA-72..DIA-88 modules untouched.

## Scientific Question

Before synthesizing `JANUS NOVA ONE`, which **system organization** gives the best accuracy–calibration–compute Pareto frontier across difficulty tiers, observation budgets `N`, and ambient input widths `D`?

**Compare 5 distinct organizations on the exact same components:**
1. `monolithic_mlp`: Single generic PyTorch MLP (`width=64`, 2 layers, AdamW).
2. `sequential_pipeline`: Always runs the full chain (`width_adjusted_meta_bma` → `RANSAC-GF(2)` → `bilinear_coord_learner` / basis ridge) on every problem regardless of difficulty.
3. `parallel_ensemble`: Runs all 3 diverse engines in parallel on every problem and combines via temperature-calibrated evidence weighting (`log_bf` / validation MSE).
4. `shared_latent_workspace`: Extracts a compact shared statistical workspace summary `[abs_c1_max, c2_max, w_null, variance_ratio, is_integer, n_over_d]` and runs a **2-round iterative refinement** where round-1 posterior residual updates round-2 engine selection & calibration.
5. **`adaptive_compute_router` (Primary nominated candidate):** Inspects the fast cheap epistemic summary (`< 2 ms`):
   - **Easy / unambiguous** (`w_null <= 0.12` on fast Tier-1/2 check OR exact high-BF linear/GF(2) hit) → **early exit** (`1×` cost!).
   - **Hard / ambiguous / high-order** → escalates to `RANSAC-GF(2)` + `compositional_predict` + `bilinear`/basis fallback.
   - **Pure noise / unidentifiable** (`w_null >= 0.70` and `RANSAC-GF(2)` rejects) → **calibrated abstention** (`p = 0.5`).

## Experimental Design (Fresh Disjoint Seeds `989000000+`)

- **Difficulty tiers (`16` worlds each = `48` main worlds at `D=16, N=48`):**
  - `easy`: linear/1-wire/2-wire parity (`noise=0.05`).
  - `hard`: `parity4` + `xor_pair_and` + `cascade` (`noise=0.10`).
  - `null`: fair `Bernoulli(0.5)` noise (tests abstention & wasted compute).
- **Empirical scaling curves (`8` worlds/cell):**
  - Sample size `N in {16, 32, 64, 128}` at fixed `D = 16` (`parity3`/`xor_pair_and`/`cascade`).
  - Ambient width `D in {16, 20, 24, 32}` at fixed `N = 48` (`parity3`/`parity4`).
- Metrics: accuracy `%`, Brier, ECE, null abstention `%`, and wall-clock `ms/world`.

## Pre-Registered Adoption Criteria (`3/3` Required)

Verdict is **`ADOPT_ADAPTIVE_ROUTER`** iff all 3 pass; otherwise **`HOLD`**.

1. **`c1_pareto_efficiency`:** On the `48` main worlds, `adaptive_compute_router` stays within `<= 2.0 pp` of `parallel_ensemble` mean accuracy (easy+hard) while cutting median wall-clock latency by **`>= 25%`** vs `parallel_ensemble`.
2. **`c2_beats_monolithic_and_null_safe`:** Beats `monolithic_mlp` on easy+hard (`lower 95% CI > +10.0 pp`) AND achieves `>= 85.0%` abstention on `null` worlds.
3. **`c3_integrity_and_gauntlet`:** Cold replay `< 1e-4`, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical `DIA89.json` SHA-256.
