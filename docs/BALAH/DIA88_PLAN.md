# DIA-88 Pre-Registered Plan: Cross-Domain Transfer Beyond Binary Worlds

**Status:** Pre-registered before any DIA-88 worlds are generated (`2027-01-01`, `BALAH / Janus Nova`).  
**Unmodified prior modules:** All prior DIA-72..DIA-87 modules untouched.

## Scientific Question

Prior studies (DIA-72..83, 85, 87) mostly tested binary Boolean environments.

**Can a single unified representation + empirical-Bayes shrinkage core (`UnifiedDomainCore`) — with zero task-ID metadata and NO task-specific branching — generalize across 6 diverse non-binary domains AND transfer learned structural priors from 4 source domains to 2 permanently held-out domains (`mod_arithmetic`, `physics_1d`)?**

## 6 Diverse Non-Binary Domains (`16` independent worlds each = `96` worlds, seeds `988000000+`)

**Source domains (used to fit shared cross-domain structural priors only — never test worlds):**
1. `seq_extrapolation`: Sparse autoregressive numerical sequences (`x_{t} = w_1 x_{t-1} + w_2 x_{t-2} + w_3 (x_{t-1}-x_{t-2})^2` / damped linear) -> normalized score `100 * max(0, 1 - RMSE / std_y)`.
2. `continuous_poly`: Sparse 6D continuous linear + bilinear + quadratic function with Gaussian noise (`sigma=0.10`) -> `100 * max(0, 1 - RMSE / std_y)`.
3. `graph_reachability`: 8-node directed graph pair queries (encoded as flattened `(u_onehot, v_onehot, adj_row_stats)` with zero graph solver leak!) -> accuracy `%`.
4. `resource_alloc`: Noisy diminishing-return utility curves `u(x)` across 5 channels (`sum(x)=B`) -> predicted utility ranking accuracy `%`.

**Permanently HELD-OUT domains (NEVER seen during prior estimation!):**
5. `mod_arithmetic`: Unfamiliar modular arithmetic `(a*x + b*y + c) mod M` (`M in {5, 7}`) encoded as raw continuous/integer features -> accuracy `%`.
6. `physics_1d`: Damped harmonic oscillator 1D dynamics (`x_{t+1}, v_{t+1}` from noisy `(x_t, v_t, F_t)`) -> `100 * max(0, 1 - RMSE / std_y)`.

## 5 Matched Arms

1. `mean_baseline`: Constant training-mean / majority-class floor.
2. `knn_memory`: Distance-weighted kNN (`k=5`).
3. `mlp_scratch`: Generic PyTorch MLP (`width=48`, 2 hidden layers, AdamW, `120` steps).
4. `janus_no_transfer_ablation`: Identical `UnifiedDomainCore` (including modular periodicity check) with fixed neutral isotropic priors (no source-domain meta-learning).
5. **`janus_shared_core` (Primary nominated candidate):** Identical `UnifiedDomainCore` using empirical-Bayes learned basis weights `(w_lin, w_quad, w_bilin, w_mod)` transferred from source domains onto held-out tasks (plus calibrated predictive variance & zero task-ID lookup!).

## Pre-Registered Adoption Criteria (`4/4` Required)

Verdict is **`ADOPT_CROSS_DOMAIN_CORE`** iff all 4 pass; otherwise **`HOLD`**.

1. **`c1_source_domain_dominance`:** Across the 4 source domains (`64w`), `janus_shared_core` beats `mlp_scratch` (`lower 95% CI > +5.0 pts`) AND beats `knn_memory` (`lower 95% CI > +10.0 pts`).
2. **`c2_heldout_generalization`:** On the 2 permanently held-out domains (`32w`: `mod_arithmetic` + `physics_1d`), `janus_shared_core` beats `mlp_scratch` (`lower 95% CI > +5.0 pts`) AND beats `mean_baseline` (`lower 95% CI > +15.0 pts`).
3. **`c3_positive_transfer_ablation`:** Across held-out domains (`32w`), `janus_shared_core − janus_no_transfer_ablation` mean `>= +0.5 pts` AND no domain regresses by `> 2.0 pts` vs `no_transfer`.
4. **`c4_integrity_and_gauntlet`:** Cold replay `< 1e-4`, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical `DIA88.json` SHA-256.
