# DIA-80 Pre-Registered Plan: The True Contribution of Neural Learning

**Status:** Pre-registered before any DIA-80 training or evaluation worlds are generated (`2027-01-01`, `BALAH / Janus Nova`, following DIA-79).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, `neuro_bma.py`, and `model.py`.

## Scientific Question

DIA-78 showed that `NovaScoutV2` (`244,898` params, fed 18 engineered 1st/2nd/3rd-order Walsh features) beat `MI16` by `+19.05 pp` (`D=32`) and `+16.17 pp` (`D=64`). However, `MI16` only inspects **1st-order** mutual information, whereas `NovaScoutV2` receives **1st-, 2nd-, and 3rd-order Walsh correlations + extreme-value thresholds**!

**What does the trained `NovaScoutV2` genuinely learn that cannot be explained by its 18 engineered Walsh features and exact System-2 BMA search — or can a 0-parameter fixed Walsh formula, 19-parameter linear model, or classical tree ensemble match or beat it at identical feature and compute budgets?**

## 12 Matched Competitors (Identical `(X, y)`, Features, Top-16 Budget & Downstream System-2 Engine)

Every selector receives the **exact same `(X, y)`** and feeds its top-16 selected variables into the **exact same calibrated `width_adjusted_meta_bma`** System-2 engine:

1. `random16` (0 params): deterministic random 16 variables.
2. `mi16` (0 params): exact 1-feature binary mutual information.
3. `fixed_walsh_ev_max` (0 params): `max(c1_ev, p2_ev, p3_ev)`.
4. `fixed_walsh_z_max` (0 params): `max(c1_z, p2_z, p3_z)`.
5. `fixed_interaction_energy` (0 params): `c1_s^2 + p2_s^2 + p3_s^2`.
6. `bayes_order2_evidence` (0 params): exact Beta-Binomial marginal log-likelihood sum over order-1 and order-2 subsets containing variable `j`.
7. `linear_walsh_learned` (19 params): logistic regression on the 18 Walsh features trained on the **exact same** `distill_d16.npz` 540-world split & `weighted_support_loss`.
8. `tree_walsh_learned` (classical GBDT): pure-NumPy 32-tree depth-3 gradient-boosted ensemble on the 18 Walsh features + 3 global max-EV stats, trained on the **exact same** `distill_d16.npz` split.
9. `random_init_scout` (244,898 untrained params): freshly initialized `NovaScoutV2(width=96, depth=3)`.
10. `frozen_proj_scout` (289 trainable readout params: `LayerNorm(96)+Linear(96,1)`): frozen random `in_proj + 3 EquivariantBlocks`, training ONLY `support_head` on `distill_d16.npz`.
11. `mlp_local_no_msg` (114,145 trainable params, **NO** cross-variable message passing): width=96 depth=3 residual MLP applied per variable independently on `distill_d16.npz` — isolates **equivariant message passing**.
12. `novascout_g0` & `novascout_g1` (244,898 params): cold-loaded DIA-78 checkpoints (`../Nova78-20261231/models/`).

## Fresh Disjoint Seed Blocks & Hardware Policy

- **Hardware:** RTX 4050 Laptop GPU (`cuda`, `< 150 MB` VRAM, `< 82°C`); single-thread CPU (`OMP_NUM_THREADS=1`).
- **Raw artifacts (OUTSIDE Git):** `C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\Nova80-20270101`.

| Part | Seed Block | Design |
|---|---|---|
| **DIA-80A (Competitor Benchmark)** | `941000000` (`D=32`), `941500000` (`D=64`) | `72` worlds each (6 `WIDE_FAMILIES` × 12 reps, 15% noise, `N=96, Q=64`) across ALL 13 arms (12 competitors + `g0` & `g1`), logging exact params, training time, inference ms/world, wire recall, accuracy, perfect%, Brier, `w_null`. |
| **DIA-80B (Mechanistic Lesions & Counterfactuals)** | `942000000` | (1) Layer-wise weight randomization (`in_proj`, `block0`, `block1`, `block2`, `support_head`) with SHA-256 weight restoration checks. (2) Feature-group removal (`1st`, `2nd`, `3rd`, `ev`, `z`). (3) Input-gradient attribution (`|d logit / d feat|`) per family. (4) Controlled signal-injection counterfactuals from pure `Bernoulli(0.5)` noise (`0%, 15%, 30%` flips). |
| **DIA-80C (OOD Stress Tests)** | `943000000` | 4 stress regimes comparing top competitors: (1) `D=96` zero-shot (`36w`, $2^{96}$ states), (2) `parity4` (`D=32`, `24w`, zero 1/2/3-order Walsh marginals!), (3) `high_noise_30pct` (`D=64`, `36w`, 30% flips), (4) `correlated_x_d64` (`D=64`, `36w`, block-8 `rho ≈ 0.60`, 15% flips). |

## Pre-Registered Diagnostic Verdict Categories

1. **`NEURAL_GENUINELY_SUPERIOR`** iff ALL 4 pass:
   - `c1_beats_fixed_walsh`: `novascout_g1` beats ALL 0-parameter fixed Walsh/energy/Bayes-order2 baselines on `D=64` accuracy (`lower 95% CI > +2.0 pp`) AND wire recall (`>= +3.0 pp`).
   - `c2_beats_shallow_ml`: `novascout_g1` beats `linear_walsh_learned`, `tree_walsh_learned`, AND `mlp_local_no_msg` on `D=64` accuracy (`lower 95% CI > +1.0 pp` vs best classical/local) OR beats them on combined OOD (`D=96` + `correlated_x_d64`) by `lower 95% CI > +2.0 pp`.
   - `c3_causal_lesion_verified`: Full weight randomization drops `novascout_g1` `D=64` accuracy by `>= 15.0 pp` and wire recall by `>= 40.0 pp`; `novascout_g1` beats `frozen_proj_scout` (`lower 95% CI > +2.0 pp`).
   - `c4_integrity_and_gauntlet`: 9-world cold replay `< 1e-4`, lesion SHA-256 weight restoration exact, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical `DIA80.json` SHA-256.
2. **`FEATURE_ENGINEERING_DOMINANT_REDESIGN_NEEDED`** if ANY 0-parameter fixed Walsh formula or shallow classical baseline (`linear_walsh_learned`, `tree_walsh_learned`) matches or beats `novascout_g1` (i.e. `novascout_g1 - competitor` upper 95% CI `<= +2.0 pp` or negative). This is a **major positive scientific finding** that directly mandates autonomous representation discovery in DIA-82!
3. **`HOLD_PARTIAL_NEURAL_GAIN`** otherwise (e.g., neural clearly beats fixed Walsh but ties `mlp_local_no_msg` or fails OOD margin).

## Scope Limits

Evaluates feature-selection contribution strictly on synthetic sparse binary Boolean circuits under shared Walsh features (`18` dims). Does not evaluate raw non-Walsh perception (deferred to DIA-82).
