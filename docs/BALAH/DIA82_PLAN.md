# DIA-82 Pre-Registered Plan: Autonomous Representation Discovery Beyond Hardcoded Walsh Features

**Status:** Pre-registered before any DIA-82 training or evaluation worlds are generated (`2027-01-01`, `BALAH / Janus Nova`, directly responding to DIA-80's `FEATURE_ENGINEERING_DOMINANT_REDESIGN_NEEDED` finding).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, `neuro_bma.py`, `calibrated_wide.py`, `neural_audit.py`, `active_falsifier.py`.

## Scientific Question

DIA-80 proved that `95%+` of `NovaScoutV2`'s wide-world accuracy came from **18 programmer-supplied Walsh features**, and that every Walsh-fed model collapsed to chance (`51.4%–54.2%`) on `parity4_d32`.

**Can an autonomous neural representation learner operating directly on RAW observations `(X, y)` — with ZERO programmer-supplied Walsh features — discover latent coordinates and interactions that transform hidden, rotated, nonlinear, GF(2)-scrambled, and 4-way parity problems into simple solvable representations where hardcoded Walsh and axis-aligned trees fail?**

## 5 Representation-Bottlenecked Environments (Fresh Disjoint Seeds `961M..963M`)

| Environment | Seed Base | Design | Hidden Simplicity |
|---|---|---|---|
| `rotated_linear_quad_cont` | `961000000` | `48w`, `X ~ N(0, I_16)`, `Z = X Q` (`Q in O(16)`), `y = I[z_0 * z_1 > 0]` or `I[z_0^2 + z_1^2 > 1.38]`, `10%` noise (`N_tr=192, Q=64`). | Hidden orthogonal rotation + quadratic/quadrant rule (0 marginal signal!). |
| `mixed_cont_discrete` | `961500000` | `48w`, `12` continuous + `12` binary = `24` dims, `y = I[x_c0 * x_c1 > 0] ^ x_b0 ^ x_b1`, `10%` noise (`N_tr=192, Q=64`). | Cross-type interaction + distractors & redundant copies. |
| `parity4_raw_binary` | `962000000` | `48w`, `D=16` binary, `y = x_a ^ x_b ^ x_c ^ x_d`, `10%` noise (`N_tr=192, Q=64`). | **Exact DIA-80 blind spot** (0 1st/2nd/3rd-order Walsh marginals!). |
| `invertible_gf2_mixed` | `962500000` | `48w`, `D=16` binary, latent `Z`, `X = Z M mod 2` (invertible sparse GF(2) mixing), `y = z_0 ^ (z_1 & z_2)`, `10%` noise (`N_tr=192, Q=64`). | Hidden linear mixing over GF(2) destroys raw correlation. |
| `nonlinear_warped_cont` | `963000000` | `48w`, `X ~ N(0, I_16)`, `Z = X Q`, `y = I[sin(2 z_0) * z_1 > 0]`, `10%` noise (`N_tr=192, Q=64`). | Rotated nonlinear oscillatory interaction. |

## 7 Competing Architectures (Supplied Inductive Bias vs Learned Representation Separated!)

| Architecture | Supplied Bias | Learned Representation |
|---|---|---|
| `engineered_walsh_bma` | 18-dim Walsh + exact BMA (continuous binarized at train median) | None (reference engineered baseline). |
| `linear_ridge_raw` | Linear hyperplane | Weight vector `w` in raw `X`. |
| `gbdt_raw` | Axis-aligned splits (`32` depth-3 trees) | Additive tree partition in raw `X`. |
| `raw_mlp_baseline` | Smooth ReLU/SiLU MLP trained per-world on raw `(X, y)` | Unregularized hidden activations. |
| `bilinear_coord_learner` | Bilinear multiplicative form `(X A) * (X B)` + sparse `L1` projection | Learned coordinate basis `A, B` discovering rotated/quadratic axes. |
| `set_interaction_incontext` | Permutation-equivariant Row×Column attention meta-trained on `seeds 960M` (NO Walsh!) | Meta-learned in-context representation from raw `(X, y)`. |
| **`residual_basis_discoverer` (Primary)** | Iterative residual-guided proposal (`k=6` latent dims, cross-val kept only if val gain `> 0`) | Discovered compact latent basis `Z_hat in R^{k}` (`k <= 8`) with **no Walsh features**. |

## Pre-Registered Adoption Criteria (`4/4` Required on `residual_basis_discoverer`)

Verdict is **`ADOPT_AUTONOMOUS_REP_DISCOVERY`** iff all 4 pass; otherwise **`HOLD`**.

1. **`c1_beats_walsh_and_classical_on_hidden`:** On `rotated_linear_quad_cont` + `nonlinear_warped_cont` combined (`96w`), `residual_basis_discoverer` beats `engineered_walsh_bma`, `gbdt_raw`, AND `linear_ridge_raw` (each `lower 95% paired CI > +8.0 pp`).
2. **`c2_breaks_dia80_blind_spots`:** On all 5 environments combined (`240w`), `residual_basis_discoverer` beats `engineered_walsh_bma` (`lower 95% CI > +5.0 pp`) AND beats `raw_mlp_baseline` (`lower 95% CI > +2.0 pp`).
3. **`c3_representation_compression_verified`:** A simple linear/ridge probe fit ONLY on the discovered `k <= 8` latent features recovers `>= 90.0%` of full `residual_basis_discoverer` accuracy AND beats the same probe on raw `X` by `>= +10.0 pp` on `rotated_linear_quad_cont` + `nonlinear_warped_cont`.
4. **`c4_integrity_and_gauntlet`:** 9-world cold replay `< 1e-4`, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical SHA-256 across 2 audit runs of `Experiment Result/BALAH/DIA82.json`.
