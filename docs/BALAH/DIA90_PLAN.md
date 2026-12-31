# DIA-90 Pre-Registered Plan: Integrated Intelligence Challenge & Leave-One-Out Ablations

**Status:** Pre-registered before any DIA-90 evaluation worlds are generated (`2027-01-01`, `BALAH / Janus Nova`).  
**Unmodified prior modules:** All prior DIA-72..DIA-89 modules untouched.

## Scientific Question

We now have empirical evidence for 7 distinct cognitive mechanisms across DIA-79..DIA-89:
1. **Ambient-width post-selection calibration** (DIA-79: `5.6% → 100.0%` `D=64` null abstain).
2. **Bit-packed `RANSAC-GF(2)` + `AbstractionLibrary`** (DIA-83: `100.0%` noisy parity4/GF(2), `99.6%` subexpr reuse).
3. **Decoupled cost-normalized EIG** (DIA-81: `80.9%` unequal-cost active, `95.8%` null abstain).
4. **Causal intervention EIG + unidentifiable abstention** (DIA-84: `+11.3 pp` vs random, `100.0%` unident abstain).
5. **Tightened consolidated lifelong memory** (DIA-85 upgrade: `w_null < 0.15`, `log_bf >= 5.0`, LFU-recency eviction, `K_max=12`).
6. **Temporal latent world model + online Bellman VI + surprise-RLS** (DIA-86 `ADOPT 4/4`: `87.5%` key-door vs `0.0%`, `−86.2%` post-switch MSE).
7. **Unified non-binary domain core** (DIA-88: `100.0%` mod_arith, `97.1%` physics_1d, `91.1%` continuous_poly).

**Can ONE unified `IntegratedJanusPrototype` — routed by the DIA-89 adaptive compute controller — outperform monolithic neural baselines, classical baselines, and DIA-74/78 defaults across a 7-panel confirmation suite, AND prove via systematic leave-one-out ablations which mechanisms earn their place in `JANUS NOVA ONE`?**

## 7-Panel Confirmation Suite (Fresh Disjoint Seeds `990000000+`)

| Panel | Worlds | Primary Metric | Mechanism Tested |
|---|---|---|---|
| `P1_wide_compositional_bin` | `24` (`D=24, N=48`) | Accuracy `%` (`parity3/4, xor_and, cascade`) | `RANSAC-GF(2)` + `width_adjusted_meta_bma` |
| `P2_null_abstention` | `16` (`D=24, N=48`) | Abstention `%` (`fair Bernoulli(0.5)`) | Ambient-width calibration |
| `P3_reusable_subexpr_stream` | `12` streams (`3` tasks/stream) | Task-3 Accuracy `%` (`shared subexpr`) | `AbstractionLibrary` + tightened lifelong memory |
| `P4_nonbinary_continuous` | `16` (`poly + physics_1d`) | Unified Score (`0–100`) | `UnifiedDomainCore` |
| `P5_nonbinary_modular` | `16` (`permuted mod_arith`) | Accuracy `%` | Modular periodicity verifier |
| `P6_temporal_key_door` | `12` (`online VI buffer`) | Planning Success `%` | `latent_world_model_planner` |
| `P7_switching_dynamics` | `12` (`4D switch at t=35`) | Post-Switch 1-Step MSE | Surprise-RLS world model |

## Leave-One-Out Ablation Matrix

1. `full_integrated`: All 7 modules active under adaptive routing.
2. `no_gf2`: Drop `RANSAC-GF(2)` (measures `P1` collapse).
3. `no_width_prior`: Drop ambient-width calibration (measures `P2` null-abstention collapse).
4. `no_abstraction_lib`: Drop `AbstractionLibrary` reuse (measures `P3` drop).
5. `no_unified_basis`: Drop unified basis/modular check (replaces with raw linear ridge on `P4/P5`).
6. `no_world_model`: Drop online VI / surprise-RLS (replaces with reactive MLP / static OLS on `P6/P7`).
7. `baseline_mlp`: Monolithic PyTorch MLP reference across static panels (`P1, P2, P4, P5`).

## Pre-Registered Adoption Criteria (`4/4` Required)

Verdict is **`ADOPT_INTEGRATED_BLUEPRINT`** iff all 4 pass; otherwise **`HOLD`**.

1. **`c1_overall_vs_mlp`:** On static structured panels (`P1, P4, P5`, `56w`), `full_integrated` beats `baseline_mlp` (`lower 95% CI > +15.0 pp`).
2. **`c2_null_safety`:** On `P2_null_abstention` (`16w`, `D=24`), `full_integrated` abstains on **`>= 90.0%`** AND beats `no_width_prior` by `>= +30.0 pp`.
3. **`c3_ablation_justification`:** Removing `no_gf2`, `no_abstraction_lib`, `no_unified_basis`, and `no_world_model` each causes a measurable drop (`>= +5.0 pts` on their target panel).
4. **`c4_integrity_and_gauntlet`:** Cold replay `< 1e-4`, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical `DIA90.json` SHA-256.
