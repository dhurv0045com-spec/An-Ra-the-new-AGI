# DIA-84 Pre-Registered Plan: Causal Intelligence, Interventions & Counterfactuals

**Status:** Pre-registered before any DIA-84 evaluation worlds are generated (`2027-01-01`, `BALAH / Janus Nova`).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, `neuro_bma.py`, `calibrated_wide.py`, `neural_audit.py`, `active_falsifier.py`, `rep_discovery.py`, `compositional_lib.py`.

## Scientific Question

Prediction is not causation. Under hidden confounders ($U \to X, U \to Y$) or child effects ($Y \to C$), purely observational models treat spurious predictors as dominant causes and fail catastrophically when acting (`do(X_j = v)`).

**Can a Bayesian causal-role posterior updated via costed Interventional Expected Information Gain (`causal_eig_scm`) — strictly blinded to variable ordering via random permutations — separate true causes from confounders and child effects, recover multi-cause interacting parents, answer identifiable counterfactuals, abstain honestly when unidentifiable (`B_int = 0`), and transfer causal priors across related SCMs?**

## Strict Anti-Leakage Guarantee

Every Structural Causal Model (SCM) applies a fresh random permutation `perm = rng.permutation(D)` to ALL observed variables before exposing `(X, Y)` or accepting `do(j, v)` queries.

## 5 SCM Environments (`D = 12`, Fresh Disjoint Seeds `981M..983M`)

| Environment | Seed Base | Design |
|---|---|---|
| `confounded_spurious` | `981000000` | `48w`: Hidden `U -> X_sp1, X_sp2` (`88%` corr) and `Y = X_c ^ U` (`10%` noise). `N_obs=128`, `B_int=32` (`do(X_j=v)`). |
| `mediator_chain` | `981500000` | `48w`: Chain `X_a -> M -> Y` (`M = X_a ^ 10%`, `Y = M ^ 10%`) + distractors. Distinguishes direct parent `M` from upstream ancestor `X_a`! |
| `collider_and_multi_cause` | `982000000` | `48w`: Multi-cause `Y = (X_1 ^ X_2)` (`10%` noise) + effect/child `C = Y ^ 10%` (`90%` obs corr!). `do(C)` has **0** causal effect! |
| `unidentifiable_obs_only` | `982500000` | `36w`: Hidden confounder `U -> X_0, Y` with **`B_int = 0`** (formally unidentifiable from observational data alone). |
| `causal_transfer_stream` | `983000000` | `36` pairs `SCM_A -> SCM_B`: transfers invariant causal parent priors from `SCM_A` to reduce interventions on `SCM_B` (`B_int=20`). |

## 5 Matched Causal Learners

1. `observational_bma`: Purely observational logistic/BMA (ignores `do()` structure).
2. `random_int_learner`: Uniform random `do(X_j = v)` interventions estimating per-variable ATE.
3. `corr_targeted_int`: Intervenes only on top observationally correlated variables.
4. `classical_pc_ate`: Observational screen + two-sample difference-in-means ATE test (`|p(1|do=1) - p(1|do=0)|`, Holm-Bonferroni).
5. **`causal_eig_scm` (Primary nominated candidate):** Exact Beta-Binomial Bayesian causal-role posterior over `NON_CAUSE`, `SINGLE_CAUSE`, and `PAIR_CAUSE` (supporting interacting XOR causes!), selecting paid `do(X_j=v)` and joint `do(X_i=u, X_j=v)` probes via **Interventional EIG**; exact abduction-action-prediction counterfactuals when identifiable; explicit abstention when `B_int == 0`!

## Pre-Registered Adoption Criteria (`4/4` Required)

Verdict is **`ADOPT_CAUSAL_EIG_SCM`** iff all 4 pass; otherwise **`HOLD`**.

1. **`c1_beats_observational_under_intervention`:** On `confounded_spurious` + `mediator_chain` + `collider_and_multi_cause` combined (`144w`), `causal_eig_scm - observational_bma` lower 95% paired CI on interventional `do()` prediction accuracy `> +15.0 pp` AND mean causal-parent F1 `>= 0.80`.
2. **`c2_beats_random_and_classical_interventions`:** On combined `144w`, `causal_eig_scm` beats `random_int_learner` (`lower 95% CI > +6.0 pp` on interventional accuracy) AND beats `classical_pc_ate` on `collider_and_multi_cause` (`lower 95% CI > +3.0 pp`).
3. **`c3_counterfactual_unidentifiable_and_transfer`:** Counterfactual accuracy on identifiable SCMs `>= 80.0%` (`>= +10.0 pp` vs observational); `unidentifiable_obs_only` abstention `>= 85.0%`; `causal_transfer_stream` transfer gain lower 95% CI `> 0.0 pp`.
4. **`c4_integrity_and_gauntlet`:** 9-world cold replay `< 1e-4`, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical `DIA84.json` SHA-256.
