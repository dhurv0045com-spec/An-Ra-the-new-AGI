# DIA-83 Pre-Registered Plan: Compositional Intelligence, RANSAC-GF(2) & Reusable Abstraction Library

**Status:** Pre-registered before any DIA-83 evaluation worlds are generated (`2027-01-01`, `BALAH / Janus Nova`, following DIA-80/82's parity-4 & GF(2) wall).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, `neuro_bma.py`, `calibrated_wide.py`, `neural_audit.py`, `active_falsifier.py`, `rep_discovery.py`.

## Scientific Question

DIA-80 and DIA-82 proved that 3rd-order Walsh features and raw per-episode MLPs at `N=192` both fail on `parity4` (`51–54%`) and invertible `GF(2)`-scrambled rules (`52–56%`).

**Can algebraic RANSAC-GF(2) subspace discovery coupled with a variable-agnostic reusable `AbstractionLibrary` both break the `parity4`/GF(2) wall under `10%` label noise AND demonstrably reduce the observations needed to solve unseen depth-2 compositions, renamed variables, wider `D=32` worlds, and recurring shared subexpressions?**

## 4 Compositional Environments + Negative Control (Fresh Disjoint Seeds `971M..972M`)

| Environment | Seed Base | Design |
|---|---|---|
| `noisy_parity4_gf2` | `971000000` | `48w`, `D=16`, `N_tr=128, Q=64`, `10%` flips. Half pure `parity4`, half invertible `GF(2)`-scrambled weight-3..5 parity. |
| `unseen_depth2_comp` | `971500000` | `48w`, `D=16`, low-data `N_tr=56, Q=64`, `10%` flips. Composes two learned abstractions on renamed wires (`f1(S1) ^ f2(S2)` or `IF x_g THEN f1(S1) ELSE f2(S2)`). |
| `width_rename_transfer` | `972000000` | `48w`, learn abstractions at `D=16`, deploy zero-shot on renamed wires inside `D=32` (`N_tr=72, Q=64`, `10%` flips). |
| `shared_subexpr_stream` | `972500000` | `48` 4-task curricula (`D=16`, `N_tr=48`/task, `10%` flips). Tasks `T1..T4` share a hidden subexpression `h(x_S)` composed differently each task (`h^x_a`, `h&x_b`, `h|x_c`, `h^x_d`). Scored on `T2..T4`. |
| `unrelated_control` | `972800000` | `24` unrelated task pairs verifying library causes zero negative transfer (`<= 1.5 pp` drop). |

## 5 Matched Competitors

1. `scratch_bma`: DIA-74/76 `calibrated_meta_bma` from scratch on every task (no library, no GF(2) finder).
2. `episodic_retrieval_only`: Whole-episode `BayesianSkillBank` retrieval only (cannot extract/recompose sub-expressions).
3. `nearest_neighbor_knn`: Hamming `k=5` nearest-neighbor baseline.
4. `param_matched_mlp`: Per-task 3-layer SiLU MLP (`width=48`).
5. **`compositional_abstraction_engine` (Primary nominated candidate):** Fast bit-packed `RANSAC-GF(2)` solver (exact Binomial log-likelihood scoring with width-adjusted prior against noise hallucination) + variable-agnostic `AbstractionLibrary` storing verified primitive templates AND recurring grounded subexpressions (`h(x_S)`), proposing composed basis features filtered strictly by held-out/exact Bayesian marginal evidence.

## Pre-Registered Adoption Criteria (`4/4` Required)

Verdict is **`ADOPT_COMPOSITIONAL_ABSTRACTIONS`** iff all 4 pass; otherwise **`HOLD`**.

1. **`c1_cracks_parity4_and_gf2`:** On `noisy_parity4_gf2`, `compositional_abstraction_engine` achieves `>= 85.0%` accuracy AND beats `scratch_bma` by `lower 95% CI > +20.0 pp`.
2. **`c2_compositional_depth_and_width`:** On `unseen_depth2_comp` + `width_rename_transfer` combined (`96w`), beats `scratch_bma`, `episodic_retrieval_only`, AND `param_matched_mlp` (each `lower 95% CI > +4.0 pp`).
3. **`c3_shared_subexpr_reuse_gain`:** On `shared_subexpr_stream` (`T2..T4`), beats `scratch_bma` (`lower 95% CI > +6.0 pp`) AND `episodic_retrieval_only` (`lower 95% CI > +4.0 pp`) AND `unrelated_control` negative transfer `<= 1.5 pp`.
4. **`c4_integrity_and_gauntlet`:** 9-world cold replay `< 1e-4`, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical `DIA83.json` SHA-256.
