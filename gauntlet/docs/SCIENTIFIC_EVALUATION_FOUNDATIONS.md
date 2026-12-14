# GAUNTLET v3.0 Scientific Evaluation Foundations, Causal Framework & Statistics

## 1. Nine-State Measurement & Missing-Data Hygiene (`MeasurementStatus`)
Every measurement in `gauntlet.v3.profiles` records both `value: float | None` and `status: MeasurementStatus`:
- `MEASURED`: valid measured score (`> 0.0` or nonzero metric).
- `MEASURED_ZERO`: genuinely evaluated on a supported interface and observed at `0.0`.
- `UNSUPPORTED`: model architecture lacks the required interface (e.g., 4-action `Utility`/`PriceReadout` heads on open-ended byte generation `v3_comp_reuse_ladder_v1`). `value` is **strictly `None`**.
- `NOT_APPLICABLE`, `NOT_EVALUATED`, `INSUFFICIENT_EVIDENCE`, `INVALID`, `INCOMPATIBLE`, `BLOCKED`: non-measured states with `value = None`. Any attempt to construct a non-measured status with a numeric `value` raises `ValueError`.

## 2. Eight-Level Causal Evidence Hierarchy (`EvidenceLevel`)
Claims must carry their explicit evidence tier (`gauntlet/contracts/schemas.py`):
1. `OBSERVED_ASSOCIATION`
2. `REPLICATED_ASSOCIATION`
3. `CONTROLLED_TREATMENT_DIFF`
4. `MECHANISTIC_SENSITIVITY`
5. `DIRECTIONAL_CAUSAL_INTERVENTION`
6. `FUNCTIONAL_RECOVERY`
7. `INDEPENDENT_CAUSAL_REPLICATION`
8. `GENERALIZED_MECHANISM_CONTRIBUTION`

### Intervention & Earliest Failure Localization (`gauntlet/v3/causal.py`)
- `run_numeric_branch_intervention`: compares clean forward pass vs muted numeric pathway **and** vs a norm-matched random weight perturbation sham on the numeric output layer so global activation-scale disruption is not misattributed as pathway computation.
- `localize_earliest_failure`: inspects `STAGE_ORDER = (input_parsing, representation, variable_binding, evidence_selection, operator_selection, execution, intermediate_state, memory_retrieval, decision_calibration, output_decoding)` in order; reports `CAUSE_UNRESOLVED` cleanly when localizing evidence is insufficient.

## 3. Permanent HEXCORE D20–D23 Promoted Testers (`73` Total)
- **`I09` (D23 Replication Accounting / HX19):** Computes design-effect effective sample size `n_eff = n * m / (1 + (m - 1) * rho)` and rejects duplicate parameter SHA-256 pseudoreplication.
- **`D12` (Semigroup Catalyst Barrier / HX17 / Thm 55):** Rejects purely singular/absorbing generator banks without bijective catalysts (`CE-58`).
- **`A18` (Policy Observability Guard / HX14 / DEF-23):** Rejects stopping policies depending on unobserved oracle states (`hidden_regime`, `true_label`, `oracle_*`).
- **`L11` (Two-Class Stopping Balance & N08 Guard / HX15 / DEF-24):** Requires meaningful minority-class stopping representation and non-uniform sample weights before batch normalization.
- **`C15` (2-Sensor Bellman Active Acquisition / HX16):** Evaluates closed-loop multi-sensor query & post-observation state revision against exact rational Bellman Q-values.
- **`C16` (Unbounded LIFO Stack & Shuffled Multi-Hop Graph / HX18):** Evaluates non-monotonic push/pop stacks (`DEPTH >= 4`) and edge-order shuffled graph traversal (`D22` DTSG parity).

## 4. Statistical Science & Anti-Fabrication (`gauntlet/v3/statistics.py` & `failures.py`)
- **D23 Experimental Unit Discipline:** Paired counterfactual views form one parent unit; same-seed checkpoints or identical parameter hashes never receive independent statistical weight.
- **Crossed Seed x Parent Bootstrap (`crossed_seed_parent_bootstrap`):** Separates parent sampling uncertainty from seed-to-seed variance (withholds seed population CI if `n_seeds < 3`).
- **Holm-Bonferroni FWER Adjustment (`adjust_multiple_comparisons`):** Prevents post-hoc subgroup cherry-picking; secondary discoveries remain tagged `is_exploratory = True`, `confidence = "EXPLORATORY_ONLY"`.
- **Append-Only Claim & Revocation Ledger (`ClaimLedger`):** Preserves prior claims alongside refutations (`CLAIM-X9A-A13-EXECUTED-METACOG -> REVOKED`).
