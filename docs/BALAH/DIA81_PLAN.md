# DIA-81 Pre-Registered Plan: Active Falsification & Counterexample Scientific Discovery

**Status:** Pre-registered before any DIA-81 evaluation worlds are generated (`2027-01-01`, `BALAH / Janus Nova`, following DIA-79/80).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, `neuro_bma.py`, `calibrated_wide.py`, `neural_audit.py`.

## Scientific Question

DIA-79 revealed two critical failures: (1) gating active exploration with conservative `width_prior` `w_null` starved EIG (`−4.69 pp`), proving **reporting calibration must be decoupled from active falsification**; and (2) static inference was blind (`0.0%` acc) to unannounced mechanism switches (`misleading_corr`).

**Can maintaining an explicit rival-hypothesis committee and selecting cost-normalized falsifying counterexamples — decoupled from calibrated `width_prior` reporting and equipped with surprise-triggered switch detection — discover rules faster, reject false decoy explanations faster, survive unequal costs, delayed feedback, echo traps, and mid-episode mechanism switches, and recover DIA-79C's `D=64` active drop while preserving `>= 90%` fair-noise abstention?**

## 7 Competing Experimental Policies

1. `random_policy`: Uniform distinct unseen random queries within cost budget.
2. `standard_eig`: DIA-75/78 noise-aware EIG (`allow_repeat=False`, cost-blind, no switch detector).
3. `max_disagreement_qbc`: Posterior entropy of top-`M` (`M=16`) rival hypotheses (cost-blind).
4. `expected_elim_policy`: Picks query maximizing expected reduction in active rival hypotheses (`P(h) > 0.02`).
5. `cost_norm_eig`: Cost-normalized noise-aware EIG (`EIG(x) / cost(x)`).
6. **`active_falsifier` (Primary nominated candidate):** Decoupled Active Falsification — combines cost-normalized `(EIG(x) + 0.35 * Disagreement_topM(x)) / cost(x)`, **never gates active EIG with `width_prior`**, reports calibrated `width_prior` `w_null` at output, and runs a **surprise-triggered switch detector** (rolling out-of-sample log-loss / Bayes-factor test on newly acquired queries, resetting stale history on confirmed surprise!).
7. `learned_policy`: Linear query-value policy trained on `D=16` training worlds (`seeds 950M`) scoring `(EIG, disagreement, cost, novel_bit_score, w_null)`.

## 6 Experimental Environments (Fresh Disjoint Seeds `951M..953M`)

| Env | Seed Base | Design |
|---|---|---|
| `unequal_cost_d16` | `951000000` | `48w` (6 families × 8, 15% flips), `cost(x) = 1.0 + 0.25 * sum(x[:8])`, cost budget = `48.0`. |
| `noisy_delayed_d16` | `951500000` | `48w` (20% flips), **delayed feedback in batches of 8** (`4` batches = `32` queries, `N_init=24`). |
| `echo_trap_d16` | `952000000` | `36w` (20% flips), oracle caches & echoes noisy answers on repeated rows (`budget=32`, `N_init=24`). |
| `ambiguous_rival_d16` | `952500000` | `48w` (`N_init=24` confounded so false decoy `g_decoy` agrees 100% with `g_true`, `budget=24`, clean/10% flips). Tracks **falsification speed** (queries until decoy posterior `< 0.05`)! |
| `switching_mechanism_d16` | `953000000` | `48w` switched mid-episode (rule flips/replaces after `24` active queries; `budget=48`, `N_init=24`) + `24w` stable controls (FA rate!). |
| `wide_decoupled_d64` | `953500000` | `36w` `D=64` structured (15% flips, `N_init=48, budget=48`) + `24w` `D=64` fair `Bernoulli(0.5)` active streams (abstention check!). |

## Pre-Registered Adoption Criteria (`4/4` Required on `active_falsifier`)

Verdict is **`ADOPT_ACTIVE_FALSIFICATION`** iff all 4 pass; otherwise **`HOLD`**.

1. **`c1_falsification_and_cost`:** On `ambiguous_rival_d16`, `active_falsifier - random_policy` lower 95% paired CI `> +10.0 pp` AND mean queries to falsify decoy reduced by `>= 25.0%` vs `random_policy`; on `unequal_cost_d16`, `active_falsifier - standard_eig` lower 95% paired CI `> +3.0 pp`.
2. **`c2_switch_and_delayed`:** On `switching_mechanism_d16`, `active_falsifier - standard_eig` lower 95% paired CI `> +8.0 pp` AND stable control false-alarm rate `<= 15.0%`; on `noisy_delayed_d16`, `active_falsifier - random_policy` lower 95% paired CI `> +3.0 pp`.
3. **`c3_d64_decoupled_recovery`:** On `wide_decoupled_d64`, `active_falsifier - dia78_active` lower 95% paired CI `>= -1.5 pp` AND `D=64` fair `Bernoulli(0.5)` active abstention `>= 90.0%`.
4. **`c4_integrity_and_gauntlet`:** 9-world cold replay `max_score_diff < 1e-4`, GAUNTLET Stage 2 `0 ADAPTER_ERROR`, byte-identical SHA-256 across 2 audit runs of `Experiment Result/BALAH/DIA81.json`.
