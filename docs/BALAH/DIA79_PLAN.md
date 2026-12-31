# DIA-79 Pre-Registered Plan: Reliable Uncertainty, Post-Selection Calibration & Independent Verification

**Status:** Pre-registered before any DIA-79 evaluation worlds are generated (`2027-01-01`, `BALAH / Janus Nova`, starting from `HEAD = 405a3edc` + DIA-78 prose erratum).  
**Prior research default:** `DIA-74` `experiments/nova/hbma_v2.py` (`ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT`, exact $D \le 16$).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, `neuro_bma.py`, and `model.py`.

## Scientific Question

DIA-78 exposed a severe **post-selection inference (double-dipping) failure**: when `NovaScoutV2` selects top-16 wires out of `D = 32` or `D = 64` inputs on fair `Bernoulli(0.5)` noise, downstream `calibrated_meta_bma` assumes it received 16 un-selected wires and collapses `w_null` from `0.78` (`random16`) down to **`0.25`** (`12.50%` abstention at `D = 64`, `51.39%` at `D = 32`).

**Can Janus distinguish genuine discoveries from coincidences created by its own search process — restoring `>= 80%` abstention on fair random-label controls across `D = 32` and `D = 64` (plus adversarial null/shift/unidentifiable controls) without destroying accuracy on structured tasks?**

## Competing Mechanisms Compared at Matched Data & Scout Checkpoints

All arms use the **same cold-loaded `NovaScoutV2` checkpoints** (`../Nova78-20261231/models/scout_g0.pt` at `D=32`, `scout_g1.pt` at `D=64` unless noted) and unmodified System-2 primitives:

1. **`baseline_dia78`:** Raw DIA-78 `neuro_bma_predict` (no post-selection correction).
2. **`width_prior_bma`:** Exact **ambient-width combinatorial prior adjustment** across all 3 structured tiers (`flat`: `log(comb(k, r) / comb(D, r))`, `gated`: `log(k / D)` + branch shifts, `comp`: `log((comb(N_u(k), r)-comb(k, r)) / (comb(N_u(D), r)-comb(D, r)))`). Selection-proof marginal likelihood lower bound without sample loss.
3. **`split_verify_bma`:** Independent split-sample System-2 verification (`N/2` scout, `N/2` untouched verification for `w_null` and prediction).
4. **`crossfit_bma`:** Deterministic 4-fold cross-fitted out-of-fold predictive log-BF (`log_bf_oof = sum log p_struct_oof(y_i) - log p_null_oof(y_i)`) gating full-data BMA prediction.
5. **`hybrid_width_crossfit`:** Conservative synthesis `w_null = max(w_null_width, w_null_oof)`, blending full-data structured posterior with `p_null`.
6. **`empirical_null_cal`:** Covariate-preserving permutation null calibration (`n_perm = 12` deterministic shuffles of `y` holding `X` fixed) comparing observed `log_bf_struct` against the empirical null quantile (`90th` percentile margin).
7. **`sequential_evalue_bma`:** Anytime-valid predictive e-value accumulation starting at `n_0 = 32` with block size `16` (`log_e = sum log(q_noisy_i / p_null_i)`), valid even under adaptive querying.
8. **`learned_null_bma`:** Uses `NovaScoutV2`'s own learned `p_null_neural` head directly as the epistemic null weight.

## Fresh Disjoint Seed Blocks & Hardware Policy

- **Hardware:** RTX 4050 Laptop GPU (`cuda`, PyTorch `2.11.0+cu128`) strictly for batched Walsh feature inference (`< 100 MB` VRAM, abort if temp `> 82°C`); single-threaded CPU (`OMP_NUM_THREADS=1`) for System-2 BMA.
- **Raw artifacts (OUTSIDE Git):** `C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\Nova79-20270101`.

| Part | Seed Block | Design |
|---|---|---|
| **DIA-79A (`D=32`)** | `931000000 + fi * 10000 + rep` | `72` structured 15%-noisy worlds (6 `WIDE_FAMILIES` × 12 reps, `N=96, Q=64`) + `72` `bernoulli_fair` controls + label-efficiency curve `N in {48, 64, 96}` on 24-world subset (6 × 4). |
| **DIA-79B (`D=64` + 7 Adversarial Controls)** | `932000000 + fi * 10000 + rep` | `72` structured 15%-noisy worlds (6 × 12) + `bernoulli_fair` (`72`), `shuffled_labels` (`36`), `biased_random` (`36`, `P(y=1)=0.80`), `weak_signal` (`36`, `40%` flips), `correlated_distractors` (`36`, block-8 `rho ≈ 0.70` + random `y`), `misleading_corr` (`24`, spurious distractor train corr flipped on test), `unidentifiable` (`36`, `y = x_0 ^ hidden`). |
| **DIA-79C (Downstream Impact)** | `933000000 + fi * 10000 + rep` | (1) `D=64` lifted active discovery (`36` worlds, 6 × 6): `dia78_active` vs `width_prior_active` vs `seq_evalue_active`. (2) `D=64` `WideSkillBank` (`12` paired `A→B→A` vs `A→B→C` streams): DIA-78 bank vs width-calibrated bank. (3) `D=32` self-distillation filter (`120` structured + `60` fair Bernoulli noise worlds): raw `w_null` vs width-adjusted `w_null`. |

## Primary Metrics

Accuracy, Perfect Exact-World %, Brier Score, Log-Loss (NLL, clipped `[1e-6, 1-1e-6]`), 10-bin ECE, False Discovery Rate (`1 - abstain_at_50` on nulls), Abstention (`w_null > 0.50` and `> 0.75`), Selective Accuracy & Coverage, Label Efficiency (`N in {48, 64, 96}`), and wall-clock ms/world.

## Pre-Registered Adoption Criteria (`4/4` Required)

Primary nominated candidate before seeing data: **`width_prior_bma`** (exact zero-sample-loss combinatorial bound; also check `hybrid_width_crossfit` separately as a reported secondary candidate without substituting post-hoc for the verdict). Verdict is **`ADOPT_CALIBRATED_WIDE_UNCERTAINTY`** iff `width_prior_bma` passes all 4 criteria; otherwise **`HOLD`**.

1. **`c1_null_calibration_restored`:**
   - `D=32` and `D=64` `bernoulli_fair`: `abstain_at_50 >= 80.0%`, accuracy in `[45.0%, 55.0%]`, Brier `<= 0.265`, ECE `<= 0.08`.
   - `D=64` `shuffled_labels` and `biased_random`: `abstain_at_50 >= 80.0%`.
   - `D=64` `unidentifiable`: `abstain_at_50 >= 75.0%`.
2. **`c2_structured_preservation`:**
   - Both `D=32` and `D=64` structured 72-world lower 95% paired CI of `(width_prior_bma - baseline_dia78)` accuracy `>= -2.0 pp`.
   - `D=64` `parity3` accuracy `>= 95.0%`.
   - Structured Brier regression `<= +0.015` vs `baseline_dia78` at both `D=32` and `D=64`.
3. **`c3_adversarial_and_downstream`:**
   - `D=64` `correlated_distractors`: `abstain_at_50 >= 70.0%` AND beats `baseline_dia78` abstention by `>= +30.0 pp`.
   - `D=64` lifted active discovery (`DIA-79C`): `width_prior_active - dia78_active` lower 95% paired CI `>= -1.5 pp`.
   - `D=32` self-distillation filter: null retention (`w_null > 0.75`) `>= 75.0%` (`>= 45/60`, vs DIA-78's `14/60 = 23.3%`).
4. **`c4_integrity_and_gauntlet`:**
   - 9-world cold replay (reloading `.pt` weights) `max_score_diff < 1e-4`.
   - GAUNTLET Stage 2 `0 ADAPTER_ERROR`.
   - Byte-identical SHA-256 across two independent runs of `tools/audit_dia79.py` producing `Experiment Result/BALAH/DIA79.json`.

## Scope Limits

Evaluates post-selection uncertainty calibration over binary sparse worlds (`D=32/64`) using the frozen DIA-78 `NovaScoutV2` checkpoints. Passing proves reliable calibration against search-induced false discovery in this setting; it does **not** prove general uncertainty calibration on continuous, temporal, or open-world multimodal domains.
