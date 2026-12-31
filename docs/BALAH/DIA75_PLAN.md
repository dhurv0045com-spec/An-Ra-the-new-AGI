# DIA-75 | 4-Tier `MetaHierarchicalBMA`: Null-Calibrated Epistemic Humility, Metacognitive Exploration Gating & Higher-Order Drift Recovery

31 December 2026. Registered local CPU development study following [DIA-74](DIA74.md) (`ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT`). Zero changes to `gauntlet/`, `anra_v5/`, `bma.py`, `hbma.py`, `hbma_v2.py`, or prior DIA-69..74 benchmarks or defaults. No sealed confirmation or general intelligence claim.

## Scientific motivation

DIA-74 promoted `hbma_v2` as the research baseline after clearing all 4/4 criteria (`+8.09 pp` noisy active over passive on 144 worlds; `+9.70 pp` echo on 48 worlds; `100.0%` clean and `79.5%` noisy passive on zero-correlation 6-input circuits). Two principled epistemic gaps remained:
1. **No explicit "I don't know / no rule here" hypothesis:** A 3-tier structural learner (`flat`, `gated`, `comp`) is forced to put 100% posterior mass on some rule even on pure noise, inflating Brier error (`0.287`) and never abstaining.
2. **Sample-distribution skew on noisy zero-correlation rules:** When `active96_hier_v2` ran un-gated EIG on `15%`-noisy `parity6`/`xor_gates6` (`63.09%` vs `79.49%` passive), early queries driven by unconfirmed Tiers 1/2 skewed the sample distribution before Meet-in-the-Middle retrieval locked on.
3. **Higher-order concept drift:** Earlier changepoint tests (`DIA-70C`, `DIA-72C`) operated only on flat order-≤ 4 rules.

## Mathematical specification (frozen before opening fresh worlds)

### 1. 4-Tier `MetaHierarchicalBMA` (`meta_hierarchical_bma`)
- **Tier 0 (`null`):** Input-independent Beta(½, ½) base-rate model:
  $$\log P(D \mid \text{null}) = \log B(n_0 + \tfrac{1}{2},\; n_1 + \tfrac{1}{2}) - \log B(\tfrac{1}{2}, \tfrac{1}{2}), \qquad p_{\text{null}} = \frac{n_1 + 0.5}{n + 1}.$$
- **Tiers 1–3 (`struct`):** `hierarchical_bma_v2` over `(flat, gated, comp)` with normalized tier prior `(0.55, 0.25, 0.20)`.
- **Combination (`null_prior = 0.50`):**
  $$w_{\text{null}} = \sigma\!\left(\log P(D \mid \text{null}) - \log P(D \mid \text{struct}) + \operatorname{logit}(\text{null\_prior})\right).$$
  - `tier_weights = {"null": w_null, "flat": (1-w_null)*w_f, "gated": (1-w_null)*w_g, "comp": (1-w_null)*w_c}`.
  - `p = w_null * p_null + (1 - w_null) * p_struct`, `abstain = (w_null > 0.50)`.

### 2. Metacognitive Exploration Gating (`active_discover_meta`)
- At each step (`allow_repeat=False`, strictly disjoint from `exclude_rows`), evaluate exact `w_null` from `(ll_null(y), ll_struct)`:
  - **Humility mode (`w_null > gate_thresh`, `gate_thresh = 0.50`):** Draw a uniform random distinct unseen row from `cand_x` (`explore_steps += 1`) and run Tier-3 refreshes with full `n_slices = 48` so Meet-in-the-Middle retrieval gets uniform high-collision evidence.
  - **Engaged EIG mode (`w_null <= gate_thresh`):** Select `argmax_c max(0, H_2(q_hier(c)) - noise_floor_hier)` (`eig_steps += 1`), using `n_slices = 24` every 2nd refresh for fast runtime.
- Tier 1 uses `IncrementalBMA` every step; Tiers 2/3 refresh every `refresh_every = 4` steps and once post-loop (`final=True`).

### 3. Higher-Order Concept-Drift Detection & Active Recovery (`meta_changepoint_v2`)
- Compares whole-history `meta_hierarchical_bma` `log_marginal` against the average `log_marginal(left) + log_marginal(right)` across candidate splits `(24, 36, 48, 60, 72)` (`16 <= s <= n - 16`).
- Prior switch probability `p_switch = 0.25`: flags `switched = (log_bf_cp + logit(p_switch)) > 0.0`, selects `best_split = argmax_s split_ll[s]` when flagged (else `0`), and hands `(suffix_x, suffix_y)` to `active_discover_meta` for active recovery.

## Fresh disjoint seed blocks (16 binary inputs, 64 disjoint clean test queries)

- **DIA-75A (`75a` — Noisy zero-correlation metacognitive gating):** 48 fresh `15%`-flip worlds (`891000000+`, `parity6`×24 + `xor_gates6`×24, `48+48=96` labels). Arms: `passive96_meta`, `active96_ungated_v2`, `active96_meta`, `shuffled96_meta`.
- **DIA-75B (`75b` — Core 6-family noisy confirmation & calibration):** 96 fresh `15%`-flip worlds (`892000000+`, `novel`, `fork`, `cascade`, `major_pairs`, `unseen_gated6`, `unseen_comp6` × 16 reps, `48+48=96` labels). Arms: `passive96_meta`, `active96_ungated_v2`, `active96_meta`, `shuffled96_meta`.
- **DIA-75C (`75c` — Higher-order unmarked concept-drift & active recovery):** 48 paired stable/switched `15%`-flip worlds = 96 runs (`893000000+`, `cascade`, `major_pairs`, `unseen_gated6` × 16 pairs; 96-row initial stream with unmarked switch at `t=48` from a distinct higher-order Rule A to Rule B + 32 recovery labels = 128 total). Arms: `full_passive`, `recent48_passive`, `meta_cp_passive`, `meta_cp_active`.

## Pre-registered `ADOPT_META_HIERARCHICAL_RESEARCH_DEFAULT` vs `HOLD` criteria

Intervals: 5,000-resample paired 95% percentile world bootstraps. All four criteria must pass for `ADOPT_META_HIERARCHICAL_RESEARCH_DEFAULT`; otherwise `HOLD`:
1. **`c1` (DIA-75A zero-corr gating):** `active96_meta − active96_ungated_v2` 95% LB `> 0` AND `mean(active96_meta − passive96_meta) >= −3.0 pp`.
2. **`c2` (DIA-75B core confirmation):** `active96_meta − passive96_meta` 95% LB `> 0` AND `active96_meta − active96_ungated_v2` 95% LB `>= −2.0 pp`.
3. **`c3` (DIA-75C drift recovery):** On switched worlds, `meta_cp_active − full_passive` 95% LB `> 0` AND `meta_cp_active − meta_cp_passive` 95% LB `> 0`; on stable worlds, `meta_cp_active − full_passive` 95% LB `>= −2.5 pp`.
4. **`c4` (Calibration, abstention & integrity):** `shuffled96_meta` accuracy in `[45%, 55%]`, `shuffled96_meta` Brier `< 0.270`, `shuffled96_meta` abstention rate (`w_null > 0.50`) `>= 70%`, DIA-75B real-rule `active96_meta` abstention rate `<= 15%`, cold replay `< 1e-6`, and GAUNTLET Stage 2 `0` `ADAPTER_ERROR`s.

All raw receipts, platform logs, and compressed world files stay outside Git in `../Nova75-20261231`.
