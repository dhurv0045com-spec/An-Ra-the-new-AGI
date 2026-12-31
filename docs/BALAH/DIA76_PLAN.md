# DIA-76 Pre-Registered Plan: Decoupled Calibration, Online Concept-Drift Recovery, and Structured-Pooling Bayesian `SkillBank`

**Status:** Pre-registered before any DIA-76 fresh-world execution (`2026-12-31`, `BALAH / Janus Nova`, starting from `HEAD = 75223dda`).  
**Prior research default:** `DIA-74` `experiments/nova/hbma_v2.py` (`ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT`).  
**Baseline extended (kept untouched):** `experiments/nova/bma.py`, `experiments/nova/hbma.py`, `experiments/nova/hbma_v2.py`, and `experiments/nova/meta_hbma.py`.

## Motivation & Probe Findings (Seed Block `899M`, Read-Only)

DIA-75 proved that adding a Beta(½, ½) `null` tier delivered `93.06%` abstention and `0.2520` Brier error on pure noise, `0.0%` false alarms on stable higher-order drift streams, and a `+1.32 pp [0.36, 2.36]` core-benchmark gain over un-gated `hbma_v2`, but missed three pre-registered bars. Read-only diagnostic probes (`899M`, disjoint from all DIA-76 seeds) identified exact mathematical fixes:

1. **Decoupled abstention threshold (`null_prior=0.50`, `abstain_thresh=0.75`, `gate_thresh=0.50`).**
   - Lowering `null_prior` to `0.25–0.30` pushed shuffled-noise Brier up from `~0.252` to `~0.280–0.284` because it reduced shrinkage on noise predictions.
   - Keeping `null_prior=0.50` preserves calibrated shuffled Brier (`0.2456` on 16 probe worlds), while decoupling the abstention decision threshold to `w_null > 0.75` kept noise abstention at `100.0%` and dropped hard higher-order active abstention to `12.5%` (vs `31.2%` at `0.50`).
2. **Online mid-recovery changepoint re-checking (`t = 96, 112, 128`).**
   - DIA-75C checked `meta_changepoint_v2` only once at `t=96` (`12.5%` detection vs `37.5%` passive at `t=128`).
   - Re-evaluating `meta_changepoint_v2` on the growing full stream after each 16-query chunk of the 32-query recovery budget (with `splits=(24, 36, 48, 60, 72, 84)`, `p_switch=0.25`) lifted switched probe accuracy from `63.0%` (`full_passive`) / `64.6%` (`meta_cp_passive`) to `71.6%` with `0.0%` stable false alarms (`94.8%` vs `94.4%`).
3. **Structured-pooling bounded Bayesian `SkillBank` (`max_slots=4`, `tau_recall=3.0`, `max_w_null_pool=0.25`).**
   - Naive pooling `log P(D_m ∪ D_cur) - (log P(D_m) + log P(D_cur)) > 2.0` caused `40%` false recalls on unrelated `A→B→C` streams because pooling two noisy episodes under the Beta(½, ½) `null` tier pays the prior penalty once instead of twice.
   - Comparing **structured** pooled evidence `ll_struct(D_m ∪ D_cur)` against independent meta log-marginals `log P_meta(D_m) + log P_meta(D_cur)` AND requiring `w_null(D_m ∪ D_cur) < 0.25` achieved `56.2%` returning hit (`59.7% → 74.4%`, `+14.75 pp`) and **`0.0%` novel false recall** (`+0.00 pp` negative transfer) on 16 probe pairs.
   - DIA-76C retains the naive-pooling arm as an explicit causal ablation.

## Fresh Disjoint Experiment Design & Seed Blocks

All raw receipts stay outside Git in `C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\Nova76-20261231`. All query sets `q64` are strictly disjoint from observed and candidate rows.

| Part | Seed Block | Design | Arms |
|---|---|---|---|
| **DIA-76A** | `901000000 + fi * 10000 + rep` | 6 core `ALL_74B` families × 16 reps = **96 noisy 15% worlds + 96 shuffled controls** (`48 + 48 = 96` echo-safe distinct labels) | `passive96_meta`, `active96_ungated_v2`, `active96_meta`, `shuffled96_meta` (all scored with `null_prior=0.50, abstain_thresh=0.75`; logs `abstain_at_50` alongside `abstain`) |
| **DIA-76B** | `902000000 + fi * 10000 + rep` | 3 `DRIFT_FAMILIES` (`cascade`, `major_pairs`, `unseen_gated6`) × 16 pairs = **48 paired stable/switched streams (96 runs)** (`96`-row stream, switch at `t=48`, `+32` recovery labels = `128`) | `full_passive`, `recent48_passive`, `meta_cp_passive`, `meta_cp_oneshot_active` (DIA-75 baseline, `t=96` only), `meta_cp_online_active` (`t=96, 112, 128`) |
| **DIA-76C** | `903000000 + fi * 10000 + rep` | 4 higher-order families (`cascade`, `major_pairs`, `unseen_gated6`, `unseen_comp6`) × 12 pairs = **48 paired `A→B→A` returning vs `A→B→C` novel 15%-noisy streams (96 runs)** (`A[:64]` & `B[:64]` archived; ep. 3 starts with `32` disjoint rows + `32` active queries = `64`) | `fresh_passive32`, `naive_bank_passive32` (ablation), `skillbank_passive32`, `fresh_active64`, `naive_bank_active64` (ablation), `skillbank_active64` |

## Pre-Registered Adoption Criteria (`4/4` Required)

Verdict is **`ADOPT_CONTINUAL_META_RESEARCH_DEFAULT`** if and only if all 4 criteria pass on fresh `901M..903M` worlds; otherwise **`HOLD`**.

1. **`c1_calibration_and_core_active` (DIA-76A):**
   - `active96_meta - passive96_meta` lower 95% paired bootstrap CI `> +2.0 pp`.
   - `active96_meta - active96_ungated_v2` lower 95% paired CI `> -0.5 pp`.
   - `shuffled96_meta` Brier `<= 0.270` AND abstention `>= 80.0%`.
   - Real-rule `active96_meta` abstention (`w_null > 0.75`) `<= 15.0%`.
2. **`c2_online_drift_recovery` (DIA-76B):**
   - Switched `meta_cp_online_active - full_passive` lower 95% paired CI `> +2.0 pp`.
   - Switched `meta_cp_online_active - meta_cp_passive` mean `> 0.0 pp`.
   - Stable `meta_cp_online_active` false-alarm rate `<= 5.0%` AND `meta_cp_online_active - full_passive` lower 95% paired CI `>= -1.0 pp`.
3. **`c3_continual_skillbank` (DIA-76C):**
   - Returning `A→B→A` `skillbank_active64 - fresh_active64` lower 95% paired CI `> +3.0 pp`.
   - Returning `A→B→A` immediate `skillbank_passive32 - fresh_passive32` lower 95% paired CI `> +5.0 pp`.
   - Novel `A→B→C` `skillbank_passive32` false-recall rate `<= 10.0%` AND `skillbank_active64 - fresh_active64` lower 95% paired CI `>= -1.5 pp`.
4. **`c4_integrity_and_gauntlet`:**
   - `shuffled96_meta` accuracy in `[45.0%, 55.0%]`.
   - Cold replay `max_score_diff < 1e-4` across 9 replayed worlds (3 per part).
   - GAUNTLET Stage 2 `0 ADAPTER_ERROR`.
   - Byte-identical SHA-256 on `Experiment Result/BALAH/DIA76.json` across two independent audit runs.

## Scope Limits & Non-Claims

All experiments test synthetic 6-input (16-feature-slot) binary tables with symmetric Bernoulli label flips and bounded exact-table memory (`max_slots=4`). Passing these criteria establishes stronger calibrated continual discovery on synthetic symbolic worlds; it does **not** prove neural weight consolidation, sealed-benchmark generalization, or AGI.
