# DIA-77 Pre-Registered Plan: Self-Correcting Continual Meta-BMA & Active-Tail-Safe Drift Recovery

**Status:** Pre-registered before any DIA-77 fresh-world execution (`2027-01-01`, `BALAH / Janus Nova`, starting from `HEAD = 98e95d6a`).  
**Prior research default:** `DIA-74` `experiments/nova/hbma_v2.py` (`ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT`).  
**Unmodified prior modules:** `bma.py`, `hbma.py`, `hbma_v2.py`, `meta_hbma.py`, and `continual_hbma.py`.

## Motivation & Read-Only Probe Diagnostics (`909M` Block)

DIA-76 proved that all three mechanisms produced large gains (`+7.03 pp` core active, `10.42%` real abstention, `+9.21 pp` switched drift recovery, `+14.65 pp` returning `SkillBank` recall), yet missed `4/4` strict criteria for specific, mathematically clean reasons:

1. **Exploration gate calibration (`null_prior=0.50`, `abstain_thresh=0.75`, `gate_thresh=0.65`) + Dual Negative Controls.**
   - Raising `gate_thresh` from `0.50 → 0.65` reduces unnecessary uniform exploration on hard `unseen_comp6` worlds while keeping `abstain_thresh=0.75` and `null_prior=0.50` intact.
   - Adds an independent fair **`Bernoulli(0.5)`** pure-chance control (`bernoulli96_meta`, both train and test drawn i.i.d. from `Bernoulli(0.5)`) alongside the label-permutation control (`shuffled96_meta`, which preserves class imbalance of non-50/50 rules).
2. **Active-tail-safe sequential online drift recovery (`splits=(24, 36, 48, 60, 72)`, `p_switch=0.14`, checked at `t=96, 112, 128`).**
   - Excluding split `s=84` avoids splitting right across the uniform-to-active-EIG distribution boundary.
   - Reducing `p_switch` from `0.25 → 0.14` compensates for 3 sequential checks. On a 12-pair `909M` read-only probe, stable false alarms dropped to **`0.0%`** (`92.1% → 95.6%`) while switched detection remained **`33.3%`** (`68.0% → 72.3%`, `+4.30 pp`).
3. **Bidirectional self-correcting `BayesianSkillBankV2` (`max_slots=4`, `tau_recall=4.0`, `max_w_null_pool=0.20`, `rollback_tau=1.0`, `rollback_max_w_null=0.25`).**
   - Immediate recall at `N=32` iff `bf_struct > 4.0` and `w_null_pool < 0.20`.
   - **Late-recall check at `N=48`** (after first 16 active queries, if not yet recalled) catches slower-emerging returning rules.
   - **Bayesian rollback verification at `N=64`** (after all 32 active queries, if a slot is active): re-evaluates `bf_verify = ll_struct(D_m ∪ D_ep64) - (ll_meta(D_m) + ll_meta(D_ep64))` and `w_null_verify`; if `bf_verify <= 1.0` or `w_null_verify >= 0.25`, **rolls back (un-pools)** the false recall and predicts purely from `D_ep64`.

## Fresh Disjoint Experiment Design & Seed Blocks

All raw receipts stay outside Git in `C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\Nova77-20261231`.

| Part | Seed Block | Design | Arms |
|---|---|---|---|
| **DIA-77A** | `911000000 + fi * 10000 + rep` | 6 core `ALL_74B` families × 16 reps = **96 noisy 15% worlds + 96 fair `Bernoulli(0.5)` controls + 96 permutation controls** (`48 + 48 = 96` echo-safe labels) | `passive96_meta`, `active96_ungated_v2`, `active96_meta` (`gate_thresh=0.65, abstain_thresh=0.75`), `bernoulli96_meta`, `shuffled96_meta` |
| **DIA-77B** | `912000000 + fi * 10000 + rep` | 3 `DRIFT_FAMILIES` (`cascade`, `major_pairs`, `unseen_gated6`) × 16 pairs = **48 paired stable/switched streams (96 runs)** (switch at `t=48`, `96 + 32 = 128`) | `full_passive`, `recent48_passive`, `meta_cp_passive` (`p_switch=0.25`), `meta_cp_oneshot_active` (`t=96`), `meta_cp_online_v2` (`p_switch=0.14`, `t=96, 112, 128`) |
| **DIA-77C** | `913000000 + fi * 10000 + rep` | 4 `SKILL_FAMILIES` (`cascade`, `major_pairs`, `unseen_gated6`, `unseen_comp6`) × 12 pairs = **48 paired `A→B→A` returning vs `A→B→C` novel streams (96 runs)** (`A[:64]` & `B[:64]` archived; ep. 3 = `32 + 32 = 64`) | `fresh_passive32`, `naive_bank_passive32`, `skillbank_v2_passive32`, `fresh_active64`, `naive_bank_active64`, `skillbank_v2_active64` |

## Pre-Registered Adoption Criteria (`4/4` Required)

Verdict is **`ADOPT_CONTINUAL_META_RESEARCH_DEFAULT`** if and only if all 4 criteria pass on fresh `911M..913M` worlds; otherwise **`HOLD`**.

1. **`c1_calibration_and_core_active` (DIA-77A):**
   - `active96_meta - passive96_meta` lower 95% paired CI `> +2.0 pp`.
   - `active96_meta - active96_ungated_v2` lower 95% paired CI `>= -1.5 pp` AND mean `>= -0.5 pp`.
   - `bernoulli96_meta` Brier `<= 0.270` AND abstention `>= 80.0%`.
   - Real-rule `active96_meta` abstention (`w_null > 0.75`) `<= 15.0%`.
2. **`c2_online_drift_recovery` (DIA-77B):**
   - Switched `meta_cp_online_v2 - full_passive` lower 95% paired CI `> +2.0 pp`.
   - Switched `meta_cp_online_v2 - meta_cp_passive` mean `> 0.0 pp`.
   - Switched `meta_cp_online_v2 - meta_cp_oneshot_active` mean `> 0.0 pp`.
   - Stable `meta_cp_online_v2` false-alarm rate `<= 5.0%` AND `meta_cp_online_v2 - full_passive` lower 95% paired CI `>= -1.0 pp`.
3. **`c3_continual_skillbank_v2` (DIA-77C):**
   - Returning `A→B→A` `skillbank_v2_active64 - fresh_active64` lower 95% paired CI `> +5.0 pp`.
   - Returning `A→B→A` `skillbank_v2_passive32 - fresh_passive32` lower 95% paired CI `> +5.0 pp`.
   - Novel `A→B→C` final retained false-recall rate (after rollback!) `<= 5.0%` AND `skillbank_v2_active64 - fresh_active64` lower 95% paired CI `>= -1.5 pp`.
4. **`c4_integrity_and_gauntlet`:**
   - `bernoulli96_meta` accuracy in `[45.0%, 55.0%]`.
   - 9-world cold replay (3 per part) `max_score_diff < 1e-4`.
   - GAUNTLET Stage 2 `0 ADAPTER_ERROR`.
   - Byte-identical SHA-256 on `Experiment Result/BALAH/DIA77.json` across two independent audit runs.

## Scope Limits

Synthetic 6-input (16-feature-slot) binary tables with symmetric 15% label flips and bounded exact-table memory (`max_slots=4`). Passing these criteria promotes `continual_hbma_v2` as the symbolic/Bayesian research default before scaling to $D=32/64$ and neural-Bayesian distillation in DIA-78; it does not claim neural scaling or AGI.
