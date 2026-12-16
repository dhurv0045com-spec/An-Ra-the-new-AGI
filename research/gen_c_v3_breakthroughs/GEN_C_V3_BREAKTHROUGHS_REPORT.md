# HEXCORE Gen C-V3 Breakthroughs Report (`Q-P0.1`, `Q-P0.2`, `Q-P0.3`)

**Date:** 2026-12-07
**Branch Target:** `anra-hexcore` (full research + opt-in production modules + tests); registry synchronized to `neon/hexcore-grand-discovery`
**Verified Proof Artifact:** `research/gen_c_v3_breakthroughs/proof_gen_c_v3_theorems.json` (`all_verified: true`)
**Verified Empirical Artifacts (5 seeds: `[7, 19, 41, 73, 101]`):**
- `research/gen_c_v3_breakthroughs/exp1_cure_router_collapse_n07.json`
- `research/gen_c_v3_breakthroughs/exp2_trajectory_supervised_cdce_n08.json`
- `research/gen_c_v3_breakthroughs/exp3_gsnp_dsr_rank_escape_n09.json`

---

## Executive Summary

After synthesizing Gen A (`anra-hexcore`, Cycles 1–7), Gen B (`codex/kaggle`, 2026-04-06), and Gen C (`neon/hexcore-grand-discovery`, NB1–NB4 across 43 rescored checkpoints), three highest-priority blocking bottlenecks (`Q-P0.1`, `Q-P0.2`, `Q-P0.3`) prevented unified generalizable intelligence:

1. **`Q-P0.1` (`DEF-11` / `CE-31`) — Competitive Router Pathway Collapse:** NB3's `NonDilutedCognitiveRouter` collapsed `alpha -> 0.002` across 100% of seeds, producing `0.00%` causal transport flips.
   - **Resolution (`N07` / Theorem 28 / Donor `D13` — `DecoupledCompetenceRouter`):** Exact rational proof + stop-gradient mixture router + competence-gated polarization + self-calibrating **Confident-Error Residual-Augmented Supervision** (`sg((1 - alpha) * (1 - p_lang(y)) * (1 - H(p_lang)/log K))`).
   - **Result (`NB3_FastShortcut_Collapse`, 5/5 seeds, zero task/route labels):** Rescues unseen `L=10` accuracy from **`28.25%` (`alpha=0.0000`, `0.00%` transport flips)** to **`100.00%` (`alpha_comp=1.0000`, `alpha_ret=0.0001`, `71.75%` causal `disable_state` flips)** with **0/5 collapsed seeds**.

2. **`Q-P0.2` (`CE-32`) — Multi-Hop Final-Token CE Identifiability Wall:** NB4's `HEX-V3` contextual operator compiler hit a wall when trained solely on terminal final-token cross-entropy without step-by-step operator identifiability.
   - **Resolution (`N08` / Theorem 29 — Trajectory-Supervised Contextual Delta_1 Compiler):** Exact proof over $\mathbb{Z}_3$ that terminal-only `L=3` CE admits zero-loss identity shortcut (`I^3 = P^3`) yielding `0/3` accuracy at unseen `L=16` while step-1 trajectory supervision strictly separates true operators (`step1_sq_err = 6 > 0`).
   - **Result (5 seeds, 4-view crossed worlds up to unseen `L=32`):**
     - On `Mixed_L1_3` & `HardMultiHop_L3_4`: `CDCE` achieves **`94.75%–100.0%`** view accuracy (**`88.5%–100.0%`** 4-view joint) at unseen `L=16, 32`, while `DenseMLP` collapses to **`0.5%–4.5%`** 4-view joint even with full trajectory supervision (proving architecture is strictly necessary).
     - On `Periodic_CE32_L6` (training strictly at `L=6` on order-dividing-6 permutations where $P^6 = I$ strictly): `FinalTokenCE_CDCE` collapses to **`0.00%`** 4-view joint across `L=3, 16, 32` (confirming `CE-32`), `TrajSup_DenseMLP` fails at **`0.00%`**, and **`TrajSup_CDCE_N08`** breaks through to **`80.38% / 67.50%`** (`L=3`), **`61.63% / 50.00%`** (`L=16`), and **`62.75% / 49.50%`** (`L=32`) OOD across all 4 families.

3. **`Q-P0.3` (`CE-33`) — Ambient Input-Rank Saturation Ceiling in Continual Learning:** NB2 exposed that full-rank `MemorylessDSR-V2` achieves `0%` forgetting on `correlated_high_rank` (`rank(Sigma_t) = d = 32`) only by freezing plasticity to `0%`, while `LowRank-DSR-16` suffers `28.1%` forgetting.
   - **Resolution (`N09` / Theorem 30 / Donor `D14` — `GSNPExpandableDSRLayer`):** Exact proof over $\mathbb{Q}$ (`d=2`) that nonlinear hidden expansion (`H: 2 -> 4`) restores a strictly positive expanded hidden nullspace (`dim = 2 > 0`) despite `0D` linear input nullspace (`rank(Q1) = d`), achieving exact `0` old-task forgetting and `0` new-task error — bounded sharply by `CE-33` (distributional-identity ceiling `min_err_sq = 2`). Implemented with **ZERO raw replay samples** and **ZERO task IDs at inference** using compact $O(d^2)$ Gaussian moment sketches $(\mu_k, L_k)$, exact **Cholesky Mahalanobis Gaussian NLL novelty gating**, and **Generative Sketch Nullspace Projection (GSNP)** into $\ker(Q_{2,\text{exp}})$ plus `CE-30` exact post-AdamW invariance.
   - **Result (5 seeds, `d=32`, 4 sequential blind tasks, 7 methods, 4 regimes):**
     - `orthogonal_low_rank`: `all4 = 1.0000`, `forget = 0.0000`, `H = 1.0000`, `exp = 0` (zero unnecessary growth).
     - `moderate_overlap`: `all4 = 1.0000`, `forget = 0.0000`, `H = 1.0000`, `exp = 0`.
     - `correlated_high_rank` (`rank = 32 = d`): **`all4 = 1.0000`, `old0 = 1.0000`, `new = 1.0000`, `forget = 0.0000`, `H = 1.0000` (`exp = 3`)** — outperforming memoryful `replay_64` (`all4 = 0.9880`, `forget = 0.0104`) with **ZERO raw replay data**, while `dsr_v2` freezes (`new = 0.0000, H = 0.0000`) and `low_rank_dsr_16` drops to `all4 = 0.6687` (`forget = 0.2813`).
     - `zero_mean_anisotropic_high_rank` (adversarial stress: **all 4 tasks share exact zero mean $\mu_t \equiv 0$** and full-rank 32D support, differing only in anisotropic covariance spectrum): **`all4 = 0.9938`, `old0 = 0.9833`, `new = 1.0000`, `forget = 0.0167`, `H = 0.9915` (`exp = 2`)** — again outperforming `replay_64` (`all4 = 0.9860`) with **ZERO raw replay data**.

---

## Exact Quantitative Tables

### 1. Exact Rational ($\mathbb{Q}$) Theorems (`proof_gen_c_v3_theorems.py`)

| Theorem / CE | Claim Proven over Exact $\mathbb{Q}$ | Key Verified Quantity | Status |
| :--- | :--- | :--- | :--- |
| **Theorem 28 / `CE-31`** | Coupled polarization (`lam = 0.05`) traps `alpha -> 0` even against a 100%-perfect `state_head` when `lang_head` reaches `0.90`; coupled gradient is starved `198x` at `alpha = 0.01`; `N07` decoupled routing restores full gradient `1` and strictly escapes. | `total_dL_dalpha = +391/10000 > 0` (trap); `starvation_ratio = 20000/101 ≈ 198x`; `N07 dL_dalpha = -99/10000 < 0` | **EXACT PROVEN** |
| **Theorem 29 / `CE-32`** | `L=3`-only terminal CE over $\mathbb{Z}_3$ admits zero-loss identity shortcut (`I^3 = P^3`) failing unseen `L=16` (`0/3` vs `3/3`); `N08` step-1 trajectory supervision strictly penalizes shortcut. | `shortcut_L3_err = 0`, `shortcut_L16_acc = 0/3`, `true_L16_acc = 3/3`, `N08 step1_sq_err = 6 > 0` | **EXACT PROVEN** |
| **Theorem 30 / `CE-33`** | Full-rank Task 1 (`rank(Q1) = 2 = d`) leaves `linear_input_nullspace_dim = 0`, yet nonlinear ReLU expansion (`H: 2 -> 4`) yields `expanded_hidden_nullspace_dim = 2 > 0` with exact `0` Task-1 forgetting and `0` Task-2 error; sharp distributional-identity ceiling (`CE-33`). | `t1_forgetting_sq = 0`, `t2_err_sq = 0`; `CE-33 min_err_sq = 2` when $P_1 \equiv P_2$ | **EXACT PROVEN** |

### 2. Experiment 1 (`Q-P0.1` — `N07`, 5 Seeds)

| Regime | Arm | Ret Acc | Comp L2 | Comp L10 (Unseen) | $\alpha_{\text{ret}}$ | $\alpha_{\text{comp,L10}}$ | Frac $\alpha<0.05$ | `disState` Flip (L10) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mixed_L2_L3_20pct` | `legacy_polarized_router` | 1.0000 | 1.0000 | 1.0000 | 0.0025 | 0.9995 | 0.0000 | 0.7175 |
| `Mixed_L2_L3_20pct` | `coupled_nopolar_only` | 1.0000 | 1.0000 | 1.0000 | 0.0068 | 0.9975 | 0.0000 | 0.7175 |
| `Mixed_L2_L3_20pct` | `warmstart_then_polarized` | 1.0000 | 1.0000 | 0.9938 | 0.0104 | 0.9998 | 0.0000 | 0.7262 |
| `Mixed_L2_L3_20pct` | **`decoupled_competence_n07`** | **1.0000** | **1.0000** | **1.0000** | **0.0038** | **0.9991** | **0.0000** | **0.7175** |
| `NB3_FastShortcut_Collapse` | `legacy_polarized_router` | 1.0000 | 1.0000 | **0.2825** | 0.0001 | **0.0000** | **1.0000** | **0.0000** |
| `NB3_FastShortcut_Collapse` | `coupled_nopolar_only` | 1.0000 | 1.0000 | **0.2825** | 0.0003 | **0.0001** | **1.0000** | **0.0000** |
| `NB3_FastShortcut_Collapse` | `warmstart_then_polarized` | 1.0000 | 0.9900 | 0.7913 | 0.0008 | 0.9998 | 0.0000 | 0.7625 |
| `NB3_FastShortcut_Collapse` | **`decoupled_competence_n07`** | **1.0000** | **1.0000** | **1.0000** | **0.0001** | **1.0000** | **0.0000** | **0.7175** |

*Critical scientific takeaway:* Removing early polarization alone (`coupled_nopolar_only`) does **NOT** cure NB3's router collapse (`1.0000` fraction collapsed, `0.2825` L10 accuracy), and naive warm-starting (`warmstart_then_polarized`) poisons 1–2 seeds with Retrieval noise (`0.7913`). Only **decoupled stop-gradient routing + self-calibrating Confident-Error Residual-Augmented Supervision (`N07`)** achieves `1.0000` across all 5 seeds in both regimes.

### 3. Experiment 2 (`Q-P0.2` — `N08`, 5 Seeds, 4-View Crossed Worlds)

| Regime | Arm | L3 (View / 4-View) | L16 (View / 4-View) | L32 (View / 4-View) | L32 World Resp | L32 Rend Inv |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Mixed_L1_3` | `FinalTokenCE_DenseMLP` | 0.2875 / 0.0300 | 0.2738 / 0.0100 | 0.2913 / 0.0150 | 0.1700 | 0.6600 |
| `Mixed_L1_3` | `FinalTokenCE_CDCE` | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9650 / 0.9300 | 0.9750 | 0.9900 |
| `Mixed_L1_3` | `TrajSup_DenseMLP` | 0.3337 / 0.0600 | 0.2575 / 0.0050 | 0.3088 / 0.0250 | 0.2250 | 0.5850 |
| `Mixed_L1_3` | **`TrajSup_CDCE_N08`** | **1.0000 / 1.0000** | **0.9975 / 0.9950** | **0.9475 / 0.8850** | **0.9650** | **0.9600** |
| `HardMultiHop_L3_4` | `FinalTokenCE_DenseMLP` | 0.3363 / 0.0650 | 0.2712 / 0.0150 | 0.3125 / 0.0350 | 0.2150 | 0.6150 |
| `HardMultiHop_L3_4` | `FinalTokenCE_CDCE` | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9950 | 1.0000 |
| `HardMultiHop_L3_4` | `TrajSup_DenseMLP` | 0.3838 / 0.0850 | 0.3063 / 0.0450 | 0.3300 / 0.0400 | 0.2450 | 0.6700 |
| `HardMultiHop_L3_4` | **`TrajSup_CDCE_N08`** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **0.9850 / 0.9650** | **0.9900** | **0.9900** |
| `Periodic_CE32_L6` | `FinalTokenCE_DenseMLP` | 0.1837 / 0.0000 | 0.1512 / 0.0000 | 0.1438 / 0.0000 | 0.0400 | 0.8450 |
| `Periodic_CE32_L6` | `FinalTokenCE_CDCE` | 0.1850 / **0.0000** | 0.1712 / **0.0000** | 0.1962 / **0.0000** | 0.0050 | 0.8500 |
| `Periodic_CE32_L6` | `TrajSup_DenseMLP` | 0.1937 / 0.0050 | 0.1600 / 0.0000 | 0.1688 / 0.0000 | 0.2150 | 0.5850 |
| `Periodic_CE32_L6` | **`TrajSup_CDCE_N08`** | **0.8038 / 0.6750** | **0.6163 / 0.5000** | **0.6275 / 0.4950** | **0.6700** | **0.6700** |

### 4. Experiment 3 (`Q-P0.3` — `N09`, 5 Seeds, `d=32`, 4 Sequential Blind Tasks)

| Regime | Method | Parent | Old T0 After | New T3 | All-4 Mean | Forgetting | Harmonic H | Final H | Exp |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `orthogonal_low_rank` | `finetune_wd` / `ewc` / `lora` | 1.0000 | 0.0000 | 1.0000 | 0.25–0.45 | 1.0000 | 0.0000 | 48 | 0 |
| `orthogonal_low_rank` | `dsr_v2` | 1.0000 | 1.0000 | 0.0000 | 0.7396 | 0.0000 | 0.0000 | 48 | 0 |
| `orthogonal_low_rank` | `low_rank_dsr_16` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 48 | 0 |
| `orthogonal_low_rank` | **`gsnp_expandable_dsr_n09`** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **1.0000** | **48** | **0** |
| `moderate_overlap` | `replay_64` | 1.0000 | 1.0000 | 1.0000 | 0.9995 | 0.0000 | 1.0000 | 48 | 0 |
| `moderate_overlap` | `low_rank_dsr_16` | 1.0000 | 1.0000 | 1.0000 | 0.9953 | 0.0000 | 1.0000 | 48 | 0 |
| `moderate_overlap` | **`gsnp_expandable_dsr_n09`** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **1.0000** | **48** | **0** |
| `correlated_high_rank` | `finetune_wd` | 1.0000 | 0.0000 | 0.9979 | 0.2849 | 1.0000 | 0.0000 | 48 | 0 |
| `correlated_high_rank` | `ewc` | 1.0000 | 0.0000 | 1.0000 | 0.3875 | 1.0000 | 0.0000 | 48 | 0 |
| `correlated_high_rank` | `lora` | 1.0000 | 0.0000 | 0.9958 | 0.2490 | 1.0000 | 0.0000 | 48 | 0 |
| `correlated_high_rank` | `replay_64` (64 raw samples) | 1.0000 | 0.9896 | 0.9979 | 0.9880 | 0.0104 | 0.9937 | 48 | 0 |
| `correlated_high_rank` | `dsr_v2` | 1.0000 | 1.0000 | **0.0000** | 0.4906 | 0.0000 | **0.0000** | 48 | 0 |
| `correlated_high_rank` | `low_rank_dsr_16` | 1.0000 | 0.7188 | 0.9521 | 0.6687 | 0.2813 | 0.8165 | 48 | 0 |
| `correlated_high_rank` | **`gsnp_expandable_dsr_n09`** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **1.0000** | **144** | **3** |
| `zero_mean_anisotropic_high_rank` | `finetune_wd` / `ewc` / `lora` | 1.0000 | 0.0000 | 1.0000 | 0.25–0.26 | 1.0000 | 0.0000 | 48 | 0 |
| `zero_mean_anisotropic_high_rank` | `replay_64` (64 raw samples) | 1.0000 | 0.9896 | 1.0000 | 0.9860 | 0.0104 | 0.9947 | 48 | 0 |
| `zero_mean_anisotropic_high_rank` | `dsr_v2` | 1.0000 | 1.0000 | **0.0000** | 0.4964 | 0.0000 | **0.0000** | 48 | 0 |
| `zero_mean_anisotropic_high_rank` | `low_rank_dsr_16` | 1.0000 | 0.9000 | 0.9979 | 0.6010 | 0.1000 | 0.9457 | 48 | 0 |
| `zero_mean_anisotropic_high_rank` | **`gsnp_expandable_dsr_n09`** | **1.0000** | **0.9833** | **1.0000** | **0.9938** | **0.0167** | **0.9915** | **112** | **2** |

---

## Opt-In Production Implementations (`anra/core/hexcore_state.py`)

- `DecoupledCompetenceRouter` (**Donor `D13`**, opt-in; `V2_MODEL.use_hexcore = False` default unchanged)
- `GSNPExpandableDSRLayer` (**Donor `D14`**, opt-in subclass of `MemorylessDSRLayer`; includes `check_rank_saturation_and_expand()`, exact Cholesky Mahalanobis NLL gating, GSNP synthetic nullspace estimation, and `CE-30` `enforce_nullspace_invariance_()`)

## Known Limitations & Honest Boundary Conditions

1. **`N07` (`DecoupledCompetenceRouter`):** Requires the training stream to contain at least a small fraction (`>= 4%`) of compositional queries where `lang_head`'s shortcut makes confident errors; if `100.0%` of training data is solvable identically by `lang_head`, no unsupervised signal exists to prefer `state_head` without explicit architectural routing or multi-hop exposure. Next step: validate `D13` directly inside full PyTorch NB3 Transformer (Qwen/Tiny-Transformer GPU run on Kaggle).
2. **`N08` (`TrajSup_CDCE_N08`):** On `Periodic_CE32_L6` (trained exclusively on bijective $P^6=I$ permutations), zero-shot OOD accuracy across non-bijective families (`automata`, `dyck_stack`) is `62.75% / 49.50%` at `L=32` (vs `0.00%` for `FinalTokenCE_CDCE` and `TrajSup_DenseMLP`), showing that periodic training alone leaves a non-bijective generalization gap until mixed with merge-type trajectories. Next step: validate `N08` inside full PyTorch NB4 `HEX-V3` with real text-rendered rule tables.
3. **`N09` (`GSNPExpandableDSRLayer`):** Subject to Theorem 30's sharp `CE-33` impossibility boundary — if two blind tasks have strictly identical input distributions $P_1(x) \equiv P_2(x)$ (matching both mean AND covariance AND higher moments) with conflicting labels, zero-task-ID separation is mathematically impossible for any deterministic map (requiring context conditioning or task tokens). For non-Gaussian multimodal supports, replacing single-Gaussian sketches with small $K$-component GMM sketches is a straightforward extension.
