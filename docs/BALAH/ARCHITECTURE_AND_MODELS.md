# BALAH · Architecture & Model Specifications

This document covers **both** new model suites committed on branch **`BALAH`**:
1. **ELENDIL V11 · Briareus V5** (`experiments/v11/`) — raw-token parsing, shared-symbol bridging, learned Bayesian hypothesis bank, and width-proportional continual subspace protection.
2. **ANRQ DIA-01 / DIA-02 · `Optimus-1`** (`AnRqUnifiedMind` / alias `Optimus1` in `experiments/dia/`) — compositional skill consolidation, Sinkhorn alphabet alignment, zero-oracle `EIG` active querying, utility-regret metacognition, and exact function-preserving expansion.

---

## 1. ANRQ DIA-01 / DIA-02 · `Optimus-1` (`experiments/dia/`)

Source files:
- [world_dia.py](../../experiments/dia/world_dia.py)
- [dia_model.py](../../experiments/dia/dia_model.py)
- [dia_unified.py](../../experiments/dia/dia_unified.py)
- [gauntlet_dia.py](../../experiments/dia/gauntlet_dia.py)
- [run_dia01_stage0_rtx4050.py](../../experiments/dia/run_dia01_stage0_rtx4050.py)

```mermaid
flowchart LR
    Obs["Raw / Renamed Observation (perm or polarity flip)"] --> Bridge["InterfaceBridge (Sinkhorn U, 16 iters)"]
    Bridge --> Core["CompositionalSkillCore (M1 @ M2 + atomic consolidation)"]
    Core --> Out["Canonical / Aligned Output Distribution"]
    Teacher["Unlabeled / Active Teacher (K=2 budget)"] --> Bayes["ActiveBayesLearner (Learned EM bank, EIG / LP)"]
    Bayes --> Core
    Features["8 Observable Features (H, conf, EIG, costs)"] --> Meta["MetacogControllerDIA (utility-regret residual MLP)"]
    Meta --> Action["Action: ACT_FAST / COMPUTE_MORE / QUERY_TEACHER / ABSTAIN"]
    Core -. "unlock_skill_for_revision(k)" .-> Rev["Targeted Single-Skill Revision (0% collateral)"]
    Grow["ExpandableDIACore (0-col SwiGLU widening)"] -. "diff = 0.00e+00" .-> Core
```

### 1.1 Module Specifications
| Component | Key Mechanism & Equations | Key Parameters / Defaults |
|---|---|---|
| **`InterfaceBridge`** | Differentiable Sinkhorn doubly-stochastic matrix $U \in \mathbb{R}^{M \times M}$: $x_{\text{canon}} = x U^\top$, $y_{\text{canon}} = x_{\text{canon}} P_k$, $y_{\text{new}} = y_{\text{canon}} U$, trained with `NLL + 0.05 * H(U)`. | `num_values=23`, `sinkhorn_iters=16`, `lr=0.40` |
| **`CompositionalSkillCore`** | Maintains trainable residual tables `skill_logits[k]`, compositional routing vectors `comp_left_logits[k]`, `comp_right_logits[k]`, gate `comp_gate_logit[k]` (init `1.5`), and frozen `consolidated_tables`. Composes strictly over consolidated prior skills: $M_{\text{comp}} = M_1 M_2$ where $M_1 = \sum \alpha_l P_i$, $M_2 = \sum \alpha_r P_j$. Two-phase atomic `consolidate_skills()` snapshots all sibling tables before setting any mask bit. `unlock_skill_for_revision(k)` resets only skill `k`'s own stale logits/routing. | `num_values=23`, `max_skills=32/40` |
| **`ActiveBayesLearner`** | Learned `[H, M, M]` operator library (zero hardcoded formulas!) trained via usage-balanced EM slot discovery (`slot_usage_ema` never read in `forward()`). Exact deduplicated Bayesian posterior $q(h \mid D)$ (order- & duplicate-padding-invariant). Zero-oracle `select_query_eig`, `select_query_learning_progress`, and `select_query_naive_entropy`. | `num_values=13`, `num_hypotheses=64` |
| **`ExpandableDIACore`** | Multi-layer residual `SwiGLU` processor (`forward_single` + `forward_multistep`). `expand_ff(new_ff)` copies existing slices, Gaussian-inits new `w_gate`/`w_up` rows, and **zero-inits new `w_down` columns** → exact bit-for-bit preservation (`0.00e+00` diff on CUDA) while passing gradients into new capacity on step 1. | `d_model=32`, `ff: 16 → 256 → 1280` (`22.8K → 386.8K` params) |
| **`MetacogControllerDIA`** | `LayerNorm(8)` → `Linear(8, 64)` → `SiLU` → residual block → `Linear(64, 4)`. Trained strictly with `12.0 * utility_regret + 0.5 * CE` using only 8 observable features (zero oracle labels at inference). | `in_dim=8`, `hidden=64`, `1,500` cosine steps |

### 1.2 Verified RTX 4050 Results (`DIA01_STAGE05_AND_DIA02_PROOF.json`, `30.4 MB` VRAM, `404.05s`)
- **`F1_transfer` = `PROMOTE`:** `DIA-0` `s4_steps_to_90 = 12.83` vs `180.0` (`from_scratch` & `extra_flops`), **`unseen_x (18..22) = 98.65%`** vs `5.21%`, **`retention = 100.00%`**, **`3→15` zero-shot renamed transfer = `100.00%`** vs `4.43%` flat. *(Note: JSON key `ren_2to16` / `stage5_renamed_2to16_zeroshot_acc` stores the `3→15` result from skills `[0, 1, 4]`.)*
- **`F2_active_teacher` = `PROMOTE`:** `K=2` unqueried accuracy: `oracle = 92.00%`, **`LP = 91.62%`**, **`naive_ent = 91.43%`**, **`EIG = 90.77%`**, `random = 60.42%`, `passive = 27.98%`.
- **`F3_growth` = `HOLD_OR_REJECT`:** `max_preservation_diff = 0.00e+00`, `expanded = 90.59 GF` vs `fixed_large = 267.36 GF` (`2.95×` savings), but accuracy plateaued at `58.89% / 58.95% / 59.15%` (flat MLP representational ceiling on 2-step `GF(23)` multi-register task).
- **`F4_metacog` = `PROMOTE`:** `paired_both_correct = 100.00%` (`min = 100.00%`, `288/288` pairs), `utility_regret = 0.0000` (vs `always_act = 0.1766`), all 3 boundaries `1.000 / 1.000 / 1.000`; `belief_revision = 100.00%`, `collateral = 0.00%`.
- **`F5_unified_lifecycle` (`Optimus-1` / `AnRqUnifiedMind`) = `PROMOTE` (`3/3` seeds):** `birth = 6.03%` → `S1 = 100.0%` → `S1..S3 = 100.0%` → `active_K2 = 89.63%` → `revision = 100.0% (0.0% col)` → `3→15 perm = 100.0%` → `polarity_flip = 100.0%` → `S4 = 12.0 steps` vs fresh `33.0` (`unseen_x = 93.85%` vs fresh `5.13%`) → `final_ret = 100.0%`.

---

## 2. ELENDIL V11 · Briareus V5 (`experiments/v11/`)

Source files:
- [world_v11.py](../../experiments/v11/world_v11.py)
- [recipes_v11.py](../../experiments/v11/recipes_v11.py)
- [briareus_v5.py](../../experiments/v11/briareus_v5.py)
- [worker_v11.py](../../experiments/v11/worker_v11.py)
- [local_rtx4050_v11_bench.py](../../experiments/v11/local_rtx4050_v11_bench.py)

### 2.1 Three Surgical Upgrades Over V10 Briareus V4
1. **`RoPESpanParserV5` + Shared-Symbol Bridge:**
   - Exact `NOOP_OP=0` padding invariance via `non_pad_pos` RoPE coordinates and masked `Conv1d(k=3, 5)` stem, translation-invariant forward-plateau cursor (no absolute `step_pos_emb` on raw steps), 6 field pointers.
   - Dedicated `raw_router_dst`/`raw_router_src` and real execution symbol heads `raw_a_head`/`raw_b_head` softly embedded into the **same** `prog_op_emb`/`prog_const_emb` tables and `step_op_bank`/`step_op_bank_2` as structured `T1`/`T4` steps (zero latent collision!).
   - Training-only auxiliary step-parse supervision (`step_dst/src/a/b/cond_r/branch_taken/trace`); **zero hints at inference**.
2. **`LearnedHypothesisBayesSynthesizer` + EM Slot Discovery:**
   - Differentiable Bayesian `[H, M, M]` operator library (`H=512`, `M=16`, zero hardcoded `mod 11` or quadratic formulas) with exact unique-evidence deduplication (order- & duplicate-padding-invariant) and training-only EM slot discovery M-step (`slot_usage_ema` never read in `forward()`). Zero `demo_ce` copy reward.
3. **`SurgicalSubspaceProtectorV3` (`CSB-GSNP v3`):**
   - Width-proportional SVD null-space protection `max_rank = max(48, min(128, w // 10))` (`S20 w=768 -> rank=76`, `S50 w=1216 -> rank=121`), `anchor_weight=1.0`, always-on projection across **all** steps in unified mode after `b1`.

### 2.2 Verified RTX 4050 Results Against Untouched `GAUNTLET V10` (`RTX4050_V11_PROOF.json`)
| Model (`width=128`, `55%` VRAM cap) | Params | Peak VRAM | Verified `GAUNTLET V10` Headline Metrics |
|---|---:|---:|---|
| **`v11_r2_raw_parser`** (`1,000` upd) | `1.42M` | `93.8 MB` | `T1 = 100.0% / 100.0%`; **`T2 L4/L8 = 100.0% / 100.0%`** (vs V10 50M `16.7%`), `pad8/pad16/dist_agr = 1.000`, `cursor_abl = -54.7pp`, `L16 = 43.8%`, `L32 = 10.9%` |
| **`v11_code_trace_briareus`** (`1,000` upd) | `1.42M` | `101.8 MB` | **`T5 all_written_L4 = 100.0%`** (vs V10 50M `16.1%`), **`branch_paired = 90.6%`** (`F=100.0%`, `T=96.9%`), `comm_agr = 1.000`, **`L8 = 98.4%`**, `L12 = 36.7%` |
| **`v11_r3_inducer`** (`1,500` upd) | `2.09M` | `51.3 MB` | **`T3 unseen_query = 96.9% / paired = 96.9%`** (vs V10 50M `8.3–15.6%`), **`r3_in_r2 = 96.9%`**, `ab = 1.00/1.00/0.00/1.00`, `margin = +96.9pp` (`unpaired` falsifier: `9.4%`) |
| **`v11_briareus_v5_unified`** (`2,700` upd) | `2.09M` | `116.1 MB` | **ONE checkpoint:** `T1 = 99.2% / 87.5%`, **`T2 L4/L8 = 100.0% / 98.4%`**, **`T3 unseen = 90.6% / comp = 60.9%`**, `T4 mABu = 71.5% / X = 75.0%`, **`T5 L4 = 95.3% / branch_pair = 93.8% / L8 = 95.3%`** |

### 2.3 Honest Open Caveats on `Briareus V5`
1. **`T3 renamed_acc` is low (`6.25%` specialist, `12.5%` unified):** solved in `BALAH` `DIA-01/DIA-02` via Sinkhorn `InterfaceBridge`, not yet fused into `Briareus V5` itself.
2. **Long-horizon zero-shot cursor decay:** `T2 L16 = 39–44%`, `L32 = 11–23%` (beyond max train `L12`); `T5 L12 = 34–37%` (beyond max train `L6`).
3. **Unified `T4` trade-off:** `71.5%` `mean_AB_unique` beats V10 50M Unified (`63.2–65.2%`) but trails V11 Round 1 (`99.2%`) under the heavier 9-slot mix.
4. **Local proof scope:** Single seed (`701`), `width=128`, `public_test` only — no `S20`/`S50` multi-seed Kaggle run yet.
