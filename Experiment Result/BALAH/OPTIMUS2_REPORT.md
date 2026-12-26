# ANRQ · BALAH — `Optimus-2` Official Research Report

> **Official Model Name:** **`Optimus-2`** (`ANRQ-OPTIMUS-2-BALAH-v1`)
> **Branch:** `BALAH` (includes 100% of `origin/Elendril`, GAUNTLET IVIL v2.0.0 & Palantiri Level 9)
> **Hardware:** Local `NVIDIA GeForce RTX 4050 Laptop GPU` (`55%` VRAM cap, peak **`37.5 MB`** VRAM, `1,003.45s` wall time, `torch 2.11.0+cu128`)
> **Seeds:** `[701, 727, 751]`
> **GAUNTLET-OP2 Digest (`gauntlet_op2_sha256`):** `5316921908e03312684a6d720e9d7e7a75a535d6bf7072752ac23c3957fd7df2`
> **Artifacts:** [OPTIMUS2_PROOF.json](file:///C:/Users/ankit/.gemini/antigravity/scratch/Elendril-VX95/Experiment%20Result/BALAH/OPTIMUS2_PROOF.json) · [OPTIMUS2_SPEC.md](file:///C:/Users/ankit/.gemini/antigravity/scratch/Elendril-VX95/docs/BALAH/OPTIMUS2_SPEC.md) · [experiments/optimus2/](file:///C:/Users/ankit/.gemini/antigravity/scratch/Elendril-VX95/experiments/optimus2/) · [test_optimus2.py](file:///C:/Users/ankit/.gemini/antigravity/scratch/Elendril-VX95/tests/test_optimus2.py)

---

## 1. Executive Summary — `5 / 6` `PROMOTE`, `1` Honest `HOLD_OR_REJECT`

| Gate | Hypothesis | Verdict | Key Verified Evidence (`3` Seeds: `701, 727, 751`) |
|---|---|---|---|
| **`G1_latent_transfer_and_fewshot`** | Continuous neural latent operators over `GF(61)` (zero `[61, 61]` discrete table parameters) achieve zero-forgetting compositional transfer and unseen-input generalization. | **`PROMOTE`** | `s1 = 100.00%`, `s4_full = 100.00%`, **`s4_unseen_x (45..60) = 100.00%`** vs **`from_scratch = 2.86%`** (**`+97.14pp`**), **`retention = 100.00%`**, few-shot `k=2/3/4`: **`83.33% / 95.83% / 96.09%`**. |
| **`G2_causal_dag_vs_local_override`** | Live causal dependency DAG cleanly separates **causal parent revision** (instant zero-retrain child propagation, zero unrelated collateral) from **local override** (child detached, parent & sibling untouched). | **`PROMOTE`** | **All 3 seeds:** `causal_p8 = 100.00%`, **`prop16 = 100.00%`**, **`prop24 = 100.00%`**, **`collateral = 0.00%`**; `loc16 = 100.00%`, **`keep8 = 100.00%`**, **`keep24 = 100.00%`**. |
| **`G3_noisy_active_teacher`** | Noise-aware EM Bayes learner (`15%` uniform label noise) with zero-oracle `EIG` beats random and passive querying by `≥ +15pp` at `K=3` on clean unqueried inputs. | **`HOLD_OR_REJECT`** *(honest)* | At `K=3`: **`EIG = 81.28%`**, `random = 67.66%` (**`+13.62pp`**, `1.38pp` short of `+15pp` gate), `passive = 30.47%` (**`+50.81pp`**). Note: at `K=2`, `EIG` led random by **`+26.70pp`** (`76.25%` vs `49.55%`). |
| **`G4_compositional_growth`** | Expandable continuous compositional slots (`8→16→32`) and rank (`12→20→32`) preserve existing functions (`<1e-4`), beat fixed-small by `≥+30pp`, match fixed-large, and save lifetime FLOPs. | **`PROMOTE`** | `small = 26.18%` (`3.5389 GF`) → **`expanded = 100.00%` (`65.0851 GF`, `diff = 4.29e-06`, `1.79×` fewer FLOPs)** → `large = 100.00%` (`116.5492 GF`). |
| **`G5_raw_parser_and_interface_bridge`** | Fusing Briareus V5's `RoPESpanParserV5` directly onto `CausalDAGSkillCore` achieves raw-token invariance, and Sinkhorn `LatentInterfaceBridge` transfers `4→20` unseen skills zero-shot under polarity flip & random `61!` permutation. | **`PROMOTE`** | **All 3 seeds:** **`raw_L2 = 100.00%`**, **`pad16_agr = 100.00%`**, **`distractor_agr = 100.00%`**, **`polarity_4to20 = 100.00%`**, **`random_perm_4to20 = 100.00%`**. |
| **`G6_metacog_counterfactual`** | Normalized residual metacognitive controller trained directly on expected utility regret flips decisions across 96 counterfactual pairs with lower regret than always-ACT. | **`PROMOTE`** | **`paired_both_correct = 100.00%`** (`min = 100.00%`), **`utility_regret = 0.0000`** vs `always_act_regret = 0.1766`. |

---

## 2. `Optimus-1` → `Optimus-2` Architectural & Scientific Upgrades

| Dimension | `Optimus-1` (`DIA-01/DIA-02`) | `Optimus-2` (`ANRQ-OPTIMUS-2-BALAH-v1`) | Impact |
|---|---|---|---|
| **Operator Representation** | Discrete learnable `[23, 23]` tables | **`ContinuousLatentOp`** low-rank residual neural maps in QR `R^64` (zero `[61, 61]` table params) | Eliminates discrete table lookup parameters in the core |
| **Algebraic World & Scale** | `GF(23)`, 24 skills (`324` pairs / `292` distinct) | **`GF(61)`**, **32/32 unique skills** (`576` pairs / `542` distinct, `61! ≈ 5.07 × 10⁸³` perms) | Harder composition, larger permutation space |
| **Composition Structure** | Flattened/baked static tables after consolidation | **Live Causal Dependency DAG** (`NODE_PRIMITIVE` / `NODE_COMPOSED` / `NODE_LOCAL_OVERRIDE`) | Revising `skill 8` immediately propagates to `16` & `24` (`100%`, `0%` col) vs local override (`100%` isolated) |
| **Developmental Growth** | Flat SwiGLU MLP (`HOLD_OR_REJECT`: `58.9%` vs `59.2%`) | **Expandable Compositional Operator Core** (`8→16→32` slots, `12→20→32` rank) | **`26.18% → 100.00%`** (`diff = 4.29e-06`, **`1.79×` fewer FLOPs**) |
| **Raw-Token Perception** | Separate `Briareus V5` proof | **Fused `RawTokenBridgeOP2`** reusing `RoPESpanParserV5` live over `CausalDAGSkillCore` | **`100.00%`** `L2`, `pad16`, and distractor agreement |
| **Alphabet Bridge** | `GF(23)` `3→15` (`100.0%`) | `GF(61)` **`4→20`** linear probability transport (`U^T P_s U`, `sinkhorn_iters=20`) | **`100.00%`** polarity flip & random `61!` permutation |
| **Active Teacher** | Noiseless (`0%` noise, `K=2: 90.77%`) | **`15%` uniform teacher label noise** (`NoisyActiveBayesLearner`) | Honest `HOLD_OR_REJECT`: `K=3` `81.28%` vs `67.66%` rnd (`+13.62pp`) |
| **Overall Gate Verdict** | `4 / 5` `PROMOTE` (`F3` held) | **`5 / 6` `PROMOTE`** (`G3` honestly held) | Peak VRAM: **`37.5 MB`** (55% cap on RTX 4050) |

---

## 3. Exact-Table Reference Audit (`DIA-02 GF(23)` vs `Optimus-2 GF(61)`) & Few-Shot Curve

### 3.1 Exact Discrete-Table Reference Ceiling

| Support `k` / skill | `DIA-02 GF(23)` (`324` pairs / `292` distinct) | `Optimus-2 GF(61)` (`576` pairs / `542` distinct) | `GF(61)` Unique Pair Frac | **`Optimus-2` Neural Few-Shot (`unseen_x 45..60`)** |
|---:|---:|---:|---:|---:|
| `k = 0` | `4.71%` | — | — | — |
| `k = 1` | `10.31%` | `12.66%` | `0.00%` | — |
| `k = 2` | `81.60%` | `92.99%` | `86.69%` | **`83.33%`** (`0.88 / 0.88 / 0.75`) |
| `k = 3` | `99.69%` | `99.94%` | `99.88%` | **`95.83%`** (`1.00 / 1.00 / 0.88`) |
| `k = 4` | `99.98%` | `100.00%` | `100.00%` | **`96.09%`** (`1.00 / 1.00 / 0.88`) |
| Full `TRAIN_XS (0..44)` | `100.00%` | `100.00%` | `100.00%` | **`100.00%`** (`1.00 / 1.00 / 1.00` vs `scr = 2.86%`) |

- **Propagation Ground Truth:**
  - `DIA-02 GF(23)`: `changed_rows_if_rule_8_propagates = {14: 23, 23: 23}`.
  - `Optimus-2 GF(61)`: `changed_rows_if_parent_8_propagates = {16: 61, 24: 61}`.

> **Honest Note on Few-Shot Identifiability:** Even in `GF(61)`, once the `S1..S3` library (`24` skills) is consolidated, searching `24 × 24 = 576` compositions is nearly uniquely identifiable at `k = 3–4` (`99.94%–100.00%`). `Optimus-2` eliminates stored `[61, 61]` transition tables and proves live DAG composition, **but** true open-world few-shot novelty still requires unbounded composition spaces beyond a finite learned operator bank.

---

## 4. Detailed Per-Seed Results & Resource Profile

### 4.1 `G1` & `G2` — Latent Transfer & Live Causal DAG (Per Seed)

| Seed | `S1` | `S4 unseen_x` (vs `scr`) | Few-Shot `k=2/3/4` | `skill_16` / `skill_24` DAG Edges | `causal_p8` | `prop16` | `prop24` | `col` | `loc16` | `keep8` | `keep24` |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `701` | `1.000` | **`1.000`** (`0.031`) | `0.88 / 1.00 / 1.00` | `[1, 8, 5]` / `[1, 8, 2]` | **`1.000`** | **`1.000`** | **`1.000`** | **`0.0000`** | **`1.000`** | **`1.000`** | **`1.000`** |
| `727` | `1.000` | **`1.000`** (`0.031`) | `0.88 / 1.00 / 1.00` | `[1, 8, 5]` / `[1, 8, 2]` | **`1.000`** | **`1.000`** | **`1.000`** | **`0.0000`** | **`1.000`** | **`1.000`** | **`1.000`** |
| `751` | `1.000` | **`1.000`** (`0.023`) | `0.75 / 0.88 / 0.88` | `[1, 8, 5]` / `[1, 8, 2]` | **`1.000`** | **`1.000`** | **`1.000`** | **`0.0000`** | **`1.000`** | **`1.000`** | **`1.000`** |
| **Mean** | **`1.000`** | **`1.000`** (`0.0286`) | **`0.8333 / 0.9583 / 0.9609`** | exact match `3/3` | **`1.000`** | **`1.000`** | **`1.000`** | **`0.0000`** | **`1.000`** | **`1.000`** | **`1.000`** |

### 4.2 `G3` — `15%` Noisy-Teacher Active Querying (Clean Unqueried Inputs)

| Strategy | `K = 1` | `K = 2` | `K = 3` *(gate)* | `K = 4` |
|---|---:|---:|---:|---:|
| **`EIG` (noise-aware)** | `37.28%` | **`76.25%`** | **`81.28%`** | **`86.81%`** |
| `random` | `32.96%` | `49.55%` | `67.66%` | `75.81%` |
| `passive` | `24.18%` | `25.45%` | `30.47%` | `69.01%` |
| **`EIG - random`** | `+4.32pp` | **`+26.70pp`** | **`+13.62pp`** *(gate `≥ +15pp` → `HOLD`)* | `+11.00pp` |
| **`EIG - passive`** | `+13.10pp` | **`+50.80pp`** | **`+50.81pp`** | `+17.80pp` |

> **Honest Analysis of `G3` (`HOLD_OR_REJECT`):** The preregistered `≥ +15.0pp` margin over `random` at `K=3` was **not** lowered. Under `15%` uniform teacher noise over `ACTIVE_MODULUS = 13`, `EIG` dominates heavily at `K=2` (`+26.70pp` vs random, `+50.80pp` vs passive) and at `K=3` vs passive (`+50.81pp`), because informative queries split equivalence classes immediately. By `K=3`, three random queries carry enough redundancy to absorb occasional single-point corruption and narrow the gap to `+13.62pp`. Next iteration: evaluate **repeated/confirmatory querying** and **adaptive stopping** under `15–25%` noise where `EIG` decides *when* to re-query a suspected corrupted observation.

### 4.3 `G5` — Raw-Token `RoPESpanParserV5` & `GF(61)` Sinkhorn Bridge (Per Seed)

| Seed | `raw_L2` | `pad16_agr` | `distractor_agr` | `polarity_4to20` | `random_perm_4to20` |
|---:|---:|---:|---:|---:|---:|
| `701` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** |
| `727` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** |
| `751` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** |

### 4.4 RTX 4050 Peak VRAM & Runtime Profile

| Family | Peak VRAM (MB) | Key Compute Metric |
|---|---:|---|
| `G1_G2` | `21.2` | Continuous latent `GF(61)` DAG training + causal revision + local override |
| `G3` | `16.7` | 64-slot EM Bayes learner + noisy `EIG` evaluation |
| `G4` | `22.0` | `small = 3.5389 GF`, **`expanded = 65.0851 GF`**, `large = 116.5492 GF` (`1.79×` savings) |
| `G5` | `37.5` | Fused `RoPESpanParserV5` + Sinkhorn `61×61` transport |
| `G6` | `19.1` | 96 counterfactual pairs × 3 seeds |
| **Total Run** | **`37.5 MB` peak** | **`1,003.45s`** (hard `55%` VRAM cap enforced) |

---

## 5. Three Real Scientific & Engineering Bugs Caught During Verification

1. **`param_mode` Isolation (`route_only` / `ops_only` / `all`):** In an earlier run, `_train_dag_stage` passed `lr=0.45` (needed for softmax routing logits) into `core.log_scale` and unconsolidated `core.ops[k]` during `S2–S4`. That blew up `ops[8]` and `log_scale` (causing `causal_p8 = 0.082` and `G4 expanded = 0.614`). Separating `param_mode` plus re-initializing `ops[k]` on `unlock_for_causal_revision` / `unlock_for_local_override` lifted `causal_p8`, `prop16`, `prop24`, `loc16`, and `G4 expanded` all to **`1.000`** simultaneously.
2. **Linear Probability Transport (`U^T P_s U`) vs Nonlinear Latent Superposition in Sinkhorn Alignment:** Once `log_scale` stopped blowing up to `24.0`, `core.log_scale.exp()` cleanly converged to `9.69`. Under `use_bridge=True`, routing consolidated `NODE_PRIMITIVE` skills through `self.ops[sid]((x_oh @ U.T) @ B)` pushed a near-zero uniform superposition of 61 orthonormal vectors through a nonlinear SiLU residual map at step 0, stalling Sinkhorn in a blurry saddle (`pol_4to20 = 0.0175`, `u_max = 0.257`). Switching bridged consolidated execution to live linear probability transport `x_eff @ eval_op_distribution(sid) @ U` ($U^\top P_s U$) snapped **both** polarity flip and random `61!` permutation zero-shot `4→20` from **`0.0175 / 0.0156` → `1.0000 / 1.0000`** on all 3 seeds.
3. **Algebraic Associativity Alias in `GF(61)` (`skill 29`):** On seed `701`, revising `skill 8` caused `collateral = 0.0345` (`1/29` unrelated skills), while seeds `727` and `751` had `0.0000`. Exhaustive factorization audit revealed that `STAGE4_SPECS[5] = (11, 1) = (6 ∘ 0) ∘ 1` is **mathematically identical by associativity** to `(6, 8) = 6 ∘ (0 ∘ 1)`, so seed `701` had discovered a *valid* algebraic factorization referencing `skill 8`. Disambiguating `STAGE4_SPECS[5]` to `(11, 3)` kept `32/32` unique skills with `{16, 24}` as the sole algebraic descendants of `skill 8`, bringing collateral to **`0.0000`** across **3/3 seeds**.

---

## 6. Honest Open-World Gaps (What `Optimus-2` Does *Not* Claim)

- **Closed finite algebraic world (`GF(61)`):** Despite removing `[61, 61]` discrete transition tables from the neural core, `Optimus-2` still operates over a closed finite symbol alphabet (`M=61`, `ACTIVE_MODULUS=13`, 4-slot register programs). It does **not** read open-ended natural language, execute arbitrary Python codebases, or constitute AGI/consciousness.
- **Noisy active teacher (`G3`):** Remains `HOLD_OR_REJECT` at `K=3` (`+13.62pp` vs `+15.0pp` gate). `NoisyActiveBayesLearner` also still uses a finite 64-slot EM hypothesis bank rather than open-ended program synthesis.
- **Bridge symmetry-breakers:** Zero-shot `61!` permutation recovery requires 4 known symmetry-breaking skills (`[0, 1, 6, 7]`, 2 affine + 2 quadratic) during interface adaptation.
- **Single-stage evaluation:** All proofs ran sequentially on a local RTX 4050 (`37.5 MB` peak VRAM); no multi-GPU Kaggle T4×2 or pretrained-LLM graft (`0.5B–1.5B` with `sys.settrace` execution feedback) has run yet.
