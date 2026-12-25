# ANRQ · BALAH — `Optimus-1` (`DIA-01` & `DIA-02`) Official Research Report

> **Official Model Name:** **`Optimus-1`** (`AnRqUnifiedMind`, alias `Optimus1`)
> **Branch:** `BALAH` (branched cleanly from `origin/Elendril` `1f771785`; `Elendril` untouched)
> **Protocol:** `ANRQ-DIA-01-BALAH-v1`
> **Hardware:** Local `NVIDIA GeForce RTX 4050 Laptop GPU` (`55%` VRAM cap enforced, peak **`30.4 MB`** VRAM, `404.05s` wall time)
> **Pytest Verification:** `24 passed in 18.19s` (`DIA + V10 + V11`) and `10 passed in 1.97s` / `1.85s` (`DIA` after consolidation & belief-revision regression tests)
> **Provenance Digest (`gauntlet_dia_sha256`):** `168b15a3ae49ff84e4d46fc940b3e89c0bbbe3a7904088bfd79eff01d654d6f7`
> **Raw Proof Archive:** [DIA01_STAGE05_AND_DIA02_PROOF.json](file:///C:/Users/ankit/.gemini/antigravity/scratch/Elendril-VX95/Experiment%20Result/BALAH/DIA01_STAGE05_AND_DIA02_PROOF.json)

---

## 1. Executive Summary — `4 / 5` `PROMOTE`, `1` Honest `HOLD_OR_REJECT`

| Family | Developmental Hypothesis | Gate Verdict | Key Verified Evidence (`3` Seeds: `701, 727, 751`) |
|---|---|---|---|
| **F1 — `DIA-Transfer`** | Compositional skill reuse + Sinkhorn alphabet bridge drives true learning acceleration, unseen-input zero-shot generalization, and zero forgetting over `GF(23)`. | **`PROMOTE`** | `DIA-0` reached `90%` full-domain in **`12.83` steps** (`batch=8`, ~`17` ex/skill) vs **`180.0` cap** (`from_scratch` & `extra_flops`), **`unseen_x (18..22) = 98.65%`** vs **`5.21%`**, **`retention = 100.00%`**, and **`3→15` zero-shot renamed transfer = `100.00%`** vs **`4.43%` flat**. |
| **F2 — `DIA-ActiveTeacher`** | Learned hypothesis library (`EM`, zero hardcoded formulas) + zero-oracle `EIG` active querying beats passive/random teaching after the teacher is removed. | **`PROMOTE`** | `K=2` strictly unqueried accuracy: `oracle = 92.00%`, **`LP = 91.62%`**, **`naive_ent = 91.43%`**, **`EIG = 90.77%`** (**`+30.35pp` vs random `60.42%`**, **`+62.79pp` vs passive `27.98%`**). |
| **F3 — `DIA-Growth`** | Function-preserving FFN widening (`22.8K → 92K → 386.8K`) preserves exact outputs, saves lifetime FLOPs, and unlocks accuracy on a capacity-bound 2-step `GF(23)` task. | **`HOLD_OR_REJECT`** *(honest scientific finding)* | Exact bit-for-bit preservation (**`max_preservation_diff = 0.00e+00`**) and **`2.95×` fewer lifetime FLOPs** (`90.59 GF` vs `267.36 GF`), **but** flat MLP plateaued at **`58.89% / 58.95% / 59.15%`** across `22.8K / expanded / 386.8K` — proving a **representational bottleneck**, not a width bottleneck. |
| **F4 — `DIA-Metacog`** | Normalized residual controller trained directly on utility regret (zero validity-proxy!) flips decisions across counterfactual pairs; targeted unlock revises a corrupted belief with zero collateral damage. | **`PROMOTE`** | **`paired_both_correct = 100.00%`** (`min = 100.00%`, **288/288 pairs**), **`utility_regret = 0.0000`** (vs always-ACT `0.1766`), ALL 3 types `1.000 / 1.000 / 1.000`; **`belief_revision = 100.00%`**, **`collateral_forgetting = 0.00%`**. |
| **F5 — `DIA-02 Unified Lifecycle`** | ONE **`Optimus-1`** (`AnRqUnifiedMind`) instance completes Stages `0 → 7`: birth, primitives, compositions, active querying, contradiction revision, random-alphabet transfer, polarity-flip recovery, and unseen-input transfer. | **`PROMOTE`** | `birth=6.03%` → `s1=100.0%` → `s123=100.0%` → `active_K2=89.63%` → `rev=100.0% (col=0.0%)` → **`ren_3→15=100.0%`** → **`polarity_flip=100.0%`** → **`s4_unseen_x=93.85%` (vs fresh `5.13%`)** → **`final_ret=100.0%`**. |

---

## 2. Cross-Branch Synthesis — How Prior Failures Built `BALAH`

| Prior Branch & Result | Verified Lesson Carried Into `BALAH` | Concrete Result in `DIA-01` / `DIA-02` |
|---|---|---|
| **Elendril `V10` (`1f771785`)** — 54 Kaggle fits | Factorized operators beat Transformers (`100%` vs `0%` on `T1`), `CSB-GSNP` protects continual ops (`98.6%` S20 / `90.0%` S50), **but** `T2/T5` raw bytes collapsed and `T3` `GF(11)` stuck at `8.3–15.6%`. | Replaced flat dense lookup with **consolidated compositional routing** (`M1 @ M2`) + learned **EM Bayesian hypothesis library** (`90.77%` `K=2` unqueried). |
| **Elendril `V11` (`RTX4050_V11_PROOF.json`)** | Shared-Symbol Bridge shattered `T2` (`100%`), `T5` (`93.8%` branch-pair), and `T3` (`96.9%` unseen), **but** exposed `renamed_acc = 6.25–12.5%` (symbol-binding wall). | Added **Sinkhorn doubly-stochastic `InterfaceBridge`** (`+95.57pp` vs flat; **`100.0%` zero-shot across 15 unseen skills** under random `23!` permutation using just 3 symmetry-breaking skills `[0, 1, 4]`). |
| **X9A `A13` Counterfactual Audit** | Auxiliary halt head learned *surface format validity*, collapsing from `83.3%` seen to `37.5–40.6%` on counterfactual pairs. | Replaced format-validity proxy with **direct expected utility-regret loss** over observable features only → **`100.0%` paired (`0.0000` regret)** across 288/288 held-out pairs. |
| **Hexcore `Xavier-13` (`report.json`)** | Strategy selection worked on nominal MSE, **but** collapsed under `adversarial_polarity_flip` (`5 / 448 = 1.1%`). | Added **Stage 6 adversarial polarity-flip test (`x → -x mod 23`)** → Sinkhorn `InterfaceBridge` recovered **`100.0%` across 15 unseen skills** (3/3 seeds) with frozen core. |
| **Hitchhiker `Avendi Y8B / Y11`** | Function-preserving expansion is feasible (`25K → 19M`); `Y11` feedback induction still unverified on held-out splits. | Implemented exact zero-output-column `ExpandableSwiGLUBlock` (`max_preservation_diff = 0.00e+00`, `2.95×` FLOP savings) and honestly caught that width alone doesn't fix 2-step flat-MLP representation limits. |

---

## 3. Critical Engineering Bugs Caught & Fixed During `BALAH` Execution

1. **Intra-stage consolidation corruption (`CompositionalSkillCore.consolidate_skills`):**
   - *Symptom:* `S1` scored `1.000` on all 6 skills before `consolidate_skills(STAGE1_IDS)`, then immediately dropped to `skill 0=1.000, skill 1=0.000, skill 2=0.000, skill 3=0.435, skill 4=0.957, skill 5=1.000`.
   - *Root cause:* Flipping `consolidated_mask[k] = True` inside the loop changed `prior_mask.any()` mid-stage, replacing sibling skills with `0.82 * (skill_0 @ skill_0) + 0.18 * skill_k`.
   - *Fix:* Two-phase atomic snapshot (snapshot all pending tables before mutating any mask bit) + regression test `test_consolidate_skills_atomic_snapshot_no_intra_stage_corruption` in [test_dia_01.py](file:///C:/Users/ankit/.gemini/antigravity/scratch/Elendril-VX95/tests/test_dia_01.py).
2. **Symmetry saddle in Sinkhorn `InterfaceBridge` (`2` affine skills vs `3` with non-linear symmetry-breaker):**
   - Over `GF(23)` (`23! = 2.58 × 10²²` permutations), adapting only on two affine skills `[0, 1]` stalled at `6.75%` zero-shot. Adding ONE quadratic symmetry-breaking skill (`[0, 1, 4]`) + `0.05 * entropy` Sinkhorn sharpening jumped zero-shot accuracy across the other **15 completely unseen skills** from **`6.75%` → `100.00%` (`loss = 0.0001`)**.
   - *(Note on JSON naming: legacy field names `stage5_renamed_2to16_zeroshot_acc` / `ren_2to16` in the JSON proof hold the `3→15` zero-shot result from `[0, 1, 4]`.)*
3. **Stale saturated logits during targeted belief revision (`unlock_skill_for_revision`):**
   - *Symptom:* In `F5`, skill `8` stayed at `0.396–0.761` after unlocking because its corrupted `(v+7)%23` residual logits remained strongly saturated.
   - *Fix:* Reset ONLY the invalidated skill's own `skill_logits[k]`, `comp_left_logits[k]`, `comp_right_logits[k]`, and `comp_gate_logit[k]` — zero collateral touch on any other skill. `F5` revision immediately jumped to **`1.000 / 1.000 / 1.000` (`collateral = 0.000`)**.
4. **`ACT_vs_COMPUTE` utility bound in `world_dia.py` (Stage 0):**
   - Constrained `q_cost` to `[max(0.55, p_pq - p_fast + 0.08), 0.98]` so `QUERY_TEACHER` can never accidentally outscore `ACT_FAST` in `ACT_vs_COMPUTE` pairs.

---

## 4. Complete 10-Metric (`A–J`) GAUNTLET-DIA Scorecard — Stage 0 → Stage 0.5

| Metric | Stage 0 (`8235d45`, `GF(13)`) | Stage 0.5 (`GF(23)` + `DIA-02`) | Key Comparison / Control |
|---|---:|---:|---|
| **A. Acquisition Efficiency** (`S4` steps to `90%`) | `8.0` vs `9.33` / `4.0` | **`12.83` vs `180.0` / `180.0`** | **`14.0×` fewer steps** than cap (Note: controls trained only on `0..17` cap at `~79%` full-domain!) |
| **B. Knowledge Retention** (`S1..S3`) | `99.94%` | **`100.00%`** | `flat_continual = 16.93%` (`plain_table = 100.0%` due to disjoint slots) |
| **C. Transfer Efficiency Ratio & Unseen-`x`** | `0.857` / `2.000` | **`0.0713` / `0.0713`** · **`unseen_x = 98.65%`** | `from_scratch unseen_x = 5.21%` (**`+93.44pp` zero-shot!**) |
| **D. Compositional & Bridge Dev** (`S4` / Renamed) | `97.95%` / `98.46%` | **`98.23%` / `100.00%`** (`3→15` zero-shot) | `flat_renamed = 4.43%`, `episodic_only = 21.98%` |
| **E. Learning Acceleration Order Gap** | `8.0` / `8.0` | `canonical = 13.00` · `reversed = 12.67` | Consistent across both orders (`S1..S3` all available pre-`S4`) |
| **F. Autonomous Learning** (`K=2` unqueried) | `EIG 90.6%` / `pas 81.7%` | **`EIG 90.77%` / `LP 91.62%` / `ent 91.43%`** | **`rnd = 60.42%`**, **`pas = 27.98%`**, `oracle = 92.00%` |
| **G. Correction & Belief Revision** | `100.0%` / `0.0%` col | **`100.00%` / `0.00%` col** | Targeted single-skill unlock in both `F4` & `F5` |
| **H. Resource Efficiency** (lifetime GFLOPs) | `9.9 / 58.1 / 169.5 GF` | `15.74 / 90.59 / 267.36 GF` | Expanded uses **`2.95×` fewer FLOPs** than fixed large |
| **I. Structural Development** (preservation / acc) | `3.81e-6` / `99.4%` | **`0.00e+00`** / `58.95%` (`58.89%` vs `59.15%`) | Honest `HOLD_OR_REJECT`: flat MLP capacity isn't the bottleneck |
| **J. Developmental Stability** (min ret / metacog) | `99.6%` / `33.3%` (`0.0433`) | **`100.00%` / `100.00%` (`0.0000`)** | Zero forgetting & exact optimal decision across `3/3` seeds |

---

## 5. `F5` — `DIA-02` Unified 7-Stage Lifecycle (`Optimus-1` / `AnRqUnifiedMind`, Per-Seed Table)

| Seed | Stage 0 Birth | Stage 1 `S1` | Stage 2 `S1..S3` | Stage 3 Active `K=2` | Stage 4 Rev (Col) | Stage 5 `3→15` Perm | Stage 6 Polarity Flip | Stage 7 `S4` Steps (vs Fresh*) | Stage 7 Unseen-`x` (vs Fresh) | Stage 7 Ret `S1..S3` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `701` | `8.08%` | **`100.0%`** | **`100.0%`** | `87.93%` | **`100.0%` (`0.0%`)** | **`100.0%`** | **`100.0%`** | **`15`** (`25`) | **`93.85%`** (`5.00%`) | **`100.0%`** |
| `727` | `8.08%` | **`100.0%`** | **`100.0%`** | `88.92%` | **`100.0%` (`0.0%`)** | **`100.0%`** | **`100.0%`** | **`12`** (`32`) | **`97.31%`** (`3.85%`) | **`100.0%`** |
| `751` | `1.92%` | **`100.0%`** | **`100.0%`** | `92.05%` | **`100.0%` (`0.0%`)** | **`100.0%`** | **`100.0%`** | **`9`** (`42`) | **`90.38%`** (`6.54%`) | **`100.0%`** |
| **Mean** | **`6.03%`** | **`100.0%`** | **`100.0%`** | **`89.63%`** | **`100.0%` (`0.0%`)** | **`100.0%`** | **`100.0%`** | **`12.0`** (`33.0`, **`2.75×`**) | **`93.85%`** (`5.13%`, **`+88.72pp`**) | **`100.0%`** |

*\*Important method note:* In `F5` (`dia_unified._train_core`), the stopping criterion evaluated `allowed_xs = TRAIN_XS` (`0..17`), which is why `fresh` could stop at `25–42` steps while still scoring only `3.85–6.54%` on unseen `x ∈ {18..22}`. Even on `TRAIN_XS` alone, `AnRqUnifiedMind` was **`2.75×` faster** while achieving **`+88.72pp`** zero-shot generalization on unseen inputs!

---

## 6. Honest Remaining Scientific Walls (What This Does *NOT* Prove Yet)

1. **Discrete `GF(23)` ontology ≠ open-vocabulary real world:** All verified mechanisms still operate over finite discrete tables (`M=13..23`, `S=4`). They do **not** read natural language, write real software, or constitute AGI/consciousness.
2. **Closed-world active library:** `ActiveBayesLearner` learns its 64-rule library from unlabeled episodes via EM, then runs exact Bayesian `EIG` over those learned slots. True **open-ended program synthesis** (inventing brand-new compositions *beyond* a pre-discovered finite hypothesis bank) remains open.
3. **Training-only symmetry-breaker requirement for `InterfaceBridge`:** Zero-shot `23!` permutation recovery needed `[0, 1, 4]` (at least one non-linear skill) to break algebraic symmetry. Arbitrary noisy real-world interfaces require robust multi-modal perceptual encoders + RL/execution feedback.
4. **Why `F3_growth` honestly held:** Widening a flat residual SwiGLU MLP `16×` (`22.8K → 386.8K`) only moved 2-step `GF(23)` multi-register accuracy from `58.89%` to `59.15%` (`+0.26pp`). **Scaling raw width does not replace compositional inductive bias.**

---

## 7. Next Milestone: Kaggle 2×T4 `DIA-01` Stage 1 Confirmation (`5–6h`, Optional)

Now that **`4 / 5` mechanisms passed strict local RTX 4050 gates**, the next high-leverage step is a single resumable **Kaggle 2×T4 `DIA-01` Stage 1 campaign** (Palantiri custody + GAUNTLET-DIA cold rescore, NO premature claims):
1. **Scale `CompositionalSkillCore` + `InterfaceBridge` from `GF(23)` to continuous latent operators** (replacing `O(M²)` tables with low-rank / bilinear latent ops over `M=64..256` and raw text/code tokens via Briareus V5's `RoPESpanParserV5` + Shared-Symbol Bridge).
2. **Multi-seed (`5` seeds), deeper skill hierarchy (`S1 → S2 → S3 → S4 → S5` with `50+` skills, noisy teacher labels, and `10%` false-label belief-revision stress).**
3. **Replace `F3` flat MLP with an expandable *compositional* operator module** so developmental growth actually unlocks accuracy past a true capacity ceiling.
4. **Graft `DIA` mechanisms onto a small open-weight code/language backbone (`0.5B–1.5B`)** using verifiable Python execution traces (`sys.settrace`) to move beyond synthetic worlds into real software tasks.
