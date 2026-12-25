# BALAH · Mechanism Registry & Cross-Branch Developmental Audit

This document preserves the verified evidence ledger across **Elendril (V10/V11 & X9A)**, **Hexcore (Xavier-13)**, **Hitchhiker (Avendi Y8B/Y11)**, and **BALAH (DIA-01/DIA-02)** — distinguishing genuine demonstrated properties from negative results and open gaps.

---

## 1. Cross-Branch Verified Mechanism Registry

| Mechanism & Source | Hypothesis | Verified Evidence | Proven Failure / Limit | Role in `BALAH` |
|---|---|---|---|---|
| **Factorized Operator Bank** (`briareus_v4.py`, `briareus_v5.py`) | Separate discrete register state from factorized operators to avoid copy collapse. | V10 S50 sealed `T1 = 100%/100%` (`3/3` seeds) vs 50M Transformer `15.4%/0.0%`; `disable_local = -64.1pp`. | Hardcoded `M=16`, `S≤8` dense table (`O(M²)`). | Core cognition primitive; generalized to `GF(23)` compositional routing in `DIA`. |
| **RoPE Span Parser + Shared-Symbol Bridge** (`briareus_v5.py`) | Padding-invariant cursor + raw symbol heads mapped into shared `prog_op_emb`/`prog_const_emb`. | RTX 4050 (`2.1M`): `T2 L4/L8 = 100%/100%`, `T5 branch_paired = 90.6–93.8%`, `L8 = 98.4%`, `cursor_abl = -54.7pp`. | Needs training-only parse targets; drifts past 2× train length (`L16=39–44%`, `L32=11–23%`). | Perception-to-execution bridge for `DIA-03` raw-text integration. |
| **Learned Bayesian Hypothesis Bank + EM** (`briareus_v5.py`, `dia_model.py`) | Differentiable `[H, M, M]` bank + deduplicated likelihood gives fast inference + exact abstention. | V11 `T3 = 96.9%` (`ab=1/1/0/1`, unpaired `9.4%`). `DIA F2 K=2`: `EIG = 90.77%`, `LP = 91.62%` vs random `60.42%`, passive `27.98%`. | Flat library of concrete rules; V11 `renamed_acc = 6.25–12.5%`. | Active curiosity (`EIG`/`LP`) + uncertainty estimation. |
| **Sinkhorn `InterfaceBridge`** (`dia_model.py`) | Doubly-stochastic alphabet alignment decouples symbol labels from frozen internal skills. | `DIA F1/F5`: **`100.00%` zero-shot across 15 unseen skills** under random `23!` permutation (`flat = 4.43%`) + **`100.00%` polarity-flip recovery**. | Needs ≥1 non-linear skill (`[0, 1, 4]`) to break affine symmetry over `GF(23)`. | Fixes both V11 `renamed_acc` and Xavier-13 polarity-flip (`5/448`). |
| **Atomic Consolidation + Compositional Routing** (`dia_model.py`) | Frozen consolidated tables become differentiable `M1 @ M2` building blocks for future skills. | `DIA F1`: `12.83` steps vs `180.0` cap, **`unseen_x = 98.65%` vs `5.21%`**, `ret = 100.0%`. `F4/F5`: **`rev = 100.0%`, `col = 0.0%`**. | Discrete `O(M²)` matrix representation; needs continuous latent lift in `DIA-03`. | Cumulative transfer + zero-collateral revision. |
| **Subspace Protection (`CSB-GSNP v3`)** (`briareus_v5.py`) | SVD null-space projection protects consolidated multi-task subspaces. | V10 S20/S50 `T4`: `98.6%` S20 / `90.0%` S50 sealed `mABu` (`3W-0L` vs plain replay); V11 Unified `71.5%`. | Needs replay synergy (`42.6%` without replay); does not accelerate new skills alone. | Retention hook for continuous non-tabular backbones. |
| **VOI Halt Head (`X9A A13`)** | Auxiliary halting/retry controller manages compute vs query. | **Negative result:** `83.3%` seen collapsed to `37.5–40.6%` counterfactual; learned *surface format validity*, not utility. | Invalid proxy loss fails decision flips. | Replaced by direct utility-regret `MetacogControllerDIA` (**`100.0%`, `regret=0.0000`**). |
| **Modular Strategy Selection (`Xavier-13`)** | Separate world/sensor/executive modules with validation-based selection. | Local `20M`: MSE `0.0013` vs neural `0.0034` (`w=4`), `gate 7/7 PASS`. | `choice` failed `8/14`; **`adversarial_polarity_flip = 5 / 448` (`1.1%`)**. | Motivated Stage 6 polarity-flip test in **`Optimus-1`** (**`100.0%`**). |
| **Function-Preserving Growth (`Avendi Y8B` / `ExpandableDIACore`)** | Zero-output-column widening preserves learned function while adding capacity. | `Avendi Y8B` preserved `25K → 19M`. `DIA F3`: **`max_diff = 0.00e+00`**, **`2.95×` fewer FLOPs**. | `Y11` feedback induction still partial/unverified; `DIA F3` flat MLP stuck at `58.9–59.2%`. | Growth hook ready; needs *compositional* expandable core in `DIA-03`. |

---

## 2. Ten-Question Developmental Audit Summary

1. **Permanently encoded priors:** finite discrete ontology (`M=13..23`, `S=4..8`), bilinear transition structure, 6-field span pointers (V11), `H=64/512` bank slots, and Sinkhorn normalization.
2. **Genuinely acquirable post-init:** sequential skills (`A→B→C`, `S1..S4`), unseen compositions, `K=2` Bayesian rule inference, alphabet alignments (`23!` permutations & polarity flips), and targeted belief revisions.
3. **Continuous learning mechanisms:** atomic skill consolidation + differentiable composition (`DIA`), usage-balanced EM slot allocation (`V11`/`DIA`), and `CSB-GSNP v3` + primitive replay (`V11`).
4. **Protection mechanisms:** frozen consolidated buffers + targeted single-skill unlock (`DIA`), SVD null-space projection (`V11`), disjoint hypothesis ownership.
5. **Transfer bridges:** V11 Shared-Symbol Bridge (raw bytes ↔ structured ops) and DIA `M1 @ M2` compositional routing + Sinkhorn `InterfaceBridge` (**proven `14.0×` step reduction vs cap and `+93.44pp` unseen-`x` transfer in `F1`!**).
6. **What blocks full generality:** discrete `O(M²)` table ontology, finite closed-world hypothesis banks, training-only parse targets on raw text, soft cursor drift past 2× horizon, and no real language/code backbone.
7. **Dead/restrictive components identified:** V11 `demo_attn`/`demo_ptr_attn` (~500K params unused by `LearnedHypothesisBayesSynthesizer`), V10/V11 `evidence_copy_proj` (`0.0pp` delta at 2M/S20), and flat MLP widening (`F3`: `+0.26pp` for `16×` width).
8. **Critical cross-branch rescues:** `DIA` resolved V11's `renamed_acc = 6–12%` (`→ 100.0%`), `X9A A13`'s counterfactual failure (`→ 100.0%`, `0.0000` regret), and `Xavier-13`'s polarity-flip collapse (`→ 100.0%`).
9. **Core architectural principle:** Decouple *interface*, *consolidated compositional operators*, *Bayesian uncertainty*, and *utility-grounded metacognition* instead of throwing width at a flat MLP.
10. **Smallest viable developmental proof:** **`Optimus-1`** (`AnRqUnifiedMind`, `DIA-02`, peak **`30.4 MB` VRAM**, `404.05s` on RTX 4050) — **`4 / 5` `PROMOTE`**, `1` honest `HOLD_OR_REJECT`.

---

## 3. Four Critical Engineering Bugs Caught & Fixed on `BALAH`

1. **Intra-stage consolidation corruption (`CompositionalSkillCore.consolidate_skills`):** flipping `consolidated_mask[k] = True` inside the loop altered `prior_mask` for sibling skills mid-stage (`skill 0=1.000`, `skill 1=0.000`, `skill 2=0.000`). Fixed with a two-phase atomic snapshot + regression test in [test_dia_01.py](../../tests/test_dia_01.py).
2. **Sinkhorn affine symmetry saddle (`InterfaceBridge`):** 2 affine skills `[0, 1]` stalled at `6.75%` zero-shot over `23!` permutations; adding 1 non-linear symmetry-breaker (`[0, 1, 4]`) + `0.05 * entropy` sharpening jumped 15-unseen-skill zero-shot accuracy to **`100.00%`**.
3. **Stale saturated logits in `unlock_skill_for_revision()`:** cleared only the invalidated skill's own `skill_logits`, `comp_left_logits`, `comp_right_logits`, and `comp_gate_logit` → `F5` revision jumped from `0.396–0.761` to **`1.000 / 1.000 / 1.000` (`0.0%` collateral)**.
4. **`ACT_vs_COMPUTE` utility bound (`world_dia.py`):** constrained `q_cost` to `[max(0.55, p_pq - p_fast + 0.08), 0.98]` so `QUERY_TEACHER` never inadvertently dominates `ACT_FAST`.
