# HEXCORE Gen C-V7 — Solving Three Core Open Problems (`Q-P1.2`, `Q-P2.1`, `Q-P2.2`)

**Date:** `2026-12-08`  
**Branch:** `anra-hexcore` (Registry synced to `neon/hexcore-grand-discovery` at `v2.3`)  
**Epistemic Discipline:** Every result below explicitly separates **[PROVEN-MATH]** (exact $\mathbb{Q}$ / exhaustive group proofs), **[EMPIRICAL-SPECIALIZED]** (controlled 5-seed neural/GD bridge experiments), and **[UNRESOLVED]** (full-scale GPU replication & non-bijective / unbounded-novelty limits).

---

## Executive Summary

Gen C-V7 directly targets three of the highest-impact open problems on the AN-RA prioritized research queue (`RESEARCH_KNOWLEDGE_REGISTRY v2.2`):

| Queue ID | Open Scientific Problem | Proven Theorem & Counterexample | Reusable Donor | Controlled 5-Seed Bridge Result |
|---|---|---|---|---|
| **`Q-P1.2`** | Hitchhiker Y8B `0/384` `erase_relevant` & `221/384` `conflict_last_write` memory walls | **Theorem 48** (`PDTAM` Projective Delta-Tombstone Scan) & **`CE-51`** | **`D18`** (`ProjectiveDeltaTombstoneMemory` & `RecencySinkSoftmaxMemory`) | Y8B baseline `0.4859` conflict / `0.000` erase & multihop -> **`1.0000`** (`PDTAM` ortho & `Recency-Sink`) and **`0.9969`** (`1.0000` conflict/erase/multihop) on non-orthogonal dense keys (`coh=0.2589`) |
| **`Q-P2.1`** | Unsupervised latent operator discovery (`N08`) with **zero** intermediate state labels | **Theorem 49 / 49b** (Coprime-Depth Identifiability & **Convex Bézout-Transpose Factorization** $T = \hat{P}_3 \hat{P}_2^\top$) & **`CE-52`** | `bezout_transpose_factorize` & `detect_semigroup_absorption_risk` | Non-coprime `L=3,6`: `0.2267–0.2467`; raw BPTT `L=2,3`: `0.7533–0.7800`; Birkhoff BPTT `L=2,3`: `0.8933` (`L=16,32`); **Bézout-Transpose `CD-N08`: `1.0000` across `L=1,2,3,5,16,32` with ZERO step labels**; `CE-52` non-invertible boundary verified (`0.6667` vs `1.0000`) |
| **`Q-P2.2`** | Sub-linear high-plasticity deep continual learning beyond ambient width (`T = 20 >> d/r = 4`) | **Theorem 50** (Layerwise Shared-Basis Consolidating GSNP `N09-v6`) & **`CE-53`** | **`D19`** (`LayerwiseCSBGSNPAdapter`) | `T=20` tasks in 2-layer `d=16` trunk: **`0.8446` avg20**, **`0.0000` forgetting**, **`0.0000` Layer-1 drift**, `2,080` params (`4.9×` smaller than full per-task `10,240`) vs `static_gsnp4` (`0.1904`), `replay` (`0.4632`), `unfrozen_shared_lora` (`0.6776`, `CE-53`), `head_only_dsr` (`0.7550` at `5,376` params, `0.4312` drift) |

---

## 1. `Q-P1.2` — Non-Monotonic Dynamic Memory (`Theorem 48`, `CE-51`, Donor `D18`)

### Root-Cause Diagnosis of Hitchhiker Y8B (`f101d7f4`, `FROZEN_MEMORY.json`)
Auditing Hitchhiker's `Avendi-V8-Y8B` results revealed two sharp structural obstructions (`CE-51`):
1. **`CE-51a` (Permutation-Invariant & Closed-World Softmax Obstruction):** Position-free content-only attention gives identical scores to duplicate key entries $(k, v_{\text{old}})$ and $(k, v_{\text{new}})$, locking softmax to an exact `50/50` tie (`tie_gap = 0` in $\mathbb{Q}$, reproducing Y8B's `221/384 = 57.6%` seed-noise coin flip). Because $\sum_j \alpha_j = 1$ over entity slots with no null/bottom element $\bot$, erasing a queried key forces hallucination of an unrelated entity (`0/384`).
2. **`CE-51b` (Additive Linear-Attention Erasure Impossibility):** Standard Hebbian fast-weight state $M_t = M_{t-1} + v_t k_t^\top$ lacks a subtractive key projection; any state-independent erase update $v_{\text{erase}} k^\top$ leaves $(v_1 + v_{\text{erase}}) - (v_2 + v_{\text{erase}}) = v_1 - v_2 \neq 0$ (`ghost_diff_sq = 2` in $\mathbb{Q}$).

### Exact Solution — Projective Delta-Tombstone Associative Scan (`PDTAM`, Theorem 48)
For unit key $\hat{k}_t$, write gate $\beta_t \in [0, 1]$, and tombstone flag $\tau_t \in \{0, 1\}$:
$$A_t = I - \beta_t \hat{k}_t \hat{k}_t^\top, \qquad B_t = \beta_t (1 - \tau_t) v_t \hat{k}_t^\top, \qquad M_t = M_{t-1} A_t + B_t, \qquad c_t = c_{t-1} A_t + \beta_t (1 - \tau_t) \hat{k}_t^\top.$$
- **Exact Spectral Contraction & $O(\log_2 T)$ Parallel Scan:** $A_t$ is an orthogonal projection ($A_t^2 = A_t$, $\|A_t\|_2 \le 1$, zero `CE-9` Jordan blowup), and $(A_1, B_1, c_1) \circ (A_2, B_2, c_2) = (A_1 A_2, B_1 A_2 + B_2, c_1 A_2 + c_2)$ reduces identically in $O(\log_2 T)$ tree depth (`max_abs_diff = 0.0`).
- **Multi-Hop Erasure Propagation:** Before each hop $q \mapsto M q$, checking the presence indicator $c^\top q \ge 1/2$ immediately halts on erased intermediate nodes (`A -> B`, `B -> C`, `ERASE B` $\implies$ 2-hop query `A` returns `ABSENT` instead of hallucinating `C`).
- **Non-Orthogonal Coherence Bound:** Erasing $k_2$ with $|k_1^\top k_2| = \epsilon$ perturbs an unrelated key $k_1$ by exact residual squared norm $\epsilon^4 \|v_1\|_2^2$ (`81/625` for $\epsilon = 3/5$).
- **KV-Bank Drop-In (`RecencySinkSoftmaxMemory`, `D18b`):** Adding monotone recency bias $\gamma \cdot \text{pos}/T$ plus an explicit null/absent sink logit $s_\bot$ fixes Hitchhiker KV readers directly.

### Controlled 5-Seed Evidence (`exp_v7_1_nonmonotonic_memory_pdtam.json`, `S in {4, 8, 16, 32}`)
| Architecture | `retain` | `overwrite` | `erase_irr` | `conflict_last_write` | `erase_rel` | `multihop_erasure` | `overall` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `y8b_content_softmax` | `1.0000` | `1.0000` | `1.0000` | `0.4859` | `0.0000` | `0.0000` | `0.5810` |
| `additive_linear_attn` (`CE-51b`) | `1.0000` | `1.0000` | `1.0000` | `0.5359` | `0.0000` | `0.0000` | `0.5893` |
| **`recency_sink_softmax` (`D18b`)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| **`pdtam_ortho` (`D18`)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| **`pdtam_dense_learned` (`d=48, V=32, coh=0.259`)** | `0.9938` | `0.9938` | `0.9938` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.9969`** |

---

## 2. `Q-P2.1` — Unsupervised Latent Process Discovery (`Theorem 49 / 49b`, `CE-52`)

### Exact Algebraic Theory
`N08-v5` (`LatentInternalizedCDCE`) still required training-time coprime step labels (`t=1`). Theorem 49 establishes exact necessary and sufficient conditions for **zero-intermediate-label** operator recovery:
1. **Theorem 49 (Coprime-Depth Group Identifiability):** Observing ONLY final-state outputs at coprime depths $\gcd(L_1, L_2) = 1$ (e.g., $L=2, 3$) uniquely identifies any bijective/permutation operator $T$ ($0/24$ collisions across all $S_4$ and $6/6$ distinct classes in $\mathbb{Z}_6$, vs $12$ collisions in $S_4$ and only $2/6$ classes in $\mathbb{Z}_6$ under non-coprime $L=3, 6$).
2. **Theorem 49b (Convex Bézout-Transpose Factorization):** Direct BPTT on $T^2, T^3$ still faces a degree-6 non-convex polynomial landscape (~11% saddle rate even with Birkhoff regularization). Instead, fitting **convex** terminal-only maps $\hat{P}_2 \approx T^2$ and $\hat{P}_3 \approx T^3$ and computing the closed-form product
   $$\hat{T} = \operatorname{norm\_cols}(\hat{P}_3 \hat{P}_2^\top) = T^3 (T^2)^\top = T^3 T^{-2} = T$$
   recovers $T$ **with zero intermediate labels and zero non-convex BPTT saddles** (verified identically in $\mathbb{Q}$ across all 24 permutations in $S_4$).
3. **`CE-52` (Sharp Non-Invertible Semigroup Absorption Boundary):** For non-invertible semigroups with absorbing states, observing $T^L$ for **every** $L \ge 2$ fails to identify $T$ (exact 3-state witness $T_1: 0\to 1\to 2\to 2$ vs $T_2: 0\to 2, 1\to 2, 2\to 2$ satisfies $T_1^L = T_2^L$ for all $L \ge 2$, differing only at $L=1$).

### Controlled 5-Seed Evidence (`exp_v7_2_unsupervised_coprime_depth.json`, Zero Intermediate Labels)
| Method (`Z_6` non-identity ops, 5 seeds) | `L1` | `L2` | `L3` | `L5` | `L16` | `L32` |
|---|---:|---:|---:|---:|---:|---:|
| `noncoprime_terminal_L3_L6` (`CE-32`) | `0.2267` | `0.1800` | `0.9200` | `0.2267` | `0.2467` | `0.2267` |
| `unshared_coprime_L2_L3` | `0.0000` | `1.0000` | `1.0000` | `0.0000` | `0.2000` | `0.2000` |
| `shared_coprime_L2_L3_raw` (BPTT) | `0.6600` | `0.7800` | `0.8133` | `0.7400` | `0.7800` | `0.7533` |
| `shared_coprime_L2_L3_birkhoff_cd_n08` | `0.7800` | `0.8333` | `0.9467` | `0.8400` | `0.8933` | `0.8933` |
| **`bezout_transpose_cd_n08` (Thm 49b)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| *`CE-52` absorbing semigroup `L={2,3,5}` (no `L=1`)* | *`0.6667`* | *`1.0000`* | *`1.0000`* | — | *`1.0000`* | — |
| *`CE-52` absorbing semigroup with `L=1` anchor* | *`1.0000`* | *`1.0000`* | *`1.0000`* | — | *`1.0000`* | — |

---

## 3. `Q-P2.2` — Sub-Linear High-Plasticity Multi-Layer Continual Learning (`Theorem 50`, `CE-53`, Donor `D19`)

### Architecture & Exact Guarantees (`LayerwiseCSBGSNPAdapter`, `N09-v6`)
Unifying Gen C-V5's all-layer trunk protection (`N09-v5`) with Gen C-V6's shared-basis consolidation (`CSB-CL`), each layer maintains:
- A **frozen consolidated shared basis** of rank-1 semantic atoms $\{u_j v_j^\top\}_{j=1}^k$,
- Per-task lightweight coefficients $c_t \in \mathbb{R}^k$ ($O(k)$ scalars per task!),
- Novelty-triggered extraction of new frozen atoms *only* when unexplained residual energy exceeds $\tau_{\text{novel}}$, followed by **end-to-end nonlinear coefficient polishing** on the frozen basis.
- **Theorem 50:** Exact `0.0` layerwise trunk drift on all prior tasks + sub-linear $O(L k d + T L k)$ scaling beyond static ambient capacity $T_{\max} = d/r$.
- **`CE-53`:** Updating a shared basis continuously without freezing (naive shared LoRA) leaks exact $O(\|\Delta U\|_2^2)$ drift into Layer 1 (`5/4`) and amplifies multiplicatively through Layer 2 (`5`, `4×` amplification at gain `2`).

### Controlled 5-Seed Evidence (`exp_v7_3_layerwise_csb_gsnp_deep_continual.json`, `T = 20` Tasks in 2-Layer `d = 16` Trunk)
| Method | `early4` | `mid8` | `late8` | `avg20` | `avgForget` | `layer1Drift` | `fwd5step` | `adapterParams` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_ft` | `0.2429` | `0.1506` | `0.2851` | `0.2229` | `0.7325` | `0.3943` | `0.6499` | `512` |
| `static_layerwise_gsnp4` (`CE-47`) | `0.4241` | `0.1380` | `0.1260` | `0.1904` | `0.0588` | `0.3409` | `0.1260` | `512` |
| `equal_param_replay` | `0.4966` | `0.4255` | `0.4841` | `0.4632` | `0.4014` | `0.2630` | `0.6997` | `1,792` |
| `unfrozen_shared_lora` (`CE-53`) | `0.6673` | `0.6286` | `0.7319` | `0.6776` | `0.2953` | `0.2352` | `0.7475` | `1,792` |
| `head_only_dsr` (`CE-39`) | `0.6494` | `0.7199` | `0.8429` | `0.7550` | `0.2197` | `0.4312` | `0.7660` | `5,376` |
| **`layerwise_csb_gsnp_n09v6` (`D19`)** | **`0.8952`** | **`0.9102`** | **`0.7537`** | **`0.8446`** | **`0.0000`** | **`0.0000`** | `0.6265` | **`2,080`** |

*(Full per-task 2-layer adapter baseline requires `10,240` parameters; `D19` achieves `4.92×` compression and exact `0.0000` forgetting/drift.)*

---

## 4. Honest Epistemic Boundaries & Remaining Open Limits `[UNRESOLVED]`
1. **Neural GPU Replication Pending:** All Gen C-V7 empirical tables are controlled 5-seed local neural/GD bridges; GPU replication on Hitchhiker Y8B (`AvendiY6`), Elendril S20/S50, and full Transformer stacks remains pending.
2. **Continuous / Non-Bijective Unsupervised Operator Discovery:** Theorem 49b (`P3 @ P2^T`) requires invertible/orthogonal dynamics; non-invertible semigroups remain strictly bounded by `CE-52` unless `L=1` or partial step probes are available.
3. **Unbounded Orthogonal Novelty in Continual Learning:** When a stream introduces strictly orthogonal novel atoms exceeding `max_atoms` (visible in `late8 = 0.7537` vs `mid8 = 0.9102` after the Task-12 shift), capacity still saturates unless `max_atoms` expands dynamically (`SFPE` / Eckart-Young law).
