# HEXCORE Cycle 4 Research Priorities (C4-01..C4-08) & P0 Memoryless Dormant-Skill Retention Report

**Date:** 2026-11-30  
**Target Branch:** `anra-hexcore` (`dhurv0045com-spec/An-Ra-the-new-AGI`)  
**Production Safety Invariant:** `V2_MODEL.use_hexcore = False` preserved untouched; all production upgrades are strictly opt-in and backward-compatible.

---

## Executive Summary

This research program resolves all eight Cycle 4 priorities (**C4-01 through C4-08**) and the user's top priority (**P0: Preventing Catastrophic Forgetting When the Model Does NOT Use Replay Buffers, Episodic/Information Memory, or Task IDs at Inference**). Every theoretical claim is backed by exact rational ($\mathbb{Q}$) machine-checked proofs (`proof_c4_and_retention.py`), 5-seed empirical experiments with preserved checkpoints/logs/predictions (`C4-07`), transparent reporting of counterexamples (`CE-25`, `CE-26`) and non-ideal seeds, and opt-in production donor upgrades in `anra_brain.py`, `anra/core/hexcore_state.py`, and `training/hexcore_muon.py`.

| Priority | Problem Solved | Key Quantitative Result (All 5 Seeds) | Production Artifact |
| :--- | :--- | :--- | :--- |
| **P0 (Top)** | **Memoryless / Replay-Free Dormant-Skill Retention** (500 dormant steps, 0 replay, 0 task IDs) | `Memoryless_DSR_Full`: **0.0000 dormant forgetting** (**1.0000** across all 6 tasks, 5/5 seeds) vs `Naive_AdamW` (**0.3000** forgetting) & `Fixed_Nullspace_With_WD` (**0.148739 MSE** silent WD decay) | `anra/core/hexcore_state.py::MemorylessDSRLayer`, `training/hexcore_muon.py::HexCoreMuon(activity_gated_wd=True)` |
| **C4-01** | **Causal Pathway Intervention** (disable Attention / HexCore independently) | Exact double dissociation on `mst_adaptive_router`: disabling Attention crashes Retrieval **`1.0000 → 0.2406`** while L10 holds **`0.8900`**; disabling HexCore crashes L10 **`0.9150 → 0.2525`** while Retrieval holds **`1.0000`** | `anra_brain.py::CausalTransformerV2(..., disable_attention, disable_hexcore)`, `ARCTStateBlock(disable_state_transport)` |
| **C4-02** | **Mandatory State Transport (MST)** | MST beats bypassed `residual_hexcore` on unseen L10 by **+51.5 pts** (**`0.9150`** [4/5 seeds = 1.0000, seed 2 = 0.5750] vs **`0.4000`**); disabling Attention on `residual_hexcore` actually *raises* L10 (`0.4000 → 0.5325`), proving shortcut poisoning | `anra/core/hexcore_state.py::ARCTStateBlock` |
| **C4-03** | **Autonomous Adaptive Cognitive Routing** (zero route/task labels) | Learned gate $\alpha(x)$ separates Retrieval (**`0.0056`**) vs Compositional L10 (**`0.9883`**) across **5/5 seeds** with zero route supervision; inverting router crashes both tasks to chance (`0.2719 / 0.2525`) | `anra/core/hexcore_state.py::AdaptiveCognitiveRouter` |
| **C4-04** | **Controlled $2\times 2\times 2$ Factorial Ablation** (40 runs) | Main effects on unseen L10: **Architecture MST (`+0.7262`)** $\gg$ **Curated Data (`+0.1362`)** $>$ **Spectral-$\Delta_+$ Optimizer (`+0.0300`)**; `MST + Curated` hits **1.0000 (5/5 seeds)** | `research/c4_priorities_and_retention/exp_c4_04_05_factorial_and_spectral.json` |
| **C4-05** | **Spectral Guard Repair & CE-25 Counterexample** | Legacy 1-step `ones` guard reports **`0.0000`** on `CE-25` ($\sigma_{\max}=10$) and allows **$4.35\times 10^{11}$** L=64 blowup; Certified Hölder Guard catches all cases (`CE-25`, warm-start spike, Jordan shear) and bounds L=64 norm to **`1.000000`** | `training/hexcore_muon.py::_apply_spectral_guard`, `holder_spectral_upper_bound`, `exact_spectral_norm` |
| **C4-06** | **Hidden-World Generalization ($N=16\dots 128$, $L=16\dots 64$)** | `HexCore_DeltaPlus`: **1.0000** across ALL scales ($N=16, 32, 64, 128$) at $L=16, 32, 64$ (5/5 seeds each) vs `Unconstrained_RNN` (**0.0000** at $L=32,64$) & `ContextBaseline` (**0.0083** at $N=128$) | `research/c4_priorities_and_retention/exp_c4_06_08_hidden_worlds_and_transfer.json` |
| **C4-07** | **Independent Reproduction** | Preserved exact rational proofs, 4 experiment JSONs, 4 checkpoint/prediction/log files under `checkpoints/`, plus pure-Python stdlib regression suite | `research/c4_priorities_and_retention/checkpoints/*`, `tests/test_hexcore_c4_priorities_pure.py` |
| **C4-08** | **General-Purpose Transfer** (zero privileged rules) | Generic learner transfers to **Dyck-1 Bracket Depth (L=24)** = **1.0000**, **2D 4×4 Grid+Walls (L=32)** = **1.0000**, **Mod-16 ALU+Reset (L=32)** = **1.0000** vs RNN (`0.00–0.03`) & Context (`0.15–0.37`) | `research/c4_priorities_and_retention/exp_c4_06_08_hidden_worlds_and_transfer.json` |

---

## 1. P0 (Top Priority): Solving Catastrophic Forgetting Without Replay or External Memory

### 1.1 Exact Mathematical Diagnosis (Theorem 26 & Counterexample CE-26)
When a neural network has **no replay buffer, no episodic/information memory, and no task ID at inference**, past skills that sit completely dormant for hundreds of steps during unrelated training fail for **four distinct root causes**:

1. **Silent Weight-Decay Amnesia** *(exact rational proof)*: Standard decoupled weight decay multiplies dormant weights by $(1-\eta\lambda)^T$ even when $\nabla_W \mathcal{L} = 0$. At $\eta\lambda = 0.1$ over 10 steps, weights decay to $(9/10)^{10} = 3{,}486{,}784{,}401 / 10{,}000{,}000{,}000 \approx 0.3487$.
2. **Cascading Upstream Representation Drift**: Even in a nonlinear ReLU/LeakyReLU network, preserving a dormant input subspace $Q_1$ via right-nullspace projection $\Delta W_1 (I - Q_1^T Q_1)$ holds $h_1(x_{\text{old}})$ bit-for-bit invariant, which in turn keeps $h_1(x_{\text{old}}) \in \mathrm{span}(Q_2)$ so $\Delta W_2 (I - Q_2^T Q_2)$ yields **exact `0` forgetting** (`cascading_relu_memoryless_forgetting_sq = 0` vs naive `27812` over exact $\mathbb{Q}$ in `proof_c4_and_retention.json`), storing only compact $O(d^2)$ subspace sketches and **zero raw data**.
3. **Noise-Driven Nullspace Collapse** *(discovered in Run 1 of `exp_p0_memoryless_retention.mjs`)*: Raw Gram-Schmidt consolidation with small tolerance (`1e-4`) absorbs $0.04$ isotropic input jitter across all 12 ambient dimensions (`rank(Q1) = 12` after 3 tasks), yielding `0.0000` forgetting but collapsing overflow Tasks 4–5 plasticity to `0.2750`. Replacing raw Gram-Schmidt with **Principal-Energy Covariance Subspace Consolidation** (retaining only residual covariance eigenvectors with $\lambda_k \ge \max(0.08 \lambda_{\max}, 0.02)$) filters isotropic noise while preserving exact task subspaces.
4. **Shared-Bias Logit Hijacking & Cosine-Norm Drift**: A shared unprojected output bias $b_2$ lets class-imbalanced later tasks globally hijack dormant class logits (`0.1000` dormant forgetting on `Memoryless_DSR_SharedSoftmax`). Furthermore, dividing logits by $\|W_2[c]\|$ breaks Theorem 26 right-nullspace invariance because orthogonal updates change $\|W_2[c]\|$ unevenly across classes. A **bias-free Activation-Normalized Readout** $s \cdot W_2 (h / \|h\|)$ preserves exact bit-for-bit right-nullspace invariance while eliminating shared-bias hijacking.

### 1.2 Empirical Results Across 500 Dormant Steps (Zero Replay, Zero Task IDs, 5 Seeds)

| Strategy | Dormant Before | Dormant After 500 Steps | Dormant Forgetting (Acc) | Dormant Forgetting (MSE) | Overflow Tasks 4–5 Acc | All-6 Blind Mean Acc | Final Width |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Naive_AdamW` | 1.0000 | 0.7000 | **0.3000** | 0.146635 | 1.0000 | 0.9000 | 8.0 |
| `EWC_Memoryless` | 1.0000 | 0.9250 | 0.0750 | 0.047973 | 0.9750 | 0.9667 | 8.0 |
| `Fixed_Nullspace_With_WD` | 1.0000 | 0.9750 | 0.0250 | **0.148739** | 1.0000 | 0.9917 | 8.0 |
| `Fixed_Nullspace_NoWD` | 1.0000 | 1.0000 | 0.0000 | 0.000060 | 1.0000 | 1.0000 | 8.0 |
| `Memoryless_DSR_SharedSoftmax` | 1.0000 | 0.9000 | **0.1000** | 0.030065 | 1.0000 | 0.9583 | 16.0 |
| **`Memoryless_DSR_Full` (Thm 26)** | **1.0000** | **1.0000** | **0.0000** | **0.000613** | **1.0000** | **1.0000** | **12.0** |

**Transparent Fundamental Boundary (`CE-26`):** When two tasks assign contradictory labels to the *exact same* input vector $x$ with zero context and zero task ID, no deterministic memoryless function can achieve squared error below `2` (or combined accuracy above `0.50`). `Memoryless_DSR_Full` explicitly protects the old skill (`1.00` old, `0.00` conflicting overwrite, `0.50` combined ceiling) rather than silently destroying past knowledge.

---

## 2. C4-01, C4-02, C4-03: Causal Pathway Intervention, Mandatory State Transport & Autonomous Routing

Tested on a mixed raw-token benchmark combining Contextual Key-Value Retrieval and Compositional State Tracking (trained on $L \le 2$, evaluated out-of-distribution at $L = 10$, **ZERO task or route labels** at train or inference, 5 seeds):

| Architecture | Full Retrieval | Full Comp L10 | Learned $\alpha$ (Ret / Comp) | Disable Attention (Ret / L10) | Disable HexCore (Ret / L10) | Invert Router (Ret / L10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `attn_only` | 1.0000 | 0.2725 | 0.5070 / 0.5058 | 0.2219 / 0.2650 | 1.0000 / 0.2725 | 1.0000 / 0.2725 |
| `residual_hexcore` (bypassed) | 1.0000 | 0.4000 | 0.5050 / 0.5035 | 0.2000 / **0.5325** | 1.0000 / 0.2800 | 1.0000 / 0.4000 |
| **`mst_adaptive_router` (MST + C4-03)** | **1.0000** | **0.9150** | **0.0056 / 0.9883** | **0.2406 / 0.8900** | **1.0000 / 0.2525** | **0.2719 / 0.2525** |

- **C4-01 Causal Double Dissociation Verified:** Disabling Attention destroys Retrieval (`1.0000 → 0.2406`) while leaving Compositional L10 intact (`0.8900`); disabling HexCore destroys Compositional L10 (`0.9150 → 0.2525`) while leaving Retrieval untouched (`1.0000`). On bypassed `residual_hexcore`, disabling Attention *increases* L10 accuracy (`0.4000 → 0.5325`), proving causally that an un-routed residual Attention shortcut actively degrades compositional state tracking.
- **C4-03 Autonomous Routing (Zero Labels):** Across all 5/5 seeds, $\alpha_{\text{Ret}} \in [0.0042, 0.0085]$ and $\alpha_{\text{Comp}} \in [0.9813, 0.9962]$.
- **Transparent Per-Seed Reporting (No Seed Hiding):** On `mst_adaptive_router`, **4/5 seeds** (seeds 0, 1, 3, 4) reached **exact `1.0000`** on both Retrieval and unseen L10, while **seed 2** converged to **`0.5750`** on L10 (`1.0000` on Retrieval, `alphaRet = 0.0048`, `alphaComp = 0.9813`) due to partial state merging under random initialization.

---

## 3. C4-04 & C4-05: $2\times 2\times 2$ Factorial Ablation & Certified Spectral Guard Repair

### 3.1 C4-04 Controlled $2\times 2\times 2$ Factorial Ablation (8 Cells $\times$ 5 Seeds = 40 Runs)

| Cell (Arch × Optimizer × Data) | Mean L2 | Mean L10 (Unseen) | Per-Seed L10 |
| :--- | :---: | :---: | :--- |
| Bypass + Adam + Random | 0.4781 | 0.1525 | 0.125, 0.125, 0.1625, 0.175, 0.175 |
| Bypass + Adam + Curated | 0.6750 | 0.1075 | 0.1375, 0.0875, 0.125, 0.1375, 0.050 |
| Bypass + SpecDelta+ + Random | 0.5313 | 0.1225 | 0.1375, 0.150, 0.125, 0.0875, 0.1125 |
| Bypass + SpecDelta+ + Curated | 0.7531 | 0.1750 | 0.175, 0.1625, 0.200, 0.175, 0.1625 |
| MST + Adam + Random | 0.9094 | 0.6900 | 0.750, 0.825, 0.800, 0.425, 0.650 |
| **MST + Adam + Curated** | **1.0000** | **1.0000** | **1.0, 1.0, 1.0, 1.0, 1.0** |
| MST + SpecDelta+ + Random | 0.9437 | 0.7725 | 0.7375, 0.825, 1.0, 0.650, 0.650 |
| **MST + SpecDelta+ + Curated** | **1.0000** | **1.0000** | **1.0, 1.0, 1.0, 1.0, 1.0** |

**Factorial Main Effects on Unseen L10:**
- **Architecture (`MST − Bypass`):** **`+0.7262`** (dominant causal driver)
- **Data (`Curated − Random`):** **`+0.1362`** (closes random-data gap from 0.69–0.77 to 1.00)
- **Optimizer (`SpecDelta+ − Adam`):** **`+0.0300`** (+0.0825 lift specifically on uncurated random MST data)

### 3.2 C4-05 Spectral Guard Counterexample (CE-25) & Certified Repair
- **Explicit Failure in Legacy `training/hexcore_muon.py`:** The legacy 1-step power guard initialized $u = \mathbf{1}/\sqrt{d}$. On `CE-25` ($W = \begin{pmatrix}5 & -5\\ -5 & 5\end{pmatrix} \oplus 0$, true $\sigma_{\max} = 10$), $W^T \mathbf{1} = 0$ identically, so the legacy guard measured **`sigma = 0.000000`** and left $\sigma_{\max} = 10$ untouched. On a sudden orthogonal spike ($\sigma_{\max} = 8$), the warm-started guard measured `0.8` and left `8.0` untouched. On a non-normal Jordan shear block ($\lambda_{\max} = 0.5$, $\sigma_{\max} = 5.0495$) and $L=64$ rollouts, `max_spectral_norm = 1.5` permitted **$4.345 \times 10^{11}$** explosion.
- **Certified Repair (`Theorem 25`):** `training/hexcore_muon.py` now checks the deterministic $O(mn)$ upper bound $\min(\|W\|_F, \sqrt{\|W\|_1 \|W\|_\infty}) \le \gamma_{\max}$ (zero blind spots); whenever exceeded, `exact_spectral_norm` runs exact SVD (`min(m,n) <= 256`) or deterministic max-column-seeded power iteration, rescaling every tested spike to **`1.000000`** and bounding $L=64$ rollout norm strictly to **`1.000000`**.

---

## 4. C4-06 & C4-08: Large Hidden Worlds ($16\text{–}128$ States, $L=64$) & Unfamiliar Reasoning Transfer

### 4.1 C4-06 Independently Generated Hidden Worlds (5 Seeds Each)

| State Space $N$ | `HexCore_DeltaPlus` (L16 / L32 / L64) | `Unconstrained_RNN` (L16 / L32 / L64) | `ContextBaseline` (L16 / L32 / L64) |
| :---: | :---: | :---: | :---: |
| **16 states** | **1.0000 / 1.0000 / 1.0000** | 0.7042 / 0.0000 / 0.0000 | 0.1292 / 0.1708 / 0.0917 |
| **32 states** | **1.0000 / 1.0000 / 1.0000** | 0.3417 / 0.0000 / 0.0000 | 0.0625 / 0.0792 / 0.0792 |
| **64 states** | **1.0000 / 1.0000 / 1.0000** | 0.0000 / 0.0000 / 0.0000 | 0.0500 / 0.0417 / 0.0375 |
| **128 states** | **1.0000 / 1.0000 / 1.0000** | 0.0000 / 0.0000 / 0.0000 | 0.0125 / 0.0167 / 0.0083 |

### 4.2 C4-08 General-Purpose Transfer on 3 Unfamiliar Domains (Zero Privileged Rule Access, 5 Seeds Each)

| Unfamiliar Reasoning Domain | Unseen Eval Length | `HexCore_DeltaPlus` (L2 / Unseen Long) | `Unconstrained_RNN` (L2 / Unseen Long) | `ContextBaseline` (L2 / Unseen Long) |
| :--- | :---: | :---: | :---: | :---: |
| **Dyck-1 Bounded Bracket Depth** (`(`, `)`, `.`) | $L = 24$ | **1.0000 / 1.0000** | 1.0000 / 0.0000 | 0.4125 / 0.1525 |
| **2D 4×4 Grid Navigation w/ Obstacles** (`N,S,E,W`) | $L = 32$ | **1.0000 / 1.0000** | 1.0000 / 0.0000 | 0.6531 / 0.2850 |
| **Register Mod-16 ALU + Reset** (`+1,+3,*2,CLR`) | $L = 32$ | **1.0000 / 1.0000** | 0.8594 / 0.0300 | 0.3937 / 0.3700 |

---

## 5. C4-07 Reproducibility Manifest
All artifacts are deterministic and verified by `python3 tests/test_hexcore_c4_priorities_pure.py`:
- Exact $\mathbb{Q}$ proof script & ledger: `proof_c4_and_retention.py`, `proof_c4_and_retention.json`
- Full experiment scripts & JSON outputs: `exp_p0_memoryless_retention.{mjs,json}`, `exp_c4_01_02_03_causal_mandatory_routing.{mjs,json}`, `exp_c4_04_05_factorial_and_spectral.{mjs,json}`, `exp_c4_06_08_hidden_worlds_and_transfer.{mjs,json}`
- Preserved checkpoints, training logs, and exact sample predictions: `checkpoints/p0_retention_checkpoints.json`, `checkpoints/c4_01_03_checkpoints.json`, `checkpoints/c4_04_05_logs.json`, `checkpoints/c4_06_08_predictions.json`
