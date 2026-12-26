# ANRQ · `Optimus-2` Architecture & Mathematical Specification

> **Model Name:** `Optimus-2` (`ANRQ-OPTIMUS-2-BALAH-v1`)
> **Branch:** `BALAH` (rooted from `origin/Elendril` including GAUNTLET IVIL v2.0.0 & Palantiri Level 9)
> **Source Package:** [experiments/optimus2/](file:///C:/Users/ankit/.gemini/antigravity/scratch/Elendril-VX95/experiments/optimus2/)
> **Unit Suite:** [test_optimus2.py](file:///C:/Users/ankit/.gemini/antigravity/scratch/Elendril-VX95/tests/test_optimus2.py)

---

## 1. Scientific Motivation — Why `Optimus-2` Exists

An exact-table reference audit of `Optimus-1` (`GF(23)`) exposed two structural shortcomings:

1. **Discrete Transition Tables (`[M, M]`):** `Optimus-1` stored one learnable `[23, 23]` matrix per skill. Over `GF(23)`, the `S1..S3` search space contained only `18 × 18 = 324` ordered pairs (`292` distinct functions), making few-shot composition nearly saturated by exact discrete table lookup (`k=2: 81.60%`, `k=3: 99.69%`, `k=4: 99.98%`).
2. **Baked/Flattened Compositions:** Consolidating a composite skill `c = compose(a, b)` into a static matrix severed its causal link to parents `a` and `b`. Revising parent `skill 8` (`+7 mod 23`) did **not** propagate to dependent children `14 = (8, 5)` and `23 = (8, 2)` (`changed_rows_if_rule_8_propagates = {14: 23, 23: 23}`).

In addition, `Optimus-1`'s `F3_growth` honestly held (`HOLD_OR_REJECT`) because widening a flat SwiGLU MLP did not solve multi-step compositional capacity, its raw-token parser was not fused directly with its developmental core, and its active-teacher loop assumed noiseless labels.

---

## 2. Core Components

### 2.1 `ContinuousLatentOp` — Zero `[61, 61]` Discrete Table Parameters
Each skill slot `k` holds a low-rank continuous residual neural operator acting in a shared orthonormal symbol space $\mathbb{R}^{d}$ ($d = 64 \ge M = 61$, constructed via fixed QR decomposition `symbol_basis` $\in \mathbb{R}^{M \times d}$):

$$f_k(z) = z + W_{\text{down}, k}\,\operatorname{SiLU}\!\left(W_{\text{up}, k}\,\operatorname{RMSNorm}(z)\right)$$

- `w_up`: $d \to r$, `w_down`: $r \to d$ (initialized with $\mathcal{N}(0, 0.08^2)$).
- **Exact Zero-Column Rank Widening (`expand_rank`):** When expanding $r \to r' > r$, existing rows of `w_up` and columns of `w_down` are copied verbatim, new rows of `w_up` receive small Gaussian noise ($\sigma = 0.04$), and new columns of `w_down` are zero-initialized. This preserves every existing operator output identically ($\Delta < 10^{-5}$) while giving new rank columns non-zero gradients on the very first step.

### 2.2 `CausalDAGSkillCore` — Live Compositional Dependency DAG
Every active slot $k \in \{0, \dots, \text{active\_slots}-1\}$ carries a live node mode:
- `NODE_PRIMITIVE (0)`: Evaluates $f_k(z)$ directly over `symbol_basis` with learnable scalar temperature `log_scale` $\in [2, 24]$.
- `NODE_COMPOSED (1)`: Stores **only** directed DAG edges $(\ell_k, r_k)$. No `[61, 61]` matrix is ever stored. Its conditional distribution is computed live on demand via recursive matrix multiplication of its parents' current continuous neural distributions:
  $$P_k = P_{\ell_k} P_{r_k}, \qquad P_i = \operatorname{softmax}\!\left(s \cdot f_i(B)\,B^\top\right) \text{ for leaf } i$$
- `NODE_LOCAL_OVERRIDE (2)`: Detaches a single child `k` from its parents and locks it as a dedicated local operator (`ops[k]`), leaving parent and sibling nodes untouched.

**Differentiable Routing & Optimization Separation (`param_mode`):**
- During unconsolidated compositional stages (`S2`, `S3`, `S4`), `param_mode="route_only"` optimizes **only** `[comp_left_logits, comp_right_logits, comp_gate_logit]` (`lr=0.45`) with entropy sharpening (`0.02 * (H_left + H_right)`) over a precomputed snapshot `build_prior_P()` of strictly frozen consolidated prior nodes. Consolidated operators and `log_scale` are never exposed to `lr=0.45`.
- During primitive training (`S1` / from-scratch control), `param_mode="all"` trains `log_scale` and active stage `ops[sid]` (`lr=0.025`).
- During **Causal Parent Revision** (`unlock_for_causal_revision(8)`) and **Local Override** (`unlock_for_local_override(16)`), the target operator `ops[k]` is cleanly re-initialized (`std=0.08`, `norm.weight=1.0`), composition is disabled via `disable_compose_mask[k] = True`, and `param_mode="ops_only"` optimizes **only** `ops[k]` (`lr=0.025`), leaving `log_scale` and all other slots frozen.

**Atomic Two-Phase Consolidation (`consolidate_skills`):**
Phase 1 snapshots all promotion decisions (`NODE_COMPOSED` if `sigmoid(gate) >= 0.40` and soft-vs-hard agreement on `eval_xs` is $\ge 0.90$, else `NODE_PRIMITIVE`) before mutating any mask bit in Phase 2, preventing intra-stage sibling corruption.

### 2.3 `LatentInterfaceBridge` — Doubly-Stochastic Sinkhorn Alignment
To adapt a frozen continuous latent core to an inverted (`polarity flip: x -> -x mod 61`) or arbitrary random permutation $\pi \in S_{61}$ ($61! \approx 5.07 \times 10^{83}$), `LatentInterfaceBridge` learns a single `[61, 61]` Sinkhorn doubly-stochastic transport matrix `U` (`sinkhorn_iters=20`, entropy regularizer `0.05 * H(U)`) wrapped around the frozen core via live **linear probability transport** (`x_eff @ eval_op_distribution(sid) @ U`, i.e., $U^\top P_s U$ rather than passing uniform superpositions through nonlinear `ContinuousLatentOp`). Using 4 symmetry-breaking training skills `[0, 1, 6, 7]` (2 affine + 2 quadratic), it aligns the alphabet and transfers zero-shot to the remaining 20 held-out skills.

### 2.4 `RawTokenBridgeOP2` — Fusion With Briareus V5's `RoPESpanParserV5`
Directly reuses the verified `RoPESpanParserV5` (read-only import from `experiments/v11/briareus_v5.py`) to parse variable-length raw-token multi-step register programs over `GF(61)` with leading `NOOP_OP=0` padding and distractor spans (`200..201`), executing soft register reads/writes directly through `dag_core.eval_op_distribution(sid)` computed live from the continuous operators.

### 2.5 `NoisyActiveBayesLearner` — 15% Noise-Aware EM Hypothesis Bank
Learns a 64-slot hypothesis bank over `ACTIVE_MODULUS = 13` via EM with slot-usage load balancing (`-2.5 * usage * H`). During inference with a `15%` uniform label-noise teacher, it constructs the noisy observation likelihood:

$$P_{\text{obs}}(y \mid x, h) = (1 - \varepsilon) P_{\text{clean}}(y \mid x, h) + \frac{\varepsilon}{M}, \qquad \varepsilon = 0.15$$

Posteriors are deduplicated (`pair_w`) for exact order and duplicate-padding invariance, and queries are chosen via zero-oracle Expected Information Gain (`EIG`) over $P_{\text{obs}}$ while evaluation scores the predicted clean distribution $P_{\text{clean}}$ strictly on **unqueried** inputs.

### 2.6 `MetacogControllerDIA` — Direct Utility-Regret Control
Reuses the normalized residual metacognitive controller trained directly on expected utility regret (`12.0 * regret + 0.5 * CE`) with zero validity-proxy auxiliary loss across 96 held-out counterfactual pairs (`32` per decision type, 3 seeds).

---

## 3. World & Protocol (`world_op2.py` & `gauntlet_op2.py`)

- **Modulus & Hierarchy:** `GF(61)`, `32/32` strictly unique skills (`S1: 0..7` primitives; `S2: 8..15` depth-2; `S3: 16..23` depth-3; `S4: 24..31` held-out).
- **Input Split:** `TRAIN_XS = 0..44`, `UNSEEN_EVAL_XS = 45..60` (disjoint).
- **Explicit Causal Chain:** `skill 8 = (0, 1)` $\to$ `skill 16 = (8, 5)` and `skill 24 = (8, 2)`. Revising `skill 8` by `+17 mod 61` alters all `61` rows of `16` and `24` under causal propagation; applying a local override (`+29 mod 61`) alters only `16`.
- **Exact Reference Audit:** `compute_exact_reference_audit()` enumerates all `24 × 24 = 576` ordered pairs in `GF(61)` to establish the exact discrete-table identifiability ceiling at `k = 0..4`.

### Preregistered `GAUNTLET-OP2` Gates

| Gate | Requirement |
|---|---|
| `G1_latent_transfer_and_fewshot` | `s4_unseen_x >= 0.90`, `from_scratch_unseen_x <= 0.10`, `retention_s1_s3 >= 0.98` |
| `G2_causal_dag_vs_local_override` | `parent_rev >= 0.95`, `prop16 >= 0.95`, `prop24 >= 0.95`, `collateral <= 0.01`, `loc16 >= 0.95`, `keep8 >= 0.99`, `keep24 >= 0.99` |
| `G3_noisy_active_teacher` | `eig_k3 - random_k3 >= 0.15` **and** `eig_k3 - passive_k3 >= 0.15` (15% teacher noise, clean unqueried) |
| `G4_compositional_growth` | `max_preservation_diff < 1e-4`, `expanded >= small + 0.30`, `expanded >= large - 0.03`, `expanded_gflops < large_gflops` |
| `G5_raw_parser_and_interface_bridge` | `raw_L2 >= 0.90`, `pad16 >= 0.999`, `distractor >= 0.98`, `polarity_4to20 >= 0.90` |
| `G6_metacog_counterfactual` | `paired_min >= 0.90` **and** `utility_regret < always_act_regret` |
