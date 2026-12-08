# HEXCORE Gen C-V6 — Fundamental Unresolved Problems of AN-RA

**Date:** 2026-12-08  
**Scope:** Foundational mathematical, algorithmic, and architectural investigation of the 10 unresolved problems identified across Hitchhiker (`f101d7f4`, Avendi V8-Y7 / Y8 / Y8B), Elendril (`84570d50`, V8-X8), and HEXCORE Cycles 1–6 / Gen C-V1..V5.  
**Exact Proofs:** `research/gen_c_v6_foundations/proof_gen_c_v6_theorems.py` (Theorems 39–47, Counterexamples CE-42..CE-50 — **9/9 verified**)  
**Reference Library:** `research/gen_c_v6_foundations/hexcore_foundations.py` (8 pure-Python constructive modules)  
**Controlled Experiments:** `exp_v6_1` .. `exp_v6_4` (5 seeds `[7, 19, 41, 73, 101]` each, real gradient descent / AdamW / backprop)

---

## Executive Summary: Four Unifying Invariance Laws

The ten failures documented across Hitchhiker Y7/Y8/Y8B and Elendril X8 are **not ten isolated engineering bugs**. They are manifestations of **four deeper mathematical laws** governing scalable compositional intelligence:

| Unifying Law | Problems Unified | Shared Mathematical Root Cause | Exact Results & Counterexamples |
|---|---|---|---|
| **Law I: Operator-Spectral & Effective-Rank Invariance** | **P1** (Scale-Stable Learning), **P2** (Function-Preserving Expansion), **P6** (Effective Parameter Utilization), **P9** (Interface Scale) | Decoupling parameter width from operator step scale ($\Theta(\eta D^{3/2})$ AdamW bilinear logit shocks) and functional rank ($99.98\%$ gauge-redundant nullspace for $V=64$ at $D=3091$). | **Thm 39–40**, **CE-42–43** (`exp_v6_1`) |
| **Law II: Counterfactual & Relational Identifiability Invariance** | **P3** (Algorithm Acquisition), **P4** (Representation-Independent Understanding), **P8** (Data-Centric Learning) | Steepest descent minimizes empirical risk via the lowest-complexity function in the data's quotient equivalence class; unperturbed symmetries (1-bit parity twins, fixed graph subspaces, surface syntax offsets) make shortcuts optimal on train data. | **Thm 41–42, 45**, **CE-44–45, 48** (`exp_v6_2`, `exp_v6_3A`) |
| **Law III: Grounded On-Policy Executive Control & Interface Contracts** | **P5** (Learning to Control Thinking), **P9** (Compositional Cognitive Architecture) | Exposure bias (teacher-forced downstream training vs soft rollout inference), internal-confidence blindness to isometric wrong attractors (CE-14), and destructive cross-module gradient hijack. | **Thm 43, 46**, **CE-46, 49** (`exp_v6_3B–C`) |
| **Law IV: Consolidated Shared-Basis Reuse & Equivariant Meta-Discovery** | **P7** (Finite-Capacity Continual Learning), **P10** (Learning to Improve Learning) | Static subspace protection hits a hard $T = d/r$ nullspace wall without basis consolidation, while unconstrained meta-optimization memorizes coordinate indices and explodes under permutation or width scaling. | **Thm 44, 47**, **CE-47, 50** (`exp_v6_4`) |

### Epistemic Discipline Statement

Every claim below is strictly tagged using the AN-RA Registry taxonomy:
- **`[PROVEN-MATH]`**: Verified by exact rational (`fractions.Fraction`) or exact combinatorial proof in `proof_gen_c_v6_theorems.py`.
- **`[EMPIRICAL-SPECIALIZED]`**: Verified in controlled 5-seed neural/gradient-descent bridge experiments (`exp_v6_1..4`).
- **`[CONJECTURE]` / `[UNRESOLVED]`**: Scaling extrapolations to 1B-parameter GPU language/reasoning models or open-world unsupervised semantics not yet confirmed on large-scale GPU hardware.

---

## 1. Scale-Stable Learning (Law I — Problems 1 & 6)

### 1.1 Forensic Diagnosis of Hitchhiker Y8 (`25,232` params `192/192` vs `19.31M` params `6/192`)

Inspection of Hitchhiker's `experiments/avendi_y6/models.py` (`AvendiY6HaltingExecutor`) and `experiments/avendi_y8/scale.py` (`run_job`) reveals the exact mathematical mechanism:
1. `self.emb = nn.Embedding(65, D)` uses PyTorch default $\mathcal{N}(0, 1)$, giving $\|e_i\|_2 \approx \sqrt{D}$ and $\|e_i\|_1 \approx \sqrt{2/\pi}\,D$.
2. `self.q_proj`, `self.k_proj` are `nn.Linear(D, D, bias=False)` with Kaiming Uniform $\text{Unif}(-1/\sqrt{D}, 1/\sqrt{D})$, giving initial dot-product variance $\text{Var}(q_i^\top k_j / \sqrt{D}) = O(1)$ at step 0.
3. `run_job` optimizes **both** `d=96` and `D=3091` with **identical** `AdamW(lr=1e-3)` and endpoint loss via `torch.log(state.clamp_min(1e-7))`.

### 1.2 Theorem 39 & CE-42 `[PROVEN-MATH]`

**Theorem 39 (Bilinear AdamW Width-Explosion Law & $\mu$P-Bilinear Spectral Invariance):**  
Consider $M(E, W_Q, W_K) = \frac{1}{\sqrt{D}}(E W_Q^\top)(E W_K^\top)^\top$ trained with fixed-LR AdamW ($\eta$ independent of $D$). Under an aligned rank-1 gradient update $\Delta W_Q = -\eta\,\text{sign}(G_{W_Q})$:
- Each query coordinate shifts by $(\Delta W_Q e_i)_u = \Theta(\eta D)$.
- The first-order logit jump scales as **$\Delta M_{ij}^{\text{lin}} = \Theta(\eta D^{3/2})$** and the quadratic bilinear jump scales as **$\Delta M_{ij}^{\text{quad}} = \Theta(\eta^2 D^{5/2})$**.
- From $d=96$ to $D=3091$, the first-step logit shock grows by **$(3091/96)^{3/2} = 182.7\times$** (linear) and **$5{,}882\times$** (quadratic). Exact rational check on square widths $d=64 \to D=3136$: exact ratio $= 343 = 7^3$.

**Counterexample CE-42 (Softmax Saturation + Clamp-Zero Gradient Starvation):**  
After one aligned noisy minibatch step at $D=3091$, a wrong edge receives logit shock $\approx 8.59$ ($p_{\text{wrong}} = 0.99981$, softmax Jacobian $= 1.85\times 10^{-4}$ vs $0.2499$ at $d=96$). After 2 steps, $p_{\text{correct}} = 3.4\times 10^{-8} < 10^{-7}$, hitting `state.clamp_min(1e-7)` in `_to_logits` and **permanently zeroing the gradient** while producing key-norm hubness (explaining Hitchhiker Y8's `mean mass on max edge = 0.999` on wrong edges and the immediate `+9.1 pp` frozen cosine recovery from `69.7%` to `78.8%`!).

**Constructive Solution ($\mu$P-Bilinear Spectral Scaling + QK-RMSNorm — Path to 1B Parameters):**  
1. Initialize unit-norm embeddings $\|e_i\|_2 = 1$ (coordinate scale $1/\sqrt{D}$) and $W_Q, W_K \sim \mathcal{N}(0, 1/D)$ (or orthogonal $1/\sqrt{D}$).
2. Normalize $q_i, k_j$ via RMS/L2-norm with bounded temperature gain $g \le g_{\max}$ (eliminating key-norm anisotropy permanently).
3. Scale AdamW step sizes as **$\eta_E = \eta_0 / \sqrt{D}$** and **$\eta_{W_Q} = \eta_{W_K} = \eta_0 / D$** (or use Spectral-Norm / `HexCoreMuonV3` updates with $\|\Delta W\|_2 = \Theta(\eta_0 \sqrt{d_{\text{out}}/d_{\text{in}}})$), plus remove hard `clamp_min(1e-7)` gradient cutoff in favor of smooth log-sum-exp / log-barrier logits.
4. **Proven result:** Both linear and quadratic logit updates become **exact width-invariants** ($\Delta M^{\text{lin}} = \eta_0$, $\Delta M^{\text{quad}} = \eta_0^2$ across ALL $D \in [64, 10^5]$, extending mathematically to 1B+ parameters!).

### 1.3 Empirical Verification (`exp_v6_1A`, 5 seeds, 3-hop categorical graphs) `[EMPIRICAL-SPECIALIZED]`

| Mode | Width $D$ | Free-Running Acc | True-State Edge Acc | Mean Max Edge Mass | Step-1 $\max|\Delta M|$ | Key-Norm CV |
|---|---:|---:|---:|---:|---:|---:|
| `y8_unscaled` | 16 | 0.713 | 0.872 | 0.645 | 0.098 | 0.262 |
| `y8_unscaled` | 64 | 1.000 | 1.000 | 0.999 | 0.408 | 0.058 |
| `y8_unscaled` | 256 | 1.000 | 1.000 | 1.000 | 3.338 | 0.165 |
| **`y8_unscaled`** | **768** | **0.202** | **0.418** | **0.996** | **14.262** | **0.463** |
| `mup` (ours) | 16 | **1.000** | 1.000 | 0.966 | 3.651 | 0.110 |
| `mup` (ours) | 64 | **1.000** | 1.000 | 0.979 | 2.359 | 0.121 |
| `mup` (ours) | 256 | **1.000** | 1.000 | 0.985 | 1.945 | 0.087 |
| **`mup` (ours)** | **768** | **1.000** | **1.000** | **0.985** | **1.986** | **0.080** |

**Assumptions & Open Questions:** Theorem 39 proves width-invariant step dynamics for bilinear and linear layers; extending to 1B parameters with deep multi-layer nonlinear residual stacks additionally requires $1/\sqrt{L}$ depth-residual scaling (Yang et al. $\mu$P/CompleteP) and GPU-scale verification of activation precision and memory bandwidth `[UNRESOLVED]`.

---

## 2. Function-Preserving Expansion (Law I — Problem 2)

### 2.1 Formalization, CE-43 & Theorem 40 `[PROVEN-MATH]`

Given a trained operator $f_d$ of width $d$, we seek an expansion map $\mathcal{E}: \theta_d \mapsto \theta_D$ ($D = d + m$) satisfying **three simultaneous invariants**:
1. **Zero-Drift Preservation:** $f_D^{(0)}(x) \equiv f_d(x)$ for all $x$.
2. **Immediate Gradient Accessibility:** $\|\nabla_{\theta_{\text{new}}} \mathcal{L}^{(0)}\| > 0$ on Step 1 (no dead saddle).
3. **Non-Interference Stability:** Updating $\theta_{\text{new}}$ on new tasks does not corrupt $f_d$ on old tasks.

**Counterexample CE-43 (Symmetric Zero-Pad Dead-Gradient Symmetry Trap):**  
Setting $E_{\text{new}} = 0$, $W_{Q,\text{new}} = 0$, $W_{K,\text{new}} = 0$ preserves $M_D^{(0)} \equiv M_d$, **but** $\nabla_{W_{Q,\text{new}}} \mathcal{L} = (G_M K_{\text{new}})^\top E_{\text{new}} \equiv 0$ and $\nabla_{W_{K,\text{new}}} \mathcal{L} \equiv 0$ identically for all $t \ge 0$ (`exact Q grad_sq = 0`). Conversely, initializing all new blocks randomly breaks $f_D^{(0)} \neq f_d$ immediately!

**Theorem 40 (Asymmetric Zero-Product Spectral Function-Preserving Expansion, SFPE):**  
Set $E_{\text{exp}} = [E_{\text{old}}, E_{\text{new}}]$ with $E_{\text{new}} \neq 0$ orthogonal to $\text{span}(E_{\text{old}})$, $W_{Q,\text{exp}} = \text{diag}(W_{Q,\text{old}}, \mathbf{0}_m)$, and $W_{K,\text{exp}} = \text{diag}(W_{K,\text{old}}, W_{K,\text{new}})$ with $W_{K,\text{new}}$ full-rank nonzero (and for depth expansion, $h + W_{\text{out}} \sigma(W_{\text{in}} h)$ with $W_{\text{out}} = \mathbf{0}, W_{\text{in}} \neq \mathbf{0}$). Then:
1. $Q_{\text{new}}^{(0)} = \mathbf{0} \implies M_D^{(0)} \equiv M_d$ (**exact `0` drift**).
2. On Step 1, $K_{\text{new}}^{(0)} \neq \mathbf{0}$ and $E_{\text{new}} \neq \mathbf{0} \implies \nabla_{W_{Q,\text{new}}} \mathcal{L}^{(0)} \neq \mathbf{0}$ (**exact Q `grad_sq = 38 > 0`**).
3. On Step 2, $Q_{\text{new}}^{(1)} \neq \mathbf{0} \implies \nabla_{W_{K,\text{new}}} \mathcal{L}^{(1)} \neq \mathbf{0}$ (**exact Q `grad_sq = 1525/2 > 0`**).
4. Protecting the old block $[0..d-1]$ via block-orthogonal isolation / N09 GSNP guarantees zero drift on previously mastered domains while new capacity trains with $\mu$P LR $\eta_{\text{new}} = \eta_0 / m$.

### 2.2 Empirical Verification (`exp_v6_1B`, 5 seeds, `d=12 -> D=48`, zero old-task replay) `[EMPIRICAL-SPECIALIZED]`

| Expansion Method | Step-0 Max Drift | Step-1 New Grad Norm | Old Task-1 Acc | New Task-2 Acc |
|---|---:|---:|---:|---:|
| `naive_random` | 20.188987 | 13.3213 | 0.300 (destroyed) | 1.000 |
| `sym_zero` (CE-43) | **0.000000** | **0.0000 (dead)** | 1.000 | 0.167 (chance) |
| **`sfpe` (Theorem 40)** | **0.000000** | **0.3713** | **1.000** | **0.967** |

**Limitations:** Protecting old blocks strictly preserves old capabilities when new tasks occupy orthogonal/disjoint relations; if new tasks intentionally *revise* old entities, controlled selective unfreezing with bounded KL trust-region is needed `[UNRESOLVED]`.

---

## 3. Genuine Algorithm Acquisition (Law II — Problem 3)

### 3.1 Forensic Diagnosis of Hitchhiker Y8 Programs (`107/384` learner vs `193/384` parity)

In `experiments/avendi_y8/programs.py` (lines 53–59), twin pairs $(x, x')$ were generated by flipping **exactly one** input bit such that the output flipped. Because every 1-bit flip changes global XOR parity $P(x) = \bigoplus_i x_i$ by 1, $P(x) \oplus P(x') \equiv 1 \equiv y(x) \oplus y(x')$ on **every** twin pair!

### 3.2 Theorem 41 & CE-44 `[PROVEN-MATH]`

**Counterexample CE-44:** On any 1-bit opposite-answer twin dataset, instruction-ignoring global parity solves **exact rational fraction $1/2$** of complete twin families (`192/384` expected; Y8 observed `193/384`), outperforming any imperfectly trained sequence learner without reading a single instruction.

**Theorem 41 (4-Cell Counterfactual Orthogonalization Completeness):**  
Organizing training and evaluation around 4-cell counterfactual quartets per program $(P, q)$:
- **Cell 1:** 1 relevant bit flip ($\Delta\text{parity}=1, \Delta y=1$)
- **Cell 2:** 1 irrelevant bit flip ($\Delta\text{parity}=1, \Delta y=0$) — destroys global parity!
- **Cell 3:** 1 relevant + 1 irrelevant bit flip ($\Delta\text{parity}=0, \Delta y=1$) — destroys parity at constant parity!
- **Cell 4:** identical input $x$, minimal instruction edit $P'$ ($\Delta x=0, \Delta P\neq 0, \Delta y=1$) — destroys **every** instruction-ignoring function $s(x, q)$ (`max complete-quartet accuracy = 0/N` exact!).

Pairing 4-cell orthogonalization with **latent step-factorized execution** (learning opcode-to-primitive semantics via differentiable intermediate register transitions, extending HEXCORE N08) breaks both shortcut dominance and compositional credit-assignment barren plateaus.

### 3.3 Empirical Verification (`exp_v6_2A`, 5 seeds, unseen depth-4 programs) `[EMPIRICAL-SPECIALIZED]`

| Learner | Y8 1-Bit Twin Family Acc | Balanced 4-Cell Family Acc |
|---|---:|---:|
| `parity_shortcut` (ignores instructions) | **0.503** | **0.000** |
| `y8_1bit_twin_mlp` (trained on Y8 twins) | 0.384 | **0.000** |
| **`four_cell_latent` (Theorem 41 + N08)** | **1.000** | **1.000** |

**Limitations:** Discovering unknown continuous/discrete opcodes *without* any primitive candidate bank or intermediate register supervision remains open (`Q-P2.1`) `[UNRESOLVED]`.

---

## 4. Representation-Independent Understanding (Law II — Problem 4)

### 4.1 Forensic Diagnosis of Hitchhiker Y8 Reader (`0/384` on unseen syntax)

`AvendiY6SyntaxReader` binds spans using fixed surface token patterns (`role_head(feat)` + `link_src/link_dst`). Under an unseen syntax convention (e.g., reversed key-value order `VAL <- KEY` or prefix query `Q: A; ...`), surface-indexed predictions invert or scramble the graph (`0/384`).

### 4.2 Theorem 42 & CE-45 `[PROVEN-MATH]` (Includes Newly Discovered Obstruction!)

**Counterexample CE-45 (Zero-Shot Reversal Collapse + Bare-Chain Shift Involution):**
1. **Zero-Shot Impossibility:** Without at least 1 grounded demonstration, `(FWD, LAST)` and `(REV, LAST)` are structurally isomorphic on unlabeled mention streams (ambiguity $\ge 2$; fixed `FWD_LAST` reader scores `0%` on reversed directed chains).
2. **Bare-Chain Shift-Involution Obstruction (discovered during exact proof checking!):** On an *unsegmented* mention stream of a bare chain `[(A,B), (B,C)]`, shifting the pair boundary by 1 token creates an **exact involution** pairing `(FWD, LAST)` with `(REV, FIRST)`: `(A, B, B, C, A)` parses under `(REV, FIRST)` as `Q=A, B<-B, A<-C -> C`, yielding the **same answer `C`**! Even 1 bare-chain demo leaves 2 consistent conventions!

**Theorem 42 (Sharp Minimum Convention-Inference Bound):**  
Over all 4 structural syntax conventions $(\text{edge\_dir} \in \{\text{FWD}, \text{REV}\}) \times (\text{query\_pos} \in \{\text{FIRST}, \text{LAST}\})$, a **single answer-only grounded demonstration** uniquely pins the syntax-to-canonical quotient map (`consistent = [1, 1, 1, 1]`) **if and only if** the shift involution is broken by **either**:
- **(a)** Flanking disconnected distractor edges `[(X,Y), (B,C), (A,B), (U,V)]` in an unsegmented mention stream, **or**
- **(b)** Clause-boundary segmentation isolating the 1-entity query clause from 2-entity relation clauses.

Separating **1-shot convention quotient inference** from a **canonical representation-invariant executor** allows knowledge learned in one surface representation to transfer immediately to any unseen isomorphic representation.

### 4.3 Empirical Verification (`exp_v6_3A`, 5 seeds, 3 unseen syntaxes) `[EMPIRICAL-SPECIALIZED]`

| Reader Architecture | Unseen-Syntax Acc | Ambiguous Convention Fraction |
|---|---:|---:|
| `fixed_surface_reader` (Y8 baseline) | 0.085 | — |
| `bare_1demo_reader` (hits shift involution) | 0.757 | 0.67 |
| **`quotient_flanked_1demo_reader` (Thm 42)** | **1.000** | **0.00** |

**Limitations:** Assumes an entity lexer/detector and finite structural syntax hypothesis family; open-ended natural-language paraphrases require learned continuous relational alignment (SG-RBA / Procrustes) over semantic embeddings `[UNRESOLVED]`.

---

## 5. Learning to Control Thinking (Law III — Problem 5)

### 5.1 Forensic Diagnosis of Hitchhiker Y7 Stopping (`320/320` engineered vs `0/320` learned)

Inspecting `halt_loss_y7` vs `forward_rollout` in `experiments/avendi_y7/models.py` uncovers two coupled failures:
1. **Teacher-Forcing Exposure Bias:** `halt_loss_y7` trained `halt_head` exclusively on clean one-hot states (`norm = 1.0`, `max_match ~ 9.5` vs `0.2`), where `max_match` has $\sim 10\times$ larger feature magnitude than binary `has_edge`. During free-running `forward_rollout`, soft attention dilutes `max_match` and `norm`, crossing the teacher-trained linear boundary prematurely; because the premature node is not a certified terminal, `decision_head` outputs `ABSTAIN` (`99.7–100%` false abstention -> `0/320`!).
2. **Internal-Confidence Blindness (HEXCORE Thm 12 / CE-14):** Even when trained on rollout states, internal signals (`max_match`, `norm`, `entropy`, `state_delta`) are isometric on confident wrong attractors.

### 5.2 Theorem 43 & CE-46 `[PROVEN-MATH]`

**Counterexample CE-46:** Exact rational proof constructs $w_{\text{teacher}} = (-1, 0, 5)$ achieving 100% accuracy on teacher states (`-5 < 0` continue, `+5 > 0` halt) that flips sign to `+1/2 > 0` (**premature halt -> ABSTAIN**) on a valid soft rollout state (`max_match = 4, has_edge = 1, norm = 9/10`).

**Theorem 43 (Grounded On-Policy Rollout-Calibrated POMDP Control):**  
Executive control over $\{ \text{CONTINUE}, \text{STOP\_ANSWER}, \text{REVISE}, \text{QUERY\_INFO}, \text{ABSTAIN} \}$ achieves Bayes-optimal bounded regret iff it combines: (1) **grounded structural verifier evidence** (outgoing-edge existence, cycle/conflict detection, terminal certification, residual $r_t$ — hard CE-14 veto preventing `STOP_ANSWER` whenever $r_t > \tau$), (2) **on-policy rollout training** on actual generated trajectories (eliminating exposure bias), and (3) **cost-sensitive Bayes action selection** $a^*(b) = \arg\max_a \mathbb{E}_{z\sim b}[U(a,z)]$. Exact rational utility rises from `-1/5` (teacher-forced or internal-confidence-only) to **`+18/25 = +0.72`**.

### 5.3 Empirical Verification (`exp_v6_3B`, 5 seeds, 5 regimes incl. isometric CE-14) `[EMPIRICAL-SPECIALIZED]`

| Executive Controller | Mean Utility | Complete Episode Acc | False Abstain Rate | CE-14 Safe Rate |
|---|---:|---:|---:|---:|
| `y7_teacher_forced` | +0.351 | 0.600 | **0.489** | 1.000 |
| `internal_conf_only` (rollout, no verifier) | +0.143 | 0.601 | 0.156 | **0.570** |
| **`rollout_grounded_pomdp` (Theorem 43)** | **+0.730** | **1.000** | **0.000** | **1.000** |

**Limitations:** Safety against wrong attractors remains strictly bounded by partial verifier coverage (HEXCORE CE-18); learning grounded partial verifiers in unstructured domains without explicit symbolic invariants remains open `[UNRESOLVED]`.

---

## 6. Effective Parameter Utilization (Law I — Problem 6)

### 6.1 Mathematical Diagnosis (Theorem 39 Part B `[PROVEN-MATH]`)

For a fixed-vocabulary categorical addressing operator $M = \frac{1}{\sqrt{D}}(E W_Q^\top)(E W_K^\top)^\top \in \mathbb{R}^{V \times V}$ with $V = 64$:
- Total function-space dimension is at most **$V^2 = 4{,}096$**; maximum operator rank is **$\min(V, D) = 64$**.
- At Hitchhiker Y8's large width $D = 3091$, parameter count is $P = 65 D + 2 D^2 = 19{,}309{,}477$, creating a **gauge-redundant nullspace of dimension $\ge 19{,}305{,}381$ ($99.9788\%$ functionally redundant!)**.
- Furthermore, Y8's `MultiHeadExecutor` averaged head scores **before** a single softmax, collapsing multi-head routing back into a single rank-$\le 64$ operator!

**Constructive Principle (Functional-Rank Capacity Allocation):**  
Useful capacity scales only when new parameters increase **functional rank** or **expressible operator class**: (1) **independent-softmax multi-relation heads** (each routing distinct semantic relations), (2) **compositional memory/state slots**, or (3) **depth / nonlinear interaction layers** — never redundant factorization width above $V$ on a single bilinear table!

### 6.2 Empirical Verification (`exp_v6_1C`, 5 seeds, 2-relation graph) `[EMPIRICAL-SPECIALIZED]`

| Architecture | Parameters | Effective Functional Rank | Multi-Relation Accuracy |
|---|---:|---:|---:|
| `bloated_single_head` ($D=64$, 1 softmax) | 8,960 | 12 | 0.500 (confounded) |
| **`two_heads` (2 independent softmax heads, $D_h=16$)** | **1,408 (`6.4x` fewer!)** | **24** | **1.000** |

---

## 7. Continual Learning with Finite Capacity (Law IV — Problem 7)

### 7.1 Beyond Freezing & Finite Nullspace Protection (Theorem 44 & CE-47 `[PROVEN-MATH]`)

**Counterexample CE-47 (Nullspace Exhaustion Wall):** Any static orthogonal-subspace protection freezing $r$ dimensions per task in ambient width $d$ has **exact nullspace dimension $0$** after $T = d/r$ tasks (`d=4, r=2 -> 0` free dims after 2 tasks), collapsing late-task plasticity to `0%`.

**Theorem 44 (Shared-Basis Consolidation, Capacity Recovery & Eckart-Young Impossibility Floor):**
1. **Constructive Regime (Shared Semantic Factor Manifold):** When $T \gg d$ tasks share an $r_0$-dimensional latent factor subspace ($r_0 < d$), **Consolidated Shared-Basis Continual Learning (CSB-CL)** expresses each task as compact coordinates $\alpha_t \in \mathbb{R}^{r_0}$ over an incrementally consolidated orthonormal basis $U \in \mathbb{R}^{r_0 \times d}$ plus an orthogonal residual allocated *only* when $\|w_{\perp}\| > \tau$. This:
   - Recovers $d - r_0$ free orthogonal dimensions (exact Q: 6 tasks in $\mathbb{R}^4$ consolidated to rank 2, recovering 2 full free dimensions with `0` error!).
   - Enables **positive forward transfer**: late tasks adapt rapidly inside the low-dimensional learned basis $U$!
2. **Honest Irreducible Conflict Boundary:** When mutually contradictory unlabeled tasks exceed finite capacity, **no** finite-capacity algorithm without external memory can escape the exact lower bound (exact Q: 3 contradictory unlabeled targets $\{+1, -1, +2\}$ have irreducible MSE $= 14/9$; Eckart-Young tail $\sum_{i>d}\sigma_i^2$ bounds orthogonal rank overflow!).

### 7.2 Empirical Verification (`exp_v6_4A`, 5 seeds, 10 tasks in finite `d=12`) `[EMPIRICAL-SPECIALIZED]`

| Method | Avg All 10 Tasks | Early 4 Tasks | Late 6 Tasks | 5-Step Forward Transfer | Final Basis Rank | Free Dims Recovered |
|---|---:|---:|---:|---:|---:|---:|
| `naive_ft` | 0.182 | 0.076 | 0.254 | 0.225 | 1.0/12 | 0.0 |
| `static_freeze` (CE-47) | 0.240 | 0.600 | **0.000** | 0.000 | 12.0/12 | 0.0 |
| **`csb_shared_basis` (Thm 44)** | **0.986** | **0.971** | **0.996** | **0.802** | **9.2/12** | **2.8** |

*Irreducible conflict control (`exp_v6_4A2`):* 16 mutually incompatible isotropic unit tasks compressed into 1 unlabeled vector in $\mathbb{R}^{12}$ yields irreducible MSE $= \mathbf{0.9370}$, confirming the hard capacity floor.

**Limitations:** CSB-CL requires periodic basis consolidation and compact per-task routing/context keys $\alpha_t$; scaling automatic task-key inference without task IDs in deep nonlinear Transformers remains an active research frontier `[UNRESOLVED]`.

---

## 8. Fundamental Principles of Data-Centric Learning (Law II — Problem 8)

### 8.1 Explaining Hitchhiker Y8's `0/192 -> 192/192` Continuous Phase Transition (Theorem 45 & CE-48 `[PROVEN-MATH]`)

**Counterexample CE-48 (Fixed-Dataset Rank Underdetermination):** Repeating a fixed training set whose transition feature matrix has rank $r_{\text{data}} < r_{\text{algo}}$ leaves an $m(m - r_{\text{data}})$-dimensional zero-loss affine subspace. Exact Q witness ($r_{\text{data}}=2 < 4$): shortcut operator $W_{\text{bad}}$ achieves **`0` training error** while suffering **`4` squared error** on unseen orthogonal states (`0%` transfer).

**Theorem 45 (Active Information-Rank Saturation vs Coupon-Collector Bound):**
- Fresh uniform procedural generation visits all $m$ independent operator directions in expected **$m H_m = \Theta(m \log m)$** samples (for $m=8$: exact $761/35 \approx 21.74$).
- **Self-Directed Active Orthogonal / D-Optimal Experience Generation** queries maximally orthogonal directions in $U_{t-1}^\perp$ (and balances Fisher eigenvalues post-saturation), reaching full rank in **exact $m$ samples** (exact speedup $H_8 = 761/280 \approx 2.72\times$, growing unboundedly as $\Theta(\log m)$!).

### 8.2 Empirical Verification (`exp_v6_2B`, 5 seeds, continuous 8D operator, 4-hop transfer) `[EMPIRICAL-SPECIALIZED]`

| Budget $N$ | `fixed_low_rank` (Rank / 4-Hop Acc) | `random_fresh` (Rank / 4-Hop Acc) | **`active_eig` (Rank / 4-Hop Acc)** |
|---:|---:|---:|---:|
| $N=8$ | 3.60/8 (`0.075`) | 4.60/8 (`0.025`) | **8.00/8 (`1.000`)** |
| $N=14$ | 3.40/8 (`0.050`) | 6.00/8 (`0.375`) | **8.00/8 (`1.000`)** |
| $N=24$ | 4.00/8 (`0.125`) | 7.80/8 (`0.825`) | **8.00/8 (`1.000`)** |

*All `fixed_low_rank` runs achieved `train_mse = 0.00000` yet collapsed on 4-hop transfer (`0.050–0.125`), cleanly reproducing Hitchhiker's continuous `0% -> 100%` transition!*

---

## 9. Compositional Cognitive Architecture (Law III — Problem 9)

### 9.1 Why Individually Perfect Modules Collapse Together (Theorem 46 & CE-49 `[PROVEN-MATH]`)

**Counterexample CE-49:** Exact Q proof demonstrates:
1. **Interface Calibration Collapse:** Module A outputs $p_A = (3/5, 2/5)$ (`100%` isolated top-1 accuracy), Module B is trained on clean oracle inputs with threshold $4/5$ (`100%` isolated oracle accuracy), yet naive composition $B(A(x))$ achieves **`0%` accuracy**!
2. **Destructive Joint Gradient Hijack:** On shared parameters with $g_A = (1, 0)$ and $g_B = (-2, 1)$, naive summed gradient has $g_A \cdot (g_A + g_B) = -1 < 0$, actively destroying Module A!

**Theorem 46 (Four Compositional Integration Laws):**  
Modular cognitive architectures preserve individual competence during composition iff they enforce:
1. **On-Policy Rollout Interface Calibration:** Train downstream modules on actual upstream outputs (eliminating $W_1(P_{\text{gen}}, P_{\text{oracle}})$ mismatch).
2. **Scale-Invariant Residual-Delta Coupling** (extending Gen C-V5 `ResidualCompetenceRouter` N07-v5) so fast/high-norm modules cannot starve slow compositional modules.
3. **Conflict-Free Gradient Projection** ($g_B^{\text{safe}} = g_B - \text{proj}_{g_A}(g_B)$ when $g_A \cdot g_B < 0$, ensuring $g_A \cdot g_{\text{total}} \ge \|g_A\|^2 > 0$).
4. **Verified Typed Interface Contracts** (canonical quotient bindings + grounded structural verifiers between stages -> linear error bound $\le \sum_k \epsilon_k$).

### 9.2 Empirical Verification (`exp_v6_3C`, 5 seeds, Reader + Memory + Executor + Controller) `[EMPIRICAL-SPECIALIZED]`

| Pipeline Configuration | Isolated Module Acc | End-to-End Composed Acc |
|---|---:|---:|
| `naive_open_loop_composition` | `0.98–1.00` each | **0.262** (catastrophic collapse) |
| **`contract_verified_composition` (Thm 46)** | `0.98–1.00` each | **0.975** |

---

## 10. Learning to Improve Learning (Law IV — Problem 10)

### 10.1 Genuine Meta-Discovery vs Meta-Overfitting (Theorem 47 & CE-50 `[PROVEN-MATH]`)

**Counterexample CE-50 (Coordinate-Specific Meta-Overfitting):** Fitting per-coordinate step sizes $\alpha = H_{\text{train}}^{-1} = (1, 1/4)$ achieves **exact `0` error** on meta-training, yet on a simple coordinate permutation $H_{\text{test}} = (4, 1)$ its spectral radius jumps to **$\rho = 3 > 1$** (diverging $9\times$ per step!).

**Theorem 47 (Equivariant Scale-Invariant Meta-Generalization + 3-Axis Transfer Certificate):**  
Constraining a meta-learned learning rule to be **(a) coordinate-permutation equivariant**, **(b) width-scale invariant**, and **(c) bounded in step norm** collapses meta-hypothesis complexity from $O(d^2)$ to **$O(1)$** independent of model dimension $d$. Exact Q proof shows an $O(1)$ equivariant secant-normalized rule achieves `0` error on meta-train, permuted meta-test, AND unseen wider dimensions (`d=8`).

To certify genuine improvement in learning capability (rather than hyperparameter tuning or meta-overfitting), any candidate meta-rule must pass an independent **3-Axis Transfer Certificate**:
- **Axis 1:** Unseen task distribution / permuted geometry.
- **Axis 2:** Unseen larger model width ($8\times$ wider).
- **Axis 3:** Unseen harder horizon / ill-conditioning.

### 10.2 Empirical Verification (`exp_v6_4B`, 5 seeds, 3 independent transfer axes) `[EMPIRICAL-SPECIALIZED]`

| Optimizer / Meta-Rule | Meta-Train Loss ($d=16$) | Axis 1: Unseen Task | Axis 2: Unseen Width $d=128$ | Axis 3: Unseen Ill-Cond |
|---|---:|---:|---:|---:|
| `baseline_adam` | 0.11621 | 0.06602 | 0.13274 | 0.02156 |
| `unconstrained_coord_meta` (CE-50) | **0.00000** | **10000.0 (diverges)** | **10000.0 (diverges)** | **10000.0 (diverges)** |
| **`equivariant_bounded_meta` (Thm 47)** | **0.00000** | **0.00699 (`9.4x` < Adam)** | **0.00622 (`21.3x` < Adam)** | **0.00407 (`5.3x` < Adam)** |

**Limitations:** Our controlled verification studies quadratic/convex optimization landscapes and small $O(1)$ equivariant update families; discovering richer non-convex neural meta-optimizers or self-directed curriculum generators that pass the 3-Axis Certificate on large non-convex Transformers remains a high-value open research frontier `[CONJECTURE]` / `[UNRESOLVED]`.

---

## Summary of Unresolved Fundamental Questions for Next-Generation AN-RA

1. **Non-Convex 1B-Scale $\mu$P + SFPE GPU Validation:** Confirm Theorem 39–40 width/depth scaling and zero-drift growth on real GPU Transformers (50M -> 500M -> 1B) with mixed language + compositional reasoning.
2. **Unsupervised Primitive & Verifier Discovery:** Eliminate training-time latent step probes (P3) and engineered symbolic partial verifiers (P5) in open-domain continuous environments.
3. **Continuous Representation-Independent Grounding:** Extend Theorem 42's discrete 1-shot quotient inference to continuous, noisy, natural-language syntax families without an entity regex lexer.
4. **Task-ID-Free Shared-Basis Consolidation at Depth:** Combine CSB-CL (P7) with learned context-key routing across deep nonlinear Transformer layers without external task boundaries.
5. **Non-Convex Equivariant Self-Curriculum & Meta-Optimization:** Certify joint meta-learning of both update rules and active EIG experience generators (P8 + P10) under the 3-Axis Transfer Certificate on real neural reasoning benchmarks.
