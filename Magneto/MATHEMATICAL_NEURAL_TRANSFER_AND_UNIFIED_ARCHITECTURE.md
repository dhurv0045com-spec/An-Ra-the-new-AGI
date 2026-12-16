# Mathematical-to-Neural Transfer & Unified Cognitive Architecture
## Bottlenecks Two & Three (Part IV §12–14 & Part V §15–19)

> **Executable Proof Certificates:** `cert_01` (`M-THM-04`), `cert_02` (`M-THM-05..07`, `M-IMP-01`, `SC-05..07`), `cert_05` (`SC-13..14`, `SC-BRIDGE-02`)

---

## 1. The Nine-Stage Mathematical-to-Neural Transfer Ladder (§12)

A mathematical theorem fails in neural systems whenever any single link in the nine-stage transfer chain breaks. We classify every major HEXCORE/Magneto mechanism across all nine stages so Elendril never mistakes Stage 1 (mathematical existence) for Stage 9 (full integration):

| Mechanism | 1. Math Possibility | 2. Rep Capacity | 3. Identifiability | 4. Trainability | 5. Opt Stability | 6. Sample Eff. | 7. Correct Exec. | 8. Generalization | 9. Backbone Integration | Primary Remaining Bottleneck |
|---|---|---|---|---|---|---|---|---|---|---|
| **Lifted Quotient Operator Recovery (`M-THM-02`)** | Proven | Dual-cone + both $\det=\pm 1$ | Coprime or $\kappa=1$ catalyst | Convex terminal lift (`0` saddles) | High (no BPTT) | $O(d^2)$ or $O(k)$ | Exact (`24/24` $S_4$) | $\forall L \in \mathbb{N}$ | Needs linearizable latent probe | Extending algebraic lift to raw-text Transformer states (`E-DEC-02`) |
| **Projective Delta-Tombstone Memory ($\mathcal{P}_1$, `M-THM-13`)** | Proven | $O(d^2)$ + sparse KV spillover | Direct write/erase cues | Differentiable WY parallel scan | Contractive ($\|A_t\|_2 \le 1$) | $O(1)$ horizon params | `5.55e-16` parity | Arbitrary lag $T$ | Native `HexBlock-v8` residual | Live GPU wall-clock & learned key-orthogonality (`E-DEC-05`) |
| **Factored VoC + Double-Bank CRN ($\mathcal{P}_3$, `M-THM-12`)** | Proven | 2-param crossover + Bellman DP | Variable-stake & 2-class balance | Phase-2 RLVR/GRPO | Unbiased (`0.0` optimism) | $128\times$ vs $P=256$ MLP | `0.13c` / `0.10c` regret | Unseen stakes & costs | Orthogonal head (`M-THM-06`) | Raw byte/BPE price parsing inside S20/S50 (`E-DEC-06`) |
| **CSB-GSNP v2 + Asymmetric SFPE ($\mathcal{P}_4$, `M-THM-07, 09`)** | Proven | Dynamic width up to $k_{\text{eff}}$ | Requires rank check `M-IMP-01` | Asymmetric init (`grad=-3!=0`) | Post-precond projection | Sub-linear $O(kd+Tk)$ | `0.0` exact drift | Multi-task (`93.65%`) | Full-width GLU layers | Large-scale S20/S50 sequence-task continual sweeps (`E-DEC-04`) |

---

## 2. Mathematical Credit Assignment & The Elendril V9.2 Mispaired-Prefix Theorem (`M-THM-04` — `[PROVEN]`)

Elendril V9.2 reported one of the most puzzling empirical findings in AN-RA's history: **both correct prefix supervision AND deliberately mispaired prefix supervision produced strong finite-model results.**

### Theorem `M-THM-04` (Isometric Bijective Prefix-Regularization Equivalence & Three Sharp Falsifiers)
Consider a 2-step finite composition $x = (s_0, A, B) \mapsto p^* = A(s_0) \mapsto y = B(p^*)$ modeled by $h = E(x) \in \mathbb{R}^d$ with readouts $\hat{p} = W_{\text{pref}} h$ and $\hat{y} = W_{\text{term}} h$. Let $\pi : \mathcal{P} \to \mathcal{P}$ be **any permutation (derangement with `0/4` raw agreement!)** of the finite prefix state space, with permutation matrix $\Pi$.

1. **Why Deliberately Mispaired Prefix Supervision Succeeded on IID Finite Models (`[PROVEN]`):**
   - **Exact Mutual-Information Invariance:** $I(h; \pi(p^*)) = I(h; p^*) = H(p^*) = 2$ bits identically.
   - **Exact Representation-Rank Floor:** Achieving zero loss on $\Pi Y_{\text{pref}}$ enforces $\operatorname{rank}(H) \ge |\mathcal{P}| = 4$—**blocking terminal-only shortcut collapse identically to true prefix supervision!**
   - **Exact Linear Realizability & $L_2$-Decay Invariance (`SC-13`):** If $H_{\text{misp}} = \Pi A$, then $W_{\text{term}}^{\text{misp}} = B \Pi^{-1}$ achieves **exact `0` terminal error** on all IID pairs AND has **exact identical weight-decay norm** $\|B \Pi^{-1}\|_F^2 = \|B\|_F^2$!
   - **Verified on 5-Seed Finite Model (`SC-BRIDGE-02`):** Both true prefix supervision and `0/4`-agreement derangement mispairing hit **`1.000`** IID terminal accuracy!

2. **Adversarial Self-Challenge Tightening (`SC-13` — `[PROVEN]`):**
   Does `M-THM-04` hold for *arbitrary* non-isometric bijections under $L_2$ weight decay? **NO!** For $M = \operatorname{diag}(1, 1/10)$, $\|W_{\text{term}} M^{-1}\|_F^2 = 101$ vs $2$ for true/permutation (`50.5x` higher penalty!). Thus exact equivalence under isotropic regularization holds **specifically for isometric/permutation bijections**, not arbitrary invertible distortions.

3. **Three Sharp Falsifiers Separating True Operator Grounding from Bijective Rank Regularization (`[PROVEN]`):**
   - **Falsifier F1 (Non-Bijective 2-to-1 Colliding Mispairing):** Collapsing 4 states into 2 drops $\operatorname{rank}(H)$ to $2 < 4$, imposing a hard IID terminal accuracy ceiling of **`1/2` (`50%`)**.
   - **Falsifier F2 (Weight-Tied Recurrent Depth Extrapolation):** When the learned prefix transition map $\hat{T} = W_{\text{pref}} H$ is unrolled twice ($\hat{T}^2$) without an external decoder conjugating intermediate steps back into canonical coordinates, true prefix supervision achieves **`1.000` (`4/4`)**, while bijective mispairing collapses to **`0/4` (exact algebraic)** / **`0.250` (chance in 5-seed `SC-BRIDGE-02`)**!
   - **Falsifier F3 (Cross-Operator Gauge Collision):** Composing operator $A$ learned under gauge $\Pi_A$ with operator $B$ learned under distinct gauge $\Pi_B \neq \Pi_A$ yields **`0/4` (`0%`)** zero-shot compositional accuracy!

**Core Credit-Assignment Principle (§14):** An auxiliary objective provides genuinely *semantic* (not merely rank-regularizing) credit assignment **if and only if** it constrains the internal state gauge to be **equivariant across shared weight-tied steps and across distinct operators in the bank**.

---

## 3. Minimal Learnable Cognitive Kernel (`MCK-4`) vs. Turing Completeness (`M-THM-05` — `[PROVEN]`)

### Why "Turing Completeness" Is the Wrong Criterion (§16)
Universal computation proves only *representational possibility* with unbounded time/tape and arbitrary hand-crafted programs. An unstructured 2-counter machine or flat lookup table over $n$-bit keys requires $\Omega(2^n)$ table slots or $\Omega(T)$ sequential head scans and has zero gradient structure for associative variable binding or erasure.

### Theorem `M-THM-05` (The Four-Primitive Minimal Learnable Cognitive Kernel `MCK-4`)
All **ten core cognitive primitives** listed in §16 (*representation, variable binding, transformation, composition, retrieval, revision, decision-making, memory, learning, adaptive computation*) arise cleanly from **four algebraically composable, differentiable primitives**:

| Primitive | Exact Equation / Algebraic Structure | Cognitive Functions Unified | Complexity & Guarantee |
|---|---|---|---|
| **$\mathcal{P}_1$: Projective-Tombstone Associative Operator** | $S_t = S_{t-1}(I - \beta_t \hat{k}_t \hat{k}_t^\top) + \beta_t(1 - \tau_t) v_t \hat{k}_t^\top$<br>$c_t = c_{t-1}(I - \beta_t \hat{k}_t \hat{k}_t^\top) + \beta_t(1 - \tau_t) \hat{k}_t^\top$ | Representation, Variable Binding, Memory, Retrieval, Non-Monotonic Revision & Erasure | Exact `0` overwrite ghost, `0` erase residual, `0` presence; $O(d^2)$ params (`256x` smaller than $2^{16}$ LUT), $O(\log T)$ parallel scan! |
| **$\mathcal{P}_2$: Contractive Dual-Cone Operator Bank** | $T \in \Delta_1 \oplus O(d) \oplus \mathcal{B}_{\ell_1}^{\text{signed}}$, executed via associative scan $(A_1, B_1) \circ (A_2, B_2) = (A_1 A_2, B_1 A_2 + B_2)$ + deterministic Voronoi snapping | Transformation, Composition, Parallel & Deep Recurrent Execution | Contractive ($\|A_t\|_2 \le 1$), exact associative scan parity, `0` infinite-horizon drift on deterministic registers (`M-THM-03`) |
| **$\mathcal{P}_3$: Factored Value-of-Computation Gate** | $u_a(h, c) = b_a(h) - \operatorname{softplus}(s) \cdot c$ + Double-Bank CRN / Bellman DP $V(B-c, p')$ | Decision-Making, Operation Selection, Adaptive Halting, Active Querying | Exact Bayes EVPI crossover (`4/5` verified), unbiased advantage estimation, exact stopping depth $t^*$ (`M-THM-12`) |
| **$\mathcal{P}_4$: Rank-Conserving Plasticity (`CSB-GSNP v2` + Asymmetric `SFPE`)** | $\Delta W_{\text{new}} \leftarrow P_{U_{\text{full}}^\perp}(\Delta W_{\text{new}}^{\text{Opt}})$, frozen shared basis + $15\%$ replay, asymmetric expansion $(W_{1,\text{new}} \neq 0, W_{2,\text{new}} = 0)$ | Continual Learning, Knowledge Preservation, Dynamic Architectural Growth | Exact `0` past-task drift post-preconditioning, guaranteed step-1 gradient, sub-linear $O(kd + Tk)$ growth (`M-THM-07, 09`) |

---

## 4. Five-Axis Capability Composition & Compatibility Theory (`M-THM-06` — `[PROVEN]`)

Suppose mechanisms $A$ and $B$ are independently verified. Their joint system $A \oplus B$ preserves both capabilities if and only if five compatibility axes hold simultaneously:

1. **Interface Compatibility:** Shared residual stream dimension & normalized scale (bans X9A Defect #1 bolt-on bottlenecks and Defect #2 post-`log_softmax` RMS amplification).
2. **State Compatibility:** Deterministic symbolic registers (eligible for discrete attractor snapping) are partitioned from continuous epistemic registers (which must remain un-snapped per `SC-16`).
3. **Representation Compatibility:** Common canonical gauge ($\Pi_A = \Pi_B$) across composable operators (`M-THM-04` F3) and multiplicative context-feature gating $h = \sigma(W_g c) \odot \phi(W_u z)$ so task subspaces span the tensor product $\mathcal{C} \otimes \mathcal{Z}$ rather than colliding additively (`Thm V10-4`).
4. **Gradient & Optimizer Compatibility (`M-THM-06`, `SC-05`, `SC-14`):**
   - **Exact Subspace Overlap Leakage Law:** An unprojected rank-1 update along unit direction $u_B$ at angle $\theta$ to protected subspace $u_A$ ($\cos\theta = 3/5$) causes exact squared output drift $\eta^2 \cos^2\theta \|v\|_2^2 = \mathbf{36/25}$.
   - **Exact Value-Supervision Conflict (Explaining Elendril Failure #2):** When Task-A gradient $g_A = [1, 0]$ conflicts with Value gradient $g_V = [-3/5, 4/5]$ ($\cos = -3/5 < 0$), joint step $g_A + 2 g_V$ has negative alignment **`-1/5`** with Task A (actively damaging Task A!). Projecting $g_V$ onto $g_A^\perp$ yields **`+1`** alignment on Task A AND **`+17/25`** positive descent on Value simultaneously!
   - **Post-Preconditioning Conservation (`SC-05`):** Even when $\langle u_A, g \rangle = 0$ identically, diagonal Adam $D = \operatorname{diag}(1, 4)$ rotates $D g$ into exact leakage **`36/25`** unless nullspace projection is applied **after** optimizer preconditioning (`0` leak!).
   - **Multi-Layer Protection (`SC-14`):** Zeroing $\Delta W_2$ on $U_2$ fails (`drift = 2`) if Layer-1 $W_1$ shifts unprotected; therefore **every** non-frozen layer requires nullspace or frozen-basis protection.
5. **Resource Compatibility:** Total occupied consolidated rank $k_{\text{eff}} \le d$ (`M-THM-09`) and total compute budget within the positive-VoC regime (`M-THM-12`).

---

## 5. Unified Function-Preserving Growth + Subsequent Learnability (`M-THM-07` & `M-IMP-01` — `[PROVEN]`)

An expansion $d \to d + \Delta d$ is scientifically useful **only if** it satisfies preservation at $t=0$, plasticity at $t=1$, and retention at $t > 1$ simultaneously:

1. **Exact $t=0$ Preservation:** Setting $W_{2,\text{new}} = 0$ guarantees $\max_x \|f_{\text{exp}}(x) - f_{\text{base}}(x)\| = \mathbf{0}$ identically (`M-THM-07`).
2. **Necessary Asymmetry for Step-1 Learnability (`SC-06`):** Initializing *both* $W_{1,\text{new}} = 0$ and $W_{2,\text{new}} = 0$ creates a permanent dead saddle ($\nabla_{W_{1,\text{new}}} = 0$ AND $\nabla_{W_{2,\text{new}}} = 0$ forever!). Initializing **$W_{1,\text{new}}$ full-rank orthogonal to $W_1$** and **$W_{2,\text{new}} = 0$** yields exact `0` drift at $t=0$ AND strictly non-zero step-1 gradient $\nabla_{W_{2,\text{new}}} = R(W_{1,\text{new}} X)^\top = \mathbf{-3} \neq 0$, solving Task 1 in 1 step while retaining Task 0 identically!
3. **Retention Under $t > 0$ Optimization (`SC-07`):** If $W_{1,\text{new}}$ is non-orthogonal to past inputs $X_{\text{past}}$, naive updates leak exact drift **`+3`** onto Task 0; rebuilding the nullspace basis $U_{\text{full}}$ over the **full post-expansion activations** eliminates this leak identically (**`0` drift**!).
4. **Sharp Impossibility Boundary — When Expansion CANNOT Help (`M-IMP-01` — `[PROVEN]`):** Whenever residual error lies inside the observational equivalence kernel $\ker(\Phi_{\mathcal{D}})$ (e.g., identical input features with contradictory targets $y = \pm 1$), expanding $d \to \infty$ leaves irreducible Bayes risk floor **`1`** completely unchanged! **Rule:** Always run identifiability audit (`K-1.1`) before triggering `SFPE` expansion.

---

## 6. Unifying Mathematical Invariants Across Cognition (§19)

Rather than invoking decorative category-theoretic metaphors, four **concrete operational invariants** unify cognition, memory, reasoning, and learning across `MCK-4`:
1. **Idempotent Contraction Invariant ($A^2 = A$ or $\|A\|_2 \le 1$):** Unifies memory erasure/overwriting (`PDTAM`: $A_t = I - \hat{k}_t \hat{k}_t^\top$), long-horizon execution (`M-THM-03`), and nullspace projection (`P_\perp^2 = P_\perp` in `M-THM-06`). **Memory revision, safe execution, and forgetting prevention are literally the same algebraic operator: orthogonal/contractive projection!**
2. **Semigroup Associativity Invariant:** Enables $O(\log T)$ parallel scan execution for both working memory ($\mathcal{P}_1$) and operator composition ($\mathcal{P}_2$).
3. **Canonical Quotient Gauge Invariant:** Unifies semantic credit assignment (`M-THM-04`), positive forward transfer (`M-THM-08`), and zero-shot representation transfer (`M-THM-10`).
4. **Conservation of Information / Rank Invariant:** Unifies finite-capacity continual learning (`M-THM-09`, `M-IMP-02`), total-resource parameter efficiency (`M-THM-14`, `M-IMP-05`), and causal certification (`M-THM-15`, `M-IMP-06`).
