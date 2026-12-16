# Theory of Reusable Computational Knowledge, Operator Learnability & Compositional Stability
## Bottleneck One (Part III, §6–11)

> **Executable Proof Certificate:** `Magneto/certificates/cert_01_computational_knowledge_and_learnability.py` & `cert_05_adversarial_self_challenge_and_neural_bridge.py` (`M-THM-01..03`, `SC-01..03`, `SC-12`, `SC-16`, `SC-BRIDGE-01`)

---

## 1. Formal Theory of Computational Knowledge (`M-THM-01` — `[PROVEN]`)

### Definition 1.1 (Operational Knowledge via Forward Sample-Compression Gain)
Let $\mathcal{S}$ be a finite or structured state space, $\mathcal{F} = \{f_1, \dots, f_k\}$ a family of primitive transformations $f_i : \mathcal{S} \to \mathcal{S}$, and $\mathcal{W}_L = \{f_{i_L} \circ \dots \circ f_{i_1}\}$ the family of $k^L$ depth-$L$ compositions. A system with internal state/representation $\mathcal{K}$ possesses **computational knowledge** of $\mathcal{F}$ to the extent that $\mathcal{K}$ achieves strictly positive **Forward Sample-Compression Gain** on unseen compositions $w \in \mathcal{W}_L \setminus \mathcal{D}_{\text{train}}$:
$$\Delta m(\mathcal{K}; \mathcal{W}_L) \;:=\; m_{\text{LUT}}(\mathcal{W}_L) - m(\mathcal{W}_L \mid \mathcal{K}) \;>\; 0,$$
where $m_{\text{LUT}}(\mathcal{W}_L) = |\mathcal{S}| \cdot k^L$ is the sample complexity of learning every word in $\mathcal{W}_L$ as an unrelated input-output table.

### Theorem `M-THM-01` (Exact Five-Level Hierarchy of Computational Knowledge)
Computational systems partition strictly into five mathematically distinguishable levels (verified exactly on $S_4$, $|\mathcal{S}| = 4$, $k = 4$, $L = 6$):

| Level | Formal Object | Description Entries ($|\mathcal{S}|=4, k=4, L=6$) | Compression vs LUT | Unseen Depth $L+1$ Behavior | Unseen Composition Transfer |
|---|---|---:|---:|---|---|
| **L0: Memorized LUT** | Tabulated pairs $(w, s) \mapsto w(s)$ | $16{,}384$ | $1\times$ | Undefined / chance (`0%`) | `0` unseen words solved |
| **L1: Terminal Functional Approximator** | Fits $h(s) = T^{L_0}(s)$ at fixed $L_0$ | $O(|\mathcal{S}|)$ | — | Fails (`SC-01`: involution $T_1 = (1,0,3,2)$ matches $I$ `4/4` at $L=2$, **`0/4` at $L=3$**!) | Zero reuse outside $L_0$ |
| **L2: Reusable Single Operator** | Canonical transition map $T$ on $\mathcal{S}$ | $4$ | — | Exact for **all** $L \in \mathbb{N}$ | Single monogenic semigroup $\langle T \rangle$ |
| **L3: Compositional Operator Bank** | Bank $\{f_1, \dots, f_k\}$ in shared gauge | $16$ | **$1{,}024\times$** | Exact for **all** $L \in \mathbb{N}$ | **$4{,}092$ zero-shot unseen compositions** |
| **L4: Algorithmic Generating Basis** | Minimal generators $G = \{g_1, \dots, g_g\}$ with $\langle G \rangle \supseteq \mathcal{F}$ | $8$ ($g=2$ generates all $24$ ops of $S_4$ in max word length $6$) | **$2{,}048\times$** | Exact for **all** $L \in \mathbb{N}$ | Generates entire group $S_4$ from $2$ primitives |

**Key Structural Principle:** Computational knowledge is *not* merely low IID test loss—it is **canonical algebraic factorization that compresses the description length and future sample complexity of an exponentially larger compositional family by factor $k^{L-1}$** (honestly traded against $O(L)$ sequential execution steps, see `M-THM-14`).

---

## 2. Operator Acquisition & Sample-Complexity Conditions (§7)

Consider acquiring $\mathcal{F} = \{f_1, \dots, f_k\}$ from observations:
1. **Terminal Observations Alone — Necessary & Sufficient Identifiability:**
   - **Invertible / Group Operators ($f \in GL(d)$ or $S_n$):** Recoverable with **ZERO** $L=1$ labels and **ZERO** intermediate-state labels **if and only if** observed at coprime depths $\gcd(a, b) = 1$ (e.g., $L = 2, 3$; `Thm 49`: `0/24` collisions in $S_4$, vs `12` collisions for non-coprime $L = 3, 6$).
   - **Non-Invertible / Absorbing Semigroups ($T$ singular):** Unidentifiable from monogenic terminal powers $T^L$ ($L \ge 2$) (`CE-52`), **but** uniquely recoverable with ZERO $L=1$ labels whenever composed with an **orthogonal invertible catalyst** $G$ observed at coprime depths (`Thm 55`: $G = (G^a)^u (G^b)^v$, $T = G^{-k} (G^k T)$).
   - **Purely Singular Absorbing Alphabets (`CE-58`):** Algebraically impossible from $L \ge 2$ words alone; **at least one intermediate-state or $L=1$ observation is mathematically necessary.**
2. **Minimum Information & Sample Complexity:**
   - Pinning one discrete operator $T \in S_n$ in known canonical coordinates requires $\lceil \log_2(n!) / \log_2 n \rceil \le n - 1$ distinct input-output transitions (in $S_4$, $3$ inputs uniquely pin the $4$-th).
   - Pinning a general linear operator $T \in \mathbb{R}^{d \times d}$ from full-rank probes requires exactly $d$ linearly independent input vectors ($d^2$ scalar constraints), or $O(r d)$ when $\operatorname{rank}(T) = r$, or $O(k)$ when $T \in \operatorname{span}(B_1, \dots, B_k)$ (`M-THM-08`).

---

## 3. Solving the Identifiability-to-Learnability Gap (`M-THM-02` — `[PROVEN]` & `SC-BRIDGE-01`)

Elendril V9.2 demonstrated a critical mystery: **even when an operator is mathematically identifiable from catalyst/coprime data, gradient-based neural learning fails to recover it — and a bound operator architecture did not beat an unconstrained one.**

### Theorem `M-THM-02` (Exact Obstructions & The Convex Lifted Quotient Bridge)
Let $T \in O(d)$ (e.g., an odd permutation $T = (1, 2, 3, 0) \in S_4$, $\det(T) = -1$) be uniquely identified by $(P_2, P_3) = (T^2, T^3)$.

#### Part A — Why Direct Gradient Descent Fails on Identifiable Objectives (`[PROVEN]`)
Minimizing the direct compositional pull-back loss $\mathcal{L}(W) = \frac{1}{2}\|W^2 - P_2\|_F^2 + \frac{1}{2}\|W^3 - P_3\|_F^2$ admits:
1. **An exact higher-order stationary saddle at the origin $W = 0$:** $\nabla \mathcal{L}(0) = 0$ identically while $\mathcal{L}(0) = 4 > 0$. Near standard small neural initializations ($\|W_0\| \ll 1$), gradients scale as $O(\|W_0\|)$, creating severe plateau trapping (`SC-BRIDGE-01`: 5-seed small-init GD stalls at Frobenius error$^2 = \mathbf{5.0965}$).
2. **Exact non-zero spurious critical points:** Even for $d = 2$ flip $T_2 = \begin{pmatrix}0&1\\1&0\end{pmatrix}$, the rank-1 projection $W_{\text{proj}} = \begin{pmatrix}1/2&1/2\\1/2&1/2\end{pmatrix}$ satisfies $W_{\text{proj}}^2 = W_{\text{proj}}^3 = W_{\text{proj}}$ and yields exact **$\nabla \mathcal{L}(W_{\text{proj}}) = 0$** at strictly positive loss **$\mathcal{L}(W_{\text{proj}}) = 1 > 0$**!

#### Part B — Why Bound Operator Architectures Fail to Beat Unconstrained Ones (`[PROVEN]`)
Constraining $W \in O(d)$ splits the parameter manifold into **two topologically disconnected components**: $SO(d)$ ($\det = +1$) and $O^-(d)$ ($\det = -1$).
- For any $W \in SO(d)$ and any target $T \in O^-(d)$ (all odd permutations, including every even-length cycle!), the product $M = W^\top T \in O^-(d)$ necessarily has at least one eigenvalue equal to $-1$, enforcing the **exact global error floor**:
  $$\min_{W \in SO(d)} \|W - T\|_F^2 \;=\; \min_{M \in O^-(d)} \|I - M\|_F^2 \;\ge\; |1 - (-1)|^2 \;=\; 4.$$
- Verified exhaustively across all 12 even permutations $A_4 \subset SO(4)$ (`min = 4`) and in 5-seed `SC-BRIDGE-01` where **bound $SO(4)$ GD stalled at MSE `10.7749`—more than $2\times$ WORSE than unconstrained GD (`5.0965`)**, because unconstrained matrices can smoothly tunnel through $\det(W) = 0$!

#### Part C — Constructive Solution: Convex Lifted Quotient Recovery (`[PROVEN]`)
Do **not** optimize $W$ through the degree-$2L$ polynomial $W^L$. Instead, **lift** the optimization to convex terminal operators and apply algebraic quotient extraction on the operator manifold:
1. **Stage 1 (Strictly Convex Terminal Fit):** Independently minimize convex quadratic/CE losses for terminal maps $\hat{P}_a \approx G^a$, $\hat{P}_b \approx G^b$ ($\gcd(a,b)=1$, $ua + vb = 1$), and (for non-invertible $T$) $\hat{P}_{G^k T} \approx G^k T$. Every local minimum is globally optimal; zero saddles, zero homotopy barriers.
2. **Stage 2 (Algebraic Quotient Extraction):** Compute $\hat{G} = \hat{P}_a^u \hat{P}_b^v$ (for orthogonal $G$ with $(a,b)=(2,3)$, simply $\hat{G} = \hat{P}_3 \hat{P}_2^\top$) and $\hat{T} = \hat{G}^{-k} \hat{P}_{G^k T}$, followed by retraction onto the domain cone ($\Delta_1$ or $O(d)$ across *both* determinant parities!).
- **Verified Exact Result:** `24/24` exact recovery on $S_4$, exact `0` error on rank-2 singular absorbing semigroup $T_{\text{sing}}$, and **`0.000000` error on 5/5 seeds** in `SC-BRIDGE-01` (vs `5.10` unconstrained GD and `10.77` bound $SO(4)$)!

#### Adversarial Self-Challenge Tightening (`SC-02`, `SC-12` — `[PROVEN]`)
What if catalyst $G$ is invertible but ill-conditioned ($\kappa(G) > 1$)? By `SC-02` and `SC-12`, measurement noise $\sigma$ on $\hat{P}_{G^k T}$ is amplified by $\kappa(G)^k$ (`64x` amplitude / `4096x` squared error at $\kappa = 4, k = 3$!).  
**Mandatory Assumption Added to `M-THM-02`:** Reliable noisy neural catalyst recovery **requires an orthogonal/permutation catalyst ($\kappa(G) = 1$)**, which guarantees exact $1\times$ noise amplification at every depth $k$.

### The Full Five-Link Bridge (§8)
$$\underbrace{\text{Identifiability}}_{\gcd(a,b)=1 \text{ or } \kappa(G)=1 \text{ catalyst}} \;\xrightarrow{\text{canonical gauge}}\; \underbrace{\text{Representability}}_{\text{both }\det=\pm 1\text{ / dual-cone}} \;\xrightarrow{\text{convex lifting}}\; \underbrace{\text{Optimization}}_{\text{0 saddles on }\hat{P}_a,\hat{P}_b} \;\xrightarrow{\text{quotient inversion}}\; \underbrace{\text{Acquisition}}_{\hat{T}=\hat{G}^{-k}\hat{P}_{G^k T}} \;\xrightarrow{\text{contractive + attractor}}\; \underbrace{\text{Generalization}}_{\forall L \in \mathbb{N}}.$$

---

## 4. Operator-Manifold Geometry & Shortcuts to Reusable Computation (§9–10)

Ordinary parameter-space optimization is structurally blind to algebraic invariants. Three proven shortcuts bypass brute-force operator learning:
1. **Generating-Basis Factorization (`M-THM-01`):** Learning $g=2$ generators of $S_4$ ($8$ entries) unlocks all $24$ group operations and $4{,}092$ unseen depth-6 words without learning each operator independently.
2. **Convex Lifting + Polar/Simplex Retraction (`M-THM-02`):** Optimize in unconstrained Euclidean operator space (tunneling freely across $\det = 0$), then retract onto the task-matched cone ($\Delta_1$ for discrete merges, $O(d)$ for reversible rotations/permutations, signed $\ell_1$ for signed merges).
3. **Canonical Coordinate Pinning (`M-THM-08`):** Pinning the shared encoder $E$ once on early tasks turns every subsequent operator acquisition from a non-convex bilinear problem into strongly convex linear regression in the operator manifold (`SC-BRIDGE-03`: `2.27x` step speedup, `8x` sample reduction inside a rank-2 shared span).

---

## 5. Sharp Compositional Error Bounds & Infinite-Horizon Error Correction (`M-THM-03` — `[PROVEN]`)

Suppose a learner acquires an approximate operator $\hat{T}$ with single-step error $\|\hat{T} - T\| \le \varepsilon$. Repeated composition over horizon $L$ falls into **exactly four mathematical regimes** (verified in exact $\mathbb{Q}$ in `cert_01`, $\varepsilon = 1/20$, $L = 20$):

| Regime | Algebraic Condition on $T$ | Exact Error Growth Over Depth $L$ | Verified Rational Witness ($L=20, \varepsilon=1/20$) | Long-Horizon Reliability |
|---|---|---|---|---|
| **1. Expansive** | $\sigma_{\max}(T) = \sigma > 1$ | $\le \varepsilon \dfrac{\sigma^L - 1}{\sigma - 1}$ (exponential blowup) | `2.86375` at $\sigma = 11/10$ | Catastrophic explosion |
| **2. Non-Normal Jordan** | $\rho(T) = 1$, Jordan block $J_m(1)$ ($m \ge 2$) | $\|J_2(1)^L\|_F^2 = 2 + L^2$ ($\Theta(L^{m-1})$ drift!) | `402` (`||J^20||_F^2`) despite $\rho = 1$! | Spectral radius $\le 1$ is **insufficient**! |
| **3. Contractive / Normal** | $\|T\|_2 \le \gamma \le 1$ | Isometric ($\gamma=1$): $\le L\varepsilon$; Strictly contractive ($\gamma<1$): $\le \dfrac{\varepsilon}{1 - \gamma}$ | Isometric: `1`; Contractive ($\gamma=4/5$): **`1/4` for all $L$** | Bounded, **but** soft states still mix to uniform (`margin = 1.867e-4` at $L=60$!) |
| **4. Discrete-Attractor Error-Correcting** | Discrete state code with Voronoi margin $\Delta > 0$ AND $\|\hat{T}x - Tx\|_\infty < \Delta/2$ | **EXACT `0` ERROR FOR ALL $L \in \mathbb{N}$!** | **`0` error at $L = 200$** (vs `1.867e-4` soft decay at $L=60$); exact failure at $\varepsilon > \Delta/2$ (`SC-03`) | **Exact infinite-horizon reliability!** |

### Critical Self-Challenge Boundary (`SC-16` — `[PROVEN]`)
**NEVER apply discrete Voronoi attractor snapping to epistemic/probabilistic belief states!** In `SC-16`, on a genuinely stochastic world with posterior $p(A) = 3/5$, reward $\pm 1$, abstain $+3/10$, snapping $p \mapsto [1, 0]$ destroys calibrated abstention and incurs exact Bayes regret **`1/10`**.  
**Architectural Law:** Apply discrete attractor sharpening **exclusively to deterministic symbolic state registers** (e.g., pointer/register slots), while keeping **epistemic belief registers continuous and calibrated** for `FactoredVoC` decision-making (`M-THM-12`).
