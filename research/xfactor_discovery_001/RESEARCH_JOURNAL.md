# AN-RA X-Factor — Autonomous Scientific Discovery 001: Research Journal (Cycle 1)

**Branch:** `anra-hexcore`  
**Package:** `research/xfactor_discovery_001/`  
**Verified Results:** `research/xfactor_discovery_001/state/cycle1_results.json`  
**Independent Verification:** `research/xfactor_discovery_001/state/codex_verification_report.json` (`overall_passed: true`, exit code `0`)

---

## 1. Scientific Framing: Initial Question & Refined Fundamental Question

### Initial Question
> *How can a computational system transform limited experience into reusable internal operations that can be composed to solve unfamiliar problems without requiring retraining for every new combination?*

### Refined Fundamental Question (Discovered Coupling Principle)
> **Hidden-Intermediate Compositional Operator Identification (HICOI) & Architecture–Algorithm–Algebra Coupling:**  
> When a system learns reusable operators $\{\hat{M}_a\}_{a \in \Sigma}$ from input-output compositions $(x, w, T_w(x))$ *without* observing intermediate states, **data algebra, architectural parameterization, and learning-algorithm regularization form a rigidly coupled triad**:
> 1. Eliminating spurious algebraic equivalence classes (*gauges*) by tightening the architecture (`A2` linear $\to$ `A3` simplex) can collapse **optimization reachability ($R_{\text{opt}}$)** by creating non-convex saddle traps.
> 2. Conversely, leaving the architecture unconstrained (`A2`) yields high $R_{\text{opt}}$ on uniform-length training but exposes exact continuous and torsion gauge symmetries where standard gradient regularizers (L2 weight decay, small-init GD) select **length-shrinking** or **rank-collapsed** gauges that silently break unseen lengths and unseen compositions.
> 3. **Even if both continuous scale and sign gauges are completely removed**, identifiability still depends on the **$g$-torsion of the ambient commutant** in $\operatorname{Sym}(X)$ (not the abstract group center $Z(G)$!) and on **kernel-image separation** across non-invertible primitives.

We built **HEXCORE-CCGA** (Compositional Coupling & Gauge Analyzer) to diagnose all four axes simultaneously on any $(\mathcal{M}, \mathcal{D}, \mathcal{A}, \mathcal{L})$ configuration:
- **$I_{\text{alg}}$**: Data-algebraic identifiability (Augmented Parikh Smith Normal Form, ambient commutant $g$-torsion, kernel-image coverage/separation, exact discrete version-space size $|\mathcal{V}_{\text{disc}}|$).
- **$G_{\text{spurious}}$**: Architectural spurious gauge freedom (continuous nullity + discrete SNF torsion order).
- **$R_{\text{opt}}$**: Optimization reachability (fraction of seeds converging to `train_acc == 1.0` and `train_mse < 0.08`).
- **$S_{\text{gauge}}$**: Gauge alignment given convergence (unseen-pair accuracy, length-3/4 accuracy, singular-value preservation $\sigma_{\min}(\hat{M}_a)$, and output amplitude preservation).

---

## 2. Epistemic Taxonomy (Strict Separation of Claims)

| Category | Claims in Cycle 1 |
|---|---|
| **Established Literature** | Angluin's $L^*$ active automaton learning (1987); spectral weighted finite automaton (WFA) / Hankel rank methods (Hsu, Kakade & Zhang 2012; Balle et al. 2014); balanced singular-value / nuclear-norm implicit bias in deep linear matrix factorization (Du et al. 2018; Arora et al. 2019); compositional identifiability via equivariance/factorizability (Wiedemer et al. 2023/2024; Lippl & Stachenfeld 2024); Cayley's centralizer theorem ($C_{\operatorname{Sym}(G)}(\lambda(G)) = \rho(G)$). |
| **New Mathematical Proofs** | **Theorem 1** (Augmented Parikh-SNF scale nullity & $\mathbb{Z}$-torsion sign/root-of-unity gauge obstruction); **Theorem 2** (Closed-form weight-decay operator shrinkage law $\gamma^* = (L/k)^{1/(L+2)}$); **Theorem 3** (Balanced factorization rank-collapse sabotage of invertible primitives paired with rank-deficient projections); **Theorem 4** (Representation-dependent ambient commutant $g$-torsion obstruction, including the Cayley regular-representation corollary showing $Z(G)=\{e\}$ is insufficient). |
| **Finite Exhaustive Verifications** | Unimodular SNF identity $U A V = S$ ($|\det U|=|\det V|=1$); exact discrete CSP version-space counts on all 6 finite environments (`state_size` $\in \{3,4,6\}$); exhaustive $n!$ permutation centralizer & 2-torsion verification (`c4_cycle`, `s3_natural`, `s3_regular`, `s4_natural`); exact rank-3 bound on $M_b M_a$ (`mixed_group_proj`). |
| **Empirical Observations** | Multi-seed training runs of `A1`–`A6` across 6 environment-split pairs; architecture–algorithm coupling reversal between `s4_natural:fixed_length2` and `s4_natural:unimodular_anchored`; empirical confirmation of $\gamma^*$ within $0.58\%$ across $k \in \{2,3,4,6\}$; rank-collapse and zero-retraining inference curves (`m = 1..3`). |
| **Constructive Counterexamples** | **CE-1** through **CE-6**, including **CE-6** which deliberately falsifies our own smooth-to-simplex homotopy mechanism (`A4_homotopy_modular`) under $-I$ basin capture, $C_4$ centralizer ambiguity, and `KI=False` kernel masking. |
| **Conjectures & Unresolved Questions** | **Conjecture 1** (SNF-coset canonicalization before homotopy restores $R_{\text{opt}} \approx 1$ on anchored unimodular splits); **Cycle 2 Open Questions** (Section 8). |

---

## 3. Exact Mathematical Results (Theorems 1–4)

### Theorem 1 — Augmented Parikh-SNF Scale-and-Sign Gauge Obstruction *(Proven)*
Let $W_{\text{train}} \subset \Sigma^*$ be the training words over $|\Sigma|=k$. Define the Parikh count matrix $C \in \mathbb{Z}^{|W_{\text{train}}| \times k}$ ($C_{w,a} = \#_a(w)$) and, when encoder/decoder $E, D$ are also learned, the augmented matrix $\tilde{C} = [\mathbf{1} \mid C] \in \mathbb{Z}^{|W_{\text{train}}| \times (k+1)}$. Let $S = U A V$ be the Smith Normal Form over $\mathbb{Z}$ with invariant factors $(d_1, \dots, d_r)$.
1. **Continuous Scale Gauge:** If $\operatorname{rank}_{\mathbb{Q}}(A) < \text{cols}(A)$, every $\mathbf{v} \in \ker_{\mathbb{Q}}(A) \setminus \{0\}$ generates a continuous one-parameter family $(M_a \mapsto \alpha^{v_a} M_a)$ (and $E, D$ scaling $\alpha^{v_0}$ when augmented) that preserves **100% of training outputs** for all $\alpha \in \mathbb{R}_{>0}$, while diverging exponentially on any unseen word $w'$ with $\langle \mathbf{c}(w'), \mathbf{v} \rangle \ne 0$.
2. **Discrete Torsion / Sign Gauge:** Even when $\operatorname{rank}_{\mathbb{Q}}(A) = \text{cols}(A)$ (zero continuous scale freedom), for every invariant factor $d_i > 1$, column $i$ of $V$ yields an integer vector $\mathbf{u}$ satisfying $A \mathbf{u} \equiv \mathbf{0} \pmod{d_i}$ and $\mathbf{u} \not\equiv \mathbf{0} \pmod{d_i}$. Whenever $2 \mid d_i$, the sign flip $M_a \mapsto (-1)^{u_a} M_a$ preserves **100% of training outputs** while negating outputs on unseen parity words.
- *Verified in `independent_verifier.py` (`theorem1_parikh_snf`):* On `s4_natural:fixed_length2`, `SNF_fixed = [1, 1, 2]` with witness $\mathbf{u}=[-1, 1, 1]$ (even on all length-2 words, odd on all length-3 words); with learned $E,D$, `nullity = 1` with witness `[-2, 1, 1, 1]`. Adding a single length-1 anchor (`unimodular_anchored`) reduces SNF to `[1, 1, 1]` (fixed $E,D$) and `[1, 1, 1, 1]` (learned $E,D$).

### Theorem 2 — Exact Weight-Decay Length-Shrinkage Law *(Proven + Verified to 0.58%)*
Suppose $k$ permutation primitives ($E=D=I_n$ true baseline, $\|T_a\|_F^2 = n$) are trained with learned $E, D$ on uniform-length-$L$ words under $\mathcal{L}_{\lambda} = \text{MSE} + \frac{\lambda}{2}(\|E\|_F^2 + \|D\|_F^2 + \sum_{a=1}^k \|M_a\|_F^2)$ in the small-$\lambda$ regime ($\text{MSE} \to 0$). Along the scale-gauge manifold $M_a = \gamma T_a$, $E = \beta I_n$, $D = \beta I_n$ with $\beta^2 \gamma^L = 1$ ($\beta = \gamma^{-L/2}$), minimizing total Frobenius penalty $F(\gamma) = n(2 \gamma^{-L} + k \gamma^2)$ yields:
$$F'(\gamma) = 2n\left(-L \gamma^{-L-1} + k \gamma\right) = 0 \implies \gamma^* = \left(\frac{L}{k}\right)^{\frac{1}{L+2}}, \qquad \beta^* = (\gamma^*)^{-L/2},$$
with $F''(\gamma^*) = 2n(L(L+1)(\gamma^*)^{-L-2} + k) > 0$ (strict convex minimum in $\gamma > 0$).  
**Consequence:** Whenever vocabulary size $k > L$, L2 weight decay **deterministically shrinks every reusable operator** ($\gamma^* < 1$) and inflates the boundary encoder/decoder ($\beta^* > 1$), forcing output vector amplitude on unseen length $L' > L$ to collapse exponentially as $(\gamma^*)^{L'-L}$.

### Theorem 3 — Nuclear-Norm / Balanced Rank-Collapse Sabotage *(Proven + Verified)*
Let $T_a$ be an invertible bijection ($\operatorname{rank}=n$) and $T_b$ a projection ($\operatorname{rank}=r < n$). If $a$ appears in training only in composition $T_b \circ T_a$ (so target matrix $P = M_b M_a$ has rank $r$), then L2 weight decay (minimizing $\frac{1}{2}(\|M_a\|_F^2 + \|M_b\|_F^2)$ subject to $M_b M_a = P$) forces balanced singular values $\sigma_i(M_a) = \sigma_i(M_b) = \sqrt{\sigma_i(P)}$; hence $\sigma_j(M_a) = 0$ for all $j > r$, destroying $M_a$ on $\ker(T_b)$ even though $T_a$ is bijective. On `mixed_group_proj`, exact rational rank of $M_b M_a$ is `3` (singular values $[\sqrt{2}, 1, 1, 0]$).

### Theorem 4 — Ambient Commutant $g$-Torsion & Cayley Regular-Representation Corollary *(Proven + Exhaustively Verified)*
Even in column-stochastic/discrete architectures (`A3`, `A4`, `A5`, `A6`) that eliminate continuous scale and $-I$ sign gauges:
1. If training compositions have length GCD $g = \gcd\{|w| : w \in W_{\text{train}}\}$, any permutation $Z \in C_{\operatorname{Sym}(X)}(\mathcal{M})$ with $Z^g = \mathrm{id}$ generates a valid alternative operator tuple $T'_a = Z \circ T_a$ matching 100% of training data while diverging on words of length $\not\equiv 0 \pmod g$.
2. **Cayley Regular-Representation Corollary (Discovered & Corrected During Execution):** Identifiability depends on the **ambient centralizer** $C_{\operatorname{Sym}(X)}(\mathcal{M})$, **not** the abstract group center $Z(G)$. By Cayley's theorem, for the left regular representation $\lambda(G) \le \operatorname{Sym}(G)$, $C_{\operatorname{Sym}(G)}(\lambda(G)) = \rho(G) \cong G$. Thus two systems realizing the **exact same non-abelian group $S_3$** ($Z(S_3) = \{e\}$) exhibit opposite length-2 identifiability:
   - `s3_natural` ($n=3$): $|C_{S_3}| = 1$, 2-torsion $= 1$ $\implies$ **uniquely identifiable** (`|VS| = 1`).
   - `s3_regular` ($n=6$): $|C_{S_6}| = 6$, 2-torsion $= 4$ $\implies$ **4-fold non-identifiable** (`|VS| = 4`), with 3/4 valid models scoring `0.0` on length 3!

---

## 4. Phase 1: HEXCORE-CCGA Algebraic Audit

| Environment | Split | Cols | Rank (ED/Fixed) | SNF (Fixed ED) | Nullity (ED) | $|C_{S_n}|$ ($g$-tor) | KI OK? | $|\mathcal{V}_{\text{disc}}|$ | Min Dist. Word $w^*$ |
|---|---|---|---|---|---|---|---|---|---|
| `c4_cycle` | `fixed_length2` | 3 / 2 | 2 / 2 | `[1, 2]` | 1 | 4 (**2**) | True | **2** | `['a']` (len 1) |
| `c4_cycle` | `unimodular_anchored` | 3 / 2 | 3 / 2 | `[1, 1]` | 0 | 4 (1) | True | **1** | — |
| `s3_natural` | `fixed_length2` | 4 / 3 | 3 / 3 | `[1, 1, 2]` | 1 | 1 (1) | True | **1** | — |
| `s3_regular` | `fixed_length2` | 4 / 3 | 3 / 3 | `[1, 1, 2]` | 1 | 6 (**4**) | True | **4** | `['a']` (len 1) |
| `s4_natural` | `fixed_length2` | 4 / 3 | 3 / 3 | `[1, 1, 2]` | 1 | 1 (1) | True | **1** | — |
| `s4_natural` | `unimodular_anchored` | 4 / 3 | 4 / 3 | `[1, 1, 1]` | 0 | 1 (1) | True | **1** | — |
| `aperiodic_monoid` | `fixed_length2` | 4 / 3 | 3 / 3 | `[1, 1, 2]` | 1 | 1 (1) | True | **1** | — |
| `aperiodic_monoid` | `unimodular_anchored` | 4 / 3 | 4 / 3 | `[1, 1, 1]` | 0 | 1 (1) | True | **1** | — |
| `mixed_group_proj` | `sabotage_mixed` | 4 / 3 | 4 / 3 | `[1, 1, 1]` | 0 | 1 (1) | **False** | **4** | `['a']` (len 1) |
| `s4_natural` | `partial_states` | 4 / 3 | 3 / 3 | `[1, 1, 2]` | 1 | 1 (1) | True | **1** | — |

*(Note: during Cycle 1 iteration, an earlier draft of `unimodular_anchored` omitted all odd-index length-2 words containing `'b'`, which our SNF analyzer immediately flagged as `[1, 1, 2]` with torsion witness `[0, 1, 0]` and `|VS| = 10` — confirming HEXCORE-CCGA catches subtle dataset parity holes automatically.)*

---

## 5. Phase 2: Architecture $\times$ Algorithm Coupling Matrix

All rows below report 3-seed averages (`seeds = 0, 1, 2`) from `state/cycle1_results.json`.

### 5.1 `s4_natural` — `fixed_length2` vs. `unimodular_anchored` (Coupling Reversal!)

| Paradigm | Algorithm | `fixed_length2` $R_{\text{opt}}$ | `fixed_length2` Len-3 Acc | `fixed_length2` Len-4 Acc | `anchored` $R_{\text{opt}}$ | `anchored` Unseen-2 | `anchored` Len-3 Acc |
|---|---|---|---|---|---|---|---|
| `A1_monolithic_mlp` | `adam_ce` | 1.0000 | 0.3333 | 0.3796 | 1.0000 | 0.2083 | 0.3334 |
| `A2_linear_modular` | `L1_adam` | **1.0000** | **0.0000** | 1.0000 | 0.6667 | 1.0000 | 0.6667 |
| `A2_linear_modular` | `L2_adam_wd` | **1.0000** | **0.0000** | 1.0000 | 0.6667 | 1.0000 | 0.6667 |
| `A2_linear_modular` | `L3_gauge_balanced` | 0.6667 | 0.0494 | 0.7932 | 0.6667 | 1.0000 | 0.6667 |
| `A3_simplex_modular` | `softmax_ce_anneal` | **0.0000** | 0.0926 | 0.4506 | **1.0000** | **1.0000** | **1.0000** |
| `A4_homotopy_modular` | `homotopy_smooth_to_simplex` | **0.0000** | 0.0000 | 0.5062 | 0.6667 | 0.7500 | 0.6667 |
| `A5_csp_symbolic` | `exact_csp` | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| `A6_evolutionary_monoid` | `discrete_1_plus_lambda_es` | 0.6667 | 0.7253 | 0.7778 | **1.0000** | **1.0000** | **1.0000** |

**Key Empirical Discovery (Coupling Reversal):**
- On `fixed_length2`, tightening `A2 -> A3` drops $R_{\text{opt}}$ from `1.0000` to `0.0000` (0/3 seeds; `0.1667` across 6 seeds in CE-5). Meanwhile `A2` achieves `1.0000` on length 4 but `0.0000` on length 3 due to $-T_a$ sign parity.
- Adding the single length-1 anchor `('a',)` (`unimodular_anchored`) **inverts the optimization winner**: `A3_simplex_modular` jumps to `R_opt = 1.0000` and `Len-3 = 1.0000` (because length-1 data breaks the symmetric bilinear simplex saddle!), whereas `A2_L1` drops to `0.6667` because 1/3 seeds gets trapped in the $-I$ local minimum where 7 length-2 words overpower the 1 length-1 word (`train_acc = 0.875`).

### 5.2 Remaining Environments (`c4_cycle`, `s3_natural`, `aperiodic_monoid`, `mixed_group_proj`)

| Env (`split`) | `A1` Len-3 | `A2_L1` ($R_{\text{opt}}$ / Len-3) | `A2_L3` ($R_{\text{opt}}$ / Len-3) | `A3` ($R_{\text{opt}}$ / Len-3) | `A4` ($R_{\text{opt}}$ / Len-3) | `A5` ($R_{\text{opt}}$ / Len-3) | `A6` ($R_{\text{opt}}$ / Len-3) |
|---|---|---|---|---|---|---|---|
| `c4_cycle` (`fixed_length2`) | 0.0000 | 1.00 / 0.3333 | 1.00 / 0.0729 | 0.67 / 0.3333 | 1.00 / 0.6667 | 1.00 / 0.6667 | 1.00 / 0.3333 |
| `s3_natural` (`fixed_length2`) | 0.2222 | 1.00 / 1.0000 | 1.00 / 1.0000 | 1.00 / 1.0000 | 1.00 / 1.0000 | 1.00 / 1.0000 | 1.00 / 1.0000 |
| `aperiodic_monoid` (`fixed_length2`) | 0.4784 | 0.67 / 0.4938 | 0.33 / 0.5895 | 0.67 / 0.8025 | 0.33 / 0.4259 | **1.00 / 1.0000** | **1.00 / 1.0000** |
| `mixed_group_proj` (`sabotage_mixed`) | 0.2747 | 0.67 / 0.7068 | 1.00 / 0.7870 | 1.00 / 0.7870 | 1.00 / 0.7870 | 1.00 / 0.8117 | **1.00 / 0.8827** |

Notice on `mixed_group_proj:sabotage_mixed` (`KI = False`): `A6_evolutionary_monoid` (`0.8827` len-3, `0.7917` unseen len-2) outperformed both gradient learners (`0.7068–0.7870`) and lexicographic `A5_csp_symbolic` (`0.8117`), because `A6`'s image-diversity tie-breaker acts as an implicit **rank-preservation prior** across the 4-element version space!

---

## 6. Phase 3: Verified Counterexamples (CE-1 through CE-6)

1. **CE-1 (`SNF Torsion-2 Sign Parity Obstruction`) — VERIFIED:**  
   On `s4_natural:fixed_length2` (`SNF = [1, 1, 2]`), the negative-orbit witness attains `train_acc = 1.0`, `train_mse = 0.0`, `len4_acc = 1.0`, yet **`len3_acc = 0.0`** and `len3_mse = 2.000002`. Across 6 random seeds, **4/6** converge to this exact sign-flipped trap. On `unimodular_anchored` (`SNF = [1, 1, 1]`), **5/5** converged seeds achieve `len3_acc = 1.0` (`0` sign-flip failures; 1/6 failed to converge in the $-I$ local minimum).

2. **CE-2 (`Exact Weight-Decay Length-Shrinkage Law`) — VERIFIED (`max_relative_error = 0.00577`):**

| $k$ | $L$ | $\gamma^* = (L/k)^{1/(L+2)}$ | Measured $\hat{\gamma}$ | Rel. Error | $\beta^*$ | Measured $E,D$ RMS | Output Norm $L=2 \to L=5$ |
|---|---|---|---|---|---|---|---|
| 2 | 2 | 1.000000 | 0.995943 | 0.406% | 1.000000 | 0.995943 | `0.9839 -> 0.9719` |
| 3 | 2 | 0.903602 | 0.899097 | 0.499% | 1.106682 | 1.101165 | `0.9802 -> 0.7124` |
| 4 | 2 | 0.840896 | 0.836042 | 0.577% | 1.189207 | 1.182342 | `0.9771 -> 0.5710` |
| 6 | 2 | 0.759836 | 0.757170 | 0.351% | 1.316074 | 1.311459 | `0.9860 -> 0.4280` |

*(Transparency note for $k=6$: `seed=0` converged to a rank-deficient saddle with `train_acc=0.75`; `2/3` seeds converged to `train_acc=1.0`, with `selected_seed=2` achieving `0.351%` error.)*

3. **CE-3 (`Nuclear-Norm / Weight-Decay Rank-Collapse Sabotage`) — VERIFIED:**  
   On `mixed_group_proj:sabotage_mixed`, `A2_L2_adam_wd` reaches `train_acc = 1.0` while driving singular values of bijection `M_a` from `[1, 1, 1, 1]` down to `[0.89156, 0.78332, 0.78332, 0.0]` (`sigma_min = 0.0`), failing on unseen `(a, c)` and `(a,)` (`0.75`). Even unregularized `A2_L1_adam` drops `sigma_min(M_a) = 0.04359` via implicit small-init bias.

4. **CE-4 (`Ambient Centralizer & Cayley Regular-Representation Obstruction`) — VERIFIED:**  
   Exhaustive version-space & length-3 audit:
   - `c4_cycle` ($n=4$): `|C| = 4`, `2-tor = 2`, `|VS| = 2`, `len3_accs = [1.0, 0.0]`.
   - `s4_natural` ($n=4$): `|C| = 1`, `2-tor = 1`, `|VS| = 1`, `len3_accs = [1.0]`.
   - `s3_natural` ($n=3$): `|C| = 1`, `2-tor = 1`, `|VS| = 1`, `len3_accs = [1.0]`.
   - `s3_regular` ($n=6$): `|C| = 6`, `2-tor = 4`, `|VS| = 4`, `len3_accs = [0.0, 1.0, 0.0, 0.0]`.

5. **CE-5 (`Architecture-Tightening Optimization Collapse`) — VERIFIED:**  
   Across 6 seeds on `s4_natural:fixed_length2`, tightening `A2 -> A3` causes $R_{\text{opt}}$ to collapse from **`1.0000` to `0.1667`** (`R_opt_drop = 0.8333`). Conversely, on `aperiodic_monoid`, `A3` (`0.6667`) slightly exceeds `A2` (`0.5000`), confirming coupling is **structure-dependent**.

6. **CE-6 (`Honest Falsification of A4 Homotopy Continuation`) — VERIFIED:**  
   `A4_homotopy_modular` fails cleanly in three regimes:
   - **Negative-Basin Topological Obstruction:** On `s4_natural:fixed_length2`, only `2/6` random seeds converge (and `0/1` with negative-biased init, stuck at `train_acc = 0.6389`), because once Phase 1 enters the $-T_a$ orbit, Phase 2's non-negativity penalty must cross the singular hyperplane $M_a = 0$.
   - **Centralizer Invariance:** On `c4_cycle`, `6/6` converge to the simplex, yet `4/6` land in the wrong $Z=r^2$ orbit (`len3_acc = 0.0`).
   - **Kernel Masking:** On `mixed_group_proj:sabotage_mixed`, `4/4` converge yet `3/4` score `0.625` on unseen length-2 pairs.

---

## 7. Phase 4: Zero-Retraining Few-Shot Composition Inference

Using **frozen** operators learned from length $\le 2$ training, we infer unseen length-3 words from $m \in \{1, 2, 3\}$ demos and evaluate held-out states (`state/cycle1_results.json`):

- **`s3_natural:fixed_length2`** ($n=3$): `A2_L1`, `A4`, and `A5` jump from `0.4444–0.5556` held-out accuracy at `m=1` to **`1.0000` at `m=2`**.
- **`s4_natural:unimodular_anchored`** ($n=4$): `A2_L1`, `A4`, and `A5` jump from `0.2778–0.4444` at `m=1` to **`1.0000` at `m=2`** and `m=3` (with zero retraining!).
- **`aperiodic_monoid:unimodular_anchored`** ($n=4$, non-injective): held-out accuracy rises `0.5000 (m=1) -> 0.6111 (m=2) -> 0.7222 (m=3)` for `A5`, showing that irreversible state merging imposes an information-theoretic demo floor even when operators are exact.
- **`c4_cycle:fixed_length2`** ($n=4$): `A2_L1` (caught in $-T_a$ on seed 0) scores `0.0000` for all $m$, whereas `A4` and `A5` score **`1.0000` held-out state accuracy at `m=1`** despite only `0.25` exact word recovery—because in $C_4$, every length-3 word computes one of 4 cyclic shifts, so matching 1 demo uniquely identifies the *extensional map* even under centralizer relabeling!

---

## 8. Resource Budget Audit, Most Valuable Discovery, & Cycle 2 Questions

### Compute & Resource Audit
- **Live Compute Check Enforced Before Every Stage** (`compute_guard.py`): 16 logical CPUs, 15.32 GB total RAM (4.00–5.18 GB free), 186.87–186.93 GB free disk.
- **Total Cycle 1 Wall Time:** `120.33s` (budget: `300.0s`; max stage `phase3_counterexamples` = `75.04s` < `90.0s`).
- **Peak OS Process RAM (`GetProcessMemoryInfo`):** `20.047 MB` (budget: `512.0 MB`).
- **Total Artifact Storage:** `0.106 MB` (budget: `20.0 MB`).

### Most Valuable Discovery
**The Architecture–Algorithm–Algebra Coupling Law for Compositional Generalization:**  
Compositional reuse without retraining is governed not by architecture alone or optimizer alone, but by the interaction between **Parikh-SNF/ambient-commutant symmetries** and **optimization geometry**:
- Standard regularizers (L2 weight decay) silently weaponize continuous and rank symmetries via exact laws ($\gamma^* = (L/k)^{1/(L+2)}$ and nuclear-norm nullspace collapse),
- Naive architectural tightening (`A2 -> A3`) kills gauges at the cost of severe $R_{\text{opt}}$ collapse unless odd-parity anchors break bilinear saddles,
- And even smooth homotopy (`A4`) hits a **topological barrier at $M_a = 0$** whenever unconstrained Phase 1 falls into a torsion-2 negative gauge orbit!

### Strongest Unresolved Question for Cycle 2
1. **Conjecture 1 (Gauge-Quotient Canonicalization Before Homotopy):** Can we break the Cycle 1 failure of `A4` (`R_opt = 0.0` on `s4_natural:fixed_length2`) *without* relaxing constraints, by projecting Phase 1 solutions across the SNF torsion coset ($M_a \mapsto (-1)^{u_a} M_a$) to select the positive-orthant representative *before* Phase 2 homotopy—and what happens when torsion $d_i > 2$ (complex roots of unity) or when $E, D$ are learned jointly?
2. **Continuous & Approximate Manifold Extension:** How do Theorems 1–4 generalize when finite state transitions $X \to X$ are embedded inside noisy, high-dimensional continuous subspaces $\mathbb{R}^d$ ($d \gg n$), where exact discrete CSP (`A5`) cannot run directly and `A3` softmax bottlenecks must operate on learned latent prototypes?
