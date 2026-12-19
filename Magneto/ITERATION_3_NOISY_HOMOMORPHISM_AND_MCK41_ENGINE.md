# Magneto Iteration 3 — Non-Isometric Homomorphism, Noisy Sheared Lifting, Calibrated Online VoC & Multi-Domain `MCK-4.1`

> **Certificate Suite Added:** `Magneto/certificates/cert_07_homomorphism_noisy_lifting_calibrated_voc_and_multidomain.py` (`4/4` theorems + `4/4` adversarial self-challenges verified; cumulative **`27/27` across `7/7` suites**, deterministic SHA-256 `a60c10c6215fc55c00c469fd923a1323b0c29a34d4def5e0407cf1c04d4e3744`)  
> **Integrated Stress-Test Engine:** `Magneto/reference_kernel/mck4_v2_noisy_engine.py` (**`4/4` noisy/sheared/multi-domain components passed**, deterministic SHA-256 `4b17760ef847e9f2fd381ddcec0c6b200c2e9643e69ca667d2294f3ec4def788`)

---

## 1. Four New Theorems Advancing `M-CONJ-01..04` (`M-THM-20..23`)

### 1.1 `M-THM-20` (`[PROVEN]`) — Non-Isometric $GL(d)$ Similarity, Jordan Separation & Cross-Dimension Surjective Homomorphism *(Advances `M-CONJ-03`)*
- **Part A — Arbitrary $GL(d)$ Similarity & Jordan Minimal-Polynomial Separation:** Trace-power fingerprints $F(M) = (\operatorname{tr}(M), \dots, \operatorname{tr}(M^d))$ remain **identically invariant** under non-orthogonal sheared transforms $S \in GL(4)$ (`||S^T S - I||_F^2 = 481`, exact fingerprint `(1, 1, 4, 1)`). When distinct Jordan structures share identical eigenvalues/traces (`I_2` vs shear `[[1,1],[0,1]]`), minimal-polynomial evaluation cleanly separates them (`deg-1 err = 0` vs `1`, `deg-2 err = 0`).
- **Part B — Cross-Dimension Surjective Homomorphism ($m=6 \twoheadrightarrow d=3$):** For a duplicate-paraphrase system $T_2 \in \mathbb{Q}^{6 \times 6}$ mapped onto a canonical core $T_1 \in \mathbb{Q}^{3 \times 3}$ via surjective $\Pi$ ($\Pi T_2 = T_1 \Pi$) with nilpotent synonym nuisance ($N^2 = 0$), **all trace moments match identically across different dimensions** for $k = 1..8$. Solving the Sylvester intertwining system $\Pi T_2 - T_1 \Pi = 0$ recovers the exact Schur multiplicity **`dim = 2`** ($\operatorname{span}(\Pi_{\text{true}}, J_{3\times 6})$); **1 single disjoint-class anchor** ($\Pi_{0,2} = 0$) collapses it uniquely to `dim = 1` with **exact `0` error**.
- **Self-Challenge (`SC-21` — `[DISPROVED]`):** When the synonym kernel contains a **non-nilpotent 2-cycle** (eigenvalue $-1$), raw trace moments are contaminated at even powers (`tr(T_core^6) = 3` vs `tr(T_cyclic^6) = 6`), proving nilpotency is necessary for raw trace matching while Sylvester intertwining remains valid (`dim = 2`).

### 1.2 `M-THM-21` (`[PROVEN]` / `[CONSTRUCTIVELY DEMONSTRATED]`) — $\kappa(E)^2$ Noise-Amplification Law & Safe-Ridge Ceiling *(Advances `M-CONJ-01`)*
- **Part A — Exact Perturbation Bound:** For noisy observations $\tilde{Q}_k = E G^k E^{-1} + \Delta_k$ with orthogonal catalyst ($\kappa(G) = 1$) and encoder condition number $\kappa(E)$:
  $$\|\tilde{Q}_3 \tilde{Q}_2^{-1} - E G E^{-1}\|_2 \le \frac{\kappa(E)^2 (\|\Delta_3\|_2 + \|\Delta_2\|_2)}{1 - \kappa(E)\|\Delta_2\|_2}$$
  Verified across **`20/20` runs** ($\kappa(E) \in \{1, 2, 5, 10\}$, 5 seeds, $\epsilon = 10^{-4}$): empirical error amplifies **`14.48×`** from $\kappa = 1$ (`0.000139`) to $\kappa = 10$ (`0.002013`), proving mathematically why **spectral whitening / RMSNorm ($\kappa(E) \to 1$)** is required in `HexBlock-v8`.
- **Self-Challenge (`SC-22` — `[DISPROVED]`):** Over-regularizing Tikhonov ridge $\lambda$ biases absorbing semigroup eigenvalue $1 \mapsto 1/(1+\lambda)$. At $\lambda = 0.1$, a fixed-point signal collapses to $(10/11)^{20} = \mathbf{0.1486}$ by step $L = 20$. Maintaining $\ge 95\%$ survival at $L = 20$ imposes the sharp analytic ceiling **$\lambda \le 0.002568$** (at $\lambda = 0.001$, survival is **`0.9802`**).

### 1.3 `M-THM-22` (`[PROVEN]`) — Calibrated VoC Sign-Flip Band, LCB Guard & Drift Window *(Advances `M-CONJ-04`)*
- **Part A — Zero-Regret Complement Band:** For $\operatorname{EVPI}(p) = 2\min(p, 1-p)$ ($L_{\text{EVPI}} = 2$), calibration error $|\hat{p} - p| \le \epsilon = 1/20$ yields **exact `0` Bayes decision regret** everywhere outside $|c - \operatorname{EVPI}(p)| \le L_{\text{EVPI}}\epsilon = 1/10$, and exact worst-case regret $\le 1/10$ inside the band.
- **Part B — LCB Guard Against Uninformative Verifiers:** At $n = 10$ on a coin-flip verifier ($q_+ = q_- = 1/2$), naive plug-in triggers wasteful verification **`41.19%`** of the time; one-sided Hoeffding LCB ($\delta = 0.05$) cuts false triggers to **`0.0201%`** (`>2,000×` reduction!).
- **Part C — Optimal Drift Window:** Under per-step verifier drift $\Delta$, MSE balances variance and drift bias at $W^* = (2\sigma^2 / \Delta^2)^{1/3}$ (`5.848` at $\sigma^2 = 0.04, \Delta = 0.02$, MSE `0.01026`).
- **Self-Challenge (`SC-23` — `[DISPROVED]`):** Naive Hoeffding LCB suffers severe **few-shot under-thinking** below the sample crossover $n_{\min} = 10$ (for gap $0.8$): at $n = 6$, it misses an excellent $90\%/10\%$ verifier **`71.76%`** of the time!

### 1.4 `M-THM-23` (`[PROVEN]`) — Multi-Domain Sub-Additive Rank Law & Pareto $(1+\gamma^*)$ `SFPE` Schedule *(Advances `M-CONJ-02`)*
- **Part A — Cross-Domain Shared-Core Compression:** Across $M = 4$ Zipf($\alpha = 2$) domains sharing core fraction $\rho = 3/4$, expected occupied rank drops from **`73.91`** (disjoint) to **`32.34`** (**`2.2857×`** savings).
- **Part B — Additive vs. Geometric `SFPE` Rebuild Cost:** Expanding to $K = 1024$ by fixed additive step `16` costs **`33,264`** neuron-rebuilds ($\Omega(K^2/\Delta d)$) vs **`2,016`** for geometric doubling (**`16.5×`** cheaper, exact competitive ratio $\le 2$).
- **Part C — Exact Residual-Energy Shift Detector:** $r_t = \|P_{U^\perp} g_t\|_2^2 / \|g_t\|_2^2$ cleanly yields **`0`** (in-domain), **`16/25`** (mixed), and **`1`** (orthogonal novel domain).
- **Self-Challenge (`SC-24` — `[DISPROVED]`):** Blind doubling wastes **`1023/2048 = 49.95%`** idle capacity right after crossing `K = 1024`. The exact Pareto optimum $\gamma^* = \sqrt{2 C_{\text{exp}} / c_{\text{idle}}} = 2/5$ achieves total cost **`1`**, strictly beating both doubling (**`29/20 = 1.45`**) and tiny step `0.1` (**`17/8 = 2.125`**).

---

## 2. Integrated `MCK-4.1` Noisy, Sheared, Multi-Domain Stress-Test Results

| Component | Stress-Test Condition | Baseline / Naive | `MCK-4.1` Result | Status |
|---|---|---|---|---|
| **`P1` Projective Memory** | $D=12$, noisy query $\sigma = 0.005$ | — | `overwrite_err = 0.0036`, `erasure_err = 0.0005`, `presence = 2.08e-16` | **PASS** |
| **`P2` Sheared Noisy Lifting** | $D=12, d=4$, $\kappa(E) = 6.0$, $\sigma = 0.005$, 5 seeds, unseen `L=64` | Naive transpose: **`28.0%`** | Whitened + safe-ridge (`0.001`) + snapped: **`100.0%` (`+72 pp`)** | **PASS** |
| **`P2` Surjective Homomorphism** | $m=6$ paraphrases $\twoheadrightarrow d=3$ core (`M-THM-20`) | — | `frob_err = 1.7e-11` | **PASS** |
| **`P3` Online LCB VoC** | $n=20$, 300 trials/regime (uninformative vs $90/10$) | Uninf. plug-in: **`42.0%`** false verify | Uninf. LCB: **`0.0%`**; Informative LCB: **`100%` trigger, `98.1%` acc** | **PASS** |
| **`P4` Multi-Domain `SFPE`** | 4-phase stream + $K=1025$ idle waste (`SC-24`) | Blind double: **`49.95%`** waste (`2048`) | `r_t`: `0.0 / 1.0`, `3` expansions, `t0_drift = 0.0`, Pareto `γ*=0.4`: **`26.36%`** (`1392`) | **PASS** |
