# AN-RA X-Factor Discovery 002 — Breakthrough Report: `HEXCORE-EndoPGC` & the Subspace-Pipeline Escape Law

**Branch:** `anra-hexcore`  
**Package:** `research/xfactor_discovery_002/`  
**Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (`50–51°C`, `37.02 MB` max allocated VRAM vs. `1024 MB` cap; `4.86–4.95 GB` free of `5.997 GB`)  
**Total Runtime:** `258.71s` (budget `300.0s`; every stage `< 85s`)  
**Independent Verification:** `state/codex_verification_report_c2.json` (`overall_passed: true`, exit code `0`)

---

## 1. Executive Breakthrough Summary

In Cycle 1, we showed that fixed-length compositional learning suffers from Parikh-SNF scale/sign gauges, weight-decay operator shrinkage $\gamma^* = (L/k)^{1/(L+2)}$, rank collapse, and ambient commutant $g$-torsion.  
In Cycle 2, scaling to **overparameterized $d=64$-dimensional latent spaces** on the RTX 4050 revealed an unexpected *new* failure mode—and led to a unified, verified breakthrough across **Architecture, Algorithm, and Data**:

1. **Genuine Falsification $\to$ Discovery of Theorem 6 (*Overparameterized Subspace-Pipeline Escape*):**  
   Naive post-hoc Perron-Gauge Canonicalization (`Naive_PGC_no_Endo`) **exploded** (`L=20` MSE $= 1.65 \times 10^{10}$ on `s4_natural`, $7.93 \times 10^4$ on `s5_natural`) and `LatentOpNet_AdamW` collapsed to chance (`0.2269` / `0.2093` at `L=20`). Why? In $d=64 \gg n$, length-2 training $D M_b M_a E = T_b T_a$ learns a **non-recurrent depth-2 feedforward pipeline** $S_0 \xrightarrow{M} S_1 \xrightarrow{M} S_2$ with $D E \approx 0$ ($\|DE - I_n\|_F = 2.10–2.30$), causing every length $L \ge 3$ to fall off the decoder manifold.
2. **Constructive Breakthrough (`HEXCORE-EndoPGC` = Theorem 6B + Theorem 5):**  
   Combining **Endomorphic Subspace Closure** ($\mathcal{L}_{\text{endo}} = \frac{1}{n}\|DE - I_n\|_F^2 + \frac{1}{kn}\sum_a \|(I_d - ED)M_a E\|_F^2$) with zero-retraining **Dual-Conservation Perron-Gauge Canonicalization** ($\kappa_a = \frac{\mathbf{v}_D^\top M_a \mathbf{u}_E}{\mathbf{v}_D^\top \mathbf{u}_E}$ + basis-free oblique Householder involution $H_{\text{lat}} = 2\frac{\mathbf{u}_E \mathbf{v}_D^\top}{\mathbf{v}_D^\top \mathbf{u}_E} - I_d$):
   - Rescues **100.0% (`1.0000`) accuracy out to length `L = 20`** on both `s4_natural` (`mse = 0.000053`, `norm = 1.0013`) and `s5_natural` (`mse = 0.000460`, `norm = 0.9841`) from length-2 training alone.
   - Outperforms AN-RA's own `CausalTransformerV2` (`150,150` params from `anra_brain.py`) at `L = 12`: **`1.0000` vs. `0.2500`** (`s4_natural`), **`1.0000` vs. `0.1723`** (`s5_natural`), and **`0.8316` vs. `0.1614`** (`aperiodic_n8`).
3. **Noise Resilience via Dual Conservation (`EndoDualCons_PGC`):**  
   Under $\sigma = 0.05$ target noise (`CE-8`, $d=64$, $L=16$), `EndoPGC` degrades to `0.6909`, whereas adding $\mathcal{L}_{\text{cons}}$ (`EndoDualCons_PGC`) maintains **`1.0000`** at $\sigma = 0.05$ and **`0.9966`** at $\sigma = 0.10$.
4. **Irreducible Triad (`HEXCORE-Curator` + `EndoPGC`):**  
   Neither data curation alone nor architecture/closure alone suffices: `Curator + LatentOpNet` collapses to `0.3125` (`c4_cycle`) and `0.1528` (`mixed_n8`) at `L=12`, and `EndoPGC` alone stalls at `0.5000` (`c4_cycle` `L=3`) and `0.5781` (`mixed_n8` `L=12`). **Combined**, `Curator + EndoPGC` hits **`1.0000` (`mse = 0.000000`, `norm = 1.0000`) at ALL lengths `L = 2..12`** on `c4_cycle`, `s4_natural`, and `mixed_n8`.

---

## 2. Theoretical Results (Epistemic Status Explicitly Tagged)

### Theorem 5 — Dual-Conservation Perron-Gauge Canonicalization (`PGC`) *(Proven + Exact Float64 Verified)*
Assume an endomorphically closed linear operator model $\hat{f}_w(x) = D M_{a_L}\cdots M_{a_1} E x$ ($D \in \mathbb{R}^{n \times d}, E \in \mathbb{R}^{d \times n}, M_a \in \mathbb{R}^{d \times d}$) representing true mass-conserving operators ($\mathbf{1}_n^\top T_a = \mathbf{1}_n^\top$) up to arbitrary basis $P \in \operatorname{GL}(d)$, scale/sign gauges $s_a \gamma_a$, and/or group Householder reflection $H_n = \frac{2}{n}\mathbf{1}_n\mathbf{1}_n^\top - I_n$. Let $\mathbf{v}_D^\top := \mathbf{1}_n^\top D$ and $\mathbf{u}_E := E \mathbf{1}_n$. Then:
1. If $\mathbf{v}_D^\top \mathbf{u}_E \ne 0$, the exact bilinear Rayleigh quotient $\kappa_a = \frac{\mathbf{v}_D^\top M_a \mathbf{u}_E}{\mathbf{v}_D^\top \mathbf{u}_E}$ equals $s_a \gamma_a$ identically, and $\tilde{M}_a = M_a / \kappa_a$, $\tilde{D} = \frac{n}{\mathbf{v}_D^\top \mathbf{u}_E} D$ eliminates scale and global-sign drift with zero retraining.
2. $\Pi_1 := \frac{\mathbf{u}_E \mathbf{v}_D^\top}{\mathbf{v}_D^\top \mathbf{u}_E}$ is an oblique rank-1 projector ($\Pi_1^2 = \Pi_1$), and $H_{\text{lat}} := 2\Pi_1 - I_d$ satisfies $H_{\text{lat}}^2 = I_d$ and conjugates $D(H_{\text{lat}} M_a)E = H_n (D M_a E)$. Gating $M_a \mapsto H_{\text{lat}} M_a$ on training-loss preservation + one-step negativity reduction cures group reflections while rejecting false flips on irreversible monoids.
- *Verified in `independent_verifier_c2.py::verify_theorem5_exact_algebra`:* 8 random $\operatorname{GL}(d)$ cases ($d \in \{4, 5, 16, 64\}$) + `aperiodic_n8` protection check (`L=20` MSE $< 10^{-10}$).

### Theorem 6 — Overparameterized Subspace-Pipeline Escape & Endomorphic Closure *(Discovered via Falsification + Proven + Verified)*
1. **Pipeline Escape (Theorem 6A):** When $d \ge 3n$ and training consists only of fixed-length-$2$ words, $D M_b M_a E = T_b T_a$ admits exact zero-loss solutions $E = U_0$, $D = U_2^\top$, $M_a = U_1 T_a U_0^\top + U_2 T_a U_1^\top$ over mutually orthogonal frames $U_0, U_1, U_2 \in \mathbb{R}^{d \times n}$. Such solutions achieve `train_acc = 1.0`, `train_mse = 0.0`, while yielding $D E = 0$ ($\|DE - I_n\|_F = \sqrt{n}$) and **identically zero outputs for all lengths $L \ne 2$**.
2. **Endomorphic Closure (Theorem 6B):** Enforcing $D E = I_n$ and $(I_d - E D) M_a E = 0$ makes $\Pi = E D$ a rank-$n$ projector onto $\operatorname{Im}(E)$ invariant under every $M_a$, guaranteeing $D M_{a_L}\cdots M_{a_1} E = \prod_{t=L}^1 (D M_{a_t} E)$ for all $L \ge 1$.
- *Verified in `independent_verifier_c2.py::verify_theorem6_subspace_pipeline_escape`:* exact $d=16$ witness gives `DE_err = 2.0`, `L=2` MSE $= 0.0$, and `L=1, 3, 4` max output $< 10^{-12}$.

---

## 3. RTX 4050 Experimental Results (`state/cycle2_results.json`)

### 3.1 Exp 1: The 4-Step Causal Ablation Ladder ($d=64$, Trained on `L=2` Only)

| Env | Model | $\text{DE\_err}$ / Leak | `L=2` Acc | `L=3` Acc | `L=8` Acc | `L=16` Acc | `L=20` Acc | `L=20` MSE | `L=20` Norm |
|---|---|---|---|---|---|---|---|---|---|
| `s4_natural` | `LatentOpNet_AdamW` | `2.103 / 2.083` | 1.0000 | 0.2315 | 0.2338 | 0.2153 | **0.2269** | 0.5000 | 0.0012 |
| `s4_natural` | `Naive_PGC_no_Endo` | `2.103 / 2.083` | 0.3333 | 0.2376 | 0.2639 | 0.2523 | 0.2593 | $1.65\times 10^{10}$ | 29919.8 |
| `s4_natural` | `HexCore_EndoOnly_prePGC` | `0.0002 / 0.0006` | 1.0000 | **0.3333** | 1.0000 | 1.0000 | 1.0000 | 0.000025 | 0.9998 |
| `s4_natural` | **`HexCore_EndoPGC`** | `0.0002 / 0.0006` | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.000053** | **1.0013** |
| `s5_natural` | `LatentOpNet_AdamW` | `2.295 / 2.384` | 1.0000 | 0.2333 | 0.1537 | 0.2093 | **0.2093** | 0.5001 | 0.0057 |
| `s5_natural` | `HexCore_EndoOnly_prePGC` | `0.0005 / 0.0011` | 1.0000 | **0.6667** | 1.0000 | 1.0000 | 1.0000 | 0.000182 | 1.0014 |
| `s5_natural` | **`HexCore_EndoPGC`** | `0.0005 / 0.0011` | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.000460** | **0.9841** |

*Householder teleportation ($H_{\text{lat}}$) triggered on `1/3` seeds for `s4_natural` and `3/3` seeds for `s5_natural`.*

### 3.2 Exp 2: Head-to-Head vs. AN-RA `CausalTransformerV2` (`150,150` params)

| Env | Model | `L=2` | `L=3` | `L=4` | `L=6` | `L=8` | `L=12` |
|---|---|---|---|---|---|---|---|
| `s4_natural` | `CausalTransformerV2_len2` | 0.7222 | 0.3658 | 0.3542 | 0.2604 | 0.2431 | 0.2500 |
| `s4_natural` | `LatentOpNet_AdamW` | 1.0000 | 0.2685 | 0.0799 | 0.3055 | 0.2361 | 0.2292 |
| `s4_natural` | **`HexCore_EndoPGC`** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| `s5_natural` | `CausalTransformerV2_len2` | 0.8375 | 0.3500 | 0.2500 | 0.1861 | 0.2056 | 0.1723 |
| `s5_natural` | `CausalTransformerV2_curator` | 0.8750 | 0.4111 | 0.2778 | 0.2000 | 0.2222 | 0.1833 |
| `s5_natural` | **`HexCore_EndoPGC`** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| `aperiodic_n8` | `CausalTransformerV2_len2` | 1.0000 | 0.7500 | 0.5642 | 0.3402 | 0.2621 | 0.1614 |
| `aperiodic_n8` | `CausalTransformerV2_curator` | 1.0000 | **0.8507** | 0.7118 | 0.5243 | 0.3889 | 0.2986 |
| `aperiodic_n8` | `HexCore_EndoPGC` | **1.0000** | 0.4097 | **1.0000** | **0.9636** | **0.9305** | **0.8316** |

### 3.3 Exp 3 & CE-9: Optimizer Coupling (`AdamW` vs. `NewtonSchulzMuon`)

- On `s5_natural` (reversible group): `Muon_EndoPGC` achieves **`1.0000`** across `L=2..10` (`mse = 0.0044`, `min_sv = 0.9596`), matching `AdamW_EndoPGC` (`1.0000`, `mse = 0.00019`, `min_sv = 0.9975`). Without `EndoPGC`, `Muon_wd0` collapses to `0.1861` (`L=10`).
- On `mixed_n8` (`sabotage`): `Muon_EndoPGC` (`0.6823` at `L=10`) edges out `AdamW_EndoPGC` (`0.6476`).
- **CE-9 Warning on `aperiodic_n8` (Irreversible Monoid):** Without weight decay, `Muon_EndoPGC` hits `L=10 acc = 0.993` yet explodes in norm (`mean_norm = 3906.5`, `mse = 4.30e+07`), whereas `AdamW_EndoPGC` stays bounded (`mean_norm = 1.0265`, `mse = 0.1392`, `acc = 0.8871`). Orthogonalized updates without damping over-excite non-normal modes!

### 3.4 Exp 4 & Exp 5 (CE-7, CE-8): Curator Synergy & Noise Resilience

- **Exp 4 (`HEXCORE-Curator` + `EndoPGC`):** Injecting a single Curator-chosen word `['a']` raises `L=12` accuracy from `0.3125` (`curator_LatentOpNet`) and `0.5781` (`base_EndoPGC` on `mixed_n8`) to **`1.0000` (`mse = 0.000000`, `norm = 1.0000`)** across `c4_cycle`, `s4_natural`, and `mixed_n8`.
- **CE-7 (Centralizer Boundary):** On `c4_cycle`, `EndoPGC` alone scores **`0.5000`** (`[1.0, 0.0, 0.0, 1.0]`) at `L=3`, proving centralizer ambiguity requires `Curator` (`1.0000` at `L=12`).
- **CE-8 (Noise Amplification at `L=16`, $d=64$):** `EndoPGC` drops to `0.7118` ($\sigma=0.02$), `0.6909` ($\sigma=0.05$), `0.6841` ($\sigma=0.10$), whereas **`EndoDualCons_PGC`** (`dual_cons_mu=0.1`) achieves **`1.0000` ($\sigma=0.02$), `1.0000` ($\sigma=0.05$), and `0.9966` ($\sigma=0.10$)**.

---

## 4. Direct Concrete Recommendations for AN-RA

1. **Architecture (`anra_brain.py`):** Embed `HexCoreOperatorLayer` (`hexcore_pgc.py`) with $\mathcal{L}_{\text{endo}} + \mathcal{L}_{\text{cons}}$ for symbolic/algorithmic state-tracking paths so compositional routing operates in an endomorphic closed subspace rather than drifting across transformer layers.
2. **Optimizer (`training/anra_optimizer.py`):** Pair `Muon` on 2D operator matrices with explicit weight decay + $\mathcal{L}_{\text{endo}} + \mathcal{L}_{\text{cons}}$ (never undamped `Muon` on irreversible transitions, per CE-9).
3. **Data (`training/curriculum.py`):** Integrate `hexcore_curator_augment` so curriculum batches explicitly include minimal length-1 / kernel-separating anchors (`SNF = [1,...,1]`, `g-torsion = 1`, `KI = True`).

---

## 5. Strongest Unresolved Question for Cycle 3

On `aperiodic_n8` (`L=3`), `HexCore_EndoPGC` scored `0.4097` while hitting `1.0000` at `L=4` and `0.8316` at `L=12`: because irreversible monoids are not preserved by $H_n = \frac{2}{n}\mathbf{1}\mathbf{1}^\top - I_n$, **what is the exact canonicalizer for partial/split-mode $-1$ reflections that preserve $\mathbf{v}_D^\top M_a = \mathbf{v}_D^\top$ yet invert transient non-group modes on odd lengths?**
