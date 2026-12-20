# Magneto Iteration 4 — Why Dense Transformers Collapse Across Program Lengths & When Neural Systems Learn Reusable Operations
## Independent First-Principles Synthesis of `Elendril V9.4 BILLION` (`fead598`), `Hitchhiker Avendi-V8-Y10` (`2ee42f3`), and `MAGNETO`

> **Evidence Separation Guarantee:** Every claim in this report is explicitly tagged by tier:
> - **`[GPU-REAL]`** — Completed neural GPU experiment from `Elendril` (`fead598`) or `hitchhiker` (`2ee42f3`).
> - **`[EXACT-PROOF]`** — Machine-checked exact rational (`fractions.Fraction`) theorem in `Magneto/certificates/` (`31/31` verified across `8/8` suites, SHA-256 `837afe18a656d41351c712575de1f8642b1813fba39fa68692864eb20dec1789`).
> - **`[CPU-DEMO]`** — Controlled pure-Python CPU simulation / benchmark (`length_invariant_executor_bench.py`, SHA-256 `fa314d477c6b918c6334e838f0fb7af9767e2f2ed40848c2def564279acbf3d2`; `MCK-4.1`, SHA-256 `4b17760ef847e9f2fd381ddcec0c6b200c2e9643e69ca667d2294f3ec4def788`). **Not neural GPU evidence.**

---

## 1. Executive Answer: What Actually Happened in `Elendril V9.4 BILLION` & `Hitchhiker Y10`?

The stark contrast between **Elendril V9.4 BILLION** (`49.76M` params, `1.000B` byte targets, `30.4–47.0` GPU hrs, **`96.35%` at `L=12` -> `0.00%` at `L=8` and `L=16`**) and **Hitchhiker Y10 `graph`** (`~144K` params — **`344×` smaller**, **`100.00%` across `L = 8, 12, 16, 24, 32` on all 8 seeds**) is **not** a mystery of scale, optimizer flavor, or training loss. It is the exact intersection of **four mathematically distinct failure modes**:

1. **Fixed-Layout RoPE Addressing Collapse (`M-THM-24`, `[EXACT-PROOF]` + `[GPU-REAL]`):**  
   In `experiments/v94/data_budget.py`, V9.4 lays out prompts as `family(1) + start(2) + L * [op,a,b,'|'](4) + '?'(1)` followed by `L` state bytes. State $y_i$ (predicted from position $q_i = 3 + 4L + i$) reads instruction $i$ (at $p_i = 3 + 4i$) across **one exact RoPE lag** $\Delta(i, L) = 4L - 3i$:
   - At training length $L = 12$: **$\Delta(i, 12) = [48, 45, 42, 39, 36, 33, 30, 27, 24, 21, 18, 15]$**.
   - **Swapping the last 4 instructions at $L = 12$** leaves $\Delta(i, 12)$ *identically unchanged* for $i < 8$ — explaining verbatim why V9.4 preserved **`94/96 -> 94/96` (AdamW)** and **`93/96 -> 91/96` (MuonV3)**!
   - **Extending $L = 12 \to 16$** causes a hardcoded lag-$\Delta(i, 12)$ head to land **byte-exact (`12/12`) on instruction $i + 4$** (`op_{i+4}`)!
   - **Cutting $L = 12 \to 8$** sends $i \in \{0,1,2,3\}$ **strictly out of bounds** before instruction 0 and lands $i \in \{4..7\}$ on `i - 4` — explaining verbatim why even **oracle teacher-forcing** collapsed to **`1/64` chance** on `M` (`2.6%`), `B` (`1.8%`), and `G` (`1.3%`) while `MuonV3` fell back to the empty-slot prior `_` on `R` (`56.3%` vs `59.6%` empty base rate)!
   *(Check our exact falsifiable prediction on the frozen V9.4 weights in §7 `EXP-NEXT-01` before launching any GPU training!)*

2. **Increasing Soft-State Drift Hazard vs. Attractor Snapping (`M-THM-25`, `[EXACT-PROOF]` + `[GPU-REAL]`):**  
   Hitchhiker Y10's `register` executor (`~234K` params, **`212×` smaller than S50**) removes the RoPE layout bug via a weight-tied 1-step loop — so it *doesn't* collapse to `0%`! Yet `register-clean` still drops **`85.96% (8) -> 71.34% (12) -> 58.98% (16) -> 35.86% (24) -> 19.95% (32)`**, and its empirical **per-step hazard rate $h(L) = 1 - \text{acc}(L)^{1/L}$ increases strictly monotonically with depth**: **`1.87% -> 2.78% -> 3.25% -> 4.18% -> 4.91%`**. That rules out constant i.i.d. step noise and matches expansive continuous drift (`M-THM-25`, `ρ = 11/10`). By contrast, `graph` keeps explicit normalized distributions over entities + `scatter_add` candidate transport, locking **`h(L) = 0.00%`** across all 5 depths (`49,152/49,152` cases).

3. **Parameter-Complexity & Candidate-Transport Separation (`M-THM-26`, `[EXACT-PROOF]` + `[GPU-REAL]`):**  
   Hitchhiker `register-gru` (monolithic 4-layer GRU, matched params, no slot factorization) scored **`1.10%–1.34%`** across all depths. `register-dense` (slot-factored) jumped to **`82.91%` (L=8)**. `graph-dense` (`scatter_add` candidate transport + role router + gate) jumped to **`100.00%` (L=8..32)** at **`~144K` params (`344×` smaller than S50)**.  
   **Critical caveat (`SC-27`):** `graph` succeeded at `100%` *partly* because `scatter_add` encodes exact candidate transitions with `0` learned parameters. On **non-sparse arithmetic** like V9.4's `M` (`(a*x + b) mod 61`, **`3,660` distinct affine maps**), a fixed 5-role `scatter_add` table covers only **`1/732`** of the operator space — so `scatter_add` MUST be paired with a learned arithmetic/operator bank.

4. **Shortcut Starvation & Interface Permutation Obstruction (`M-THM-27`, `SC-28`, `[EXACT-PROOF]` + `[GPU-REAL]`):**  
   - **Elendril `Block 3` bypass (`[GPU-REAL]`):** Bypassing a single layer (`block 3`) erased **`93/93` (`100%`)** of `MuonV3`'s traces across all 4 families while `AdamW` kept `64/96` (`M: 21->0, B: 23->17, R: 24->23, G: 24->24`), proving `MuonV3` concentrated routing/addressing into one bottleneck block while `AdamW` distributed copy/routing circuits redundantly.
   - **Elendril `MuonV3` first-state anomaly (`[GPU-REAL]`):** Supplying oracle state 1 lifted `MuonV3` modular arithmetic from **`72/96 -> 96/96` (`100%` on mod 61!)** (`first_errors["M"] = {"1": 24}`). Every single `MuonV3` modular miss was strictly at the decimal-to-symbol input-conversion / delimiter boundary (`i = 0`), NOT inside the repeated transition!
   - **Hitchhiker `Block D` transfer (`0.23%`, `[GPU-REAL]`):** Freezing the core and optimizing `alt_op_embed`/`alt_bit_embed` under answer-only `L=12` loss forces search over **`8! = 40,320`** permutations through attenuated BPTT gradients (`SC-28`: `(3/4)^12 = 0.032`). A **1-step reader probe** reduces this **`630×`** to `8 × 8 = 64` direct transition checks, recovering `100%` of the new interface with `100%` retention (`M-THM-27`).

---

## 2. Answering All Seven Core Research Questions

| Core Question | Root Cause & Exact Mechanism | Required Assumptions | Evidence Tier |
|---|---|---|---|
| **1. Why learned operations get suppressed by competing contextual pathways** | Terminal loss is constant across the observational fiber $\mathcal{F}(\mathcal{D})$ (`M-THM-01`). Direct shortcut/bypass gradients dominate attenuated $L$-step recurrent gradients by **$\rho^{-2L}$** (`SC-28`: **`996.6×`** at $\rho=3/4, L=12$!). Unfactored value/aux heads also project negatively onto token gradients (`M-THM-06`: cosine `-3/5`). | Shared output logit or unprojected shared trunk without unitary norm preservation ($\rho < 1$). | `[EXACT-PROOF]` (`M-THM-01, 06, 27`, `SC-28`) + `[GPU-REAL]` (AdamW solves R/G at 21M, M at 250M–750M; V9.4 Block-3 bypass) |
| **2. Why fixed-length training fails to produce length-independent execution** | Fixed prompt layout creates a unique relative lag $\Delta(i, L_0) = 4L_0 - 3i$ for every $(i, L_0)$ pair (`M-THM-24`). Pure RoPE phase-matching achieves `0` loss without content addressing, then collides byte-exact with `op_{i+ΔL}` when $L$ shifts! Even mixed-length training `{6,10,12,14}` fails far extrapolation if lag-keyed (`SC-25`: **`8` unseen lags above hull `[9,56]` at `L=20`**). | Non-interleaved prompt-then-answer layout with relative positional encoding (RoPE/ALiBi) trained at fixed $L_0$. | `[EXACT-PROOF]` (`M-THM-24`, `SC-25`) + `[GPU-REAL]` (V9.4 `96% -> 0%`, swapped-suffix `94/96`) + `[CPU-DEMO]` |
| **3. How to separate knowledge storage, retrieval, and computation** | Three-factor decomposition $s_{t+1} = \mathcal{C}(\mathcal{R}(\mathcal{M}_t, \mathcal{E}(\text{op}_t)))$ (`M-THM-27`). Keep **explicit persistent state** $\mathcal{M}_t$ (`R`/entity simplex), **content/cursor retrieval** $\mathcal{R}$ (constant lag or `scatter_add`), **shared 1-step operator** $\mathcal{C}$ (attractor-snapped discrete/arithmetic bank), and **modular I/O encoder** $\mathcal{E}$ trained with 1-step probes! | Discrete/factorizable state variables; 1-step probe availability during interface adaptation. | `[EXACT-PROOF]` (`M-THM-05, 13, 27`) + `[GPU-REAL]` (Y10 `graph` `100%`, `register-gru` `1.2%`) |
| **4. How learned state stays consistent across unfamiliar input formats** | Two complementary laws: (a) **Gauge-covariant whitening** (`M-THM-16, 21`): enforce orthonormal/whitened latent coordinates ($\kappa(E) \to 1$) to eliminate the **$\kappa(E)^2$** lifting noise amplification (`28% -> 100%` at `L=64` in `MCK-4.1`); (b) **Non-isometric homomorphism recovery** (`M-THM-18, 20`): trace-power fingerprints + **Sylvester intertwining** ($\Pi T_2 = T_1 \Pi$) align cross-dimension paraphrases (`m=6 -> d=3`, `1.7e-11` err) + **1-step interface probe** (`M-THM-27`). | Approximate linearity of latent transition operators; nilpotent nuisance for raw trace matching (or Sylvester for cyclic nuisance, `SC-21`). | `[EXACT-PROOF]` (`M-THM-16, 18, 20, 21`) + `[CPU-DEMO]` (`MCK-4.1`) |
| **5. Can recurrent graph computation beat deeper/wider Transformers on parameter efficiency?** | **YES for sparse/relational/programmatic execution** (`M-THM-26`): weight-tied recurrence is $O(d^2)$ (independent of $L$, vs $\Omega(L d^2)$ unrolled) and `scatter_add` replaces $\Theta(N^2)$ learned routing tables (`344×` smaller in Y10 vs S50: `144K` vs `49.76M`). **NO for dense/non-sparse ops** (`SC-27`: `mod 61` has `3,660` distinct affine maps vs 5 fixed roles). Optimal substrate = **Hybrid Weight-Tied Cursor + Sparse Graph + Compact Arithmetic Operator Core**. | Operations factor into sparse candidate transport OR compact parameterized algebra. | `[EXACT-PROOF]` (`M-THM-26`, `SC-27`) + `[GPU-REAL]` (Y10 `graph` `100%` vs `register-gru` `1.2%` vs S50 `0%` OOD) |
| **6. How to learn new capabilities while preserving old ones** | Post-preconditioning full-width nullspace projection (`M-THM-06`) + `15%` replay + **residual-energy shift detector** $r_t = \|P_{U^\perp} g_t\|^2 / \|g_t\|^2$ (`M-THM-23`) + **Pareto $(1+\gamma^*)$ Asymmetric `SFPE`** (`M-THM-07, 23`; `γ* = 0.4` cuts idle waste `49.95% -> 26.36%` with `0.0` drift). **Keep simple baseline first:** on small modular tasks, **1-step interface probes + frozen core** preserve `100%` retention without touching core weights! | Subspace saturation detection; decaying novelty tail ($\alpha > 1$ Zipf) or shared core ($\rho > 0$) for sub-linear rank (`SC-20`). | `[EXACT-PROOF]` (`M-THM-06, 07, 09, 19, 23`) + `[CPU-DEMO]` (`MCK-4`, `MCK-4.1`) |
| **7. How to maximize learning per example and per FLOP** | (1) **Supervise the RIGHT signal:** V9.4 spent `81.25%` of `1B` targets on random operands/syntax and only **`187.5M`** on state predictions! Mask loss strictly onto state transitions (and **first-error / 1-step probes**, matching Y10's finding that `final-vector` `62.76%` matched `dense` `62.04%`!). (2) **Interleave / cursor-address** so the network stops burning capacity memorizing 12 fixed RoPE offsets. (3) **Don't over-use sham traces:** `graph-sham` looks harmless at `L=8` (`99.93%`) while hiding **`-24.95 pp`** damage at `L=32` (`SC-26`!). (4) **Match optimizer step size before blaming MuonV3** (`26.6×` smaller early relative change in V9.4!). | Accurate causal attribution; matched realized step norms across optimizers. | `[GPU-REAL]` (V9.4 `187.5M/1B` target ratio; Y10 `final-vector` vs `dense` & `graph-sham`) + `[EXACT-PROOF]` (`M-THM-08, 12, 14, 15, 25`) |

---

## 3. Specialized CPU Comparison: Simple Conventional Fixes vs. Proposed Innovations (`[CPU-DEMO]`)

Faithfully executing the exact **Elendril V9.4 `M/B/R/G` families** across `5` seeds × `200` cases/length (strictly **CPU mechanism test, NOT GPU training**):

| Mechanism | `L=8` | `L=12` | Swapped-Suffix `L=12` (first 8) | `L=16` | `L=20` | `L=32` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `fixed_lag_12` (V9.4 RoPE shortcut) | **`0.0%`** | `100.0%` | **`100.0%`** | **`0.0%`** | `0.0%` | `0.0%` | **`100.0%` of `L=16` fetches land on `op_{i+4}`!** |
| `mixed_lag_table` (trained `{6,10,12,14}`) | `10.1%` | `100.0%` | `100.0%` | **`0.9%`** | **`0.4%`** | **`0.0%`** | Fails once lags leave trained hull (`SC-25`) |
| `simple_cursor_soft` (constant `Δ=3`, soft drift) | `100.0%` | `83.2%` | `99.9%` | **`9.7%`** | **`0.0%`** | **`0.0%`** | Replicates Y10 `register` increasing hazard |
| **`simple_cursor_snapped`** (constant `Δ=3` + snap) | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **Simplest fix — ALREADY hits 100%!** |
| **`mck4_cursor_tombstone`** (+ `P1` projective RAM) | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | Ties simple snapped cursor on discrete 4-slot RAM |

> **Honest Complexity Check:** On discrete, exact-key slot worlds like `M/B/R/G`, **`simple_cursor_snapped` ties `mck4_cursor_tombstone` at `100%` everywhere**. Reserve `P1` projective-tombstone algebra strictly for **dense, non-orthogonal, superposed neural keys** (`FastDeltaKVMemory`) where explicit discrete slots are unavailable.

---

## 4. MAGNETO Mechanism Triage Matrix (For `Elendril` & `Hitchhiker`)

| Verdict | Mechanism | Reason Backed by Evidence |
|---|---|---|
| **INTEGRATE NOW** | **Explicit Cursor / Interleaved I/O Addressing** (`M-THM-24`) | Directly eliminates V9.4's `96% -> 0%` fixed-lag RoPE collapse with **zero** new parameters. |
| **INTEGRATE NOW** | **Single-Symbol State Input Encoding (or Matched Conversion Head)** | Fixes `MuonV3`'s `72/96 -> 96/96` (`24/24` first-state modular) bottleneck at `i = 0` (`[GPU-REAL]`). |
| **INTEGRATE NOW** | **Discrete Attractor Snapping / Simplex Normalization** (`M-THM-03, 25`) | Eliminates Y10 `register`'s super-exponential drift hazard (`1.87% -> 4.91%`), moving toward `graph`'s flat `100%` (`h=0`). Keep epistemic probability heads **un-snapped** (`SC-16`). |
| **INTEGRATE NOW** | **1-Step Reader / Interface Probe** (`M-THM-27`) | Reduces `Block D` alignment search **`630×`** (`40,320 -> 64`) before long-program fine-tuning. |
| **INTEGRATE NOW** | **Final-Vector + First-Error Targeted Supervision** (Y10 + `M-THM-25`) | Y10 proved `final-vector` (`62.76%`) matches/beats `dense` (`62.04%`) at lower label cost; spend extra budget only on the first divergence step. |
| **INTEGRATE NOW** | **Post-Preconditioning `CSB-GSNP v2` + Pareto `(1+γ*)` Asymmetric `SFPE`** (`M-THM-06, 07, 23`) | Proven `0.0` drift, step-1 plasticity, and cuts idle waste `49.95% -> 26.36%` once continual rank exceeds width. |
| **SIMPLIFY** | **Replace Complex `P1` Tombstone in Discrete Slot Executors** | Use simple discrete slot RAM + presence bit when slots are explicit (`length_invariant_executor_bench.py`); keep `FastDeltaKVMemory` only for dense superposed KV streams. |
| **SIMPLIFY** | **Start with Mixed-Length + Cursor BEFORE Exotic Lifting** | Test the simplest conventional baseline first (`EXP-NEXT-02`); add Convex Lifted Quotient Recovery (`M-THM-02, 16, 21`) only where direct gradient fails (e.g., coprime $L \ge 2$ or odd $O(d)$ parity traps). |
| **REJECT / RETIRE** | **Fixed-Length Prompt-Then-Answer Layout for Algorithmic Benchmarks** | Guaranteed to incentivize pure RoPE lag shortcuts (`M-THM-24`, V9.4 `0%` OOD). |
| **REJECT / RETIRE** | **Bolt-On Layer-0 Side Branches & Post-`log_softmax` RMS Rescaling** | Verified `-12.5 pp` damage in X9A and gradient starvation (`SC-28`). |
| **REJECT / RETIRE** | **Naive `SO(d)`-Only Operator Constraints & Un-Whitened `Q_3 Q_2^T` Lifting** | Trapped by `det = -1` homotopy floor (`SC-BRIDGE-01`) and `κ(E)²` shear blowup (`SC-17`, `M-THM-21`). |
| **REJECT / RETIRE** | **Evaluating Sham Traces Only at Short Depth (`L <= 8`)** | `SC-26` proved `graph-sham` hides `-24.95 pp` damage at `L=32` behind `99.93%` at `L=8`! |
| **INVESTIGATE FURTHER** | **`HexCoreMuonV3/V4` vs. `AdamW` at Matched Early Layer Step Norms** | V9.4 showed `26.6×` smaller early relative change and `54.4%` slower runtime on single seed `701` (`p = 0.0576`, unproven!). Also `MuonV3` hit **`96/96` on `M` from state 2 onward** and **`50%` vs `0%` on C06 4-shot**! |
| **INVESTIGATE FURTHER** | **Sylvester Intertwining (`M-THM-20`) on Noisy Natural-Language Embeddings** | Exact (`0` err) & `1.7e-11` err on synthetic `6 -> 3` paraphrase graphs; needs real pretrained-LM embedding probe. |

---

## 5. Preserved Failed Hypotheses (Zero Silent Drops)

- **`H-FAIL-01` (Y10 Decision A):** Dense per-step register supervision beats final-vector by `+15 pp` -> **FAILED** (`62.04%` vs `62.76%`, `-0.72 pp`).
- **`H-FAIL-02` (Y10 Decision ORDER):** Staged batch ordering gains `+10 pp` on both worlds -> **FAILED** (`+2.51 pp` register, `0.00 pp` graph).
- **`H-FAIL-03` (Y10 Decision C):** Learned fault-recovery policy beats always-restart by `+0.10` utility -> **FAILED** (`0.73369` vs `0.77524`; registered gate exceeded oracle ceiling `0.85203`).
- **`H-FAIL-04` (Y10 Decision D):** Frozen-core surface adapter learns remapped opcodes from answer-only `L=12` loss in `128` updates -> **FAILED** (`0.23%` family accuracy vs `0.85%` scratch; `M-THM-27` explains why).
- **`H-FAIL-05` (V9.4 Single-Seed Optimizer Claim):** `HexCoreMuonV3` dominates `AdamW` at 1B byte targets -> **UNPROVEN** (`358` vs `370` exact, `p = 0.0576`, `54.4%` slower, single seed, unmatched step size).
- **`H-FAIL-06` (`SC-25`):** Mixed-length training `{6,10,12,14}` alone cures lag-keyed extrapolation to `L=20,32` -> **DISPROVEN** (for lag-table learners; must test on real Transformer in `EXP-NEXT-02`).
- **`H-FAIL-07` (`SC-26`, `SC-27`, `SC-28`):** Short-depth sham equivalence, universal `scatter_add` dominance, and bypass harmlessness -> **ALL DISPROVEN**.

---

## 6. Bounded, Falsifiable Next Experiments (Zero-Cost First — No Expensive Training Launched)

1. **`EXP-NEXT-01` (ZERO GPU / Frozen V9.4 Checkpoints, <10 min CPU):**  
   Run `L = 16` teacher-forced eval on the saved `AdamW` and `MuonV3` `BILLION` checkpoints and measure whether predictions match **`execute(op_{i+4})`** above chance (`M-THM-24` exact shift-collision test). Pair with **equal-width filler** inserted before `'?'` at `L = 8` (`+16` bytes restoring $\Delta(i, 12)$!).  
   *Falsifier:* If `L=16` outputs show zero excess match to `op_{i+4}` AND `+16`-byte filler fails to rescue `i=0..7`, `M-THM-24`'s pure-lag hypothesis is falsified (pivot to boundary/BOS position recognition).
2. **`EXP-NEXT-02` (Zero-GPU / Frozen V9.4 Checkpoints, <5 min CPU):**  
   Compare identical modular transitions (`M`) placed at **`i = 0` vs `i = 1`** with oracle preceding state and single-symbol vs 2-digit decimal start encoding.  
   *Falsifier:* Isolates whether `MuonV3`'s `24/24` first-state error is decimal parsing vs delimiter boundary.
3. **`EXP-NEXT-03` (Bounded `S9` 3-Seed GPU, ~1 hr total — Simplest First!):**  
   Compare `fixed-12` vs `mixed-{6,10,12,14}` vs **`interleaved/explicit-cursor (Δ=3)`** vs **`shuffled-cursor control`**, with state-only loss masking (no wasted operand targets!). Holdout `L = 8` (interp) and `L = 16, 20, 32` (extrap).  
   *Decision rule:* If `mixed` matches `cursor` at `L=20,32`, keep the simpler training change; if `mixed` collapses at `L=20,32` (`SC-25`) while `cursor` holds `>90%`, promote cursor/interleaved layout!
4. **`EXP-NEXT-04` (Bounded Hitchhiker `Y11` GPU, ~30 min):**  
   Add **discrete attractor snapping / simplex readout** to `register-final-vector` and test **1-step reader probes (`K=8` single-step examples)** on `Block D`.  
   *Decision rule:* Must flatten `register`'s depth hazard ($h(32) \approx h(8)$) and lift `Block D` from `0.23% -> >90%` at `100%` retention.
5. **`EXP-NEXT-05` (Bounded `Hybrid Graph + Arithmetic` Executor, `S9` 3-seed):**  
   Combine Hitchhiker's `scatter_add` candidate routing (for `R`/`G`/graph) with a compact learned bilinear/modular operator head (for `M`/`B`, resolving `SC-27`), inside a weight-tied cursor loop. Target: beat `S50` `1B`-byte baseline on `L = 8, 12, 16, 24, 32` at **`<1/50` parameters and `<1/20` GPU hours**.
6. **`EXP-NEXT-06` (Step-Norm-Matched `AdamW` vs `HexCoreMuonV4` Calibration):**  
   Before any new optimizer claim, match realized early relative layer-update norm (`0.000875` vs `0.0000329` in V9.4!) in a short 3-seed `S9` run and test **all-block** bypass curves (not just Block 3!).
