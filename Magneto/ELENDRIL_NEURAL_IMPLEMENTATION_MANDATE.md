# Elendril Neural Implementation Mandate & Six Smallest Decisive GPU Experiments
## Part XII (§42–44) & Specialist Handoff to Elendril (§48)

> **Purpose:** Translate every proven Magneto mathematical discovery into concrete PyTorch-ready architectures, equations, learning rules, matched shams, positive/negative controls, and the **6 smallest decisive GPU experiments (`E-DEC-01..06`)** needed to resolve all remaining empirical uncertainties from Elendril V9, V9.1, V9.2, and V9.3.  
> **Hard Architectural Bans (Carried Forward from Gen C-V10 & `M-THM-06`):**  
> 1. **NO** bolt-on layer-0 side branches (`emb + 0.25*dec_h` through 12–16D bottlenecks).  
> 2. **NO** post-`log_softmax` RMS logit rescaling.  
> 3. **NO** naive bound-$SO(d)$ projection without determinant-parity freedom (`M-THM-02`).  
> 4. **NO** discrete Voronoi snapping on epistemic/probability registers (`SC-16`).

---

## 1. Unified Neural Realization of `MCK-4` Inside `HexBlock-v8` (`S9 -> S20 -> S50`)

Every block $l \in \{1, \dots, L_{\text{blk}}\}$ operates natively inside the normalized residual stream $x \in \mathbb{R}^{B \times T \times D}$:
1. **$\mathcal{P}_1$ Native Projective-Tombstone Working State (`FastDeltaKVMemory`):**
   $$k_t = \frac{W_k x_t}{\|W_k x_t\|_2 + \epsilon}, \quad v_t = W_v x_t, \quad \beta_t = \sigma(w_\beta^\top x_t), \quad \tau_t = \sigma(w_\tau^\top x_t)$$
   $$S_t = S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t (1 - \tau_t) v_t k_t^\top, \qquad c_t = c_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t(1 - \tau_t) k_t^\top$$
   Computed in FP32 via chunkwise parallel WY triangular solve ($O(T d^2)$ compute, exact `5.55e-16` parity with recurrence). Fused BEFORE the GLU FFN with zero-init learnable residual gate $\alpha_l$ (`t=0` drift $= 0$). Trigger sparse `DTSG` tombstone KV spillover **only** when presence trace $\operatorname{tr}(c_t) > 0.85 d$.
2. **$\mathcal{P}_2$ Contractive Dual-Cone Operator Bank + Lifted Quotient Training Head:**
   - During **Phase 1 (Convex Lifted Pre-Training)**, attach lightweight linear terminal probes $\hat{P}_a, \hat{P}_b, \hat{P}_{G^k T}$ on canonical state embeddings (unconstrained Euclidean weights so optimization tunnels freely across $\det = 0$!).
   - Extract single-step operator $\hat{T}$ algebraically ($\hat{P}_3 \hat{P}_2^\top$ or $\hat{G}^{-k}\hat{P}_{G^k T}$ with orthogonal catalyst $\kappa(G) = 1$), then initialize the weight-tied recurrent operator bank from $\hat{T}$ with spectral cap $\sigma_{\max} \le 1.0$ (`HexCoreMuonV4` $\tau_{\text{state}} = 1.0$) and **both** $\det = \pm 1$ parity channels enabled!
3. **$\mathcal{P}_3$ Orthogonal `FactoredVoC` Action/Halting Head (Phase 2 RLVR/GRPO Only):**
   - Stop-gradient or orthogonally project value-head trunk gradients (`M-THM-06`) during Phase-1 CE; in Phase 2, train $u_a(h, c) = b_a(h) - \operatorname{softplus}(s) \cdot c$ via Double-Bank CRN unbiased advantages (`D21a`) + KL-anchored GRPO + stationary-cap halting check (`M-THM-12`).
4. **$\mathcal{P}_4$ Rank-Conserving Plasticity (`CSB-GSNP v2` + Asymmetric `SFPE`):**
   - Every GLU block ($h = \sigma(W_g x) \odot \phi(W_u x)$) maintains a full-width post-expansion covariance basis $U_{\text{full}}$ over past tasks.
   - Apply nullspace projection **POST-preconditioning**: $\Delta W_{\text{new}} \leftarrow P_{U_{\text{full}}^\perp}(\Delta W_{\text{new}}^{\text{Adam/Muon}})$ (`SC-05`), combined with unprojected $15\%$ reservoir replay (`Thm V10-2`).
   - When consolidated intrinsic rank $k_{\text{eff}} > 0.75 d$ AND identifiability check confirms residual $\notin \ker(\Phi_{\mathcal{D}})$ (`M-IMP-01`), trigger **Asymmetric `SFPE`**: $W_{1,\text{new}}$ initialized orthogonal full-rank, $W_{2,\text{new}} = 0$ (`M-THM-07`), and immediately rebuild $U_{\text{full}}$ across all new + old neurons (`SC-07`).

---

## 2. The Six Smallest Decisive GPU Experiments (`E-DEC-01` – `E-DEC-06`, §43–44)

Instead of launching hundreds of exploratory sweeps, **six compact, razor-sharp `S9`/`S20` experiments** resolve every remaining empirical unknown from Elendril V9–V9.3:

### `E-DEC-01` — Decisive Resolution of the V9.2 Mispaired-Prefix Phenomenon (`M-THM-04`)
- **Question Resolved:** Did V9.2 mispaired prefix supervision teach a reusable operator, or purely act as an isometric rank-preserving regularizer?
- **Model & Budget:** Smallest V9.2 finite-instrument Transformer (`S9`), `3` seeds `[7, 19, 41]`, matched steps & batch stream.
- **Arms (5):**
  1. `true_prefix` (Positive control: canonical prefix supervision)
  2. `bijective_derangement_prefix` (Replicates V9.2: `0%` raw prefix agreement permutation $\pi$)
  3. `colliding_2to1_prefix` (**Falsifier F1:** 2-to-1 hash-colliding mispairing)
  4. `non_isometric_prefix` (**Self-Challenge `SC-13`:** distorted linear target under weight decay)
  5. `terminal_only_no_prefix` (Negative control / matched sham)
- **Required Observations:** (a) IID terminal acc, (b) **Falsifier F2:** zero-shot weight-tied depth extrapolation $L_{\text{train}} \to L_{\text{train}}+1, L_{\text{train}}+2$, (c) **Falsifier F3:** zero-shot cross-operator composition of $A$ (trained under $\pi_A$) with $B$ (trained under $\pi_B \neq \pi_A$).
- **Falsification Criterion:** `M-THM-04` is **confirmed** iff (i) Arms 1 & 2 both pass IID, (ii) Arm 3 drops strictly below Arm 2 on IID, and (iii) Arm 2 collapses to near-chance on F2/F3 while Arm 1 stays high. If Arm 2 matches Arm 1 on F2 AND F3, `M-THM-04` is **falsified**.

### `E-DEC-02` — Solving the Identifiability-to-Learnability & Bound-Operator Gap (`M-THM-02`, `SC-BRIDGE-01`)
- **Question Resolved:** Does Convex Lifted Quotient Recovery + parity-free retraction cure V9.2's catalyst & bound-operator failure inside a neural backbone?
- **Model & Budget:** `S9` on $S_4$/$S_6$ odd + even permutations (coprime $L \in \{2,3\}$) AND absorbing semigroups with orthogonal catalyst $\kappa(G)=1$ vs ill-conditioned catalyst (`SC-12`), `3` seeds.
- **Arms (5):**
  1. `direct_bptt_unconstrained` (V9.2 reference)
  2. `bound_SOd_only` (Reproduces V9.2 bound failure on $\det=-1$ odd permutations!)
  3. `bound_full_Od_both_parities` (Tests homotopy-barrier cure alone)
  4. `convex_lifted_quotient_recovery` (**Proposed:** fit convex $\hat{P}_2, \hat{P}_3, \hat{P}_{GT}$ $\to$ extract $\hat{T}$ $\to$ retract)
  5. `matched_sham_noncoprime_L2_L4` (Negative control: unidentifiable coprime violation)
- **Falsification Criterion:** Proposed Arm 4 must beat Arm 1 & Arm 2 by $\ge +25$ pp on held-out $L=1$ & cross-composition $(H \cdot T)^4$, AND Arm 2 must show sharp even-vs-odd permutation accuracy split (`det=+1` high, `det=-1` low).

### `E-DEC-03` — Dissecting V9.2 Positive Forward Transfer & Negative Transfer (`M-THM-08`, `SC-BRIDGE-03`)
- **Question Resolved:** Is V9.2's finite-instrument acceleration driven by canonical encoder pinning + shared operator span, and does basis-first ordering strictly beat reverse ordering?
- **Model & Budget:** `S9` sequential operator instrument (`Task 1 -> Task 2 -> Task 3`), `3` seeds, matched token budget.
- **Arms (4):**
  1. `from_scratch_new_op` (Reference)
  2. `same_canonical_encoder_transfer` (Positive control / V9.2 mechanism)
  3. `rescrambled_surface_conjugate` (Tests `M-THM-10` 2-transition conjugacy recovery)
  4. `frozen_low_rank_prior_encoder` (Negative control: predicts exact negative transfer floor!)
  + Paired curriculum test: `[G1, G2, Composite]` vs `[Composite, G1, G2]`.
- **Falsification Criterion:** Arm 2 must reach target accuracy in $\le 0.6\times$ steps of Arm 1; Arm 4 must underperform Arm 1 (negative transfer); basis-first curriculum must strictly beat reverse curriculum in cumulative samples.

### `E-DEC-04` — Curing Value-Supervision Conflict & Continual Forgetting (`M-THM-06`, `M-THM-07`, `M-THM-09`)
- **Question Resolved:** Does orthogonal `FactoredVoC` + post-preconditioning full-width `CSB-GSNP v2` + Asymmetric `SFPE` eliminate Elendril Failure #2 (value trade-off) and X9A Defect #5 (`50% -> 0%` continual collapse) on `S20`?
- **Model & Budget:** `S20` (`HexBlock-v8`, GLU FFN), `3` seeds, 3-task sequential stream + VoC value head.
- **Arms (5):**
  1. `joint_unfactored_ce_plus_value` (Reproduces Failure #2!)
  2. `phase1_ce_phase2_orthogonal_rlvr` (**Proposed Cure for Failure #2**)
  3. `naive_pre_precond_nullspace` (Negative control: exposes `SC-05` Adam rotation leak!)
  4. `post_precond_csb_gsnp_v2_plus_15pct_replay_plus_asym_sfpe` (**Proposed Full Continual Cure**)
  5. `symmetric_zero_zero_sfpe` (Matched sham exposing `SC-06` dead saddle!)
- **Falsification Criterion:** Arm 2 eliminates Task-A accuracy drop under value supervision (`>= -1 pp`); Arm 4 retains $\ge 90\%$ Task-0 accuracy across 3 switches with `0.0` expansion drift, strictly beating Arms 3 & 5.

### `E-DEC-05` — Hybrid Projective-Tombstone Memory vs. Engineered Recency (`M-THM-13`)
- **Question Resolved:** Does native `FastDeltaKVMemory` ($\mathcal{P}_1$) + sparse `DTSG` spillover beat both learned attention and `RecencySink` on long-horizon overwrite, erasure, and multi-hop deletion at $\le 1.5\times$ step time?
- **Model & Budget:** `S20` trained on horizon $T_{\text{train}} = 32$, tested OOD on $T_{\text{test}} \in \{64, 128\}$ with multi-overwrite & multi-hop key deletion, `3` seeds.
- **Arms (4):** (1) Vanilla learned Transformer attention, (2) Engineered `RecencySink` (strong reference), (3) `FastDeltaKVMemory` (`PDTAM`) alone, (4) `FastDeltaKVMemory` + sparse `DTSG` spillover (**Proposed**), plus (5) Matched-param additive linear attention sham (`CE-51b`).
- **Falsification Criterion:** Arm 4 must beat `RecencySink` by $\ge +10$ pp on multi-hop erasure & stack depth $> d$ while maintaining $\le 1.5\times$ GPU wall-clock `ms/update` on T4 FP16.

### `E-DEC-06` — Factored VoC + Stationary-Cap Stopping vs. Simple Transparent Rule (`M-THM-12`, `M-IMP-04`)
- **Question Resolved:** Does 2-parameter `FactoredVoC` + Double-Bank CRN + Bellman DP + stationary-cap halting (`p_t >= p_inf -> HALT`) beat BOTH unconstrained learned controllers AND simple fixed rules on 2-sensor shared-budget + noisy-refinement tasks?
- **Model & Budget:** `S9/S20` on variable-stake 2-sensor reversal panel (`CE-56`) + multi-step self-revision panel (`p_0 < p_inf` vs `p_0 > p_inf`), `3` seeds, `96`-pair zero-overlap counterfactual eval (`10,000`-resample bootstrap CI).
- **Arms (4):** (1) Unconstrained MLP VoC controller (reproduces Failure #8), (2) Simple myopic threshold rule (strong reference), (3) `FactoredVoC` + Double-Bank CRN + Bellman DP + stationary-cap guard (**Proposed**), (4) Stale-price / shuffled-cost negative control.
- **Falsification Criterion:** Arm 3 must strictly beat Arm 2 in the 2-sensor reversal zone (`CE-56`), incur near-zero over-thinking regret when $p_0 > p_\infty$ (`M-IMP-04`), and pass the `C4-01` causal units-swap flip gate.
