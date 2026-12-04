# Project AN-RA: Independent Scientific Audit & Generation-C Program Assessment

**Branch:** `neon/hexcore-grand-discovery`  
**Author:** Neon (Generation C Independent Scientific Investigator)  
**Strict Provenance Separation:**
- **Generation A (Original Hexcore Discoveries):** `591d3c5a7fc5ef274fe8274e3f4ffbd51a37a2ae` (`research/xfactor_discovery_001..007/`, `research/c4_priorities_and_retention/`, `anra/core/hexcore_state.py`, `training/hexcore_muon.py`, `training/hexcore_curator.py`)
- **Generation B (Codex Independent GPU Validation):** `7b6579e0c70fb0cf3831945a31a5755a7c6f1843` (`research/hexcore-grand-validation/`)
- **Supporting Branches:** `origin/Elendril` (`19331f41`/`5bbd30f4` & X6 `07a3a189`), `origin/hitchhiker` (`72288106`), `origin/palantiri` (`576322e9`)
- **Generation C (Neon Reconstruction & Program):** `research/neon_hexcore_program/` — local CPU Level A–C qualification verified in `results/local_qualification/nb[1-4]_quick.json`; long 2×T4 GPU sessions pending owner launch.

---

## Part I. Answers to the 10 Core Scientific Questions (Section 46)

### 1. What Hexcore actually discovered
Hexcore did **not** discover an all-purpose Transformer replacement or a single magic architecture called "QIOS." Instead, across Cycles 1–7 and C4P, Generation A uncovered **six fundamental mathematical and optimization obstruction/enabling laws** for compositional neural computation:
1. **The Algebraic Identifiability Floor (Thms 1, 4, 10, 17, 22, 24; CE-1..4, CE-13, CE-17, CE-22, CE-24, CE-28):** Observational symmetries of training words prevent any optimizer from uniquely recovering operators without either symmetry-breaking witnesses or quotient canonicalization. In particular, *ambient centralizer torsion* depends on the concrete representation space $C_{\operatorname{Sym}(X)}(\mathcal{M})$, not the abstract group center $Z(G)$ (Thm 4 Cayley corollary).
2. **Residual Bypass Gradient Starvation (Thms 6A, 15, 21; CE-10, CE-21):** Adding a contractive recurrent operator path in parallel with a residual shortcut $y = W_{\text{byp}} x + M_{a_L}\cdots M_{a_1}x$ attenuates compositional gradients exponentially as $\rho^{2(L-1)}$ (`1/262144` at $L=10, \rho=0.5$).
3. **Metric Geometry Duality (Thms 13, 14, 16; CE-15, CE-16):** No single classical norm ball supports arbitrary-depth composition of both signed orthogonal transforms ($\|R\|_{1\to 1} = 7/5 > 1$) and exact $k$-to-1 discrete state merges ($\|P\|_2 = \sqrt{k} > 1$), whereas Stinespring CPTP density matrices ($\rho = \psi\psi^\top$) quotient out global sign (`42%` sign acc on $SO(3)$ at $12\times$ FLOPs, CE-15). Parallel **Polar $\ell_2 \oplus \Delta_1/\Delta_+$** resolves this up to bounded signed-merge exceptions (`CE-16`).
4. **No-Free-Lunch for Internal Metacognition (Thms 12, 18; CE-14, CE-18):** Strictly internal trajectory invariants (entropy drop, norm, Lyapunov rate, mass conservation) are preserved identically by the label-swap isometry $\Phi(p, 1-p) = (1-p, p)$; sound stopping requires external/partial structural verifiers paired with gauge-challenger queries.
5. **Non-Normal Transient & Spectral Blind-Spot Stabilization (Thm 25; CE-9, CE-25):** Spectral radius $\rho < 1$ fails on finite Jordan shears ($\|J_4^{15}\|_2 = 1754.91$ at $\rho=0.85$), and $\mathbf{1}$-seeded power iteration fails completely on orthogonal spikes (`W^T 1 = 0`, legacy guard reports `0.0000` on $\sigma_{\max}=10$). Certified $\min(\|W\|_F, \sqrt{\|W\|_1\|W\|_\infty})$ checks fix this deterministically.
6. **Memoryless Dormant-Skill Forgetting Mechanics (Thms 19, 26; CE-26):** Replay-free catastrophic forgetting is driven jointly by un-gated weight decay shrinkage, upstream representation drift, isotropic noise rank saturation, and biased readout scaling — and our **Generation C testing uncovered two additional rules (`CE-30`)**: (i) **anisotropic AdamW preconditioning (`exp_avg / sqrt(exp_avg_sq)`) leaks updates back into $(I-Q^\top Q)$ even when backward gradients are projected (`drift = 0.8728` vs `7.15e-7` SGD)**, and (ii) **CSE expansion on hidden-normalized layers breaks invariance (`drift = 1.535`) unless new `w1` rows are initialized inside $\ker(Q_1)$**.

### 2. Which inventions deserve the most serious investigation
1. **Contextual Dual-Cone Compiler-Executor (`N01` / `CDCE`) + `NonDilutedCognitiveRouter`:** Replaces static token-indexed banks (which fail on in-context tasks, **`CE-29`**) with dynamically compiled $\Delta_1 \oplus \text{Polar }\ell_2$ operators executed via an FP32-safe $O(\log T)$ parallel associative scan (`parallel_scan.py`) and non-diluted logit switching.
2. **Elendril `P-Ref` / `X7` + Hexcore Dual-Cone Graft (`E-graft` & `graft_cdce`):** Unconfounded multi-seed replication on a base learner that already solves grammar (`100%`) and X01–X12 (`82.9%`) and injects strictly into `log_p_unified`.
3. **Competent-Parent Continual Nullspace Protection (`MemorylessDSR-V2` + `LowRankSubspaceDSR` `N03`):** Specifically quantifying the exact transition between **low-rank orthogonal zero-forgetting (`0.0000` forget, `1.0000` new acc)** and **high-rank correlated saturation (`CE-Q14`: `rank_q1 = 32 -> 0.0` plasticity vs bounded-rank partial retention)**.
4. **Grounded Metacognitive Stopping (`VerifierResidualStoppingController` `N04`):** Directly solves Hitchhiker Y7's `0/320` learned-halting failure by supplying structural feasibility count & verifier residual (`1.0000` vs `0.6667` PureInternal in CPU qualification).
5. **Repaired Optimizer Routing (`HexCoreMuonV2`) + CE-25 Guard + Repaired Procrustes SG-RBA (`N02`):** Properly isolating hidden Muon updates from AdamW embeddings/readout heads and solving `CE-24` commuting spectra (`err = 0.0` vs legacy `0.6957`).

### 3. Which discoveries were inadequately tested in Generation B
Out of **24** registered mechanisms in `MECHANISM_REGISTRY.json`:
- **14 / 24** received **NO dedicated neural experiment** (`M01` CCGA/SNF, `M02` VOI/QBC/RBA, `M04` PGC, `M05` dual-conservation aux, `M06` Legacy block, `M07` Stinespring, `M08` Polar $\ell_2$, `M09` DualFiber, `M15` operator regularization, `M17` Koopman-SQFL, `M19` geometry ablation, `M20` halting/bisection, `M21` DSR — all 17 `R` jobs halted at the 6% parent gate, `M23` nonlinear/Koopman).
- The remaining **10 / 24** ran inside a **triple-confounded native testbed** (tied unscaled embeddings giving `first_loss = 232.5–331.7`, 53.6% unidentifiable automata under `policy="random"`, static 8-op `ARCT` fed non-contextual `token_embed` on random per-episode 16-state permutations, and `x_lang` diluting `y_state` at 87.5% energy with `0.58^t` decay over 300 tokens).

### 4. Which previous failures are scientifically decisive
- **Decisive Negative (Gen A):**
  - Residual additive Hexcore wrappers get gradient-starved (`CE-10`, Thm 15).
  - Density-matrix CPTP drops sign parity (`42%`, `CE-15`) at $12\times$ FLOPs.
  - Purely internal stopping heads cannot separate `SWAP` wrong attractors (`CE-14`, Thm 12).
  - Plain `1`-vector power iteration misses orthogonal spikes (`CE-25`).
  - Chaotic maps (`z^2 + c`, logistic `r=3.9`) blow up finite Koopman-SQFL (`CE-23`, `L10=17.72` / `L8=167.85`).
- **Decisive Positive Diagnostic (Gen B + Hitchhiker + Elendril):**
  - Public verification (`feasible_answers`) genuinely rescues raw predictions when structured constraints cover candidates (`6.84% -> 15.61%` vs `5.68%` sham), though learned ranking adds only `+0.79 pp` over random when base models are near chance.
  - Elendril `X2`/`X4`/`X6`/`X7` conclusively showed pointer-copy (+30 pp) and broad-fresh coverage (+20.22 pp) are decisive prerequisites, while unresidualized GRU recurrence (`U-k` 0.36%) is decisively broken.
  - Hitchhiker `Y8` localized ~20M categorical regression (`192 -> 6`) to first-edge dot-product key-magnitude collapse (`cosine` rescue `+916/-80` edges frozen).

### 5. Which failures remain ambiguous (and therefore require Generation C re-testing)
1. **Native QIOS Scaling (`S3/S9/S20` at ~5–6%):** Ambiguous in Gen B because tied unscaled embedding init (`std=1.0`, `first_loss=331.7`), `policy="random"` unidentifiability, `x_lang` bypass (0/6,144 flips), and `MemorylessDSR` mode-collapse locked all scales into the exact same majority constant token per `order_seed`.
2. **Optimizer (`O-certified` 4.59% vs `O-adamw` 6.84%):** Ambiguous because Gen B placed `MemorylessDSR.w1/w2` inside Muon at AdamW LR (`1e-3`) AND applied `max_spectral_norm=1.5` globally (jumping step-1 loss `233.37 -> 238.17`!).
3. **Memoryless DSR Retention (`R`):** Completely untested in Gen B because parents never cleared the 85% gate — PLUS Gen B `scientific_worker.py` contained 3 latent bugs (`token_embed.mean(1)` feature mismatch, post-step projection, WD overwrite).
4. **Point-7 (`D`):** 4/5 seeds stayed at 30–47.5% while seed 4 hit 100%, leaving optimizer inertia/basin stability unresolved.
5. **Elendril + Hexcore Graft (`E-graft` 58.52% vs 53.69%):** Single seed (`7`), zero frozen `disable_donor` evaluation executed yet, and 0/16 on 8/10 compositional `C`-families.

### 6. Which mechanisms appear incomplete
- **AR-CT (`ARCTStateBlock`) for in-context rules (`CE-29`):** Static `num_ops=8` matrices indexed by raw `token_embed` cannot bind dynamic per-episode rule tables. Solved in Gen C via `ContextualDualConeExecutor` (`N01`).
- **Continuous SG-RBA under commuting spectra (`CE-24`):** Heuristic eigenspace sign sorting failed `exp4`'s 2-anchor variant (`0.6957`). Solved in Gen C via `repaired_continuous_sgrba` (`N02`, `0.0000` err).
- **DSR on high-rank correlated streams:** Full-rank `Q1` saturates all `in_dim` directions (`rank_q1=32 -> new_acc=0.0` in `nb2_quick.json`), making `LowRankSubspaceDSR` (`N03`) critical to map the Pareto curve against replay/LoRA.

### 7. What supporting capabilities are missing
A compositional core cannot learn without:
1. Healthy embedding/norm init (`std = min(0.02, 1/sqrt(d))`).
2. Strictly identifiable tasks with 4-view crossed `(world_edit x renderer)` controls.
3. A contextual **Reader + Rule Binder** (`PointerRoPE` / `CosineNormalizedRuleExtractor`) feeding compiled operators rather than raw embeddings.
4. Exact FP32 associative parallel scan (`associative_affine_scan`) replacing $T \approx 300$ Python steps (21× slowdown in Gen B) with persistent reset (`reset_bias = -4.0`).

### 8. What can be obtained from Elendril and Hitchhiker
- **From Elendril (`5bbd30f4`):** Healthy GQA/RoPE/QK-Norm/SwiGLU trunk, strictly prefix-causal pointer-copy mixture (+30 pp), FP32 `log_p_unified` injection + `activity_certificate()`, broad-fresh curriculum (+20.22 pp), 22-family 4-view `X7` suite targeting the `0/64` C-family compositional payload wall (`C01–C04, C07, C10`).
- **From Hitchhiker (`72288106`):** Crossed `(world x renderer)` and `(depth x condition)` anti-shortcut task design, 2×2 `(oracle_role x oracle_link)` reader-executor factorization, cosine-normalized Q/K edge addressing fixing 20M scaling regression, and multi-channel sequential Bellman DP reference policies.

### 9. What Palantiri (`576322e9` Level 7) contributes
Used directly inside Generation C (`research/neon_hexcore_program/observatory.py` & `benchmarks/`):
- `detect_truth_leaks` (Truth Firewall), `audit_fp16_autocast_source` (AST static shield), `validate_fp16_autocast_forward_backward` (CPU CUDA-Half emulation), `amp_autocast_context`, `solve_bellman_dp` (exact Regime III VOI oracle), `exact_mcnemar_test` + `bootstrap_paired_families` + `holm_bonferroni_adjust`, `ConfirmLock` custody, `dump_json_safe` / `sanitize_for_json`, and `u0000` preflight gates.

### 10. New Research Directions Pursued in Generation C
1. **In-Context Dynamic Dual-Cone Compilation (`N01: CDCE`)** with $O(\log T)$ FP32 parallel associative scans (turns static algebraic Hexcore into an in-context differentiable rule compiler).
2. **Anisotropic Optimizer Nullspace Protection (`CE-30` Cure) + Bounded-Rank Spectral Sketching (`N03`):** First exact test of where replay-free DSR wins cleanly (`orthogonal_low_rank`) vs where high-rank correlation forces plasticity-retention tradeoffs (`correlated_high_rank`).
3. **Verifier-Residual Metacognitive Stopping (`N04`):** Turning partial structural verifiers from post-hoc answer filters into learned halting/querying controllers.
4. **Hitchhiker Cosine-Addressed Hexcore Hybrid (`Arch E`) & Clean `log_p_unified` Grafts (`Arch D`):** Directly testing whether Hexcore breaks Elendril's `0/64` C-family compositional wall and Hitchhiker's ~20M scaling wall.

---

## Part II. Audit of Generation B (`research/hexcore-grand-validation/`) Against All 12 Design Criteria

1. **Hypothesis clarity:** Well-registered (`EXPERIMENT_REGISTRY.json`), **except** `mechanism_followup.py` and `F/O/S` never isolated static-op capacity vs missing reader.
2. **Faithful mechanism wiring:** Failed on 4 counts — `memory_dsr` had wrong `_feature_batch`, `O-certified` Muon'd `DSR.w1/w2` + capped all layers at `1.5`, `ARCT` got raw `token_embed`, and `Router` concatenated diluted `y_state` with `x_lang`.
3. **Suitable environment:** **No** for `public_machine` under `policy="random"` (53.6% unidentifiable automata edges) and mismatched to static global ops (`CE-29`). **Yes** for `E-graft` (`X6` R-Ref).
4. **Prerequisites acquired:** Native parents stayed at `6.0–6.7%` (random chance) due to `first_loss=233..332` tied-embed bug; `R` properly gated at 85%.
5. **Equivalent information:** Matched in `E-graft` quartet; mismatched in `O` (`LR=1e-3` AdamW scale only) and `S` (constant mode collapse inflated QIOS's conjunction metric over non-collapsed RoPE).
6. **Gradient flow:** Reset decay `0.58^t` (`0.58^250 ~ 10^-60`) + huge early LM loss (`40x` answer loss) starved transport gradients; verified by `0/6,144` answer flips.
7. **Output generation causal effect:** Checked cleanly in `E-graft` code path (`historical_worker.py`), zero causal effect in native `QIOS` (`mechanisms.md`), frozen donor-off audit still missing for `E-graft` checkpoint.
8. **Public identifiability:** Missing in Gen B native `policy="random"`; verified **100% (`256/256`)** in Generation C `HEX-V3` execution splits.
9. **Training budget:** 64 steps in `mechanism_followup.py` was far too short (`7.03%->7.16%`) to test alignment-vs-reasoning coupling.
10. **Controls:** Gen B had exemplary shams (`sham`, `dense`, `shifted-mask`) that caught non-effects cleanly — proving the value of strict controls even when base training failed.
11. **Decisiveness:** `E-graft` +4.83 pp is promising (single seed); native `QIOS`/`S`/`O`/`R` results are **non-decisive (confounded)** and cleanly re-tested in Generation C.
12. **Unresolved & Addressed in Generation C:** Static-vs-contextual op compilation (`NB3`), true competent-parent DSR retention (`NB2`), multi-seed `X7/HEX-V3` graft confirmation (`NB4`), proper Muon parameter routing (`NB1`), and ~20M cosine-vs-dot scaling (`NB3`).
