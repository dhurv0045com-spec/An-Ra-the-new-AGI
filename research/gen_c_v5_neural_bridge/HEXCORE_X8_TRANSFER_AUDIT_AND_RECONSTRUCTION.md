# HEXCORE Gen C-V5 — Independent Scientific Feedback, Elendril V8-X8 Transfer Audit, and Neural Mechanism Reconstruction

**Audit Targets:**
- **Elendril V8-X8 GPU Campaign:** commit `84570d50` (69 GPU jobs on `S20` / `S50`; `experiments/x8/{models,objectives,data,hexcore,worker}.py`, `Experiment Result/V8-X8/*`)
- **Palantiri Level 8 Runtime:** commit `ca5bcef` (`anra_v5/planthir/runtime.py`)
- **GAUNTLET v1.0 Framework:** commit `e2c1bad` (`gauntlet/contracts/schemas.py`, `gauntlet/registry/{catalog,bootstrap}.py`)

**Strict Epistemic Policy:** Every result below is explicitly tagged by its true evidence tier:
1. `[PROVEN-MATH]` — exact rational $\mathbb{Q}$ proof or inductive theorem (`proof_gen_c_v5_theorems.py`, 5/5 verified).
2. `[EMPIRICAL-SPECIALIZED]` — exact symbolic / controlled synthetic regime.
3. `[EMPIRICAL-LOCAL-BRIDGE]` — 5-seed mixed-token / shared-backbone neural bridge simulation in Node.js (`exp_v5_1..4.mjs`). **Not equivalent to 20M–50M GPU Transformer convergence.**
4. `[STATIC-PYTORCH-QUALIFIED]` — production PyTorch module (`anra/core/hexcore_state.py`, `training/hexcore_muon.py`) AST/syntax-verified locally without CUDA; requires future GPU S20/S50 confirmation.
5. `[GPU-CONFIRMED-NEGATIVE]` — observed failure on real Elendril V8-X8 S20/S50 GPU runs (`84570d50`).
6. `[UNRESOLVED]` — open problem not yet solved at full neural scale.

---

## 1. The Specialized-to-Neural Transfer Gap

Elendril V8-X8 (`84570d50`) proved an uncomfortable truth: **achieving `100%` in an isolated algebraic or single-layer fixture does NOT imply transfer into a shared 20M–50M neural backbone.** Auditing X8 line-by-line identified **9 hidden assumptions** that held in Gen C-V3/V4 micro-fixtures and silently broke in S20/S50:

| # | Hidden Fixture Assumption | What Actually Happened in Elendril S20/S50 (`84570d50`) | Survives Shared Neural Backbone? |
|---|---|---|---|
| 1 | **100% computational token stream** | 80–95% of LM tokens are ordinary syntax/formatting; convex routing pushed `alpha -> 0.005` (`CE-37`) | **NO** — requires Residual-Delta mixing (`Thm 34`) |
| 2 | **Matched logit scales** | `models.py:229` passed `z_lang = log_p_unified` (`[-15, 0]`) against raw `z_state` (`std=0.02`) (`DEF-16`) | **NO** — requires dual-stream Soft-RMS calibration |
| 3 | **Independent optimizer & LR** | `objectives.py:165` routed `G-FEEDBACK` to `HexCoreMuonV2` (misreported as AdamW, `DEF-17`) and damped state LR `0.2x` (`DEF-18`) | **NO** — requires explicit `OptimizerReceipt` + decoupled LR |
| 4 | **Known operator IDs & explicit state** | `hexcore_executor` received noisy `emb + 0.25*dec_h` without clean operator extraction | **PARTIAL** — requires learned operator projection + latent probe |
| 5 | **Identical train/eval format** | N08 `traj_sup=True` changed target format to `STEP1..STEPL ANSWER:val` (`CE-40`), collapsing transfer `31.25% -> 1.04%` | **NO** — requires format-invariant latent internalization (`Thm 37`) |
| 6 | **Single-layer MLP continual test** | N09 guarded ONLY a tiny output projection (`4.61e-9` head drift) while 20.4M shared trunk rotated freely -> `75.0 pp` forgetting (`DEF-20`, `CE-39`) | **NO** — requires layerwise trunk protection (`Thm 36`) |
| 7 | **Negligible per-step SVD cost** | Exact per-step spectral clipping + GPU-CPU `.item()` sync slowed S20 `14.7x` (`110s -> 1,622s`) and S50 `28.9x` (`120s -> 3,469s`) | **NO** — requires Weyl-certified O(1) amortization (`Thm 35`) |
| 8 | **Clean offline splits & distinct targets** | `x8_training_batch()` bypassed `_canonical_split_bucket` (`DEF-21`) and emitted `DBL(0)==NEG(0)==0` counterfactuals (`CE-41`, `5/138`) | **NO** — requires fail-closed `CanonicalSplitCustody` + `y_a != y_b` |
| 9 | **Connected verifier & control loop** | `models.py:265` zeroed `struct_res` and the generation loop ignored `halt_logit` (`DEF-22`) | **NO** — requires executed closed-loop controller (`Thm 38`) |

**Mathematical Guarantees That DO Survive Shared Backbones:**
- **Weyl spectral triangle inequality (`Thm 35`):** Exact for any 2D matrix regardless of model depth, because `||W + dW||_2 <= ||W||_2 + ||dW||_2` is purely linear-algebraic.
- **Exact blockwise zero-init drift (`Thm 31` & `Thm 36`):** Adding zero-output residual adapters at every layer guarantees `0.000000` immediate output drift for arbitrary deep non-linear backbones.
- **No-Free-Lunch Internal Metacognition (`Thm 12 / CE-14`) & Fail-Closed Split Custody (`Thm 38`):** Architecture-independent invariants.

---

## 2. N07 — Router Collapse Forensics, Independent Optimizer Comparison & Reconstruction

### 2.1 Root Cause of X8 Router Collapse (`DEF-16`, `DEF-17`, `DEF-18`, `CE-37`)
Why did X8's negative-discovery fixture show `576x` stronger state-pathway gradients while production S20/S50 runs (`H7`, `G-FEEDBACK`, `H-S50-INT`) all collapsed to `alpha ~= 0.0049–0.0056`?
1. **CE-37 (80/20 Mixed-Token Convex Collapse, `[PROVEN-MATH]`):** Under convex mixing `z_mix = (1-a) z_L + a z_S`, on the 80–95% syntax tokens where `z_L` already predicts well and `z_S` is uncalibrated, exact $\mathbb{Q}$ analysis (`Theorem 34`) yields expected `dL/dalpha = +22/125 > 0`, driving `alpha -> 0` even when `z_S` is accurate on the 20% computational tokens!
2. **DEF-16 (Log-Prob vs Raw Logit Hijack):** `experiments/x8/models.py:229-230` passed `log_p_unified` (`[-15, 0]`) against raw `z_state` (`std=0.02`) without Soft-RMS normalization.
3. **DEF-17 (Optimizer Misattribution Bug):** In `experiments/x8/objectives.py:165`, `build_x8_optimizer` routed **both** `hexcore-combined` (`H7`, `4.2%`) and `n07-decoupled-ce` (`G-FEEDBACK`, `20.8%`, `1,495.7s` runtime) to **`HexCoreMuonV2`**, NOT `AdamW`! Both runs had collapsed `alpha ~= 0.005`; `G-FEEDBACK` only beat `H7` because it had `trajectory_supervision=False`, avoiding X8's N08 trace-format cliff!
4. **DEF-18 (6-Factor Distinction):** Gradient availability (`576x` in fixture) != state competence != router calibration != causal contribution!

### 2.2 Theorem 34 Reconstruction (`ResidualCompetenceRouter`, `N07-v5`)
- Replaces convex blending with **calibrated residual-delta mixing**: `z_mix = SoftRMS(z_lang) + alpha(h_t) * SoftRMS(delta_state)`.
- On syntax tokens where `delta_state = 0`, `dL/dalpha = 0` identically (Theorem 34 exact $\mathbb{Q}$ proof: `0` syntax gradient, `-12/25 < 0` overall lifting `alpha`).
- Language trunk trains cleanly on `SoftRMS(z_lang)` with zero interference; `delta_state` trains against `detach(z_lang)` weighted by language error `0.08 + 0.92*(1 - p_lang_y)`.

### 2.3 Exp V5-1 Part A — 5-Seed Mixed-Token Neural Bridge (85% Syntax / 15% Unseen `L=4` Comp, NO Oracle Flag) `[EMPIRICAL-LOCAL-BRIDGE]`

| Arm | Syntax Acc | Comp `L=4` Acc | C4-01 Causal Drop | `alpha_syntax` | `alpha_comp` | Selectivity Gap |
|---|---:|---:|---:|---:|---:|---:|
| `legacy_coupled_polarized` | `1.000` | `0.416` | `0.252` | `0.001` | `0.564` | `0.563` |
| `x8_n07v3_logprob_mismatch` | `1.000` | **`0.254`** | **`0.060`** | `0.011` | **`0.950`** *(misleading!)* | `0.939` |
| `gen_c_v4_softrms_convex` | `1.000` | `0.505` | `0.313` | `0.039` | `0.855` | `0.816` |
| **`gen_c_v5_residual_router`** | **`1.000`** | **`0.728`** | **`0.558`** | **`0.017`** | **`0.982`** | **`0.965`** |

- **Critical Scientific Insight:** Notice `x8_n07v3_logprob_mismatch` reached `alpha_comp = 0.950` yet had only `25.4%` accuracy and `+6.0 pp` causal drop — directly confirming that a large routing coefficient alone does NOT prove state competence or causal contribution! `gen_c_v5_residual_router` lifts `comp_L4` by **`+47.4 pp`** and causal drop **`9.3x`** (`0.060 -> 0.558`) with `100.0%` syntax preservation.
- **Honest Limitation:** `comp_L4 = 0.728` (not `1.000`) because rare-token (`15%`) BPTT over 3 non-abelian operators from terminal-only labels retains local minima without step supervision, and GPU S20/S50 transformer validation remains pending.

---

## 3. N08 — Genuine Computational Internalization vs Trace Imitation

### 3.1 Root Cause of X8 N08 Failure (`DEF-19`, `CE-40`)
- **`DEF-19` (`[PROVEN-MATH]` Theorem 37):** In `experiments/x8/objectives.py`, `_trajectory_step_weights` multiplied every eligible token by `1.5`, which cancels algebraically in `_masked_token_ce`: exact $\mathbb{Q}$ proof gives `249/160 == 249/160` (an exact zero-effect no-op!).
- **`CE-40` (`[PROVEN-MATH]` Theorem 37):** Setting `trajectory_supervision=True` altered prompt/target format to `STEP1..STEPL ANSWER:val` (`8*L + 10` tokens). At `L=4`, trace length `42 > 32` truncates the answer token, explaining X8's `31.25%` (`L=3` dev) -> `1.04%` (`L=4..6` transfer) cliff!

### 3.2 Reconstruction (`LatentInternalizedCDCE`, `N08-v5`) & Exp V5-2 (5 Seeds, Identical Autonomous Eval) `[EMPIRICAL-LOCAL-BRIDGE]`
`LatentInternalizedCDCE` keeps the prompt and output format **100% identical** to ordinary terminal CE (`S0 OP1..OPL -> ANSWER`), supervising internal latent states `h_t` via a training-only auxiliary probe (`aux_state_probe`) at coprime steps (`Thm 33`) that is completely discarded at inference:

| Arm (ALL evaluated under IDENTICAL autonomous terminal-only format) | Dev `L=3` | Train-Len `L=6` | Transfer `L=5` | Transfer `L=8` | Transfer `L=12` |
|---|---:|---:|---:|---:|---:|
| `terminal_only_ce` | `0.160` | `0.165` | `0.175` | `0.152` | `0.175` |
| `x8_weight_1p5x_noop` (`DEF-19`) | `0.160` | `0.165` | `0.175` | `0.152` | `0.175` |
| `x8_trace_imitator_format_shifted` (`CE-40`) | `1.000` | **`0.000`** | **`0.000`** | **`0.000`** | **`0.000`** |
| **`n08_v5_latent_internalized`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** |

- **Honest Limitation:** `LatentInternalizedCDCE` requires training-time intermediate state targets (at sparse coprime steps `gcd(t, m) = 1`) to break periodic terminal non-identifiability (`CE-32`/`CE-36`); discovering intermediate latent states with ZERO process supervision on arbitrary natural language remains `[UNRESOLVED]`.

---

## 4. N09 — Continual Learning Across Shared Neural Backbones

### 4.1 Why X8 Head-Only N09 Forgot `75.0 pp` (`DEF-20`, `CE-39`)
- **`CE-39` (`[PROVEN-MATH]` Theorem 36):** Protecting ONLY the output head (`(W2_new - W2_old) Q_old^T = 0`) achieves **`0.000000`** head drift on `Q_old` (`4.61e-9` in X8) while an unconstrained shared trunk rotation `W1_new != W1_old` produces **`1.0` (`100%`) Task-0 output error**!
- **`Theorem 36` (`LayerwiseGSNPAdapter`, `N09-v5`):** Protects EVERY linear layer in the shared backbone via frozen consolidated trunks + zero-init expandable low-rank residual adapters (`B_down = 0`, Theorem 31 blockwise normalization) + 2-cluster multimodal Gaussian sketches + autonomous unknown-boundary shift detection.

### 4.2 Exp V5-3 — 5-Seed Shared-Backbone Continual Benchmark (5 Tasks, Bimodal Task 2, Unknown Boundaries, Strictly Larger Replay Control) `[EMPIRICAL-LOCAL-BRIDGE]`

| Method | Avg5 Acc | Peak Plasticity | Avg Forgetting (4 Old) | Task-0 Final | Task-2 Multimodal | Trunk Drift | Params (+Replay Floats) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive_ft` | `0.417` | `0.758` | `0.426` | `0.252` | `0.340` | `9.093` | `412` |
| `ewc_diagonal` | `0.341` | `0.644` | `0.378` | `0.233` | `0.375` | `7.218` | `412` |
| `x8_head_only_n09_dsr` (`DEF-20`) | `0.402` | `0.763` | **`0.452`** | `0.217` | `0.307` | **`10.050`** | `412` |
| `equal_cap_replay16` *(strictly larger budget!)* | `0.511` | `0.757` | `0.307` | `0.395` | `0.438` | `9.573` | `1500` (`+960` replay) |
| **`n09_v5_layerwise_gsnp_adapter` (`rank=4`)** | **`0.597`** | **`0.597`** | **`0.000`** | **`0.807`** | **`0.520`** | **`0.028`** | **`1468`** (`0` replay) |
| *Sensitivity ref: `n09_v5` (`rank=8`)* | *`0.691`* | *`0.692`* | *`0.001`* | *`0.803`* | *`0.670`* | *`0.033`* | *`2524` (`0` replay)* |

- **Key Findings & Honest Trade-Offs:**
  1. Reproduces X8's exact failure: `x8_head_only_n09_dsr` suffers **`45.2 pp`** forgetting (slightly worse than naive FT `42.6 pp`) because trunk drift hits `10.050`!
  2. `n09_v5_layerwise_gsnp_adapter` (`rank=4`, `1468` params, `0` raw replay) beats a strictly larger `equal_cap_replay16` (`1500` params + `960` stored replay floats) by **`+8.6 pp` `avg5`** (`0.597` vs `0.511`), cuts trunk drift **`359x`** (`10.050 -> 0.028`), achieves **`0.000`** forgetting, and detects `4/4` unknown boundaries with `0` false return triggers.
  3. **Honest Plasticity-vs-Capacity Boundary:** Locking the trunk and restricting each new task to compact `rank=4` adapters lowered new-task peak plasticity (`0.597` vs `0.757` full-trunk replay; recovering to `0.692` at `rank=8` with `2524` params). Moreover, input-sketch gating remains bounded by `CE-33` (overlapping/identical input distributions across contradictory tasks cannot be separated without task context).

---

## 5. `HexCoreMuonV3` — Weyl-Certified Amortization & Honest AdamW Comparison

### 5.1 Theorem 35 & CE-38 (`[PROVEN-MATH]`)
- **Inductive Quintic NS Bound:** On `[0, 1]`, the quintic Newton-Schulz polynomial `p(x) = 3.4445x - 4.7750x^3 + 2.0315x^5` satisfies `max p([0, 1.21]) = 1.202369 < c_NS = 5/4 = 1.25` for **ALL** `k >= 1`.
- **Weyl-Certified O(1) Guard:** Tracking `U_{t+1} = (1 - eta*wd)*U_t + eff_alpha * 1.25` mathematically guarantees `||W_t||_2 <= U_t <= tau` at EVERY step with **zero GPU-CPU `.item()` syncs** when `U_{t+1} <= tau` (`0` exact checks over 1,000 typical S20 steps!).
- **CE-38 (Naive Periodic Clipping Refuted):** Checking every 16 steps violates `tau = 1.0` on 15/16 steps, peaking at **`19/4 = 4.75`**!

### 5.2 Exp V5-1 Part B — Independent AdamW vs MuonV2 vs Naive Periodic vs MuonV3 (5 Seeds) `[EMPIRICAL-LOCAL-BRIDGE]`

| Regime | Optimizer | Final MSE | Exact Spectral Checks (/180) | Violations (`> tau`) | Max Observed `sigma` |
|---|---|---:|---:|---:|---:|
| **Tight Ceiling (`tau=1.45`, CE-38 stress)** | `adamw_independent` | `0.00000` *(unconstrained)* | `0.0` | **`164.6`** | `1.943` |
| | `muon_v2_x8_unamortized` | `0.00332` *(over-damped)* | **`180.0`** | `0.0` | `1.448` |
| | `muon_naive_periodic16_ce38` | `0.00146` | `11.0` | **`110.2`** | **`1.801`** |
| | **`muon_v3_weyl_certified`** | **`0.00157`** (`2.1x` < V2) | `122.4` | **`0.0`** | **`1.450`** |
| **Loose Ceiling (`tau=2.50`, typical S20/S50)** | `adamw_independent` | **`0.00000`** | `0.0` | `0.0` | `1.943` |
| | `muon_v2_x8_unamortized` | `0.00313` | **`180.0`** | `0.0` | `1.490` |
| | **`muon_v3_weyl_certified`** | **`0.00015`** (`21x` < V2) | **`5.2`** (**`34.6x` fewer!**) | **`0.0`** | `1.986` |

- **Honest Conclusion:** When spectral stability bounds are NOT needed (well-conditioned non-recurrent layers), **plain `AdamW` is already optimal (`0.00000` MSE, `0` overhead)** — we do NOT claim Muon universally beats AdamW! Where strict recurrent/operator spectral bounds ARE required, `HexCoreMuonV3` eliminates X8's `0.2x` over-damping (`21x` lower MSE) and `34.6x` of spectral check overhead while maintaining **exact `0` violations** (unlike naive periodic clipping's `110.2` violations).

---

## 6. Reconstructed Curator (`CanonicalSplitCustody` + `AdaptiveEpistemicCurator`)

- **Fixes X8 `DEF-21` & `CE-41`:** Enforces fail-closed SHA-256 `CanonicalSplitCustody` (`0` eval leaks, immutable `exposure_digest`) and guarantees `y_a != y_b` on `100%` of counterfactual pairs (eliminating X8's `5/138 = 3.62%` `DBL(0)==NEG(0)==0` collisions), with **ZERO access to held-out answers**.
- **Exp V5-4 Part A (5 Seeds, Fixed Capacity, Transfer `L=4`) `[EMPIRICAL-LOCAL-BRIDGE]`:**
  - Scarce budget **`N = 4`**: `curator_v2_adaptive_eig` achieves **`1.000` transfer / `1.000` exactID / `0.0` leaks / `0.0` degenerate**, beating `random_broad` (`0.724` xfer / `0.600` exactID) and `x8_curator_degenerate` (`0.721` xfer / `0.8` leaks / `0.4` degen).
  - Moderate budget **`N = 8`**: `random_broad` catches up to **`1.000`** (`0` leaks) while `x8_curator_degenerate` STILL trails (`0.848`, `3.0` leaks!).
- **Honest Boundary:** Adaptive EIG curation delivers large gains in the **scarce-data regime (`N <= 6`)** and saturates once broad random data covers all algebraic generators (`N >= 8`). Scaling Bayesian version-space EIG beyond finite symbolic/structured operator families to open-domain neural representations remains `[UNRESOLVED]`.

---

## 7. Executed Closed-Loop Metacognition (`ExecutedMetacognitiveController`, `D04-v2`)

- **Fixes X8 `DEF-22`:** Wires `structural_residual`, `top1_prob`, `margin`, `state_delta`, and `challenger_disagreement` directly into an executed 5-action inference loop (`CONTINUE_COMPUTE`, `REVISE`, `QUERY_EVIDENCE`, `ABSTAIN`, `TERMINATE`) using inference-time observable signals ONLY. Never accepts stability/confidence alone (`CE-14` safe!).
- **Exp V5-4 Part B (5 Seeds) `[EMPIRICAL-LOCAL-BRIDGE]`:**
  - `x8_disconnected_halt_logit`: utility **`-0.386`**, `30.7%` correct, **`69.3%` wrong**, `0.0%` CE-14 safe.
  - `ce14_pure_internal_stability`: utility **`+0.006`**, `50.7%` correct, **`49.3%` wrong**, `0.0%` CE-14 safe.
  - **`d04_v2_executed_controller`**: utility **`+0.754`**, **`80.0%` correct**, **`0.0%` wrong**, `20.0%` abstained, **`100.0%` CE-14 safe**!
- **Honest Limitation:** Safety is strictly bounded by partial verifier soundness and coverage (`CE-18`). Where no partial structural/invariant checker exists, metacognitive verification cannot conjure soundness from internal activations (`Thm 12`).

---

## 8. Six-Question Scientific Audit of ALL 10 Remaining HEXCORE Mechanisms

*(Historical readiness labels explicitly ignored; every mechanism re-evaluated from first principles against X8 evidence.)*

| # | Mechanism | 1. Genuine Discovery? | 2. Proven vs Assumed? | 3. Hidden Dependencies | 4. Realistic Neural Failure Mode | 5. Simpler Baseline | 6. Verdict |
|---|---|---|---|---|---|---|---|
| 1 | **`LowRankSubspaceDSR` (`D01`)** | **Yes** — bounded-rank nullspace avoids Thm 19 freeze | Proven on linear/single-layer MLP (`NB2` GPU); **assumed** for multi-layer trunks | Frozen/guarded upstream features; post-AdamW `enforce_nullspace_invariance_()` | **`CE-39` trunk rotation** (`75 pp` forgetting in X8 when applied head-only) | LoRA + small replay buffer | **Keep ONLY inside Layerwise `N09-v5`**; retire head-only use |
| 2 | **`associative_affine_scan` (`D02`)** | **Yes (Engineered)** — $O(\log T)$ FP32-safe scan | Exact linear algebra for affine recurrences | Per-head $d_h \le 16$; FP32 accumulation | Memory bandwidth bottleneck at $d_h > 32$ | PyTorch/Triton chunked linear attention / Mamba2 SSD | **Keep as utility kernel** for small-$d_h$ state blocks |
| 3 | **`ContractiveOperatorBank / DualFiber` (`D05`)** | **Yes (Math)** — Thm 13 separates `Delta1` merges vs `Polar L2` rotations | Exact norm-geometry theorem (`NB1` GPU) | Knowing/routing which fiber a token needs | Router collapse starves fibers in shared LMs (`DEF-11/16`) | Standard unconstrained linear projections + LayerNorm | **Conditional** — pair with `N07-v5` & `N08-v5` |
| 4 | **`CDCE / AdaptiveFiberCDCE` (`D09/D15`)** | **Partial** — solves `CE-29` static-bank limit, but needs process supervision | Proven on symbolic/text-rendered worlds with step supervision | Needs step-level latent targets (`N08-v5`) or converged parent (`>=80%`) | Collapses to marginal bias under terminal-only CE (`NB3/NB4`) | Standard Transformer with chain-of-thought (when trace fits) | **Research-grade** — test GPU S20/S50 under `N08-v5` format parity |
| 5 | **`repaired_continuous_sgrba` (`D08`)** | **Yes (Specialized Math)** — aligns orthogonal latent gauges | Exact for orthogonal conjugacy (`NB1` GPU) | Near-orthogonal continuous gauge + anchor orbits | Fails on non-orthogonal / nonlinear Transformer residual streams | Linear CKA / Procrustes on paired activations | **Specialized diagnostic only** — do not claim general NLP alignment |
| 6 | **`ARCTStateBlock` (`D12`)** | **Partial** — stream isolation fixes `CE-10` starvation | Local & historical `R-Ref` only; not yet multi-seed confirmed on S20/S50 | `allow_skip_slot=False` (`CE-27`), isolated readout head (`CE-21`) | Unsupervised operator slot collapse on natural language | PointerRoPE + standard attention | **Opt-in experimental** — keep `use_hexcore=False` default |
| 7 | **`HEX-V3` 4-View Benchmark (`D06`)** | **Yes (High Value)** — exposes majority-token & renderer shortcuts | 1024/1024 oracle exact, 0 overlaps | Synthetic symbolic families | Does not measure open-domain natural language fluency | Standard synthetic algorithmic suites (Dyck/Scan) | **Keep as permanent anti-shortcut gate** |
| 8 | **`Palantiri L7 Observatory` (`D06`)** | **Yes (High Value)** — caught `DEF-10` & FP16 bugs | Proven engineering infrastructure | Needs Palantiri L8 upgrades (`OptimizerReceipt`, `extra_state`) | Missed X8 `DEF-17` (optimizer lie) & `DEF-19` (1.5x weight no-op) | Custom ad-hoc logging | **Upgrade with Palantiri L8 contracts + `HX01–HX10`** |
| 9 | **`Counterfactual Fault Bisection` (`D04`)** | **Yes (Math)** — $\lceil \log_2 L \rceil + 1$ fault localization | Proven exact; explicitly bounded by `CE-19` erasure | Inspectable intermediate states + step oracle | Fails silently if irreversible erasure masks upstream error (`CE-19`) | Linear step-by-step trace checking ($O(L)$) | **Keep for long-horizon (`L >= 16`) verifiable traces** |
| 10 | **`EndoPGC`, `StinespringCPTP`, `Koopman-SQFL`** | **Negative Knowledge (Valuable Refutations)** | Mathematically refuted (`Thm 9`, `CE-15`, `CE-23`) | N/A | Sign erasure (`1860x` MSE), saddle capture, chaotic divergence (`4,410` MSE) | `PolarVector`, standard GD, local linearization | **Permanently Retired** — preserve in Negative Registry only |

---

## 9 & 10. Direct Collaboration with GAUNTLET (`HX01–HX10`) & Palantiri Level 8

- **GAUNTLET Permanent Pack (`research/gen_c_v5_neural_bridge/gauntlet_hexcore_pack.py`):** 10 zero-GPU diagnostic testers (`HX01`–`HX10`) matching `gauntlet/contracts/schemas.py` (`e2c1bad`), executing **10/10 PASS** with mandatory **dual-gate verification** (every tester both validates the repaired mechanism AND catches the planted X8/counterexample defect). Companion memo: `GAUNTLET_AGENT_FEEDBACK.md`.
- **Palantiri Level 8 Platform RFC (`research/gen_c_v5_neural_bridge/PALANTIRI_L8_FEEDBACK_AND_SPEC.md`):** Audited `anra_v5/planthir/runtime.py` (`ca5bcef`) and specified 6 concrete native protocols (`OptimizerReceipt`, `DynamicCapacityProtocol` + `migrate_optimizer_state`, `StatefulMechanismProtocol`, `RecurrentStateProtocol` + C4-01 causal eval, `ClosedLoopReasonerProtocol`, and `CanonicalSplitCustody` manifest).

---

## 11. Honest Remaining Open Problems (No Premature GPU Claims)

1. **No GPU S20/S50 Confirmation Yet for Gen C-V5:** All Gen C-V5 reconstructions (`N07-v5`, `N08-v5`, `N09-v5`, `HexCoreMuonV3`, `AdaptiveEpistemicCurator`, `ExecutedMetacognitiveController`) are verified by exact $\mathbb{Q}$ theorems, 5-seed local neural bridge experiments, and static PyTorch checks. **None of them are claimed GPU-confirmed at S20/S50 scale yet.**
2. **Unsupervised Latent Process Discovery (`N08`):** Discovering multi-step internal operators purely from terminal language modeling loss without sparse coprime latent probes remains unsolved.
3. **Plasticity-vs-Growth Trade-Off in `N09-v5`:** Achieving full-trunk single-task plasticity (`0.757+`) simultaneously with `0.000` forgetting and sub-linear parameter growth over `T >> 16` overlapping multimodal tasks remains an open research frontier.
4. **Recommendation Before Any GPU Spend:** Implement Palantiri Level 8 P0/P1 contracts (`OptimizerReceipt`, `CanonicalSplitCustody`, native C4-01 eval) and register `HX01–HX10` in GAUNTLET **before** running a single focused verification job — do NOT launch another blind 69-job GPU sweep.
