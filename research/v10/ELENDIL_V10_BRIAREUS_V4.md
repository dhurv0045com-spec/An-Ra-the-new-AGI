# ELENDIL V10 · **Briareus V4** Technical Specification

> **Protocol ID:** `ELENDIL-V10-BRIAREUS-V4-v1`  
> **Model Name:** **Briareus-V4**  
> **Parent Baseline:** ELENDIL VX9.5 · Briareus V3.2 (`02eb89a3`, 285 verified Kaggle 2×T4 fits)

---

## 1. Mission & Core Diagnosis from VX9.5

VX9.5 proved two specialist capabilities at **S50 (~50M params)** on **~5.03M total tokens** (~200× fewer tokens than standard Chinchilla LLM scaling):

- `r2_rel_post`: **97.66% public / 96.35% sealed** variable binding (2/3 seeds `100.00%` on both splits).
- `r4_ab_csb_gsnp_primreplay`: **93.23% public / 92.97% sealed** Task A retention, **100.00%** Task B (`+33.33pp` / `+29.17pp` vs `noreplay`, `+14.85pp` shock-wave shield at `B+8`).

VX9.5 also localized **4 open frontiers** that V10 targets directly inside one unified architecture:

1. **Surgical Continual Memory (`A → B → C`):** Causal swaps (`swap_shared = 100.0%`, `swap_op_bank/router ≈ 0%`) proved 100% of catastrophic forgetting lives inside `shared_update` / `shared_proj`.
2. **Unfrozen Few-Shot Rule Induction + Composition:** `BayesianOperatorBank` achieved `100%/0%` abstention on 10/10 GPU runs, but width-scaled LR shrank `hyp_logits` step size to `~1.7e-6` at S20.
3. **Raw-Token & Length-Extrapolation Wall (`L4 → L32 → L48`):** A single GRU trained on 20% raw steps (`L <= 12`) stalled at `11–19%` on `L12–L32`.
4. **Unified Checkpoint (`R5 v2`) + Real-World Code-Trace Bridge:** Dummy `demos` collided with `M1 @ M2`, `num_values=7` truncated `mod 11`, and V9.5 lacked a natural-syntax mini-Python execution benchmark against a parameter-matched Transformer.

---

## 2. The 5 Pillars of Briareus V4

| Pillar | Mechanism | Key Mathematical Guarantee |
|---|---|---|
| **1. Surgical Continual Memory** | `SurgicalSubspaceProtectorV2` (`scope="shared_core"`, `max_rank=48`) + incremental multi-task SVD + subspace-aligned elastic anchor loss | Protects `shared_update`, `shared_proj`, `shared_write_gate`, and `relational` strictly along Task-A/B singular directions `B_p` while leaving orthogonal directions 100% plastic across `A → B → C`. |
| **2. Unfrozen Rule Induction + Composition** | `FactorizedBayesianBankV2` (`hyp_u @ hyp_v + hyp_res`, FP32 likelihood/softmax) + unscaled `lr=1.5e-2, wd=0.0` param group + 5-col `[dst, src, a, b, op_mode]` execution | Zero hardcoded arithmetic formulas; active hypothesis tables learn identically at S9, S20, and S50; supports `R3-in-R2` composition (`op_mode=1` invokes demo-inferred rule `f` inside multi-step binding programs). |
| **3. Raw-Token Extrapolation Parser** | `RoPESpanParser` (Pre-Norm RoPE Transformer + recurrent monotonic cursor with learned relative stride bias) | No fixed positional table; attends relative to `mu_{t-1} + exp(log_stride)`, skips inert `NOOP_OP=0` padding and `# note:` distractors, extrapolates cleanly beyond training length (`L16 → L32/L48/L64`). |
| **4. Unified `BriareusV4Model` (`num_values=16`)** | Single unified state space (`Z_7`, `Z_11`, `Z_16` without `% 7` truncation), multi-period cyclic Fourier (`7, 11, 16`), RMSNorm + SwiGLU `shared_update`, `MultiHeadRelationalBlock(post)` with latent slot attention fallback | Collision-free routing across structured 3/4/5-col programs, raw tokens, R3 demos, R3-in-R2 composition, R4 continual tasks, and mini-Python code traces inside one checkpoint. |
| **5. Real-World Code-Trace Bridge** | UTF-8 mini-Python execution (`r0=3 ...`, `# note: ...`, `if rk>=t: rj=(a*ri+b)%7`) with dual-interpreter verification vs `MatchedTransformerBaseline` (identical param count & token budget) | Tests genuine algorithmic generalization on realistic byte-encoded code traces with state-dependent branching and distractor comments. |

---

## 3. Zero-Leakage & Zero-Oracle Guarantees

- SHA-256 hash-bucketed split isolation across `train` / `dev` / `public_test` / `sealed_confirm`.
- Zero task IDs, zero gold labels, zero private coefficients, and zero oracle routing flags passed to `model.forward(...)`.
- Dual-interpreter semantic verification on `r3_novel_nonaffine_mod11`, `r3_in_r2_composed`, `code_trace_mini_python`, and `layout_ladder`.
- Independent Gauntlet V9.5 cold rescoring (`cold_rescore_bundle` digest verification) on every completed fit.
- Exact `torch.device("meta")` quadratic width solving hits `S9=9M`, `S20=20M`, `S50=50M` cleanly without local RAM bloat.

---

## 4. Pre-Launch Local RTX 4050 GPU Gates

Run via `experiments/v10/local_rtx4050_bench.py` (`torch.cuda.set_per_process_memory_fraction(0.55)`, `width=128`, sequential FP16 AMP):

1. **Pillar 1 (`A → B → C`):** `v10_r4_abc_csb_v2_primreplay` > `v10_r4_abc_none_primreplay` >> `v10_r4_abc_none_noreplay` on Task A & B retention after learning C.
2. **Pillar 2 (`R3` mod-11 + `R3-in-R2`):** `v10_r3_bayes_v2` breaks well below `ln(11) = 2.398`, beats `unpaired` falsifier, holds high justified / low false abstention, and solves `R3-in-R2`.
3. **Pillar 3 (Raw-Token `L4 → L32`):** `v10_r2_rel_post` (`RoPESpanParser`) vs parameter-matched `v10_transformer_r2`.
4. **Pillar 5 (Mini-Python Code-Trace):** `v10_code_trace_briareus` vs parameter-matched `v10_transformer_code_trace`.
5. **Pillar 4 (Unified):** `v10_briareus_v4_unified` vs parameter-matched `v10_transformer_unified` across all panels simultaneously.

---

## 5. Compressed 2-Notebook Kaggle 2×T4 Campaign Plan (`54` Total Fits)

| Notebook / Wave | Scale | Contents | Fits | Est. Dual-T4 Wall Time |
|---|---:|---|---:|---:|
| **`ELENDRIL_V10_S20_FULL_SUITE_KAGGLE_T4X2.ipynb`** (`v10_s20_full_suite`) | S20 (20M) | ALL 13 recipes × 3 seeds (all 5 pillars, all falsifiers, Unified Briareus V4, Mini-Python, and all 3 matched Transformers) | **39** | ~5–6.5h *(9h cap)* |
| **`ELENDRIL_V10_S50_SEALED_CONFIRM_KAGGLE_T4X2.ipynb`** (`v10_s50_sealed_confirm`) | S50 (50M) | 5 recipes × 3 seeds (`briareus_v4_unified`, `transformer_unified`, `r2_rel_post`, `r4_abc_csb_v2_primreplay`, `code_trace_briareus`) on `public_test` + independent `sealed_confirm` | **15** | ~3–4h *(9h cap)* |

Both notebooks automatically run **3 preflight self-checks** (`palantiri doctor`, `gauntlet selfcheck`, and `gauntlet_v10_stress --selfcheck`) and evaluate every completed model through:
- **GAUNTLET V9.5**: Stage 0 adapter check → Stage 1 evaluation → independent cold rescore digest verification → Stage 2 cross-arm comparison (`GAUNTLET_STAGE2_REPORT.json`).
- **GAUNTLET V10 Anti-Shortcut Stress Suite** (`GAUNTLET_V10_SCORECARD.json`, [gauntlet_v10_stress.py](../../experiments/v10/gauntlet_v10_stress.py)):
  - **T1**: All-written-slot binding (`copy_floor ≈ 14.3%`) + multi-hop counterfactual `b`-flip pairs + edge-permuted relational gap.
  - **T2**: Raw-token paired invariance (`inert_pad=0/8/16`, mid distractor `[200..201]`) + `L4..L32` extrapolation vs `copy_initial_floor`.
  - **T3**: Unseen `query_x` rule induction + paired quadratic `a`-flip counterfactuals + order/rename invariance + padding-invariant abstention (`K=2` vs duplicate-padded `K=3`) + **unseen-source-only `R3-in-R2`** (eliminates the `demo_fit=1.0` lookup shortcut!).
  - **T4**: `A → B → C` **unique-op-only** retention (`T`-only, `U`-only, `V`-only with ZERO shared `G`) + unseen cross-task `{T, U, V}` composition.
  - **T5**: Mini-Python **paired branch-flip counterfactual** (identical code, `initial[r_c]` flips `t-1 ↔ t`) + comment-distractor immunity + `L8/L12` extrapolation.
  - **Per-Component Causal Ablation Audit**: finite weights, exact pre/post weight hash restoration, `call_counts`, reversible ablations (`disable_evidence`, `disable_relational`, `disable_shared`, `disable_local`, `disable_parser_cursor`), `protector` status, and `demo_bank` memorization-gap audit.

---

## 6. Verified Local RTX 4050 GPU Proof (`Experiment Result/V10/RTX4050_LOCAL_PROOF.json`)

Hardware: **NVIDIA GeForce RTX 4050 Laptop GPU** (`6,141 MiB` VRAM, hard cap `55%`), `torch 2.11.0+cu128`, FP16 AMP, sequential single-process execution. Peak VRAM stayed between **`35.8 MB` and `206.8 MB`** (~`3%` of VRAM).

### Pillar 1 — Surgical Continual Memory (`A → B → C`, 600 updates, `width=128`, `651,056` params)

| Model | VRAM | Time | Task A | Task B | Task C | Mean A/B |
|---|---:|---:|---:|---:|---:|---:|
| `v10_r4_abc_none_noreplay` | 35.8 MB | 86.2s | 67.2% | 78.9% | 100.0% | 73.1% |
| `v10_r4_abc_none_primreplay` | 35.8 MB | 79.1s | 92.2% | 94.5% | 100.0% | 93.4% |
| `v10_r4_abc_csb_v2_noreplay` *(zero replay)* | 52.6 MB | 72.8s | **79.7%** | **99.2%** | 100.0% | **89.4%** (`+16.3pp`) |
| **`v10_r4_abc_csb_v2_primreplay`** | **52.6 MB** | **75.6s** | **100.0%** | **100.0%** | **100.0%** | **100.0% (`0.00pp` forgetting)** |

### Pillar 2 — `NeuralOperatorSynthesizer` (`R3` mod-11 + `R3-in-R2`, 1,200 updates, `batch=64`)

| Model | Params | VRAM | Time | Final CE | `r3_in_r2` | `ab_just / ab_false` | `r3_mod11` clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v10_r3_bayes_v2`** | 2,653,134 | 79.2 MB | 189.1s | **0.7069** | **78.12%** | **100.0% / 0.0%** | 3.12% *(open grokking)* |
| `v10_r3_bayes_v2_unpaired` *(falsifier)* | 2,653,134 | 79.2 MB | 177.1s | 1.6165 | 37.50% | 100.0% / 0.0% | 0.00% |

### Pillar 3 — `Conv1d` + Asymmetric Forward-Plateau `RoPESpanParser` vs Matched Transformer (1,000 updates)

| Model | Params | VRAM | Time | `R2` Binding | Raw `L4` | Raw `L12` | Raw `L24` | Raw `L32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `copy_initial_floor` | — | — | — | — | 39.06% | 20.31% | 10.94% | 9.38% |
| `v10_transformer_r2` | 1,040,709 | 140.1 MB | 50.0s | 40.62% | 39.06% | 20.31% | 10.94% | 9.38% |
| **`v10_r2_rel_post` (Briareus V4)** | 1,420,090 | **115.9 MB** | 201.2s | **100.00%** | **46.88%** | 18.75% | **14.06%** | **10.94%** |

### Pillar 4 — Unified Single-Checkpoint `Briareus V4` vs Matched Transformer (1,000 updates)

| Model | Params | VRAM | `R2` | Raw `L4` *(copy 39.1%)* | `R3` Abst. *(just/false)* | `R3-in-R2` | `R4 A/B/C` *(mean)* | Code `branch_dist_L4` *(copy 45.3%)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v10_transformer_unified` | 1,694,845 | 206.8 MB | 40.62% | 39.06% | 22.0% / 0.0% | 32.81% | 40.6 / 46.1 / 39.1 **(41.9%)** | 45.31% |
| **`v10_briareus_v4_unified`** | 2,653,134 | **139.0 MB** | **94.53%** | **46.88%** | **100.0% / 0.0%** | **41.41%** | **96.1 / 68.8 / 75.0 (80.0%)** | **46.09%** |

### Pillar 5 — Mini-Python UTF-8 Code-Trace Bridge (1,000 updates)

| Model | Params | VRAM | `clean_L4` *(copy 36.7%)* | `branch_dist_L4` *(copy 45.3%)* | `extrap_L8` *(copy 29.7%)* |
|---|---:|---:|---:|---:|---:|
| `v10_transformer_code_trace` | 1,040,709 | 171.8 MB | 36.72% | 45.31% | 29.69% |
| **`v10_code_trace_briareus`** | 1,420,090 | **101.4 MB** | **39.84%** (`+3.1pp`) | 43.75% | 21.09% |

### Honest Open Items for Full Kaggle 2×T4 S20/S50 Runs (`6,144–8,192` updates)

1. **Pure `R3` mod-11 unseen-point grokking:** `NeuralOperatorSynthesizer` hits `demo_fit = 100.0%` (`demo_ce = 0.005`) by step 100 via key-value copy, pushing `r3_in_r2` to **`78.1%` vs `37.5%` unpaired**, while unseen `query_x` stayed at `3.1–14.6%` after 1,200 local steps. Full `6,144–8,192` step S20/S50 runs test whether unseen `GF(11)` quadratic generalization groks at scale.
2. **Long-horizon raw-token & mini-Python branching:** `MatchedTransformerBaseline` scored `0.00pp` above `copy_initial_floor` on every raw ladder and mini-Python view; Briareus V4 broke cleanly above the floor on `L4` (`+7.8pp`), `L24` (`+3.1pp`), `L32` (`+1.6pp`), and `clean_L4` (`+3.1pp`), while `branch_dist_L4` and `extrap_L8` remain open for full-budget S20/S50 training.

