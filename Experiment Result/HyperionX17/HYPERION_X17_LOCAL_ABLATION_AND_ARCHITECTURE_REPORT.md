# Hyperion X17 (`hyperion-x17-v1`) — Architecture, Native Verification & Local RTX 4050 Ablations

- **Branch:** `hyperion-x17` (branched from `anra-hexcore` at `075fd51d`)
- **Evaluation ID:** `hyperion-x17-v1` | **Checkpoint Format:** `hyperion_x17.1`
- **Target Full Scale (`scale_22m`):** `20,909,614` genuinely active trainable parameters (`d_model=576, n_heads=9, n_kv_heads=8, d_kv=16, n_experts=8, top_k=2, M=4, d_hyp=64, max_thought_steps=4, vocab_size=260`)
- **Local Ablation Scope:** Compact-scale (`~0.92M` params) NVIDIA RTX 4050 (`cuda:0`, 6 GiB VRAM) mechanism validation and v1.0 vs v1.1 A/B check. **Full `~20.91M` Kaggle 2×T4 (`sm_75`, `BF16=False`, `FP4=False`) confirmation is PENDING.**

---

## 1. Architectural & Algorithmic Upgrades over ASTRA Cornerstone v3

1. **Exact Chunkwise WY-Factorized Gated Delta-State Memory (`chunk_delta.py`):**
   - Replaces `torch.linalg.solve_triangular` (eliminating cuSOLVER and PyTorch's thread-unsafe CUDA lazy-wrapper race) with pure-matmul 8×8 nilpotent doubling + block-recursive Schur complement inversion and a 2-matmul analytic backward.
   - Supports exact `O(1)` streaming recurrence (`delta_state_step`), clean `doc_ids` boundary resets (`lam_t == 0`), carryable `final_delta_state: {global, reasoner}`, and causal surprise-driven `trust_reset`.
   - **Critical `ARCH05` fix caught & verified:** each thought step `k` starts from `s_reas_init` (never `s_reas_last`), preventing future tokens from leaking backward across thought iterations.
2. **Differentiable Multi-Hypothesis Belief Bank (`M = 4`, BALAH DIA-29..34):**
   - Maintains `H: [B, T, M, d_hyp]` and `log_w: [B, T, M]` with causal log-Bayes evidence accumulation, conflict-driven dormant-slot recruitment, and mass-conserving soft merging (`cos > 0.85`).
3. **FiLM Step- & Hypothesis-Modulated Reusable Operators (`use_step_film`):**
   - Modulates reasoner input and post-MoE residual via `0.5 * tanh(gamma)` conditioned on `[step_film_emb[k] + sin_emb, hyp_summary]`.
4. **Causal Induction-Head Attention Bias (`use_induction_bias`, Hitchhiker Y11):**
   - Adds strictly causal learnable `ind_scale[:2]` bias on heads `< 2` matching `tok[t] == tok[s-1]` within the same document.
5. **Token-Selective Adaptive Depth (`depth_mode="token_adaptive"`):**
   - Halted tokens (`1 - rem >= exit_threshold`) are frozen and skipped via sparse gather in belief bank, FiLM, and batched-`bmm` Top-2 MoE, reporting exact `active_token_steps` and `compute_saved_frac`.
6. **Optimization & Continual Protection (`optimizer_continual.py`):**
   - **`HyperionMuonHybrid`:** FP32 5-step quintic Newton-Schulz orthogonalization on 2D weights and batched 3D MoE expert stacks `[E, Out, In]` (`torch.bmm`), AdamW on embeddings/heads/norms/biases/centroids, full FP16 `GradScaler` and bit-exact L10-RESUME safety.
   - **`HierarchicalContinualGuard` + `SurpriseReplayBuffer` (Elendril V10 CSB-GSNP v2 + sparse replay):** Multi-block `float64` orthogonal nullspace projection (`local_block`, `global_block`, `reasoner`), online diagonal MAS/EWC over non-projected parameters, expert-usage-aware gradient scaling, and stage-balanced surprise-weighted episodic replay.
   - **`Arkenstone ARK-007R` hysteretic post-stage LR decay & `Cymek FORMATION-DIAG` telemetry:** Tracks `clip_fraction`, `mean_ans_tok_acc`, `mean_gold_margin`, `compute_saved_frac`, `real_tokens`, and `vram_mb`.

---

## 2. Independent Verification & Native Engine Parity Receipts

| Component | Key Measured Result |
|---|---|
| `chunk_delta.py` vs sequential `delta_state_step` | `y` max diff **`2.38e-06`**, `final_state` max diff **`2.38e-07`**, gradients `<= 2.44e-04`, zero `solve_triangular` calls; `_MASK_CACHE` `inference_mode -> train` regression fixed; non-contiguous `.reshape()` fixed. |
| `ARCH05` Future-Leak Gate (`K=1,2,4,8`) | `use_induction_bias=True`: **`3.58e-07 .. 4.77e-07`**; `use_induction_bias=False`: **`0.00e+00`** (`scale_22m = 20,909,614` active params). |
| `scale_22m` Microbatch Timing (RTX 4050 FP16 AMP `16x192`) | **`576.4 ms`** (with dense float induction bias; `d_kv=16` saved `~78 ms` vs `d_kv=24`; `d_kv=24` `no_chunk_delta=238.3 ms`). |
| `HyperionMuonHybrid` & `HierarchicalContinualGuard` | 3D `torch.bmm` vs 2D Newton-Schulz parity `0.00` (CPU) / `<= 1.13e-06` (CUDA); bit-exact 5+5 resume incl. `GradScaler` overflow (`0.0` diff); GNP `||U^T U - I|| <= 8.88e-16`, CUDA AMP drift `5.13e-09`; `SurpriseReplayBuffer` retained `12/12` rare-stage items. |
| Benchmarks (`benchmarks_x17.py`) & Mech Interp (`mech_interp_x17.py`) | `8/8` stages `fragmentation_rate == 0.0` & `0` raw-byte overlap; `180` depth-gen episodes `100%` verified noncommutative; continuous env blocks `copy_dummy` (`0.0833`) & `majority_dummy` (`0.0`) vs Bayesian oracle (`0.8333`); Active VOI oracle (`3.0` q, `1.0` acc) beats random (`4.58` q, `0.875` acc); `D_SEALED` (`mod=29`) `0` overlap; 5-site patching (`h_glob`, `step_0`, `step_last`, `init_state`, `init_hyp`) verified. |
| C17 Native Engine (`X17H` v2, zero-Python) | **5/5 `-std=c17 -O3 -Wall -Wextra -Werror` builds PASS** (Windows AVX2+FMA `.dll`/`.exe` + Linux `x86_64-linux-gnu` scalar/AVX2 `.so` + CLI), `zero_binaries_in_workspace: true`. Real exported PyTorch `compact()` (`921,094` params) parity across ALL 8 outputs & 14 modes: **`1.31e-06 .. 1.74e-06`** (`prefill vs O(1) stream = 0.0`); `+0.05` weight perturbation caught (`0.1043`); AVX2 GEMV speedup **`14.58x .. 16.53x`**; standalone CLI `0.482 ms` p50 1-token streaming CPU decode (`2,876.8` tok/s prefill). |
| Rust Bounded Memory Engine (`hyperion_mem`) | **`7/7` cargo tests PASS** (temp `CARGO_TARGET_DIR`, zero stray binaries). Max `f64` parity vs Python ref: **`8.88e-16`** (KV erasure residual `0.0`, unrelated interference `0.0`, replay `0/1024` mismatches, VOI EIG `8.88e-16`). Speedup: **`14.12x .. 20.17x`** (`3.95–6.95 us` p50). |
| GAUNTLET IVIL v3.0.0 & Campaign Smoke | `ADAPTER_ERRORs = []`, `IVIL-ALG11 = PASS`. `campaign_x17.py --mode smoke` exit `0` (`HYPERION_X17_COMPLETE`, `completed_cells=2, failed_cells=0, ivil_adapter_errors=0, all_fragmentation_zero=true, dedup_all_passed=true, causal_patching_status="OK"`). `cold_importer_x17.py` exit `0` (`passed=true`, `19` analysis files SHA-256 verified, `cold_checkpoint_replay_ok=true`). |

---

## 3. Local RTX 4050 Head-to-Head 6-Arm Ablation (`compact`, 64 steps/stage, `S1→S2→S5→S6`, seed `17401`)

All arms trained on identical leak-free intact block-masked shards (`dedup_passed = True` across `S1, S2, S5, S6, D_SEALED`). `lr_muon=0.012, lr_adamw=0.0012, replay_every=8, ewc_lambda=0.5, max_rank=32, hyst_decay=0.70, batch_size=8`.

| Arm | Params | Train (s) | Clip% | AnsTok | Margin | S1b→S1a | Fgt (Conc) | S2 | S5 | S6 | S5 L₀ | S5 L_f | S6 L_f | dID | dOOD | VOI | Saved% | BPB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H01_HyperionX17_Full`** | 921,094 | 165.2 | 97.3% | **0.471** | **-0.298** | 0.00→0.00 | 0 (F) | 0.08 | **0.25** | 0.17 | 1.088 | **0.317** | 1.644 | 0.00 | **0.12** | **0.17** | 18.5% | 11.71 |
| `H02_NoMultiHyp` | 920,995 | 160.0 | 96.5% | 0.480 | -0.346 | 0.17→0.08 | 2 (F) | 0.08 | 0.17 | 0.08 | 1.297 | 0.309 | 1.661 | 0.00 | 0.00 | 0.00 | 21.9% | 11.69 |
| `H03_NoInduction` | 921,094 | 140.3 | 93.8% | 0.480 | -0.308 | 0.08→0.08 | 0 (F) | 0.17 | 0.00 | 0.00 | 1.074 | 0.329 | 1.739 | 0.00 | 0.12 | 0.17 | 7.2% | 11.49 |
| `H04_NoReplayGuard` | 921,094 | 111.5 | 96.9% | 0.454 | -0.469 | 0.00→0.08 | 0 (F) | 0.25 | 0.08 | 0.25 | 2.534 | 0.333 | 1.682 | 0.00 | 0.00 | 0.00 | 17.8% | 11.60 |
| `H05_AdamWOnly` | 921,094 | 139.1 | 84.0% | 0.341 | -0.838 | 0.08→0.08 | 1 (**T**) | 0.17 | 0.08 | **0.42** | **0.829** | 0.506 | 1.130 | 0.00 | 0.12 | 0.17 | **22.1%** | **10.78** |
| `B01_AstraV3_Ref` | 876,246 | 73.7 | 83.2% | 0.308 | -0.875 | 0.08→0.08 | 1 (**T**) | **0.33** | 0.00 | 0.33 | 1.925 | 0.506 | **0.996** | **0.12** | 0.12 | 0.17 | 0.0% | 11.24 |

*Document-split real-text `byte_3gram_bpb = 7.0885` across all arms. `Conc = T` indicates concealed per-example forgetting (identical aggregate `S1b` and `S1a` masking forgotten individual examples).*

### Key Mechanism Findings
1. **`HyperionMuonHybrid` (`H01` vs `H05` / `B01`):** Raised `mean_ans_tok_acc` by **`+13.0pp`** over `H05_AdamWOnly` and **`+16.3pp`** over `B01_AstraV3_Ref`, improved `mean_gold_margin` by **`+0.540` / `+0.577`**, and cut `S5` final loss by **`37%`** (`0.317` vs `0.506`). Tradeoff: higher `clip_fraction` (`97.3%`) and higher `S6` loss (`1.644` vs `0.996`).
2. **CSB-GSNP + `SurpriseReplay` (`H01` vs `H04` / `B01`):** Slashed `S5` returning-rule initial loss (`S5 L₀`) from **`2.534` (`H04`)** and **`1.925` (`B01`)** down to **`1.088` (`H01`, `2.33x` lower than unguarded!)**, raising `S5` acc (`0.25` vs `0.08` / `0.00`), `dOOD` (`0.12` vs `0.00`), and `VOI` (`0.17` vs `0.00`).
3. **Causal Induction-Head Bias (`H01` vs `H03`):** Improved `S5` (`0.25` vs `0.00`), `S6` (`0.17` vs `0.00`), and enabled **`2.6x`** more `token_adaptive` early-exit savings (`18.5%` vs `7.2%`).
4. **Multi-Hypothesis Belief Bank (`H01` vs `H02`):** Reduced `S5 L₀` (`1.088` vs `1.297`), eliminated individual forgetting (`0` vs `2`), doubled `S6` contradiction revision (`0.17` vs `0.08`), and lifted `dOOD`/`VOI` from `0.00` to `0.12`/`0.17`.
5. **Concealed Forgetting Exposed:** Aggregate `S1b→S1a = 0.08→0.08` on `H05_AdamWOnly`, `B01_AstraV3_Ref`, and `H01_v1.1` masked `1` forgotten + `1` newly learned example in each run.

---

## 4. Wave 3 Targeted v1.1 A/B Iteration (`H01_v1.0` vs `H01_v1.1`, same seed `17401`)

Hypothesis: lowering `lr_muon` (`0.012 → 0.004`), `lr_adamw` (`0.0012 → 0.0008`), and `ewc_lambda` (`0.50 → 0.15`) with denser replay (`replay_every=8 → 4`) and gentler decay (`hyst_decay=0.70 → 0.80`) would reduce `clip_fraction` and improve `S6` / generalization.

| Metric | `H01_v1.0` | `H01_v1.1` | Delta |
|---|---:|---:|---|
| `real_text_bpb` (vs 7.0885 3-gram) | 11.7081 | **9.7193** | **`-1.9888 bpb`** (much less overfitting) |
| `S1_first_gold_mass` | 0.1101 | **0.2083** | **`+0.0982` (`1.89x`)** |
| `S2_direct_acc` | 0.0833 | **0.2500** | **`+0.1667`** |
| `S6_direct_acc` | 0.1667 | **0.2500** | **`+0.0833`** |
| `depth_gen_id_acc` (`d=2,4`) | 0.0000 | **0.2500** | **`+0.2500`** |
| `sealed_direct_acc` (`mod=29`) | 0.0000 | **0.1250** | **`+0.1250`** |
| `S1_before_acc` | 0.0000 | **0.0833** | **`+0.0833`** |
| `S5_direct_acc` | **0.2500** | 0.0000 | `-0.2500` (tradeoff) |
| `mean_ans_tok_acc` | **0.4712** | 0.4145 | `-0.0567` (tradeoff at 64 steps) |
| `mean_gold_margin` | **-0.2977** | -0.4709 | `-0.1732` (tradeoff) |
| `mean_compute_saved_frac` | **18.54%** | 0.00% | `-18.54pp` (halt not yet saturated) |
| `clip_fraction` | 97.27% | 100.00% | **Falsified hypothesis** (caused by multi-loss grad scale at `clip=1.0`, not LR!) |

**Decision:** Keep `campaign_x17.py`'s conservative 21M-scale defaults (`lr=2e-4, muon_lr=1e-3, replay_every=16`) and test `clip_max_norm` (`1.0` vs `2.0..4.0`) + `replay_every` on full Kaggle 2×T4.

---

## 5. Pending Full-Scale Confirmation (Kaggle 2×T4 `sm_75`)

- Execute pinned `notebooks/HYPERION_X17_22M_L10_IVIL3_KAGGLE_T4X2.ipynb` (copied to `C:\Users\ankit\Downloads\`) across all 6 arms (`H01`–`H05`, `B01_AstraV3_Ref`) at `~20.91M` active parameters (`BF16=False`, `FP4=False`) with immutable calibrated budget, 5-min atomic checkpoints, dual-GPU subprocess isolation, and `cold_importer_x17.py` archive verification.
- Evaluate `S1..S8` per-example forgetting, noncommutative `d=2..12`, `D_SEALED`, continuous env, active VOI, real-text `bpb` vs byte-3gram, deep mech interp, and GAUNTLET IVIL v3.0.0. No AGI claim is made from compact synthetic ablations.
