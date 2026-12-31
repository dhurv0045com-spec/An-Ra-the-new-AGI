# JANUS NOVA ONE — Architecture Specification (DIA-91)

**Version:** `v0.1` -> `v1.0` (Branch `BALAH`, synthesised from `DIA-72 .. DIA-90`)  
**Status:** Executable architecture backed by empirical evidence and leave-one-out ablations.  
**Honest Scope:** A compact, inspectable, continual hybrid neural-Bayesian-algebraic-world-model intelligence research prototype (~18K–45K neural params + exact algebraic/Bayesian/VI engines). **NOT** an AGI claim and **NOT** a disguised LLM.

## 1. Research-to-Architecture Mapping (`DIA-72 .. DIA-90`)

| Mechanism | Origin | Empirical Evidence | Role in `JANUS NOVA ONE` |
|---|---|---|---|
| **Ambient-Width Calibration** | DIA-79, DIA-90 | `D=64` null abstain `5.6% → 100.0%`; LOO **`+68.75 pp`** (`P2`) | Core epistemic gate (`w_null >= 0.55` -> calibrated `p = 0.5` abstention) |
| **Full-`D` Bit-Packed `RANSAC-GF(2)`** | DIA-83, DIA-89, DIA-90 | `100.0%` noisy `parity4`/`GF(2)`; fixes DIA-89/90 `MI16` `D=24` collapse (`97%→56%`) | Runs on **full ambient width `D <= 60`** BEFORE any `MI16` truncation |
| **`AbstractionLibrary` (Grounded Subexprs)** | DIA-83, DIA-90 | `99.63%` reuse stream; LOO **`+14.59 pp`** (`P3`) | Stores verified `GF(2)`/Boolean subexprs; re-tests by Bayes factor |
| **Decoupled Cost-Norm EIG & Causal I-EIG** | DIA-81, DIA-84 | `80.9%` unequal-cost active; `+11.3 pp` vs random int.; `100%` unident abstain | `propose_experiment(...)` decouples exploration from reporting calibration |
| **Tightened `ConsolidatedMemory`** | DIA-85 | `+24.6 pp` vs EWC MLP; noise `98.6%→12.5%` | `w_null < 0.15`, `log_bf >= 5.0`, `K_max=16`, conflict decay, LFU+recency eviction |
| **Latent World Model (Online VI + Surprise-RLS)** | DIA-86, DIA-90 | **`ADOPT 4/4`**; LOO **`+91.67 pp`** plan (`P6`), **`−84.7%` MSE** (`P7`) | `plan(...)` (Bellman VI `gamma=0.90`) + continuous adaptive dynamics |
| **Unified Non-Binary Basis + Modular Verifier** | DIA-88, DIA-90 | `100%` mod_arith, `97.1%` physics, LOO **`+40.3 pts`** (`P4/P5`) | Continuous `[1, x, x^2, x_i x_j, log1p|x|]` Bayes ridge + column-pair modular scan |
| **Adaptive Compute Router (`UnifiedNeuralRouter`)** | DIA-89, DIA-80 | `4.4×` faster than MLP, `100%` easy; `DIA-80` warned against bloated params | Lightweight trained PyTorch net (`~19K` params in `v0.1`) predicts regime, wire salience, and null probability |

## 2. System Architecture & Data Flow

```mermaid
flowchart TD
    Obs["Raw Input (x_tr, y_tr, x_q) or Transitions (s, a, s', r)"] --> Enc["UnifiedNeuralRouter (PyTorch, ~19K params)"]
    Enc -->|"wire_probs, p_null, regime"| Router{"Adaptive Compute Router"}
    Router -->|"Fast linear hit (log_bf >= 7)"| Out["Calibrated Prediction + Uncertainty"]
    Router -->|"Binary (D <= 60)"| GF2["Full-D Bit-Packed RANSAC-GF(2)"]
    GF2 -->|"Found & verified (log_bf >= 5)"| Out
    GF2 -->|"Otherwise"| Mem["ConsolidatedMemory + AbstractionLibrary (K_max=16)"]
    Mem -->|"Recall verified (bf >= 5)"| Out
    Mem -->|"Otherwise"| BMA["Ambient-Width Meta-BMA (k=16, ambient_d=D)"]
    BMA -->|"w_null >= 0.55"| Abst["Calibrated Abstention (p = 0.5)"]
    BMA -->|"Structured"| Out
    Router -->|"Non-binary / Integer"| Mod["Column-Pair Modular Periodicity Verifier"]
    Mod -->|"Internal val >= 85%"| Out
    Mod -->|"Otherwise"| Basis["Clipped Unified Bayes Basis Ridge"]
    Basis --> Out
    Router -->|"Temporal / Transitions"| WM["LatentWorldModel (Online VI + Surprise-RLS)"]
    WM --> Out
```

## 3. Mathematical Foundations & Tensor Shapes

1. **Neural Router Input Features:** For `(x_tr, y_tr)` of shape `(N, D)`:
   - Per-coordinate descriptor `f_j ∈ R^8`: `[|c1_j|, max|c1|, c2_max_j, c2_mean_j, max_c2, c2_max_j - |c1_j|, var_x_j, is_binary_j]`.
   - Global summary `g ∈ R^8`: `[log1p(N), log1p(D), N/D, std_y, is_binary_y, is_int_x, max|c1|, max_c2]`.
   - Output heads: `wire_logits ∈ R^D`, `p_null ∈ (0,1)`, `regime_logits ∈ R^4` (`binary_fast`, `binary_gf2_bma`, `nonbinary_cont`, `modular`).
2. **Full-`D` Ambient-Width Adjustment:** Exact combinatorial complexity penalty over `D` ambient wires:
   `pen(w, D) = log C(D, w) + log max(D, 2) + log 2`, preventing post-selection false discoveries when `D` grows (`D = 24, 32, 64`).
3. **Surprise-RLS Forgetting Factor:** For innovation error `e_t = ||o_t - W_{t-1} phi_{t-1}||`:
   `gamma_t = 0.68` if `e_t > 3 * median(|e_{1:t-1}|)` else `0.98`.
4. **Online Bellman VI Planner:** `V(s) <- max_a sum_{s'} P_hat(s'|s,a) [R_hat(s,a,s') + 0.90 V(s')]`, where `P_hat` is Dirichlet-smoothed empirical transition dynamics from observed experience only.

## 4. Checkpoint Format (`janus_nova_one_*.pt`)

Saved via atomic write + SHA-256 manifest (`checkpoints.py`):
- `schema`: `"janus-nova-one-ckpt-v1"`
- `version`: `"v0.1"` / `"v1.0"`
- `config`: serialized `JanusConfig` dict
- `router_state_dict`: PyTorch weights for `UnifiedNeuralRouter`
- `memory_state`: serialized `ConsolidatedMemory` slots & `AbstractionLibrary`
- `world_model_state`: serialized RLS matrices (optional) & empirical transition tables
- `training_meta`: curriculum, steps, wall-clock seconds, peak VRAM MB, device, seed, git HEAD
- `sha256_weights`: deterministic hash of sorted parameter tensors

## 5. Honest Limitations

1. Evaluates structured tabular, binary/algebraic, continuous dynamics, causal SCM, and finite-state planning environments — **not** open-domain natural language or raw high-res vision.
2. `RANSAC-GF(2)` and modular periodicity search are **explicit programmer-supplied algebraic priors**; the PyTorch neural component learns routing, wire salience, and null-vs-structure confidence.
3. For `D > 60`, bit-packed `RANSAC-GF(2)` falls back to `MI16`/neural-ranked subspace selection.
4. Synthetic benchmark mastery does **not** constitute general intelligence.
