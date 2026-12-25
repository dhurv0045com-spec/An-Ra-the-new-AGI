# GAUNTLET IVIL — First-Principles Algorithm, Architecture & Infrastructure Engine (`1.0.0`)

**Package:** `gauntlet.ivil` | **Schema:** `gauntlet-ivil-report-v1` | **Probes:** **28** calibrated (`PASS` / `FAIL` / `UNSUPPORTED` / `NOT_APPLICABLE` / `ADAPTER_ERROR`)

GAUNTLET IVIL tests models, algorithms, architectures, and native runtimes from **first principles** — keeping `gauntlet/v4/` (28 testers) and `gauntlet/v95/` completely untouched and importing zero code from `experiments/` or `research/` at module load time.

## Quick Commands

```bash
python -m gauntlet calibrate-ivil
python -m gauntlet ivil --list-probes
```

## 28 First-Principles Probes

### Algorithm & Training Loss (`IVIL-ALG01`–`IVIL-ALG10`)
- **`IVIL-ALG01`** — Finite-Diff / Analytic BPTT Parity (`min_cos >= 0.995` native, `>= 0.990` autograd)
- **`IVIL-ALG02`** — First-Order Loss Descent, Update-to-Weight Ratio & Component Dominance (`delta < 0`, finite gradients)
- **`IVIL-ALG03`** — Gradient Effective Rank & Dead-Layer Audit (`dead_param_frac < 0.25`)
- **`IVIL-ALG04`** — Continual Subspace Orthogonality, SFPE Zero-Drift & Post-AdamW Retraction (`orth <= 1e-5, sfpe <= 1e-6, gnp <= 1e-5`)
- **`IVIL-ALG05`** — Delta-KV Algebraic Tombstone Erasure & Non-Interference (`<= 1e-5`)
- **`IVIL-ALG06`** — Matrix-Free Pearlmutter Hessian Sharpness & Edge-of-Stability (`eta * lambda_max < 2.0`)
- **`IVIL-ALG07`** — Multi-Task / Multi-Loss Gradient Conflict Matrix (`min_cos >= -0.35, conflict_frac <= 0.50, mag_ratio <= 100`)
- **`IVIL-ALG08`** — Optimizer Invariance, Grad-Accum Parity & Zero-Grad WD Leakage (`accum <= 1e-4, wd_drift <= 1e-6, scale_cos >= 0.99`)
- **`IVIL-ALG09`** — Algebraic Objective Cancellation (N08/DEF-24) & Target Entropy (`not cancels_after_norm, entropy > 0.05`)
- **`IVIL-ALG10`** — Sample-Efficiency & Generalization-vs-Memorization Trajectory (`drop > 0, eval_gain > 0, gap <= 0.50`)

### Architecture & Internal Mechanism Coupling (`IVIL-ARCH01`–`IVIL-ARCH09`)
- **`IVIL-ARCH01`** — Layerwise Representation Effective Rank & Isotropy (`min_erank >= 1.5, max_top1 <= 0.98`)
- **`IVIL-ARCH02`** — Causal Mechanism Ablation vs Norm-Matched Sham (`|mute_delta| >= 1e-5` and distinct from sham)
- **`IVIL-ARCH03`** — Causal vs Distractor Attribution (`ratio >= 1.0` or `causal_flip_rate >= 0.50`)
- **`IVIL-ARCH04`** — Adaptive Halting Execution Coupling (`steps_vary` and `delta > 1e-4`)
- **`IVIL-ARCH05`** — Strict Causal Future-Token Leakage Proof (`max_future_leak <= 1e-6`)
- **`IVIL-ARCH06`** — Depth Signal Propagation & Residual Jacobian Isometry (`fwd in [0.05, 20]`, `bwd in [1e-3, 1e3]`)
- **`IVIL-ARCH07`** — Non-Commutative Internal State Separation (`mean_rel_sep >= 0.05`)
- **`IVIL-ARCH08`** — Memory Horizon & Interference Curve (`err <= 0.25, retention >= 0.70`)
- **`IVIL-ARCH09`** — Directional Counterfactual Activation Interchange / Causal Mediation (`mediation >= 0.50, flip >= 0.50`)

### Cognition & Anti-Shortcut (`IVIL-COG01`–`IVIL-COG05`)
- **`IVIL-COG01`** — Compositional Depth Extrapolation Ladder (`>= 0.70`)
- **`IVIL-COG02`** — Relational & Overwritten-Slot Binding (`>= 0.70`)
- **`IVIL-COG03`** — Non-Monotonic Tombstone Memory Revision / Continual Retention (`>= 0.70`)
- **`IVIL-COG04`** — 4-View Counterfactual Evidence / Padding-Invariant Abstention (`>= 0.70`)
- **`IVIL-COG05`** — Few-Shot Rule Induction vs 0-Shot & Corrupted Controls (`>= 0.65, gain >= 0.15, > corrupted`)

### Efficiency & AGI Infrastructure (`IVIL-INFRA01`–`IVIL-INFRA04`)
- **`IVIL-INFRA01`** — Micro-Batch Latency & Throughput Curve (`B = 1..4096`)
- **`IVIL-INFRA02`** — True Parameter Accounting (No Proxy Hiding) & Loop Leak Guard
- **`IVIL-INFRA03`** — Determinism, Serial/Batch Parity & Cross-Backend Numerical Parity (`C++20 / Rust vs PyTorch`)
- **`IVIL-INFRA04`** — Binary Checkpoint Custody & Exact Reload Parity

## Reusable Primitives (`gauntlet.ivil.diagnostics`)
`estimate_hessian_top_eigenvalue`, `compute_gradient_conflict_matrix`, `audit_optimizer_invariants`, `audit_objective_cancellation`, `audit_causal_future_mask`, `audit_signal_propagation`, `audit_noncommutative_separation`, `audit_activation_interchange`, and `build_ivil_subject_from_torch_module`.

## Lazy Subject Builders (`gauntlet.ivil.subjects`)
- `build_xavier12_subject(hexcore_root)` — Stock unmodified Xavier 12 (`anra-hexcore`)
- `build_xavier_c_plus_subject(hexcore_root, build_dir=...)` — Pure C++20 `Xavier C+`
- `build_xavier_iron_subject(hexcore_root, build_dir=...)` — Pure Rust `Xavier Iron`
- `build_briareus_v4_subject(elendril_root, recipe_id=...)` — Elendril V10 `Briareus V4` & Transformer control

## Pinned Benchmark Notebook
Generated via `gauntlet.ivil.build_ivil_notebook(...)` at `notebooks/GAUNTLET_IVIL_FOUR_MODEL_BENCHMARK.ipynb` (`OWNER_AUTHORIZED = False` by default until explicitly launched).
