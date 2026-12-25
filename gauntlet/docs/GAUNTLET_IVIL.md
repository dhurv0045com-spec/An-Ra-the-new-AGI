# GAUNTLET IVIL v2.0 — First-Principles AGI Discovery & Cross-Language Runtime Engine

**Package:** `gauntlet.ivil` | **Schema:** `gauntlet-ivil-report-v2` + `gauntlet-ivil-cross-runtime-v1` | **Probes:** **28** calibrated (`PASS` / `FAIL` / `UNSUPPORTED` / `NOT_APPLICABLE` / `ADAPTER_ERROR`)

GAUNTLET IVIL v2.0 evaluates **and discovers** AGI structures, algorithms, and architectures from first principles while directly comparing **Rust (`Xavier Iron`)**, **C++20 (`Xavier C+`)**, and **Python (`Xavier 12`, `Briareus V4` PyTorch CPU/CUDA)** — keeping `gauntlet/v4/` (28 testers) and `gauntlet/v95/` completely untouched and importing zero code from `experiments/` or `research/` at module load time.

## Quick Commands

```bash
python -m gauntlet calibrate-ivil
python -m gauntlet ivil --list-probes
python -m gauntlet ivil --subjects xavier12 xavier_c_plus xavier_iron briareus_v4 --hexcore-root <HEXCORE> --elendril-root <ELENDRIL> --cpp-build-dir <CPP_BUILD> --iron-build-dir <IRON_BUILD> --out <OUT_DIR>
```

Flags: `--no-cross-runtime` skips latency/speedup benchmarking; `--batch-sizes 1,8,64,512,4096` controls the shared batch curve.

## What's New in IVIL v2.0

### 1. AGI Computational Primitive Decomposition (`gauntlet.ivil.discovery`)
Maps the 28 IVIL probes onto **6 orthogonal AGI computational primitives** (never averaging incompatible metrics and never coercing missing/unsupported probes to `0.0`):
1. `state_persistence_and_overwrite` (`IVIL-ALG05`, `IVIL-ARCH08`, `IVIL-COG03`)
2. `noncommutative_operator_composition` (`IVIL-ARCH07`, `IVIL-COG01`)
3. `variable_binding_and_mediation` (`IVIL-ARCH02`, `IVIL-ARCH09`, `IVIL-COG02`)
4. `counterfactual_evidence_sensitivity` (`IVIL-ARCH03`, `IVIL-COG04`)
5. `identifiability_and_adaptive_compute` (`IVIL-ARCH04`, `IVIL-ALG09`, `IVIL-COG05`)
6. `continual_plasticity_stability` (`IVIL-ALG01`, `IVIL-ALG04`, `IVIL-ALG06`, `IVIL-ALG07`, `IVIL-ALG10`)

Each primitive receives an explicit status: `VERIFIED`, `PARTIAL`, `FAILED`, `UNMEASURED`, or `ADAPTER_ERROR`.

### 2. Earliest Causal Bottleneck Localization & Evidence-Gated Hybrid Proposals
- **`localize_earliest_agi_bottleneck`**: Traces failures in causal order (`Stage 0: Optimization/Calculus/Loss` → `Stage 1: Representation/Masking/Signal Flow` → `Stage 2: Internal Mechanism/Memory/Continual Precision` → `Stage 3: Anti-Shortcut Cognition/Generalization`), emitting competing hypotheses and concrete architectural/algorithmic mutations. Unrecognized root codes are reported explicitly as unresolved.
- **`compare_agi_architectures`**: Surfaces per-primitive winners, unique mechanistic strengths, **shared frontier blind spots** (where all measured subjects fail), and **evidence-gated donor-hybrid proposals** (emitted only when the donor verified both the primitive and a mechanistic proof probe such as `IVIL-ARCH02`, `IVIL-ARCH09`, `IVIL-ALG04`, or `IVIL-ALG05`).

### 3. Cross-Language Runtime Comparison Engine (`gauntlet.ivil.cross_runtime`)
Writes `IVIL_CROSS_RUNTIME.json` and `IVIL_CROSS_RUNTIME.md` alongside `IVIL_RESULTS.json` and `IVIL_REPORT.md`:
- **Latency Distribution & Jitter**: `p50_ms`, `p95_ms`, `p99_ms`, `min_ms`, `jitter_ratio = p99/p50`, and `p50_samples_per_sec` after warmup.
- **Pairwise & Language-Level Speedup Matrix**: `rust_vs_cpp20`, `rust_vs_python_cpu`, `cpp20_vs_python_cpu`, `rust_vs_python_cuda`, `cpp20_vs_python_cuda`.
- **Automatic Crossover Detection (`detect_crossover_batch`)**: Finds the first shared batch size `B*` where a GPU or alternative backend overtakes native CPU-SIMD.
- **Numerical Precision & Parity Hierarchy**: Repeat diff, batch/serial diff, cross-backend diff, `||U^T U - I||`, SFPE drift, post-AdamW drift, and Delta-KV erasure residual.
- **Memory & Checkpoint Custody Matrix**: True native param count, bytes/param, format, save/load latency, hash equality, and output reload diff.
- **3 Multi-Objective Pareto Frontiers (`compute_pareto_frontier`)**:
  - `interactive_reasoning`: `(probes_passed, max)` vs `(b1_p50_ms, min)`
  - `intelligence_per_parameter`: `(probes_passed, max)` vs `(actual_param_count, min)`
  - `systems_speed_vs_fidelity`: `(peak_samples_per_sec, max)` vs `(cross_backend_max_diff | repeat_max_diff, min)`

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

## Lazy Subject Builders (`gauntlet.ivil.subjects`)
- `build_xavier12_subject(hexcore_root)` — Stock unmodified Xavier 12 (`python`, `anra-hexcore`)
- `build_xavier_c_plus_subject(hexcore_root, build_dir=..., include_seq=True)` — Pure C++20 `Xavier C+` (`cpp20`, concept net + `NativeSeqModelHandle` `.x12s` sequence hooks)
- `build_xavier_iron_subject(hexcore_root, build_dir=..., include_seq=True)` — Pure Rust `Xavier Iron` (`rust`, concept net + `NativeIronSeqHandle` `.xirs` sequence hooks)
- `build_briareus_v4_subject(elendril_root, recipe_id=...)` — Elendril V10 `Briareus V4` & Transformer control (`python`, with batch timing & determinism hooks)

## Pinned Benchmark Notebook
Generated via `gauntlet.ivil.build_ivil_notebook(...)` at `notebooks/GAUNTLET_IVIL_FOUR_MODEL_BENCHMARK.ipynb` (`OWNER_AUTHORIZED = False` by default until explicitly launched).
