# GAUNTLET IVIL v2.0.0 — AGI Discovery & Cross-Language Report

- **Generated (UTC):** `2026-12-26T13:08:30.313561+00:00` | **Schema:** `gauntlet-ivil-report-v2`
- **Totals:** PASS=`62` | FAIL=`15` | UNSUPPORTED=`91` | N/A=`0` | ADAPTER_ERROR=`0`

## Subject Inventory
| Subject | Family | Lang | Backend | Device | True Params | PASS | FAIL | UNSUP | ERR |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| `xavier_12_pytorch_cuda` | Xavier12 | `python` | `pytorch_cuda` | `cuda` | 6,420 | 14 | 1 | 13 | 0 |
| `xavier_10_pytorch_cuda` | Xavier10 | `python` | `pytorch_cuda` | `cuda` | 6,386 | 13 | 0 | 15 | 0 |
| `briareus_v4` | BriareusV4 | `python` | `pytorch_cuda` | `cuda` | 71,854 | 9 | 2 | 17 | 0 |
| `briareus_transformer_control` | MatchedTransformerBaseline | `python` | `pytorch_cuda` | `cuda` | 18,373 | 8 | 2 | 18 | 0 |
| `xavier_c_plus` | XavierCPlus | `cpp20` | `cpp20_avx2` | `cpu` | 78,069 | 9 | 5 | 14 | 0 |
| `xavier_iron` | XavierIron | `rust` | `rust_avx2` | `cpu` | 124,491 | 9 | 5 | 14 | 0 |

## AGI Computational Primitive Matrix
| Primitive | `xavier_12_pytorch_cuda` | `xavier_10_pytorch_cuda` | `briareus_v4` | `briareus_transformer_control` | `xavier_c_plus` | `xavier_iron` |
|---|---|---|---|---|---|---|
| `state_persistence_and_overwrite` | `PARTIAL` | `UNMEASURED` | `UNMEASURED` | `UNMEASURED` | `FAILED` | `FAILED` |
| `noncommutative_operator_composition` | `UNMEASURED` | `UNMEASURED` | `UNMEASURED` | `UNMEASURED` | `FAILED` | `FAILED` |
| `variable_binding_and_mediation` | `UNMEASURED` | `UNMEASURED` | `PARTIAL` | `FAILED` | `FAILED` | `FAILED` |
| `counterfactual_evidence_sensitivity` | `UNMEASURED` | `UNMEASURED` | `UNMEASURED` | `UNMEASURED` | `FAILED` | `FAILED` |
| `identifiability_and_adaptive_compute` | `PARTIAL` | `PARTIAL` | `UNMEASURED` | `UNMEASURED` | `FAILED` | `FAILED` |
| `continual_plasticity_stability` | `FAILED` | `PARTIAL` | `FAILED` | `FAILED` | `PARTIAL` | `PARTIAL` |

## Earliest AGI Bottleneck Localization

### `xavier_12_pytorch_cuda` — Stage 2 — Internal Mechanism Coupling, Memory & Continual Precision (`partial`)
- **Failing Probes:** `['IVIL-ALG04']` | **Root Codes:** `['CONTINUAL_SUBSPACE_DRIFT']`
- **Hypotheses:** Unresolved cause for IVIL-ALG04 (CONTINUAL_SUBSPACE_DRIFT): isolate via controlled single-factor ablation.
- **Recommended Mutations:** Inspect submetrics for IVIL-ALG04 and run matched positive/negative control fixture.

### `xavier_10_pytorch_cuda` — NONE_DETECTED (`measured`)
- **Recommended Mutations:** No measured bottlenecks detected; advance to harder out-of-distribution challenge panels.

### `briareus_v4` — Stage 0 — Optimization, Calculus & Loss Identifiability (`partial`)
- **Failing Probes:** `['IVIL-ALG01', 'IVIL-ALG03']` | **Root Codes:** `['GRAD_FINITE_DIFF_MISMATCH', 'DEAD_GRADIENT_PATHWAYS']`
- **Hypotheses:** Unresolved cause for IVIL-ALG01 (GRAD_FINITE_DIFF_MISMATCH): isolate via controlled single-factor ablation.; Unresolved cause for IVIL-ALG03 (DEAD_GRADIENT_PATHWAYS): isolate via controlled single-factor ablation.
- **Recommended Mutations:** Inspect submetrics for IVIL-ALG01 and run matched positive/negative control fixture.; Inspect submetrics for IVIL-ALG03 and run matched positive/negative control fixture.

### `briareus_transformer_control` — Stage 0 — Optimization, Calculus & Loss Identifiability (`partial`)
- **Failing Probes:** `['IVIL-ALG01']` | **Root Codes:** `['GRAD_FINITE_DIFF_MISMATCH']`
- **Hypotheses:** Unresolved cause for IVIL-ALG01 (GRAD_FINITE_DIFF_MISMATCH): isolate via controlled single-factor ablation.
- **Recommended Mutations:** Inspect submetrics for IVIL-ALG01 and run matched positive/negative control fixture.

### `xavier_c_plus` — Stage 3 — Anti-Shortcut Cognition, Composition & Generalization (`measured`)
- **Failing Probes:** `['IVIL-COG01', 'IVIL-COG02', 'IVIL-COG03', 'IVIL-COG04', 'IVIL-COG05']` | **Root Codes:** `['COMPOSITIONAL_DEPTH_FAILURE', 'RELATIONAL_BINDING_FAILURE', 'RECENCY_SINK_TOMBSTONE_FAILURE', 'STALE_EVIDENCE_FAILURE', 'NO_FEWSHOT_RULE_INDUCTION']`
- **Hypotheses:** Model memorizes shallow terminal mappings instead of learning reusable operators.; Hidden state capacity saturates before required compositional depth.; Model exploits positional/copy-initial shortcuts instead of tracking entity-slot bindings.; Cross-entity interference blurs overwritten slot states.; Memory retains overwritten values (ghost interference) or drops early keys under load.; Attention sink bias overwhelms explicit key-value binding.; Model relies on memorized priors or unedited template features instead of updated evidence.; Insufficient counterfactual pair variance in training data.; Model memorizes fixed task mappings rather than binding in-context demonstrations.; Output distribution ignores novel label conventions from prompt context.
- **Recommended Mutations:** Train on depth curriculum with held-out deeper evaluations (k -> k+2).; Evaluate recurrent/looped operator-sharing blocks vs fixed-depth stacks.; Randomize entity names and graph layouts with overwritten-slot paired episodes.; Evaluate explicit slot-keyed relational attention or Delta-KV binding.; Adopt exact algebraic Delta-KV or differentiable tombstone stack memory.; Train with explicit write/overwrite/DELETE sequences beyond recency horizon.; Train with 4-view counterfactual pairs (orig, equiv, relevant edit, irrelevant edit).; Add paired margin loss between relevant-edit and stale answers.; Meta-train on randomized symbol-mapping episodes with length-matched controls.; Include corrupted-label negative controls to penalize blind copying.

### `xavier_iron` — Stage 3 — Anti-Shortcut Cognition, Composition & Generalization (`measured`)
- **Failing Probes:** `['IVIL-COG01', 'IVIL-COG02', 'IVIL-COG03', 'IVIL-COG04', 'IVIL-COG05']` | **Root Codes:** `['COMPOSITIONAL_DEPTH_FAILURE', 'RELATIONAL_BINDING_FAILURE', 'RECENCY_SINK_TOMBSTONE_FAILURE', 'STALE_EVIDENCE_FAILURE', 'NO_FEWSHOT_RULE_INDUCTION']`
- **Hypotheses:** Model memorizes shallow terminal mappings instead of learning reusable operators.; Hidden state capacity saturates before required compositional depth.; Model exploits positional/copy-initial shortcuts instead of tracking entity-slot bindings.; Cross-entity interference blurs overwritten slot states.; Memory retains overwritten values (ghost interference) or drops early keys under load.; Attention sink bias overwhelms explicit key-value binding.; Model relies on memorized priors or unedited template features instead of updated evidence.; Insufficient counterfactual pair variance in training data.; Model memorizes fixed task mappings rather than binding in-context demonstrations.; Output distribution ignores novel label conventions from prompt context.
- **Recommended Mutations:** Train on depth curriculum with held-out deeper evaluations (k -> k+2).; Evaluate recurrent/looped operator-sharing blocks vs fixed-depth stacks.; Randomize entity names and graph layouts with overwritten-slot paired episodes.; Evaluate explicit slot-keyed relational attention or Delta-KV binding.; Adopt exact algebraic Delta-KV or differentiable tombstone stack memory.; Train with explicit write/overwrite/DELETE sequences beyond recency horizon.; Train with 4-view counterfactual pairs (orig, equiv, relevant edit, irrelevant edit).; Add paired margin loss between relevant-edit and stale answers.; Meta-train on randomized symbol-mapping episodes with length-matched controls.; Include corrupted-label negative controls to penalize blind copying.

## Shared AGI Frontier Blind Spots
- **Primitives failed by all measured subjects:** `['noncommutative_operator_composition', 'counterfactual_evidence_sensitivity']`
- **Probes failed by all measured subjects:** `['IVIL-COG01', 'IVIL-COG02', 'IVIL-COG03', 'IVIL-COG04', 'IVIL-COG05']`

## Evidence-Gated Donor/Hybrid Proposals

- **`HYB-STATE_PERSISTENCE_AND_OVERWRITE-xavier_12_pytorch_cuda-TO-xavier_c_plus`** (`measured`): Donor 'xavier_12_pytorch_cuda' satisfied 'state_persistence_and_overwrite' with mechanistic proof on ['IVIL-ALG05'], while recipient 'xavier_c_plus' failed this primitive.
- **`HYB-STATE_PERSISTENCE_AND_OVERWRITE-xavier_12_pytorch_cuda-TO-xavier_iron`** (`measured`): Donor 'xavier_12_pytorch_cuda' satisfied 'state_persistence_and_overwrite' with mechanistic proof on ['IVIL-ALG05'], while recipient 'xavier_iron' failed this primitive.
- **`HYB-VARIABLE_BINDING_AND_MEDIATION-briareus_v4-TO-briareus_transformer_control`** (`measured`): Donor 'briareus_v4' satisfied 'variable_binding_and_mediation' with mechanistic proof on ['IVIL-ARCH02'], while recipient 'briareus_transformer_control' failed this primitive.
- **`HYB-VARIABLE_BINDING_AND_MEDIATION-briareus_v4-TO-xavier_c_plus`** (`measured`): Donor 'briareus_v4' satisfied 'variable_binding_and_mediation' with mechanistic proof on ['IVIL-ARCH02'], while recipient 'xavier_c_plus' failed this primitive.
- **`HYB-VARIABLE_BINDING_AND_MEDIATION-briareus_v4-TO-xavier_iron`** (`measured`): Donor 'briareus_v4' satisfied 'variable_binding_and_mediation' with mechanistic proof on ['IVIL-ARCH02'], while recipient 'xavier_iron' failed this primitive.
- **`HYB-IDENTIFIABILITY_AND_ADAPTIVE_COMPUTE-xavier_10_pytorch_cuda-TO-xavier_c_plus`** (`measured`): Donor 'xavier_10_pytorch_cuda' satisfied 'identifiability_and_adaptive_compute' with mechanistic proof on ['IVIL-ALG09'], while recipient 'xavier_c_plus' failed this primitive.
- **`HYB-IDENTIFIABILITY_AND_ADAPTIVE_COMPUTE-xavier_10_pytorch_cuda-TO-xavier_iron`** (`measured`): Donor 'xavier_10_pytorch_cuda' satisfied 'identifiability_and_adaptive_compute' with mechanistic proof on ['IVIL-ALG09'], while recipient 'xavier_iron' failed this primitive.
- **`HYB-IDENTIFIABILITY_AND_ADAPTIVE_COMPUTE-xavier_12_pytorch_cuda-TO-xavier_c_plus`** (`measured`): Donor 'xavier_12_pytorch_cuda' satisfied 'identifiability_and_adaptive_compute' with mechanistic proof on ['IVIL-ALG09'], while recipient 'xavier_c_plus' failed this primitive.
- **`HYB-IDENTIFIABILITY_AND_ADAPTIVE_COMPUTE-xavier_12_pytorch_cuda-TO-xavier_iron`** (`measured`): Donor 'xavier_12_pytorch_cuda' satisfied 'identifiability_and_adaptive_compute' with mechanistic proof on ['IVIL-ALG09'], while recipient 'xavier_iron' failed this primitive.
- **`HYB-CONTINUAL_PLASTICITY_STABILITY-xavier_10_pytorch_cuda-TO-briareus_transformer_control`** (`measured`): Donor 'xavier_10_pytorch_cuda' satisfied 'continual_plasticity_stability' with mechanistic proof on ['IVIL-ALG04'], while recipient 'briareus_transformer_control' failed this primitive.
- **`HYB-CONTINUAL_PLASTICITY_STABILITY-xavier_10_pytorch_cuda-TO-briareus_v4`** (`measured`): Donor 'xavier_10_pytorch_cuda' satisfied 'continual_plasticity_stability' with mechanistic proof on ['IVIL-ALG04'], while recipient 'briareus_v4' failed this primitive.
- **`HYB-CONTINUAL_PLASTICITY_STABILITY-xavier_10_pytorch_cuda-TO-xavier_12_pytorch_cuda`** (`measured`): Donor 'xavier_10_pytorch_cuda' satisfied 'continual_plasticity_stability' with mechanistic proof on ['IVIL-ALG04'], while recipient 'xavier_12_pytorch_cuda' failed this primitive.
- **`HYB-CONTINUAL_PLASTICITY_STABILITY-xavier_c_plus-TO-briareus_transformer_control`** (`measured`): Donor 'xavier_c_plus' satisfied 'continual_plasticity_stability' with mechanistic proof on ['IVIL-ALG04'], while recipient 'briareus_transformer_control' failed this primitive.
- **`HYB-CONTINUAL_PLASTICITY_STABILITY-xavier_c_plus-TO-briareus_v4`** (`measured`): Donor 'xavier_c_plus' satisfied 'continual_plasticity_stability' with mechanistic proof on ['IVIL-ALG04'], while recipient 'briareus_v4' failed this primitive.
- **`HYB-CONTINUAL_PLASTICITY_STABILITY-xavier_c_plus-TO-xavier_12_pytorch_cuda`** (`measured`): Donor 'xavier_c_plus' satisfied 'continual_plasticity_stability' with mechanistic proof on ['IVIL-ALG04'], while recipient 'xavier_12_pytorch_cuda' failed this primitive.
- **`HYB-CONTINUAL_PLASTICITY_STABILITY-xavier_iron-TO-briareus_transformer_control`** (`measured`): Donor 'xavier_iron' satisfied 'continual_plasticity_stability' with mechanistic proof on ['IVIL-ALG04'], while recipient 'briareus_transformer_control' failed this primitive.
- **`HYB-CONTINUAL_PLASTICITY_STABILITY-xavier_iron-TO-briareus_v4`** (`measured`): Donor 'xavier_iron' satisfied 'continual_plasticity_stability' with mechanistic proof on ['IVIL-ALG04'], while recipient 'briareus_v4' failed this primitive.
- **`HYB-CONTINUAL_PLASTICITY_STABILITY-xavier_iron-TO-xavier_12_pytorch_cuda`** (`measured`): Donor 'xavier_iron' satisfied 'continual_plasticity_stability' with mechanistic proof on ['IVIL-ALG04'], while recipient 'xavier_12_pytorch_cuda' failed this primitive.

## Cross-Language Runtime Comparison (Rust vs C++20 vs Python)
| Subject | Lang | Backend | B=1 p50 (ms) | B=1 p99 (ms) | Jitter | Peak Throughput (sps) |
|---|---|---|---:|---:|---:|---:|
| `xavier_12_pytorch_cuda` | `python` | `pytorch_cuda` | 0.3640 | 0.4769 | 1.310 | 113,314.4 |
| `xavier_10_pytorch_cuda` | `python` | `pytorch_cuda` | 0.3068 | 0.3735 | 1.217 | 157,333.2 |
| `briareus_v4` | `python` | `pytorch_cuda` | 26.4096 | 29.0259 | 1.099 | 2,550.7 |
| `briareus_transformer_control` | `python` | `pytorch_cuda` | 9.3922 | 9.5200 | 1.014 | 6,564.0 |
| `xavier_c_plus` | `cpp20` | `cpp20_avx2` | 0.0163 | 0.0214 | 1.310 | 1,486,988.8 |
| `xavier_iron` | `rust` | `rust_avx2` | 0.0110 | 0.0118 | 1.071 | 1,389,491.9 |

- **`cpp20_vs_python_cuda`**: `18.823x` at smallest B, `9.451x` at largest B (crossover B*: `none`)
- **`rust_vs_cpp20`**: `1.479x` at smallest B, `0.934x` at largest B (crossover B*: `64`)
- **`rust_vs_python_cuda`**: `27.842x` at smallest B, `8.832x` at largest B (crossover B*: `none`)

- **Pareto `intelligence_per_parameter`**: `['xavier_10_pytorch_cuda', 'xavier_12_pytorch_cuda']`
- **Pareto `interactive_reasoning`**: `['xavier_10_pytorch_cuda', 'xavier_12_pytorch_cuda', 'xavier_iron']`
- **Pareto `systems_speed_vs_fidelity`**: `['xavier_c_plus']`


## Per-Probe Matrix
| Probe | Pillar | Name | `xavier_12_pytorch_cuda` | `xavier_10_pytorch_cuda` | `briareus_v4` | `briareus_transformer_control` | `xavier_c_plus` | `xavier_iron` |
|---|---|---|---|---|---|---|---|---|
| `IVIL-ALG01` | algorithm | Finite-Diff / Analytic BPTT Parity | **PASS** (0.999) | **PASS** (0.9996) | **FAIL** (0) | **FAIL** (0) | **PASS** (1) | **PASS** (1) |
| `IVIL-ALG02` | algorithm | First-Order Loss Descent & Dominance | **PASS** (-0.003908) | **PASS** (-0.0003777) | **PASS** (-0.0003068) | **PASS** (-0.003766) | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ALG03` | algorithm | Gradient Effective Rank & Dead Layers | **PASS** (1.15) | **PASS** (1.238) | **FAIL** (0.781) | **PASS** (1.37) | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ALG04` | algorithm | Continual Subspace & SFPE Precision | **FAIL** (3.81e-06) | **PASS** (0) | *UNSUPPORTED* | *UNSUPPORTED* | **PASS** (0) | **PASS** (0) |
| `IVIL-ALG05` | algorithm | Delta-KV Algebraic Tombstone Erasure | **PASS** (6.8e-07) | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | **PASS** (0) | **PASS** (0) |
| `IVIL-ALG06` | algorithm | Hessian Sharpness & Edge-of-Stability | **PASS** (0.0042) | **PASS** (0.00231) | **PASS** (0) | **PASS** (0) | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ALG07` | algorithm | Multi-Task Gradient Conflict Matrix | **PASS** (0.5667) | **PASS** (0.6703) | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ALG08` | algorithm | Optimizer Invariance & WD Leak Audit | **PASS** (3e-08) | **PASS** (1e-08) | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ALG09` | algorithm | Objective Cancellation & Degeneracy | **PASS** (0.2174) | **PASS** (0.4355) | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ALG10` | algorithm | Generalization vs Memorization Curve | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ARCH01` | architecture | Internal Representation Geometry | **PASS** (1.897) | **PASS** (1.692) | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ARCH02` | architecture | Causal Ablation vs Norm-Matched Sham | *UNSUPPORTED* | *UNSUPPORTED* | **PASS** (0.2354) | **FAIL** (0) | **PASS** (0.04124) | **PASS** (0.1335) |
| `IVIL-ARCH03` | architecture | Causal vs Distractor Attribution | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ARCH04` | architecture | Adaptive Halting Execution Coupling | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | **PASS** (0.2587) | **PASS** (0.2698) |
| `IVIL-ARCH05` | architecture | Causal Future-Token Leakage Proof | *UNSUPPORTED* | *UNSUPPORTED* | **PASS** (0) | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ARCH06` | architecture | Depth Signal Propagation & Isometry | *UNSUPPORTED* | *UNSUPPORTED* | **PASS** (1) | **PASS** (1) | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ARCH07` | architecture | Non-Commutative State Separation | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ARCH08` | architecture | Memory Horizon & Interference Curve | **PASS** (1) | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-ARCH09` | architecture | Counterfactual Activation Interchange | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* |
| `IVIL-COG01` | cognition | Compositional Depth Extrapolation | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | **FAIL** (0.2083) | **FAIL** (0.125) |
| `IVIL-COG02` | cognition | Relational & Overwritten-Slot Binding | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | **FAIL** (0.5) | **FAIL** (0.125) |
| `IVIL-COG03` | cognition | Non-Monotonic Tombstone Memory | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | **FAIL** (0.125) | **FAIL** (0.1875) |
| `IVIL-COG04` | cognition | 4-View Counterfactual & Abstention | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | **FAIL** (0) | **FAIL** (0) |
| `IVIL-COG05` | cognition | Few-Shot Rule Induction & Controls | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | *UNSUPPORTED* | **FAIL** (0) | **FAIL** (0) |
| `IVIL-INFRA01` | infrastructure | Batch Latency & Throughput Curve | **PASS** (7.514e+06) | **PASS** (7.743e+06) | **PASS** (2724) | **PASS** (6718) | **PASS** (1.473e+06) | **PASS** (1.965e+06) |
| `IVIL-INFRA02` | infrastructure | True Param Footprint & Leak Guard | **PASS** (6420) | **PASS** (6386) | **PASS** (7.185e+04) | **PASS** (1.837e+04) | **PASS** (7.807e+04) | **PASS** (1.245e+05) |
| `IVIL-INFRA03` | infrastructure | Determinism, Batch & Cross-Backend Parity | **PASS** (0) | **PASS** (0) | **PASS** (0) | **PASS** (0) | **PASS** (0) | **PASS** (0) |
| `IVIL-INFRA04` | infrastructure | Binary Checkpoint Custody & Reload | **PASS** (0) | **PASS** (0) | **PASS** (0) | **PASS** (0) | **PASS** (0) | **PASS** (0) |

## AGI Infrastructure & First-Principles Findings

### INFRA-01-DISPATCH-CROSSOVER — Peak Throughput & Single-Query Latency Ranking (`measured`)
- **Claim:** xavier_10_pytorch_cuda (pytorch_cuda) led peak throughput at 7,743,203.9 samples/s; xavier_iron (rust_avx2) had lowest B=1 latency at 0.014 ms.
- **AGI Infra Implication:** Small-batch interactive reasoning loops (B=1..64) benefit disproportionately from zero-dependency native C++20/Rust kernels, eliminating Python & CUDA kernel-launch overhead.

### ALG-01-CONTINUAL-PRECISION — Continual Nullspace Retraction & SFPE Precision Audit (`measured`)
- **Claim:** 3/4 continual-capable subjects met strict zero-forgetting precision bounds (orth<=1e-5, sfpe<=1e-6, gnp<=1e-5).
- **AGI Infra Implication:** Keeping orthogonal projection bases (U_old) and post-AdamW retraction in float64 eliminates CUDA fp32 matmul drift without penalizing forward-pass speed.

### ALG-02-KV-TOMBSTONE — Algebraic Delta-KV Single-Pass Tombstone Erasure (`measured`)
- **Claim:** Measured algebraic erasure residuals across 3 subjects; float64/native Delta-KV achieves machine-precision erasure.
- **AGI Infra Implication:** Exact linear-algebraic tombstone erasure guarantees non-monotonic memory updates with zero ghost interference on orthogonal keys.

### ARCH-01-MECHANISM-COUPLING — Internal Mechanism Causal Coupling (Mute vs Norm-Matched Sham & Halting) (`measured`)
- **Claim:** Audited causal mechanism coupling across 4 architectures separating true computation from activation-scale shams and uncoupled halting heads.
- **AGI Infra Implication:** Always pair mechanism ablations with norm-matched shams and K=1 vs K=max depth deltas so dead or scale-only modules are caught before scaling.

### INFRA-02-CROSS-BACKEND-PARITY — Cross-Language Numerical Parity (Native C++20 / Rust vs PyTorch) (`measured`)
- **Claim:** Verified bit/float32 numerical agreement between zero-dependency native stacks and PyTorch reference implementations.
- **AGI Infra Implication:** Sub-1e-5 native parity proves AGI engines can train in PyTorch/CUDA and deploy (or run RL/continual loops) in dependency-free C++20/Rust with identical behavior.

### ALG-03-HESSIAN-STABILITY — Hessian Top-Eigenvalue Sharpness & Edge-of-Stability Margin (`measured`)
- **Claim:** Measured dominant Hessian curvature across 4 subject(s); 0 exceeded eta*lambda_max >= 2.0.
- **AGI Infra Implication:** Tracking matrix-free lambda_max prevents learning-rate instability and identifies sharp loss valleys before long GPU runs.

### ALG-04-GRADIENT-CONFLICT — Multi-Task / Multi-Loss Gradient Interference Audit (`measured`)
- **Claim:** Audited pairwise task-gradient cosines across 2 subject(s) for destructive interference and norm dominance.
- **AGI Infra Implication:** Opposing gradient directions (cos < -0.1) or >100x norm ratios indicate multi-objective conflict requiring PCGrad/CAGrad or loss rebalancing.

### ARCH-02-DEEP-INTEGRITY — Causal Mask Integrity, Depth Signal Isometry & Activation Interchange (`measured`)
- **Claim:** Evaluated autoregressive leakage, depth variance/Jacobian ratios, and directional causal mediation across 2 architecture(s).
- **AGI Infra Implication:** Directional activation interchange and causal-mask checks verify that internal states genuinely transmit causal variables across layers.

