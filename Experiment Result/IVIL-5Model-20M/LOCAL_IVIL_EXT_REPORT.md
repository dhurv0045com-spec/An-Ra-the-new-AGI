# IVIL+ Deep Algorithm & Architecture Extension Report (v1.0.0)

- **Generated (UTC):** `2026-12-26T13:08:44.692938+00:00` | **Schema:** `anra-ivil-deep-extension-v1`
- **Totals:** PASS=`33` | FAIL=`15` | UNSUPPORTED=`0` | ADAPTER_ERROR=`0`

## Subject Summary Matrix
| Subject | Lang | Params | ALG11 Rank | ALG12 muP | ALG13 GNS | ALG14 Precond | ARCH10 Extrap | ARCH11 Iso | ARCH12 Mod | ARCH13 Cal |
|---|---|---:|---|---|---|---|---|---|---|---|
| `xavier_iron_seq` | `rust` | 124,491 | PASS (1) | PASS (14.6) | PASS (0.215) | FAIL (0.541) | PASS (0.999) | PASS (0.167) | FAIL (0.0253) | PASS (0.806) |
| `xavier_cpp_seq` | `cpp20` | 124,485 | PASS (1) | PASS (6.15) | PASS (0.257) | FAIL (0.59) | PASS (0.998) | PASS (0.101) | FAIL (0.0607) | PASS (0.882) |
| `xavier10_routed` | `python` | 134,214 | PASS (1) | FAIL (3.94e+09) | PASS (0.237) | FAIL (0.231) | PASS (0.996) | PASS (0.266) | FAIL (0.0217) | PASS (0.667) |
| `xavier12_gnp_kv` | `python` | 124,228 | PASS (1) | PASS (48.1) | PASS (0.237) | FAIL (0.279) | PASS (0.998) | PASS (0.275) | FAIL (0.0238) | PASS (0.917) |
| `briareus_v4_tiny` | `python` | 76,014 | PASS (1) | PASS (29.3) | PASS (0.255) | FAIL (0.301) | PASS (0.997) | PASS (0.579) | FAIL (0.0346) | FAIL (0.167) |
| `transformer_tiny` | `python` | 22,533 | PASS (1) | PASS (29.2) | PASS (0.283) | FAIL (0.336) | PASS (0.999) | PASS (0.612) | FAIL (0.0387) | FAIL (0.0833) |

## Key AGI Design Signals
- **Continual Plasticity & Singular-Value Rank Retention**: 6/6 measured subjects passed; leader=transformer_tiny (1); failed=none. *(Implication: Effective weight rank exp(H(sigma^2)) and active neuron ratio must not collapse under continual shift.)*
- **Update-to-Weight Ratio & muP Scale-Transfer Stability**: 5/6 measured subjects passed; leader=xavier_cpp_seq (6.153); failed=['xavier10_routed']. *(Implication: Relative parameter updates ||dW||_F / (||W||_F + 1e-8) stay balanced across depth under scaling.)*
- **Gradient Noise Scale & Batch-Size Efficiency**: 6/6 measured subjects passed; leader=transformer_tiny (0.283); failed=none. *(Implication: Estimate B_noise = tr(Sigma)/(||G||^2 + eps) and micro-batch SNR to quantify sample efficiency.)*
- **Optimizer Preconditioning & Curvature Alignment Gain**: 0/6 measured subjects passed; leader=xavier_cpp_seq (0.5897); failed=['xavier_iron_seq', 'xavier_cpp_seq', 'xavier10_routed', 'xavier12_gnp_kv', 'briareus_v4_tiny', 'transformer_tiny']. *(Implication: Matched-norm actual optimizer step must achieve >= SGD loss decrease per unit ||dtheta||_2.)*
- **OOD Length / Horizon Extrapolation Retention**: 6/6 measured subjects passed; leader=transformer_tiny (0.9991); failed=none. *(Implication: Architecture maintains finite, non-collapsed outputs/accuracy at 2x-4x training horizon.)*
- **Depth Representation Effective Dimensionality & Isotropy**: 6/6 measured subjects passed; leader=transformer_tiny (0.6119); failed=none. *(Implication: Hidden representations resist rank-1 tunnel collapse across depth (high participation ratio, low anisotropy).)*
- **Circuit Modularity & Branch / Head Specialization**: 0/6 measured subjects passed; leader=xavier_cpp_seq (0.0607); failed=['xavier_iron_seq', 'xavier_cpp_seq', 'xavier10_routed', 'xavier12_gnp_kv', 'briareus_v4_tiny', 'transformer_tiny']. *(Implication: Parallel reasoning branches/heads differentiate meaningfully across distinct task families.)*
- **OOD Uncertainty Calibration (ECE) & Selective Abstention AUROC**: 4/6 measured subjects passed; leader=xavier12_gnp_kv (0.9167); failed=['briareus_v4_tiny', 'transformer_tiny']. *(Implication: In-distribution confidence matches accuracy (low ECE) and flags OOD/unidentifiable inputs (high AUROC).)*
