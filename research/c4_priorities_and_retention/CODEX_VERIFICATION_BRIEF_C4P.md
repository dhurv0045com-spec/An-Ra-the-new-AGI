# Codex / Elendril Verification Brief — C4-01..C4-08 & P0 Memoryless Dormant-Skill Retention

## 1. Safety & Production Invariants
- `V2_MODEL.use_hexcore` remains strictly `False` (zero change to default AN-RA behavior).
- All new production additions are strictly opt-in:
  - `anra_brain.py`: C4-01 runtime causal intervention flags `disable_attention: bool = False`, `disable_hexcore: bool = False` on `BlockV2.forward` and `CausalTransformerV2.{run_all_layers, forward, get_hidden_states}`.
  - `anra/core/hexcore_state.py`:
    - `ARCTStateBlock`: adds runtime `disable_state_transport: bool = False` causal kill-switch.
    - `AdaptiveCognitiveRouter`: C4-01/02/03 autonomous input-driven convex router `alpha(x) in [0, 1]` with `disable_attention`, `disable_hexcore`, and `invert_router`.
    - `MemorylessDSRLayer`: P0 Theorem 26 zero-replay / zero-episodic-memory / zero-task-ID dormant-skill retention layer (Principal-Energy Covariance Subspace Consolidation + Cascading Right-Nullspace Gradient Projection + Activity-Gated WD + Function-Preserving CSE Expansion + Bias-Free Activation-Normalized Readout).
  - `training/hexcore_muon.py`:
    - C4-05 Certified Hölder-Triggered Exact Spectral Guard (`holder_spectral_upper_bound`, `exact_spectral_norm`, `_apply_spectral_guard`) — eliminates CE-25 orthogonal-to-ones and warm-start blind spots.
    - P0 opt-in `activity_gated_wd: bool = False` — eliminates Silent Weight-Decay Amnesia on dormant parameter rows/elements.

## 2. One-Command Verification Checklist

### Pure-Python / Stdlib CI (Zero PyTorch/NumPy Required)
```bash
python3 -m py_compile anra_brain.py anra/core/hexcore_state.py training/hexcore_muon.py training/hexcore_curator.py tests/test_hexcore_integration.py tests/test_hexcore_c4_priorities_pure.py
python3 research/c4_priorities_and_retention/proof_c4_and_retention.py
python3 tests/test_hexcore_cycle4_pure.py
python3 tests/test_hexcore_cycle5_pure.py
python3 tests/test_hexcore_cycle6_pure.py
python3 tests/test_hexcore_c4_priorities_pure.py
```

### Independent Reproduction of All Numerical Experiments & Checkpoints (C4-07)
```bash
node research/c4_priorities_and_retention/exp_p0_memoryless_retention.mjs
node research/c4_priorities_and_retention/exp_c4_01_02_03_causal_mandatory_routing.mjs
node research/c4_priorities_and_retention/exp_c4_04_05_factorial_and_spectral.mjs
node research/c4_priorities_and_retention/exp_c4_06_08_hidden_worlds_and_transfer.mjs
```

### PyTorch GPU/CPU Integration Suite (Run on Elendril)
```bash
pytest -q tests/test_hexcore_integration.py
```

## 3. Preserved Artifacts & Checkpoints (C4-07)
- `research/c4_priorities_and_retention/proof_c4_and_retention.json` (Exact $\mathbb{Q}$ proofs for Theorem 25, CE-25, Theorem 26, CE-26, Causal Double Dissociation)
- `research/c4_priorities_and_retention/exp_p0_memoryless_retention.json` + `checkpoints/p0_retention_checkpoints.json`
- `research/c4_priorities_and_retention/exp_c4_01_02_03_causal_mandatory_routing.json` + `checkpoints/c4_01_03_checkpoints.json`
- `research/c4_priorities_and_retention/exp_c4_04_05_factorial_and_spectral.json`
- `research/c4_priorities_and_retention/exp_c4_06_08_hidden_worlds_and_transfer.json` + `checkpoints/c4_06_08_predictions.json`
- `research/c4_priorities_and_retention/C4_PRIORITIES_AND_RETENTION_REPORT.md`
- `research/c4_priorities_and_retention/state/research_state.json`
