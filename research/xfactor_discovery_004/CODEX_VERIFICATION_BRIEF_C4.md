# HEXCORE Cycle 4 — Codex Verification Brief

All scripts in `research/xfactor_discovery_004/` are self-contained (zero external dependencies: Python 3 stdlib + Node.js 22) and verify every theorem, proof, counterexample, and production module introduced in Cycle 4.

## Verification Commands
```bash
# 1. Exact Q/Z algebraic proofs (Oblique PGC, Wedderburn PGC, aperiodic_n8 rigidity, CE-11 S_4 conference proof)
python3 research/xfactor_discovery_004/exp2_q2_wedderburn_exact.py
python3 research/xfactor_discovery_004/verify_ce11_conference_exact.py
python3 research/xfactor_discovery_004/exp7_q11_and_symmetry_twin.py

# 2. Pure-Python unit & regression suite for Cycle 4 production modules (zero torch dependency)
python3 tests/test_hexcore_cycle4_pure.py

# 3. Fast Node.js V8 numerical experiments (all 14 questions)
node research/xfactor_discovery_004/exp2b_quasi_involution_traps.mjs
node research/xfactor_discovery_004/exp1_stinespring_and_born_stiefel.mjs
node research/xfactor_discovery_004/exp1c_annealed_cptp_and_ce11_inspect.mjs
node research/xfactor_discovery_004/exp5_basis_free_q4.mjs
node research/xfactor_discovery_004/exp3_unsupervised_curator.mjs
node research/xfactor_discovery_004/exp4_ce10_and_halting.mjs
node research/xfactor_discovery_004/exp6_q3_q8_q9_q10.mjs
node research/xfactor_discovery_004/exp7b_q11_self_adapting_meta.mjs

# 4. Full PyTorch integration test suite (run in GPU/PyTorch environment)
pytest -q tests/test_hexcore_integration.py tests/test_hexcore_cycle4_pure.py
```

## Production Files Updated in Cycle 4
- `anra/core/hexcore_state.py`: added `classify_halting_step` and `StinespringCPTPStateBlock` (block-diagonal tall-Stiefel Kraus transport, operator-routed fusion, $O(d)$-invariant decoherence aux loss, Landauer erasure diagnostic, zero-forgetting slot expansion).
- `training/hexcore_muon.py`: added `stiefel_tangent_project`, `tall_stiefel_polar_retract`, and `use_stiefel=True` Riemannian Stiefel parameter group mode inside `HexCoreMuon`.
- `training/hexcore_curator.py`: added `oblique_perron_reflection`, `wedderburn_block_pgc`, and `zero_privilege_symmetry_twin_query`.
- `tests/test_hexcore_cycle4_pure.py` & `tests/test_hexcore_integration.py`: added regression tests for all Cycle 4 invariants.
