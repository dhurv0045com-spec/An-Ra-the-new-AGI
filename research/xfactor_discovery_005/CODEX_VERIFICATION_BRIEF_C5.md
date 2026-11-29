# CODEX Verification Brief — HEXCORE Cycle 5

This brief provides exact, deterministic commands to reproduce and independently falsify every mathematical theorem, numerical benchmark, and production module change delivered in Cycle 5.

## 1. Zero-Dependency Pure-Python Verification (No PyTorch/NumPy Required)

```bash
# 1. Verify Cycle 4 regression tests remain 100% green
python3 tests/test_hexcore_cycle4_pure.py

# 2. Verify Cycle 5 pure-Python tests (exact Q proofs, curator helpers, AST/wiring, py_compile)
python3 tests/test_hexcore_cycle5_pure.py

# 3. Independently re-run Section 1 scientific audit and exact Q proofs
python3 research/xfactor_discovery_005/audit_c4_record.py
python3 research/xfactor_discovery_005/proofA_identifiability_obstructions.py
python3 research/xfactor_discovery_005/proofB_fixed_point_impossibility.py
python3 research/xfactor_discovery_005/proofC_l1_l2_duality.py
```

**Expected exact invariants**:
- `audit_c4_record.py`: confirms `exp7b` raw JSON is `17/18` (not `23/24`), `exp5` `basis_free_closure` is `2/5` (`mean L3 = 0.4000`), `exp4` `OverDissipative_Noise` has false `IMPROVING` at `t=7..10` (`acc: 1.0 -> 0.75`).
- `proofA_identifiability_obstructions.py`: exact `Fraction` match for `Z_4` coset collision, nilpotent `K=1,2,3` collision, and exact Hankel ranks `3` (`pi=(0,0,1,1)`) vs `4` (`pi=(1,0,0,0)`).
- `proofB_fixed_point_impossibility.py`: exact `Fraction` identity between Healthy and `SWAP(p, 1-p)` Adversary B2; confirms Cycle 4 halting is fooled on B2, B3, B4 while GCR-Gate separates all 4 cases.
- `proofC_l1_l2_duality.py`: exact `Fraction` proofs of Theorem 13 (`||P||_2^2 = 2`, `||R||_{1->1} = 7/5`, naive column-L2 explosion `282475249/9765625` at `L=6`) and Theorem 14 (Dual-Fiber product-norm contraction).

## 2. Node.js Numerical Benchmarks (All Seeds Preserved)

```bash
node research/xfactor_discovery_005/expA_structure_free_discovery.mjs
node research/xfactor_discovery_005/expC_continuous_noncommuting_comparison.mjs
node research/xfactor_discovery_005/expD_active_question_discovery.mjs
node research/xfactor_discovery_005/expE_continual_plasticity_preservation.mjs
node research/xfactor_discovery_005/expF_meta_learning_rule_discovery.mjs
node research/xfactor_discovery_005/expG_transformer_bridge_and_ccga.mjs
node research/xfactor_discovery_005/expH_cycle5_addendum_breakthroughs.mjs
```

**Key Falsification Checks**:
1. **Exp A (`noise=0.15` honesty check)**: Verify `expA_structure_free_discovery.json` explicitly reports `HMDL_Discoverer` degrading to `meanL3=0.3525, exactKPhase1Count=0` (worse than `LatentEM_Mixture` `0.4200`), and logs failed pointwise A7 hypothesis (`A7PointwiseFailedHypL1Acc ~ 0.375–0.500`).
2. **Exp C (CE-15 & Abelian falsification)**: Verify `stinespring_cptp_density` has `mean_L12_SignAcc = 0.42` (`864` FLOPs) vs `polar_subspace_contractive` `mean_L12_SignAcc = 1.0`, `mean_L12_MSE = 0.000009` (`72` FLOPs), and `abelian_commutator_penalty` degrades `L12_MSE` to `0.016757`.
3. **Exp D (CE-12 & VOI)**: Verify `standardQBC.detectsAmbiguity === false`, `failedNaiveRandomChallenger.resolvedSeeds === 0`, `csphCurator.resolvedSeeds === 5` (`challengerL2Residual === 0`), and `csph_challenger_voi` matches `oracle_version_space_voi` (`meanTotalCost === 4`).
4. **Exp E (Shared Backbone)**: Verify `FP_OSE_Nullspace` achieves `meanForgettingDelta <= 0.0001` AND `meanNewTask4Mse === 0` while `Naive_FineTune` forgets (`0.1556`) and `Full_Freeze`/`EWC` stay rigid (`~0.125`).
5. **Exp F (Strict Split & Meta-Overfitting)**: Verify train search uses ONLY `(c4_cycle, s4_natural)`, discovered rule beats `Cycle4_Heuristic` (`9/15` vs `4/15`), and `aperiodic_n8` is `0/5` across all rules.
6. **Exp G (9-Arch Bridge + 24-Cell CCGA v2)**: Verify `Transformer_Residual_HexCore` reproduces bypass starvation (`gradStateShare = 0.2561, L10 = 0.2961`), `HexCore_PGC_Only` reaches `L10 = 0.6274` (`gradStateShare = 1.0`), `HexCore_Polar_Vector` / `HexCore_Stinespring_CPTP` honestly underperform on discrete 2-to-1 merges (`0.2305` / `0.2070`), and CCGA v2 reports `21/24 = 0.875` with the 3 `(1,1,0)` mismatches preserved.
7. **Exp H (Cycle 5 Addendum — Dual-Fiber + Birkhoff-Sinkhorn + Viterbi-EM)**: Verify `expH_cycle5_addendum_breakthroughs.json` preserves BOTH failed routing hypotheses (`MI_Entropy = 0.5065`, `Gram_Orthogonal = 0.4117`), confirms `Birkhoff-Sinkhorn Unconstrained` hits `meanL10 = 0.9555 >= 0.90` across 10 seeds, confirms `Dual-Fiber` reaches `SignAcc = 1.0` (`PolarWt = 0.9774`) on `SO(3)` and `meanL10 = 0.8005` (`SimplexWt = 0.9582`) on 10-seed discrete cognitive binding, and confirms `Viterbi-EM` breaks the `sigma = 0.15` wall (`L3 = 0.9821, L10 = 0.9200, exactK = 4/5`).

## 3. PyTorch Integration Check (On Elendril / GPU Host with PyTorch Installed)

```bash
pytest -q tests/test_hexcore_integration.py
```

Verifies `PolarVectorStateBlock` (`||M||_2 <= 1`), `DualFiberStateBlock` (`||M_p||_2 <= 1` and `||M_s||_{1->1} <= 1`), `sinkhorn_birkhoff_routing`, `StinespringCPTPStateBlock` KV-cache parity, `classify_grounded_thinking_step`, and `CausalTransformerV2(..., hexcore_variant="polar_vector" | "stinespring_cptp" | "dual_fiber")` while keeping `V2_MODEL.use_hexcore is False` untouched.

