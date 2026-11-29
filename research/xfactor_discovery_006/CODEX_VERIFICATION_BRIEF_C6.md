# HEXCORE Cycle 6 — Verification & Audit Brief (`CODEX_VERIFICATION_BRIEF_C6.md`)

**Target Branch:** `anra-hexcore` (`dhurv0045com-spec/An-Ra-the-new-AGI`)  
**Scope:** Independent reproducibility & scientific-honesty audit of Cycle 6 (`research/xfactor_discovery_006/`).

## 1. Exact Zero-Dependency Verification Commands

Run from repository root:

```bash
# 1. All exact rational (Q) theorem & counterexample proofs (Cycle 6)
python3 research/xfactor_discovery_006/proof1_shortcut_and_trigeometry.py
python3 research/xfactor_discovery_006/proof2_bisimulation_metacog_capacity_scaling.py

# 2. All Cycle 4, Cycle 5, and Cycle 6 pure-Python stdlib regression suites
python3 tests/test_hexcore_cycle4_pure.py
python3 tests/test_hexcore_cycle5_pure.py
python3 tests/test_hexcore_cycle6_pure.py

# 3. Re-run Cycle 6 empirical benchmarks (Node.js >= 18)
node research/xfactor_discovery_006/exp1_dualfiber_signparity_and_sqfl.mjs
node research/xfactor_discovery_006/exp2_representation_invariance_rba.mjs
node research/xfactor_discovery_006/exp3_metacognition_partial_verifiers.mjs
node research/xfactor_discovery_006/exp4_continual_capacity_exhaustion.mjs
node research/xfactor_discovery_006/exp5_unified_arct_and_meta_scaling.mjs

# 4. PyTorch integration suite (in GPU/torch environment such as Elendril)
pytest -q tests/test_hexcore_integration.py
```

## 2. Production Safety Guarantees

- `V2_MODEL.use_hexcore` remains `False` (zero impact on default AN-RA training/inference).
- All Cycle 6 additions in `anra/core/hexcore_state.py` (`DualFiberStateBlock` $\Delta_+$ projection, bounded `sinkhorn_birkhoff_routing`, `CSEExpandableLinear`, `classify_metacognitive_action`) and `training/hexcore_curator.py` (`operator_relational_fingerprint`, `find_relational_bisimulations`, `localize_fault_bisection`) are strictly opt-in and backward-compatible with Cycle 4 & Cycle 5 tests.
- Zero substantial GPU training was executed locally.

## 3. Preserved Negative Results & Honest Boundaries (Check Before Approving Claims)

1. **Dual-Fiber Unconditional $L=10$ Bar NOT Yet Cleared by Single-Start SGD:** `Delta_+` + Bounded Sinkhorn eliminated `100%` of sign-parity flips (`0/40` runs) and lifted `L3` to `0.9167` and `L10` to `0.7813` (`9/10` bijective routing), but fell short of Cycle 5's `0.85` bar due to bilinear non-convexity on un-witnessed $L=2$ pairs.
2. **Falsified Hypothesis (`MirrorSimplex`):** Smooth softmax-with-slack parameterization of $\Delta_+$ degraded `L10` to `0.4284` (`1/10` perfect) despite `10/10` bijective routing due to vanishing gradients near simplex vertices.
3. **CE-16 Expressivity Boundary:** Signed irreversible merges (`[[-1,-1],[0,0]]`) lie outside both Polar $\ell_2$ and $\Delta_+$ (`Delta_+ MSE = 0.34095` vs `Signed-L1 MSE = 0.000919`).
4. **SQFL Nonlinear Boundary:** Linear SQFL fails on quadratic $z \mapsto z^2$ (`MSE = 0.2971` vs MLP `0.000233`), confirming a nonlinear lifting map is required for non-associative/nonlinear state dynamics.
5. **CE-17 & CE-19 Hard Ceilings:** Unsupervised RBA cannot beat `0.25` on symmetric $\mathbb{Z}_4$ without 1 anchor; end-state-only fault checks cannot detect `32/64` erasure-masked faults.
6. **Problem 7 Meta-Discovery Scope:** `RegimeDSL` beats `SGD_Momentum` (`14/15` vs `10/15`, `-45%` MSE) and achieves lowest held-out identifiable MSE (`0.009870`), but ties `Adam_Standard` on solve count (`14/15`) and hits `0/5` on the unidentifiable even-only $\mathbb{Z}_4$ control.
7. **CE-20 Invariant-Subspace Refinement:** Mass-conserving argmax on $C_4$/$C_5$ succeeds at $r=3$, while exact linear state reconstruction strictly obeys the Hankel rank lower bound `MSE >= (4-r)/16` for $r < 4$.
