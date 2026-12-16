"""Pure-Python stdlib verification & regression suite for HEXCORE Cycle 6.

Runs without PyTorch/NumPy so Elendril/CI environments can verify:
  1. Exact Q proofs (Theorems 15-20 and Counterexamples CE-16..CE-20)
  2. Cycle 6 production curator utilities (operator_relational_fingerprint,
     find_relational_bisimulations, localize_fault_bisection)
  3. Production donor module compilation & AST wiring checks (DualFiberStateBlock Delta_+,
     bounded sinkhorn_birkhoff_routing, CSEExpandableLinear, classify_metacognitive_action,
     and strict preservation of use_hexcore=False default)
  4. Presence & integrity of all Cycle 6 numerical artifacts (all seeds & negative findings preserved).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import py_compile
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.hexcore_curator import (
    find_relational_bisimulations,
    localize_fault_bisection,
    operator_relational_fingerprint,
)


def test_relational_bisimulation_alignment() -> None:
    # 1. Rigid algebra (|Aut(S)| = 1): 0 anchors suffice for unique exact alignment
    rigid_src = [
        [1, 2, 3, 4, 5, 0],  # 6-cycle
        [0, 0, 2, 3, 4, 5],  # asymmetric 2-to-1 merge breaking cyclic symmetry
    ]
    perm = [3, 5, 0, 2, 4, 1]
    inv = [0] * 6
    for i, p in enumerate(perm):
        inv[p] = i
    rigid_tgt = [[perm[op[inv[s]]] for s in range(6)] for op in rigid_src]

    assert operator_relational_fingerprint(rigid_src[0]) == operator_relational_fingerprint(rigid_tgt[0])
    assert operator_relational_fingerprint(rigid_src[1]) == operator_relational_fingerprint(rigid_tgt[1])

    rba_rigid = find_relational_bisimulations(rigid_src, rigid_tgt)
    assert rba_rigid["aligned"] is True
    assert rba_rigid["unique"] is True
    assert rba_rigid["num_bisimulations"] == 1
    assert rba_rigid["solutions"][0] == perm

    # 2. Symmetric Z_4 algebra (CE-17: |Aut(Z_4, +1, -1)| = 4 shifts): 0 anchors -> 4 solutions; 1 anchor -> unique!
    z4_src = [[1, 2, 3, 0], [3, 0, 1, 2]]
    z4_perm = [2, 3, 0, 1]
    z4_inv = [2, 3, 0, 1]
    z4_tgt = [[z4_perm[op[z4_inv[s]]] for s in range(4)] for op in z4_src]

    rba_unanchored = find_relational_bisimulations(z4_src, z4_tgt)
    assert rba_unanchored["aligned"] is True
    assert rba_unanchored["unique"] is False
    assert rba_unanchored["num_bisimulations"] == 4

    rba_anchored = find_relational_bisimulations(z4_src, z4_tgt, anchors={0: z4_perm[0]})
    assert rba_anchored["aligned"] is True
    assert rba_anchored["unique"] is True
    assert rba_anchored["solutions"][0] == z4_perm
    print("[PASS] test_relational_bisimulation_alignment")


def test_counterfactual_fault_bisection() -> None:
    # Reversible L=16 chain with fault injected at step t* = 1..16
    trace = list(range(17))
    for fault_step in range(1, 17):
        res = localize_fault_bisection(trace, lambda step, _st, fs=fault_step: step < fs)
        assert res["fault_detected"] is True
        assert res["localized_step"] == fault_step
        # 1 end-state check + ceil(log2(16)) = 4 bisection probes => <= 5 queries
        assert res["queries_used"] <= 5

    # CE-19 erasure masking: final state passes oracle even if earlier state diverged -> fault_detected=False
    masked = localize_fault_bisection(trace, lambda step, _st: step == 16 or step < 5)
    assert masked["fault_detected"] is False
    assert masked["localized_step"] is None
    print("[PASS] test_counterfactual_fault_bisection")


def test_cycle6_production_compile_and_ast_wiring() -> None:
    targets = [
        ROOT / "anra_brain.py",
        ROOT / "anra/core/hexcore_state.py",
        ROOT / "training/hexcore_curator.py",
        ROOT / "tests/test_hexcore_integration.py",
        ROOT / "research/xfactor_discovery_006/proof1_shortcut_and_trigeometry.py",
        ROOT / "research/xfactor_discovery_006/proof2_bisimulation_metacog_capacity_scaling.py",
    ]
    for path in targets:
        assert path.exists(), f"Missing file: {path}"
        py_compile.compile(str(path), doraise=True)

    # Confirm default production model flag remains untouched
    brain_src = (ROOT / "anra_brain.py").read_text(encoding="utf-8")
    assert "use_hexcore: bool = False" in brain_src

    state_src = (ROOT / "anra/core/hexcore_state.py").read_text(encoding="utf-8")
    state_tree = ast.parse(state_src)
    top_defs = {node.name for node in state_tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    for req in (
        "DualFiberStateBlock",
        "CSEExpandableLinear",
        "classify_metacognitive_action",
        "sinkhorn_birkhoff_routing",
    ):
        assert req in top_defs, f"Missing Cycle 6 symbol in hexcore_state.py: {req}"

    df_cls = next(n for n in state_tree.body if isinstance(n, ast.ClassDef) and n.name == "DualFiberStateBlock")
    df_methods = {m.name for m in df_cls.body if isinstance(m, ast.FunctionDef)}
    assert "_project_col_delta_plus" in df_methods
    assert "simplex_nonnegative: bool = True" in state_src
    assert "logit_bound: float | None = 2.5" in state_src

    cse_cls = next(n for n in state_tree.body if isinstance(n, ast.ClassDef) and n.name == "CSEExpandableLinear")
    cse_methods = {m.name for m in cse_cls.body if isinstance(m, ast.FunctionDef)}
    for req in ("record_protected_subspace", "remaining_nullity", "expand_orthogonal_unit"):
        assert req in cse_methods, f"CSEExpandableLinear missing {req}"

    print("[PASS] test_cycle6_production_compile_and_ast_wiring")


def test_cycle6_exact_proofs_and_empirical_artifacts() -> None:
    c6_dir = ROOT / "research/xfactor_discovery_006"
    for script in (
        "proof1_shortcut_and_trigeometry.py",
        "proof2_bisimulation_metacog_capacity_scaling.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(c6_dir / script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0

    required_jsons = [
        "proof1_shortcut_and_trigeometry.json",
        "proof2_bisimulation_metacog_capacity_scaling.json",
        "exp1_dualfiber_signparity_and_sqfl.json",
        "exp2_representation_invariance_rba.json",
        "exp3_metacognition_partial_verifiers.json",
        "exp4_continual_capacity_exhaustion.json",
        "exp5_unified_arct_and_meta_scaling.json",
        "state/research_state.json",
    ]
    for name in required_jsons:
        p = c6_dir / name
        assert p.exists(), f"Missing Cycle 6 artifact: {name}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0

    # Spot-check key invariants from exact proof & empirical JSONs
    p1 = json.loads((c6_dir / "proof1_shortcut_and_trigeometry.json").read_text(encoding="utf-8"))
    assert p1["theorem_15_shortcut_dominance"]["exact_L10_starvation_factor"] == "1/262144"
    assert p1["theorem_16_trigeometry_cone_resolution"]["delta_plus_forbids_negated_parity_twins"] is True
    assert p1["counterexample_ce16_signed_irreversible_merge"]["in_polar_l2"] is False
    assert p1["counterexample_ce16_signed_irreversible_merge"]["in_simplex_delta_plus"] is False

    p2 = json.loads((c6_dir / "proof2_bisimulation_metacog_capacity_scaling.json").read_text(encoding="utf-8"))
    assert p2["theorem_17_and_ce17_bisimulation"]["z4_exact_conjugacy_P_a_Pinv_eq_b"] is True
    assert p2["theorem_18_and_ce18_partial_verifier_completeness"]["inner_product_h_true_h_wrong"] == "0"
    assert p2["theorem_19_capacity_exhaustion"]["cse_fp_ose_expanded_forgetting"] == "0"
    assert p2["theorem_20_and_ce20_scaling"]["ce20_hankel_memory_floor_rank"] == 4

    e2 = json.loads((c6_dir / "exp2_representation_invariance_rba.json").read_text(encoding="utf-8"))
    assert e2["world_rigid_aut1_zero_shot_transfer_L10"]["meanUnsupervisedRBA_B_Linguistic"] == 1
    assert e2["world_z4_symmetric_ce17_aut8_transfer_L10"]["meanAnchored1QueryRBA_C_Continuous"] == 1

    e3 = json.loads((c6_dir / "exp3_metacognition_partial_verifiers.json").read_text(encoding="utf-8"))
    assert e3["partA_theorem18_ce18_metacognitive_policies"]["MetacognitiveGate_With_GaugeChallenger"]["falsePositiveWrongHalts"] == 0

    e4 = json.loads((c6_dir / "exp4_continual_capacity_exhaustion.json").read_text(encoding="utf-8"))
    assert e4["CSE_FP_OSE"]["meanForgettingDelta"] == 0
    assert e4["CSE_FP_OSE"]["meanFinalWidth"] == 10
    assert e4["Fixed_Width_FP_OSE"]["meanNovelOverflowMSE"] > 1.0

    e5 = json.loads((c6_dir / "exp5_unified_arct_and_meta_scaling.json").read_text(encoding="utf-8"))
    assert e5["partA_problem6_unified_arct_5seeds"]["AR_CT_Unified"]["meanL10"] == 1
    assert e5["partA_problem6_unified_arct_5seeds"]["AR_CT_Unified"]["meanReadingCueAcc"] == 1
    print("[PASS] test_cycle6_exact_proofs_and_empirical_artifacts")


def main() -> None:
    test_relational_bisimulation_alignment()
    test_counterfactual_fault_bisection()
    test_cycle6_production_compile_and_ast_wiring()
    test_cycle6_exact_proofs_and_empirical_artifacts()
    print("ALL CYCLE 6 PURE-PYTHON REGRESSION TESTS PASSED.")


if __name__ == "__main__":
    main()
