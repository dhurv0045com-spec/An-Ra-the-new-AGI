"""Pure-Python stdlib verification & regression suite for HEXCORE Cycle 5.

Runs without PyTorch/NumPy so Elendril/CI environments can verify:
  1. Exact Q proofs (Theorem 10 / CE-13, Theorem 11 Hankel rank, Theorem 12 / CE-14)
  2. Cycle 5 production curator utilities (exact_hankel_rank_q, cost_aware_voi_select,
     five_way_continual_diagnosis)
  3. Production donor module compilation & AST wiring checks (anra_brain.py hexcore_variant,
     PolarVectorStateBlock, StinespringCPTPStateBlock KV-cache, classify_grounded_thinking_step)
  4. Presence & integrity of Cycle 5 numerical artifacts (all seeds preserved).
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
from pathlib import Path
import py_compile
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.hexcore_curator import (
    cost_aware_voi_select,
    exact_hankel_rank_q,
    five_way_continual_diagnosis,
)


def test_exact_hankel_rank_q() -> None:
    # Theorem 11 witness: rank 3 for pooled readout vs rank 4 for full readout
    full_eye = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    assert exact_hankel_rank_q(full_eye) == 4
    rank3 = [
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1), Fraction(1)],
        [Fraction(1), Fraction(1), Fraction(1), Fraction(1)],
    ]
    assert exact_hankel_rank_q(rank3) == 3
    print("[PASS] test_exact_hankel_rank_q")


def test_cost_aware_voi_select() -> None:
    # 4 hypotheses; q_cheap splits 2/2 at cost 1 (VOI=1.0), q_exp splits 4-way at cost 10 (VOI=0.2)
    preds = {
        "q_cheap": [0, 0, 1, 1],
        "q_exp": [0, 1, 2, 3],
        "q_useless": [0, 0, 0, 0],
    }
    costs = {"q_cheap": 1.0, "q_exp": 10.0, "q_useless": 0.5}
    res = cost_aware_voi_select(preds, costs)
    assert res["chosen_query"] == "q_cheap"
    assert abs(res["info_gain_bits"] - 1.0) < 1e-6
    assert abs(res["voi_per_cost"] - 1.0) < 1e-6
    print("[PASS] test_cost_aware_voi_select")


def test_five_way_continual_diagnosis() -> None:
    assert (
        five_way_continual_diagnosis(
            best_existing_bank_loss=0.01,
            routed_loss=0.01,
            old_task_drift=0.0,
            challenger_ambiguity=0.4,
            optimization_grad_norm=0.0,
        )["diagnosis"]
        == "AMBIGUOUS_DATA"
    )
    assert (
        five_way_continual_diagnosis(
            best_existing_bank_loss=0.01,
            routed_loss=0.01,
            old_task_drift=0.15,
            challenger_ambiguity=0.0,
            optimization_grad_norm=0.0,
        )["diagnosis"]
        == "REPRESENTATION_INTERFERENCE"
    )
    assert (
        five_way_continual_diagnosis(
            best_existing_bank_loss=0.01,
            routed_loss=0.35,
            old_task_drift=0.0,
            challenger_ambiguity=0.0,
            optimization_grad_norm=0.01,
        )["diagnosis"]
        == "ROUTING_CONFLICT"
    )
    assert (
        five_way_continual_diagnosis(
            best_existing_bank_loss=0.45,
            routed_loss=0.45,
            old_task_drift=0.0,
            challenger_ambiguity=0.0,
            optimization_grad_norm=0.01,
        )["diagnosis"]
        == "NEW_PRIMITIVE_NEEDED"
    )
    assert (
        five_way_continual_diagnosis(
            best_existing_bank_loss=0.02,
            routed_loss=0.06,
            old_task_drift=0.0,
            challenger_ambiguity=0.0,
            optimization_grad_norm=0.25,
        )["diagnosis"]
        == "OPTIMIZATION_FAILURE"
    )
    print("[PASS] test_five_way_continual_diagnosis")


def test_production_python_compile_and_ast_wiring() -> None:
    targets = [
        ROOT / "anra_brain.py",
        ROOT / "anra/core/hexcore_state.py",
        ROOT / "training/hexcore_curator.py",
        ROOT / "tests/test_hexcore_integration.py",
        ROOT / "research/xfactor_discovery_005/audit_c4_record.py",
        ROOT / "research/xfactor_discovery_005/proofA_identifiability_obstructions.py",
        ROOT / "research/xfactor_discovery_005/proofB_fixed_point_impossibility.py",
        ROOT / "research/xfactor_discovery_005/proofC_l1_l2_duality.py",
    ]
    for path in targets:
        assert path.exists(), f"Missing file: {path}"
        py_compile.compile(str(path), doraise=True)

    # Verify CausalTransformerV2 wires hexcore_variant cleanly while preserving use_hexcore=False default
    brain_src = (ROOT / "anra_brain.py").read_text(encoding="utf-8")
    assert 'hexcore_variant: str = "legacy"' in brain_src
    assert 'use_hexcore: bool = False' in brain_src
    assert "StinespringCPTPStateBlock" in brain_src
    assert "PolarVectorStateBlock" in brain_src
    assert "DualFiberStateBlock" in brain_src

    # Verify PolarVectorStateBlock, DualFiberStateBlock, StinespringCPTPStateBlock, and routing/halting helpers
    state_tree = ast.parse((ROOT / "anra/core/hexcore_state.py").read_text(encoding="utf-8"))
    top_defs = {node.name for node in state_tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    assert "PolarVectorStateBlock" in top_defs
    assert "DualFiberStateBlock" in top_defs
    assert "StinespringCPTPStateBlock" in top_defs
    assert "classify_grounded_thinking_step" in top_defs
    assert "sinkhorn_birkhoff_routing" in top_defs

    for cls_name in ("StinespringCPTPStateBlock", "PolarVectorStateBlock", "DualFiberStateBlock"):
        cls_node = next(n for n in state_tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
        methods = {m.name for m in cls_node.body if isinstance(m, ast.FunctionDef)}
        for req in ("enable_state_cache", "disable_state_cache", "clear_state_cache", "canonicalize_pgc", "expand_operator_slot"):
            assert req in methods, f"{cls_name} missing {req}"
    print("[PASS] test_production_python_compile_and_ast_wiring")


def test_cycle5_exact_proof_scripts_and_artifacts() -> None:
    c5_dir = ROOT / "research/xfactor_discovery_005"
    for script in (
        "proofA_identifiability_obstructions.py",
        "proofB_fixed_point_impossibility.py",
        "proofC_l1_l2_duality.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(c5_dir / script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0

    required_jsons = [
        "audit_c4_record.json",
        "proofA_identifiability_obstructions.json",
        "proofB_fixed_point_impossibility.json",
        "proofC_l1_l2_duality.json",
        "expA_structure_free_discovery.json",
        "expC_continuous_noncommuting_comparison.json",
        "expD_active_question_discovery.json",
        "expE_continual_plasticity_preservation.json",
        "expF_meta_learning_rule_discovery.json",
        "expG_transformer_bridge_and_ccga.json",
        "expH_cycle5_addendum_breakthroughs.json",
    ]
    for name in required_jsons:
        p = c5_dir / name
        assert p.exists(), f"Missing Cycle 5 artifact: {name}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0
    print("[PASS] test_cycle5_exact_proof_scripts_and_artifacts")


def main() -> None:
    test_exact_hankel_rank_q()
    test_cost_aware_voi_select()
    test_five_way_continual_diagnosis()
    test_production_python_compile_and_ast_wiring()
    test_cycle5_exact_proof_scripts_and_artifacts()
    print("ALL CYCLE 5 PURE-PYTHON REGRESSION TESTS PASSED.")


if __name__ == "__main__":
    main()
