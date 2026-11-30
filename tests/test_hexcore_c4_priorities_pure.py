"""Pure-Python stdlib verification & regression suite for C4-01..C4-08 & P0 Memoryless Retention.

Runs without PyTorch/NumPy so CI and Elendril environments can verify:
  1. Exact Q rational proofs (Theorem 25 / CE-25 Spectral Guard, Theorem 26 / CE-26 Memoryless DSR,
     and C4-01/02/03 Causal Double Dissociation)
  2. Production Python compilation and AST wiring checks:
       - anra_brain.py: C4-01 causal intervention switches (disable_attention, disable_hexcore)
         and strict preservation of use_hexcore=False default
       - anra/core/hexcore_state.py: ARCTStateBlock (disable_state_transport),
         AdaptiveCognitiveRouter (C4-01/02/03), MemorylessDSRLayer (P0 Theorem 26)
       - training/hexcore_muon.py: C4-05 Certified Holder-Triggered Exact Spectral Guard
         (holder_spectral_upper_bound, exact_spectral_norm) + P0 activity_gated_wd
  3. Presence, reproducibility checkpoints (C4-07), and numerical integrity of all C4-01..C4-08
     and P0 Memoryless Retention artifacts (preserving counterexamples CE-25/CE-26 and Run 1 findings).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import py_compile
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "research" / "c4_priorities_and_retention"


def test_exact_q_proofs_c4_and_retention() -> None:
    proof_script = RES_DIR / "proof_c4_and_retention.py"
    assert proof_script.is_file(), f"Missing {proof_script}"
    proc = subprocess.run(
        [sys.executable, str(proof_script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["all_verified"] is True
    p = data["proofs"]
    assert p["c4_05_spectral_guard_ce25"]["verified"] is True
    assert p["c4_05_spectral_guard_ce25"]["ce25_legacy_1step_power_sigma_sq"] == "0"
    assert p["c4_05_spectral_guard_ce25"]["ce25_true_sigma_sq"] == "100"
    assert p["c4_05_spectral_guard_ce25"]["ce25_holder_bound_sq"] == "100"
    assert p["p0_memoryless_retention_ce26"]["verified"] is True
    assert p["p0_memoryless_retention_ce26"]["cascading_relu_memoryless_forgetting_sq"] == "0"
    assert p["p0_memoryless_retention_ce26"]["ce26_contradictory_input_min_total_err_sq"] == "2"
    assert p["c4_01_02_03_causal_witness"]["verified"] is True
    assert p["c4_01_02_03_causal_witness"]["retrieval_drop_on_disable_attn"] == "1"
    assert p["c4_01_02_03_causal_witness"]["compositional_drop_on_disable_hexcore"] == "1"
    print("[PASS] test_exact_q_proofs_c4_and_retention")


def test_production_compile_and_ast_wiring() -> None:
    targets = [
        ROOT / "anra_brain.py",
        ROOT / "anra" / "core" / "hexcore_state.py",
        ROOT / "training" / "hexcore_muon.py",
        ROOT / "training" / "hexcore_curator.py",
        ROOT / "tests" / "test_hexcore_integration.py",
    ]
    for path in targets:
        py_compile.compile(str(path), doraise=True)

    # 1. Verify anra_brain.py C4-01 switches & use_hexcore=False default
    brain_tree = ast.parse((ROOT / "anra_brain.py").read_text(encoding="utf-8"))
    brain_classes = {n.name: n for n in brain_tree.body if isinstance(n, ast.ClassDef)}
    assert "BlockV2" in brain_classes and "CausalTransformerV2" in brain_classes

    block_methods = {n.name: n for n in brain_classes["BlockV2"].body if isinstance(n, ast.FunctionDef)}
    block_fwd_kw = [a.arg for a in block_methods["forward"].args.kwonlyargs]
    assert "disable_attention" in block_fwd_kw

    ct_methods = {n.name: n for n in brain_classes["CausalTransformerV2"].body if isinstance(n, ast.FunctionDef)}
    run_kw = [a.arg for a in ct_methods["run_all_layers"].args.kwonlyargs]
    fwd_kw = [a.arg for a in ct_methods["forward"].args.kwonlyargs]
    assert "disable_attention" in run_kw and "disable_hexcore" in run_kw
    assert "disable_attention" in fwd_kw and "disable_hexcore" in fwd_kw

    # Check use_hexcore default stays False in CausalTransformerV2.__init__
    init_fn = ct_methods["__init__"]
    kw_defaults = dict(zip([a.arg for a in init_fn.args.kwonlyargs], init_fn.args.kw_defaults))
    assert isinstance(kw_defaults["use_hexcore"], ast.Constant) and kw_defaults["use_hexcore"].value is False

    # 2. Verify anra/core/hexcore_state.py donor modules
    state_tree = ast.parse((ROOT / "anra" / "core" / "hexcore_state.py").read_text(encoding="utf-8"))
    state_classes = {n.name: n for n in state_tree.body if isinstance(n, ast.ClassDef)}
    for cls_name in ("ARCTStateBlock", "AdaptiveCognitiveRouter", "MemorylessDSRLayer"):
        assert cls_name in state_classes, f"Missing {cls_name} in hexcore_state.py"

    arct_methods = {n.name: n for n in state_classes["ARCTStateBlock"].body if isinstance(n, ast.FunctionDef)}
    assert "disable_state_transport" in [a.arg for a in arct_methods["forward"].args.kwonlyargs]

    router_methods = {n.name: n for n in state_classes["AdaptiveCognitiveRouter"].body if isinstance(n, ast.FunctionDef)}
    router_fwd_kw = [a.arg for a in router_methods["forward"].args.kwonlyargs]
    assert {"disable_attention", "disable_hexcore", "invert_router"}.issubset(set(router_fwd_kw))
    assert "polarization_loss" in router_methods

    dsr_methods = {n.name for n in state_classes["MemorylessDSRLayer"].body if isinstance(n, ast.FunctionDef)}
    assert {
        "consolidate_subspace",
        "project_gradients_",
        "apply_activity_gated_wd_",
        "expand_if_exhausted",
    }.issubset(dsr_methods)

    # 3. Verify training/hexcore_muon.py C4-05 Certified Guard & P0 activity_gated_wd
    muon_tree = ast.parse((ROOT / "training" / "hexcore_muon.py").read_text(encoding="utf-8"))
    muon_funcs = {n.name for n in muon_tree.body if isinstance(n, ast.FunctionDef)}
    assert {"holder_spectral_upper_bound", "exact_spectral_norm", "_apply_spectral_guard"}.issubset(muon_funcs)
    muon_cls = next(n for n in muon_tree.body if isinstance(n, ast.ClassDef) and n.name == "HexCoreMuon")
    muon_methods = {n.name: n for n in muon_cls.body if isinstance(n, ast.FunctionDef)}
    muon_init_kw = dict(zip([a.arg for a in muon_methods["__init__"].args.kwonlyargs], muon_methods["__init__"].args.kw_defaults))
    assert "activity_gated_wd" in muon_init_kw
    assert isinstance(muon_init_kw["activity_gated_wd"], ast.Constant) and muon_init_kw["activity_gated_wd"].value is False
    assert "_apply_wd_" in muon_methods
    print("[PASS] test_production_compile_and_ast_wiring")


def test_c4_priorities_and_p0_artifacts_integrity() -> None:
    required_files = [
        RES_DIR / "proof_c4_and_retention.json",
        RES_DIR / "exp_p0_memoryless_retention.json",
        RES_DIR / "exp_c4_01_02_03_causal_mandatory_routing.json",
        RES_DIR / "exp_c4_04_05_factorial_and_spectral.json",
        RES_DIR / "exp_c4_06_08_hidden_worlds_and_transfer.json",
        RES_DIR / "checkpoints" / "p0_retention_checkpoints.json",
        RES_DIR / "checkpoints" / "c4_01_03_checkpoints.json",
        RES_DIR / "checkpoints" / "c4_04_05_logs.json",
        RES_DIR / "checkpoints" / "c4_06_08_predictions.json",
        RES_DIR / "C4_PRIORITIES_AND_RETENTION_REPORT.md",
        RES_DIR / "CODEX_VERIFICATION_BRIEF_C4P.md",
        RES_DIR / "state" / "research_state.json",
    ]
    for f in required_files:
        assert f.is_file(), f"Missing required artifact: {f}"

    # P0 Memoryless Retention
    p0 = json.loads((RES_DIR / "exp_p0_memoryless_retention.json").read_text(encoding="utf-8"))
    assert p0["verdict"]["naive_forgets_severely"] is True
    assert p0["verdict"]["silent_wd_killer_exposed"] is True
    assert p0["verdict"]["dsr_full_zero_dormant_forgetting"] is True
    assert p0["verdict"]["dsr_full_learns_overflow_tasks"] is True
    assert p0["verdict"]["dsr_full_beats_all_baselines_overall"] is True
    assert p0["diagnostic_discovery_run1"]["phenomenon"] == "Noise-Driven Nullspace Collapse"
    assert p0["ce26_contradictory_input_boundary"]["combinedAvgCeiling"] == 0.5

    # C4-01 / C4-02 / C4-03 (preserves exact 5-seed results including seed 2 = 0.575 transparently!)
    c13 = json.loads((RES_DIR / "exp_c4_01_02_03_causal_mandatory_routing.json").read_text(encoding="utf-8"))
    assert c13["verdict"]["c4_03_autonomous_router_separated_without_labels"] is True
    mst = c13["summary"]["mst_adaptive_router"]
    res = c13["summary"]["residual_hexcore"]
    assert mst["full"]["retAcc"] >= 0.99
    assert mst["full"]["compL10Acc"] >= 0.88
    assert mst["full"]["compL10Acc"] > res["full"]["compL10Acc"] + 0.40
    assert sum(1 for s in mst["perSeed"] if s["compL10Acc"] >= 0.999) >= 4
    # C4-01 Causal Double Dissociation: disableAttention kills retrieval, preserves L10; disableHexCore kills L10, preserves retrieval
    assert mst["intervention_disableAttention"]["retAcc"] < 0.35
    assert mst["intervention_disableAttention"]["compL10Acc"] >= 0.85
    assert mst["intervention_disableHexCore"]["retAcc"] >= 0.99
    assert mst["intervention_disableHexCore"]["compL10Acc"] < 0.35
    assert mst["intervention_invertRouter"]["retAcc"] < 0.35
    assert mst["intervention_invertRouter"]["compL10Acc"] < 0.35

    # C4-04 / C4-05
    c45 = json.loads((RES_DIR / "exp_c4_04_05_factorial_and_spectral.json").read_text(encoding="utf-8"))
    assert c45["part1_c4_04_factorial_2x2x2"]["totalRuns"] == 40
    assert len(c45["part1_c4_04_factorial_2x2x2"]["cells"]) == 8
    assert c45["verdict"]["c4_04_all_three_factors_positive_and_best_cell_perfect"] is True
    assert c45["verdict"]["c4_05_legacy_missed_ce25_and_certified_repaired_all"] is True

    # C4-06 / C4-08
    c68 = json.loads((RES_DIR / "exp_c4_06_08_hidden_worlds_and_transfer.json").read_text(encoding="utf-8"))
    assert c68["verdict"]["c4_06_hexcore_clears_16_to_128_states_at_L64"] is True
    assert c68["verdict"]["c4_06_hexcore_beats_unconstrained_rnn_at_N128_L64"] is True
    assert c68["verdict"]["c4_08_hexcore_transfers_to_all_3_unfamiliar_domains"] is True
    assert c68["verdict"]["c4_08_beats_context_baseline_by_large_margin"] is True
    print("[PASS] test_c4_priorities_and_p0_artifacts_integrity")


def main() -> None:
    test_exact_q_proofs_c4_and_retention()
    test_production_compile_and_ast_wiring()
    test_c4_priorities_and_p0_artifacts_integrity()
    print("ALL C4-01..C4-08 & P0 MEMORYLESS RETENTION PURE-PYTHON TESTS PASSED.")


if __name__ == "__main__":
    main()
