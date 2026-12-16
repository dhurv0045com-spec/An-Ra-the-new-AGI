"""Pure-Python scientific & structural verification suite for HEXCORE Gen C-V5."""

from __future__ import annotations

import ast
import json
import py_compile
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.gen_c_v5_neural_bridge.gauntlet_hexcore_pack import (
    _load_pure_class_from_file,
    run_all_hexcore_diagnostics,
)
from training.hexcore_curator import AdaptiveEpistemicCurator, CanonicalSplitCustody


class TestGenCV5TheoremsAndBridge(unittest.TestCase):
    def test_exact_theorems_34_to_38_all_verified(self) -> None:
        proc = subprocess.run(
            [sys.executable, "research/gen_c_v5_neural_bridge/proof_gen_c_v5_theorems.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Proof script failed:\n{proc.stdout}\n{proc.stderr}")
        data = json.loads((ROOT / "research/gen_c_v5_neural_bridge/proof_gen_c_v5_theorems.json").read_text())
        self.assertTrue(data["all_verified"])
        self.assertEqual(len(data["theorems"]), 5)
        for thm in data["theorems"]:
            self.assertTrue(thm["verified"], msg=f"Theorem failed: {thm}")

    def test_exp_v5_1_router_and_optimizers_invariants(self) -> None:
        d = json.loads((ROOT / "research/gen_c_v5_neural_bridge/exp_v5_1_n07_neural_bridge_and_optimizers.json").read_text())
        pa = d["part_a_mixed_token_router_bridge"]
        v5 = pa["gen_c_v5_residual_router"]["summary"]
        x8 = pa["x8_n07v3_logprob_mismatch"]["summary"]
        self.assertGreaterEqual(v5["syntax_acc"]["mean"], 0.99)
        self.assertGreater(v5["comp_L4_acc"]["mean"], x8["comp_L4_acc"]["mean"] + 0.35)
        self.assertGreater(v5["causal_state_drop"]["mean"], x8["causal_state_drop"]["mean"] + 0.35)
        self.assertLess(v5["alpha_syntax"]["mean"], 0.05)
        self.assertGreater(v5["alpha_comp"]["mean"], 0.90)

        pb_tight = d["part_b_tight_spectral_ceiling_tau_1p45"]
        self.assertEqual(pb_tight["muon_v3_weyl_certified"]["summary"]["spectral_violations"]["mean"], 0.0)
        self.assertGreater(pb_tight["muon_naive_periodic16_ce38"]["summary"]["spectral_violations"]["mean"], 50.0)

        pb_loose = d["part_b_loose_spectral_ceiling_tau_2p50"]
        self.assertEqual(pb_loose["muon_v3_weyl_certified"]["summary"]["spectral_violations"]["mean"], 0.0)
        self.assertLess(
            pb_loose["muon_v3_weyl_certified"]["summary"]["exact_spectral_checks"]["mean"],
            pb_loose["muon_v2_x8_unamortized"]["summary"]["exact_spectral_checks"]["mean"] / 10.0,
        )

    def test_exp_v5_2_internalization_vs_trace_invariants(self) -> None:
        d = json.loads((ROOT / "research/gen_c_v5_neural_bridge/exp_v5_2_n08_internalization_vs_trace.json").read_text())
        r = d["results"]
        # DEF-19: 1.5x uniform weighting is an exact no-op
        self.assertEqual(
            r["terminal_only_ce"]["summary"]["xfer_L12_acc"]["mean"],
            r["x8_weight_1p5x_noop"]["summary"]["xfer_L12_acc"]["mean"],
        )
        # CE-40: format-shifted trace imitator collapses on autonomous transfer
        self.assertEqual(r["x8_trace_imitator_format_shifted"]["summary"]["xfer_L12_acc"]["mean"], 0.0)
        # N08-v5 latent internalization extrapolates cleanly
        self.assertGreaterEqual(r["n08_v5_latent_internalized"]["summary"]["xfer_L12_acc"]["mean"], 0.99)

    def test_exp_v5_3_shared_backbone_continual_invariants(self) -> None:
        d = json.loads((ROOT / "research/gen_c_v5_neural_bridge/exp_v5_3_n09_shared_backbone_continual.json").read_text())
        r = d["results"]
        x8 = r["x8_head_only_n09_dsr"]["summary"]
        rep = r["equal_cap_replay16"]["summary"]
        v5 = r["n09_v5_layerwise_gsnp_adapter"]["summary"]
        # Reproduces X8 head-only trunk drift & high forgetting
        self.assertGreater(x8["avg_forgetting_4old"]["mean"], 0.40)
        self.assertGreater(x8["task0_backbone_feature_drift"]["mean"], 5.0)
        # Strictly fair parameter budget: v5 <= replay
        self.assertLessEqual(v5["param_count"]["mean"], rep["param_count"]["mean"])
        self.assertGreater(v5["avg_final_acc_5tasks"]["mean"], rep["avg_final_acc_5tasks"]["mean"] + 0.05)
        self.assertLess(v5["avg_forgetting_4old"]["mean"], 0.01)
        self.assertLess(v5["task0_backbone_feature_drift"]["mean"], 0.10)

    def test_exp_v5_4_curator_and_metacognition_invariants(self) -> None:
        d = json.loads((ROOT / "research/gen_c_v5_neural_bridge/exp_v5_4_curator_and_metacognition.json").read_text())
        c4 = d["part_a_curator_v2_efficiency"]["budget_4"]
        self.assertEqual(c4["curator_v2_adaptive_eig"]["summary"]["split_leaks"]["mean"], 0.0)
        self.assertEqual(c4["curator_v2_adaptive_eig"]["summary"]["degenerate_pairs"]["mean"], 0.0)
        self.assertGreater(
            c4["curator_v2_adaptive_eig"]["summary"]["transfer_L4_acc"]["mean"],
            c4["random_broad"]["summary"]["transfer_L4_acc"]["mean"] + 0.20,
        )
        m = d["part_b_executed_metacognition"]
        self.assertEqual(m["d04_v2_executed_controller"]["summary"]["ce14_adversarial_safety"]["mean"], 1.0)
        self.assertEqual(m["d04_v2_executed_controller"]["summary"]["wrong_rate"]["mean"], 0.0)
        self.assertEqual(m["x8_disconnected_halt_logit"]["summary"]["ce14_adversarial_safety"]["mean"], 0.0)


class TestGenCV5ProductionUnitsAndGauntlet(unittest.TestCase):
    def test_gauntlet_hx01_to_hx10_all_pass_with_planted_defect_detection(self) -> None:
        report = run_all_hexcore_diagnostics()
        self.assertTrue(report["all_passed"], msg=f"GAUNTLET HX pack failed: {report}")
        self.assertEqual(report["total"], 10)
        self.assertEqual(report["passed"], 10)
        for o in report["outcomes"]:
            self.assertTrue(o["positive_check_passed"], msg=f"{o['test_id']} positive check failed")
            self.assertTrue(o["planted_defect_caught"], msg=f"{o['test_id']} failed to catch planted defect")

    def test_canonical_split_custody_and_adaptive_curator_pure_python(self) -> None:
        custody = CanonicalSplitCustody(salt="unit-test-v5")
        eval_keys = [f"comp|{i}|a" for i in range(60) if custody.assign_bucket(f"comp|{i}|a", depth=1) != "train"]
        self.assertGreater(len(eval_keys), 0)
        for ek in eval_keys[:5]:
            self.assertFalse(custody.admit_train_example(ek, depth=1))
        self.assertEqual(custody.rejected_leaks, min(5, len(eval_keys)))
        self.assertTrue(custody.verify_disjoint({"eval": eval_keys})["disjoint"])

        true_ops = {"dbl": (0, 2, 4, 0, 2, 4), "neg": (0, 5, 4, 3, 2, 1), "add1": (1, 2, 3, 4, 5, 0)}
        curator = AdaptiveEpistemicCurator(["dbl", "neg", "add1"], [true_ops], custody=custody, seed=42)
        for _ in range(15):
            pair = curator.generate_non_degenerate_counterfactual_pair(true_ops, depth=1)
            self.assertIsNotNone(pair)
            assert pair is not None
            self.assertNotEqual(pair[0]["target"], pair[1]["target"])

    def test_executed_metacognitive_controller_all_five_actions(self) -> None:
        Ctrl = _load_pure_class_from_file("anra/core/hexcore_state.py", "ExecutedMetacognitiveController")
        ctrl = Ctrl(max_compute_steps=3, max_revisions=1, max_queries=1)
        self.assertEqual(
            ctrl.decide_action(step=1, revisions_used=0, queries_used=0, structural_residual=0.0, top1_prob=0.95, margin=0.8, state_delta=0.01),
            "TERMINATE",
        )
        self.assertEqual(
            ctrl.decide_action(step=1, revisions_used=0, queries_used=0, structural_residual=0.5, top1_prob=0.99, margin=0.99, state_delta=0.0),
            "REVISE",
        )
        self.assertEqual(
            ctrl.decide_action(step=1, revisions_used=0, queries_used=0, structural_residual=0.01, top1_prob=0.55, margin=0.10, state_delta=0.02, challenger_disagreement=0.4, query_available=True),
            "QUERY_EVIDENCE",
        )
        self.assertEqual(
            ctrl.decide_action(step=1, revisions_used=0, queries_used=0, structural_residual=0.01, top1_prob=0.55, margin=0.10, state_delta=0.20, challenger_disagreement=0.0, query_available=False),
            "CONTINUE_COMPUTE",
        )
        self.assertEqual(
            ctrl.decide_action(step=3, revisions_used=1, queries_used=0, structural_residual=0.5, top1_prob=0.99, margin=0.99, state_delta=0.0),
            "ABSTAIN",
        )

    def test_production_pytorch_files_compile_and_preserve_default_off(self) -> None:
        for rel in [
            "anra/core/hexcore_state.py",
            "training/hexcore_muon.py",
            "training/hexcore_curator.py",
            "anra_brain.py",
        ]:
            py_compile.compile(str(ROOT / rel), doraise=True)

        # Verify expected Gen C-V5 symbols exist in production modules
        hs_src = (ROOT / "anra/core/hexcore_state.py").read_text(encoding="utf-8")
        hs_classes = {n.name for n in ast.parse(hs_src).body if isinstance(n, ast.ClassDef)}
        for cls_name in (
            "ResidualCompetenceRouter",
            "LatentInternalizedCDCE",
            "LayerwiseGSNPAdapter",
            "LayerwiseGSNPBackboneGuard",
            "ExecutedMetacognitiveController",
        ):
            self.assertIn(cls_name, hs_classes)

        muon_src = (ROOT / "training/hexcore_muon.py").read_text(encoding="utf-8")
        muon_tree = ast.parse(muon_src)
        muon_defs = {n.name for n in muon_tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        for sym in ("WeylAmortizedSpectralGuard", "HexCoreMuonV3", "build_independent_optimizer"):
            self.assertIn(sym, muon_defs)

        # Verify V2_MODEL.use_hexcore remains False by default!
        brain_src = (ROOT / "anra_brain.py").read_text(encoding="utf-8")
        self.assertIn("use_hexcore: bool = False", brain_src)


if __name__ == "__main__":
    unittest.main()
