"""Pure-Python regression suite for HEXCORE Gen C-V3 breakthroughs (N07, N08, N09, Theorems 28-30)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "research" / "gen_c_v3_breakthroughs"


class TestGenCV3Breakthroughs(unittest.TestCase):
    def test_exact_rational_proofs_execute_and_verify(self) -> None:
        script = DIR / "proof_gen_c_v3_theorems.py"
        self.assertTrue(script.exists(), "Missing proof_gen_c_v3_theorems.py")
        res = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("VERIFIED", res.stdout.upper())
        data = json.loads((DIR / "proof_gen_c_v3_theorems.json").read_text(encoding="utf-8"))
        self.assertTrue(data["all_verified"])
        proofs = data["proofs"]
        t28 = proofs["theorem_28_ce31_router_collapse"]
        t29 = proofs["theorem_29_ce32_trajectory_supervision"]
        t30 = proofs["theorem_30_ce33_nonlinear_rank_escape"]
        self.assertEqual(t28["ce31_trap_total_dL_dalpha_with_perfect_state"], "391/10000")
        self.assertEqual(t28["n07_escape_dL_dalpha_with_perfect_state"], "-99/10000")
        self.assertEqual(t28["state_gradient_starvation_ratio"], "20000/101")
        self.assertEqual(t29["unseen_L16_shortcut_accuracy"], "0/3")
        self.assertEqual(t29["unseen_L16_true_accuracy"], "3/3")
        self.assertEqual(t29["n08_step1_shortcut_penalty_sq"], "6")
        self.assertEqual(t30["linear_input_nullspace_dim"], 0)
        self.assertEqual(t30["expanded_hidden_nullspace_dim"], 2)
        self.assertEqual(t30["task1_forgetting_sq"], "0")
        self.assertEqual(t30["task2_error_sq"], "0")
        self.assertEqual(t30["ce33_identical_support_min_err_sq"], "2")

    def test_exp1_n07_cures_router_collapse(self) -> None:
        data = json.loads((DIR / "exp1_cure_router_collapse_n07.json").read_text(encoding="utf-8"))
        self.assertEqual(data["seeds"], [7, 19, 41, 73, 101])
        collapse = data["regimes"]["NB3_FastShortcut_Collapse"]
        legacy = collapse["legacy_polarized_router"]
        nopolar = collapse["coupled_nopolar_only"]
        n07 = collapse["decoupled_competence_n07"]

        # NB3 collapse faithfully reproduced on legacy AND coupled_nopolar_only
        self.assertGreaterEqual(legacy["mean_fracAlphaLt005OnCompL10"], 0.99)
        self.assertLessEqual(legacy["mean_compL10Acc"], 0.35)
        self.assertLessEqual(legacy["causal_means"]["disableState_compL10FlipRate"], 0.01)
        self.assertGreaterEqual(nopolar["mean_fracAlphaLt005OnCompL10"], 0.99)

        # N07 rescues 5/5 seeds cleanly with zero collapse and high causal transport flips
        self.assertGreaterEqual(n07["mean_retAcc"], 0.99)
        self.assertGreaterEqual(n07["mean_compL10Acc"], 0.99)
        self.assertLessEqual(n07["mean_alphaOnRetrieval"], 0.02)
        self.assertGreaterEqual(n07["mean_alphaOnCompL10"], 0.99)
        self.assertEqual(n07["mean_fracAlphaLt005OnCompL10"], 0.0)
        self.assertGreaterEqual(n07["causal_means"]["disableState_compL10FlipRate"], 0.65)

        # Zero regression on Mixed_L2_L3_20pct
        mixed_n07 = data["regimes"]["Mixed_L2_L3_20pct"]["decoupled_competence_n07"]
        self.assertGreaterEqual(mixed_n07["mean_compL10Acc"], 0.99)

    def test_exp2_n08_breaks_periodic_ce32_wall(self) -> None:
        data = json.loads((DIR / "exp2_trajectory_supervised_cdce_n08.json").read_text(encoding="utf-8"))
        self.assertEqual(data["seeds"], [7, 19, 41, 73, 101])

        # HardMultiHop: CDCE crushes DenseMLP even when DenseMLP receives trajectory supervision
        hard = data["regimes"]["HardMultiHop_L3_4"]
        self.assertGreaterEqual(hard["TrajSup_CDCE_N08"]["summary"]["L32"]["joint4View"], 0.90)
        self.assertLessEqual(hard["TrajSup_DenseMLP"]["summary"]["L32"]["joint4View"], 0.10)

        # Periodic_CE32_L6: FinalTokenCE_CDCE and TrajSup_DenseMLP both fail (0% 4-view joint);
        # TrajSup_CDCE_N08 breaks through cleanly across L=3, 16, 32
        per = data["regimes"]["Periodic_CE32_L6"]
        self.assertEqual(per["FinalTokenCE_CDCE"]["summary"]["L32"]["joint4View"], 0.0)
        self.assertEqual(per["TrajSup_DenseMLP"]["summary"]["L32"]["joint4View"], 0.0)
        self.assertGreaterEqual(per["TrajSup_CDCE_N08"]["summary"]["L3"]["joint4View"], 0.60)
        self.assertGreaterEqual(per["TrajSup_CDCE_N08"]["summary"]["L32"]["joint4View"], 0.45)

    def test_exp3_n09_breaks_full_rank_saturation_wall(self) -> None:
        data = json.loads((DIR / "exp3_gsnp_dsr_rank_escape_n09.json").read_text(encoding="utf-8"))
        self.assertEqual(data["seeds"], [7, 19, 41, 73, 101])

        # Zero unnecessary growth on low-rank / moderate-overlap regimes
        for rname in ("orthogonal_low_rank", "moderate_overlap"):
            n09 = data["regimes"][rname]["gsnp_expandable_dsr_n09"]["summary"]
            self.assertGreaterEqual(n09["mean_allTasksMean"], 0.99)
            self.assertEqual(n09["mean_forgetting"], 0.0)
            self.assertEqual(n09["mean_expansions"], 0.0)

        # Correlated full-rank 32D wall: dsr_v2 freezes, N09 achieves 100% with 0% forgetting and beats replay_64
        corr = data["regimes"]["correlated_high_rank"]
        self.assertEqual(corr["dsr_v2"]["summary"]["mean_newAcc"], 0.0)
        self.assertGreaterEqual(corr["gsnp_expandable_dsr_n09"]["summary"]["mean_allTasksMean"], 0.99)
        self.assertEqual(corr["gsnp_expandable_dsr_n09"]["summary"]["mean_forgetting"], 0.0)
        self.assertGreater(
            corr["gsnp_expandable_dsr_n09"]["summary"]["mean_allTasksMean"],
            corr["replay_64"]["summary"]["mean_allTasksMean"],
        )

        # Zero-mean anisotropic full-rank 32D wall: N09 beats replay_64 with Cholesky Mahalanobis NLL
        zm = data["regimes"]["zero_mean_anisotropic_high_rank"]
        self.assertEqual(zm["dsr_v2"]["summary"]["mean_newAcc"], 0.0)
        self.assertGreaterEqual(zm["gsnp_expandable_dsr_n09"]["summary"]["mean_allTasksMean"], 0.98)
        self.assertGreater(
            zm["gsnp_expandable_dsr_n09"]["summary"]["mean_allTasksMean"],
            zm["replay_64"]["summary"]["mean_allTasksMean"],
        )

    def test_opt_in_production_modules_and_default_safety(self) -> None:
        src = (ROOT / "anra" / "core" / "hexcore_state.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        class_methods: dict[str, set[str]] = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                class_methods[node.name] = {
                    item.name for item in node.body if isinstance(item, ast.FunctionDef)
                }

        self.assertIn("DecoupledCompetenceRouter", class_methods)
        self.assertTrue(
            {"forward", "decoupled_training_loss", "_normalized_entropy"}.issubset(
                class_methods["DecoupledCompetenceRouter"]
            )
        )
        self.assertIn("GSNPExpandableDSRLayer", class_methods)
        self.assertTrue(
            {
                "hidden_activations",
                "free_input_variance_ratio",
                "check_rank_saturation_and_expand",
                "consolidate_subspace",
                "enforce_nullspace_invariance_",
                "_gaussian_sketch_nll",
            }.issubset(class_methods["GSNPExpandableDSRLayer"])
        )

        # Verify default V2_MODEL.use_hexcore = False remains untouched
        brain_src = (ROOT / "anra_brain.py").read_text(encoding="utf-8")
        self.assertIn("use_hexcore: bool = False", brain_src)


if __name__ == "__main__":
    unittest.main()
