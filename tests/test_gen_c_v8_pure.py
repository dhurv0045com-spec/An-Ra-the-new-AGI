#!/usr/bin/env python3
"""Pure-Python unit tests for HEXCORE Gen C-V8 (Decision Identifiability, VoC & Bellman DP)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest

from research.gen_c_v8_decision_voc.gauntlet_hexcore_v8_pack import (
    run_hx14_policy_observability,
    run_hx15_crn_and_single_class_bce,
    run_hx16_factored_voc_and_bellman,
)
from research.gen_c_v8_decision_voc.hexcore_voc_controller import (
    BellmanMultiSensorVoCPlanner,
    BinarySensor,
    DoubleBankCRNAdvantageEstimator,
    FactoredVoCActionHead,
    PublicPolicyObservation,
    StrictPublicMetacognitivePolicy,
    VariableStakeUnitIdentifier,
    causal_units_swap_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V8_DIR = REPO_ROOT / "research" / "gen_c_v8_decision_voc"


class TestGenCV8Pure(unittest.TestCase):
    def test_exact_proofs_json_all_verified(self) -> None:
        data = json.loads((V8_DIR / "proof_gen_c_v8_theorems.json").read_text(encoding="utf-8"))
        self.assertTrue(data["all_verified"])
        self.assertEqual(data["count"], 4)
        self.assertEqual(data["results"][0]["minimax_regret_floor"], "3/25")
        self.assertEqual(data["results"][1]["ce55_single_bank_max_optimism_bias"], "1/4")
        self.assertEqual(data["results"][1]["double_bank_crossfit_bias"], "0")
        self.assertEqual(data["results"][2]["v_bellman_conditional_s1_then_s2"], "1527/2500")
        self.assertEqual(data["results"][3]["ce57_fixed_prize_unique_rules"], 90)
        self.assertEqual(data["results"][3]["variable_stake_unique_rules"], 201)
        self.assertEqual(data["results"][3]["variable_stake_max_offers"], 8)

    def test_def23_repaired_in_exp_v5_4_source(self) -> None:
        src = (
            REPO_ROOT
            / "research"
            / "gen_c_v5_neural_bridge"
            / "exp_v5_4_curator_and_metacognition.mjs"
        ).read_text(encoding="utf-8")
        self.assertIn("decidePublicOnly", src)
        self.assertNotIn("regime === 3 && qUsed", src)
        # Ensure `decidePublicOnly` body never touches `regime`
        start = src.index("const decidePublicOnly")
        end = src.index("let step = 1", start)
        self.assertNotIn("regime", src[start:end])

    def test_d20_strict_public_policy_and_factored_head(self) -> None:
        pol = StrictPublicMetacognitivePolicy()
        obs = PublicPolicyObservation(
            structural_residual=0.0,
            top1_prob=0.55,
            margin=0.10,
            challenger_disagreement=0.80,
            queries_used=0,
            revisions_used=0,
            step=1,
            query_available=True,
        )
        self.assertEqual(pol.decide(obs), "QUERY_EVIDENCE")
        with self.assertRaises(TypeError):
            pol.decide({"regime": 3})  # type: ignore[arg-type]

        head = FactoredVoCActionHead(in_dim=3, seed=41)
        # Verify exact single-crossing monotonicity for ANY random weights
        h = [1.0, 0.1, 0.2]
        acts = [head.predict_action(h, c) for c in [0.04, 0.25, 0.50, 0.75, 1.04, 2.00]]
        seen_non_q = False
        for a in acts:
            if a != "QUERY":
                seen_non_q = True
            else:
                self.assertFalse(seen_non_q, f"Monotonicity violated: {acts}")

        # Verify causal swap helper works cleanly on an exact calibrated head
        head.w = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
        head.b = [0.0, 0.0, 0.0, 0.0]
        swap = causal_units_swap_audit(lambda _c, u_c: head.predict_action([1.0, 0.1, 0.2], u_c), c_cheap=0.04, c_exp=1.04)
        self.assertTrue(swap["causal_flip_verified"])

    def test_d21_double_bank_crn_bellman_and_unit_identifier(self) -> None:
        est = DoubleBankCRNAdvantageEstimator()
        self.assertFalse(est.validate_two_class_batch([1] * 32)["passed"])
        self.assertTrue(est.validate_two_class_batch([1, 0, 1, 0, None])["passed"])

        planner = BellmanMultiSensorVoCPlanner(
            [BinarySensor("S1", 0.80, 0.04), BinarySensor("S2", 0.95, 0.33)],
            reward=1.0,
            abstain=0.0,
        )
        myopic_act, myopic_val = planner.myopic_oneshot_action(0.60, 0.37)
        bell_act, bell_val = planner.solve(0.60, 0.37, max_depth=2)
        self.assertEqual(myopic_act, "QUERY_S2")
        self.assertEqual(bell_act, "QUERY_S1")
        self.assertAlmostEqual(myopic_val, 0.57, places=6)
        self.assertAlmostEqual(bell_val, 0.6108, places=6)

        # VariableStakeUnitIdentifier exact identification in <= 8 offers + reversal reset
        ident = VariableStakeUnitIdentifier(200, abstain=10)
        true_u = 147
        for _ in range(8):
            R, w, f = ident.next_active_offer()
            ident.observe(reward_R=R, weight_w=w, fixed_f=f, bought=(true_u * w + f < R - 10))
        self.assertEqual(ident.lo, true_u)
        self.assertEqual(ident.hi, true_u)
        # Trigger convention reversal to u=23
        reversed_flag = ident.observe(reward_R=50, weight_w=1, fixed_f=0, bought=True)
        self.assertTrue(reversed_flag)
        self.assertEqual(ident.reversals_detected, 1)

    def test_hexcore_state_ast_and_default_flag(self) -> None:
        hc_src = (REPO_ROOT / "anra" / "core" / "hexcore_state.py").read_text(encoding="utf-8")
        tree = ast.parse(hc_src)
        cls_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        self.assertIn("FactoredVoCActionHead", cls_names)
        self.assertIn("ExecutedMetacognitiveController", cls_names)

        brain_src = (REPO_ROOT / "anra_brain.py").read_text(encoding="utf-8")
        self.assertIn("use_hexcore: bool = False", brain_src)

    def test_gauntlet_v8_pack_all_pass(self) -> None:
        for fn in (
            run_hx14_policy_observability,
            run_hx15_crn_and_single_class_bce,
            run_hx16_factored_voc_and_bellman,
        ):
            res = fn()
            self.assertTrue(res["falsifier_caught"], f"{res['id']} falsifier failed")
            self.assertTrue(res["verifier_passed"], f"{res['id']} verifier failed")
            self.assertTrue(res["passed"], f"{res['id']} failed")

    def test_exp_v8_1_2_3_empirical_separations(self) -> None:
        e1 = json.loads((V8_DIR / "exp_v8_1_factored_voc_and_causal_localization.json").read_text(encoding="utf-8"))
        self.assertEqual(e1["methods"]["cents_only_blind"]["novel_stakes"]["pair_joint_acc"], 0.0)
        self.assertGreaterEqual(e1["methods"]["factored_value_supervised"]["novel_stakes"]["pair_joint_acc"], 0.98)
        self.assertLess(
            e1["methods"]["factored_value_supervised"]["novel_stakes"]["realized_regret_cents"],
            e1["methods"]["factored_ce_only"]["novel_stakes"]["realized_regret_cents"] * 0.25,
        )
        self.assertEqual(e1["methods"]["factored_value_supervised"]["novel_stakes"]["causal_units_flip_rate"], 1.0)

        e2 = json.loads((V8_DIR / "exp_v8_2_double_bank_crn_and_two_sensor_bellman.json").read_text(encoding="utf-8"))
        self.assertEqual(e2["part_a_crn_advantage"]["legacy_single_class_bce"]["two_class_balance_gate_pass_rate"], 0.0)
        self.assertGreater(e2["part_a_crn_advantage"]["crn_single_bank_max"]["null_optimism_bias"], 0.20)
        self.assertLess(abs(e2["part_a_crn_advantage"]["double_bank_crn_d21"]["null_optimism_bias"]), 0.05)
        self.assertEqual(e2["part_b_two_sensor_bellman"]["myopic_linear_fee_head"]["reversal_first_action_acc"], 0.0)
        self.assertEqual(e2["part_b_two_sensor_bellman"]["neural_recurrent_bellman_voc"]["reversal_first_action_acc"], 1.0)

        e3 = json.loads((V8_DIR / "exp_v8_3_variable_stake_unit_transfer_and_controls.json").read_text(encoding="utf-8"))
        self.assertLessEqual(e3["identifiability_curves"]["fixed_prize_active"]["offers_8"]["unique_rules"], 90.0)
        self.assertEqual(e3["identifiability_curves"]["variable_stake_active_bisection"]["offers_8"]["unique_rules"], 201.0)
        self.assertGreater(
            e3["neural_transfer_bridge"]["neural_invariant_variable_stake"]["unseen_transfer_acc"],
            0.90,
        )
        self.assertGreater(
            e3["neural_transfer_bridge"]["neural_invariant_distractor_shift"]["unseen_transfer_acc"],
            e3["neural_transfer_bridge"]["neural_unreg_distractor_shift"]["unseen_transfer_acc"] + 0.12,
        )
        self.assertGreater(
            e3["neural_transfer_bridge"]["neural_invariant_conv_reversal"]["unseen_transfer_acc"],
            0.90,
        )


if __name__ == "__main__":
    unittest.main()
