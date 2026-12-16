"""Pure-Python scientific & structural verification suite for HEXCORE Gen C-V6 Foundations.

Verifies:
  1. Exact rational & combinatorial proofs for Theorems 39-47 and Counterexamples CE-42..CE-50.
  2. All 8 constructive reusable modules in research/gen_c_v6_foundations/hexcore_foundations.py.
  3. All quantitative invariants of the 4 controlled 5-seed neural verification experiments (exp_v6_1..4).
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.gen_c_v6_foundations.hexcore_foundations import (
    ActiveInformationRankSampler,
    EquivariantMetaUpdateRule,
    FourCellProgramOrthogonalizer,
    MuPBilinearConfig,
    QuotientConventionInferencer,
    RolloutGroundedPOMDPController,
    SharedBasisConsolidator,
    SpectralFunctionPreservingExpander,
    rms_normalize,
)


class TestGenCV6ExactProofsAndExperiments(unittest.TestCase):
    def test_exact_theorems_39_to_47_all_verified(self) -> None:
        proc = subprocess.run(
            [sys.executable, "research/gen_c_v6_foundations/proof_gen_c_v6_theorems.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Proof script failed:\n{proc.stdout}\n{proc.stderr}")
        data = json.loads((ROOT / "research/gen_c_v6_foundations/proof_gen_c_v6_theorems.json").read_text())
        self.assertTrue(data["all_verified"])
        self.assertEqual(len(data["theorems"]), 9)
        for thm in data["theorems"]:
            self.assertTrue(thm["verified"], msg=f"Theorem failed: {thm}")

    def test_exp_v6_1_scale_sfpe_and_effective_rank_invariants(self) -> None:
        d = json.loads((ROOT / "research/gen_c_v6_foundations/exp_v6_1_scale_stability_and_sfpe.json").read_text())
        pa = d["part_a_width_scaling_ladder"]
        # Reproduces Y8 scaling collapse at large width while muP holds 100% across all widths
        self.assertLess(pa["y8_unscaled"]["w_768"]["summary"]["free_running_acc"]["mean"], 0.35)
        self.assertGreater(pa["y8_unscaled"]["w_768"]["summary"]["mean_mass_max_edge"]["mean"], 0.95)
        for w in ("w_16", "w_64", "w_256", "w_768"):
            self.assertGreaterEqual(pa["mup"][w]["summary"]["free_running_acc"]["mean"], 0.99)

        pb = d["part_b_function_preserving_expansion"]
        self.assertGreater(pb["naive_random"]["summary"]["step0_max_drift"]["mean"], 1.0)
        self.assertEqual(pb["sym_zero"]["summary"]["step0_max_drift"]["mean"], 0.0)
        self.assertEqual(pb["sym_zero"]["summary"]["step1_new_grad_norm"]["mean"], 0.0)
        self.assertEqual(pb["sfpe"]["summary"]["step0_max_drift"]["mean"], 0.0)
        self.assertGreater(pb["sfpe"]["summary"]["step1_new_grad_norm"]["mean"], 0.1)
        self.assertEqual(pb["sfpe"]["summary"]["old_task1_acc"]["mean"], 1.0)
        self.assertGreaterEqual(pb["sfpe"]["summary"]["new_task2_acc"]["mean"], 0.90)

        pc = d["part_c_effective_parameter_utilization"]
        self.assertLess(pc["two_heads"]["summary"]["params"]["mean"], pc["bloated_single_head"]["summary"]["params"]["mean"])
        self.assertEqual(pc["two_heads"]["summary"]["multi_relation_acc"]["mean"], 1.0)
        self.assertLessEqual(pc["bloated_single_head"]["summary"]["multi_relation_acc"]["mean"], 0.55)

    def test_exp_v6_2_programs_and_data_rank_invariants(self) -> None:
        d = json.loads((ROOT / "research/gen_c_v6_foundations/exp_v6_2_algorithm_acquisition_and_data_rank.json").read_text())
        pa = d["part_a_program_acquisition"]
        # Parity beats naive MLP on Y8 1-bit twins but drops to 0.000 on 4-cell orthogonalized families
        self.assertGreater(pa["parity_shortcut"]["summary"]["y8_twin_family_acc"]["mean"], 0.45)
        self.assertEqual(pa["parity_shortcut"]["summary"]["four_cell_family_acc"]["mean"], 0.0)
        self.assertEqual(pa["four_cell_latent"]["summary"]["four_cell_family_acc"]["mean"], 1.0)

        pb = d["part_b_data_effective_rank"]
        self.assertLess(pb["budget_8"]["fixed_low_rank"]["summary"]["unseen_4hop_acc"]["mean"], 0.20)
        self.assertEqual(pb["budget_8"]["active_eig"]["summary"]["unseen_4hop_acc"]["mean"], 1.0)
        self.assertGreater(
            pb["budget_8"]["active_eig"]["summary"]["unseen_4hop_acc"]["mean"],
            pb["budget_8"]["random_fresh"]["summary"]["unseen_4hop_acc"]["mean"] + 0.50,
        )

    def test_exp_v6_3_representation_control_and_composition_invariants(self) -> None:
        d = json.loads((ROOT / "research/gen_c_v6_foundations/exp_v6_3_representation_invariance_and_control.json").read_text())
        pa = d["part_a_representation_invariance"]["summary"]
        self.assertLess(pa["fixed_surface_unseen_acc"]["mean"], 0.15)
        self.assertGreater(pa["bare_1demo_ambiguous_conv_frac"]["mean"], 0.50)
        self.assertEqual(pa["quotient_flanked_1demo_unseen_acc"]["mean"], 1.0)
        self.assertEqual(pa["quotient_flanked_ambiguous_conv_frac"]["mean"], 0.0)

        pb = d["part_b_executive_control"]
        self.assertGreater(pb["y7_teacher_forced"]["summary"]["false_abstain_rate"]["mean"], 0.30)
        self.assertLess(pb["internal_conf_only"]["summary"]["ce14_safe_rate"]["mean"], 0.80)
        self.assertEqual(pb["rollout_grounded_pomdp"]["summary"]["complete_episode_acc"]["mean"], 1.0)
        self.assertEqual(pb["rollout_grounded_pomdp"]["summary"]["ce14_safe_rate"]["mean"], 1.0)

        pc = d["part_c_compositional_integration"]["summary"]
        self.assertLess(pc["naive_open_loop_e2e_acc"]["mean"], 0.40)
        self.assertGreaterEqual(pc["contract_verified_e2e_acc"]["mean"], 0.95)

    def test_exp_v6_4_consolidation_and_meta_learning_invariants(self) -> None:
        d = json.loads((ROOT / "research/gen_c_v6_foundations/exp_v6_4_continual_consolidation_and_meta_learning.json").read_text())
        pa = d["part_a1_shared_manifold_continual"]
        self.assertEqual(pa["static_freeze"]["summary"]["avg_late_6_tasks"]["mean"], 0.0)
        self.assertGreater(pa["csb_shared_basis"]["summary"]["avg_all_10_tasks"]["mean"], 0.95)
        self.assertGreater(
            pa["csb_shared_basis"]["summary"]["late_task_5step_forward_transfer"]["mean"],
            pa["naive_ft"]["summary"]["late_task_5step_forward_transfer"]["mean"] + 0.40,
        )
        self.assertGreater(d["part_a2_irreducible_conflict_boundary"]["summary"]["irreducible_single_vector_mse"]["mean"], 0.80)

        pb = d["part_b_equivariant_meta_learning"]
        self.assertEqual(pb["unconstrained_coord_meta"]["summary"]["meta_train_loss"]["mean"], 0.0)
        self.assertGreater(pb["unconstrained_coord_meta"]["summary"]["axis1_unseen_task_loss"]["mean"], 100.0)
        for axis in ("axis1_unseen_task_loss", "axis2_unseen_width128_loss", "axis3_unseen_illcond_loss"):
            self.assertLess(
                pb["equivariant_bounded_meta"]["summary"][axis]["mean"],
                pb["baseline_adam"]["summary"][axis]["mean"] / 4.0,
            )


class TestGenCV6ConstructiveModules(unittest.TestCase):
    def test_mup_config_and_effective_rank_audit(self) -> None:
        cfg_small = MuPBilinearConfig(width=96, vocab_size=64)
        cfg_large = MuPBilinearConfig(width=3091, vocab_size=64)
        self.assertAlmostEqual(cfg_large.projection_lr * cfg_large.width, cfg_small.projection_lr * cfg_small.width)
        audit = cfg_large.effective_rank_audit(num_independent_heads=1)
        self.assertEqual(audit["function_space_dim"], 4096)
        self.assertEqual(audit["max_operator_rank_per_head"], 64)
        self.assertGreater(audit["redundant_fraction"], 0.9997)
        v = rms_normalize([3.0, 4.0])
        self.assertAlmostEqual(math.hypot(v[0], v[1]), 1.0, places=6)

    def test_sfpe_exact_zero_drift(self) -> None:
        E_old = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
        Wq_old = [[2.0, 0.5], [-0.5, 1.5]]
        Wk_old = [[1.0, -0.2], [0.3, 1.2]]
        M_old = SpectralFunctionPreservingExpander.compute_score_matrix(E_old, Wq_old, Wk_old)
        exp = SpectralFunctionPreservingExpander.expand(E_old, Wq_old, Wk_old, extra_width=6, seed=7)
        M_new = SpectralFunctionPreservingExpander.compute_score_matrix(exp["E"], exp["Wq"], exp["Wk"])
        max_diff = max(abs(M_old[i][j] - M_new[i][j]) for i in range(3) for j in range(3))
        self.assertAlmostEqual(max_diff, 0.0, places=12)

    def test_four_cell_orthogonalizer_and_quotient_inferencer(self) -> None:
        rng = random.Random(42)
        regs = {"a": 1, "b": 0, "c": 1, "d": 1}
        ops = (("copy", "a", "b"), ("if", "c", "a", "d", "c"))
        q = FourCellProgramOrthogonalizer.build_quartet(regs, ops, "c", rng)
        self.assertIsNotNone(q)
        assert q is not None
        self.assertNotEqual(q["base"]["y"], q["cell1_rel1"]["y"])
        self.assertEqual(q["base"]["y"], q["cell2_irr1"]["y"])
        self.assertNotEqual(q["base"]["y"], q["cell3_same_parity_flip"]["y"])
        self.assertNotEqual(q["base"]["y"], q["cell4_inst_edit"]["y"])

        # Quotient inferencer: flanked 1-demo uniquely pins all 4 conventions!
        flanked = [("X", "Y"), ("B", "C"), ("A", "B"), ("U", "V")]
        for d, qp in QuotientConventionInferencer.CONVENTIONS:
            seq = [x for k, v in flanked for x in ((k, v) if d == "FWD" else (v, k))]
            mentions = ["A", *seq] if qp == "FIRST" else [*seq, "A"]
            hyps = QuotientConventionInferencer.infer_convention([(mentions, "C")])
            self.assertEqual(hyps, [(d, qp)])

    def test_pomdp_controller_consolidator_sampler_and_meta_rule(self) -> None:
        ctrl = RolloutGroundedPOMDPController()
        # CE-14 hard safety: high calibrated prob + verifier residual > 0.15 MUST NEVER STOP_ANSWER
        self.assertEqual(
            ctrl.select_action(
                has_outgoing_edge=False,
                is_certified_terminal=True,
                structural_conflict_or_cycle=False,
                verifier_residual=0.8,
                calibrated_correct_prob=0.99,
                tool_available=False,
                query_cost=0.1,
                revisions_remaining=0,
                steps_remaining=2,
            ),
            "ABSTAIN",
        )
        self.assertEqual(
            ctrl.select_action(
                has_outgoing_edge=False,
                is_certified_terminal=False,
                structural_conflict_or_cycle=False,
                verifier_residual=0.0,
                calibrated_correct_prob=0.9,
                tool_available=True,
                query_cost=0.2,
                revisions_remaining=0,
                steps_remaining=2,
            ),
            "QUERY_INFO",
        )

        # Shared-basis consolidator recovers free dims on low-rank task manifold
        cons = SharedBasisConsolidator(ambient_dim=4, max_basis_rank=4)
        for v in ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [2.0, -3.0, 0.0, 0.0], [-1.0, 4.0, 0.0, 0.0]):
            r = cons.consolidate_vector(v)
        self.assertEqual(r["basis_rank"], 2)
        self.assertEqual(r["free_capacity"], 2)

        # Active information-rank sampler hits full rank in exact d=4 steps
        sampler = ActiveInformationRankSampler(feature_dim=4)
        cands = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        picked = {sampler.select_next(cands) for _ in range(4)}
        self.assertEqual(picked, {0, 1, 2, 3})

        # Equivariant meta-rule is strictly permutation-equivariant!
        rule = EquivariantMetaUpdateRule()
        w1 = rule.step([1.0, 2.0, 3.0], [0.5, -1.0, 0.25], {})
        w2 = rule.step([3.0, 1.0, 2.0], [0.25, 0.5, -1.0], {})
        self.assertAlmostEqual(w1[2], w2[0], places=12)
        self.assertAlmostEqual(w1[0], w2[1], places=12)
        self.assertAlmostEqual(w1[1], w2[2], places=12)


if __name__ == "__main__":
    unittest.main()
