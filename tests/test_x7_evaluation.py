import unittest

from experiments.x7.tasks import (
    X7_22_FAMILIES,
    analyze_x7_failures,
    build_x7_learning_curriculum,
    build_x7_paired_panel,
    build_x7_trajectory,
    training_batch,
)
from experiments.x7.evaluation import evaluate_panel
from torch import nn


class X7TaskEvaluationContracts(unittest.TestCase):
    def test_complete_historical_family_universe_and_determinism(self):
        self.assertEqual(len(X7_22_FAMILIES), 22)
        a = training_batch(11, 3, "broad_fresh", 8)
        b = training_batch(11, 3, "broad_fresh", 8)
        self.assertEqual(
            [(x["case_id"], x["prompt"], x["private_gold"]["typed_target"]) for x in a],
            [(x["case_id"], x["prompt"], x["private_gold"]["typed_target"]) for x in b],
        )
        self.assertTrue(all(x["private_gold"]["typed_target"] for x in a))
        self.assertTrue(all("episode_id" in x and "allowed_operations" in x for x in a))
        self.assertTrue(all("action_utility" not in x["private_gold"] for x in a))
        for left, right in zip(a[::2], a[1::2]):
            self.assertEqual(left["pair_group_id"], right["pair_group_id"])
            self.assertEqual(left["pair_relation"], "base")
            self.assertIn(
                right["pair_relation"],
                {
                    "equiv_surface",
                    "decisive_flip",
                    "distractor_invar",
                    "correction_preserve",
                    "tool_toggle",
                },
            )

    def test_panel_pairing_renderers_and_split_eligibility(self):
        pairs = build_x7_paired_panel("dev", seed=5, per_family=2, families=("X01",))
        self.assertEqual(len(pairs), 2)
        for a, b in pairs:
            self.assertEqual(a["pair_group_id"], b["pair_group_id"])
            self.assertNotEqual(
                a["private_gold"]["typed_target"], b["private_gold"]["typed_target"]
            )
        with self.assertRaises(ValueError):
            build_x7_paired_panel(
                "confirm", per_family=1, renderers=(0, 1), families=("X01",)
            )
        confirmation = build_x7_paired_panel(
            "confirm", per_family=1, renderers=(2, 3), families=("X01",)
        )
        self.assertEqual(len(confirmation), 1)

    def test_curriculum_and_trajectory_are_scored_independently(self):
        c = build_x7_learning_curriculum(count_per_stage=5, seed=9)
        self.assertIn("primitive_to_composition", c)
        self.assertIn("ordinary_interleaving", c)
        self.assertIn("adaptive_diagnosed_weakness", c)
        self.assertTrue(all(len(v) == 5 for v in c.values()))
        t = build_x7_trajectory(12)
        self.assertNotIn("answer", t["public"])
        self.assertIn("answer", t["environment"])
        self.assertEqual(t["environment"]["support"], "supported")

    def test_failure_stratification_has_denominators(self):
        r = analyze_x7_failures(
            [
                {"correct": True, "family": "X01", "support": "supported"},
                {
                    "correct": False,
                    "family": "X01",
                    "support": "unknown",
                    "diagnostic": "evidence",
                },
            ]
        )
        self.assertEqual(r["n"], 2)
        self.assertEqual(r["by_support"]["unknown"]["n"], 1)
        self.assertEqual(r["by_observed_diagnostic"]["evidence"]["correct"], 0)

    def test_panel_returns_public_prompts_and_independent_rescore_fields(self):
        class ConstantModel(nn.Module):
            def generate_bytes_batch(self, prompts, **kwargs):
                return [
                    {
                        "text": "ANSWER:A",
                        "valid_utf8": True,
                        "seq_log_prob": -1.0,
                        "mean_token_prob": 0.5,
                    }
                    for _ in prompts
                ]

        result = evaluate_panel(ConstantModel(), per_family=1, families=("X01",))
        self.assertEqual(result["four_view_joint"]["n"], 1)
        row = result["records"][0]
        self.assertEqual(len(row["outcomes"]), 4)
        self.assertTrue(all(o["prompt"] for o in row["outcomes"]))
        self.assertTrue(
            all("expected" in o and "accepted_operations" in o for o in row["outcomes"])
        )
        self.assertIn("within_world_renderer_consistency", row)
        heldout = evaluate_panel(
            ConstantModel(), split="confirm", per_family=1, families=("X01",)
        )
        heldout_prompts = [o["prompt"] for o in heldout["records"][0]["outcomes"]]
        self.assertEqual(len(set(heldout_prompts)), 4)


if __name__ == "__main__":
    unittest.main()
