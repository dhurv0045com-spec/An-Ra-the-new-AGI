"""Fast comprehensive unit tests for Xavier 8 AGI Cognitive Architecture (< 20s)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge
from research.green.xavier8_agi_lab import (
    agi1_delta_kv_and_tombstone,
    agi2_adaptive_thought_depth_extrapolation,
    agi3_latent_world_imagination_planning,
    agi4_cross_alphabet_skill_transfer,
    agi5_verifiable_rlvr_grpo_self_improvement,
    agi6_sleep_consolidation_and_multimodal_polarity,
)
from research.green.xavier8_core import (
    Xavier8Config,
    Xavier8Core,
    build_xavier8_hooks,
)
from research.green.xavier8_executive import Xavier8


class TestXavier8(unittest.TestCase):
    def test_scaling_profiles_and_effective_depth(self):
        c24 = Xavier8Config.for_scale("24m")
        c100 = Xavier8Config.for_scale("100m")
        m24 = Xavier8Core(c24).param_summary()
        m100 = Xavier8Core(c100).param_summary()
        self.assertGreaterEqual(m24["trainable_params"], 20_000_000)
        self.assertLessEqual(m24["trainable_params"], 32_000_000)
        self.assertGreaterEqual(m100["trainable_params"], 80_000_000)
        self.assertLessEqual(m100["trainable_params"], 125_000_000)
        self.assertGreaterEqual(m24["effective_max_depth_layers"], 28)
        self.assertGreaterEqual(m100["effective_max_depth_layers"], 50)

    def test_agi1_delta_kv_wy_parity_and_exact_tombstone_erasure(self):
        res = agi1_delta_kv_and_tombstone("cpu")
        self.assertTrue(res["passed"], msg=str(res))
        self.assertLess(res["wy_vs_seq_output_max_diff"], 1e-4)
        self.assertLess(res["tombstone_erasure_residual"], 1e-5)

    def test_agi2_adaptive_thought_depth_extrapolation(self):
        agent = Xavier8(scale="tiny", device="cpu")
        res = agi2_adaptive_thought_depth_extrapolation(agent)
        self.assertTrue(res["passed"], msg=str(res))
        self.assertTrue(res["finite_through_k12"])

    def test_agi3_latent_world_imagination_planning(self):
        agent = Xavier8(scale="tiny", device="cpu")
        res = agi3_latent_world_imagination_planning(agent)
        self.assertTrue(res["passed"], msg=str(res))
        self.assertEqual(res["imagination_plan"][:2], [1, 2])

    def test_agi4_cross_alphabet_skill_transfer(self):
        agent = Xavier8(scale="tiny", device="cpu")
        res = agi4_cross_alphabet_skill_transfer(agent)
        self.assertTrue(res["passed"], msg=str(res))
        self.assertTrue(res["exact_full_transfer"])
        self.assertTrue(res["macro_skill_verified"])

    def test_agi5_verifiable_rlvr_grpo_self_improvement(self):
        agent = Xavier8(scale="tiny", device="cpu")
        res = agi5_verifiable_rlvr_grpo_self_improvement(agent)
        self.assertTrue(res["passed"], msg=str(res))
        self.assertGreater(res["reward_gain"], 0.0)

    def test_agi6_sleep_consolidation_and_polarity_recovery(self):
        agent = Xavier8(scale="tiny", device="cpu")
        res = agi6_sleep_consolidation_and_multimodal_polarity(agent)
        self.assertTrue(res["passed"], msg=str(res))
        self.assertGreaterEqual(res["polarity_flip_digit_acc"], 0.95)

    def test_save_load_and_causal_ablation_immutability(self):
        agent = Xavier8(scale="tiny", device="cpu")
        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            y_base = agent.core(x)
            with agent.core.causal_ablation_context(delta_kv_mode="sham", thought_mode="sham"):
                y_sham = agent.core(x)
            y_after = agent.core(x)
        self.assertTrue(torch.equal(y_base, y_after))
        self.assertGreater(float((y_base - y_sham).abs().max().item()), 1e-4)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x8.pt"
            agent.save(p)
            loaded = Xavier8.load(p, device="cpu")
            with torch.no_grad():
                self.assertTrue(torch.equal(y_base, loaded.core(x)))

    def test_gauntlet_v4_choice_scorer_stage0_and_stage1_zero_adapter_error(self):
        agent = Xavier8(scale="tiny", device="cpu")
        hooks = build_xavier8_hooks(agent.core, "cpu")
        adapter = GauntletBridge.build_live_adapter(
            model_id="xavier8_tiny_test",
            architecture_id="Xavier8Core",
            module=hooks["module"],
            io_contract="choice_scorer",
            device="cpu",
            score_choices_fn=hooks["score_choices_fn"],
            forward_logits_fn=hooks["forward_logits_fn"],
            ablate_fn=hooks["ablate_fn"],
            stopping_diag_fn=hooks["stopping_diag_fn"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            g0 = GauntletBridge.run_v4_stage0_preflight(
                adapter,
                fail_fast=True,
                out_dir=Path(tmp) / "s0",
                loss_fn=lambda w: F.cross_entropy(
                    w.reshape(-1, w.shape[-1]),
                    torch.zeros(w.numel() // w.shape[-1], dtype=torch.long),
                ),
            )
            self.assertFalse(g0["has_adapter_error"], msg=str(g0["verdicts"]))
            s1 = GauntletBridge.run_v4_stage1_checkpoint(adapter, out_dir=Path(tmp) / "s1")
            self.assertFalse(s1["has_adapter_error"], msg=str(s1["diagnostics_payload"]))
            # Verify ALL 7 cognitive benchmarks C01-C07 are actually MEASURED (not N/A!)
            self.assertEqual(s1["coverage_summary"]["cognitive_measured"], 7, msg=str(s1["coverage_summary"]))


if __name__ == "__main__":
    unittest.main()
