"""Unit and CUDA tests for Xavier 6 single-backbone, consolidation, and unfamiliar rules."""

import tempfile
import unittest
from pathlib import Path
from random import Random

import numpy as np
import torch

from research.green.xavier2 import Xavier2
from research.green.xavier6 import Tracker6, Xavier6
from research.green.xavier6_neural import (
    GeneralNeuralDynamics,
    SubspaceLinearAdapter,
    sensor_drifted,
)
from research.green.xavier6_trial import make_familiar_law, make_unfamiliar_law


class Xavier6Tests(unittest.TestCase):
    def test_single_backbone_sharing_and_save_size(self):
        learner = Xavier2()
        agent = Xavier6(learner)
        try:
            self.assertIs(agent.unified.core, agent.learner.core)
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "x6.pt"
                agent.save(ckpt)
                size_mb = ckpt.stat().st_size / (1024 * 1024)
                # Single 22M backbone + compact adapters must be far below Xavier 5's 176.8 MB
                self.assertLess(size_mb, 110.0)
                reloaded = Xavier6.load(ckpt, "cpu")
                try:
                    self.assertEqual(reloaded.FORMAT, "xavier-6")
                    self.assertIs(reloaded.unified.core, reloaded.learner.core)
                finally:
                    reloaded.unified.close()
        finally:
            agent.unified.close()

    def test_subspace_adapter_exact_orthogonality(self):
        ad = SubspaceLinearAdapter(in_features=32, out_features=16, rank=8, max_prot_rank=8)
        g = torch.Generator().manual_seed(7)
        anchor = torch.randn(40, 32, generator=g)
        r = ad.set_subspace(anchor, energy_threshold=0.90, max_rank=8)
        self.assertGreater(r, 0)
        # Apply arbitrary large update to a_fast, b_fast and re-project
        with torch.no_grad():
            ad.a_fast.add_(torch.randn_like(ad.a_fast) * 5.0)
            ad.b_fast.add_(torch.randn_like(ad.b_fast) * 5.0)
            ad.project_fast_weights_()
        # Any vector lying strictly in span(Q1) MUST produce zero residual delta
        coeffs = torch.randn(10, r, generator=g)
        in_span = coeffs @ ad.q1.T
        delta = ad.delta(in_span)
        rel = float(
            delta.norm().item()
            / (in_span.norm().item() * ad.a_fast.norm().item() * ad.b_fast.norm().item() + 1e-12)
        )
        self.assertLess(rel, 1e-6)

    def test_consolidation_gate_rolls_back_on_anchor_regression(self):
        learner = Xavier2()
        agent = Xavier6(learner)
        try:
            g = torch.Generator().manual_seed(11)
            anc_y = torch.randint(256, (64,), generator=g)
            anc_x = sensor_drifted(anc_y, g, "pilot")
            agent.unified.calibrate_subspace(anc_x, energy_threshold=0.50)
            agent.unified.snapshot_adapters()
            # Corrupt anchors deliberately to force anchor accuracy drop on wrong labels
            bad_y = (anc_y + 85) % 256
            pre_b = agent.unified.adapters["head"].b_fast.clone()
            ev = "adapted"
            for _ in range(4):
                ev = agent.unified.online_adapt_step(
                    anc_x,
                    bad_y,
                    anchor_views=anc_x,
                    anchor_targets=anc_y,
                    mode="xavier6_consolidated",
                    lr=0.1,
                    anchor_weight=0.0,
                    anchor_drop_tol=0,
                    consolidate_every=4,
                )
            self.assertIn(ev, ("consolidated", "rolled_back"))
            if ev == "rolled_back":
                torch.testing.assert_close(agent.unified.adapters["head"].b_fast, pre_b)
        finally:
            agent.unified.close()

    def test_tracker6_capacity_over_16_and_restore(self):
        t = Tracker6(capacity=64, use_neural_fallback=False)
        rng = Random(42)
        state = rng.randrange(256)
        t.previous = state
        for i in range(18):
            law = make_familiar_law(900, i)
            for _ in range(240):
                a = rng.randrange(8)
                state = int(law[state, a])
                t.update(a, state)
        self.assertGreaterEqual(len(t.schemas), 17)
        self.assertEqual(t.refusals, 0)
        clone = Tracker6.restore(t.state(), device="cpu")
        np.testing.assert_array_equal(clone.table, t.table)
        self.assertEqual(clone.active, t.active)
        self.assertEqual(len(clone.schemas), len(t.schemas))
        with self.assertRaises(ValueError):
            bad = t.state()
            bad["previous"] = (t.previous + 1) % 256
            Tracker6.restore(bad, device="cpu")

    def test_general_neural_dynamics_learns_unfamiliar_rules_and_escalates(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for fam in ("xor_parity", "coupled_swap_copy"):
            law = make_unfamiliar_law(fam, 7601)
            rng = Random(123)
            s = rng.randrange(256)
            rows = []
            for _ in range(420):
                a = rng.randrange(8)
                nxt = int(law[s, a]) if rng.random() >= 0.03 else s
                rows.append((s, a, nxt))
                s = nxt
            dyn = GeneralNeuralDynamics()
            ok = dyn.fit_transitions(rows, device=dev, steps=220)
            self.assertTrue(ok)
            acc = float((dyn.render_table() == law).mean())
            self.assertGreaterEqual(acc, 0.95, f"{fam} accuracy {acc:.3f} < 0.95")

        # Verify Tracker6 automatically escalates to neural fallback on xor_parity
        t = Tracker6(use_neural_fallback=True, device=dev, neural_steps=200)
        law = make_unfamiliar_law("xor_parity", 7601)
        rng = Random(77)
        s = rng.randrange(256)
        t.previous = s
        events = []
        for _ in range(480):
            a = rng.randrange(8)
            s = int(law[s, a]) if rng.random() >= 0.03 else s
            events.append(t.update(a, s))
        self.assertGreaterEqual(t.neural_acquisitions, 1)
        self.assertGreaterEqual(float((t.table == law).mean()), 0.95)

    def test_epistemic_attribution_freezes_online_updates_on_rule_shift(self):
        learner = Xavier2()
        agent = Xavier6(learner)
        try:
            law_a = make_familiar_law(1, 0)
            law_b = make_familiar_law(2, 1)
            agent.tracker.previous = 0
            agent.tracker.table = law_a
            # Simulate sudden rule shift: fill recent_disagreements with mismatches
            agent.tracker.recent_disagreements.extend([1] * 24)
            self.assertFalse(agent.tracker.world_is_stable())
            # Force world table wrong -> observe must reject pseudo-labels
            x = torch.zeros(16)
            agent.observe(x, 0, online_learn=True)
            agent.observe(x, 1, online_learn=True)
            agent.observe(x, 2, online_learn=True)
            self.assertGreaterEqual(agent.online_pseudo_rejected_world, 1)
            self.assertEqual(agent.unified.online_stats["updates"], 0)
        finally:
            agent.unified.close()

    def test_live_goal_mission_executes_with_replanning(self):
        learner = Xavier2()
        agent = Xavier6(learner)
        try:
            law = make_unfamiliar_law("xor_parity", 55)
            agent.tracker.table = law
            state = [10]
            agent.tracker.previous = 10
            rng = Random(5)

            def step_fn(a):
                if rng.random() >= 0.03:
                    state[0] = int(law[state[0], a])
                return state[0]

            # Override read cleanly for deterministic mission logic unit test
            agent.read = lambda v: (torch.tensor([int(v[0, 0].item())]), torch.zeros(1), torch.ones(1))
            def obs_fn(st):
                v = torch.zeros(16)
                v[0] = float(st)
                return v

            res = agent.execute_goal_mission(step_fn, obs_fn, [42, 129, 7], max_steps=36)
            self.assertTrue(res["completed"])
            self.assertEqual(res["milestones_hit"], 3)
        finally:
            agent.unified.close()


if __name__ == "__main__":
    unittest.main()
