import tempfile
import unittest
from pathlib import Path

import torch

from research.green.xavier13 import Xavier13, Xavier13Agent


class TestXavier13(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(13001)
        self.net = Xavier13().eval()
        self.agent = Xavier13Agent(self.net)
        self.x = torch.randn(4, 16)

    def test_exact_and_connected(self):
        self.assertEqual(self.net.count(), 20_000_000)
        self.assertEqual(self.net.count(True), 20_000_000)
        y = self.net(self.x)
        self.assertEqual(y.shape, (4, 555))
        y.square().mean().backward()
        for n, p in self.net.named_parameters():
            self.assertIsNotNone(p.grad, n)
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.any(), n)
        self.assertIs(self.agent.core, self.net.core)
        self.assertIs(self.net.reason, self.net.mind.core)
        self.assertIs(self.net.world, self.net.mind.world_model)

    @torch.no_grad()
    def test_packed_paths(self):
        j = self.net.joint(self.x)
        torch.testing.assert_close(j["lab"], self.net.forecast(self.x))
        torch.testing.assert_close(j["state"].flatten(1), self.net.core(self.x))
        prompts = ["apple", "pear", "moon", "tide"]
        self.assertEqual(
            self.net.numeric(prompts), [self.net.numeric([p])[0] for p in prompts]
        )
        with self.assertRaises(ValueError):
            self.net(torch.zeros(1, 15))

    def test_thought_planning_memory(self):
        a = self.agent
        graph = self.net.mind.skill_graph
        graph.register_skill("flip", [1, 0])
        self.assertEqual(graph.compose_skills(["flip", "flip"]).tolist(), [0, 1])
        plan = self.net.world.imagine_and_plan(torch.zeros(1, 256), horizon=2)
        self.assertEqual(len(plan["plan"]), 2)
        self.assertIn("answer", self.net.mind.think_and_act("abc", ["a", "b"]))
        self.assertIn("action", a.decide_voc(self.x[0]))
        self.assertEqual(a.observe_online(self.x[0])["event"], "start")
        self.assertEqual(a.skills.teach("a", 0, 1), "learning")
        self.assertEqual(
            a.archive.learner.step(self.x[0], ask=lambda i: i).rule.tolist(),
            [0, 1, 2, 3],
        )
        a.archive.add_world("demo")
        a.concepts.discover(torch.randn(128, 16))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "agent.pt"
            a.save(path)
            restored = Xavier13Agent.load(path)
        self.assertTrue(torch.equal(restored.read(self.x), a.read(self.x)))
        self.assertIn("demo", restored.archive.worlds)
        self.assertEqual(restored.archive.learner.step(self.x[0]).action, "reuse")
        self.assertEqual(restored.skills.state(), a.skills.state())
        self.assertEqual(restored.tracker.previous, a.tracker.previous)
        self.assertEqual(restored.network.graph_state(), a.network.graph_state())
        self.assertTrue(torch.equal(restored.concepts.centers, a.concepts.centers))

    def test_budgeted_lab(self):
        lab = self.agent.lab
        for width in (4, 8):
            lab.collect(lambda x: x[:, :4], width)
        self.assertEqual(lab.frozen, {4: None})
        self.assertEqual(len(lab.history), 2)
        self.assertIn("control", lab.hypothesis(8))
        probe = self.agent.read(self.x)
        status = lab.improve(steps=2)
        self.assertIn("accepted", status)
        self.assertTrue(torch.equal(probe, self.agent.read(self.x)))
        self.assertEqual(self.net.count(), 20_000_000)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "net.pt"
            torch.save(self.net.export(), path)
            loaded = Xavier13.load(path)
        torch.testing.assert_close(self.net(self.x), loaded(self.x))

    @torch.no_grad()
    def test_future_bytes_cannot_change_prefix(self):
        x = torch.randint(256, (3, 19))
        y = x.clone()
        y[:, 7:] = (y[:, 7:] + 37) % 256
        for threshold in (None, 0.55):

            def run(ids, threshold=threshold):
                return self.net.reason.forward_bytes(
                    ids, n_thought_steps=4, early_exit_threshold=threshold
                )[0][:, :7]

            torch.testing.assert_close(run(x), run(y), atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(run(x), run(x[:, :7]), atol=2e-5, rtol=2e-5)

    def test_continual_bank_and_revision_path(self):
        a = self.agent
        self.assertIsNone(a.param_summary()["continual"])
        key = torch.eye(16)[2]
        a.continual.store_fast_fact(key, key)
        torch.testing.assert_close(a.continual.query_fast_fact(key), key)
        a.continual.discover(torch.randn(192, 16))
        self.assertTrue(all(r["source"] == "query" for r in a.resolve(self.x)))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "agent.pt"
            a.save(path)
            b = Xavier13Agent.load(path)
        torch.testing.assert_close(b.continual.query_fast_fact(key), key)
        self.assertEqual(a.continual.storage_summary(), b.continual.storage_summary())
        b.continual.erase_fast_fact(key)
        self.assertLess(b.continual.query_fast_fact(key).norm().item(), 1e-5)
        self.assertEqual(b.network.count(True), 20_000_000)

    def test_mixed_prompts(self):
        from research.green.xavier13_data import FAMILIES, encode, examples

        dev = examples(13, 140)
        test = examples(13, 140, transfer=True)
        self.assertEqual(len({r[0] for r in dev}), len(FAMILIES))
        self.assertEqual(encode(dev, "cpu")[0].shape, (140, 29))
        self.assertEqual(encode(test, "cpu")[0].shape, (140, 29))
        self.assertNotEqual(dev, test)
