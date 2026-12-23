import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from research.green.xavier9 import Xavier9Core
from research.green.xavier11 import Laboratory, Xavier11, controls


class TestXavier11(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.n)

    def setUp(self):
        torch.manual_seed(400)
        self.lab = Laboratory(Xavier9Core(scale="tiny"))

    def test_only_selected_pairs(self):
        calls = []

        def measure(x):
            calls.append(x)
            return x[:, :4]

        self.lab.collect(measure, 4)
        self.assertEqual(len(calls), 65)
        x, y, a, b = self.lab.history[0]
        torch.testing.assert_close(x[::2], -x[1::2])
        self.assertEqual(int(x[:, 4:].count_nonzero()), 0)
        self.assertEqual(a.shape, (48, 16))
        self.assertEqual(len(torch.unique(torch.cat([x, a]), dim=0)), 176)
        self.assertTrue(torch.equal(y, x[:, :4]))
        self.assertTrue(torch.equal(b, a[:, :4]))

    def test_adaptive_design(self):
        x = torch.eye(16)[:10]
        y = torch.zeros(10, 4)
        self.lab.history = [(x, y, x, y)]
        self.assertEqual(self.lab.design(x).argmax().item(), 0)
        y[9] = 1
        self.assertEqual(self.lab.design(x).argmax().item(), 9)
        self.assertEqual(self.lab.design(x, "random").argmax().item(), 0)

    def test_failed_collection_is_atomic(self):
        saved = self.lab.rng.get_state()

        def broken(x):
            if len(x) > 2:
                return torch.full((len(x), 4), float("nan"))
            return x[:, :4]

        with self.assertRaises(ValueError):
            self.lab.collect(broken, 8)
        self.assertTrue(torch.equal(saved, self.lab.rng.get_state()))
        self.assertFalse(self.lab.history)
        self.lab.LIMIT = 0
        with self.assertRaises(ValueError):
            self.lab.collect(broken, 8)

    def test_veto_rolls_back_every_tensor(self):
        self.lab.collect(lambda x: x[:, :4], 4)
        original = {k: v.clone() for k, v in self.lab.model.state_dict().items()}
        with patch.object(self.lab, "losses", side_effect=([1.0, 2.0], [1.01, 0.1])):
            result = self.lab.improve(steps=2)
        self.assertEqual(result["step"], 0)
        for k, v in self.lab.model.state_dict().items():
            self.assertTrue(torch.equal(v, original[k]))
        self.assertFalse(Laboratory.safe([1.0, 1.0], [0.1, 1.0]))
        self.assertFalse(Laboratory.safe([1.0, 1.0], [0.1, float("nan")]))

    def test_resume(self):
        agent = Xavier11(scale="tiny", device="cpu")
        agent.lab.collect(lambda x: x[:, :4], 4)
        agent.lab.improve(steps=4)
        agent.skills.teach("saved", 5, 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "agent.pt"
            agent.save(path)
            loaded = Xavier11.load(path, "cpu")
        self.assertEqual(agent.skills.state(), loaded.skills.state())
        probe = controls(12, 4, torch.Generator().manual_seed(12))
        torch.testing.assert_close(agent.lab.model(probe), loaded.lab.model(probe))
        for a in (agent, loaded):
            a.lab.collect(lambda x: x[:, :4], 8)
        for a, b in zip(agent.lab.history[-1], loaded.lab.history[-1], strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_domain_memory(self):
        obs = lambda x: x[:, :4]
        self.lab.collect(obs, 4)
        x = controls(24, 4, torch.Generator().manual_seed(500))
        before = self.lab.predict(x)
        self.lab.collect(obs, 8)
        with torch.no_grad():
            self.lab.model.readout.bias.add_(4)
        self.assertTrue(torch.equal(before, self.lab.predict(x)))
        mixed = x.clone()
        mixed[1::2, 5] = 0.25
        torch.testing.assert_close(self.lab.predict(mixed)[::2], before[::2])
        with self.assertRaises(ValueError):
            self.lab.collect(obs, 4)
        restored = Laboratory(Xavier9Core(scale="tiny"))
        restored.restore(self.lab.state())
        torch.testing.assert_close(self.lab.predict(mixed), restored.predict(mixed))

    def test_corrupt_readings(self):
        self.lab.collect(lambda x: x[:, :4], 4)
        data = self.lab.state()
        data["history"][0][0][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.lab.restore(data)

    def test_forecast_selection_and_old_domain(self):
        lab = self.lab

        def read(x):
            return x[:, :4].square()

        lab.collect(read, 4)
        x = controls(24, 4, torch.Generator().manual_seed(999))
        p, report = lab.forecast(x)
        self.assertEqual(report[0]["choice"], "quadratic")
        lab.collect(read, 8)
        again, _ = lab.forecast(x)
        torch.testing.assert_close(p, again)
        with self.assertRaises(ValueError):
            lab.forecast(torch.ones(4, 16))

    def test_exact_energy_matching(self):
        other = Laboratory(Xavier9Core(scale="tiny"))

        def obs(x):
            return x[:, :4]

        self.lab.collect(obs, 12, "matched_interaction")
        other.collect(obs, 12, "random")
        designed = self.lab.history[0][0]
        random = other.history[0][0]
        torch.testing.assert_close(
            designed.abs().sort(1).values, random.abs().sort(1).values
        )
        self.assertFalse(torch.equal(designed, random))
        torch.testing.assert_close(self.lab.history[0][2], other.history[0][2])
