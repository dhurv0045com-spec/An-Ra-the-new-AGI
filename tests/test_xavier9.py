import tempfile
import unittest
from pathlib import Path

import torch

from research.green.xavier9 import SignedCalibration, Xavier9Core, load_xavier9


class TestXavier9(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_every_sign(self):
        c = SignedCalibration()
        x = c.templates.repeat(64, 1).reshape(64, 16)
        for sign in c.signs:
            z = (x.view(-1, 4) * sign + 0.3).view_as(x)
            c.observe_batch(z)
            torch.testing.assert_close(c.apply(z), x)

    def test_insufficient_and_invalid(self):
        c = SignedCalibration()
        c.observe_batch(torch.zeros(63, 16))
        with self.assertRaises(ValueError):
            c.observe_batch(torch.full((2, 16), float("nan")))
        self.assertEqual(int(c.used), 63)
        c.observe_batch(torch.zeros(1, 16))
        self.assertFalse(c.align_active)
        self.assertEqual(int(c.used), 0)
        c.reset_online()
        self.assertEqual(int(c.seen_count), 0)

    @torch.no_grad()
    def test_causal_chunks_and_resume(self):
        torch.manual_seed(19)
        m = Xavier9Core(scale="tiny").eval()
        p = m.calibrator.templates
        x = -p[torch.randint(4, (161, 4))].flatten(1)
        first = m.decode(x[:64])[0]
        states = m.stream_states(x)
        self.assertTrue(torch.equal(states[:64], first))
        m.calibrator.reset_online()
        prefix = m.stream_states(x[:77])
        self.assertTrue(m.calibrator.align_active)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pt"
            torch.save(m.export_state(), path)
            restored = load_xavier9(path, "cpu", None)
        prompts = ["abc", "def", "1234", "45678"]
        self.assertEqual(m.numeric(prompts), restored["predict_numeric_fn"](prompts))
        self.assertEqual(m.numeric(prompts), [m.numeric([s])[0] for s in prompts])
        tail = [restored["module"].stream_states(b) for b in x[77:].split(13)]
        self.assertTrue(torch.equal(torch.cat([prefix, *tail]), states))

    def test_agent(self):
        from research.green.xavier9_agent import Xavier9

        agent = Xavier9(scale="tiny", device="cpu")
        x = torch.randn(65, 16)
        expected = agent.read(x[:64])
        events = [
            agent.observe_online(v, None if i == 0 else 1) for i, v in enumerate(x[:64])
        ]
        self.assertEqual([e["state"] for e in events], expected.tolist())
        with self.assertRaises(ValueError):
            agent.observe_online(x[-1])
        self.assertEqual(int(agent.core.calibrator.seen_count), 64)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "agent.pt"
            agent.save(path)
            other = Xavier9.load(path, "cpu")
        self.assertIsInstance(other.core, Xavier9Core)
        self.assertEqual(agent.observe_online(x[-1], 0), other.observe_online(x[-1], 0))

    def test_fast_window_resume(self):
        m = Xavier9Core(scale="tiny").eval()
        m.calibrator.set_window(16)
        m.stream_states(torch.randn(21, 16))
        with self.assertRaises(ValueError):
            m.calibrator.set_window(32)
        other = Xavier9Core(scale="tiny").eval()
        other.restore_state(m.export_state())
        self.assertEqual(len(other.calibrator.pending), 16)
        self.assertEqual(int(other.calibrator.used), 5)
        x = torch.randn(60, 16)
        self.assertTrue(torch.equal(m.stream_states(x), other.stream_states(x)))
