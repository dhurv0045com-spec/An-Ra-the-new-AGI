import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from research.green.xavier14 import Xavier14
from research.green.xavier14_neural import Neural14, tokenize
from research.green.xavier14_online import Online


class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(915)
        torch.set_num_threads(2)

    def model(self):
        m = Neural14(Xavier14(64)).eval()
        m.encode_symbols()
        return m

    def test_neural_recurrence_and_gradients(self):
        m = self.model()
        scores, n = m.infer(tokenize("ops=add4,sub1,mul2; x0=5"), 0, 32)
        self.assertEqual(n, 3)
        scores.square().mean().backward()
        self.assertTrue(
            all(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in m.parameters()
                if p.requires_grad
            )
        )
        self.assertFalse(any(p.grad is not None for p in m.base.parameters()))
        with torch.no_grad():
            m.transition[-1].weight.zero_()
            m.transition[-1].bias.zero_()
            m.transition[-1].bias[3] = 10
        # A learned readout perturbation must override the mathematical result.
        y = m.choices(["x0=5; ops=add4,sub1,mul2"], [["16", "3"]])[0]
        self.assertGreater(y["3"], y["16"])

    def test_no_interpreter_dependency(self):
        m = self.model()
        with (
            patch("research.green.xavier14.route", side_effect=AssertionError),
            patch.object(m.base, "choices", side_effect=AssertionError),
        ):
            for p, c in [
                ("x0=4; ops=add3", ["2", "7"]),
                ("edges=r->w|w->j; start=r; hops=2", ["w", "j"]),
                ("stream=SET(x,blue);DEL(x); query_key=x", ["blue", "TOMBSTONE"]),
                ("test_x=5; demos=1->Q4;2->Q7;3->Q1", ["Q0", "Q1"]),
            ]:
                self.assertEqual(set(m.choices([p], [c])[0]), set(c))

    def test_unsupported_observations_preserve_prior(self):
        m = self.model()
        for p in (
            "demos=1->A0; test_x=5",
            "demos=1->A1;1->A2;2->A3; test_x=1",
            "unknown",
        ):
            with patch.object(
                m.base, "choices", return_value=[{"ok": 1.0}]
            ) as fallback:
                self.assertEqual(m.choices([p], [["ok"]]), [{"ok": 1.0}])
                fallback.assert_called_once()

    def test_new_task_save_and_isolation(self):
        m = self.model()
        x = torch.linspace(-1, 1, 256)[:, None]
        y = m.online.discover("wave", x, lambda t: (t[:, 0] * 4).sin(), budget=128)
        self.assertEqual(y["status"], "accepted")
        pred = m.online.predict("wave", x)
        self.assertEqual(m.online.discover("wave", x, None)["status"], "protected")
        self.assertEqual(
            m.online.discover("constant", x, lambda t: t[:, 0] * 0)["status"],
            "rejected",
        )
        self.assertIsNone(m.online.predict("constant", x))
        with TemporaryDirectory() as d:
            path = Path(d) / "tmp.pt"
            torch.save(m.export(), path)
            new = Neural14.load(path, "cpu")
            self.assertTrue(torch.equal(pred, new.online.predict("wave", x)))

    def test_evidence_budget(self):
        bank = Online()
        bank.capacity = 0
        self.assertEqual(bank.discover("more", None, None)["status"], "full")
        with self.assertRaises(ValueError):
            Online().discover("duplicates", torch.zeros(128, 3), None, budget=48)
