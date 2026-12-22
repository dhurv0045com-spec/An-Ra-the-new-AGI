import tempfile
import unittest
from pathlib import Path

import torch

from research.green.xavier import Xavier


class TestXavier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        torch.manual_seed(100)
        cls.model = Xavier().eval()
        cls.x = torch.randn(6, 16)
        cls.model.learn(cls.x[0], lambda i: i)

    def test_trainable_and_protected(self):
        m = self.model
        self.assertGreaterEqual(
            sum(p.numel() for p in m.parameters() if p.requires_grad), 20_000_000
        )
        self.assertFalse(any(p.requires_grad for p in m.memory.parameters()))
        self.assertEqual(m.decide(self.x).answer[0].tolist(), [0, 1, 2, 3])

    def test_price_and_no_double_charge(self):
        calls = []

        def ask(i, s):
            calls.append((i, s))
            return 2

        self.model.decide(self.x, ask, budget=4, price=1)
        self.assertEqual(calls, [])
        y = self.model.decide(self.x, ask, budget=3)
        self.assertEqual(len(set(calls)), 3)
        self.assertEqual(int((y.evidence >= 0).sum()), 3)
        out, _ = self.model.generalize(self.x[:1], ask, 4)
        self.assertEqual(out.answer.tolist(), [[2] * 4])
        self.assertEqual(self.model.memory.predict(self.x)[0].tolist(), list(range(4)))

    def test_panel_and_quarantine(self):
        m = Xavier().eval()
        m.learn(self.x[0], lambda i: i)
        for _ in range(20):
            m.memory.feedback(0, [0] * 5)
        d, reports, n = m.consult(self.x[:1], lambda i, j, s: s)
        self.assertEqual((reports[0].status, n), ("familiar", 0))
        self.assertEqual(d.answer.tolist(), [[0, 1, 2, 3]])
        d, _, _ = m.consult(self.x[:1], lambda i, j, s: None)
        self.assertTrue((d.answer == -1).all())
        m.learn(self.x[0], lambda i: 3)
        self.assertTrue((m.decide(self.x[:1]).answer == -1).all())

    def test_execution(self):
        rules = torch.tensor([[1, 2, 3, 0], [2, 2, 2, 2], [-1, 1, 2, 3]])
        self.assertEqual(
            Xavier.execute(rules, torch.zeros(1, 1024, dtype=torch.long)).tolist(),
            [[0, 1, 2, 3]],
        )
        self.assertEqual(
            Xavier.execute(rules, torch.tensor([[2, 1]])).tolist(), [[-1, 2, 2, 2]]
        )

    def test_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "test.pt"
            self.model.save(p)
            m = Xavier.load(p)
            self.assertTrue(
                torch.equal(self.model.decide(self.x).logits, m.decide(self.x).logits)
            )
            self.assertLessEqual(m.memory.nbytes(), 14336)

    def test_edits_and_alignment(self):
        rules = torch.tensor([[1, 2, 3, 0], [3, 3, 3, 3]])
        events = [
            ("push", 0),
            ("save", 9),
            ("push", 1),
            ("save", 9),
            ("load", 9),
            ("apply", 0),
            ("drop", 9),
        ]
        self.assertEqual(Xavier.execute_events(rules, events).tolist(), [3] * 4)
        with self.assertRaises(ValueError):
            Xavier.execute_events(rules, events + [("load", 9)])
        shifted = self.x.reshape(-1, 4, 4).roll(1, 2).flatten(1)
        self.assertTrue(torch.equal(Xavier.align(shifted, (1, 2, 3, 0)), self.x))
