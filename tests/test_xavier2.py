import tempfile
import unittest
from pathlib import Path

import torch

from research.green.xavier2 import Xavier2


class TestXavier2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)

    def setUp(self):
        torch.manual_seed(123)
        self.model = Xavier2().eval()
        self.x = torch.randn(6, 16)

    def test_auto_correct_and_quarantine(self):
        m = self.model
        m.step(self.x[0], ask=lambda s: 0)
        calls = []

        def changed(s):
            calls.append(s)
            return 1

        self.assertEqual(m.step(self.x[0], ask=changed).clean_calls, 0)
        similar = self.x[0] + 0.001
        self.assertEqual(m.step(similar, ask=lambda s: 0).clean_calls, 1)
        outcome = m.step(similar, ask=changed)
        self.assertEqual(outcome.action, "corrected")
        self.assertEqual(sorted(calls), list(range(4)))
        self.assertEqual(m.step(self.x[0]).rule.tolist(), [0] * 4)
        m.step(similar, ask=lambda s: 2, audit=True)
        self.assertEqual(m.step(similar).action, "abstain")

    def test_overflow_and_checkpoint(self):
        m = self.model
        m.memory.bank.threshold = 0.99999
        x = torch.randn(256, 16)
        labels = (torch.arange(256)[:, None] >> torch.tensor([6, 4, 2, 0])) & 3
        for v, target in zip(x, labels, strict=True):
            m.memory.check(v, target.tolist().__getitem__)
        self.assertEqual(int(m.memory.bank.cursor[0]), 205)
        self.assertEqual(len(m.memory.known_codes()), 256)
        self.assertTrue(torch.equal(m.memory.predict(x), labels))
        self.assertLessEqual(m.memory.nbytes(), m.memory.MAX_BYTES)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pt"
            m.save(path)
            loaded = Xavier2.load(path)
            self.assertTrue(torch.equal(loaded.memory.predict(x), labels))

    def test_guarded_transfer(self):
        m = self.model
        m.memory.bank.threshold = -1
        m.learn(self.x[0], lambda s: 0)
        m.learn(self.x[1], lambda s: 1)
        v = self.x[1] + 0.002
        self.assertEqual(m.step(v, ask=lambda s: 1, budget=1).action, "transfer")
        self.assertEqual(m.step(v, ask=lambda s: 0, budget=1).action, "reject")
        self.assertEqual(m.step(self.x[0]).rule.tolist(), [0] * 4)

    def test_panel_and_plan(self):
        m = self.model
        m.learn(self.x[0], lambda s: s)
        for _ in range(24):
            m.memory.feedback(0, [0, 0, 0, 0, 1])
        result = m.step(self.x[1], panel=lambda row, j, s: s)
        self.assertEqual(result.novelty, "familiar")
        self.assertEqual(result.rule.tolist(), list(range(4)))
        self.assertTrue(result.panel_calls > 0)
        self.assertEqual(m.step(self.x[1], panel=lambda *args: None).action, "abstain")
        rules = torch.tensor([[1, 2, 3, 0], [2, 2, 2, 2]])
        plan = m.plan(rules, 0, 3)
        self.assertEqual(len(plan), 2)
        self.assertEqual(int(m.execute(rules, torch.tensor([plan]))[0, 0]), 3)
        self.assertIsNone(m.plan(torch.full((1, 4), -1), 0, 3))

    def test_revision(self):
        old = torch.zeros(3, 4, dtype=torch.long)
        proposed = torch.ones_like(old)
        guarded, q = self.model.guard_revision(old, proposed, lambda i, s: i, 2)
        self.assertEqual(q, 2)
        self.assertEqual(guarded.tolist(), [[0] * 4, [1] * 4, [0] * 4])
