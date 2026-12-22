import unittest

import torch

from research.green.consolidate import ElasticMemory
from research.green.correction_transfer import TransferMemory
from research.green.neural_memory import encoder
from research.green.self_correction import CorrectingMemory


class TestTransfer(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(55)
        self.anchor, self.center = torch.randn(2, 16)
        self.neighbors = self.center + torch.randn(8, 16) * 0.02
        m = CorrectingMemory(ElasticMemory(encoder(), threshold=-1))
        m.bank.observe(self.anchor, lambda s: 0)
        m.check(self.center, lambda s: int(s == 2))
        self.m = TransferMemory.restore(encoder(), m.state_dict(), threshold=-1)
        self.x = self.neighbors[2:]

    def test_checkpoint_and_single_support(self):
        m = self.m
        self.assertEqual(m.transfer(self.x, lambda i, s: 1, 6, fallback=False)[1], {})
        out, trace = m.transfer(self.x, lambda i, s: 1, 6)
        self.assertEqual(len(trace), 6)
        self.assertEqual(out.tolist(), [[0, 0, 1, 0]] * 6)
        self.assertTrue((m.predict(self.x) == 0).all())

    def test_budget_and_no_mutation(self):
        m = self.m
        m.check(self.neighbors[0], lambda s: int(s == 2))
        state = {k: t.clone() for k, t in m.state_dict().items()}
        self.assertTrue(torch.equal(m.transfer(self.x)[0], m.predict(self.x)))
        calls = []

        def ask(i, state):
            calls.append((i, state))
            return 1

        out, trace = m.transfer(self.x, ask, 3, fallback=False)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(trace), 3)
        self.assertTrue(all(s == 2 for _, s in calls))
        self.assertEqual(int(out.sum()), 3)
        self.assertTrue(
            all(torch.equal(m.state_dict()[k], v) for k, v in state.items())
        )
        self.assertLessEqual(m.nbytes(), 14336)

    def test_veto_and_invalid(self):
        out, trace = self.m.transfer(self.x, lambda i, s: 0, 6)
        self.assertEqual(len(trace), 6)
        self.assertTrue((out == 0).all())
        with self.assertRaises(ValueError):
            self.m.transfer(self.x, lambda i, s: 4, 1)
        with self.assertRaises(ValueError):
            self.m.transfer(self.x, budget=-1)

    def test_anchor_exact_and_quarantine(self):
        m = self.m
        m.check(self.neighbors[0], lambda s: 3)
        m.check(self.neighbors[0], lambda s: 0)
        x = torch.stack((self.anchor, self.center, self.neighbors[0]))
        out, trace = m.transfer(x, lambda i, s: 1, 3)
        self.assertEqual(trace, {})
        self.assertEqual(out.tolist(), [[0] * 4, [0, 0, 1, 0], [-1] * 4])

    def test_miss_and_empty(self):
        m = TransferMemory(ElasticMemory(encoder(), threshold=0.99999))
        self.assertEqual(m.transfer(self.x, lambda i, s: 1, 6)[1], {})
        m.check(self.center, lambda s: 1)
        x = torch.randn(4, 16)
        self.assertTrue((m.transfer(x, lambda i, s: 1, 4)[0] == -1).all())
