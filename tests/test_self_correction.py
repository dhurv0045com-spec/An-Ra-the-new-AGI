import unittest

import torch

from research.green.consolidate import ElasticMemory
from research.green.neural_memory import encoder
from research.green.self_correction import CorrectingMemory


class TestCorrection(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(21)
        self.x = torch.randn(170, 16)
        self.m = CorrectingMemory(ElasticMemory(encoder(), threshold=-1))
        self.m.bank.observe(self.x[0], lambda i: 0)

    def test_repair_and_restore(self):
        old = self.m.predict(self.x)
        _result, status, q = self.m.check(self.x[1], lambda i: i)
        self.assertEqual((status, q), ("corrected", 4))
        old[1] = torch.arange(4)
        restored = CorrectingMemory.restore(
            encoder(), self.m.state_dict(), threshold=-1
        )
        self.assertTrue(torch.equal(restored.predict(self.x), old))
        self.assertEqual(restored.check(self.x[1], lambda i: i)[1], "verified")
        self.assertEqual(len(restored.views), 1)

    def test_partial_and_invalid(self):
        before = {k: v.clone() for k, v in self.m.state_dict().items()}
        self.assertEqual(
            self.m.check(self.x[1], lambda i: 1, 1), (None, "contradiction", 1)
        )
        self.assertEqual(
            self.m.check(self.x[1], lambda i: 0, 3), (None, "uncertain", 3)
        )
        with self.assertRaises(ValueError):
            self.m.check(self.x[1], lambda i: 4)
        self.assertTrue(
            all(torch.equal(t, self.m.state_dict()[k]) for k, t in before.items())
        )

    def test_identical_view_two_rules(self):
        x = self.x[0]
        self.assertEqual(self.m.check(x, lambda i: 0)[1], "verified")
        self.assertEqual(self.m.check(x, lambda i: 2)[1], "ambiguous")
        self.assertEqual(self.m.predict(x[None]).tolist(), [[-1] * 4])
        for value in (0, 2):
            self.assertEqual(
                self.m.check(x, lambda i, value=value: value)[0].tolist(), [value] * 4
            )
        self.assertTrue((self.m.bank.predict(self.x) == 0).all())

    def test_noise_is_temporary(self):
        replies = iter([3] + [2] * 40)
        rule, status, q = self.m.check(self.x[1], lambda i: next(replies), 40, 0.1)
        self.assertEqual((rule.tolist(), status), ([2] * 4, "provisional"))
        self.assertGreater(q, 4)
        self.assertEqual(len(self.m.views), 0)

    def test_full(self):
        for x in self.x:
            result, status, _q = self.m.check(x, lambda i: 1)
            self.assertLessEqual(self.m.nbytes(), 14336)
            self.assertEqual(result.tolist(), [1] * 4)
        self.assertEqual(status, "temporary")
        self.assertEqual(len(self.m.views), 158)
        self.assertTrue((self.m.predict(self.x[:158]) == 1).all())
        self.assertTrue((self.m.predict(self.x[158:]) == 0).all())

    def test_miss_and_growth(self):
        m = CorrectingMemory(ElasticMemory(encoder(), threshold=0.99999))
        for j, x in enumerate(self.x[:50]):
            self.assertEqual(
                m.check(x, lambda i, j=j: j % 4)[1], "grow" if j < 4 else "reuse"
            )
        self.assertTrue(torch.equal(m.predict(self.x[:50])[:, 0], torch.arange(50) % 4))
        self.assertLessEqual(m.nbytes(), 14336)

    def test_disagreement_first(self):
        self.m.bank.threshold = 0.99999
        self.assertEqual(
            self.m.bank.observe(self.x[1], lambda i: int(i == 3))[0], "grow"
        )
        self.m.bank.threshold = -1
        self.assertEqual(self.m.inspect_view(self.x[2])[1], 3)
        self.assertEqual(
            self.m.check(self.x[2], lambda i: int(i == 3), 1)[1], "contradiction"
        )
