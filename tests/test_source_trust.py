import unittest

import torch

from research.green.consolidate import ElasticMemory
from research.green.neural_memory import encoder
from research.green.robust_novelty import RobustNoveltyMemory
from research.green.source_trust import SourceTrustMemory


class TestTrust(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(77)
        self.x = torch.randn(6, 16)
        self.m = SourceTrustMemory(ElasticMemory(encoder(), threshold=-1))
        self.m.bank.observe(self.x[0], lambda s: 0)

    def test_history_and_recovery(self):
        before = self.m.predict(self.x)
        for _ in range(64):
            self.m.feedback(0, [1, None, 0, 0, 0])
        self.assertEqual(self.m.profile()[2], [2, 3, 4])
        for _ in range(200):
            self.m.feedback(0, [0] * 5)
        self.assertEqual(set(self.m.profile()[2]), set(range(5)))
        self.assertTrue(torch.equal(before, self.m.predict(self.x)))
        self.assertLessEqual(self.m.nbytes(), 14336)

    def test_grouping_and_filter(self):
        for i in range(32):
            self.m.feedback(0, [int(i % 5 == 0)] * 3 + [0, 0])
        _, edges, selected = self.m.profile()
        self.assertEqual(len(edges), 3)
        self.assertEqual(selected, [3, 4, 0])
        used = set()

        def ask(i, j, s):
            used.add(j)
            return 0

        results = self.m.adaptive_screen(self.x, ask)
        self.assertEqual(used, set(selected))
        self.assertTrue(all(r.status == "familiar" for r in results))

    def test_migration_and_pins(self):
        old = RobustNoveltyMemory(ElasticMemory(encoder(), threshold=-1))
        old.check(self.x[0], lambda s: 1)
        m = SourceTrustMemory.restore(encoder(), old.state_dict(), threshold=-1)
        self.assertTrue(torch.equal(old.predict(self.x), m.predict(self.x)))
        for _ in range(20):
            m.feedback(1, [1, 1, 0, 1, 1])
        m.check(self.x[1], lambda s: 2)
        restored = SourceTrustMemory.restore(encoder(), m.state_dict(), threshold=-1)
        self.assertEqual(m.profile(), restored.profile())
        self.assertTrue(torch.equal(m.predict(self.x), restored.predict(self.x)))
        self.assertLessEqual(restored.nbytes(), 14336)

    def test_cold_start_and_validation(self):
        self.assertEqual(self.m.adaptive_screen(self.x, None)[0].status, "uncertain")
        for bad in ([1], [0, 0, 1, 0, 5]):
            with self.assertRaises(ValueError):
                self.m.feedback(1, bad)
        self.assertEqual(int(self.m.history.sum()), 0)

    def test_monitor(self):
        for _ in range(32):
            self.m.feedback(0, [0] * 5)
        before = self.m.predict(self.x)
        calls = []

        def ask(i, j, s):
            calls.append((i, j, s))
            return int(j < 4 and s == 0)

        checks = []

        def verify(i, s):
            checks.append((i, s))
            return 0

        results, n = self.m.monitored_screen(self.x, ask, verify, interval=4)
        self.assertEqual(n, len(checks))
        self.assertEqual(sum(r.queries for r in results), len(calls))
        self.assertTrue(all(r.status != "novel" and r.queries <= 64 for r in results))
        self.assertTrue(torch.equal(self.m.predict(self.x), before))
