import unittest
from itertools import combinations, product

import torch

from research.green.consolidate import ElasticMemory
from research.green.neural_memory import encoder
from research.green.robust_novelty import RobustNoveltyMemory, _winner


class TestRobustNovelty(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(404)
        self.x = torch.randn(3, 16)
        self.m = RobustNoveltyMemory(ElasticMemory(encoder(), threshold=-1))
        self.m.bank.observe(self.x[0], lambda s: 0)

    def test_repeated_source_is_not_independent(self):
        out = self.m.robust_screen(self.x, lambda i, src, s: 1 if src == 0 else None)
        self.assertTrue(all(r.status == "uncertain" and r.queries == 15 for r in out))

    def test_split_and_missing(self):
        def ask(i, src, s):
            return [0, 1, 0, 1, None][src]

        r = self.m.robust_screen(self.x[:1], ask)[0]
        self.assertEqual((r.status, r.queries, len(r.disputed)), ("uncertain", 15, 1))

    def test_claims_under_collusion(self):
        def ask(i, src, s):
            return int(src < 4)

        self.assertEqual(self.m.robust_screen(self.x, ask)[0].status, "novel")
        self.assertEqual(
            self.m.robust_screen(self.x, ask, faults=4)[0].status, "uncertain"
        )
        r = self.m.robust_screen(self.x, lambda i, src, s: 0, faults=4, budget=128)
        self.assertTrue(all(t.status == "familiar" and t.queries == 80 for t in r))

    def test_invalid_and_zero(self):
        for opts in (
            {"faults": 5},
            {"noise": 0.5},
            {"budget": -1},
            {"risk": 0},
            {"sources": 0},
        ):
            with self.assertRaises(ValueError):
                self.m.robust_screen(self.x, lambda *args: 0, **opts)
        with self.assertRaises(ValueError):
            self.m.robust_screen(self.x, lambda *args: 4)
        self.assertEqual(self.m.robust_screen(self.x, None, budget=0)[0].queries, 0)

    def test_migrated_pin_and_quarantine(self):
        self.m.check(self.x[1], lambda s: 1)
        self.m.check(self.x[2], lambda s: 2)
        self.m.check(self.x[2], lambda s: 3)
        m = RobustNoveltyMemory.restore(encoder(), self.m.state_dict(), threshold=-1)
        before = {k: v.clone() for k, v in m.state_dict().items()}
        calls = [0] * 3

        def ask(i, src, s):
            calls[i] += 1
            return (i + 1) % 4 if src == 0 else i

        out = m.robust_screen(self.x, ask)
        self.assertEqual([r.status for r in out], ["familiar", "familiar", "novel"])
        self.assertEqual([r.queries for r in out], calls)
        self.assertTrue(
            all(torch.equal(v, m.state_dict()[k]) for k, v in before.items())
        )
        self.assertLessEqual(m.nbytes(), 14336)

    def test_margin_matches_brute_force_removal(self):
        for values in product(range(4), repeat=3):
            votes = [
                [int(v == y) * (i + 1) for y in range(4)] for i, v in enumerate(values)
            ]
            for f in range(3):
                for threshold in (1, 2, 4):
                    expected = []
                    for y in range(4):
                        if all(
                            sum(
                                row[y] - row[z]
                                for i, row in enumerate(votes)
                                if i not in dropped
                            )
                            >= threshold
                            for z in range(4)
                            if z != y
                            for n in range(f + 1)
                            for dropped in combinations(range(3), n)
                        ):
                            expected.append(y)
                    self.assertEqual(
                        _winner(votes, f, threshold), expected[0] if expected else None
                    )
