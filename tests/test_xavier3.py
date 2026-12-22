import itertools
import unittest

import torch

from research.green.xavier2 import Xavier2
from research.green.xavier3 import Dynamics, Xavier3, compose, explore
from research.green.xavier3_env import environment


class TestWorlds(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(3)
        torch.manual_seed(7)

    def test_trajectory(self):
        step = environment("warehouse")
        data = explore(step, 100, 96, 33)
        self.assertEqual(data, explore(step, 100, 96, 33))
        self.assertEqual(data[0][0], 100)
        self.assertTrue(all(x[2] == y[0] for x, y in itertools.pairwise(data)))
        self.assertGreater(len(set(data)), 80)

    def test_composition(self):
        self.assertEqual(compose([[1], [2], [2]], 0, [1, 2, 2]), ((0,), (0,), ()))
        self.assertIsNone(compose([[0], [1]], 0, [1]))
        with self.assertRaises(ValueError):
            compose([[0]], -1, [0])

    def test_grid_conjunction(self):
        step = environment("grid")
        data = [(s, a, step(s, a)) for s in range(256) for a in range(8)]
        m = Dynamics()
        self.assertEqual(m.simplify(data, pairs_allowed=True), 64)
        self.assertEqual(m.table().flatten().tolist(), [t for _, _, t in data])

    def test_isolated_transfer(self):
        m = Xavier3(Xavier2())
        source = m.add_world("source")
        step = environment("panel")
        source.simplify([(s, a, step(s, a)) for s in range(256) for a in range(8)])
        original = source.table()
        target = m.add_world("target", "source")
        other = environment("foreign")
        pairs = [(s, a, other(s, a)) for s in range(64) for a in range(8)]
        self.assertEqual(target.align(pairs), {i: (i + 3) % 8 for i in range(8)})
        self.assertTrue(torch.equal(source.table(), original))
        self.assertFalse(torch.equal(target.table(), original))
        with self.assertRaises(ValueError):
            m.add_world("source")

    def test_sensing_budget(self):
        m = Xavier3(Xavier2().eval())
        x = torch.randn(7, 16)
        calls = []

        def read(ids, n):
            calls.extend(ids.tolist())
            return x[ids]

        codes, q = m.sense(x, read, budget=5, threshold=1)
        self.assertEqual(q, len(calls))
        self.assertEqual(q, 5)
        self.assertTrue(torch.equal(codes, m.perceive(x)))
