import unittest

import torch
from torch import nn

from research.green.xavier3 import Dynamics, explore
from research.green.xavier3_env import environment
from research.green.xavier4 import Xavier4
from research.green.xavier4_env import modified


class TestXavier4(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.m = Xavier4(nn.Module())
        self.m.learner.core = nn.Linear(1, 1)
        panel = environment("panel")
        self.m.worlds["donor"] = Dynamics()
        self.m.worlds["donor"].simplify(
            [(s, a, panel(s, a)) for s in range(256) for a in range(8)]
        )

    def test_alignment(self):
        step = modified(6101, "interface")
        data = explore(step, 3, 64, 6101)
        self.assertEqual(self.m.bind("new", "donor", data[:1]), "ambiguous")
        self.assertNotIn("new", self.m.worlds)
        self.assertEqual(self.m.bind("new", "donor", [(0, 0, 255)]), "incompatible")
        self.assertEqual(self.m.bind("new", "donor", data), "bound")
        self.assertEqual(
            self.m.worlds["new"].table().flatten().tolist(),
            [step(s, a) for s in range(256) for a in range(8)],
        )

    def test_repair_is_atomic(self):
        table = self.m.worlds["donor"].table()
        self.assertEqual(self.m.repair("donor", [(0, 0, 1)]), "confirmed")
        self.assertEqual(self.m.repair("donor", [(0, 0, 0)]), "conflict")
        unsupported = [(s, 1, s ^ int(s.bit_count() % 2)) for s in range(256)]
        self.assertEqual(self.m.repair("donor", unsupported), "unsupported")
        self.assertTrue(torch.equal(table, self.m.worlds["donor"].table()))
        self.assertEqual(len(self.m.replay["donor"]), 1)

    def test_first_error_can_reconverge(self):
        # Both the original toggle and two no-ops end at zero.
        self.assertEqual(self.m.first_error("donor", [(0, 0, 0), (0, 0, 0)]), 0)
        self.assertIsNone(self.m.first_error("donor", [(0, 0, 1), (1, 0, 0)]))

    def test_adapt(self):
        table = self.m.worlds["donor"].table()
        step = modified(6202, "cargo")
        data = explore(step, 6202 % 256, 96, 6202)
        result = self.m.adapt("cargo", "donor", data, ask=step, budget=8)
        self.assertLessEqual(len(result["probes"]), 8)
        after = self.m.worlds["cargo"].table()
        self.assertTrue(
            all(int(after[s, a]) == t for s, a, t in data + result["probes"])
        )
        self.assertTrue(torch.equal(table, self.m.worlds["donor"].table()))
        self.assertRaises(
            ValueError, self.m.adapt, "invalid", "donor", [(0, 0, 0), (0, 0, 1)]
        )
        self.assertNotIn("invalid", self.m.worlds)
        self.assertNotIn("invalid", self.m.replay)
