"""Independent finite checks for RuleMemory. Run from the repository root."""

import unittest
from itertools import permutations, product
from research.green.adaptive_rules import RuleMemory


class TestRules(unittest.TestCase):
    def test_all_transitions(self):
        for unrestricted, rules, n in [
            (False, list(permutations(range(4))), 3),
            (True, list(product(range(4), repeat=4)), 4),
        ]:
            bank = RuleMemory({0: rules[0], 1: rules[1]}, unrestricted)
            for i, truth in enumerate(rules, 2):
                trial = bank.acquire(i, (0, 1), truth.__getitem__, budget=n)
                self.assertEqual(trial.rule, truth)
                self.assertEqual(trial.rejected, truth != rules[0])
                self.assertEqual(trial.action, "reuse" if i <= 3 else "grow")
                self.assertEqual(len(trial.evidence), n)
            self.assertEqual(len(bank.pool), len(rules))
            for i, truth in enumerate(rules, 2):
                self.assertEqual(bank.lookup(i), truth)
                self.assertEqual(bank.execute([i, i]), tuple(truth[x] for x in truth))

    def test_can_wait(self):
        a = (0, 1, 2, 3)
        b = (0, 1, 3, 2)
        m = RuleMemory({0: a, 1: b})
        for n in range(3):
            self.assertEqual(
                m.acquire(2, (0, 1), b.__getitem__, budget=n).action, "abstain"
            )
            self.assertNotIn(2, m.refs)
        self.assertEqual(m.acquire(2, (0, 1), b.__getitem__, budget=3).action, "reuse")
        with self.assertRaises(ValueError):
            m.acquire(2, (0, 1), a.__getitem__)
        self.assertEqual(m.lookup(2), b)

    def test_bad_sensor(self):
        m = RuleMemory({0: (0, 1, 2, 3), 1: (3, 2, 1, 0)})
        self.assertEqual(m.acquire(2, (0, 1), lambda _: 0).action, "abstain")
        self.assertNotIn(2, m.refs)
        with self.assertRaises(ValueError):
            m.acquire(2, (0, 1), lambda _: 9)
        self.assertEqual(len(m.pool), 2)

    def test_noisy(self):
        m = RuleMemory({0: (0, 1, 2, 3), 1: (3, 2, 1, 0)})
        self.assertEqual(
            m.acquire(2, (0, 1), lambda i: i, budget=1, noise=0.1).action, "abstain"
        )
        self.assertEqual(
            m.acquire(2, (0, 1), lambda i: i, budget=16, noise=0.1).rule, m.lookup(0)
        )


if __name__ == "__main__":
    unittest.main()
