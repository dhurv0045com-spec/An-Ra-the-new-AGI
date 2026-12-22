import unittest

import torch

from research.green.consolidate import ElasticMemory
from research.green.neural_memory import encoder
from research.green.novelty_memory import NoveltyMemory, _tree, _walk


class TestNovelty(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        self.m = NoveltyMemory(ElasticMemory(encoder(), threshold=-1))
        self.x = torch.randn(5, 16)
        self.m.bank.observe(self.x[0], lambda s: 0)

    def test_identical_cue_different_knowledge(self):
        before = {k: v.clone() for k, v in self.m.state_dict().items()}
        calls = []

        def ask(i, s):
            calls.append((i, s))
            return i

        old, new = self.m.screen(self.x[:1].repeat(2, 1), ask)
        self.assertEqual((old.status, new.status), ("familiar", "novel"))
        self.assertEqual(len(calls), 5)
        self.assertTrue(
            all(torch.equal(v, self.m.state_dict()[k]) for k, v in before.items())
        )

    def test_budget_and_resume(self):
        result, _ = self.m.inspect_rule(self.x[0], lambda s: 0, 3)
        self.assertEqual(result.status, "uncertain")
        called = []

        def ask(s):
            called.append(s)
            return 0

        verdict, _ = self.m.inspect_rule(self.x[0], ask, 1, prior=result.evidence)
        self.assertEqual(verdict.status, "familiar")
        self.assertEqual(len(called), 1)
        self.assertEqual(len(dict(verdict.evidence)), 4)
        self.assertEqual(
            self.m.inspect_rule(self.x[1], ask, 0, prior=[(2, 1)])[0].status, "novel"
        )

    def test_learn_reuses_evidence(self):
        calls = []

        def ask(s):
            calls.append(s)
            return 1

        verdict, learned = self.m.inspect_rule(
            self.x[1], ask, 3, prior=((1, 1),), learn=True
        )
        self.assertEqual(verdict.status, "novel")
        self.assertEqual(learned[1:], ("corrected", 3))
        self.assertEqual(sorted(calls), [0, 2, 3])
        restored = NoveltyMemory.restore(encoder(), self.m.state_dict(), threshold=-1)
        self.assertEqual(restored.known_codes(), {0, 85})
        self.assertEqual(restored.inspect_rule(self.x[2], ask)[0].status, "familiar")
        self.assertLessEqual(restored.nbytes(), 14336)
        restored.check(self.x[1], lambda s: 2)
        self.assertEqual(restored.known_codes(), {0})

    def test_all_completions_known(self):
        # Membership need not identify a unique skill.
        tree = _tree(set(range(64)))
        self.assertEqual(_walk(tree, lambda s: 0).status, "familiar")
        self.assertEqual(len(_walk(tree, lambda s: 0).evidence), 1)
        self.assertEqual(_tree(set()), "novel")
        self.assertEqual(_tree(set(range(256))), "familiar")

    def test_invalid_and_partial(self):
        for budget in (-1, 5, True):
            with self.assertRaises(ValueError):
                self.m.inspect_rule(self.x[2], lambda s: 0, budget)
        with self.assertRaises(ValueError):
            self.m.inspect_rule(self.x[0], lambda s: 4)
        with self.assertRaises(ValueError):
            self.m.inspect_rule(self.x[0], lambda s: 0, prior=((2, 1), (2, 1)))
        _, learned = self.m.inspect_rule(self.x[0], lambda s: 1, 1, learn=True)
        self.assertIsNone(learned)
        self.assertEqual(self.m.known_codes(), {0})
