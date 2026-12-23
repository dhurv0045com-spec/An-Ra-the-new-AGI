import tempfile
import unittest
from pathlib import Path

import torch

from research.green.xavier10 import Concepts, Xavier10


class TestXavier10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(45)
        self.bank = Concepts("cpu")

    def examples(self, offset, n=256, column=0, noise=False):
        x = torch.randn(n, 16)
        y = (x[:, column] > 0).long()
        if noise:
            y = torch.randint(2, (n,))
        return x + offset, y

    def test_discover_without_labels(self):
        x = torch.cat([self.examples(o)[0] for o in (-4, 0, 4)])
        found = self.bank.discover(x[torch.randperm(len(x))])
        self.assertEqual(len(found), 3)
        self.assertEqual(self.bank.discover(x), [])
        self.assertTrue((self.bank.predict(x) == -1).all())
        self.assertEqual(self.bank.route(torch.full((1, 16), 12.0)).item(), -1)
        with self.assertRaises(ValueError):
            self.bank.discover(torch.full((1, 16), float("nan")))

    def test_independent_audit_and_null(self):
        b = self.bank
        b.discover(self.examples(0)[0])
        pair = self.examples(0)
        with self.assertRaises(ValueError):
            b.learn(0, pair, pair, pair)
        self.assertEqual(b.learn(0, self.examples(0, 20), pair, pair)["event"], "query")
        event = b.learn(0, *[self.examples(0, noise=True) for _ in range(3)])
        self.assertEqual(event["event"], "defer")
        self.assertEqual(b.links, [-1])
        self.assertEqual(len(b.heads), 0)

    def test_capacity_and_sharing(self):
        b = self.bank
        b.MAX_HEADS = 1
        probe = self.examples(0)[0]
        for i, (offset, column, expected) in enumerate(
            ((0, 0, "learned"), (4, 0, "shared"), (-4, 1, "full"))
        ):
            b.discover(self.examples(offset, 512)[0])
            r = b.learn(
                i,
                self.examples(offset, noise=True),
                self.examples(offset, 1024, column),
                self.examples(offset, 512, column),
            )
            self.assertEqual(r["event"], expected)
            self.assertTrue(r["accepted"])
            if not i:
                saved = b.predict(probe)
            self.assertTrue(torch.equal(saved, b.predict(probe)))
        self.assertEqual(b.links, [0, 0, -1])
        with self.assertRaises(ValueError):
            b.learn(0, None, None, None)

    def test_save_load(self):
        a = Xavier10(scale="tiny", device="cpu")
        x = self.examples(2)[0]
        a.concepts.discover(x)
        a.concepts.learn(0, self.examples(2), self.examples(2, 768), self.examples(2))
        a.skills.teach("old", 0, 1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.pt"
            a.save(path)
            other = Xavier10.load(path, "cpu")
        self.assertEqual(a.skills.state(), other.skills.state())
        self.assertTrue(torch.equal(a.concepts.predict(x), other.concepts.predict(x)))
        state = a.concepts.state()
        state["links"] = [99]
        with self.assertRaises(ValueError):
            Concepts.restore(state, "cpu")

    def test_overlap_and_frozen_routes(self):
        b = self.bank
        u = torch.eye(16)[:4] * 5
        x = u.repeat_interleave(256, 0) + torch.randn(1024, 16)
        self.assertEqual(len(b.discover(x)), 4)
        old = b.route(x)
        b.discover(self.examples(4)[0])
        self.assertTrue(torch.equal(old, b.route(x)))
        restored = Concepts.restore(b.state(), "cpu")
        self.assertTrue(torch.equal(old, restored.route(x)))
