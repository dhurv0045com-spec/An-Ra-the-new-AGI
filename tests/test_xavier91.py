import tempfile
import unittest
from pathlib import Path
from random import Random

import numpy as np
import torch

from research.green.xavier91 import SkillBook, Xavier91


def learn(book, name):
    pool = Random(43).sample(range(256), 256)
    while (s := book.request(name, pool)) is not None:
        book.teach(name, s, (s & 7).bit_count() % 2)
    return book.table(name).copy()


class TestXavier91(unittest.TestCase):
    def test_guard(self):
        m = SkillBook()
        self.assertEqual(m.decide("a", 1)["action"], "query")
        self.assertEqual(m.decide("a", 1, False)["action"], "abstain")
        t = learn(m, "a")
        self.assertEqual(m.checks["a"], 8)
        self.assertEqual(m.teach("a", 0, 1), "conflict")
        self.assertIsNone(m.decide("a", 1)["label"])
        m = SkillBook.restore(m.state())
        with self.assertRaises(ValueError):
            m.recheck("a", 1, 1)
        self.assertEqual(m.recheck("a", 0, 0), "ready")
        np.testing.assert_array_equal(t, m.table("a"))

    def test_no_duplicate_audits(self):
        m = SkillBook()
        for s in Random(4).sample(range(256), 256):
            if m.teach("a", s, s % 2) == "checking":
                break
        for _ in range(20):
            m.teach("a", s, s % 2)
        self.assertEqual(m.checks["a"], 0)
        self.assertEqual(m.status("a"), "checking")

    def test_unsupported_and_full(self):
        m = SkillBook()
        m.LIMIT = 2
        t = learn(m, "old")
        for s in range(16):
            m.teach("new", s, s.bit_count() % 2)
        self.assertEqual(m.status("new"), "conflict")
        self.assertEqual(m.teach("excess", 0, 1), "full")
        self.assertEqual(m.decide("excess", 0.99)["action"], "abstain")
        np.testing.assert_array_equal(t, m.table("old"))

    def test_reflection(self):
        m = SkillBook()
        learn(m, "a")
        self.assertEqual(m.decide("a", 0.98)["label"], 1)
        for _ in range(10):
            m.reflect("a", 0.98, False)
        self.assertEqual(m.decide("a", 0.98)["action"], "query")
        self.assertEqual(m.decide("a", 0.99999)["label"], 1)
        with self.assertRaises(ValueError):
            m.teach("z", -1, 1)

    def test_checkpoint_and_stream(self):
        torch.manual_seed(8)
        a = Xavier91(scale="tiny", device="cpu")
        learn(a.skills, "a")
        x = torch.randn(75, 16)
        a.skill_stream("a", x[:17])
        a.skills.reflect("a", 0.99, False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "agent.pt"
            a.save(path)
            b = Xavier91.load(path, "cpu")
        self.assertEqual(a.skills.state(), b.skills.state())
        torch.testing.assert_close(
            a.skill_stream("a", x[17:]),
            torch.cat([b.skill_stream("a", v) for v in x[17:].split(11)]),
        )
