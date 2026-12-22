"""Finite stress and retention tests for the bounded neural learner."""

import unittest, itertools, io
import torch
from research.green.neural_memory import NeuralMemory, encoder


class TestNeuralMemory(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.m = NeuralMemory.compact(encoder())
        self.x = torch.randn(16)
        self.a = (0, 1, 2, 3)
        self.b = (1, 0, 3, 2)

    def test_quantizes_all_rules(self):
        for y in itertools.product(range(4), repeat=4):
            w, v = self.m.train_skill(torch.tensor(y))
            self.assertEqual(w.dtype, torch.int8)
            pred = ((w.float() / 32).tanh() @ (v.float() / 32)).argmax(1)
            self.assertEqual(pred.tolist(), list(y))

    def test_conflict(self):
        m = self.m
        self.assertEqual(m.resolve(self.x, self.a.__getitem__)[1], "grow")
        before = m.predict(self.x[None])
        self.assertEqual(m.resolve(self.x, self.b.__getitem__)[1], "grow")
        self.assertTrue(torch.equal(before, m.predict(self.x[None])))
        for labels in (self.a, self.b):
            y, _, q = m.resolve(self.x, labels.__getitem__, budget=1, learn=False)
            self.assertEqual(q, 1)
            self.assertEqual(y.tolist(), list(labels))

    def test_overload(self):
        # Orthogonal inputs to the raw ablation give deterministic novelty.
        m = NeuralMemory(encoder(), slots=3, skills=2, policy="raw", packed=True)
        size = m.nbytes()
        for i, truth, action in [
            (0, self.a, "grow"),
            (1, self.b, "grow"),
            (2, (1, 1, 1, 1), "skill_full"),
            (2, self.a, "reuse"),
            (3, self.b, "route_full"),
        ]:
            self.assertEqual(m.observe(torch.eye(16)[i], truth.__getitem__)[0], action)
            self.assertEqual(size, m.nbytes())
        self.assertEqual(
            m.predict(torch.eye(16)[:3]).tolist(),
            list(map(list, [self.a, self.b, self.a])),
        )
        self.assertEqual(m.cursor.tolist(), [3, 2])

    def test_state(self):
        self.assertEqual(self.m.nbytes(), 14336)
        self.m.observe(self.x, self.a.__getitem__)
        for _ in range(200):
            self.assertEqual(self.m.observe(self.x, None)[0], "hit")
        f = io.BytesIO()
        torch.save(self.m.state_dict(), f)
        f.seek(0)
        other = NeuralMemory.compact(encoder())
        other.load_state_dict(torch.load(f, weights_only=True))
        self.assertEqual(other.nbytes(), 14336)
        self.assertEqual(other.predict(self.x[None]).tolist(), [list(self.a)])
        self.assertEqual(other.observe(self.x, None)[0], "hit")

    def test_abstains(self):
        self.assertEqual(
            self.m.observe(self.x, self.a.__getitem__, budget=3)[0], "uncertain"
        )
        self.assertEqual(self.m.cursor.tolist(), [0, 0])
        with self.assertRaises(ValueError):
            self.m.observe(self.x, lambda i: 5)
        self.assertEqual(self.m.cursor.tolist(), [0, 0])


if __name__ == "__main__":
    unittest.main()
