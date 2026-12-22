import unittest, io
from unittest.mock import patch
import torch
from research.green.neural_memory import NeuralMemory, encoder
from research.green.consolidate import ConsolidatingMemory, ElasticMemory


class TestConsolidation(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(217)
        self.views = torch.randn(211, 16)
        self.labels = torch.tensor(
            [[i // 64, i // 16 % 4, i // 4 % 4, i % 4] for i in range(211)]
        )

    def test_stress(self):
        m = ElasticMemory(encoder(), threshold=0.99999)
        for i, x in enumerate(self.views):
            action, n, _ = m.observe(x, self.labels[i].tolist().__getitem__)
            self.assertEqual(action, "grow" if i < 205 else "route_full")
            self.assertEqual(n, 4 if i < 205 else 0)
            count = min(205, i + 1)
            self.assertEqual(m.cursor.tolist(), [count, count])
            self.assertEqual(
                m.nbytes(), 14336 if count <= 12 else 14298 if count <= 45 else 14311
            )
            self.assertTrue(
                torch.equal(m.predict(self.views[:count]), self.labels[:count])
            )
            if i in (11, 12, 44, 45, 204):
                f = io.BytesIO()
                torch.save(m.state_dict(), f)
                f.seek(0)
                m = ElasticMemory.restore(
                    encoder(), torch.load(f, weights_only=True), threshold=0.99999
                )
                self.assertTrue(
                    torch.equal(m.predict(self.views[:count]), self.labels[:count])
                )
        self.assertEqual(m.observe(self.views[0], None)[0], "hit")
        self.assertTrue(
            torch.equal(m.candidates(), NeuralMemory.compact(encoder()).hypotheses)
        )

    def test_old_checkpoint_and_repeated_rules(self):
        m = NeuralMemory.compact(encoder(), threshold=0.99999)
        for v in self.views[:22]:
            m.observe(v, lambda x: 2)
        old = m.predict(self.views)
        n = ElasticMemory.restore(encoder(), m.state_dict(), threshold=m.threshold)
        self.assertEqual(n.observe(self.views[22], lambda x: 2)[0], "reuse")
        self.assertEqual(n.cursor.tolist(), [23, 1])
        self.assertTrue(torch.equal(old[:22], n.predict(self.views)[:22]))
        self.assertEqual(n.observe(self.views[23], lambda x: x)[0], "grow")
        self.assertTrue(torch.equal(n.predict(self.views)[23], torch.arange(4)))
        self.assertTrue(torch.equal(old[:22], n.predict(self.views)[:22]))

    def test_reject_corrupt_candidate(self):
        m = ConsolidatingMemory(encoder())
        m.observe(self.views[0], lambda i: i)
        before = {k: v.clone() for k, v in m.state_dict().items()}
        with patch.object(
            m, "train_skill", return_value=(torch.zeros(4, 8), torch.zeros(8, 4))
        ):
            with self.assertRaisesRegex(RuntimeError, "unsafe consolidation"):
                m.consolidate()
        self.assertTrue(
            all(torch.equal(v, before[k]) for k, v in m.state_dict().items())
        )

    def test_conflicts_resolve_after_merge(self):
        m = ElasticMemory(encoder())
        for y in (0, 1):
            m.resolve(self.views[0], lambda i: y)
        old = m.predict(self.views)
        self.assertTrue(m.consolidate())
        self.assertFalse(m.consolidate())
        self.assertTrue(torch.equal(old, m.predict(self.views)))
        for label in (0, 1):
            result, _, q = m.resolve(
                self.views[0], lambda i: label, budget=1, learn=False
            )
            self.assertEqual(result.tolist(), [label] * 4)
            self.assertEqual(q, 1)

    def test_bounded_first_stage(self):
        m = ConsolidatingMemory(encoder(), threshold=0.99999)
        for i in range(46):
            status, _, _ = m.observe(self.views[i], self.labels[i].tolist().__getitem__)
            self.assertEqual(status, "grow" if i < 45 else "route_full")
        self.assertTrue(torch.equal(m.predict(self.views[:45]), self.labels[:45]))


if __name__ == "__main__":
    unittest.main()
