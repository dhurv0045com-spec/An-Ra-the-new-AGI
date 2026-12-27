import unittest
from io import BytesIO

import torch

from research.green.xavier14 import Xavier14
from research.green.xavier14_inquiry import Inquiry
from research.green.xavier14_train import examples, objective


class TestXavier14(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(411)
        torch.set_num_threads(2)

    def test_conflicts_and_capacity(self):
        book = Inquiry(capacity=1)
        result = book.discover("a", 11, lambda x: (x * x + 2 * x + 1) % 11)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(
            book.discover("a", 11, lambda x: (x * x + 2 * x + 2) % 11)["status"],
            "conflict",
        )
        self.assertEqual(book.predict("a", 0), 1)
        self.assertEqual(book.discover("b", 11, lambda x: x)["status"], "full")
        self.assertIsNone(book.predict("b", 0))

    def test_fail_closed(self):
        book = Inquiry()
        book.discover("cubic", 13, lambda x: x**3 % 13, errors=0)
        self.assertIsNone(book.predict("cubic", 0))
        self.assertEqual(
            book.discover("too_few", 11, lambda x: x, budget=2)["status"], "ambiguous"
        )
        with self.assertRaises(ValueError):
            book.discover("bad", 13, lambda x: 99)
        self.assertFalse(book.laws)

    def test_protected_adam(self):
        m = Xavier14(64)
        opt = torch.optim.AdamW(m.parameters(), lr=0.001)
        m.consolidate_all(torch.randint(1, 100, (2, 12)))
        layer = m.protected()[0]
        before = layer.weight.detach().clone()
        objective(m, examples("B", 7, 123)).backward()
        m.protected_step(opt)
        delta = layer.weight - before
        self.assertGreater(float(delta.detach().norm()), 0.001)
        self.assertLess(float((delta.detach() @ layer.u_old).abs().max()), 1e-6)
        stream = BytesIO()
        torch.save(m.export(), stream)
        stream.seek(0)
        new = Xavier14.load(stream)
        torch.testing.assert_close(layer.u_old, new.protected()[0].u_old)

    @torch.no_grad()
    def test_causal_and_stable(self):
        m = Xavier14(64).eval()
        x = torch.randint(1, 120, (2, 10))
        for mode in (0, 1, 2):
            full = m.forward_with_meta(x, ablation_mode=mode)["logits"]
            short = m.forward_with_meta(x[:, :6], ablation_mode=mode)["logits"]
            torch.testing.assert_close(full[:, :6], short, atol=2e-5, rtol=1e-5)
        self.assertEqual(
            m.choices(["test"], [["a", "bbb"]])[0],
            m.choices(["test", "longer"], [["a", "bbb"], ["abc", "d"]])[0],
        )
