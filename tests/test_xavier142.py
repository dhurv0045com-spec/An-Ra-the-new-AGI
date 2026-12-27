import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from research.green.xavier14 import Xavier14
from research.green.xavier14_online import Predictor
from research.green.xavier14_parallel import delta_read
from research.green.xavier14_raw import aligned
from research.green.xavier14_store import SkillStore
from research.green.xavier142 import Xavier142


class RawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_delta_output_and_gradient(self):
        for t in (1, 7, 65):
            torch.manual_seed(456)
            q, k, v = [torch.randn(2, t, 8, requires_grad=True) for _ in range(3)]
            decay, beta = [torch.rand(2, t, requires_grad=True) for _ in range(2)]
            keys = torch.nn.functional.normalize(k, dim=-1)
            fast = delta_read(q, keys, v, decay, beta)
            mem = torch.zeros(2, 8, 8)
            rows = []
            for i in range(t):
                col = keys[:, i, :, None]
                residual = v[:, i, :, None] - mem @ col
                mem = decay[:, i, None, None] * mem + beta[:, i, None, None] * (
                    residual @ col.transpose(1, 2)
                )
                rows.append((mem @ q[:, i, :, None]).squeeze(-1))
            slow = torch.stack(rows, 1)
            torch.testing.assert_close(fast, slow, atol=4e-5, rtol=5e-5)
            inputs = (q, k, v, decay, beta)
            for a, b in zip(
                torch.autograd.grad(fast.sum(), inputs, retain_graph=True),
                torch.autograd.grad(slow.sum(), inputs),
                strict=True,
            ):
                torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    def test_training_alignment(self):
        rng = random.Random(2)
        for style in range(4):
            for shots in range(2, 6):
                (p, g), key, query = aligned(rng, shots, style)
                data = [257, *p.encode(), *g.encode()]
                self.assertEqual(data[key], data[query + 1])
                self.assertLess(key, query)

    def test_paged_retention(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SkillStore(folder, limit=2)
            xs = torch.rand(16, 4)
            predictions = []
            for i in range(17):
                m = Predictor(4, 1)
                store._publish(str(i), m)
                predictions.append(m(xs).detach().flatten())
            for _ in range(2):
                store = SkillStore(folder, limit=2)
                for i, answer in enumerate(predictions):
                    self.assertTrue(torch.equal(store.predict(str(i), xs), answer))
                    self.assertLessEqual(len(store.cache), 2)
            self.assertEqual(store.discover("1", None, None)["status"], "protected")
            self.assertIsNone(store.predict("none", xs))
            (Path(folder) / (store.records["0"] + ".pt")).write_bytes(b"broken")
            with self.assertRaises(ValueError):
                store.predict("0", xs)

    def test_raw_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network.pt"
            torch.save(Xavier14(64).export(), path)
            model = Xavier142.load(path, folder)
            with (
                patch("research.green.xavier14.route", side_effect=AssertionError),
                patch(
                    "research.green.xavier14_neural.tokenize",
                    side_effect=AssertionError,
                ),
            ):
                scores = model.rank(["x0=2; ops=mul3"], [["6", "7"]])
                self.assertEqual(set(scores[0]), {"6", "7"})
                model.complete("a", 2)
