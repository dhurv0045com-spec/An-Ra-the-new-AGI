"""Independent structured transfer and fallback controls, with no benchmark imports."""

import random
import unittest
from types import SimpleNamespace

import torch

from research.green.xavier13_reasoning import (
    execute,
    fit_policy,
    infer,
    population,
    predict,
    route,
    score,
    utilities,
)


class ReasoningTests(unittest.TestCase):
    def check_choice(self, prompt, truth):
        options = ["ANSWER:unused", "ANSWER:" + str(truth), "ANSWER:other"]
        for order in (options, options[::-1]):
            row, _ = route(prompt, order, None)
            self.assertIsNotNone(row, prompt)
            self.assertEqual(max(row, key=row.get), options[1])

    def test_composition(self):
        for i in range(-20, 20):
            prompt = f"x0={i}; ops=sub7,mul5,add13,div2,mod19,add6,mul3,sub9"
            self.check_choice(prompt, ((((i - 7) * 5 + 13) // 2) % 19 + 6) * 3 - 9)

    def test_long_paths(self):
        r = random.Random(992)
        for n in range(5, 30):
            links = [f"r{i}->r{i + 1}" for i in range(n)] + ["x->y", "z->x"]
            r.shuffle(links)
            self.check_choice(f"start=r0\nedges={'|'.join(links)}\nhops={n}", f"r{n}")

    def test_local_revision(self):
        for tail, truth in [("", "TOMBSTONE"), (";SET(f,blue)", "blue")]:
            self.check_choice(
                "query_key=f; stream=SET(f,pink);DEL(f);SET(g,lime)" + tail, truth
            )
        self.assertIsNone(execute({"stream": "SET(g,lime)", "query_key": "f"})[0])

    def test_counterfactual(self):
        for price in range(5, 19):
            self.check_choice(
                f"* cost: {price}.\n* ignored: 700.\n* size: 9.\nQuestion: size * cost",
                9 * price,
            )

    def test_induction(self):
        for mod in (5, 11, 13, 17):
            for slope in (2, 3, 4):
                items = [f"{i}->K{(slope * i + 4) % mod}" for i in reversed(range(mod))]
                self.assertEqual(
                    infer(";".join(items), mod + 2), f"K{(2 * slope + 4) % mod}"
                )
        self.assertIsNone(infer("1->K2;1->K3;2->K4;3->K1", 4))

    def test_fallback_preserves_byte_scores(self):
        sentinel = {"yes": -3.1, "no": -4.8}
        reason = SimpleNamespace(score_choices=lambda text, c: [sentinel])
        agent = SimpleNamespace(
            network=SimpleNamespace(reason=reason), decision_memory=None
        )
        for prompt in [
            "unknown",
            "x0=4; ops=div0",
            "edges=x->y|x->z; start=x; hops=1",
            "x0=2; x0=3; ops=add1",
            "x0=1; ops=" + ",".join(["add1"] * 65),
        ]:
            self.assertEqual(score(agent, [prompt], [list(sentinel)])[0], [sentinel])

    def test_decision_values(self):
        x = torch.tensor([[0.5, 1.0, 0.25, 2.0], [1.0, 0.8, 0.1, 1.0]])
        torch.testing.assert_close(
            utilities(x), torch.tensor([[-0.5, -0.5, 0.0, 0.75], [1.0, -1.0, 0.0, 0.9]])
        )
        p = fit_policy(205, "cpu")
        x = population(2048, 206, "cpu")
        self.assertGreater(
            (predict(x, p).argmax(1) == utilities(x).argmax(1)).float().mean().item(),
            0.92,
        )
        self.assertTrue((predict(x, p, "mute") == 0).all())
        self.assertFalse(torch.equal(predict(x, p, "sham"), predict(x, p)))
