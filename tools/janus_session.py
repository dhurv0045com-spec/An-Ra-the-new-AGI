"""Use a trained Phase I model with an external teacher, one label at a time."""

import argparse
import json
from pathlib import Path

import torch

from experiments.janus_unified.mind import build


def encode(word):
    if not isinstance(word, str) or len(word) != 8 or set(word) != {"0", "1"}:
        raise ValueError("expected a nonconstant eight-bit word")
    return torch.tensor([1.0 if bit == "1" else -1.0 for bit in word])


def label(x, y):
    a, b = encode(x), encode(y)
    if a.sum() != b.sum():
        raise ValueError("labels must preserve the number of ones")
    return torch.cat((a, b))


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["arm"] not in ("conditioned", "unified"):
        raise ValueError("expected a JANUS Unified checkpoint")
    model = build(obj["arm"])
    model.load_state_dict(obj["weights"], strict=True)
    return model.eval()


class Session:
    """The model receives only public observations and the inputs it can ask about."""

    def __init__(self, model, prior, probe, replies, pool):
        if (
            len(prior) != 4
            or len(pool) != 8
            or len(replies) != 6
            or len(dict(replies)) != 6
        ):
            raise ValueError(
                "expected four pairs, six distinct guesses and eight inputs"
            )
        self.model = model.eval()
        self.pool = list(pool)
        self.words = [x for x, _ in prior] + [probe] + self.pool
        self.validate([])
        self.h = torch.zeros(1, 13, 20)
        for i, (x, y) in enumerate(prior):
            self.h[0, i, :16] = label(x, y)
            self.h[0, i, 17] = 1
        if (
            any(type(r) is not bool for _, r in replies)
            or sum(r for _, r in replies) > 1
        ):
            raise ValueError("invalid replies")
        for i, (guess, hit) in enumerate(replies, 4):
            self.h[0, i, :16] = label(probe, guess)
            self.h[0, i, 18] = 1 if hit else -1
        self.used = []
        self.pending = None

    def validate(self, queries):
        ids = set()
        for x in [*self.words, *queries]:
            encode(x)
            key = min(int(x, 2), 255 - int(x, 2))
            if key in ids:
                raise ValueError("duplicate or inverted input")
            ids.add(key)

    @torch.no_grad()
    def ask(self):
        if len(self.used) == 3:
            raise ValueError("purchase budget exhausted")
        if self.pending is None:
            inputs = torch.stack([encode(x) for x in self.pool])[None]
            p = self.model(self.h, inputs)[0]
            score = (p * (1 - p)).sum(-1)[0]
            score[self.used] = -torch.inf
            self.pending = int(score.argmax())
        return self.pool[self.pending]

    def observe(self, x, y):
        if self.pending is None or x != self.pool[self.pending]:
            raise ValueError("unexpected reply")
        row = 10 + len(self.used)
        self.h[0, row, :16] = label(x, y)
        self.h[0, row, 17] = 1
        self.used.append(self.pending)
        self.pending = None

    @torch.no_grad()
    def predict(self, queries):
        if len(self.used) != 3 or not queries:
            raise ValueError("finish three purchases and supply queries")
        self.validate(queries)
        q = torch.stack([encode(x) for x in queries])[None]
        p, c, route, _ = self.model(self.h, q)
        return {
            "words": ["".join(str(int(bit)) for bit in row) for row in p[0] > 0.5],
            "bit_probabilities": p[0].tolist(),
            "estimated_fast_bit_accuracy": c[0].tolist(),
            "refined": bool(route.item()),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    session = Session(load(args.checkpoint), **json.loads(input()))
    for _ in range(3):
        question = session.ask()
        print(json.dumps({"ask": question}), flush=True)
        session.observe(question, input().strip())
    print(json.dumps(session.predict(json.loads(input()))))
