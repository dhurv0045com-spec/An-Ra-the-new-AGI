"""Conditional erase requires comparing the stored value to the erase operand."""

import random

import torch
from torch import nn

from experiments.x9.donors import _class_ce

ARMS = ("attention", "recency", "absence", "slots")


def sample(seed, step, count, length, test):
    rng = random.Random(f"memory/{seed}/{step}/{test}")
    rows = []
    for i in range(count):
        q = rng.randrange(8 if test else 6)
        ev = []
        for t in range(length - 2):
            ev.append(
                [rng.randrange(3), rng.randrange(8 if test else 6), rng.randrange(8)]
            )
        v = rng.randrange(8)
        ev.append([0, q, v])
        ev.append(
            [2, q, v if i % 4 == 0 else (v + 1) % 8]
            if i % 4 < 2
            else [1, q, 0]
            if i % 4 == 2
            else [0, q, (v + 2) % 8]
        )
        for _ in range(rng.randrange(3)):
            j = rng.randrange(len(ev) - 2)
            if ev[j][1] != q:
                ev.append(ev.pop(j))
        rows.append([q, ev])
    return rows


def target(row):
    q, ev = row
    state = {}
    for op, k, v in ev:
        if op == 0:
            state[k] = v
        elif op == 1 or state.get(k) == v:
            state.pop(k, None)
    return state.get(q, 8)


class Reader(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.token = nn.Embedding(27, 48)
        self.gate = nn.Linear(48, 1)
        self.cell = nn.GRUCell(48, 48)
        self.out = nn.Linear(48, 9)

    def forward(self, rows):
        device = self.out.weight.device
        ev = torch.tensor([x[1] for x in rows], device=device)
        op, key, v = ev.unbind(-1)
        match = key == torch.tensor([x[0] for x in rows], device=device)[:, None]
        h = self.token(op * 9 + v)
        if self.arm == "slots":
            z = h.new_zeros(len(rows), 48)
            for t in range(h.shape[1]):
                z = torch.where(match[:, t, None], self.cell(h[:, t], z), z)
        else:
            if self.arm == "absence":
                # Key-matched reset barrier. Later conditional edits still need to be learned.
                times = torch.arange(h.shape[1], device=device)
                barrier = torch.where(match & (op == 1), times, -1).amax(1)
                match = match & (times >= barrier[:, None])
                h = self.token(torch.where(op == 1, torch.full_like(v, 17), op * 9 + v))
            score = self.gate(h).squeeze(-1)
            if self.arm != "attention":
                score = score + torch.arange(h.shape[1], device=device) * 2
            z = (score.masked_fill(~match, -torch.inf).softmax(-1)[:, :, None] * h).sum(
                1
            )
        return self.out(z)


def loss(model, seed, step, n):
    rows = sample(seed, step, n, 8, False)
    return _class_ce(
        model(rows),
        torch.tensor(list(map(target, rows)), device=model.out.weight.device),
    )


@torch.no_grad()
def evaluate(model, arm, seed, tiny):
    rows = sample(seed, 0, 8 if tiny else 384, 24, True)
    return {
        "arm": arm,
        "seed": seed,
        "tiny": tiny,
        "pred": model(rows).argmax(-1).tolist(),
    }


def replay(r):
    rows = sample(r["seed"], 0, 8 if r["tiny"] else 384, 24, True)
    scores = {}
    for i, ((q, ev), pred) in enumerate(zip(rows, r["pred"], strict=True)):
        state = 8
        for op, k, v in ev:
            if k == q:
                state = v if not op else 8 if op == 1 or v == state else state
        if state != target([q, ev]) or type(pred) != int or not 0 <= pred <= 8:
            raise ValueError("memory")
        scores.setdefault(("erase", "keep", "delete", "overwrite")[i % 4], []).append(
            pred == state
        )
    return {k: sum(v) / len(v) for k, v in scores.items()}
