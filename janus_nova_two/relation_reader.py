"""Read out a frozen S20 query using learned transitions between public assignments."""

from __future__ import annotations

import torch
from torch import nn

from .relations import OPTIONS, parse


def features(prompts, query, full, *, local=False):
    """The reader sees equality, timestamps and the text vectors, never path labels."""
    parsed = [parse(p) for p in prompts]
    width = max(len(rows) for _, rows, _ in parsed)
    match = torch.zeros((len(prompts), width + 1, width))
    order = torch.zeros(len(prompts), width)
    valid = torch.zeros_like(order, dtype=torch.bool)
    emit = torch.zeros(len(prompts), width, len(OPTIONS))
    for i, (target, rows, _) in enumerate(parsed):
        n = len(rows)
        valid[i, :n] = True
        source = [target] + [v for k, t, v in rows]
        match[i, : n + 1, :n] = torch.tensor(
            [[s == k for k, t, v in rows] for s in source]
        )
        emit[i, :n] = torch.tensor([[v == c for c in OPTIONS] for _, _, v in rows])
        for j, (k, t, _) in enumerate(rows):
            pool = [t2 for k2, t2, _ in rows if not local or k == k2]
            order[i, j] = sum((t > z) - (t < z) for z in pool) / max(len(pool) - 1, 1)
    return {
        "match": match,
        "order": order,
        "emit": emit,
        "valid": valid,
        "query": query,
        "full": full,
    }


class Reader(nn.Module):
    """Conditional attention shared between query→record and record→record transitions."""

    def __init__(self, dim, mode, steps=1):
        super().__init__()
        self.mode = mode
        self.steps = steps
        if mode == "linear":
            self.read = nn.Linear(dim, 4)
        else:
            self.rank = nn.Linear(dim, 1)
            if mode != "unlinked":
                self.identity = nn.Parameter(torch.tensor(0.0))

    def forward(self, query, full, match, order, emit, valid):
        if self.mode == "linear":
            return self.read(full)
        strength = self.rank(query)
        score = (strength * order).unsqueeze(1)
        if self.mode in ("bound", "literal"):
            score = match * (self.identity + score)
        elif self.mode != "unlinked":
            score = score + self.identity * match
        transition = score.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        state = transition[:, :1]
        out = state @ emit
        # Terminal values deposit probability in their answer slot. Nonterminal
        # mass may move again. The head gets no path length or intermediate labels.
        for _ in range(1, self.steps):
            state = (state * (1 - emit.sum(-1)[:, None])) @ transition[:, 1:]
            out = out + state @ emit
        return (out[:, 0] + 1e-8).log()


def normalize(x, center):
    return nn.functional.normalize(x - center, dim=1)


def batch(d, idx):
    return {k: v[idx] for k, v in d.items()}
