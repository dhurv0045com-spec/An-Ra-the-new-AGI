"""Exploratory frozen-reader timing experiment, independent of the locked report.

Supply a short list of possible read operations but never a source name, event
position or routing target. The second operand begins four bytes after the
destination. This tests one level of transfer, not recursive program execution.
"""

import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from janus_nova_three.dia106 import bank, memory
from janus_nova_three.dia108 import encode
from tools.janus110_eval import load
from tools.run_dia110 import OUT, save_json

OPS = ("COPY", "MOVE", "SWAP", "COND_UPDATE", "UPDATE")


def generate(train, seed, n):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        dst, src, *other = rng.sample(bank("TRAIN" if train else "DEV_STRESS"), 5)
        op = OPS[i % len(OPS)]
        a, b, c, d = rng.sample("0123", 4)
        prefix = [
            ("WRITE", rng.choice(other), rng.choice("0123"))
            for _ in range(rng.randint(2, 5) if train else rng.randint(8, 13))
        ]
        prefix.insert(rng.randrange(len(prefix) + 1), ("WRITE", dst, a))
        insert = rng.randrange(len(prefix) + 1)
        suffix = [
            ("WRITE", rng.choice(other), rng.choice("0123"))
            for _ in range(rng.randrange(3 if train else 7))
        ]
        suffix.insert(rng.randrange(len(suffix) + 1), ("WRITE", src, d))
        edits = [b, c]
        rng.shuffle(edits)
        for j, z in enumerate(edits):
            events = prefix.copy()
            events.insert(insert, ("WRITE", src, z))
            if op == "COND_UPDATE":
                event = (op, dst, a if z == b else c, b)
            elif op == "UPDATE":
                event = (op, dst, z)
            else:
                event = (op, dst, src)
            # No target labels enter the input.
            rows.append(
                memory(events + [event] + suffix, dst, fmt=i % 2 if train else 2)
            )
        assert rows[-1].gold != rows[-2].gold
    return rows


@torch.no_grad()
def features(model, rows):
    h, q, mode = encode(rows)
    keys, _, _ = model.windows(h)
    similarity = (keys * model.keys(q)[:, None]).sum(-1).mean(-1)
    # The latest high-similarity local match proposes a write position.
    positions = torch.arange(h.shape[1])
    where = (similarity + 0.0001 * positions).argmax(-1)
    index = torch.arange(len(rows))
    full = F.pad(h, (0, 8))
    marker = full[index, where + 3]
    ptr = full[index[:, None], where[:, None] + 4 + torch.arange(3)]
    prefix = h.masked_fill(positions[None] >= where[:, None], 0)

    def predict(x, key):
        return model(x, key, mode).softmax(-1)

    prior = predict(prefix, q)
    source = predict(prefix, ptr)
    current = predict(h, ptr)
    base = predict(h, q)

    # Candidate literal values and comparison with the old destination are
    # explicit computational primitives. No operation identity is supplied.
    def literal(col):
        return F.one_hot((ptr[:, col] - 48).clamp(0, 4), 5).float()

    match = (prior * literal(0)).sum(1)
    # Two independent routes for a matching and nonmatching guard.
    code = 2 * marker + (match > 0.5).long()
    options = torch.stack([base, source, current, prior, literal(0), literal(1)], 1)
    return code, options, torch.tensor([e.label for e in rows])


def predict_route(weights, seen, codes, options):
    routed = (weights[codes].softmax(1)[:, :, None] * options).sum(1)
    return torch.where(seen[codes, None], routed, options[:, 0])


def run(seed):
    model = load(OUT / f"janus110-{seed}.pt").reader

    def batch(train):
        xs = generate(train, seed * 777 + (0 if train else 2), 320 if train else 240)
        batches = [features(model, xs[i : i + 32]) for i in range(0, len(xs), 32)]
        return tuple(torch.cat(parts) for parts in zip(*batches, strict=True))

    code, options, y = batch(True)
    torch.manual_seed(seed)
    weights = nn.Parameter(torch.zeros(256, 6))
    opt = torch.optim.Adam([weights], lr=0.12)

    def route(c, x):
        return (weights[c].softmax(1)[:, :, None] * x).sum(1)

    for _ in range(60):
        loss = F.nll_loss(route(code, options).clamp_min(1e-8).log(), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    c, x, gold = batch(False)
    seen = torch.bincount(code, minlength=256) > 0
    scores = {}
    for name, p in [
        ("base", x[:, 0]),
        ("learned", route(c, x)),
        ("fallback", predict_route(weights, seen, c, x)),
        (
            "replace_prefix_with_now",
            predict_route(weights, seen, c, x[:, [0, 2, 2, 3, 4, 5]]),
        ),
    ]:
        both = (p.argmax(1) == gold).reshape(-1, 2).all(1)
        scores[name] = {op: int(both[i :: len(OPS)].sum()) for i, op in enumerate(OPS)}
    torch.save(
        {"weights": weights.detach(), "seen": seen, "seed": seed},
        OUT / f"temporal-final-{seed}.pt",
    )
    return scores


if __name__ == "__main__":
    torch.set_num_threads(1)
    r = {s: run(s) for s in (7, 19, 31)}
    print(r)
    save_json(OUT / "temporal-final.json", r)
