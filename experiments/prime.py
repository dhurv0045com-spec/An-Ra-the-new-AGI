"""Janus Prime. The United contextual stack also scores eight candidate programs."""

import torch
from torch.nn import functional as F

from experiments.meridian import united


def descriptor(p):
    depth = []
    branches = 0
    for c in p:
        if c in "&|^":
            a, b = depth.pop(), depth.pop()
            branches += int(min(a, b) > 0)
            depth.append(1 + max(a, b))
        else:
            depth.append(0)
    if len(depth) != 1:
        raise ValueError("invalid program")
    size = (len(p) + 1) // 2
    return (
        [float(size == k) for k in range(3, 7)]
        + [p.count(c) / 5 for c in "&|^"]
        + [depth[0] / 5, branches / 2]
        + [float(p[-1] == c) for c in "&|^"]
        + [size / 6, len(set(p) & set("&|^")) / 3]
    )


def features(mismatch, paid, syntax, trust):
    """Compress the 32 public discrepancies, three replies and supplied syntax."""
    n, m = mismatch.shape[0], mismatch.shape[2]
    obs = mismatch.float().transpose(1, 2)
    buy = paid.float().transpose(1, 2)
    stats = obs.reshape(n, m, 8, 4).sum(-1) / 2
    flags = torch.cat([buy, 1 - buy], -1)
    combined = torch.stack(
        [
            obs.sum(-1) / 4,
            buy.sum(-1) / 3,
            trust[:, None].expand(n, m) / 3,
            (obs.sum(-1) * 2 + buy.sum(-1) * trust[:, None]) / 8,
        ],
        -1,
    )
    return torch.cat([stats, flags, combined, syntax], -1)


def logits(model, x):
    """One contextual token per candidate. Candidates never carry task IDs."""
    z = model.context(model.project(x))
    return model.readout(z + model.mix(z)).mean(-1)


def evidence(table, observed, picks, answers, syntax, trust):
    idx = torch.arange(len(table), device=table.device)[:, None]
    mismatch = table[:, :32] != observed[:, :, None]
    paid = table[idx, 32 + picks] != answers[:, :, None]
    costs = 2 * mismatch.sum(1) + trust[:, None] * paid.sum(1)
    best = costs.argsort(dim=1, stable=True)[:, :8]
    subset = best[:, None].expand(-1, 32, -1)
    x = features(
        mismatch.gather(2, subset),
        paid.gather(2, subset[:, :3]),
        syntax[idx, best],
        trust,
    )
    return best, costs.gather(1, best), x


def train_batch(data, seed, step, batch):
    tables, observed, target, syntax, identity = data
    dev = tables.device
    g = torch.Generator(device=dev).manual_seed(seed * 100000 + step)
    rows = torch.randint(len(tables), (batch,), device=dev, generator=g)
    t = tables[rows, :96]
    y = target[rows]
    picks = torch.rand(batch, 64, device=dev, generator=g).argsort(1)[:, :3]
    rate = 0.02 + torch.rand(batch, 1, device=dev, generator=g) * 0.28
    labels = y.gather(1, 32 + picks) ^ (
        torch.rand(batch, 3, device=dev, generator=g) < rate
    )
    trust = torch.logit(1 - rate).flatten()
    ids, cost, x = evidence(t, observed[rows], picks, labels, syntax[rows], trust)
    matches = identity[rows].gather(1, ids)
    # Unknown targets teach no false identity. Shuffle to prevent rank-index shortcuts.
    perm = torch.rand(batch, 8, device=dev, generator=g).argsort(1)
    loc = torch.arange(batch, device=dev)[:, None]
    return x[loc, perm], cost[loc, perm], matches[loc, perm]


def objective(model, data, cfg, step):
    dev = next(model.parameters()).device
    if step % 4 == 3:
        # A disjoint range of steps in the inherited synthetic generator.
        return united.objective(
            model, *united.data(cfg, 5000 + step, dev, cfg["batch"])
        )
    x, cost, matches = train_batch(data, cfg["seed"], step, cfg["batch"])
    score = logits(model, x) - cost
    loss = -(F.log_softmax(score, dim=1) * matches).sum()
    return loss / matches.sum().clamp_min(1)


def training_data(root, device):
    import json

    from tools.run_dia43 import restore

    blocks = []
    for base in range(938000000, 944000000, 1000000):
        src = (
            root
            / (
                "United43-20261229-1548"
                if base < 942000000
                else "United44-20261229-2057"
            )
            / f"{base}.json"
        )
        programs, t, obs, y, _ = restore(base, json.loads(src.read_text()))
        syntax = torch.tensor([[descriptor(p) for p in row] for row in programs])
        blocks.append(
            (
                t[:, :96].bool(),
                obs.bool(),
                y.bool(),
                syntax,
                (t == y[:, :, None]).all(1),
            )
        )
    data = tuple(torch.cat(items).to(device) for items in zip(*blocks, strict=True))
    if len(data[0]) != 1440:
        raise ValueError("incomplete training blocks")
    return data
