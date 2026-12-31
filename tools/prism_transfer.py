"""Unseen asymmetric rules and unannounced support replacement, with fixed Bayesian control."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.nova.model import Nova
from experiments.nova.prism import addresses
from tools.audit_prism import aggregate, interval, series
from tools.nova_gpu import save, digest
from tools.study_nova import draw, score
from tools.study_prism import models
from tools.verify_nova import check

MODES = ("clean", "noisy", "switch", "recent")
CUBE = (np.arange(16)[:, None] >> np.arange(4)) & 1


def admissible(table):
    if any(np.array_equal(table, table[np.arange(16) ^ (1 << i)]) for i in range(4)):
        return False
    for mask in CUBE:
        flipped = CUBE ^ mask
        count = flipped.sum(1)
        if all(np.ptp(table[count == i]) == 0 for i in range(5)):
            return False
        for j in range(1, 4):
            rest = [i for i in range(1, 4) if i != j]
            pred = (flipped[:, 0] & flipped[:, j]) | (
                flipped[:, rest[0]] & flipped[:, rest[1]]
            )
            if np.array_equal(table, pred) or np.array_equal(table, 1 - pred):
                return False
    return True


def world(sid):
    g = np.random.default_rng(sid)
    ids = g.choice(16, 8, replace=False)
    table = g.integers(0, 2, 16)
    while not admissible(table):
        table = g.integers(0, 2, 16)
    used = set()
    x = draw(g, 16, 48, used)
    q = draw(g, 16, 64, used)

    def labels(rows, indices):
        return table[rows[:, indices] @ np.array([1, 2, 4, 8])]

    y = labels(x, ids[:4])
    alt = y.copy()
    alt[:24] = labels(x[:24], ids[4:])
    flips = (g.random(48) < 0.15).astype(int)
    return (
        x,
        q,
        ids,
        table,
        labels(q, ids[:4]),
        (y, y ^ flips, alt ^ flips, (alt ^ flips)[24:]),
    )


def bayes(x, y):
    b, n, d = x.shape
    scores = []
    sets = []
    for k in range(1, 5):
        index, _ = addresses(d, k)
        addr = (x @ index).transpose(1, 2).long()
        total = torch.zeros(b, index.shape[1], 2**k).scatter_add_(
            2, addr, torch.ones_like(addr, dtype=x.dtype)
        )
        pos = torch.zeros_like(total).scatter_add_(2, addr, y[:, None].expand_as(addr))
        ll = (
            torch.lgamma(pos + 0.5)
            + torch.lgamma(total - pos + 0.5)
            - torch.lgamma(total + 1)
            - np.log(np.pi)
        )
        scores.append(ll.sum(-1) - np.log(index.shape[1]))
        sets.append((index.T > 0).float())
    inclusion = torch.cat(scores, 1).softmax(1) @ torch.cat(sets)
    return torch.logit(inclusion, eps=1e-6)


@torch.no_grad()
def run(root):
    ms = models(root, ("mirror", "mirror4", "static4", "m3", "w4"))
    pre = {k: digest(m) for k, m in ms.items()}
    rows = {k: [] for k in MODES}
    with gzip.open(root / "transfer.jsonl.gz", "wt", encoding="utf8") as fp:
        for sid in range(761000000, 761000048):
            x, q, ids, table, t, labels = world(sid)
            for mode, y in zip(MODES, labels, strict=True):
                a, b, c = [
                    torch.as_tensor(v, dtype=torch.float32)[None]
                    for v in (x[-len(y) :], y, q)
                ]
                rec = dict(
                    sid=sid,
                    mode=mode,
                    ids=ids.tolist(),
                    table=table.tolist(),
                    x=x[-len(y) :].tolist(),
                    y=y.tolist(),
                    q=q.tolist(),
                    t=t.tolist(),
                    models={},
                )
                for name, m in {**ms, "bayes-0": bayes}.items():
                    then = perf_counter()
                    z = m(a, b)
                    p = Nova.predict(a, b, c, z)[0].numpy()
                    rec["models"][name] = dict(
                        scores={"direct": score(t, p)},
                        p=p.tolist(),
                        logits=z[0].tolist(),
                        seconds=perf_counter() - then,
                        top=set(z[0].topk(4).indices.tolist()) == set(ids[:4]),
                    )
                fp.write(json.dumps(rec, allow_nan=False) + "\n")
                rows[mode].append(rec)
    check(pre == {k: digest(m) for k, m in ms.items()}, "mutation")
    result = {}
    for k, v in rows.items():
        # Each summary has exactly one observation per base draw.
        a = aggregate(v)
        result[k] = dict(
            all=a,
            vs={
                arm: interval(series(v, "mirror4", "direct") - series(v, arm, "direct"))
                for arm in a
            },
        )
        print(k, a, flush=True)
    save(root / "transfer.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.root)
