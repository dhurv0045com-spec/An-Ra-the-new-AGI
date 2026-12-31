"""DIA-70C: infer an unmarked boundary using independent, integrated segment likelihoods."""

import argparse
import gzip
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.nova.prism import addresses
from tools.audit_prism import aggregate, interval, series
from tools.prism_history import readout
from tools.prism_transfer import world, bayes
from tools.study_prism import models, draw, check, save, digest

CUTS = tuple(range(16, 81, 8))


def log_evidence(x, y):
    """Sum over unknown supports and labels with a Beta(1/2,1/2) prior per cell."""
    scores = []
    for k in range(1, 5):
        index, _ = addresses(x.shape[1], k)
        addr = (x @ index).T.long()
        total = torch.zeros(index.shape[1], 2**k).scatter_add_(
            1, addr, torch.ones_like(addr, dtype=x.dtype)
        )
        pos = torch.zeros_like(total).scatter_add_(1, addr, y.expand_as(addr))
        ll = (
            torch.lgamma(pos + 0.5)
            + torch.lgamma(total - pos + 0.5)
            - torch.lgamma(total + 1)
            - math.log(math.pi)
        )
        scores.append(ll.sum(1) - math.log(4 * index.shape[1]))
    return torch.logsumexp(torch.cat(scores), 0)


def choose(x, y):
    a, b = (
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )
    if a.shape != (96, 16) or b.shape != (96,):
        raise ValueError("Boundary screen requires 96 observations of width 16")
    single = log_evidence(a, b)
    splits = torch.stack(
        [log_evidence(a[:i], b[:i]) + log_evidence(a[i:], b[i:]) for i in CUTS]
    )
    odds = torch.logsumexp(splits, 0) - math.log(len(CUTS)) - single
    return (CUTS[int(splits.argmax())] if odds > 0 else 0), float(odds)


@torch.no_grad()
def run(root):
    ms = models(root, ("mirror4",), ())
    pre = {k: digest(v) for k, v in ms.items()}
    runs = {key: [] for key in ("stable", "changed")}
    with gzip.open(root / "boundary.jsonl.gz", "wt", encoding="utf8") as fp:
        for sid in range(781000000, 781000072):
            _, q, ids, table, t, _ = world(sid)
            g = np.random.default_rng(sid + 10000000)
            x = draw(g, 16, 96, set(map(tuple, q)))
            flip = g.random(96) < 0.15
            for kind, start in (("stable", 0), ("changed", (24, 40, 56)[sid % 3])):
                y = table[x[:, ids[:4]] @ [1, 2, 4, 8]] ^ flip
                y[:start] = table[x[:start, ids[4:]] @ [1, 2, 4, 8]] ^ flip[:start]
                now = perf_counter()
                cut, odds = choose(x, y)
                elapsed = perf_counter() - now
                row = dict(
                    sid=sid,
                    kind=kind,
                    chosen=cut,
                    actual=start,
                    log_odds=odds,
                    seconds=elapsed,
                    x=x.tolist(),
                    y=y.tolist(),
                    q=q.tolist(),
                    t=t.tolist(),
                    ids=ids.tolist(),
                    table=table.tolist(),
                    models={},
                )
                cache = {}
                for policy, offset in (
                    ("auto", cut),
                    ("full", 0),
                    ("last48", 48),
                    ("known", start),
                ):
                    if offset not in cache:
                        cache[offset] = readout(
                            x[offset:],
                            y[offset:],
                            q,
                            t,
                            ids[:4],
                            {**ms, "bayes-0": bayes},
                        )
                    for name, cell in cache[offset].items():
                        label = policy + ("Bayes" if name == "bayes-0" else "")
                        row["models"][label + "-" + name.split("-")[1]] = cell
                fp.write(json.dumps(row, allow_nan=False) + "\n")
                runs[kind].append(row)
    check(pre == {k: digest(m) for k, m in ms.items()}, "mutation")
    result = {}
    delta = {}
    for kind, rows in runs.items():
        scores = aggregate(rows)
        delta[kind] = {
            k: series(rows, "auto", "direct") - series(rows, k, "direct")
            for k in scores
        }
        result[kind] = dict(
            all=scores,
            detected=sum(v["chosen"] != 0 for v in rows),
            exact=sum(v["chosen"] == v["actual"] for v in rows),
            mean_ms=1000 * sum(v["seconds"] for v in rows) / len(rows),
            contrasts={k: interval(v) for k, v in delta[kind].items()},
        )
    result["paired"] = {
        k: interval((v + delta["changed"][k]) / 2) for k, v in delta["stable"].items()
    }
    save(root / "boundary.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.root)
