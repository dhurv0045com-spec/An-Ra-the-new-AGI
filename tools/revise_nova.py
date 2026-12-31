"""DIA-60B. Evaluate the preregistered two-proposal correction on untouched seeds."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.nova.engine import Explorer, repair
from tools.audit_nova import compare, metrics, require
from tools.run_united42 import save
from tools.study_nova import PANELS, draw, scalar, score, truth
from tools.train_nova import digest, load


def trial(model, seed, kind, d):
    r = np.random.default_rng(seed)
    ids = r.choice(d, 6, replace=False)
    used = set()
    x = draw(r, d, 48, used, ids[:2] if kind == "confounded" else None)
    noise = {"noise": 0.15, "heavy": 0.30}.get(kind, 0)
    y = truth(x, kind, ids) ^ (r.random(48) < noise)
    programs = {}
    logs = {}
    for name, policy in [("nova", model), ("symbolic", None), ("random", model)]:
        g = np.random.default_rng(seed + 40000000)

        def ask(row, g=g):
            used.add(tuple(row))
            return int(truth(row[None], kind, ids)[0]) ^ int(g.random() < noise)

        hard, trace = Explorer(policy).research(
            x, y, ask, 12, "random" if name == "random" else "active", seed
        )
        require(len(trace["purchases"]) == 12, "budget")
        revised, free, cost = repair(policy, x, y, hard, trace)
        programs[name] = revised
        if name != "random":
            programs[name + "_hard"] = hard
            programs[name + "_free"] = free
        logs[name] = {**trace, **cost}
    q = draw(r, d, 64, used)
    t = np.array([scalar(row, kind, ids) for row in q])
    pred = {k: v.run(q) for k, v in programs.items()}
    for k, p in programs.items():
        require(
            [
                p.values[sum(int(row[j]) << i for i, j in enumerate(p.wires))]
                for row in q
            ]
            == pred[k].tolist(),
            "replay",
        )
    row = {k: score(t, v) for k, v in pred.items()}
    return row, {
        "seed": seed,
        "kind": kind,
        "ids": ids.tolist(),
        "support": [x.tolist(), y.tolist()],
        "q": q.tolist(),
        "truth": t.tolist(),
        "logs": logs,
        "programs": {k: p.export() for k, p in programs.items()},
    }


def run(root):
    torch.set_num_threads(1)
    model = load(root / "small-561/step-600.pt")
    pre = digest(model)
    out = {"panels": {}, "seeds": [60911, 60913]}
    allrows = []
    clean = []
    for j, (kind, d) in enumerate({**PANELS, "heavy": 16}.items()):
        rows = []
        receipts = []
        for s in out["seeds"]:
            for i in range(16):
                row, r = trial(model, s * 10000 + 100 * j + i, kind, d)
                rows.append(row)
                receipts.append(r)
        save(root / f"repair-{kind}.json", receipts)
        allrows.extend(rows)
        if kind not in ("noise", "heavy"):
            clean.extend(rows)
        out["panels"][kind] = {
            "scores": metrics(rows),
            "effect": compare(rows, "nova", "nova_hard"),
            "fallback": sum(r["logs"]["nova"]["use_free"] for r in receipts),
        }
        print(kind, out["panels"][kind]["effect"]["pp"], flush=True)
    require(pre == digest(model), "mutation")
    out.update(
        scores=metrics(allrows),
        clean=compare(clean, "nova", "nova_hard"),
        vs_symbolic=compare(allrows, "nova", "symbolic"),
        vs_random=compare(allrows, "nova", "random"),
        tasks=len(allrows),
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    save(args.out, run(args.root))
