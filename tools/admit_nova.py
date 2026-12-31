"""DIA-62. Frozen comparison of neural promotion policies."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.nova.admission import challenge
from experiments.nova.engine import Program, induce
from tools.audit_nova import compare, metrics, require
from tools.grow_nova import ARMS
from tools.run_united42 import save
from tools.study_nova import PANELS, draw, score, truth
from tools.train_nova import SEEDS, digest, load


def signal(x, kind, ids):
    a, b, c, d, e, f = x[:, ids].T
    if kind == "major_pairs":
        return (a ^ b) + (c ^ d) + (e ^ f) >= 2
    if kind == "parity4":
        return a ^ b ^ c ^ d
    if kind == "parity_noise":
        return a ^ b ^ c
    return truth(x, kind, ids)


def run(root):
    torch.set_num_threads(1)
    out = {}
    for s in SEEDS:
        models = {k: load(root / f"expanded/{k}-{s}/step-300.pt") for k in ARMS}
        pre = {k: digest(m) for k, m in models.items()}
        panels = {}
        allrows = []
        for i, (kind, d) in enumerate(
            {**PANELS, "parity_noise": 16, "parity4": 16, "major_pairs": 16}.items()
        ):
            rows = []
            raw = []
            for b in (62911, 62913):
                for j in range(16):
                    seed = b * 10000 + 100 * i + j
                    rng = np.random.default_rng(seed)
                    ids = rng.choice(d, 6, replace=False)
                    used = set()
                    x = draw(
                        rng, d, 48, used, ids[:2] if kind == "confounded" else None
                    )
                    audit = draw(rng, d, 16, used)
                    rate = 0.15 if kind in {"noise", "parity_noise"} else 0
                    y = signal(x, kind, ids) ^ (rng.random(48) < rate)
                    v = signal(audit, kind, ids) ^ (rng.random(16) < rate)
                    records = {}
                    proposals = {
                        "all64": induce(
                            np.vstack([x, audit]), np.r_[y, v], models["base"]
                        )
                    }
                    for name in ("moments", "deep", "both"):
                        chosen, log = challenge(
                            models["base"], models[name], x, y, audit, v
                        )
                        records[name] = log
                        proposals["base"] = Program.restore(log["parent"])
                        proposals[name] = Program.restore(log["candidate"])
                        proposals["safe_" + name] = chosen
                    q = draw(rng, d, 64, used)
                    t = signal(q, kind, ids)
                    results = {}
                    for name, p in proposals.items():
                        pred = p.run(q)
                        require(
                            [
                                p.values[
                                    sum(int(row[z]) << h for h, z in enumerate(p.wires))
                                ]
                                for row in q
                            ]
                            == pred.tolist(),
                            "bad readout",
                        )
                        results[name] = score(t, pred)
                    rows.append(results)
                    raw.append(
                        {
                            "seed": seed,
                            "id": ids.tolist(),
                            "log": records,
                            "audit": [audit.tolist(), v.tolist()],
                            "initial": [x.tolist(), y.tolist()],
                            "q": q.tolist(),
                            "truth": t.tolist(),
                            "scores": results,
                        }
                    )
            save(root / f"admit-{s}-{kind}.json", raw)
            panels[kind] = {
                "metrics": metrics(rows),
                "accepted": {
                    k: sum(r["log"][k]["accept"] for r in raw)
                    for k in ("moments", "deep", "both")
                },
            }
            allrows.extend(rows)
        require(pre == {k: digest(m) for k, m in models.items()}, "mutation")
        tests = {}
        for a, b in (
            ("safe_both", "safe_moments"),
            ("safe_both", "base"),
            ("safe_moments", "base"),
            ("safe_both", "all64"),
            ("safe_deep", "base"),
            ("safe_moments", "all64"),
            ("safe_moments", "moments"),
        ):
            delta = compare(allrows, a, b)
            delta["worst_pp"] = round(
                min(
                    v["metrics"][a]["pct"] - v["metrics"][b]["pct"]
                    for v in panels.values()
                ),
                3,
            )
            tests[a + "-" + b] = delta
        out[s] = {
            "panels": panels,
            "scores": metrics(allrows),
            "comparisons": tests,
            "tasks": len(allrows),
        }
        print(s, tests["safe_both-safe_moments"], flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    save(args.out, run(args.root))
