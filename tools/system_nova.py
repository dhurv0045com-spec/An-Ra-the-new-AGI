"""DIA-63. Exercise the deployment interface and reload every emitted rule."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.nova.agent import Agent
from experiments.nova.engine import induce
from tools.admit_nova import signal
from tools.audit_nova import compare, metrics, require
from tools.run_united42 import save
from tools.study_nova import PANELS, draw, score
from tools.train_nova import digest, load


def run(root):
    torch.set_num_threads(1)
    models = {
        "demo": load(root / "small-561/step-600.pt"),
        "moments": load(root / "expanded/moments-561/step-300.pt"),
        "symbolic": None,
    }
    pre = {k: digest(m) for k, m in models.items() if m is not None}
    rows = []
    out = {"panels": {}, "seeds": [63911, 63913]}
    for i, (kind, d) in enumerate(
        {**PANELS, "major_pairs": 16, "parity4": 16, "heavy": 16}.items()
    ):
        raw = []
        tests = []
        for b in out["seeds"]:
            for j in range(8):
                seed = b * 10000 + 100 * i + j
                rng = np.random.default_rng(seed)
                ids = rng.choice(d, 6, replace=False)
                used = set()
                r = {"noise": 0.15, "heavy": 0.30}.get(kind, 0)
                x = draw(rng, d, 48, used, ids[:2] if kind == "confounded" else None)
                y = signal(x, kind, ids) ^ (rng.random(48) < r)
                # Public support is held fixed. Hidden evaluation queries arrive after all purchases.
                states = {}
                traces = {}
                for k, m in models.items():
                    g = np.random.default_rng(seed + 70000000)
                    a = Agent(m)
                    observations = set(map(tuple, x))

                    def ask(
                        row,
                        g=g,
                        observations=observations,
                        used=used,
                        kind=kind,
                        ids=ids,
                        r=r,
                    ):
                        observations.add(tuple(row))
                        used.add(tuple(row))
                        return int(signal(row[None], kind, ids)[0]) ^ int(
                            g.random() < r
                        )

                    audit_log = []

                    def audit(
                        g=g,
                        observations=observations,
                        used=used,
                        d=d,
                        kind=kind,
                        ids=ids,
                        r=r,
                        store=audit_log,
                    ):
                        z = draw(g, d, 12, observations)
                        used.update(map(tuple, z))
                        v = signal(z, kind, ids) ^ (g.random(12) < r)
                        store.extend([z.tolist(), v.tolist()])
                        return z, v

                    trace = a.discover(x, y, ask, audit, budget=12, seed=seed)
                    require(len(trace["purchases"]) == 12, "cost")
                    traces[k] = {**trace, "validation": audit_log}
                    states[k] = a.state()
                # Extra random examples and budget control use only the original support as exclusions.
                seen = set(map(tuple, x))
                extra = draw(rng, d, 24, seen)
                used.update(seen)
                labels = signal(extra, kind, ids) ^ (rng.random(24) < r)
                p = induce(np.vstack((x, extra)), np.r_[y, labels], models["demo"])
                no = induce(x, y, models["demo"])
                q = draw(rng, d, 64, used)
                t = signal(q, kind, ids)
                pred = {"random72": p.run(q), "initial": no.run(q)}
                for k, m in models.items():
                    restored = Agent.restore(m, json.loads(json.dumps(states[k])))
                    info = restored.act(q)
                    pred[k] = restored.bank[0].run(q)
                    require(
                        info["answer"] == (pred[k] >= 0.5).astype(int).tolist(),
                        "decision",
                    )
                    require(
                        info["check"]
                        == (np.minimum(pred[k], 1 - pred[k]) > 0.18).tolist(),
                        "risk",
                    )
                tests.append({k: score(t, v) for k, v in pred.items()})
                raw.append(
                    {
                        "seed": seed,
                        "ids": ids.tolist(),
                        "x": x.tolist(),
                        "y": y.tolist(),
                        "states": states,
                        "passive": [extra.tolist(), labels.tolist()],
                        "traces": traces,
                        "q": q.tolist(),
                        "truth": t.tolist(),
                        "pred": {k: v.tolist() for k, v in pred.items()},
                    }
                )
        rows += tests
        save(root / f"system-{kind}.json", raw)
        out["panels"][kind] = metrics(tests)
        print(kind, flush=True)
    require(
        pre == {k: digest(m) for k, m in models.items() if m is not None}, "mutation"
    )
    out.update(
        tasks=len(rows),
        scores=metrics(rows),
        comparisons={
            k: compare(rows, "demo", k)
            for k in ("symbolic", "moments", "random72", "initial")
        },
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    save(args.out, run(args.root))
