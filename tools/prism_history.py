"""Separate stale history from sparse current evidence. Uses only frozen predictors."""

import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from experiments.nova.model import Nova
from tools.audit_prism import aggregate, interval, series
from tools.prism_transfer import world, bayes
from tools.study_prism import models, draw, score, wires, check, save, digest


def readout(x, y, q, t, ids, ms):
    a, b, c = [torch.as_tensor(v, dtype=torch.float32)[None] for v in (x, y, q)]
    out = {}
    for name, m in ms.items():
        z = m(a, b)
        p = Nova.predict(a, b, c, z)[0].numpy()
        out[name] = dict(
            scores={"direct": score(t, p)},
            p=p.tolist(),
            top=set(z[0].topk(len(ids)).indices.tolist()) == set(ids),
        )
    return out


@torch.no_grad()
def run(root):
    ms = models(root, ("mirror4",), ())
    before = {k: digest(v) for k, v in ms.items()}
    result = {}
    with gzip.open(root / "mirror" / "cases.jsonl.gz", "rt", encoding="utf8") as fp:
        panel = list(map(json.loads, fp))
    for r in panel:
        ids = r["ids"][:4] if r["kind"] == "fork" else wires(r["kind"], r["ids"])
        r["models"].update(
            readout(
                np.array(r["x"]),
                np.array(r["y"]),
                np.array(r["q"]),
                np.array(r["t"]),
                ids,
                {"bayes-0": bayes},
            )
        )
    result["retrospective"] = dict(
        bayes=aggregate(panel)["bayes"],
        paired=interval(
            series(panel, "mirror4", "direct") - series(panel, "bayes", "direct")
        ),
    )
    records = {}
    with gzip.open(root / "history.jsonl.gz", "wt", encoding="utf8") as fp:
        for sid in range(771000000, 771000048):
            _, q, ids, table, t, _ = world(sid)
            gen = np.random.default_rng(sid + 10000000)
            x = draw(gen, 16, 120, set(map(tuple, q)))
            flip = gen.random(120) < 0.15
            y = table[x[:, ids[:4]] @ [1, 2, 4, 8]] ^ flip
            stale = y.copy()
            stale[:24] = table[x[:24, ids[4:]] @ [1, 2, 4, 8]] ^ flip[:24]
            for n in (24, 48, 96):
                for name, values, start in (
                    ("stale", stale, 0),
                    ("stable", y, 0),
                    ("recent", y, 24),
                ):
                    part = slice(start, 24 + n)
                    data = readout(
                        x[part], values[part], q, t, ids[:4], {**ms, "bayes-0": bayes}
                    )
                    row = dict(
                        sid=sid,
                        n=n,
                        mode=name,
                        models=data,
                        x=x[part].tolist(),
                        y=values[part].tolist(),
                        q=q.tolist(),
                        t=t.tolist(),
                        table=table.tolist(),
                        ids=ids.tolist(),
                    )
                    records.setdefault((n, name), []).append(row)
                    fp.write(json.dumps(row, allow_nan=False) + "\n")
    for n in (24, 48, 96):
        part = result[str(n)] = {
            name: aggregate(records[n, name]) for name in ("stale", "stable", "recent")
        }
        part["recent_minus_stale"] = interval(
            series(records[n, "recent"], "mirror4", "direct")
            - series(records[n, "stale"], "mirror4", "direct")
        )
    check(before == {k: digest(v) for k, v in ms.items()}, "mutation")
    save(root / "history.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.root)
