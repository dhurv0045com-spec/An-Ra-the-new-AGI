"""Verify paid labels against the simulation, and cold-replay DIA-69/69B without weights."""

import argparse
import gzip
import json
from pathlib import Path
import zipfile
from collections import Counter
import numpy as np

from tools.nova_custody import SEEDS, check, write
from tools.nova_receipts import unique, evaluate, fingerprint
from tools.study_nova import draw, score
from tools.verify_nova import target


def verify(r, fresh):
    gen = np.random.default_rng(r["seed"])
    d = len(r["q"][0])
    ids = gen.choice(d, 6, replace=False)
    check(ids.tolist() == r["ids"], "ids")
    seen = set()

    def gold(x):
        return np.array([target(row, r["kind"], ids) for row in x])

    def labeled(data, n, copy=None):
        x = draw(gen, d, n, seen, copy)
        check(
            x.tolist() == data[0]
            and (gold(x) ^ (gen.random(n) < r["rate"])).tolist() == data[1],
            "labels",
        )

    labeled(
        (r["x"], r["y"]) if fresh else r["support"],
        48,
        ids[:2] if r["kind"] == "confounded" else None,
    )
    initial = set(map(bytes, seen))
    if fresh:
        gen.permutation(d)
    flips = np.random.default_rng(r["seed"] + 50000000).random(12) < r["rate"]
    for v in r["rows" if fresh else "receipts"].values():
        rows, answers = zip(*v["questions" if fresh else "purchases"], strict=True)
        unique(rows, 12, initial)
        seen.update(map(tuple, rows))
        check((gold(rows) ^ flips).tolist() == list(answers), "purchases")
    labeled((r["audit"], r["feedback"]) if fresh else r["audit"], 12)
    labeled((r["extra"], r["passive"]) if fresh else r["extra"], 24)
    q = draw(gen, d, 64, seen)
    check(q.tolist() == r["q"] and gold(q).tolist() == r["truth"], "queries")
    if fresh:
        for v in r["rows"].values():
            p = evaluate(v["program"], q)[0]
            check(
                p.tolist() == v["p"] and score(gold(q), p) == v["scores"]["active"],
                "fresh active",
            )
            if "refit" in v["scores"]:
                # Independent scalar implementation including interpolation on empty addresses.
                wires = v["program"]["wires"]

                def key(row):
                    return sum(int(row[j]) << i for i, j in enumerate(wires))

                evidence = (
                    list(zip(r["x"], r["y"], strict=True))
                    + v["questions"]
                    + list(zip(r["audit"], r["feedback"], strict=True))
                )
                count = Counter(key(x) for x, y in evidence)
                pos = Counter(key(x) for x, y in evidence if y)
                table = {k: (pos[k] + 0.5) / (n + 1) for k, n in count.items()}

                def value(k):
                    if k in table:
                        return table[k]
                    best = min((k ^ j).bit_count() for j in table)
                    near = [
                        table[j] for j in sorted(table) if (k ^ j).bit_count() == best
                    ]
                    return 0.5 + 0.5 * (np.mean(near) - 0.5)

                check(
                    score(gold(q), np.array([value(key(x)) for x in q]))
                    == v["scores"]["refit"],
                    "fresh refit",
                )


def run(z, out):
    ids = set()
    for file, n in [("decisions", 80), ("refit", 240)]:
        with gzip.open(out / (file + ".jsonl.gz"), "rt", encoding="utf8") as stream:
            rows = list(map(json.loads, stream))
        check(len(rows) == n, "missing fresh")
        for r in rows:
            verify(r, True)
            check(r["seed"] not in ids, "duplicate fresh")
            ids.add(r["seed"])
    history = {}
    for path in z.namelist():
        if not path.endswith(".json.gz"):
            continue
        train = int(path[5:9])
        for line in gzip.decompress(z.read(path)).splitlines():
            r = json.loads(line)
            verify(r, False)
            check(r["seed"] not in ids, "overlap")
            history[train, r["seed"]] = fingerprint(r["q"])
    tags = np.load(out / "cases.npz")
    s, b, sid = tags["tags"].T[:3]
    same = np.array(
        [history.get((SEEDS[0], i)) == history.get((SEEDS[1], i)) for i in sid]
    )
    table = {"fresh": len(ids), "archived": len(history)}
    for name, w in (("primary", same & (b == 0)), ("follow", same & (b > 0))):
        table[name] = {
            "worlds": int(w.sum() // 2),
            "pct": dict(
                zip(
                    tags["policies"].tolist(),
                    (tags["cases"][w, :, 0].mean(0) * 100 / 64).round(5).tolist(),
                    strict=True,
                )
            ),
        }
    write(out / "recheck.json", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        run(z, args.out)
