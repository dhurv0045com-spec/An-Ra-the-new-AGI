"""Standalone CPU rescore of the complete DIA-63 receipts without model imports."""

import argparse
import json
from collections import Counter
from pathlib import Path


def target(x, kind, idx):
    a, b, c, d, e, f = [x[j] for j in idx]
    if kind == "branch":
        return b if a else c
    if kind == "parity":
        return (a + b + c) % 2
    if kind == "parity4":
        return (a + b + c + d) % 2
    if kind == "confounded":
        return a
    if kind == "cascade":
        return (c if b else d) if a else (b if e else f)
    if kind == "major_pairs":
        return int(sum((a != b, c != d, e != f)) >= 2)
    if kind not in ("reuse", "reuse16", "noise", "heavy", "wide"):
        raise ValueError(kind)
    return int((a != b) and (a or c))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root, metrics):
    totals = {}
    seeds = set()
    for kind in metrics["panels"]:
        rows = json.loads((root / f"system-{kind}.json").read_text())
        check(len(rows) == 16, "panel length")
        for r in rows:
            check(r["seed"] not in seeds, "duplicate seed")
            seeds.add(r["seed"])
            q = list(map(tuple, r["q"]))
            truth = [target(row, kind, r["ids"]) for row in q]
            check(
                len(set(q)) == len(q) == 64 and truth == r["truth"],
                "independent labels",
            )
            initial = set(map(tuple, r["x"]))
            passive = set(map(tuple, r["passive"][0]))
            check(
                len(initial) == 48 and len(passive) == 24 and not passive & initial,
                "experience",
            )
            seen = initial | passive
            for k, trace in r["traces"].items():
                paid = {tuple(x) for x, y in trace["purchases"]}
                val = set(map(tuple, trace["validation"][0]))
                check(
                    len(paid) == len(val) == 12
                    and not paid & initial
                    and not val & (initial | paid),
                    "paid experience",
                )
                seen |= paid | val
                p = r["states"][k]["programs"][0]

                def execute(row, p=p):
                    idx = sum(row[j] * (2**i) for i, j in enumerate(p["wires"]))
                    return p["values"][idx]

                check([execute(row) for row in q] == r["pred"][k], "rule replay")
            check(not set(q) & seen, "evaluation leakage")
            for k, pred in r["pred"].items():
                z = totals.setdefault(k, Counter())
                ok = 0
                for t, p in zip(truth, pred, strict=True):
                    check(0 <= p <= 1, "bad score")
                    correct = (p >= 0.5) == t
                    ok += correct
                    z["squared"] += (p - t) ** 2
                    if min(p, 1 - p) <= 0.18:
                        z["answered"] += 1
                        z["accepted_errors"] += not correct
                z["correct"] += ok
                z["exact"] += ok == 64
    check(len(seeds) == metrics["tasks"] == 176, "incomplete run")
    check(set(totals) == set(metrics["scores"]), "incomplete arms")
    for k, z in totals.items():
        for name in ["correct", "exact", "answered", "accepted_errors"]:
            check(z[name] == metrics["scores"][k][name], "metric mismatch")
        check(
            round(z["squared"] / (len(seeds) * 64), 5) == metrics["scores"][k]["brier"],
            "calibration mismatch",
        )
    print("DIA-63 replay passed", len(seeds), "tasks", len(totals), "arms")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("metrics", type=Path)
    args = p.parse_args()
    verify(args.root, json.loads(args.metrics.read_text()))
