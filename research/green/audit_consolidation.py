"""Verify the trial matrix and reproduce pooled counts from per-seed rows."""

import csv, json, sys
from collections import Counter
from itertools import product
from pathlib import Path


def audit(source, destination):
    rows = json.loads(Path(source).read_text())
    cases = ("distinct", "shared", "noisy", "overload")
    modes = ("protected", "fifo", "early", "merge", "elastic")
    seeds = (1409, 1423, 1427, 1429, 1433, 1439, 1447, 1451)
    index = {(r["case"], r["mode"], r["seed"]): r for r in rows}
    if len(index) != len(rows) or set(index) != set(product(cases, modes, seeds)):
        raise ValueError("Missing, duplicate or unexpected trial")
    fields = "exact total abstain wrong checks lost changed since_merge correct_since_merge queries".split()
    with open(destination, "w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["case", "mode", *fields, "max_bytes", "max_routes"])
        for case, mode in product(cases, modes):
            group = [index[case, mode, s] for s in seeds]
            pooled = Counter()
            for r in group:
                c = Counter(r["counts"])
                if (
                    r["bytes"] > 14336
                    or c["total"] != sum(c[k] for k in ("exact", "abstain", "wrong"))
                    or c["total"]
                    != dict(distinct=128, shared=160, noisy=128, overload=256)[case]
                    or not 0 <= c["lost"] <= c["checks"]
                    or (mode != "fifo" and (c["lost"] or c["changed"]))
                    or c["correct_since_merge"] > c["since_merge"]
                ):
                    raise ValueError(r)
                pooled.update(c)
            writer.writerow(
                [
                    case,
                    mode,
                    *[pooled[k] for k in fields],
                    max(r["bytes"] for r in group),
                    max(r["occupied"][0] for r in group),
                ]
            )


if __name__ == "__main__":
    audit(*sys.argv[1:])
