"""DIA-03B. Cross search intervention with transfer of a probe policy."""

import json
from pathlib import Path
from statistics import mean

from .arena import acquire, meter, mismatch, outside, random_world
from .loom import Loom, request
from .loops import stress


def screen(seed):
    m = Loom()
    edu = [meter(i, phase=i // 2) for i in (2, 3, 4, 5)]
    if seed % 2:
        edu.reverse()
    education = [
        acquire(m, world, seed * 10 + i, budget=128, ask=stress)
        for i, world in enumerate(edu)
    ]
    frozen = m.dump()
    tests = {
        "period": meter(7, 0, "xy", 2),
        "reversed": meter(7, 1, "xy", 2),
        "random": random_world(seed * 29, 7),
    }
    rows = {}
    for task, world in tests.items():
        rows[task] = {"witness": outside(m.bank, world), "probes": {}}
        for mode in ("transfer", "reset", "fixed", "scrambled"):
            for policy, ask in (("random", request), ("stress", stress)):
                fork = Loom.restore(frozen)
                stats = acquire(fork, world, seed * 100, mode, 128, ask=ask)
                stats["old_exact"] = sum(
                    mismatch(a, b) is None for a, b in zip(edu, fork.bank)
                )
                rows[task]["probes"][mode + "_" + policy] = stats
    return {
        "seed": seed,
        "education": education,
        "policy": dict(m.policy),
        "rows": rows,
    }


def compact(rows):
    summary = {}
    for name, task in rows[0]["rows"].items():
        summary[name] = {}
        for policy in task["probes"]:
            data = [r["rows"][name]["probes"][policy] for r in rows]
            summary[name][policy] = {
                "exact": sum(x["exact"] for x in data),
                "capped": mean(x["first"] or 128 for x in data),
                "symbols": mean(x["symbols"] for x in data),
            }
    return summary


if __name__ == "__main__":
    import sys

    data = [screen(seed) for seed in range(31, 41)]
    out = compact(data)
    print(out)
    Path(sys.argv[1]).write_text(json.dumps({"summary": out, "rows": data}))
