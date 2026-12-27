"""DIA-11. Can singleton votes be deferred without losing rare skills?"""

import json
import random
import sys
from pathlib import Path

from .adaptive_groups import AdaptiveGroups
from .selector_study import summarize
from .trust_study import lesson, sequence

MODES = ("adaptive", "provisional")


def schedule(seed, condition):
    rng = random.Random(73 * seed)
    orders = [rng.sample(range(8), 8) for _ in range(3)]
    if condition == "three":
        assignments = [i % 3 for i in range(16)]
        rng.shuffle(assignments)
    else:
        rare = {"once": (5,), "returns": (5, 10, 12, 15)}[condition]
        assignments = [int(i in rare) for i in range(16)]
    return [orders[k] for k in assignments]


def run(seed, condition):
    orders = schedule(seed, condition)

    def transform(i, w):
        return "".join(w[j] for j in orders[i])

    memories = {mode: AdaptiveGroups() for mode in MODES}
    for i, (_, checkpoint, teacher) in enumerate(sequence(seed, transform=transform)):
        trials = {}
        for mode, memory in memories.items():
            result = lesson(checkpoint, teacher, seed * 100 + i, mode, memory)
            trials[mode] = {
                k: result[k] for k in ("hit", "exact", "wrong", "labels", "symbols")
            }
            trials[mode].update(
                groups=getattr(memory, "best_count", None),
                active=getattr(memory, "active_count", None),
            )
            memories[mode] = AdaptiveGroups(json.loads(json.dumps(memory.examples)))
        yield {"seed": seed, "index": i, "trials": trials}


def report(rows):
    stats = summarize(rows, MODES)
    for mode in MODES:
        trials = [row["trials"][mode] for row in rows]
        stats[mode].update(
            hit_cost=sum(t["hit"] or 129 for t in trials),
            multiple=sum((t["active"] or 0) > 1 for t in trials),
            missing=sum(t["active"] is None for t in trials),
        )
    return stats


def study(path):
    panels = {}
    for condition, start in [("three", 3401), ("once", 3501), ("returns", 3501)]:
        rows = []
        for seed in range(start, start + 6):
            rows.extend(run(seed, condition))
            print(condition, seed, flush=True)
        if condition == "returns":
            assert [r for r in rows if r["index"] < 10] == [
                r for r in panels["once"]["rows"] if r["index"] < 10
            ]
        slices = {"all": range(16)}
        if condition == "three":
            slices["late"] = range(8, 16)
        elif condition == "once":
            slices["after"] = range(6, 16)
        else:
            slices.update(first=[10], later=[12, 15], common=[11, 13, 14])
        panels[condition] = {
            "rows": rows,
            "metrics": {
                key: report([r for r in rows if r["index"] in ids])
                for key, ids in slices.items()
            },
        }
        path.write_text(json.dumps(panels, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    study(Path(sys.argv[1]))
