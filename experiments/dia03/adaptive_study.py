"""Compare a fixed two-group limit with adaptive grouping on paired streams."""

import json
import random
import sys
from pathlib import Path

from .adaptive_groups import AdaptiveGroups
from .selector_study import summarize
from .trust_study import lesson, sequence


def run(seed, condition):
    rng = random.Random(73 * seed)
    orders = [rng.sample(range(8), 8) for _ in range(3)]
    k = {"one": 1, "noise": 1, "two": 2, "three": 3, "random": 1}[condition]
    assignments = [i % k for i in range(16)]
    rng.shuffle(assignments)

    def transform(i, w):
        order = orders[assignments[i]]
        if condition == "random" or (condition == "noise" and i == 5):
            order = rng.sample(range(8), 8)
        return "".join(w[j] for j in order)

    memories = {mode: AdaptiveGroups() for mode in ("group", "adaptive")}
    rows = []
    for i, (_, checkpoint, teacher) in enumerate(sequence(seed, transform=transform)):
        trials = {}
        for mode, memory in memories.items():
            trials[mode] = lesson(checkpoint, teacher, seed * 100 + i, mode, memory)
            trials[mode]["groups"] = getattr(memory, "best_count", None)
            memories[mode] = AdaptiveGroups(json.loads(json.dumps(memory.examples)))
        rows.append({"trials": trials, "index": i})
    return rows


def study(start, count, condition):
    rows = []
    for seed in range(start, start + count):
        rows.extend(run(seed, condition))
    modes = ("group", "adaptive")
    result = {
        "start": start,
        "count": count,
        "condition": condition,
        "all": summarize(rows, modes),
        "late": summarize([r for r in rows if r["index"] >= 8], modes),
        "preferred_counts": [r["trials"]["adaptive"]["groups"] for r in rows],
    }
    print(condition, {k: v["exact"] for k, v in result["all"].items()}, flush=True)
    return result


if __name__ == "__main__":
    reports = []
    for i, (name, n) in enumerate(
        [("three", 6), ("two", 3), ("one", 3), ("noise", 3), ("random", 3)]
    ):
        reports.append(study(2901 + 100 * i, n, name))
        Path(sys.argv[1]).write_text(
            json.dumps(reports, indent=2) + "\n", encoding="utf8"
        )
