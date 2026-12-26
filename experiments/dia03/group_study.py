"""DIA-09B. Remove length and count as cues, keep the teacher interface."""

import json
import random
import sys
from pathlib import Path

from .grouping import Grouping
from .selector_study import summarize
from .trust_study import lesson, sequence

MODES = ("cold", "single", "unsplit", "group")


def run(seed, condition, shared=False):
    rng = random.Random(seed * 319)
    orders = [rng.sample(range(8), 8) for _ in range(2)]
    labels = [0, 1] * 8
    rng.shuffle(labels)

    if condition == "three":
        orders.append(rng.sample(range(8), 8))
        labels = [i % 3 for i in range(16)]
        rng.shuffle(labels)

    def transform(i, w):
        if condition in ("mixed", "three"):
            order = orders[labels[i]]
        elif condition == "fixed":
            order = orders[0]
        elif condition == "unrelated":
            order = rng.sample(range(8), 8)
        else:
            raise ValueError(condition)
        return "".join(w[j] for j in order)

    modes = ("unsplit", "group") if shared else MODES
    memories = {k: Grouping() for k in modes}
    rows = []
    for i, (_, start, teacher) in enumerate(sequence(seed, transform=transform)):
        trials = {}
        for name, m in memories.items():
            trials[name] = lesson(start, teacher, seed * 100 + i, name, m)
            memories[name] = Grouping(json.loads(json.dumps(m.examples)))
        if shared:
            # Both next trials use only the unsplit history. Discard the other arm's update.
            memories["group"] = Grouping(
                json.loads(json.dumps(memories["unsplit"].examples))
            )
        rows.append({"seed": seed, "i": i, "trials": trials})
    return rows


def study(start, count, condition, shared=False):
    rows = []
    for seed in range(start, start + count):
        rows.extend(run(seed, condition, shared))
        print(seed, flush=True)
    scores = {
        k: summarize(v, tuple(rows[0]["trials"]))
        for k, v in [
            ("all", rows),
            ("early", [r for r in rows if r["i"] < 8]),
            ("late", [r for r in rows if r["i"] >= 8]),
        ]
    }
    print(
        condition,
        {
            k: [(name, r["exact"]) for name, r in arms.items()]
            for k, arms in scores.items()
        },
    )
    return {"start": start, "count": count, "condition": condition, "scores": scores}


if __name__ == "__main__":
    result = study(
        int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], "--shared" in sys.argv
    )
    result["shared"] = "--shared" in sys.argv
    Path(sys.argv[4]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
