"""DIA-09. Evaluate online selection without sharing current outcomes across arms."""

import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

from .selector import Selector
from .trust_study import lesson, sequence

MODES = ("copies", "elastic", "wide", "equal", "select")


def stream(seed, condition):
    rng = random.Random(407 * seed)
    a = rng.sample(range(8), 8)
    b = rng.sample(range(8), 7)
    flip = rng.randrange(7)
    groups = ["preserve", "change"] * 2
    if seed % 2:
        groups.reverse()
    regimes = [k for k in groups for _ in range(4)]
    if condition == "shuffle":
        rng.shuffle(regimes)
    elif condition == "independent":
        regimes = ["random"] * 16
    elif condition != "blocks":
        raise ValueError(condition)

    def transform(i, w):
        if regimes[i] == "random":
            return "".join(rng.choices("rs", k=rng.randrange(7, 9)))
        if regimes[i] == "preserve":
            return "".join(w[k] for k in a)
        return "".join(
            w[k] if j != flip else ("s" if w[k] == "r" else "r")
            for j, k in enumerate(b)
        )

    for i, (_, checkpoint, teacher) in enumerate(sequence(seed, transform=transform)):
        yield regimes[i], checkpoint, teacher


def run(seed, condition, modes):
    memories = {mode: Selector() for mode in modes}
    rows = []
    for i, (regime, snapshot, teacher) in enumerate(stream(seed, condition)):
        trials = {}
        for mode, memory in memories.items():
            ticket = seed * 100 + i
            memory.seed = ticket
            preference = memory.credit[1] - memory.credit[0]
            result = lesson(snapshot, teacher, ticket, mode, memory)
            trials[mode] = {**result, "preference": preference}
            assert not memory.proposals
            memories[mode] = Selector(**json.loads(json.dumps(asdict(memory))))
        rows.append({"seed": seed, "index": i, "regime": regime, "trials": trials})
    return rows


def summarize(rows, modes):
    summary = {}
    for name in modes:
        ts = [r["trials"][name] for r in rows]
        summary[name] = {
            k: sum(t[k] for t in ts) for k in ("exact", "wrong", "labels", "symbols")
        }
        summary[name].update(
            n=len(ts),
            early=sum(0 < (t["hit"] or 0) <= 6 for t in ts),
            outcomes="".join(
                "+" if t["exact"] else "x" if t["wrong"] else "-" for t in ts
            ),
        )
    return summary


def study(start, count, condition, modes=MODES):
    rows = []
    for seed in range(start, start + count):
        rows += run(seed, condition, modes)
        print(seed, flush=True)
    groups = {
        "all": rows,
        "first_half": [r for r in rows if r["index"] < 8],
        "last_half": [r for r in rows if r["index"] >= 8],
    }
    for k in sorted({r["regime"] for r in rows}):
        groups[k] = [r for r in rows if r["regime"] == k]
    for switched in (False, True):
        items = [
            r
            for i, r in enumerate(rows)
            if r["index"] and (rows[i - 1]["regime"] != r["regime"]) == switched
        ]
        if items:
            groups["switch" if switched else "stay"] = items
    report = {k: summarize(items, modes) for k, items in groups.items()}
    print(
        condition,
        {m: (v["exact"], v["early"], v["wrong"]) for m, v in report["all"].items()},
    )
    return {"start": start, "count": count, "condition": condition, "scores": report}


if __name__ == "__main__":
    modes = ("equal", "cover8", "cover9") if "--coverage" in sys.argv else MODES
    if "--confirm" in sys.argv:
        modes = ("copies", "elastic", "equal", "cover8", "cold_cover")
    report = study(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], modes)
    Path(sys.argv[4]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
