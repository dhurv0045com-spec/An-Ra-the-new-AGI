"""DIA-04 crossover. Change prior education, hold every later lesson fixed."""

import json
import sys
from pathlib import Path

from .arena import acquire
from .loom import Loom
from .loops import stress
from .probes import patterns
from .transfer import suffix, trial


# Matched lengths across four families. Only the judge knows the generating strings.
def target(index, n, flip):
    a, b = "sr" if flip else "rs"
    return [
        a * (n - 1) + b,
        a * (n - 2) + b + b,
        (a + b) * ((n + 1) // 2),
        a * (n - 2) + b + a,
    ][index][:n]


def school(index, seed):
    mind = Loom()
    correct = 0
    for i, n in enumerate((3, 4, 5, 5)):
        world = suffix(target(index, n, False))
        record = acquire(mind, world, seed * 10 + i, budget=128, ask=stress)
        correct += int(record["exact"])
    return mind.dump(), {"exact": correct, "edits": patterns(mind.policy, "rs")}


def crossover(seed):
    histories, summary = zip(*(school(k, seed) for k in range(4)))
    # Give the fixed competitor both unary orientations regardless of history.
    fixed = Loom()
    fixed.policy.update({"1": 1, "01": 1})
    rows = []
    n = 6 + (seed - 211) // 4
    flip = seed % 2
    for i in range(4):
        word = target(i, n, flip)
        w = suffix(word)
        tests = {
            f"prior{k}": trial(start, w, seed * 100, "adaptive")
            for k, start in enumerate(histories)
        }
        tests["pair"] = trial(fixed.dump(), w, seed * 100, "adaptive")
        tests["fresh"] = trial(Loom().dump(), w, seed * 100, "fresh")
        tests["static"] = trial(histories[i], w, seed * 100, "static")
        rows.append({"family": i, "word": word, "tests": tests})
    return {"seed": seed, "histories": summary, "rows": rows}


def results(rows):
    def arm(k, tests):
        return {
            "exact": [sum(col) for col in zip(*(t["exact"] for t in tests))],
            "wrong": sum(t["committed"] and not t["exact"][-1] for t in tests),
            "mean_symbols": round(sum(t["symbols"] for t in tests) / len(tests), 1),
        }

    report = {}
    for i in range(4):
        tests = [r["rows"][i]["tests"] for r in rows]
        report[i] = {k: arm(k, [t[k] for t in tests]) for k in tests[0]}
    return report


if __name__ == "__main__":
    rows = [crossover(seed) for seed in range(211, 223)]
    summary = results(rows)
    for i, arms in summary.items():
        print(i, {k: v["exact"] for k, v in arms.items()})
    print(rows[0]["histories"])
    Path(sys.argv[1]).write_text(
        json.dumps({"summary": summary, "rows": rows}), encoding="utf8"
    )
