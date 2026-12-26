"""DIA-04. CPU screen and new-family test of transferred questions on finite worlds."""

import json
import sys
from pathlib import Path
from statistics import mean

from .arena import acquire, machine, meter, mismatch, random_world, value
from .loom import Loom, digest, run, teach
from .loops import stress
from .probes import begin, probe

ARMS = ("transfer", "reset", "fresh", "uniform", "static", "adaptive")
LIMITS = ((64, 480), (96, 768), (128, 1024))


def lock(n, flip):
    """A read succeeds only at the exact length. Waiting too long spoils it."""
    rows = []
    for i in range(n + 3):
        press = 1 if i == n + 2 else min(i + 1, n + 1)
        read = n + 2 if i == n else 0
        rows.append([press, read][:: 1 - 2 * flip])
    return machine(rows, "0" * (n + 2) + "1", "pq")


def suffix(word):
    """Match a possibly overlapping string anywhere at the end."""
    rows = []
    for i in range(len(word) + 1):
        rows.append(
            [
                max(
                    j for j in range(len(word) + 1) if (word[:i] + c).endswith(word[:j])
                )
                for c in "rs"
            ]
        )
    return machine(rows, "0" * len(word) + "1", "rs")


def educate(seed):
    m = Loom()
    tasks = [meter(i, phase=i // 2) for i in (2, 3, 4, 5)]
    if seed % 2:
        tasks.reverse()
    history = [
        acquire(m, w, seed * 10 + i, budget=128, ask=stress)
        for i, w in enumerate(tasks)
    ]
    return m.dump(), sum(h["exact"] for h in history)


def assess(job, world):
    p = job["candidate"]
    ok = p and all(run(p, w) == y for w, y in job["seen"].items())
    return bool(ok and mismatch(p, world) is None)


def trial(checkpoint, world, seed, mode, *, strategy=None):
    m = Loom.restore(checkpoint)
    before = digest(m.bank)
    if strategy is not None:
        setup, ask = strategy
        setup(m, world["alphabet"], seed)
    elif mode in ("transfer", "reset"):
        m.start(world["alphabet"], seed, mode)
        ask = stress
    else:
        begin(m, world["alphabet"], seed, mode)
        ask = probe
    scores = []
    j = m.live
    restored = False
    for labels, symbols in LIMITS:
        while True:
            w = ask(j)
            if j["queries"] >= labels or j["cost"] + len(w) > symbols:
                break
            if not restored and j["queries"] >= 32:
                m = Loom.restore(m.dump())
                j = m.live
                assert ask(j) == w
                restored = True
            assert w not in j["seen"]
            teach(j, value(world, w))
        scores.append(assess(j, world))
    p = j["candidate"]
    final = bool(p and all(run(p, w) == y for w, y in j["seen"].items()))
    if final:
        m.commit()
        m = Loom.restore(m.dump())
        assert digest(m.bank[:-1]) == before
        assert (mismatch(m.bank[-1], world) is None) == scores[-1]
    else:
        assert not scores[-1]
    return {
        "exact": scores,
        "labels": j["queries"],
        "symbols": j["cost"],
        "committed": final,
        "trace": digest(list(j["seen"].items()))[:16],
    }


def cases(seed, stage):
    if stage == "replay":
        return {
            "same": meter(7, 0, "xy", 2),
            "swap": meter(7, 1, "xy", 2),
            "random": random_world(seed * 29, 7),
        }
    n = 6 + ((seed - 101) // 2) % 3
    flip = seed % 2
    phase = (seed // 6 + 1) % n
    import random

    rng = random.Random(41 * seed)
    return {
        "varied": meter(n, flip, "ab", phase),
        "lock": lock(n - 2, flip),
        "suffix": suffix("".join(rng.choices("rs", k=n))),
        "random": random_world(seed * 29, 7),
    }


def summarize(rows):
    by_task = {}
    for task in rows[0]["tasks"]:
        by_task[task] = {}
        for mode in ARMS:
            tests = [r["tasks"][task][mode] for r in rows]
            by_task[task][mode] = {
                "exact": [sum(col) for col in zip(*(r["exact"] for r in tests))],
                "mean_labels": round(mean(t["labels"] for t in tests), 2),
                "mean_symbols": round(mean(t["symbols"] for t in tests), 2),
                "wrong_commit": sum(
                    t["committed"] and not t["exact"][-1] for t in tests
                ),
                "abstain": sum(not t["committed"] for t in tests),
            }
    return by_task


def study(stage):
    if stage not in ("replay", "new"):
        raise ValueError(stage)
    seeds = range(31, 41) if stage == "replay" else range(101, 125)
    rows = []
    for seed in seeds:
        start, correct = educate(seed)
        tasks = {}
        for task, w in cases(seed, stage).items():
            tasks[task] = {mode: trial(start, w, seed * 100, mode) for mode in ARMS}
        rows.append({"seed": seed, "education_exact": correct, "tasks": tasks})
    report = summarize(rows)
    for k, v in report.items():
        print(k, {name: r["exact"] for name, r in v.items()}, flush=True)
    return {"stage": stage, "limits": LIMITS, "summary": report, "rows": rows}


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(study(sys.argv[1])), encoding="utf8")
