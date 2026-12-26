"""Unmarked mixed histories. No target family is passed to the learner."""

import json
import random
import sys
from pathlib import Path

from .analogy import ask_analogy, contrast, extend, prepare
from .arena import acquire
from .crossover import school, target
from .loom import Loom
from .loops import stress
from .transfer import suffix, trial


def combine(histories, seed):
    m = Loom()
    pairs = []
    for history in histories:
        old = Loom.restore(history)
        m.policy.update(old.policy)
        pairs.extend(zip(old.bank, old.journal, strict=True))
    random.Random(seed).shuffle(pairs)
    for p, j in pairs:
        m.bank.append(p)
        m.journal.append(j)
    return m.dump()


def permuted(mind, alphabet, seed):
    rng = random.Random(seed)
    words = []
    for p in mind.bank:
        w = contrast(p)
        if w:
            words.append("".join(rng.sample(w, len(w))))
    mind.start(alphabet, seed, "reset")
    mind.live["analogies"] = extend(words, alphabet)


def curricula(seed, kind):
    if kind == "prior":
        starts = [school(i, seed)[0] for i in range(4)]
        return combine(starts, seed), [
            target(i, 6 + (seed - 211) // 4, seed % 2) for i in range(4)
        ]
    # Private random insertions. No generator inputs enter acquisition.
    rng = random.Random(seed)
    words = set()
    while len(words) < 4:
        base = "".join(rng.choices("rs", k=3))
        where = rng.randrange(4)
        words.add((base, where, rng.choice("rs")))

    def grow(rule, k):
        a, j, c = rule
        return a[:j] + c * k + a[j:]

    data = sorted(words)
    lessons = [grow(rule, k) for rule in data for k in range(3)]
    rng.shuffle(lessons)
    m = Loom()
    for i, w in enumerate(lessons):
        acquire(m, suffix(w), seed * 10 + i, budget=128, ask=stress)
    targets = [grow(rule, rng.randrange(3, 6)) for rule in data]
    targets = [
        w if rng.randrange(2) else w.translate(str.maketrans("rs", "sr"))
        for w in targets
    ]
    return m.dump(), targets


def batch(seed, kind):
    checkpoint, targets = curricula(seed, kind)
    old = Loom.restore(checkpoint)
    prepare(old, "rs", seed * 100)
    queue = old.live["analogies"]
    rows = []
    rng = random.Random(77 * seed)
    # Matched length independent controls, which can occasionally share structure.
    for i, original in enumerate(targets):
        for test, word in [
            ("related", original),
            ("independent", "".join(rng.choices("rs", k=len(original)))),
        ]:
            w = suffix(word)
            record = {}
            for arm, method in [
                ("adaptive", None),
                ("fresh", None),
                ("analogy", (prepare, ask_analogy)),
                ("permuted", (permuted, ask_analogy)),
            ]:
                record[arm] = trial(checkpoint, w, seed * 100, arm, strategy=method)
            rows.append(
                {
                    "index": i,
                    "group": test,
                    "word": word,
                    "rank": queue.index(word) + 1 if word in queue else None,
                    "tests": record,
                }
            )
    return {"seed": seed, "bank": len(old.bank), "rows": rows}


def aggregate(data):
    report = {}
    for group in ("related", "independent"):
        rows = [r for row in data for r in row["rows"] if r["group"] == group]
        scores = {}
        for k in rows[0]["tests"]:
            arms = [r["tests"][k] for r in rows]
            scores[k] = {
                "exact": [sum(col) for col in zip(*(t["exact"] for t in arms))],
                "wrong": sum(t["committed"] and not t["exact"][-1] for t in arms),
            }
        report[group] = {
            "distinct": len({r["word"] for r in rows}),
            "n": len(rows),
            "in_queue": sum(r["rank"] is not None for r in rows),
            "scores": scores,
        }
    return report


if __name__ == "__main__":
    out = {}
    for kind, seeds in [("prior", range(211, 223)), ("generated", range(311, 323))]:
        rows = [batch(seed, kind) for seed in seeds]
        out[kind] = {"summary": aggregate(rows), "data": rows}
        print(kind, aggregate(rows), flush=True)
        Path(sys.argv[1]).write_text(json.dumps(out), encoding="utf8")
