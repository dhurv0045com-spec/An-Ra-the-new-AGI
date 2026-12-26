"""Stress candidate programs on fresh lengths and paired changes of order."""

import itertools
import json
import random
from pathlib import Path

from .loom import Loom
from .workshop import predict, teach_binary


def labels(i, x):
    if i == 0:
        return x.count("u") == x.count("v")
    if i == 1:
        return x.count("v") == 2 * x.count("u") + 1
    if i == 2:
        return sum(a == b == "u" for a, b in itertools.pairwise(x)) == sum(
            a == b == "v" for a, b in itertools.pairwise(x)
        )
    if i == 3:
        return x == "v" * x.count("v") + "u" * x.count("v")
    if i == 4:
        return x == x[::-1]
    raise ValueError(i)


def holdout(i, seed):
    rng = random.Random(seed + 500)
    cases = []
    for j in range(24):
        n = rng.randint(14, 45)
        word = "v" * (n if i != 1 else 2 * n + 1) + "u" * n
        if i in (0, 1):
            word = "".join(rng.sample(word, len(word)))
        if i == 4:
            half = "".join(rng.choices("uv", k=n))
            word = half + half[::-1]
        edits = [word + "v", "u" + word, "v" + word, word[::-1]]
        wrong = next(v for v in edits if not labels(i, v))
        assert labels(i, word) and len(wrong) > 12
        cases.extend([word, wrong])
    return cases


def study(seed, active):
    mind = Loom()
    rows = []
    saved = []
    for i in range(5):
        seen = set()

        def feedback(x, seen=seen, i=i):
            seen.add(x)
            return labels(i, x)

        info = teach_binary(mind, "uv", feedback, 64, seed + 100 * i, ask=active)
        words = holdout(i, seed)
        assert seen.isdisjoint(words)

        def score(program, words=words, i=i):
            return (
                sum(predict(program, w) == labels(i, w) for w in words) / len(words)
                if program
                else None
            )

        rows.append(
            {
                "case": i,
                "max_support": max(map(len, seen)),
                "min_test": min(map(len, words)),
                "labels": info["labels"],
                "symbols": info["symbols"],
                "probes": info["redirected"],
                "state": score(info["state_only"]),
                "accuracy": score(info["program"]),
                "program": info["program"],
            }
        )
        if info["program"]:
            saved.append((i, words))
        mind = Loom.restore(mind.dump())
    for program, (i, words) in zip(mind.bank, saved):
        rows[i]["delayed"] = sum(
            predict(program, w) == labels(i, w) for w in words
        ) / len(words)
        assert rows[i]["delayed"] == rows[i]["accuracy"]
    return {
        "rows": rows,
        "seed": seed,
        "active": active,
        "bytes": len(mind.dump().encode()),
    }


if __name__ == "__main__":
    import sys

    runs = [study(seed, active) for seed in range(71, 81) for active in (False, True)]
    Path(sys.argv[1]).write_text(json.dumps(runs))
    for i in range(5):
        for a in (False, True):
            cases = [r["rows"][i] for r in runs if r["active"] == a]
            print(i, a, [c["accuracy"] for c in cases], [c["state"] for c in cases])
