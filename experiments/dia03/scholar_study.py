"""DIA-05. Judge for next-lesson forecasting. All scoring happens after teaching."""

import json
import random
import sys
from itertools import product
from pathlib import Path

from .analogy import contrast
from .apprentice import Apprentice
from .arena import acquire, machine, mismatch, value
from .induce import Boundary, Challenger, Scholar
from .loom import Loom, digest
from .loops import stress
from .transfer import suffix


def prefix(word):
    n = len(word)
    edges = [[i + 1 if word[i] == c else n + 1 for c in "rs"] for i in range(n)]
    return machine(edges + [[n, n], [n + 1, n + 1]], "0" * n + "10", "rs")


def world(seed, variable=False):
    rng = random.Random(seed)
    pieces = ["r", "ss", "sr", "rsr"] if variable else ["rr", "rs", "sr", "ss"]
    rng.shuffle(pieces)
    reverse = bool(seed % 2)

    def transform(word):
        prev = "r"
        result = ""
        for ch in word[::-1] if reverse else word:
            result += pieces[2 * int(prev == "s") + int(ch == "s")]
            prev = ch
        return result

    old = ["".join(w) for w in product("rs", repeat=3)]
    rng.shuffle(old)
    new = ["".join(w) for w in product("rs", repeat=4)]
    rng.shuffle(new)
    return [(x, transform(x)) for x in old], [(x, transform(x)) for x in new[:3]]


def teach_skill(m, w, seed):
    r = acquire(m, suffix(w), seed, budget=160, ask=stress)
    if not r["committed"]:
        # Keep chronological position, with no inferred contrast.
        m.bank.append(machine([[0, 0]], "0", "rs"))
        m.journal.append({"missing": True})
    return r["exact"]


def evaluate(cls, start, target, seed, scale=1):
    student = cls(start)
    old = digest(student.mind.bank)
    q = student.start("rs", seed)
    guesses = student.mind.live["analogies"][:]
    first = None
    for i in range(128 * scale):
        if student.mind.live["cost"] + len(q) > 1024 * scale:
            break
        y = value(target, q)
        if y == "1" and first is None:
            first = i + 1
        q = student.answer(y)
        if i == 15:
            student = cls(student.snapshot())
            assert student.question() == q
    verdict = student.finish()
    restored = cls(student.snapshot())
    assert (
        digest(restored.mind.bank[: len(student.mind.bank) - int("index" in verdict)])
        == old
    )
    exact = "index" in verdict and mismatch(restored.mind.bank[-1], target) is None
    trigger = "".join("rs"[int(c)] for c in contrast(target))
    return {
        "exact": exact,
        "wrong": "index" in verdict and not exact,
        "first": first,
        "top": guesses[:1] == [trigger],
        "labels": verdict["labels"],
        "symbols": verdict["symbols"],
    }


def study(start, variable=False, scale=1):
    rows = []
    education = []
    for seed in range(start, start + 8):
        old, new = world(seed, variable)
        m = Loom()
        learned = [
            teach_skill(m, w, seed * 100 + i)
            for i, w in enumerate(w for pair in old for w in pair)
        ]
        education.append(sum(learned))
        for j, (x, y) in enumerate(new):
            n = Loom.restore(m.dump())
            teach_skill(n, x, seed * 100 + 20 + j)
            scrambled = Loom.restore(n.dump())
            for attr in ("bank", "journal"):
                seq = getattr(scrambled, attr)
                seq[1::2] = seq[3::2] + seq[1:2]
            other = "".join(random.Random(seed * 10 + j).choices("rs", k=len(y)))
            for name, task in [
                ("suffix", suffix(y)),
                ("prefix", prefix(y)),
                ("unrelated", suffix(other)),
            ]:
                arms = {}
                for arm, cls, checkpoint in [
                    ("boundary", Boundary, n.dump()),
                    ("no_history", Boundary, Loom().dump()),
                    ("mispaired", Boundary, scrambled.dump()),
                    ("challenge", Challenger, n.dump()),
                    ("ordered", Scholar, n.dump()),
                    ("rotated", Scholar, scrambled.dump()),
                    ("insert", Apprentice, n.dump()),
                    ("empty", Apprentice, Loom().dump()),
                ]:
                    arms[arm] = evaluate(cls, checkpoint, task, seed * 10 + j, scale)
                rows.append({"seed": seed, "case": j, "task": name, "arms": arms})
    report = {}
    for name in ("suffix", "prefix", "unrelated"):
        report[name] = {}
        for arm in rows[0]["arms"]:
            tests = [r["arms"][arm] for r in rows if r["task"] == name]
            report[name][arm] = {
                k: sum(t[k] for t in tests)
                for k in ("top", "exact", "wrong", "symbols")
            }
    return {"start": start, "education": education, "summary": report, "rows": rows}


if __name__ == "__main__":
    d = study(
        int(sys.argv[1]), "--variable" in sys.argv, 2 if "--double" in sys.argv else 1
    )
    print(d["education"], d["summary"])
    Path(sys.argv[2]).write_text(json.dumps(d), encoding="utf8")
