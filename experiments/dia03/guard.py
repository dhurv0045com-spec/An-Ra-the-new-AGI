"""Independent seeds for the proposed write rule. Keep the pre-guard predictions."""

import json
import random
import sys
from pathlib import Path

from .analogy import ask_analogy, prepare
from .apprentice import Apprentice
from .arena import machine, mismatch, random_world, value
from .loom import Loom, digest
from .mixed import curricula
from .transfer import suffix, trial


def evaluate(checkpoint, world, seed):
    student = Apprentice(checkpoint)
    before = digest(student.mind.bank)
    q = student.start(world["alphabet"], seed)
    for i in range(128):
        if i == 32:
            student = Apprentice(student.snapshot())
            assert student.question() == q
        if student.mind.live["cost"] + len(q) > 1024:
            break
        q = student.answer(value(world, q))
    p = student.mind.live["candidate"]
    report = student.finish()
    status = report["status"]
    if status == "ambiguous":
        alt = report["unseen_suffix"]
        assert all(not w.endswith(alt) for w in student.mind.live["seen"])
    copy = Apprentice(student.snapshot())
    if status == "consistent":
        assert digest(copy.mind.bank[:-1]) == before
        assert copy.mind.bank[-1] == p
    else:
        assert digest(copy.mind.bank) == before
        assert copy.question() == q
    # Judge sees internal transitions only after finish.
    exact = status != "incomplete" and mismatch(p, world) is None
    cold = trial(checkpoint, world, seed, "fresh")
    empty = trial(Loom().dump(), world, seed, "empty", strategy=(prepare, ask_analogy))
    return {
        "status": status,
        "before_exact": exact,
        "empty": empty["exact"][-1],
        "fresh": cold["exact"][-1],
        "symbols": report["symbols"],
        "labels": report["labels"],
    }


def study():
    rows = []
    for seed in range(411, 423):
        checkpoint, words = curricula(seed, "generated")
        rng = random.Random(937 * seed)
        for i, w in enumerate(words):
            tasks = {
                "related": suffix(w),
                "independent": suffix("".join(rng.choices("rs", k=len(w)))),
                "constant": machine([[0, 0]], str(i % 2), "rs"),
                "random": random_world(seed * 4 + i, 7),
            }
            for name, world in tasks.items():
                if name == "random":
                    world["out"] = [str(int(label == "Y")) for label in world["out"]]
                row = evaluate(checkpoint, world, seed * 100 + i)
                rows.append({"seed": seed, "index": i, "group": name, **row})
    summary = {}
    for name in sorted({r["group"] for r in rows}):
        group = [r for r in rows if r["group"] == name]
        saved = [r for r in group if r["status"] == "consistent"]
        summary[name] = {
            "empty": sum(r["empty"] for r in group),
            "fresh": sum(r["fresh"] for r in group),
            "exact_before": sum(r["before_exact"] for r in group),
            "wrong_before": sum(
                r["status"] != "incomplete" and not r["before_exact"] for r in group
            ),
            "incomplete": sum(r["status"] == "incomplete" for r in group),
            "ambiguous": sum(r["status"] == "ambiguous" for r in group),
            "exact_saved": sum(r["before_exact"] for r in saved),
            "wrong_saved": sum(not r["before_exact"] for r in saved),
        }
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    result = study()
    print(result["summary"])
    Path(sys.argv[1]).write_text(json.dumps(result), encoding="utf8")
