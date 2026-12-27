"""DIA-08. Freeze calibration examples before every evaluation block."""

import json
import random
import sys
from pathlib import Path

from .analogy import contrast
from .arena import mismatch, value
from .elastic import Elastic, recover
from .loom import digest
from .positions import Copies
from .trust import Guide
from .trust_study import sequence

MODES = ("dia07", "cold", "length", "broken", "learn")


def episode(snapshot, teacher, seed, memory, mode, calibrate=False):
    pupil = Guide(snapshot)
    bank = digest(pupil.mind.bank)
    if mode == "dia07":
        policy = Copies([(x, y) for x, y in memory.examples if sorted(x) == sorted(y)])
        q = pupil.open_lesson("rs", seed, policy, "learn")
    else:
        policy = Elastic(memory.examples.copy(), seed)
        q = pupil.open_lesson(
            "rs", seed, policy, "learn" if mode == "recover" else mode
        )
        if mode == "recover" and pupil.mind.bank and not pupil.mind.live["primary"]:
            recover(pupil.mind.live, contrast(pupil.mind.bank[-1]), policy)
    scale = 2 if calibrate else 1
    first = None
    for i in range(128 * scale):
        j = pupil.mind.live
        if j["cost"] + len(q) > 1024 * scale:
            break
        if i == 12:
            pupil = Guide(pupil.snapshot())
            assert pupil.question() == q
        assert q not in j["seen"]
        y = value(teacher, q)
        if y == "1" and first is None:
            first = i + 1
        q = pupil.answer(y)
    j = pupil.mind.live
    if calibrate:
        memory.observe(j["primary"], j["seen"])
    verdict = pupil.finish()
    restored = Guide(pupil.snapshot())
    saved = "index" in verdict
    old = restored.mind.bank[:-1] if saved else restored.mind.bank
    assert digest(old) == bank
    if not saved:
        assert restored.question() == q
    # The teacher's transitions are available only to the judge here.
    exact = saved and mismatch(restored.mind.bank[-1], teacher) is None
    return {
        "exact": exact,
        "wrong": saved and not exact,
        "first": first,
        "labels": j["queries"],
        "symbols": j["cost"],
    }


def panel(start, drift=False, recovery=False):
    modes = ("learn", "recover") if recovery else MODES
    rows = []
    histories = []
    for seed in range(start, start + 6):
        rng = random.Random(seed * 37)
        width = 6 + (seed - start) % 3
        order = rng.sample(range(8), width)
        change = rng.randrange(width)
        targets = []

        def transform(i, w, order=order, change=change, targets=targets, seed=seed):
            if drift and i >= 8:
                shift = random.Random(seed * 1000 + i)
                order = shift.sample(range(8), len(order))
                change = shift.randrange(len(order))
            out = "".join(w[k] for k in order)
            out = (
                out[:change] + ("s" if out[change] == "r" else "r") + out[change + 1 :]
            )
            assert len(w) != len(out) or w.count("s") != out.count("s")
            targets.append(out)
            return out

        memory = Elastic()
        costs = []
        for i, (_, checkpoint, teacher) in enumerate(
            sequence(seed, transform=transform)
        ):
            ticket = seed * 100 + i
            if i < 8:
                costs.append(
                    episode(checkpoint, teacher, ticket, memory, "learn", True)
                )
                continue
            frozen = json.dumps(memory.examples)
            results = {
                mode: episode(
                    checkpoint, teacher, ticket, Elastic(json.loads(frozen)), mode
                )
                for mode in modes
            }
            assert json.dumps(memory.examples) == frozen
            rows.append(
                {
                    "seed": seed,
                    "i": i,
                    "width": width,
                    "repeat": targets[i] in targets[:8],
                    "arms": results,
                }
            )
        histories.append(
            {
                "seed": seed,
                "pairs": len(memory.examples),
                "calibration_labels": sum(c["labels"] for c in costs),
                "calibration_symbols": sum(c["symbols"] for c in costs),
            }
        )
        print(
            seed,
            len(memory.examples),
            sum(r["arms"]["learn"]["exact"] for r in rows[-8:]),
            flush=True,
        )

    def totals(items):
        result = {}
        for name in modes:
            tests = [r["arms"][name] for r in items]
            result[name] = {
                k: sum(t[k] for t in tests)
                for k in ("exact", "wrong", "labels", "symbols")
            }
            result[name]["n"] = len(tests)
            result[name]["early"] = sum(0 < (t["first"] or 0) <= 6 for t in tests)
            result[name]["outcomes"] = "".join(
                "+" if t["exact"] else "x" if t["wrong"] else "-" for t in tests
            )
        return result

    overall = totals(rows)
    print({k: v["exact"] for k, v in overall.items()})
    return {
        "drift": drift,
        "histories": histories,
        "overall": overall,
        "novel": totals([r for r in rows if not r["repeat"]]),
        "widths": {
            str(n): totals([r for r in rows if r["width"] == n]) for n in (6, 7, 8)
        },
    }


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(
        json.dumps(
            panel(int(sys.argv[1]), "--drift" in sys.argv, "--recovery" in sys.argv),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
