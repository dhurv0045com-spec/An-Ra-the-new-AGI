"""DIA-06. Change the usefulness of old forecasts without signalling the change."""

import json
import random
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path

from .arena import mismatch, value
from .loom import Loom, digest
from .scholar_study import prefix, teach_skill, world
from .transfer import suffix
from .trust import Guide, Trust

MODES = ("raw", "fixed", "persistent", "rank", "adaptive")
REGIMES = ("familiar", "shift", "independent", "return")


def lesson(checkpoint, teacher, seed, mode, memory):
    pupil = Guide(checkpoint)
    before = digest(pupil.mind.bank)
    q = pupil.open_lesson("rs", seed, memory, mode)
    j = pupil.mind.live
    first = None
    for i in range(128):
        if j["cost"] + len(q) > 1024:
            break
        if i == 12:
            pupil = Guide(pupil.snapshot())
            assert pupil.question() == q
            j = pupil.mind.live
        assert q not in j["seen"]
        y = value(teacher, q)
        if y == "1" and first is None:
            first = i + 1
        q = pupil.answer(y)
    verdict = pupil.close_lesson(memory, 1.0 if mode == "persistent" else 0.75)
    bank = Guide(pupil.snapshot()).mind.bank
    saved = "index" in verdict
    assert digest(bank[:-1] if saved else bank) == before
    exact = saved and mismatch(bank[-1], teacher) is None
    return {
        "hit": first,
        "exact": exact,
        "wrong": saved and not exact,
        "labels": j["queries"],
        "symbols": j["cost"],
        "limited": mode == "pause"
        and j["primary"] is not None
        and len(j["analogies"]) == 1
        and len(set(j["primary"])) > 1,
        "proposed": len(j["analogies"]),
        "tried": sum(w in j["seen"] for w in j["analogies"]),
    }


def sequence(seed, stress=False, transform=None):
    rng = random.Random(seed * 73)
    old, _ = world(seed)
    m = Loom()
    for i, w in enumerate(w for pair in old for w in pair):
        teach_skill(m, w, seed * 100 + i)
    # The transition mapping is reconstructed by the judge independently.
    mapping = dict(old)
    items = ["".join(x) for x in product("rs", repeat=4)]
    rng.shuffle(items)
    offset = rng.randrange(1, 8)
    # Balance regime order across histories. No boundaries are visible to Trust.
    schedule = list(REGIMES)
    if seed % 2:
        schedule = ["shift", "familiar", "independent", "return"]
    if stress:
        schedule = (
            ["familiar", "independent", "shift", "return"]
            if seed % 2
            else ["independent", "shift", "familiar", "return"]
        )
    for i, x in enumerate(items):
        oriented = x[::-1] if seed % 2 else x

        def encode(w):
            return mapping[w[::-1] if seed % 2 else w]

        y = encode(oriented[:3]) + encode(oriented[-3:])[-2:]
        name = schedule[i // 4]
        if transform is not None:
            y = transform(i, y)
        elif name == "shift":
            y = y[::-1]
            y = y[offset:] + y[:offset]
        elif name == "independent":
            y = "".join(rng.choices("rs", k=len(y)))
        current = Loom.restore(m.dump())
        teach_skill(current, x, seed * 100 + 20 + i)
        yield name, current.dump(), (prefix if i % 2 else suffix)(y)


def study(start, count, stress=False):
    modes = ("raw", "fixed", "rank", "pause") if stress else MODES
    rows = []
    for seed in range(start, start + count):
        memories = {mode: Trust() for mode in modes}
        for i, (name, snapshot, teacher) in enumerate(sequence(seed, stress)):
            results = {}
            for mode in modes:
                memory = memories[mode]
                results[mode] = lesson(snapshot, teacher, seed * 100 + i, mode, memory)
                memories[mode] = Trust(**json.loads(json.dumps(asdict(memory))))
            rows.append({"seed": seed, "index": i, "regime": name, "arms": results})
        print(seed, flush=True)
    report = {}
    for group in (*REGIMES, "all"):
        selected = [r for r in rows if group == "all" or r["regime"] == group]
        report[group] = {}
        for mode in modes:
            trials = [r["arms"][mode] for r in selected]
            report[group][mode] = {
                key: sum(t[key] for t in trials)
                for key in ("exact", "wrong", "labels", "symbols", "tried", "limited")
            }
            report[group][mode].update(
                n=len(trials),
                early=sum(0 < (t["hit"] or 0) <= 6 for t in trials),
                outcomes="".join(
                    "+" if t["exact"] else "x" if t["wrong"] else "-" for t in trials
                ),
                restricted=sum(t["hit"] or 129 for t in trials),
            )
        print(
            group,
            {k: (v["exact"], v["early"], v["tried"]) for k, v in report[group].items()},
            flush=True,
        )
    return {"start": start, "histories": count, "summary": report}


if __name__ == "__main__":
    result = study(int(sys.argv[1]), int(sys.argv[2]), "--stress" in sys.argv)
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
