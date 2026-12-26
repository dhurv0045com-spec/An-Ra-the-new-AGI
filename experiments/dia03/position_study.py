"""DIA-07. Predict new rearrangements from self-acquired evidence only."""

import json
import random
import sys
from pathlib import Path

from .positions import Switch
from .trust import variants
from .trust_study import lesson, sequence


def run(seed, change, repeat=False):
    rng = random.Random(37 * seed)
    order = rng.sample(range(8), 8)
    source = []

    def task(i, word):
        indices = rng.sample(range(8), 8) if change and i >= 8 else order
        target = "".join(word[k] for k in indices)
        source.append(target not in {v for _, v in variants(word)})
        return target

    modes = ("shuffle", "learn", "switch") if repeat else ("menu", "enumerate", "learn")
    memories = {k: Switch() for k in modes}
    rows = []
    for i, (_, checkpoint, teacher) in enumerate(sequence(seed, transform=task)):
        tests = {}
        for name, memory in memories.items():
            memory.seed = seed * 1000 + i
            before = len(memory.examples)
            tests[name] = lesson(checkpoint, teacher, seed * 100 + i, name, memory)
            tests[name]["prior"] = before
            memories[name] = Switch(
                json.loads(json.dumps(memory.examples)), memory.misses
            )
        rows.append({"seed": seed, "index": i, "outside": source[i], "tests": tests})
    return rows


def summarize(rows):
    out = {}
    for name in rows[0]["tests"]:
        trials = [r["tests"][name] for r in rows]
        out[name] = {
            "n": len(trials),
            "exact": sum(t["exact"] for t in trials),
            "wrong": sum(t["wrong"] for t in trials),
            "early": sum(0 < (t["hit"] or 0) <= 6 for t in trials),
            "labels": sum(t["labels"] for t in trials),
            "symbols": sum(t["symbols"] for t in trials),
            "acquired_pairs": [t["prior"] for t in trials],
            "outcomes": "".join(
                "+" if t["exact"] else "x" if t["wrong"] else "-" for t in trials
            ),
        }
    return out


def study(repeat=False):
    out = {}
    for change in (False, True):
        rows = [
            r
            for seed in (range(1101, 1107) if repeat else range(1001, 1007))
            for r in run(seed, change, repeat)
        ]
        late = [r for r in rows if r["index"] >= 8]
        out["drift" if change else "stable"] = {
            "early": summarize([r for r in rows if r["index"] < 8]),
            "late": summarize(late),
            "late_outside": summarize([r for r in late if r["outside"]]),
        }
        print(
            change,
            [(k, v["exact"], v["early"]) for k, v in summarize(late).items()],
            flush=True,
        )
    assert out["stable"]["early"] == out["drift"]["early"]
    return out


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(
        json.dumps(study("--repeat" in sys.argv), indent=2) + "\n", encoding="utf8"
    )
