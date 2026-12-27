"""Compact DIA-05 results, retaining paired outcomes and marking repeated targets."""

import json
import sys
from pathlib import Path

from .scholar_study import world


def compact(data, variable, scale):
    start = data["start"]
    out = {
        "start": start,
        "variable": variable,
        "scale": scale,
        "education": data["education"],
        "summary": data["summary"],
    }
    repeats = []
    for s in range(start, start + 8):
        old, new = world(s, variable)
        repeats.extend(y in {v for pair in old for v in pair} for _, y in new)
    out["repeat_indices"] = [i for i, b in enumerate(repeats) if b]
    for task, arms in out["summary"].items():
        rows = [r["arms"] for r in data["rows"] if r["task"] == task]
        assert len(rows) == 24
        for arm, res in arms.items():
            trials = [r[arm] for r in rows]
            assert all(
                t["labels"] <= 128 * scale and t["symbols"] <= 1024 * scale
                for t in trials
            )
            res["outcomes"] = "".join(
                "+" if t["exact"] else "x" if t["wrong"] else "-" for t in trials
            )
            res["labels"] = sum(t["labels"] for t in trials)
            if task != "unrelated":
                res["exact_excluding_repeats"] = sum(
                    t["exact"] for t, b in zip(trials, repeats) if not b
                )
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    runs = []
    for index in range(1, 6):
        name = "scholar" + (str(index) if index > 1 else "") + ".json"
        data = json.loads((folder / name).read_text(encoding="utf8"))
        runs.append(compact(data, index >= 4, 2 if index == 5 else 1))
    Path(sys.argv[2]).write_text(json.dumps(runs, indent=2) + "\n", encoding="utf8")
