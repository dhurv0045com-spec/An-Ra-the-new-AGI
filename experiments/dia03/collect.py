"""Reduce the four Loom development sweeps to a reproducible, compact report."""

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from .revision import study


def collect(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text(encoding="utf8"))

    a, b, c, d = map(read, ("loom", "stress", "general2", "repair2"))
    replay = {}
    for k in d[0]["rows"]:
        replay[k] = {}
        for name in d[0]["rows"][k]:
            cells = [r["rows"][k][name] for r in d]
            replay[k][name] = {
                "exact_to_10": sum(t["witness"] is None for t in cells),
                "checks": mean(t["work"] for t in cells),
            }
    transfer = [r["results"]["new_period"]["arms"]["transfer"] for r in a["rows"]]
    return {
        "first": a["summary"],
        "first_example": transfer[0],
        "retained_exact_histogram": dict(
            Counter(t["retained_exact"] for t in transfer)
        ),
        "stress": b["summary"],
        "outside": [r["rows"]["period"]["witness"] for r in b["rows"]],
        "extrapolation": [
            {
                "seed": r["seed"],
                "active": r["active"],
                "accuracy": [v["accuracy"] for v in r["rows"]],
                "reload_ok": all(v["accuracy"] == v.get("delayed") for v in r["rows"]),
                "max_train": max(v["max_support"] for v in r["rows"]),
                "min_test": min(v["min_test"] for v in r["rows"]),
            }
            for r in c
        ],
        "shortcut_counterexamples": dict(Counter(r["original"] for r in d)),
        "revision": study(),
        "replay": replay,
        "reuse_64": d[0]["rows"]["64"]["reuse"]["rule"],
        "reuse_reloaded_exact_to_10": sum(r["cold_witness"] is None for r in d),
    }


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(
        json.dumps(collect(Path(sys.argv[1])), indent=2) + "\n", encoding="utf8"
    )
