"""Freeze all development heads and their weights before cold feature extraction."""

import json
import sys
from pathlib import Path

from janus_nova_two.archive import check, file_hash
from tools.nova12_audit import save
from tools.nova_relation_fit import KEYS, MODES


def lock(root):
    for key in KEYS:
        dest = root / key
        check(
            not (dest / "cold.pt").exists(), "fresh directory required for a new lock"
        )
        all_metrics = {}
        for phase in ["initial", "walk", "local", "bound"]:
            all_metrics.update(
                json.loads((dest / (phase + ".json")).read_text())["metrics"]
            )
        check(set(all_metrics) == set(MODES), "incomplete fits")
        hashes = {mode: file_hash(dest / mode / "reader.pt") for mode in all_metrics}
        check(
            all(v == all_metrics[k]["sha"] for k, v in hashes.items()),
            "weights changed",
        )
        save(dest / "lock.json", hashes)
    save(
        root / "design.json",
        {
            "primary": "bound",
            "comparison": list(MODES),
            "seeds": [20397013, 928232],
            "endpoint": "both sides of one edit",
            "cold_groups": [
                "near",
                "shuffled",
                "renamed",
                "far",
                "joint",
                "chain2",
                "chain3",
                "paraphrase",
                "fork",
            ],
            "frozen_source": {
                s: file_hash(Path(s))
                for s in [
                    "janus_nova_two/relations.py",
                    "janus_nova_two/relation_reader.py",
                    "tools/nova_relation_fit.py",
                    "tools/nova_relation_features.py",
                ]
            },
        },
    )


if __name__ == "__main__":
    lock(Path(sys.argv[1]))
