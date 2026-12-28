"""Count useful and harmful changes, ignoring the order of simultaneous guesses."""

import json
import sys
from collections import Counter
from pathlib import Path

from experiments.dia03.active_study import require
from experiments.dia18 import METHODS, PAIRS
from tools.verify_dia16 import verify


def changes(rows, candidate, control):
    counts = Counter()
    for row in rows:
        a, b = (row["arms"][m] for m in (candidate, control))
        x, guesses = a["purchase"]
        y, reference = b["purchase"]
        if x != y:
            counts["new_input"] += 1
        elif guesses != reference:
            counts["new_guesses"] += 1
        else:
            counts["same"] += 1
            if control != "value":
                require(a["first"] == b["first"], "reader drift")
        for new, old, target in zip(a["first"], b["first"], row["gold"], strict=True):
            if new != old:
                counts[
                    "fixed"
                    if new == target
                    else "broke"
                    if old == target
                    else "both_wrong"
                ] += 1
    return dict(counts)


def audit(folder):
    report = verify(folder)
    rows = [json.loads(p.read_bytes()) for p in sorted(folder.glob("history-*.json"))]
    results = {}
    for name, group in (
        ("overall", rows),
        *(
            (b, [r for r in rows if r["block"] == b])
            for b in ("recurring", "switch", "switch_repeat")
        ),
    ):
        results[name] = {}
        for a, b in (
            *PAIRS,
            ("floor", "regret"),
            ("floor", "mean"),
            ("regret", "mean"),
        ):
            stats = changes(group, a, b)
            correct = report["blocks"][name]["correct"]
            require(
                stats.get("fixed", 0) - stats.get("broke", 0)
                == correct[a] - correct[b],
                "delta drift",
            )
            if name == "overall":
                require(
                    len(rows) - stats.get("same", 0)
                    == report["changed"][a + "_vs_" + b],
                    "purchase drift",
                )
            results[name][a + "_vs_" + b] = stats
    return {"history_digest": report["history_digest"], "changes": results}


if __name__ == "__main__":
    result = audit(Path(sys.argv[1]))
    Path(sys.argv[2]).write_bytes((json.dumps(result, indent=2) + "\n").encode())
    for m in METHODS:
        print(m, result["changes"]["overall"][m + "_vs_trained_active"])
