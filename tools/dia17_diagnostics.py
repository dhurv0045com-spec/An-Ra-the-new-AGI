"""Calibration and paired changes on rescored DIA-17 histories."""

import json
import sys
from pathlib import Path
from statistics import mean

from experiments.dia17_study import ARMS, PAIRS
from tools.verify_dia16 import verify


def diagnostics(rows):
    result = {}
    for name in ARMS:
        scores = []
        for row in rows:
            arm = row["arms"][name]
            if arm["confidence"] is None:
                continue
            for p, pred, gold in zip(
                arm["confidence"], arm["first"], row["gold"], strict=True
            ):
                if not 0 <= p <= 1 + 1e-10:
                    raise ValueError("invalid probability")
                scores.append((p, int(pred == gold)))
        result[name] = {
            "scored": len(scores),
            "mean_confidence": mean(p for p, y in scores) if scores else None,
            "accuracy": mean(y for p, y in scores) if scores else None,
            "brier": mean((p - y) ** 2 for p, y in scores) if scores else None,
        }
    changes = {}
    for a, b in (*PAIRS, ("trained_active", "trained")):
        wins = losses = changed = purchases = 0
        for row in rows:
            left, right = (row["arms"][m] for m in (a, b))
            purchases += left["purchase"] != right["purchase"]
            for x, y, z in zip(left["first"], right["first"], row["gold"], strict=True):
                changed += x != y
                wins += x == z and y != z
                losses += x != z and y == z
        changes[f"{a}_vs_{b}"] = {
            "purchases_changed": purchases,
            "changed": changed,
            "wins": wins,
            "losses": losses,
        }
    return {"calibration": result, "changes": changes}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    report = verify(folder)
    rows = [json.loads(p.read_bytes()) for p in sorted(folder.glob("history-*.json"))]
    summary = {"history_digest": report["history_digest"], **diagnostics(rows)}
    print(json.dumps(summary, indent=2))
    if len(sys.argv) == 3:
        Path(sys.argv[2]).write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf8"
        )
