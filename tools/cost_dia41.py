"""Post hoc DIA-41 cost screen. Only paid actions can read trusted feedback."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.dia33 import execute
from tools.audit_dia36 import check
from tools.audit_dia41 import read_campaign, verify_memory
from tools.sensitivity_dia41 import paired
from tools.target_dia41 import pick, evaluate

MODES = ("any", "both", "selective", "triage", "targeted")


def action(mode, guard, learned, x, y):
    """Decide whether to buy a check using the public observation and predictions."""
    conflicts = int(execute(guard, x) != y) + int(execute(learned, x) != y)
    if (
        mode == "targeted"
        or (mode == "selective" and conflicts)
        or (mode == "triage" and conflicts == 1)
    ):
        return "audit"
    if mode == "any" and conflicts or mode in ("both", "triage") and conflicts == 2:
        return "warn"
    if mode not in MODES:
        raise ValueError("unknown feedback policy")
    return "quiet"


def events(row, branch):
    scores = row["branches"][branch]
    guard, learned = [scores[a]["program"] for a in ("guard", "learned")]
    index = pick(guard, learned, row["history"][:3], row["audit"])
    x, y = row["history"][index]
    plans = {m: action(m, guard, learned, x, y) for m in MODES}
    # Offline judge only. An unverified warning may be wrong.
    wrong = execute(row["target"], x) != y
    return {
        m: dict(
            paid=int(a == "audit"),
            warning=int(wrong if a == "audit" else a == "warn"),
            verified_hit=int(a == "audit" and wrong),
            correct_flag=int(a != "quiet" and wrong),
            wrong_flag=int(a == "warn" and not wrong),
            clean_alarm=int(a == "warn" and row["condition"] == "clean"),
        )
        for m, a in plans.items()
    }


def screen(rows, report):
    verify_memory(rows)
    signals = [(events(r, "good"), events(r, "bad")) for r in rows]
    results = {}
    for reg, p in (("reliable", 0.0), ("independent", 0.25)):
        parity = evaluate(rows, p)
        stats = {}
        values = {}
        for mode in MODES:
            counts = Counter()
            history = {}
            exact = []
            for r, (good, bad) in zip(rows, signals, strict=True):
                key = r["stream"], r["source"]
                prev = history.get(key, [])
                # Explicitly sum the chance of one or two previous warnings.
                u, v = ([0.0, 0.0] + prev)[-2:]
                use = u + v - u * v

                def score(metric):
                    return sum(
                        w
                        * (s["guard"][metric] * (1 - use) + s["learned"][metric] * use)
                        for w, s in (
                            (1 - p, r["branches"]["good"]),
                            (p, r["branches"]["bad"]),
                        )
                    )

                exact.append(score("exact"))
                counts["reserved_correct"] += score("correct")
                event = {
                    k: (1 - p) * good[mode][k] + p * bad[mode][k] for k in good[mode]
                }
                counts.update(event)
                history[key] = prev[-1:] + [event["warning"]]
            counts["missed"] = (
                sum(r["condition"] != "clean" for r in rows) - counts["correct_flag"]
            )
            stats[mode] = dict(counts, exact=sum(exact))
            values[mode] = np.array(exact)
        check(
            np.allclose(values["targeted"], [v["exact"] for v in parity]),
            "targeted drift",
        )
        fixed = np.array(
            [
                (1 - p) * r["branches"]["good"]["learned"]["exact"]
                + p * r["branches"]["bad"]["learned"]["exact"]
                for r in rows
            ]
        )
        check(
            np.isclose(fixed.sum(), report["primary"][reg]["learned"]["exact"]),
            "fixed drift",
        )
        for mode in MODES:
            stats[mode].update(
                vs_targeted=paired(rows, values[mode] - values["targeted"]),
                vs_learned=paired(rows, values[mode] - fixed),
            )
        results[reg] = stats
    results["screen"] = {
        k: v["paid"] <= len(rows) / 2
        and v["vs_targeted"]["delta_pp"] >= -1
        and v["vs_learned"]["delta_pp"] >= 0
        for k, v in results["reliable"].items()
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(screen(*read_campaign(parser.parse_args().folder)), indent=2))
