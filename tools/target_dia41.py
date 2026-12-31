"""DIA-41 matched one-check follow-up. Decisions precede verification."""

import argparse
import json
from math import prod
from pathlib import Path

import numpy as np

from experiments.dia33 import execute
from tools.audit_dia36 import check
from tools.audit_dia41 import read_campaign, verify_memory
from tools.sensitivity_dia41 import paired


def pick(guard, learned, history, start):
    """Use both public predictions. No teacher outputs enter the ranking."""
    if len(history) != 3 or start not in range(3):
        raise ValueError("three recent replies and a starting position required")

    def discord(i):
        x, y = history[i]
        return 2 * int(execute(learned, x) != y) + int(execute(guard, x) != y)

    return max(((start + j) % 3 for j in range(3)), key=discord)


def evaluate(rows, error):
    """For each branch, integrate the effect of its selected audit on future choices."""
    memory = {}
    records = []
    for r in rows:
        key = r["stream"], r["source"]
        prior = memory.get(key, [])
        probability = 1 - prod(1 - p for p in prior)
        record = dict(
            probability=probability,
            hit=0.0,
            changed_audit=0.0,
            exact=0.0,
            correct=0.0,
            comparisons={
                a: dict(delta=0.0, repairs=0.0, damages=0.0, correct=0.0)
                for a in ("recent", "guard", "learned", "three_checks")
            },
        )
        for b, w in (("good", 1 - error), ("bad", error)):
            scores = r["branches"][b]
            index = pick(
                scores["guard"]["program"],
                scores["learned"]["program"],
                r["history"][:3],
                r["audit"],
            )
            x, y = r["history"][index]
            record["hit"] += w * int(execute(r["target"], x) != y)
            record["changed_audit"] += w * int(index != r["audit"])
            for policy, q in (("guard", 1 - probability), ("learned", probability)):
                weight = w * q
                result = scores[policy]
                record["exact"] += weight * result["exact"]
                record["correct"] += weight * result["correct"]
                for arm, comp in record["comparisons"].items():
                    other = scores[r["routes"][arm]]
                    diff = result["exact"] - other["exact"]
                    comp["delta"] += weight * diff
                    comp["repairs"] += weight * max(0, diff)
                    comp["damages"] += weight * max(0, -diff)
                    comp["correct"] += weight * (result["correct"] - other["correct"])
        memory[key] = prior[-1:] + [record["hit"]]
        records.append(record)
    return records


def analyze(rows, report):
    verify_memory(rows)
    results = {}
    for reg, error in (("reliable", 0.0), ("independent", 0.25)):
        records = evaluate(rows, error)
        stats = {
            k: sum(v[k] for v in records)
            for k in ("hit", "changed_audit", "exact", "correct")
        }
        stats["vs"] = {}
        for a in records[0]["comparisons"]:
            values = [r["comparisons"][a] for r in records]
            delta = [v["delta"] for v in values]
            check(
                np.isclose(
                    stats["exact"] - sum(delta), report["primary"][reg][a]["exact"]
                ),
                "comparison drift",
            )
            cells = {}
            for panel in ("four", "five", "six"):
                for clean in (False, True):
                    contrasts = [
                        v["correct"]
                        for v, r in zip(values, rows, strict=True)
                        if r["panel"] == panel and (r["condition"] == "clean") == clean
                    ]
                    cells[panel + ("/clean" if clean else "/noisy")] = (
                        100 * sum(contrasts) / (96 * len(contrasts))
                    )
            stats["vs"][a] = dict(
                **paired(rows, delta),
                repairs=sum(v["repairs"] for v in values),
                damages=sum(v["damages"] for v in values),
                worst_cell=min(cells, key=cells.get),
                worst_reserved_pp=min(cells.values()),
            )
        results[reg] = stats
    results["passes"] = all(
        results["reliable"]["vs"][a]["ci95_pp"][0] > 0
        and min(
            results[reg]["vs"][a]["worst_reserved_pp"]
            for reg in ("reliable", "independent")
        )
        >= -2 - 1e-10
        for a in ("recent", "guard", "learned")
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(analyze(*read_campaign(parser.parse_args().folder)), indent=2))
