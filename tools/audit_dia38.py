"""Scalar DIA-38 audit of timing, evidence, corrections, and wrong predictions."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from experiments import dia34, dia35, dia38
from experiments.dia03.loom import digest
from experiments.dia33 import execute
from tools.audit_dia36 import check


@lru_cache(maxsize=8192)
def predictions(expr):
    return tuple(execute(expr, x) for x in range(256))


def rescore(row):
    seed = row["seed"]
    xs = dia35.order(seed)
    gold = predictions(row["target"])
    turn, early = dia38.corruption(seed)
    check(
        int(row["mask"], 16) == dia34.bits(xs[:32])
        and int(row["reserved"], 16) == dia34.bits(xs[160:]),
        "split drift",
    )
    check(row["arms"] == row["cases"]["late"]["outcomes"], "primary drift")
    summaries = {}
    for name in dia38.CONDITIONS:
        case = row["cases"][name]
        observed = dia34.bits(
            x
            for i, x in enumerate(xs[:32])
            if gold[x] ^ int(name == "mixed" and i == early)
        )
        flip = 0 if name == "clean" else turn
        check(
            int(case["labels"], 16) == observed and case["flip"] == flip,
            "wrong corruption",
        )
        arms = case["outcomes"]
        check(
            arms["active"]["history"] == arms["review"]["history"],
            "review changed questions",
        )
        check([q["x"] for q in arms["fixed"]["history"]] == xs[32:36], "fixed drift")
        check(arms["last"]["history"][:3] == arms["fixed"]["history"][:3], "last drift")
        summaries[name] = {}
        for arm in dia38.ARMS:
            a = arms[arm]
            h = a["history"]
            bought = [q["x"] for q in h]
            check(
                len(set(bought)) == len(h) == 4 and set(bought) <= set(xs[32:160]),
                "query leak",
            )
            errors = [i for i, q in enumerate(h, 1) if q["y"] != gold[q["x"]]]
            check(errors == ([flip] if flip else []), "teacher drift")
            if name == "late":
                clean = row["cases"]["clean"]["outcomes"][arm]
                check(
                    bought[:flip] == [q["x"] for q in clean["history"][:flip]]
                    and a["programs"][:flip] == clean["programs"][:flip]
                    and a["flags"][:flip] == clean["flags"][:flip],
                    "future information",
                )
            trajectory = [predictions(expr) for expr in a["programs"]]
            curve = [int(p == gold) for p in trajectory]
            check(
                len(curve) == len(a["flags"]) == len(a["survivors"]) == 5
                and curve == a["curve"],
                "trajectory drift",
            )
            check(
                a["program"] == a["programs"][-1] and a["proposals"] == 27100,
                "budget or program drift",
            )
            for i, flag in enumerate(a["flags"]):
                if flag:
                    disagreements = [
                        j
                        for j, q in enumerate(h[:i], 1)
                        if q["y"] != trajectory[i][q["x"]]
                    ]
                    check(
                        arm in ("review", "guard")
                        and a["survivors"][i] == 1
                        and disagreements == [flag],
                        "invalid alert",
                    )
            pred = trajectory[-1]
            flag = a["flags"][-1]
            eligible = int(0 < flip < 4 and not curve[flip])
            values = dict(
                exact=curve[-1],
                correct=sum(pred[x] == gold[x] for x in xs[160:]),
                localized=int(flag in errors),
                false_flag=int(bool(flag) and flag not in errors),
                changed=int(flip > 0 and trajectory[flip] != pred),
                eligible=eligible,
                recovered=eligible * curve[-1],
            )
            check(
                a["flag"] == flag
                and a["first"] == (pred[xs[160]] == gold[xs[160]])
                and all(a[k] == v for k, v in values.items()),
                "score mismatch",
            )
            values.update(
                dislodged=int(0 < flip < 4 and curve[flip - 1] and not curve[flip]),
                restored=int(
                    0 < flip < 4 and curve[flip - 1] and not curve[flip] and curve[-1]
                ),
                correctly_flagged_and_exact=int(flag in errors and curve[-1]),
                wrong_after_flag=int(flag in errors and not curve[-1]),
                end_flip_exact=int(flip == 4 and curve[-1]),
            )
            summaries[name][arm] = values
    return summaries


def audit(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    plan = read("plan.json")
    report = read("report.json")
    rows = [read(f"history-{seed}.json") for seed in plan["spec"]["seeds"]]
    check(
        plan["protocol_sha256"] == report["protocol"]
        and digest(rows) == report["history_digest"],
        "artifact drift",
    )
    totals = {name: {arm: Counter() for arm in dia38.ARMS} for name in dia38.CONDITIONS}
    for seed, row in zip(plan["spec"]["seeds"], rows):
        check(
            row["seed"] == seed and seed in dia38.seeds(row["panel"], report["cohort"]),
            "world drift",
        )
        for name, result in rescore(row).items():
            for arm, stats in result.items():
                totals[name][arm].update(stats)
    for name, group in totals.items():
        for arm, stats in group.items():
            ref = report["primary"][name]["counts"][arm]
            check(
                all(ref[k] == v for k, v in stats.items() if k in ref),
                "aggregate drift",
            )
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
