"""Rescore the DIA-34B histories with a scalar evaluator and diagnose failed refits."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments import dia34, dia34b
from experiments.dia03.loom import digest
from experiments.dia33 import execute, PANELS


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def rescore(row):
    panel, seed = row["panel"], row["seed"]
    target, gold, mask, labels, pool, test = dia34.world(panel, seed)
    check(
        (row["target"], row["mask"], row["labels"], row["reserved"])
        == (target, hex(mask), hex(labels), hex(dia34.bits(test))),
        "world drift",
    )
    check(
        set(pool).isdisjoint(test)
        and len(test) == 96
        and len(pool) == 136
        and not mask & dia34.bits(pool + test)
        and mask.bit_count() == 24,
        "overlap",
    )
    truth = [execute(target, x) for x in range(256)]
    check(gold == dia34.bits(x for x, y in enumerate(truth) if y), "target drift")
    check(
        set(row["clean"]) == (set(dia34b.ARMS) if panel == "noise" else set()),
        "clean copy",
    )
    reasons = {}
    for group in ("arms", "clean"):
        arms = row[group]
        if group == "clean" and not arms:
            continue
        check(set(arms) == set(dia34b.ARMS), "arm drift")
        check(
            arms["refresh"]["history"][:4] == arms["frozen"]["history"][:4],
            "early divergence",
        )
        for arm, r in arms.items():
            h = r["history"]
            xs = [q["x"] for q in h]
            check(
                len(xs) == len(set(xs)) == 12 and set(xs) <= set(pool),
                "private or repeated purchase",
            )
            check(arm != "random" or xs == pool[:12], "random policy drift")
            public = {
                x: (truth[x] if group == "clean" else labels >> x & 1)
                for x in range(256)
                if mask >> x & 1
            }
            for turn, q in enumerate(h, 1):
                x = q["x"]
                check(
                    q["turn"] == turn and q["y"] == truth[x] and 0 <= q["p"] <= 1,
                    "teacher drift",
                )
                if q["fallback"]:
                    check(
                        arm == "explore"
                        and x == next(v for v in pool if v not in public),
                        "fallback",
                    )
                public[x] = q["y"]
            preds = [execute(r["program"], x) for x in range(256)]
            check(
                r["exact"] == r["curve"][-1] == int(preds == truth)
                and r["correct"] == sum(preds[x] == truth[x] for x in test)
                and r["first"] == (preds[test[0]] == truth[test[0]]),
                "evaluation drift",
            )
            if group == "arms" and not r["exact"]:
                # A strictly better representable target proves search omitted it.
                # Otherwise a tie or preference could explain the error.
                def score(expr, values):
                    gates = len(expr) // 2
                    return (
                        2 * sum(values[x] != y for x, y in public.items()) + gates,
                        gates,
                    )

                reasons[arm] = (
                    "strictly_better_target"
                    if score(target, truth) < score(r["program"], preds)
                    else "tie_or_preference"
                )
    return reasons


def audit(folder):
    def read(path):
        return json.loads((folder / path).read_text())

    plan = read("plan.json")
    report = read("report.json")
    seeds = plan["spec"]["seeds"]
    rows = [read(f"history-{seed}.json") for seed in seeds]
    check(
        [r["seed"] for r in rows] == seeds and len(set(seeds)) == len(seeds),
        "seed drift",
    )
    check(
        report["history_digest"] == digest(rows)
        and report["protocol"] == plan["protocol_sha256"],
        "digest drift",
    )
    reasons = {r["seed"]: rescore(r) for r in rows}
    stats = {}
    for panel in ("primary", *PANELS):
        group = [r for r in rows if panel == "primary" or r["panel"] == panel]
        stats[panel] = {}
        for arm in dia34b.ARMS:
            counts = Counter(reasons[r["seed"]].get(arm, "exact") for r in group)
            counts["wins_vs_frozen"] = 0
            counts["losses_vs_frozen"] = 0
            for r in group:
                a = r["arms"][arm]
                f = r["arms"]["frozen"]
                counts["wins_vs_frozen"] += int(a["exact"] > f["exact"])
                counts["losses_vs_frozen"] += int(a["exact"] < f["exact"])
                counts["lost_after_eight"] += int(a["curve"][2] and not a["exact"])
                counts["gained_after_eight"] += int(not a["curve"][2] and a["exact"])
                counts["correct"] += a["correct"]
            check(
                all(
                    counts[k] == report[panel]["counts"][arm][k]
                    for k in ("exact", "correct")
                ),
                "aggregate drift",
            )
            stats[panel][arm] = dict(counts)
    check(
        all(report[k] == v for k, v in dia34b.summarize(rows).items()), "summary drift"
    )
    return dict(
        worlds=len(rows),
        sessions=sum(len(r["arms"]) + len(r["clean"]) for r in rows),
        stats=stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
