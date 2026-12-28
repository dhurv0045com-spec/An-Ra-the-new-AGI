"""Independent scalar checks for DIA-37, including the exploratory questions."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments import dia34, dia35, dia37
from experiments.dia03.loom import digest
from experiments.dia33 import execute
from tools.audit_dia36 import check, inputs


def audit_row(row, queries):
    xs = dia35.order(row["seed"])
    gold = [execute(row["target"], x) for x in range(256)]
    support = inputs(gold)
    check(len(support) == 4 + dia37.PANELS.index(row["panel"]), "wrong teacher size")
    check(
        int(row["mask"], 16) == dia34.bits(xs[:36])
        and int(row["purchased"], 16) == dia34.bits(xs[24:36])
        and int(row["reserved"], 16) == dia34.bits(xs[160:]),
        "wrong split",
    )
    check(row["arms"] == row["cases"]["initial"]["outcomes"], "primary mismatch")
    totals = {}
    for condition in dia37.CONDITIONS:
        variants = row["cases"][condition]
        flips = {"clean": (), "initial": xs[:2], "purchased": xs[24:26]}[condition]
        labels = dia34.bits(x for x in xs[:36] if gold[x] ^ int(x in flips))
        check(int(variants["labels"], 16) == labels, "noise drift")
        fixed = variants["outcomes"]
        check(fixed["trust"]["offered"] == fixed["rerank"]["offered"], "rerank drift")
        q = queries[condition]
        check(
            q["seed"] == row["seed"]
            and q["panel"] == row["panel"]
            and q["fixed"] == fixed["repair"],
            "control mismatch",
        )
        bought = [v["x"] for v in q["history"]]
        check(
            len(set(bought)) == len(bought) == 4 and set(bought) <= set(xs[32:160]),
            "query leakage",
        )
        check(all(v["y"] == gold[v["x"]] for v in q["history"]), "answer drift")
        check(q["active"]["offered"] <= q["union"]["offered"], "dropped candidate")
        stats = Counter()
        for arm, out in dict(fixed, active=q["active"], union=q["union"]).items():
            dynamic = arm in ("active", "union")
            observed = xs[:32] + bought if dynamic else xs[:36]
            check(out["proposals"] == (27100 if dynamic else 5420), "proposal drift")
            pred = [execute(out["program"], x) for x in range(256)]
            actual = inputs(pred)
            expected = dict(
                exact=int(pred == gold),
                support_match=int(actual == support),
                count_match=int(len(actual) == len(support)),
                input_count=len(actual),
                first=pred[xs[160]] == gold[xs[160]],
                correct=sum(pred[x] == gold[x] for x in xs[160:]),
            )
            check(all(out[k] == v for k, v in expected.items()), "scalar mismatch")
            check(out["offered"] >= out["exact"], "winner absent")

            def cost(values, expr):
                misses = sum(
                    (3 if arm == "rerank" and x in xs[24:36] else 1)
                    for x in observed
                    if values[x] != (gold[x] ^ int(x in flips))
                )
                gates = len(expr) // 2
                return 2 * misses + gates, gates

            better = cost(gold, row["target"]) < cost(pred, out["program"])
            check(not better or not out["offered"], "lower cost offered")
            for k in ("exact", "correct", "support_match", "count_match"):
                stats[arm + "_" + k] += expected[k]
            stats[arm + "_missing"] += 1 - out["offered"]
            stats[arm + "_present_but_lost"] += out["offered"] - out["exact"]
            stats[arm + "_better_missing"] += int(better)
        totals[condition] = stats
    return totals


def audit(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    plan = read("plan.json")
    report = read("report.json")
    query = read("query.json")
    rows = [read(f"history-{s}.json") for s in plan["spec"]["seeds"]]
    check(digest(rows) == report["history_digest"] == query["source"], "source drift")
    check(digest(query["results"]) == query["decisions_digest"], "query drift")
    check(plan["protocol_sha256"] == report["protocol"], "protocol drift")
    totals = {k: Counter() for k in dia37.CONDITIONS}
    for i, row in enumerate(rows):
        traces = {k: query["results"][k][i] for k in dia37.CONDITIONS}
        for k, counts in audit_row(row, traces).items():
            totals[k].update(counts)
    for k, counts in totals.items():
        for arm in (*dia37.ARMS, "active", "union"):
            expected = (
                report["primary"][k]["counts"][arm]
                if arm in dia37.ARMS
                else query["stats"][k]["primary"][arm]
            )
            for key in ("exact", "correct"):
                check(counts[arm + "_" + key] == expected[key], "aggregate drift")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
