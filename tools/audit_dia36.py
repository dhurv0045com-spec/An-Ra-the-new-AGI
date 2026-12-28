"""Check DIA-36 transcripts and feature recovery independently of search traces."""

import argparse
import json
from collections import Counter
from pathlib import Path

from experiments import dia35, dia36
from experiments.dia03.loom import digest
from experiments.dia33 import execute
from experiments.dia34 import bits


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def inputs(predictions):
    """Counterfactual relevance, independent of the program's declared inputs."""
    return {
        i
        for i in range(8)
        if any(predictions[x] != predictions[x ^ (1 << i)] for x in range(256))
    }


def rescore(row):
    seed = row["seed"]
    xs = dia35.order(seed)
    target = [execute(row["target"], x) for x in range(256)]
    support = inputs(target)
    check(len(support) == 4 + dia36.PANELS.index(row["panel"]), "teacher size")
    check(
        int(row["mask"], 16) == bits(xs[:24])
        and int(row["reserved"], 16) == bits(xs[160:]),
        "split",
    )
    stats = {}
    for trace, group in (("clean", "arms"), ("corrupt", "noise")):
        data = row[trace]
        stats[trace] = totals = Counter()
        labels = int(data["initial"], 16)
        expected = bits(
            x
            for i, x in enumerate(xs[:24])
            if target[x] ^ int(trace == "corrupt" and i < 2)
        )
        check(labels == expected, "bad initial labels")
        for arm in dia36.ARMS:
            h = data["history"]
            if arm == "last":
                last = data["last"]
                if not last["minority"]:
                    check(last["x"] == h[-1]["x"], "fallback drift")
                h = h[:11] + [last]
            check(len(h) == len({q["x"] for q in h}) == 12, "repeated purchase")
            check(
                all(q["x"] in xs[24:160] and q["y"] == target[q["x"]] for q in h),
                "query leak",
            )
            result = row[group][arm]
            predicted = [execute(result["program"], x) for x in range(256)]
            actual = inputs(predicted)
            exact = int(predicted == target)
            correct = sum(target[x] == predicted[x] for x in xs[160:])
            checks = dict(
                exact=exact,
                correct=correct,
                input_count=len(actual),
                count_match=int(len(actual) == len(support)),
                support_match=int(actual == support),
                first=predicted[xs[160]] == target[xs[160]],
            )
            check(all(result[k] == v for k, v in checks.items()), "rescoring mismatch")
            check(not exact or result["offered"], "missing exact candidate")
            for k in ("exact", "correct", "count_match", "support_match"):
                totals[arm + "_" + k] += checks[k]
            if not exact:
                cause = (
                    "wrong_size"
                    if len(actual) != len(support)
                    else "wrong_inputs"
                    if actual != support
                    else "wrong_rule"
                )
                totals[arm + "_" + cause] += 1
                totals[arm + "_absent"] += 1 - result["offered"]
        totals["changed"] += int(data["last"]["x"] != data["history"][-1]["x"])
        totals["no_consistent_rule"] += int(data["last"]["consistent"] == 0)
    return stats


def audit(folder):
    def read(path):
        return json.loads((folder / path).read_bytes())

    plan = read("plan.json")
    report = read("report.json")
    seeds = plan["spec"]["seeds"]
    rows = [read(f"history-{s}.json") for s in seeds]
    check(
        plan["protocol_sha256"] == report["protocol"]
        and digest(rows) == report["history_digest"],
        "source drift",
    )
    totals = {t: Counter() for t in ("clean", "corrupt")}
    for seed, row in zip(seeds, rows):
        check(
            seed == row["seed"] and seed in dia36.seeds(row["panel"], report["cohort"]),
            "world mismatch",
        )
        for trace, stats in rescore(row).items():
            totals[trace].update(stats)
    for t, stats in totals.items():
        for arm in dia36.ARMS:
            counts = report["primary"][t]["counts"][arm]
            for k in ("exact", "correct", "count_match", "support_match"):
                check(counts[k] == stats[arm + "_" + k], "wrong totals")
        check(stats["changed"] == report["primary"][t]["changed"], "choice mismatch")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
