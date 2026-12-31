"""Independently reconstruct DIA-39 decisions and rescore both scalar branches."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import random

from experiments import dia35, dia38, dia39
from experiments.dia03.loom import digest
from tools.audit_dia36 import check, inputs
from tools.audit_dia38 import predictions


def ranked_choices(rules, pool, history, before):
    def counts(x):
        ones = sum(p[x] for p in rules.values())
        return min(ones, len(rules) - ones)

    def value(x):
        return sum(
            len(g) == 1 and g[0] != before
            for bit in (0, 1)
            if (g := [p for p in rules.values() if p[x] == bit])
        )

    choices = dict.fromkeys(dia39.ARMS)
    if any(counts(x) for x in pool):
        choices.update(
            split=max(pool, key=counts), repeat=max(history, key=counts), random=pool[0]
        )
    if any(value(x) for x in pool):
        choices["isolate"] = max(pool, key=value)
    return choices


def rescore(row):
    seed = row["seed"]
    panel = row["panel"]
    xs = dia35.order(seed)
    gold = predictions(row["target"])
    check(
        row["target"] == dia39.targets()[panel, seed][0]
        and len(inputs(gold)) == 4 + dia39.PANELS.index(panel),
        "target drift",
    )
    mask = sum(1 << x for x in xs[:32])
    check(
        int(row["mask"], 16) == mask
        and int(row["reserved"], 16) == sum(1 << x for x in xs[160:]),
        "split drift",
    )
    i = seed % 1000 % 3
    turn = random.Random(4900000 + seed - i).sample([1, 2, 3], 3)[i]
    early = random.Random(f"DIA39/early/{seed}").randrange(32)
    fit = lru_cache(maxsize=24)(dia38.fit)
    result = {}
    for condition in dia39.CONDITIONS:
        c = row["cases"][condition]
        flip = 0 if condition == "clean" else turn
        labels = sum(
            (gold[x] ^ int(condition == "mixed" and j == early)) << x
            for j, x in enumerate(xs[:32])
        )
        check(
            c["flip"] == flip and int(c["labels"], 16) == labels,
            "prefix corruption drift",
        )
        h = c["history"]
        history = dict(h)
        check(
            len(h) == len(history) == 3 and set(history) <= set(xs[32:160]),
            "query leak",
        )
        check(
            [j for j, (x, y) in enumerate(h, 1) if y != gold[x]]
            == ([flip] if flip else []),
            "answer drift",
        )
        # Use the old Guard implementation as a reference. Rebuild survivor
        # membership separately from scalar outputs, never from stored counts.
        orig, points, candidates = dia38.session(
            mask,
            labels,
            xs[32:160],
            "guard",
            lambda x: gold[x],
            prior=[dict(x=x, y=y) for x, y in h],
            search=fit,
        )
        before = predictions(c["incumbent"])
        rules = {}
        for expr, _, _ in candidates:
            out = predictions(expr)
            if sum(out[x] != y for x, y in h) <= 1:
                rules[expr] = out
        check(
            len(rules) == c["survivors"] and c["incumbent"] == points[3]["reviewed"],
            "survivor drift",
        )
        mismatches = [j for j, (x, y) in enumerate(h, 1) if before[x] != y]
        check(
            c["flag"] == (mismatches[0] if len(rules) == 1 and mismatches else 0),
            "flag drift",
        )
        choices = ranked_choices(
            rules, [x for x in xs[32:160] if x not in history], history, before
        )
        choices["guard"] = orig[-1]["x"]
        totals = Counter(
            worlds=1,
            covered=int(gold in rules.values()),
            ambiguous=int(len(rules) > 1),
            absent_and_wrong=int(gold not in rules.values() and before != gold),
            singleton=int(len(rules) == 1),
            none=int(not rules),
            wrong=int(before != gold),
        )
        for arm, x in choices.items():
            v = c["outcomes"][arm]
            truth = None if x is None else gold[x]
            check(
                (v["x"], v["truth"], v["echo"]) == (x, truth, history.get(x)),
                "wrong verification request",
            )
            check(
                v["labels"] == 35 + int(x is not None)
                and v["fits"] == 4 + int(arm == "guard"),
                "cost drift",
            )
            for name, wrong in (("good", 0), ("bad", 1)):
                reply = None if x is None else truth ^ wrong
                if arm == "guard":
                    if wrong:
                        _, bad, _ = dia38.session(
                            mask,
                            labels,
                            xs[32:160],
                            "guard",
                            lambda q: gold[q] ^ 1,
                            prior=orig[:3],
                            search=fit,
                        )
                    expected = (bad if wrong else points)[4]["reviewed"]
                else:
                    remaining = [
                        k for k, p in rules.items() if x is not None and p[x] == reply
                    ]
                    expected = remaining[0] if len(remaining) == 1 else c["incumbent"]
                out = predictions(expected)
                check(
                    v[name]
                    == dict(
                        program=expected,
                        correct=sum(out[x] == gold[x] for x in xs[160:]),
                        exact=int(out == gold),
                        first=out[xs[160]] == gold[xs[160]],
                        changed=int(out != before),
                    ),
                    "score drift",
                )
            if condition == "late":
                check(v["good"] == row["arms"][arm], "stage2 branch drift")
            # Four equally weighted realizations give exact 25% marginal error.
            for reg, bad_count in (
                ("reliable", 0),
                ("independent", 1),
                ("echo", 4 * int(history[x] != truth) if x in history else 1),
            ):
                for key in ("exact", "correct", "changed"):
                    total = (
                        (4 - bad_count) * v["good"][key] + bad_count * v["bad"][key]
                    ) / 4
                    totals[reg, arm, key] = total
            totals[arm, "buys"] = int(x is not None)
        result[condition] = totals
    return result


def audit(folder, original=None):
    def read(name):
        return json.loads((folder / name).read_bytes())

    plan = read("plan.json")
    report = read("report.json")
    seeds = plan["spec"]["seeds"]
    rows = [read(f"history-{s}.json") for s in seeds]
    check(
        plan["protocol_sha256"] == report["protocol"]
        and digest(rows) == report["history_digest"],
        "receipt mismatch",
    )
    totals = {t: Counter() for t in dia39.CONDITIONS}
    for seed, row in zip(seeds, rows):
        check(
            row["seed"] == seed and seed in dia39.seeds(row["panel"], report["cohort"]),
            "world drift",
        )
        if original:
            prior = json.loads((original / f"history-{seed}.json").read_bytes())
            check(
                all(prior["cases"][t] == row["cases"][t] for t in ("clean", "late")),
                "unaffected case drift",
            )
        for t, scores in rescore(row).items():
            totals[t].update(scores)
    for t, stats in totals.items():
        for reg in dia39.VERIFIERS:
            for arm, ref in report["primary"][t][reg].items():
                check(
                    stats[arm, "buys"] == ref["buys"]
                    and all(
                        stats[reg, arm, k] == ref[k if k != "changed" else "switches"]
                        for k in ("exact", "correct", "changed")
                    ),
                    "aggregate drift",
                )
    return {
        t: {k: v for k, v in stats.items() if isinstance(k, str)}
        for t, stats in totals.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--original", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, args.original), indent=2))
