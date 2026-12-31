"""Verify the recorded interviews and frozen choices without the DIA-40 scorer."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import random

from experiments import dia35, dia38, dia40
from experiments.dia03.loom import digest
from tools.audit_dia36 import check, inputs
from tools.audit_dia38 import predictions


def score_options(initial, h, x, y, base, guard, kept, model):
    choices = {predictions(guard): guard}
    choices.setdefault(predictions(base), base)
    for p, expr in kept.items():
        choices.setdefault(p, expr)
    features = {}
    for p, expr in choices.items():
        a = sum(p[q] != v for q, v in initial)
        b = sum(p[q] != v for q, v in h)
        c = int(p[x] != y)
        features[expr] = (
            a,
            b,
            c,
            sum(not ch.isdigit() for ch in expr),
            int(p in kept),
            int(p == predictions(base)),
            int(p == predictions(guard)),
            int(a + b == 0),
        )

    def penalty(expr):
        a, b, c, d, *_ = features[expr]
        return 2 * (a + b + c) + d

    selected = {"guard": guard, "penalty": min(features, key=penalty)}
    for arm in ("shuffled", "learned"):
        w = model[arm]["coefficients"]
        selected[arm] = max(
            features,
            key=lambda e: sum(x * y for x, y in zip(w, features[e], strict=True)),
        )
    return choices, selected


def rescore(row, model):
    seed, panel = row["seed"], row["panel"]
    xs = dia35.order(seed)
    gold = predictions(row["target"])
    check(
        row["target"] == dia40.targets()[panel, seed][0]
        and len(inputs(gold)) == 4 + dia40.PANELS.index(panel),
        "wrong function",
    )
    mask = sum(1 << x for x in xs[:32])
    i = seed % 1000 % 3
    turn = random.Random(f"DIA40/late/{seed - i}").sample([1, 2, 3], 3)[i]
    early = random.Random(f"DIA40/early/{seed}").randrange(32)
    fit = lru_cache(maxsize=32)(dia38.fit)
    totals = Counter()
    for t in dia40.CONDITIONS:
        case = row["cases"][t]
        h = case["history"]
        initial = [
            (q, gold[q] ^ int(t == "mixed" and j == early))
            for j, q in enumerate(xs[:32])
        ]
        labels = sum(v << x for x, v in initial)
        check(int(case["labels"], 16) == labels and len(h) == 3, "initial drift")
        flip = 0 if t == "clean" else turn
        check(
            case["flip"] == flip
            and [j for j, (q, v) in enumerate(h, 1) if v != gold[q]]
            == ([flip] if flip else []),
            "wrong error timing",
        )
        check(case["good"]["x"] == case["bad"]["x"], "future answer leak")
        for b in ("good", "bad"):
            v = case[b]
            x, y = v["x"], v["y"]
            check(y == gold[x] ^ int(b == "bad"), "final corruption drift")
            obs = h + [[x, y]]
            check(
                len({q for q, _ in obs}) == 4 and all(q in xs[32:160] for q, _ in obs),
                "query leak",
            )
            _, points, nodes = dia38.session(
                mask,
                labels,
                xs[32:160],
                "guard",
                None,
                prior=[dict(x=q, y=z) for q, z in obs],
                search=fit,
            )
            base = points[3]["reviewed"]
            guard = points[4]["reviewed"]
            kept = {
                predictions(e): e
                for e, _, _ in nodes
                if sum(predictions(e)[q] != z for q, z in h) <= 1
            }
            choices, selected = score_options(
                initial, h, x, y, base, guard, kept, model
            )
            check(
                base == case["incumbent"]
                and list(choices.values()) == v["options"]
                and int(gold in choices) == v["covered"],
                "menu drift",
            )
            check(selected == v["programs"], "ranking drift")
            for arm, expr in selected.items():
                p = predictions(expr)
                check(
                    v["scores"][arm]
                    == dict(
                        exact=int(p == gold),
                        program=expr,
                        correct=sum(p[q] == gold[q] for q in xs[160:]),
                        first=p[xs[160]] == gold[xs[160]],
                        changed=int(p != predictions(guard)),
                    ),
                    "prediction drift",
                )
            if t == "late" and b == "good":
                check(v["scores"] == row["arms"], "stage2 branch drift")
            for reg, weight in (
                ("reliable", float(b == "good")),
                ("independent", 0.75 if b == "good" else 0.25),
            ):
                totals[t, reg, "covered"] += weight * int(gold in choices)
                for arm, expr in selected.items():
                    p = predictions(expr)
                    totals[t, reg, arm, "exact"] += weight * int(p == gold)
                    totals[t, reg, arm, "correct"] += weight * sum(
                        p[q] == gold[q] for q in xs[160:]
                    )
                    totals[t, reg, arm, "repaired"] += weight * int(
                        p == gold != predictions(guard)
                    )
                    totals[t, reg, arm, "damaged"] += weight * int(
                        p != gold == predictions(guard)
                    )
    check(fit.cache_info().misses == row["fits"], "search count drift")
    return totals


def audit(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    model = json.loads(dia40.scorer.WEIGHTS.read_bytes())
    report = read("report.json")
    plan = read("plan.json")
    check(
        digest(model) == report["calibration"]
        and plan["protocol_sha256"] == report["protocol"],
        "calibration or protocol drift",
    )
    seeds = plan["spec"]["seeds"]
    rows = [read(f"history-{seed}.json") for seed in seeds]
    check(digest(rows) == report["history_digest"], "artifact drift")
    totals = Counter()
    for seed, row in zip(seeds, rows):
        check(
            row["seed"] == seed and seed in dia40.seeds(row["panel"], report["cohort"]),
            "world drift",
        )
        totals.update(rescore(row, model))
    for t in dia40.CONDITIONS:
        for reg in dia40.REGIMES:
            stats = report["primary"][t][reg]
            check(totals[t, reg, "covered"] == stats["covered"], "coverage drift")
            for arm in dia40.ARMS:
                for key in ("exact", "correct", "repaired", "damaged"):
                    check(
                        totals[t, reg, arm, key] == stats[arm][key], "aggregate drift"
                    )
    return dict(worlds=len(rows), menus=len(rows) * 6, selections=len(rows) * 6 * 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
