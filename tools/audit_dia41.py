"""Independently reconstruct DIA-41 interviews, delayed memory and scalar scores."""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import random

from experiments import dia35, dia38, dia41
from experiments.dia03.loom import digest
from tools.audit_dia36 import check, inputs
from tools.audit_dia38 import predictions
from tools.audit_dia40 import score_options


def read_campaign(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    plan = read("plan.json")
    report = read("report.json")
    seeds = [s for p in dia41.PANELS for s in dia41.seeds(p, report["cohort"])]
    check(
        seeds == plan["spec"]["seeds"]
        and plan["protocol_sha256"] == report["protocol"],
        "protocol drift",
    )
    rows = [read(f"history-{seed}.json") for seed in seeds]
    check(
        digest(rows) == report["history_digest"] and [r["seed"] for r in rows] == seeds,
        "history drift",
    )
    return rows, report


def verify_memory(rows):
    """Reconstruct each selector by scanning only earlier transcripts."""

    def random_index(label, key, n):
        return random.Random(f"DIA41/{label}/{key}").choice(range(n))

    check(len(rows) % 24 == 0, "incomplete stream")
    for start in range(0, len(rows), 24):
        group = rows[start : start + 24]
        base = group[0]["seed"]
        switch = 5 + random_index("switch", base, 3)
        first = "AB"[random_index("assignment", base, 2)]
        for j, r in enumerate(group):
            seed = base + j
            rd = j // 2 + 1
            names = "BA" if random_index("order", base + j // 2, 2) else "AB"
            src = names[j % 2]
            check(
                (r["seed"], r["source"], r["round"], r["stream"], r["switch"])
                == (seed, src, rd, base, switch),
                "schedule drift",
            )
            noisy = (src == first) != (rd > switch)
            t = (
                "clean"
                if not noisy
                else ("mixed" if random_index("mixed", seed, 2) else "late")
            )
            check(t == r["condition"], "role drift")

            def selector(failed):
                return "learned" if failed else "guard"

            previous = group[:j]
            peers = [q for q in previous if q["source"] == src]
            expected = dict(
                guard="guard",
                learned="learned",
                pooled=selector(any(q["miss"] for q in previous[-2:])),
                recent=selector(any(q["miss"] for q in peers[-2:])),
                lifetime=selector(any(q["miss"] for q in peers)),
                three_checks=selector(
                    any(q["condition"] != "clean" for q in peers[-2:])
                ),
                privileged=selector(noisy),
            )
            check(expected == r["routes"], "audit timing or source leakage")
            # Only after checking the action do we validate this released bit.
            index = random_index("audit", seed, 3)
            x, y = r["history"][index]
            check(
                index == r["audit"]
                and r["miss"] == int(predictions(r["target"])[x] != y),
                "invalid audit",
            )


def rescore(r, model):
    seed = r["seed"]
    panel = r["panel"]
    xs = dia35.order(seed)
    gold = predictions(r["target"])
    check(
        r["target"] == dia41.targets()[panel, seed][0]
        and len(inputs(gold)) == 4 + dia41.PANELS.index(panel),
        "teacher drift",
    )
    initial = [(x, gold[x]) for x in xs[:32]]
    if r["condition"] == "mixed":
        i = random.Random(f"DIA41/early/{seed}").randrange(32)
        initial[i] = (xs[i], 1 - gold[xs[i]])
    labels = sum(y << x for x, y in initial)
    mask = sum(1 << x for x, y in initial)
    check(labels == int(r["labels"], 16), "prefix drift")
    h = r["history"]
    errors = [i for i, (x, y) in enumerate(h) if y != gold[x]]
    expected = (
        []
        if r["condition"] == "clean"
        else [random.Random(f"DIA41/late/{seed}").randrange(3)]
    )
    check(
        len(h) == 4
        and len({x for x, y in h}) == 4
        and all(x in xs[32:160] for x, y in h)
        and errors == expected,
        "invalid answers or reserved input leak",
    )
    cached = lru_cache(maxsize=6)(dia38.fit)
    for b in ("good", "bad"):
        prior = [dict(x=x, y=y) for x, y in h]
        prior[3]["y"] ^= int(b == "bad")
        _, points, nodes = dia38.session(
            mask, labels, xs[32:160], "guard", None, prior=prior, search=cached
        )
        kept = {
            predictions(e): e
            for e, _, _ in nodes
            if sum(predictions(e)[x] != y for x, y in h[:3]) <= 1
        }
        _, chosen = score_options(
            initial,
            h[:3],
            prior[3]["x"],
            prior[3]["y"],
            points[3]["reviewed"],
            points[4]["reviewed"],
            kept,
            model,
        )
        for policy in ("guard", "learned"):
            expr = chosen[policy]
            table = predictions(expr)
            check(
                r["branches"][b][policy]
                == dict(
                    program=expr,
                    exact=int(table == gold),
                    correct=sum(table[x] == gold[x] for x in xs[160:]),
                    first=table[xs[160]] == gold[xs[160]],
                ),
                "score drift",
            )
    check(cached.cache_info().misses == 6, "search count drift")
    check(
        all(r["arms"][a] == r["branches"]["good"][r["routes"][a]] for a in dia41.ARMS),
        "stage2 drift",
    )


def audit(folder):
    rows, report = read_campaign(folder)
    verify_memory(rows)
    model = json.loads(dia41.dia40.scorer.WEIGHTS.read_bytes())
    totals = Counter()
    for r in rows:
        rescore(r, model)
        for a, choice in r["routes"].items():
            for reg, weights in (("reliable", (4, 0)), ("independent", (3, 1))):
                for metric in ("exact", "correct"):
                    totals[reg, a, metric] += (
                        sum(
                            w * r["branches"][b][choice][metric]
                            for w, b in zip(weights, ("good", "bad"))
                        )
                        / 4
                    )
    for (reg, a, metric), value in totals.items():
        key = "reserved_correct" if metric == "correct" else metric
        check(report["primary"][reg][a][key] == value, "aggregate drift")
    return dict(
        streams=len(rows) // 24,
        worlds=len(rows),
        matched_choices=5 * len(rows),
        rescored_programs=4 * len(rows),
        history_digest=digest(rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
