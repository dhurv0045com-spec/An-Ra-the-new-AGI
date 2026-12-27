"""Factorial follow-up on late change and the support used for question scoring."""

import random
from time import process_time_ns

import numpy as np

from experiments.dia03.active_study import independent_target, require
from experiments.dia14_15_study import paired
from experiments.dia16 import Belief, encode, mask, normalize, table, word
from experiments.dia16_study import trial as previous

BLOCKS = {
    k: 81001 + 100 * i
    for i, k in enumerate(
        ("rare", "recurring", "stable", "switch", "switch_repeat", "early", "to_rare")
    )
}
ARMS = ("filter", "last", "equal", "entropy", "value", "tilt", "probe", "joint")
PAIRS = (
    ("tilt", "equal"),
    ("tilt", "last"),
    ("joint", "value"),
    ("joint", "last"),
    ("joint", "probe"),
    ("joint", "tilt"),
)


def probes(public):
    exclude = {min(encode(w), 255 - encode(w)) for w in public}
    return [
        word(i)
        for i in random.Random(1602).sample(sorted(set(range(1, 128)) - exclude), 24)
    ]


def select(belief, pool, prior):
    # Synthetic words never depend on query values or labels.
    auxiliary = probes([x for x, _ in prior] + list(pool))
    proxy = table(auxiliary, belief.orders)
    left = [x for x in pool if x not in {q for q, _ in belief.prefix}]
    predictions = table(left, belief.orders)
    options = {}
    for mode, mass in (
        ("probe", belief.post["equal"]),
        ("joint", belief.continuing + 3 * belief.late),
    ):
        w = normalize(mass) if mass.any() else belief.prior
        scores = []
        for x, col in zip(left, predictions, strict=True):
            hist = np.bincount(col, weights=w, minlength=256)
            valid = [i for i in range(1, 255) if i.bit_count() == x.count("s")]
            guesses = sorted(valid, key=lambda i: -round(float(hist[i]), 12))[:6]
            bins = np.full(256, 6)
            bins[guesses] = np.arange(6)
            offset = 256 * bins[col]
            utility = (
                sum(
                    np.bincount(offset + target, weights=w, minlength=1792)
                    .reshape(7, 256)
                    .max(1)
                    .sum()
                    for target in proxy
                )
                / 24
            )
            scores.append([float(utility), x, [word(k) for k in guesses]])
        options[mode] = scores
    return options


def trial(case):
    record = previous(case)
    record["arms"] = {m: r for m, r in record["arms"].items() if m in ARMS}
    start = process_time_ns()
    belief = Belief(case.prior, record["prefix"])
    options = select(belief, case.pool, case.prior)
    record["options"] = options
    queries = case.test
    ties = [belief.forecast.predict(x)[0] for x in queries]
    orders = table(queries, belief.orders)
    record["shared_ns"] += process_time_ns() - start
    for mode in ("tilt", "probe", "joint"):
        start = process_time_ns()
        if mode == "tilt":
            x, reply = record["arms"]["equal"]["purchase"]
        else:
            _, x, guesses = max(options[mode], key=lambda row: round(row[0], 12))
            require(
                len(set(guesses)) == len(guesses) == 6
                and all(sorted(g) == sorted(x) for g in guesses),
                "invalid guesses",
            )
            truth = independent_target(x, case.orders[case.words.index(x)])
            reply = {q: str(int(q == truth)) for q in ["", *guesses]}
        mass = belief.continuing + (1 if mode == "probe" else 3) * belief.late
        weights = mass * mask(table([x], belief.orders)[0], reply)
        fallback = not weights.any()
        if fallback:
            weights = belief.weights(x, reply)["filter"]
        first = belief.rank(weights, queries, orders, ties)
        record["arms"][mode] = {
            "first": first,
            "first_correct": first[0] == record["gold"][0],
            "correct": sum(q == y for q, y in zip(first, record["gold"], strict=True)),
            "fallback": fallback,
            "examined": len(weights),
            "cpu_ns": process_time_ns() - start,
            "purchase": [x, reply],
            "changed_input": x != record["arms"]["equal"]["purchase"][0],
        }
    return record


def summarize(data):
    require(
        set(data) == set(BLOCKS) and all(len(rows) == 48 for rows in data.values()),
        "missing histories",
    )
    late = ("switch", "switch_repeat")
    blocks = {}
    for b, rows in data.items():
        blocks[b] = {
            "correct": {m: sum(r[m]["correct"] for r in rows) for m in ARMS},
            "paired": {
                a + "_vs_" + c: paired(rows, a, c)
                for a, c in PAIRS
                if b in late or (a, c) in (("tilt", "equal"), ("joint", "value"))
            },
        }

    def passes(arm, rival):
        key = arm + "_vs_" + rival
        return all(
            blocks[b]["paired"][key]["delta_pp"] >= -2
            for b in ("rare", "recurring", "stable")
        ) and all(
            blocks[b]["paired"][arm + "_vs_" + c]["interval_pp"][0] > 0
            for c in (rival, "last")
            for b in late
        )

    joint = passes("joint", "value") and all(
        sum(blocks[b]["correct"]["joint"] - blocks[b]["correct"][r] for b in late) > 0
        for r in ("tilt", "probe")
    )
    return {
        "blocks": blocks,
        "DIA15C": "REPLICATE" if passes("tilt", "equal") else "HOLD",
        "DIA16B": "REPLICATE" if joint else "HOLD",
        "scientifically_complete": False,
    }
