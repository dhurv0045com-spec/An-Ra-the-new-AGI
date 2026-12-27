"""Robust acquisition under two frozen beliefs."""

import numpy as np

from experiments import dia17_study
from experiments.dia16 import encode, normalize, table

BLOCKS = {name: 101001 + 100 * i for i, name in enumerate(dia17_study.BLOCKS)}
METHODS = ("floor", "regret", "mean")
CONTROLS = ("trained_active", "legacy", "value")
ARMS = ("filter", *CONTROLS, *METHODS)
PAIRS = tuple((m, c) for m in METHODS for c in CONTROLS)


def utility(pred, index, guesses, w):
    lookup = np.full(256, 6)
    lookup[[encode(q) for q in guesses]] = np.arange(6)
    reply = lookup[pred[index]]
    return sum(
        np.bincount(256 * reply + col, weights=w, minlength=1792)
        .reshape(7, 256)
        .max(axis=1)
        .sum()
        for col in pred
    ) / len(pred)


def select(scores):
    metrics = (
        scores.min(axis=1),
        -(scores.max(axis=0) - scores).max(axis=1),
        scores.mean(axis=1),
    )
    return {
        m: max(range(len(v)), key=lambda i, v=v: round(float(v[i]), 12))
        for m, v in zip(METHODS, metrics, strict=True)
    }


def plan(state, pool, original, mass):
    legacy, left = state.choices(pool, original)
    picks = {"value": legacy["value"], "legacy": legacy["value"]}
    if not mass.any():
        return picks | dict.fromkeys((*METHODS, "trained_active"), original)
    from copy import copy

    selector = copy(state)
    selector.post = {"equal": mass}
    selector.late = np.zeros_like(mass)
    selector.continuing = mass
    trained, right = selector.choices(pool, original)
    picks["trained_active"] = trained["value"]
    old = normalize(state.post["equal"])
    if not old.any():
        old = state.prior
    new = normalize(mass)
    keep = (old + new) > 0
    pred = table(pool, state.orders[keep])
    options = []
    scores = []
    for side, entries in enumerate((left, right)):
        for i, item in enumerate(entries):
            x, guesses = item["choice"]
            if side and left[i]["choice"] == item["choice"]:
                continue
            options.append([x, guesses])
            other = utility(pred, i, guesses, (old if side else new)[keep])
            scores.append([other, item["value"]] if side else [item["value"], other])
    return picks | {m: options[i] for m, i in select(np.array(scores)).items()}


def trial(case):
    return dia17_study.trial(case, policies=ARMS, planner=plan)


def summarize(data):
    report = dia17_study.summarize(
        data,
        policies=ARMS,
        contrasts=PAIRS,
        guards=("recurring", "rare_pair", "late", "stationary"),
        decisions=dict(zip(("DIA18A", "DIA18B", "DIA18C"), METHODS, strict=True)),
    )
    report["changed"] = {
        a + "_vs_" + b: sum(
            r[a]["purchase"] != r[b]["purchase"] for rows in data.values() for r in rows
        )
        for a, b in (*PAIRS, ("floor", "regret"), ("floor", "mean"), ("regret", "mean"))
    }
    return report
