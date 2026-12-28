"""Frozen prior and active choice under fresh schedules."""

from copy import copy
from time import process_time_ns

import numpy as np

from experiments.dia03.active_study import independent_target, require
from experiments.dia14_15_study import paired, purchase
from experiments.dia16 import Belief, encode, mask, normalize, table
from experiments.dia17 import UNIFORM, components, frozen

BLOCKS = {
    name: 91001 + 100 * i
    for i, name in enumerate(
        (
            "rare",
            "repeat",
            "recurring",
            "stable",
            "independent",
            "switch",
            "switch_repeat",
            "to_rare",
            "early",
        )
    )
}
ARMS = (
    "filter",
    "last",
    "value",
    "uniform",
    "trained",
    "uniform_active",
    "trained_active",
)
PAIRS = (
    ("trained", "filter"),
    ("trained", "uniform"),
    ("trained_active", "value"),
    ("trained_active", "uniform_active"),
)


def choose(state, pool, original, mass):
    selector = copy(state)
    selector.post = {"equal": mass}
    selector.late = np.zeros_like(mass)
    selector.continuing = mass
    return selector.choices(pool, original)[0]["value"]


def trial(case, *, policies=ARMS, planner=None):
    start = process_time_ns()
    prefix1, prefix2, (x, reply) = purchase(case)
    prefix = [prefix1, prefix2]
    original = [x, [q for q in reply if q]]
    pool = [q for q in case.pool if q not in {p for p, _ in prefix}]
    acquisition_ns = process_time_ns() - start
    start = process_time_ns()
    state = Belief(case.prior, prefix)
    model = components(state)
    mass = {"trained": frozen() @ model, "uniform": UNIFORM @ model}
    if planner is None:
        picks = {"value": state.choices(pool, original)[0]["value"]}
        for m, w in mass.items():
            picks[m + "_active"] = (
                choose(state, pool, original, w) if w.any() else original
            )
    else:
        picks = planner(state, pool, original, mass["trained"])
    queries = case.test
    ties = [state.forecast.predict(q)[0] for q in queries]
    predictions = table(queries, state.orders)
    shared_ns = process_time_ns() - start
    arms = {}
    gold = [
        independent_target(q, o) for q, o in zip(queries, case.orders[16:], strict=True)
    ]
    for m in policies:
        start = process_time_ns()
        x, guesses = picks.get(m, original)
        require(
            x in pool
            and len(guesses) == len(set(guesses)) == 6
            and all(sorted(q) == sorted(x) for q in guesses),
            "invalid purchase",
        )
        answer = independent_target(x, case.orders[case.words.index(x)])
        reply = {q: str(int(q == answer)) for q in ["", *guesses]}
        fixed = state.weights(x, reply)
        method = (
            "trained"
            if planner and m not in ("filter", "value")
            else m.removesuffix("_active")
        )
        if method in mass:
            w = mass[method] * mask(table([x], state.orders)[0], reply)
        else:
            w = fixed["equal" if m == "value" else m]
        fallback = not w.any()
        if fallback and m != "last":
            w = fixed["filter"]
        first = state.rank(w, queries, predictions, ties)
        confidence = (
            [
                float(normalize(w)[col == encode(q)].sum())
                for q, col in zip(first, predictions, strict=True)
            ]
            if w.any()
            else None
        )
        arms[m] = {
            "purchase": [x, reply],
            "first": first,
            "first_correct": gold[0] == first[0],
            "correct": sum(q == y for q, y in zip(first, gold, strict=True)),
            "fallback": fallback,
            "examined": len(w),
            "cpu_ns": process_time_ns() - start,
            "confidence": confidence,
        }
    return {
        "prior": case.prior,
        "prefix": prefix,
        "queries": list(queries),
        "gold": gold,
        "arms": arms,
        "shared_ns": shared_ns,
        "acquisition_ns": acquisition_ns,
    }


def summarize(
    data,
    *,
    policies=ARMS,
    contrasts=PAIRS,
    guards=("rare_pair", "late", "stationary"),
    decisions=None,
):
    require(
        set(data) == set(BLOCKS) and all(len(rows) == 48 for rows in data.values()),
        "missing data",
    )
    sets = {
        "overall": tuple(BLOCKS),
        "rare_pair": ("rare", "repeat"),
        "late": ("switch", "switch_repeat"),
        "stationary": ("recurring", "stable"),
        "high_shift": ("switch", "switch_repeat", "early", "to_rare"),
        "low_shift": ("rare", "repeat", "recurring", "stable"),
    }
    blocks = {}
    for name, names in {**sets, **{b: (b,) for b in BLOCKS}}.items():
        rows = [r for k in names for r in data[k]]
        blocks[name] = {
            "n": len(rows),
            "correct": {m: sum(r[m]["correct"] for r in rows) for m in policies},
            "fallbacks": {m: sum(r[m]["fallback"] for r in rows) for m in policies},
            "confidence": {
                m: sum(
                    sum(r[m]["confidence"])
                    for r in rows
                    if r[m]["confidence"] is not None
                )
                for m in policies
            },
            "scored": {
                m: sum(r[m]["confidence"] is not None for r in rows) * 8
                for m in policies
            },
        }
        if name in ("overall", *guards):
            blocks[name]["paired"] = {
                t + "_vs_" + c: paired(rows, t, c) for t, c in contrasts
            }

    def decision(mode):
        for t, c in contrasts:
            if t != mode:
                continue
            k = t + "_vs_" + c
            if blocks["overall"]["paired"][k]["interval_pp"][0] <= 0 or any(
                blocks[g]["paired"][k]["delta_pp"] < -2 for g in guards
            ):
                return "HOLD"
        return "REPLICATE"

    return {
        "blocks": blocks,
        **{
            k: decision(m)
            for k, m in (
                decisions or {"DIA17A": "trained", "DIA17B": "trained_active"}
            ).items()
        },
        "scientifically_complete": False,
    }
