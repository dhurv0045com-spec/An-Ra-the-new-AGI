"""Teacher, hidden switch schedules, independent scoring and registered comparisons."""

from dataclasses import replace
from time import process_time_ns

from experiments.dia03.active_study import independent_target, require, teach, world
from experiments.dia03.loom import digest
from experiments.dia13_study import compare
from experiments.dia14_15 import ARMS, predict

BLOCKS = {
    "rare": 61001,
    "repeat": 61101,
    "recurring": 61201,
    "stable": 61301,
    "independent": 61401,
    "switch": 61501,
    "switch_repeat": 61601,
    "to_rare": 61701,
    "early": 61801,
}
SWITCH = {"switch": 2, "switch_repeat": 2, "early": 1, "to_rare": 2}


def purchase(case):
    def ask(x, qs):
        require(
            x in case.pool
            and len(qs) == len(set(qs)) == 7
            and qs[0] == ""
            and sum(map(len, qs)) == 48,
            "invalid purchase",
        )
        y = independent_target(x, case.orders[case.words.index(x)])
        return {q: str(int(q == y)) for q in qs}

    steps, _ = teach(case.prior, case.pool, ask, "within", False)
    return [[s["word"], s["reply"]] for s in steps]


def panel(name, seed):
    require(name in BLOCKS, "bad panel")
    regime = {"repeat": "rare", "to_rare": "rare"}.get(name, name)
    case = world("recurring" if name in SWITCH and name != "to_rare" else regime, seed)
    if name not in SWITCH:
        return case
    # Bind the first k purchases to the old rule by running just the
    # public policy on the old world. No rule ID is exposed in the lesson.
    a, b = case.orders[-1], case.inactive
    if name == "to_rare":
        a, b = b, a
    orders = case.orders[:4]
    old = replace(case, orders=orders + (a,) * 20)
    prefix = purchase(old)[: SWITCH[name]]
    early = {x for x, _ in prefix}
    new = replace(
        case,
        orders=orders + tuple(a if x in early else b for x in case.words[4:]),
        inactive=a,
    )
    require(purchase(new)[: len(prefix)] == prefix, "policy anticipates switch")
    return new


def trial(case):
    start = process_time_ns()
    transcript = purchase(case)
    acquisition_ns = process_time_ns() - start
    prior = case.prior
    before = digest([prior, transcript])
    arms, info = predict(prior, transcript, case.test)
    require(before == digest([prior, transcript]), "memory mutated")
    gold = [
        independent_target(x, o)
        for x, o in zip(case.test, case.orders[16:], strict=True)
    ]
    require(gold == [case.answer(x) for x in case.test], "judge disagreement")
    for arm in arms.values():
        arm["correct"] = sum(x == y for x, y in zip(arm["first"], gold, strict=True))
        arm["first_correct"] = arm["first"][0] == gold[0]
    return dict(
        prior=prior,
        transcript=transcript,
        queries=list(case.test),
        gold=gold,
        arms=arms,
        acquisition_ns=acquisition_ns,
        **info,
    )


def paired(rows, treatment, control):
    return compare([{"all": r[treatment], "rival": r[control]} for r in rows], "rival")


def summarize(data):
    require(set(data) == set(BLOCKS), "incomplete panels")
    blocks = {}
    for name, rows in data.items():
        require(
            len(rows) == 64 and all(set(r) == set(ARMS) for r in rows),
            "incomplete histories",
        )
        require(
            all(r["positive"]["examined"] == r["all"]["examined"] > 0 for r in rows),
            "unequal search",
        )
        contrasts = [("all", "positive"), ("all", "baseline"), ("filter", "all")]
        if name in SWITCH:
            contrasts.extend([("filter", "last"), ("filter", "suffix")])
        blocks[name] = {
            "correct": {m: sum(r[m]["correct"] for r in rows) for m in ARMS},
            "fallbacks": {m: sum(r[m]["fallback"] for r in rows) for m in ARMS},
            "examined": sum(r["all"]["examined"] for r in rows),
            "paired": {a + "_vs_" + b: paired(rows, a, b) for a, b in contrasts},
        }

    def wins(block, key):
        return blocks[block]["paired"][key]["interval_pp"][0] > 0

    def tolerate(block, key):
        return blocks[block]["paired"][key]["delta_pp"] >= -2

    stationary = ("rare", "repeat", "recurring", "stable")
    late = ("switch", "switch_repeat")
    d14 = all(
        wins(b, c)
        for b in stationary[:2]
        for c in ("all_vs_positive", "all_vs_baseline")
    )
    d14 &= all(tolerate(b, "all_vs_baseline") for b in stationary[2:])
    d15 = all(wins(b, "filter_vs_all") for b in late)
    d15 &= all(tolerate(b, "filter_vs_all") for b in stationary)
    d15 &= all(
        sum(blocks[b]["correct"]["filter"] - blocks[b]["correct"][r] for b in late) >= 0
        for r in ("last", "suffix")
    )
    return {
        "blocks": blocks,
        "DIA14": "REPLICATE" if d14 else "HOLD",
        "DIA15": "REPLICATE" if d15 else "HOLD",
        "scientifically_complete": False,
    }
