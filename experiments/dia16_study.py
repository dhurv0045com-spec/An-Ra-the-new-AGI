"""Compare nine policies with the same two-purchase prefix and budget."""

from time import process_time_ns

from experiments.dia03.active_study import independent_target, require
from experiments.dia14_15_study import BLOCKS as ORIGINAL
from experiments.dia14_15_study import paired, purchase
from experiments.dia16 import ARMS, Belief, table

BLOCKS = {k: start + 10000 for k, start in ORIGINAL.items()}


def trial(case):
    start = process_time_ns()
    transcript = purchase(case)
    prefix = transcript[:2]
    frozen = (transcript[2][0], [q for q in transcript[2][1] if q])
    pool = [x for x in case.pool if x not in {w for w, _ in prefix}]
    acquisition_ns = process_time_ns() - start
    start = process_time_ns()
    belief = Belief(case.prior, prefix)
    choices, scores = belief.choices(pool, frozen)
    queries = case.test
    ties = [belief.forecast.predict(x)[0] for x in queries]
    orders = table(queries, belief.orders)
    shared_ns = process_time_ns() - start
    gold = [independent_target(x, case.orders[case.words.index(x)]) for x in queries]
    arms = {}
    for mode in ARMS:
        start = process_time_ns()
        x, guesses = choices.get(mode, frozen)
        require(
            x in pool
            and len(guesses) == len(set(guesses)) == 6
            and all(sorted(q) == sorted(x) for q in guesses),
            "invalid purchase",
        )
        truth = independent_target(x, case.orders[case.words.index(x)])
        reply = {q: str(int(q == truth)) for q in ["", *guesses]}
        if mode not in choices:
            require(reply == transcript[2][1], "frozen reply mismatch")
        candidates = belief.weights(x, reply)
        weights = candidates.get(mode, candidates["equal"])
        fallback = not weights.any()
        if fallback and mode not in ("filter", "last", "fast"):
            weights = candidates["filter"]
        first = belief.rank(weights, queries, orders, ties)
        elapsed = process_time_ns() - start
        arms[mode] = {
            "first": first,
            "first_correct": first[0] == gold[0],
            "correct": sum(a == b for a, b in zip(first, gold, strict=True)),
            "fallback": fallback,
            "examined": len(weights),
            "cpu_ns": elapsed,
            "purchase": [x, reply],
            "changed_input": x != frozen[0],
        }
    return {
        "prior": case.prior,
        "prefix": prefix,
        "queries": list(queries),
        "gold": gold,
        "scores": scores,
        "acquisition_ns": acquisition_ns,
        "shared_ns": shared_ns,
        "arms": arms,
    }


def summarize(data):
    require(set(data) == set(BLOCKS), "missing blocks")
    blocks = {}
    late = ("switch", "switch_repeat")
    steady = ("rare", "repeat", "recurring", "stable")
    for name, rows in data.items():
        require(
            len(rows) == 64 and all(set(r) == set(ARMS) for r in rows), "incomplete"
        )
        contrasts = [("equal", "filter"), ("value", "equal")]
        if name in late:
            contrasts.extend(
                [("equal", "last"), ("value", "entropy"), ("value", "rerank")]
            )
        blocks[name] = {
            "correct": {m: sum(r[m]["correct"] for r in rows) for m in ARMS},
            "fallbacks": {m: sum(r[m]["fallback"] for r in rows) for m in ARMS},
            "changes": {m: sum(r[m]["changed_input"] for r in rows) for m in ARMS},
            "paired": {t + "_vs_" + c: paired(rows, t, c) for t, c in contrasts},
        }

    def passes(key):
        return all(blocks[b]["paired"][key]["interval_pp"][0] > 0 for b in late)

    def safe(key):
        return all(blocks[b]["paired"][key]["delta_pp"] >= -2 for b in steady)

    memory = (
        passes("equal_vs_filter")
        and passes("equal_vs_last")
        and safe("equal_vs_filter")
    )
    choice = (
        passes("value_vs_equal")
        and safe("value_vs_equal")
        and all(
            sum(blocks[b]["correct"]["value"] - blocks[b]["correct"][r] for b in late)
            > 0
            for r in ("entropy", "rerank")
        )
    )
    return {
        "blocks": blocks,
        "DIA15B": "REPLICATE" if memory else "HOLD",
        "DIA16": "REPLICATE" if choice else "HOLD",
        "scientifically_complete": False,
    }
