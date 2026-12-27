"""DIA-13 paired public symbolic study. Keep the teacher outside the learner."""

import json
import random
from time import process_time_ns

from experiments.dia03.active import Forecast
from experiments.dia03.active_study import independent_target, require, teach
from experiments.dia03.loom import digest
from experiments.dia13 import TemporaryVotes

ARMS = ("baseline", "positive", "all")
BLOCKS = {
    "rare": ("rare", 5101),
    "repeat": ("rare", 5201),
    "recurring": ("recurring", 5301),
    "stable": ("stable", 5401),
    "independent": ("independent", 5501),
}


def trial(case):
    def ask(word, guesses):
        require(
            word in case.pool
            and len(set(guesses)) == len(guesses) == 7
            and guesses[0] == ""
            and sum(map(len, guesses)) == 48,
            "invalid purchase",
        )
        truth = independent_target(word, case.orders[case.words.index(word)])
        return {q: str(int(q == truth)) for q in guesses}

    start = process_time_ns()
    prior = case.prior
    steps, states = teach(prior, case.pool, ask, "within", False)
    transcript = [[s["word"], s["reply"]] for s in steps]
    acquisition_ns = process_time_ns() - start
    gold = [
        independent_target(x, o)
        for x, o in zip(case.test, case.orders[16:], strict=True)
    ]
    original = Forecast(prior)
    initial = [original.predict(x)[0][0] for x in case.test]
    reference = Forecast(states[-1])
    arms = {}
    for mode in ARMS:
        before = digest([prior, transcript])
        start = process_time_ns()
        learner = TemporaryVotes(prior, transcript, mode)
        ranks = [learner.rank(x) for x in case.test]
        elapsed = process_time_ns() - start
        require(before == digest([prior, transcript]), "mutated evidence")
        if mode == "baseline":
            require(
                ranks == [reference.predict(x)[0] for x in case.test], "baseline drift"
            )
        first = [r[0] for r in ranks]
        row = {
            "first": first,
            "correct": sum(a == b for a, b in zip(first, gold, strict=True)),
            "first_correct": first[0] == gold[0],
            "fallback": learner.fallback,
            "examined": learner.examined,
            "cpu_ns": elapsed,
        }
        if case.inactive is not None:
            restored = Forecast(json.loads(json.dumps(prior)))
            after = [restored.predict(x)[0][0] for x in case.test]
            require(after == initial, "prior changed after reset")
            row["inactive_correct"] = sum(
                a == independent_target(x, case.inactive)
                for a, x in zip(after, case.test, strict=True)
            )
        arms[mode] = row
    return {"transcript": transcript, "acquisition_ns": acquisition_ns, "arms": arms}


def compare(rows, control):
    diffs = [r["all"]["correct"] - r[control]["correct"] for r in rows]
    n = len(diffs)
    require(n >= 2, "need paired histories")
    rng = random.Random(13013)
    draws = sorted(sum(rng.choices(diffs, k=n)) for _ in range(10000))
    return {
        "delta_pp": 100 * sum(diffs) / (8 * n),
        "interval_pp": [100 * draws[i] / (8 * n) for i in (250, 9749)],
        "wins": sum(d > 0 for d in diffs),
        "losses": sum(d < 0 for d in diffs),
    }


def summarize(data):
    require(set(data) == set(BLOCKS), "missing block")
    result = {}
    for name, rows in data.items():
        require(len(rows) == 64, "incomplete block")
        if name in ("rare", "repeat", "recurring"):
            require(
                all(len({r[m]["inactive_correct"] for m in ARMS}) == 1 for r in rows),
                "retention mismatch",
            )
        result[name] = {
            "comparisons": {m: compare(rows, m) for m in ARMS[:-1]},
            "arms": {
                m: {
                    k: sum(r[m][k] for r in rows)
                    for k in ("correct", "fallback", "cpu_ns", "examined")
                }
                for m in ARMS
            },
        }
    passed = all(
        result[b]["comparisons"][m]["interval_pp"][0] > 0
        for b in ("rare", "repeat")
        for m in ARMS[:-1]
    )
    passed &= all(
        result[b]["comparisons"]["baseline"]["delta_pp"] >= -2
        for b in ("recurring", "stable")
    )
    return {
        "blocks": result,
        "decision": "REPLICATE" if passed else "HOLD",
        "scientifically_complete": False,
    }
