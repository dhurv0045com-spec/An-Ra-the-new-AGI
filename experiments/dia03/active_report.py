"""History-paired contrasts. No overlapping trials counted as replications."""

import random
from collections import Counter
from statistics import mean

from .active_study import PANELS, arms, require


def aggregate(records):
    n = len(records)
    last = [r["trajectory"][-1] for r in records]
    statuses = Counter(r["save"] for r in records)
    result = {
        "histories": n,
        "questions": 8 * n,
        "top1_by_round": [
            sum(r["trajectory"][t]["top1"] for r in records) for t in range(4)
        ],
        "top6": sum(t["top6"] for t in last),
        "mean_rank": round(mean(k for t in last for k in t["ranks"]), 4),
        "stored_by_round": [
            sum(r["trajectory"][t]["stored"] for r in records) for t in range(4)
        ],
        "positive_by_round": [
            sum(r["positives"][t] for r in records) for t in range(3)
        ],
        "procedure_exact": statuses["exact"],
        "wrong": statuses["wrong"],
        "abstain": statuses["abstain"],
        "procedure_labels": sum(r["labels"] for r in records),
        "procedure_symbols": sum(r["symbols"] for r in records),
        "hit_cost_129": sum(r["first_hit"] or 129 for r in records),
        "teacher_bits": sum(r["teacher_bits"] for r in records),
        "guess_symbols": sum(r["guess_symbols"] for r in records),
        "cpu_seconds": {
            name: round(sum(r["cpu_ns"][name] for r in records) / 1e9, 3)
            for name in records[0]["cpu_ns"]
        },
    }
    if last[0]["inactive"] is not None:
        result["inactive_top1"] = sum(t["inactive"] for t in last)
    return result


def paired(differences, denominator=8, draws=10_000):
    """Percentile interval, resampling whole paired histories with replacement."""
    n = len(differences)
    require(n >= 2 and draws >= 100, "insufficient draws")
    rng = random.Random(f"dia12/pairs/{n}")
    samples = sorted(sum(rng.choices(differences, k=n)) for _ in range(draws))

    def pct(value):
        return round(100 * value / (denominator * n), 4)

    return {
        "histories": n,
        "delta_pp": pct(sum(differences)),
        "interval_pp": [
            pct(samples[int(draws * 0.025)]),
            pct(samples[int(draws * 0.975) - 1]),
        ],
        "better": sum(d > 0 for d in differences),
        "worse": sum(d < 0 for d in differences),
        "tie": differences.count(0),
    }


def compare(pairs, rival, metric="top1", draws=10_000):
    def read(r):
        if metric == "exact":
            return int(r["save"] == "exact")
        return r["trajectory"][-1][metric]

    return paired(
        [read(pair["within"]) - read(pair[rival]) for pair in pairs],
        1 if metric == "exact" else 8,
        draws,
    )


def divergences(pairs):
    differences = []
    for pair in pairs:
        a, b = pair["within"], pair["random"]
        differences.append(
            next(
                (
                    i
                    for i, (x, y) in enumerate(zip(a["choices"], b["choices"]), 1)
                    if x != y
                ),
                0,
            )
        )
    return {
        label: differences.count(i)
        for i, label in enumerate(("same", "first", "second", "third"))
    }


def summarize(data, draws=10_000):
    panels = {}
    for name in PANELS:
        pairs = data[name]
        require(all(set(pair) == set(arms(name)) for pair in pairs), "missing arm")
        panels[name] = {
            "arms": {
                mode: aggregate([pair[mode] for pair in pairs]) for mode in arms(name)
            },
            "within_minus_random": compare(pairs, "random", draws=draws),
            "first_different_choice": divergences(pairs),
        }
        if pairs[0]["within"]["trajectory"][0]["inactive"] is not None:
            panels[name]["inactive_delta"] = compare(pairs, "random", "inactive", draws)
    pooled = data["recurring"] + data["repeat"]
    effects = {
        rival: compare(pooled, rival, draws=draws)
        for rival in arms("recurring")
        if rival != "within"
    }
    effects["exact_vs_random"] = compare(pooled, "random", "exact", draws)

    def meets(panel):
        result = panels[panel]["within_minus_random"]
        return result["delta_pp"] >= 5 and result["interval_pp"][0] > 0

    useful = meets("recurring") and meets("repeat")
    signals = {
        "repeated_gain_over_random": useful,
        "advantage_over_all_three_rivals": useful
        and all(effects[m]["interval_pp"][0] > 0 for m in ("entropy", "hit", "shape")),
        "inactive_loss_flag": [
            k
            for k, p in panels.items()
            if p.get("inactive_delta", {}).get("delta_pp", 0) < -5
        ],
        "independent_gain_flag": panels["independent"]["within_minus_random"][
            "interval_pp"
        ][0]
        > 0,
        "wrong_saves": sum(
            a["wrong"] for p in panels.values() for a in p["arms"].values()
        ),
        "promotion": False,
    }
    return {
        "panels": panels,
        "pooled_recurring_within_minus": effects,
        "decision": signals,
        "bootstrap_draws": draws,
    }
