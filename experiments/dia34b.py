"""DIA-34B. Rebuild explanations from observations while choosing questions."""

from functools import lru_cache

import numpy as np

from experiments import dia34
from experiments.dia33 import PANELS, execute

ARMS = ("frozen", "refresh", "explore", "random")
STEPS = (0, 4, 8, 12)


def next_query(rules, pool, arm, turn):
    """No teacher or target data is available to the query policy."""
    weights = np.exp2(-np.array([s for _, s in rules], dtype=float))
    votes = np.array([[t >> x & 1 for x in pool] for t, _ in rules], dtype=float)
    prob = (weights[:, None] * votes).sum(axis=0) / weights.sum()
    rank = np.abs(prob - 0.5)
    best = int(rank.argmin())
    explore = arm == "explore" and bool(rank[best] > 0.49)
    i = 0 if arm == "random" or explore else best
    return dict(x=pool[i], p=float(prob[i]), fallback=explore, turn=turn)


def session(
    mask, labels, pool, arm, answer, *, search=dia34.committee, prior=(), stop=12
):
    """Recover an interrupted session using only its initial data and public transcript."""
    pool = list(pool)
    prior = list(prior)
    if (
        arm not in ARMS
        or not 0 <= mask < 1 << 256
        or labels & ~mask
        or not 0 <= len(prior) <= stop <= min(12, len(pool))
        or any(type(x) is not int or not 0 <= x < 256 or mask >> x & 1 for x in pool)
        or len(pool) != len(set(pool))
    ):
        raise ValueError("invalid session")
    history, snapshots = [], []
    for turn in range(stop + 1):
        if turn in STEPS:
            best, rebuilt = search(mask, labels)
            if turn == 0 or arm in ("refresh", "explore"):
                rules = rebuilt
            snapshots.append((best, tuple(t for t, _ in rules)))
        if turn == stop:
            break
        question = next_query(rules, pool, arm, turn + 1)
        x = question["x"]
        if turn < len(prior):
            saved = prior[turn]
            if (
                not isinstance(saved, dict)
                or "y" not in saved
                or any(saved.get(k) != v for k, v in question.items())
            ):
                raise ValueError("history drift")
            y = saved["y"]
        else:
            y = answer(x)
        if type(y) is not int or y not in (0, 1):
            raise ValueError("nonbinary answer")
        history.append(dict(question, y=y))
        pool.remove(x)
        mask |= 1 << x
        labels |= y << x
        rules = [(t, s + 2 * ((t >> x & 1) != y)) for t, s in rules]
    return history, snapshots


def trial(panel, seed):
    target, gold, mask, labels, pool, test = dia34.world(panel, seed)
    reserved = dia34.bits(test)
    # Memoize identical public inputs only within the current world.
    search = lru_cache(maxsize=48)(dia34.committee)

    def buy(x):
        if x not in pool:
            raise ValueError("private query")
        return gold >> x & 1

    def measure(start, arm):
        history, snapshots = session(mask, start, pool, arm, buy, search=search)
        expr, _, table = snapshots[-1][0]
        if any(execute(expr, x) != (table >> x & 1) for x in range(256)):
            raise ValueError("scalar mismatch")
        return dict(
            program=expr,
            exact=int(table == gold),
            correct=96 - ((table ^ gold) & reserved).bit_count(),
            first=not bool((table ^ gold) >> test[0] & 1),
            history=history,
            curve=[int(best[2] == gold) for best, _ in snapshots],
            covered=[gold in tables for _, tables in snapshots[:3]],
        )

    arms = {arm: measure(labels, arm) for arm in ARMS}
    clean = {arm: measure(mask & gold, arm) for arm in ARMS} if panel == "noise" else {}
    return dict(
        seed=seed,
        panel=panel,
        target=target,
        mask=hex(mask),
        labels=hex(labels),
        reserved=hex(reserved),
        arms=arms,
        clean=clean,
    )


def summarize(rows):
    report = {}
    for panel in ("primary", *PANELS):
        data = [r for r in rows if panel == "primary" or r["panel"] == panel]
        counts = {}
        for arm in ARMS:
            a = [r["arms"][arm] for r in data]
            counts[arm] = dict(
                exact=sum(v["exact"] for v in a),
                correct=sum(v["correct"] for v in a),
                curve=np.sum([v["curve"] for v in a], axis=0).tolist(),
                coverage=np.sum([v["covered"] for v in a], axis=0).tolist(),
                missed_then_failed=sum(
                    not v["covered"][0] and not v["exact"] for v in a
                ),
                fallback=sum(h["fallback"] for v in a for h in v["history"]),
            )
        draws = np.random.default_rng(34).integers(len(data), size=(10000, len(data)))
        paired = {}
        for arm in ("refresh", "explore"):
            delta = (
                np.array(
                    [
                        r["arms"][arm]["exact"] - r["arms"]["frozen"]["exact"]
                        for r in data
                    ]
                )
                * 100
            )
            paired[arm] = [
                float(delta.mean()),
                *np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
            ]
        report[panel] = dict(
            n=len(data),
            counts=counts,
            paired_pp=paired,
            accuracy_delta_pp={
                arm: (counts[arm]["correct"] - counts["random"]["correct"])
                * 100
                / (96 * len(data))
                for arm in ARMS
            },
        )
    report["checks"] = {
        m: report["primary"]["paired_pp"][m][1] > 0
        and all(report[p]["accuracy_delta_pp"][m] >= -2 for p in PANELS)
        for m in ("refresh", "explore")
    }
    report["passes"] = report["checks"]["refresh"]
    return report


def causal_probe():
    _, gold, mask, labels, pool, _ = dia34.world("balanced", 700000)
    search = lru_cache(maxsize=64)(dia34.committee)

    def queries(arm, k):
        calls = []

        def oracle(x):
            calls.append(x)
            return (gold >> x & 1) ^ int(len(calls) >= k)

        h, _ = session(mask, labels, pool, arm, oracle, search=search)
        return [(v["x"], v["p"], v["fallback"]) for v in h]

    leak = sensitivity = 0
    for arm in ARMS:
        original = queries(arm, 13)
        for k in (1, 4, 8, 12):
            altered = queries(arm, k)
            leak += int(altered[:k] != original[:k])
            sensitivity += int(altered[k:] != original[k:])
    return dict(max_future_leak=float(leak > 0), future_sensitivity=sensitivity / 12)


def resume_runner(total_steps, resume_at_step):
    from experiments.dia03.loom import digest
    import json

    _, gold, mask, labels, pool, _ = dia34.world("parity", 700001)
    states = {}

    def oracle(x):
        return gold >> x & 1

    for arm in ARMS:
        prior = []
        if resume_at_step is not None:
            history, _ = session(mask, labels, pool, arm, oracle, stop=resume_at_step)
            prior = json.loads(json.dumps(history))
        states[arm] = session(
            mask, labels, pool, arm, oracle, prior=prior, stop=total_steps
        )
    h = states["refresh"][0]
    return dict(
        weight_hash=digest(states),
        opt_step=len(h),
        data_cursor=len(h),
        last_loss=(h[-1]["p"] - h[-1]["y"]) ** 2,
    )


def diagnostics(rows, primary):
    from anra_v5.planthir.discovery_scorecard import (
        compute_iso_quality_cost_to_threshold,
        compute_shortcut_gap,
    )

    noise = [r for r in rows if r["panel"] == "noise"]
    trajectories = {}
    pairs = []
    for arm in ARMS:
        trajectories[arm] = [
            dict(step=k, metrics={"exact": c / len(rows)}, examples_seen=24 + k)
            for k, c in zip(STEPS, primary["counts"][arm]["curve"])
        ]
        pairs.append(
            dict(
                arm_id=arm,
                standard_acc=sum(r["clean"][arm]["exact"] for r in noise) / len(noise),
                counterfactual_acc=sum(r["arms"][arm]["exact"] for r in noise)
                / len(noise),
            )
        )
    return dict(
        iso_quality=compute_iso_quality_cost_to_threshold(
            trajectories, thresholds={"exact": 0.8}
        ),
        shortcut_gap=compute_shortcut_gap(pairs),
    )
