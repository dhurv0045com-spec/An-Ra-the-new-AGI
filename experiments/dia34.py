"""DIA-34. Experiment design from disagreement among synthesized programs."""

import random

import numpy as np

from experiments.dia33 import PANELS, execute, search, world as target_world
from experiments.dia33b import reverse

ARMS = ("adaptive", "planned", "random")


def bits(xs):
    return sum(1 << x for x in xs)


def world(panel, seed):
    target, gold, _, _ = target_world(panel, seed)
    order = random.Random(seed + 5000000).sample(range(256), 256)
    initial = bits(order[:24])
    labels = gold & initial
    if panel == "noise":
        labels ^= bits(random.Random(seed + 6000000).sample(order[:24], 2))
    return target, gold, initial, labels, order[24:160], order[160:]


def fit(mask, labels, collect=None):
    forward, _, _ = search(mask, labels, collect=collect)
    return reverse(mask, labels, forward, collect=collect)[0]


def committee(mask, labels):
    pool = []
    initial = fit(mask, labels, pool)
    unique = {}
    for expr, _, table in pool:
        gates = len(expr) // 2
        score = (2 * ((table & mask) ^ labels).bit_count() + gates, gates, expr)
        if table not in unique or score < unique[table]:
            unique[table] = score
    selected = sorted(unique, key=unique.get)[:64]
    return initial, [(table, unique[table][0]) for table in selected]


def acquire(arm, committee, pool, answer, budget=12):
    if arm not in ARMS or not 0 <= budget <= len(pool) or len(set(pool)) != len(pool):
        raise ValueError("invalid purchase plan")
    vote = np.array(
        [[t >> x & 1 for x in pool] for t, _ in committee], dtype=np.float64
    )
    scores = np.array([s for _, s in committee])
    used = np.zeros(len(pool), dtype=bool)
    history = []
    for turn in range(budget):
        weights = np.exp2((scores.min() - scores).astype(float))
        prob = (weights[:, None] * vote).sum(axis=0) / weights.sum()
        rank = np.abs(prob - 0.5)
        rank[used] = np.inf
        i = turn if arm == "random" else int(rank.argmin())
        x = pool[i]
        y = answer(x)
        if y not in (0, 1):
            raise ValueError("nonbinary answer")
        used[i] = True
        history.append(dict(x=x, y=y, p=float(prob[i])))
        if arm == "adaptive":
            scores += 2 * (vote[:, i] != y)
    return history


def trial(panel, seed):
    target, gold, mask, labels, pool, test = world(panel, seed)
    original, committee_rows = committee(mask, labels)

    def evaluate(candidate):
        expr, _, table = candidate
        if any(execute(expr, x) != (table >> x & 1) for x in range(256)):
            raise ValueError("prediction drift")
        return dict(
            program=expr,
            exact=int(table == gold),
            correct=96 - ((table ^ gold) & bits(test)).bit_count(),
            first=not bool((table ^ gold) >> test[0] & 1),
        )

    arms = {}
    for arm in ARMS:

        def answer(x):
            if x not in pool:
                raise ValueError("query outside pool")
            return gold >> x & 1

        history = acquire(arm, committee_rows, pool, answer)
        if len(set(h["x"] for h in history)) != 12:
            raise ValueError("budget mismatch")
        updated = mask | bits(h["x"] for h in history)
        observed = labels | bits(h["x"] for h in history if h["y"])
        arms[arm] = dict(evaluate(fit(updated, observed)), history=history)
    return dict(
        seed=seed,
        panel=panel,
        target=target,
        mask=hex(mask),
        labels=hex(labels),
        reserved=hex(bits(test)),
        initial=evaluate(original),
        arms=arms,
    )


def summarize(rows):
    result = {}
    for panel in ("primary", *PANELS):
        data = [r for r in rows if panel == "primary" or r["panel"] == panel]
        counts = {}
        for arm in (*ARMS, "initial"):
            items = [r["initial"] if arm == "initial" else r["arms"][arm] for r in data]
            counts[arm] = {
                k: sum(item[k] for item in items) for k in ("correct", "exact")
            }
        draws = np.random.default_rng(34).integers(len(data), size=(10000, len(data)))
        paired = {}
        for arm in ARMS[1:]:
            delta = (
                np.array(
                    [
                        r["arms"]["adaptive"]["exact"] - r["arms"][arm]["exact"]
                        for r in data
                    ]
                )
                * 100
            )
            paired[arm] = [
                float(delta.mean()),
                *np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
            ]
        result[panel] = dict(
            n=len(data),
            counts=counts,
            paired_pp=paired,
            accuracy_delta_pp=(
                counts["adaptive"]["correct"] - counts["random"]["correct"]
            )
            * 100
            / (96 * len(data)),
        )
    result["passes"] = all(
        v[1] > 0 for v in result["primary"]["paired_pp"].values()
    ) and all(result[p]["accuracy_delta_pp"] >= -2 for p in PANELS)
    return result
