"""Reverse search over one-hole contexts. Only public observations affect ranking."""

import numpy as np
from experiments.dia33 import FULL, LEAVES, OPS, PANELS, world, search, execute, probe

ARMS = ("hybrid", "guided", "wide", "blind")


def reverse(mask, labels, forward, collect=None):
    if labels & ~mask:
        raise ValueError("nonpublic labels")

    def score(expr, table):
        gates = len(expr) // 2
        return 2 * ((table & mask) ^ labels).bit_count() + gates, gates, expr

    best = score(forward[0], forward[2])
    winner = forward
    # Each context maps the missing subformula through two truth tables.
    beam = [(0, FULL, 0, "")]
    attempts = 0
    for _ in range(4):
        pool = {}
        for lo, hi, used, suffix in beam:

            def substitute(value, zero=lo, one=hi):
                return zero ^ ((zero ^ one) & value)

            for name, bit, table in LEAVES:
                if used & bit:
                    continue
                for token, fn in OPS.items():
                    attempts += 1
                    left = substitute(fn(0, table))
                    right = substitute(fn(FULL, table))
                    key = (left, right, used | bit)
                    pool.setdefault(key, name + token + suffix)

        def rank(item):
            (a, b, _), suffix = item
            free = (a ^ b) & mask
            unavoidable = ((a ^ labels) & mask & ~free).bit_count()
            return 8 * unavoidable + free.bit_count(), suffix

        beam = []
        for (a, b, used), suffix in sorted(pool.items(), key=rank)[:30]:
            beam.append((a, b, used, suffix))
            for name, bit, table in LEAVES:
                if bit & used:
                    continue
                attempts += 1
                pred = a ^ ((a ^ b) & table)
                if collect is not None:
                    collect.append((name + suffix, used | bit, pred))
                key = score(name + suffix, pred)
                if key < best:
                    best = key
                    winner = (name + suffix, used | bit, pred)
    return winner, attempts


def trial(panel, seed):
    target, gold, mask, labels = world(panel, seed)
    guided, _, n = search(mask, labels)
    wide, _, budget = search(mask, labels, width=24)
    blind, _, other = search(mask, labels, True, width=24)
    hybrid, extra = reverse(mask, labels, guided)
    assert n + extra <= 6548 and budget == other == 6572
    first = probe(FULL ^ mask, seed)
    outcomes = {}
    for arm, (expr, _, table) in zip(ARMS, (hybrid, guided, wide, blind), strict=True):
        if any(execute(expr, x) != (table >> x & 1) for x in range(256)):
            raise ValueError("scalar prediction drift")
        errors = table ^ gold
        outcomes[arm] = dict(
            program=expr,
            table=hex(table),
            exact=int(not errors),
            correct=208 - (errors & ~mask).bit_count(),
            first=not bool(errors >> first & 1),
            gates=len(expr) // 2,
        )
    return dict(
        panel=panel,
        seed=seed,
        target=target,
        observed=hex(mask),
        labels=hex(labels),
        proposals=n + extra,
        arms=outcomes,
    )


def summarize(rows):
    report = {}
    for p in ("primary", *PANELS):
        data = [
            r
            for r in rows
            if r["panel"] in (("chain", "noise") if p == "primary" else (p,))
        ]
        scores = {m: np.array([r["arms"][m]["exact"] for r in data]) for m in ARMS}
        draws = np.random.default_rng(33).integers(len(data), size=(10000, len(data)))
        paired = {}
        for m in ARMS[1:]:
            delta = (scores["hybrid"] - scores[m]) * 100
            paired[m] = [
                float(delta.mean()),
                *np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
            ]
        counts = {
            m: dict(
                exact=int(scores[m].sum()),
                correct=sum(r["arms"][m]["correct"] for r in data),
            )
            for m in ARMS
        }
        report[p] = dict(n=len(data), counts=counts, paired_pp=paired)
    report["passes"] = (
        all(v[1] > 0 for v in report["primary"]["paired_pp"].values())
        and report["balanced"]["paired_pp"]["guided"][0] >= -5
    )
    report["max_proposals"] = max(r["proposals"] for r in rows)
    return report
