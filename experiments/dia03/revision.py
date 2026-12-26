"""Addressed diagnostic. Infer a unique explanation for each existing table,
then exercise provisional corrections and downstream consequences.
"""

import json
from collections import Counter

from experiments.dia.world_dia import SKILL_TABLES as TABLES

from .loom import digest


def edges(tables):
    parents = {}
    for child, t in enumerate(tables):
        candidates = [
            (a, b)
            for a in range(child)
            for b in range(child)
            if [tables[b][x] for x in tables[a]] == t
        ]
        if len(candidates) == 1:
            parents[child] = candidates[0]
    return parents


def provisional(tables, parent, address, delta):
    new = tables.copy()
    new[address] = [(y + delta) % 23 for y in tables[address]]
    for child, (a, b) in sorted(parent.items()):
        if child != address:
            new[child] = [new[b][x] for x in new[a]]
    return new


def candidates(tables, first):
    cue, x, y = first
    delta = (y - tables[cue][x]) % 23
    global_edit = provisional(tables, edges(tables), cue, delta)
    for name in ("preserve", "local", "global", "interface", "access"):

        def prediction(q, mode=name):
            context, task, i, channel = q
            base = tables[task][i]
            if mode == "global" or (mode == "local" and context == 0):
                return global_edit[task][i]
            if (mode == "interface" and channel == 0) or (
                mode == "access" and task == cue and channel == 0
            ):
                return (base + delta) % 23
            return base

        yield name, prediction


def environment(cause, q):
    # Judge recomputes the descendants from the generator independently.
    ctx, task, x, port = q
    truth = TABLES[task][x]
    if cause == "replacement" or (cause == "exception" and ctx == 0):
        root = (TABLES[8][x] + 7) % 23
        if task == 8:
            return root
        if task in (14, 23):
            return TABLES[{14: 5, 23: 2}[task]][root]
    if port == 0 and (cause == "rename" or (cause == "retrieval" and task == 8)):
        return (truth + 7) % 23
    return truth


def diagnostic(cause, ports, restricted=False):
    bank = [TABLES[k][:] for k in range(24)]
    before = digest(bank)
    options = dict(candidates(bank, (8, 0, (bank[8][0] + 7) % 23)))
    queries = [(ctx, k, 1, p) for ctx in range(2) for k in range(24) for p in ports]
    if restricted:
        queries = [(0, 8, 1, p) for p in ports]
    log = []
    while len(options) > 1 and len(log) < 5:

        def utility(q, options=options):
            sizes = Counter(f(q) for f in options.values())
            return len(options) ** 2 - sum(n * n for n in sizes.values())

        q = max(queries, key=utility)
        if not utility(q):
            break
        answer = environment(cause, q)
        options = {n: f for n, f in options.items() if f(q) == answer}
        log.append([q, answer, list(options)])
    assert digest(bank) == before
    if len(options) != 1:
        return {"trace": log, "decision": "uncertain", "survivors": list(options)}
    name, fn = next(iter(options.items()))
    held = [
        (ctx, k, i, p)
        for ctx in range(2)
        for k in range(24)
        for i in range(2, 23)
        for p in (0, 1)
    ]
    wrong = sum(fn(q) != environment(cause, q) for q in held)
    return {"trace": log, "decision": name, "errors": wrong, "n": len(held)}


def study():
    bank = [TABLES[k] for k in range(24)]
    links = edges(bank)
    revised = provisional(bank, links, 8, 7)
    delta = {
        str(i): sum(x != y for x, y in zip(a, b))
        for i, (a, b) in enumerate(zip(bank, revised))
        if a != b
    }
    cases = ("glitch", "exception", "replacement", "rename", "retrieval")
    return {
        "links": {k: links[k] for k in [14, 23]},
        "snapshot_errors": delta,
        "full": {c: diagnostic(c, (0, 1)) for c in cases},
        "restricted": {c: diagnostic(c, (0,), True) for c in cases},
        "unavailable": {
            c: {"decision": "uncertain", "observed": [8, 0, (bank[8][0] + 7) % 23]}
            for c in cases
        },
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
