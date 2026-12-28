"""DIA-33. Synthesize small Boolean programs from sparse observations."""

from itertools import combinations
import math
import operator
import random

import numpy as np

OPS = {"&": operator.and_, "|": operator.or_, "^": operator.xor}
PANELS = ("chain", "balanced", "noise", "parity")
ARMS = ("guided", "blind", "fixed", "tree", "shuffled")
FULL = (1 << 256) - 1
# A bit at position x is the output on input x. No target labels are cached.
LEAVES = [
    (str(i), 1 << i, sum(((x >> i) & 1) << x for x in range(256))) for i in range(8)
]


def join(left, right, symbol):
    a, u, p = left
    b, v, q = right
    if u & v:
        raise ValueError("repeated feature")
    return a + b + symbol, u | v, OPS[symbol](p, q)


PAIRS = [join(a, b, op) for a, b in combinations(LEAVES, 2) for op in OPS]


def execute(program, x):
    """Independent scalar evaluator for replaying a postfix explanation."""
    stack = []
    for token in program:
        if token in OPS:
            b = stack.pop()
            stack.append(OPS[token](stack.pop(), b))
        else:
            stack.append((x >> int(token)) & 1)
    if len(stack) != 1:
        raise ValueError("invalid expression")
    return stack[0]


def world(panel, seed):
    g = random.Random(seed)
    leaves = g.sample(LEAVES, 4 if panel in ("chain", "balanced") else 5)

    def combine(a, b):
        return join(a, b, "^" if panel == "parity" else g.choice(tuple(OPS)))

    if panel == "balanced":
        target = combine(combine(*leaves[:2]), combine(*leaves[2:]))
    else:
        target = leaves[0]
        for b in leaves[1:]:
            target = combine(target, b)
    xs = random.Random(seed + 1000000).sample(range(256), 48)
    mask = sum(1 << x for x in xs)
    labels = target[2] & mask
    if panel == "noise":
        labels ^= sum(1 << x for x in g.sample(xs, 2))
    return target[0], target[2], mask, labels


def search(mask, labels, blind=False, width=16, collect=None):
    if labels & ~mask:
        raise ValueError("nonpublic labels")

    def key(candidate):
        expr, _, table = candidate
        errors = ((table & mask) ^ labels).bit_count()
        gates = len(expr) // 2
        return 2 * errors + gates, gates, expr

    # Seed the blind library once per call, independently of world or labels.
    rng = random.Random(33)
    pool = {2: PAIRS.copy(), 3: [], 4: [], 5: []}
    fixed = min(LEAVES + PAIRS, key=key)
    for size in (2, 3, 4):
        candidates = pool[size]
        beam = (
            rng.sample(candidates, width)
            if blind
            else sorted(candidates, key=key)[:width]
        )
        for step, atoms in ((1, LEAVES), (2, PAIRS)):
            if size + step > 5:
                continue
            out = pool[size + step]
            for left in beam:
                for right in atoms:
                    if not left[1] & right[1]:
                        for op in OPS:
                            out.append(join(left, right, op))
    if collect is not None:
        collect.extend(LEAVES)
        for candidates in pool.values():
            collect.extend(candidates)
    winner = min([fixed] + [min(pool[k], key=key) for k in (3, 4, 5)], key=key)
    return winner, fixed, len(LEAVES) + sum(map(len, pool.values()))


def tree(mask, labels):
    """ID3 with majority fallback on a branch absent from observations."""

    def entropy(sub):
        n = sub.bit_count()
        p = (sub & labels).bit_count()
        if not p or p == n:
            return 0
        return n * math.log2(n) - p * math.log2(p) - (n - p) * math.log2(n - p)

    def fit(sub, available):
        if not available or not entropy(sub):
            return int(2 * (sub & labels).bit_count() > sub.bit_count())

        def cost(i):
            yes = sub & LEAVES[i][2]
            return entropy(yes) + entropy(sub ^ yes), i

        i = min(available, key=cost)
        yes = sub & LEAVES[i][2]
        rest = available - {i}
        if yes in (0, sub):
            return fit(sub, rest)
        return [i, fit(sub ^ yes, rest), fit(yes, rest)]

    return fit(mask, set(range(8)))


def tree_apply(model, x):
    while isinstance(model, list):
        model = model[1 + ((x >> model[0]) & 1)]
    return model


def probe(mask, seed):
    return random.Random(seed + 3000000).choice(
        [x for x in range(256) if mask >> x & 1]
    )


def trial(panel, seed):
    target, gold, mask, labels = world(panel, seed)
    guided, fixed, n = search(mask, labels)
    blind, _, budget = search(mask, labels, True)
    assert n == budget
    observed = [x for x in range(256) if mask >> x & 1]
    shuffled = sum(
        1 << x
        for x in random.Random(seed + 2000000).sample(observed, labels.bit_count())
    )
    control, _, _ = search(mask, shuffled)
    model = tree(mask, labels)
    outcomes = {}
    first = probe(FULL ^ mask, seed)
    for arm, c in zip(ARMS, (guided, blind, fixed, None, control), strict=True):
        if c is None:
            program = model
            table = sum(tree_apply(model, x) << x for x in range(256))
        else:
            program, _, table = c
            if any(execute(program, x) != (table >> x & 1) for x in range(256)):
                raise ValueError("scalar prediction drift")
        errors = table ^ gold
        outcomes[arm] = dict(
            program=program,
            table=hex(table),
            exact=int(errors == 0),
            correct=208 - (errors & ~mask).bit_count(),
            first=not bool(errors >> first & 1),
            gates=None if c is None else len(program) // 2,
        )
    return dict(
        panel=panel,
        seed=seed,
        target=target,
        observed=hex(mask),
        labels=hex(labels),
        proposals=n,
        arms=outcomes,
    )


def summarize(rows):
    result = {}
    for panel in ("primary", *PANELS):
        data = [
            r
            for r in rows
            if r["panel"] in (PANELS[:2] if panel == "primary" else (panel,))
        ]
        counts = {}
        for arm in ARMS:
            a = [r["arms"][arm] for r in data]
            counts[arm] = dict(
                exact=sum(s["exact"] for s in a),
                correct=sum(s["correct"] for s in a),
                mean_gates=None
                if arm == "tree"
                else sum(s["gates"] for s in a) / len(a),
            )
        draws = np.random.default_rng(33).integers(len(data), size=(10000, len(data)))
        paired = {}
        for arm in ARMS[1:]:
            key = "correct" if arm == "shuffled" else "exact"
            delta = (
                np.array([r["arms"]["guided"][key] - r["arms"][arm][key] for r in data])
                * 100
                / (208 if key == "correct" else 1)
            )
            paired[arm] = [
                float(delta.mean()),
                *np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
            ]
        result[panel] = dict(n=len(data), counts=counts, paired_pp=paired)
    result["passes"] = all(v[1] > 0 for v in result["primary"]["paired_pp"].values())
    result["proposals"] = rows[0]["proposals"]
    return result
