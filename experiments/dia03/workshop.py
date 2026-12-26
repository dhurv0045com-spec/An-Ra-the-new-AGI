"""General-purpose binary lesson. Public strings, binary feedback and a bounded
search over new descriptions. This module never imports an evaluation task."""

import random
from collections import Counter
from itertools import combinations, product
from math import gcd

from .loom import run, teach
from .loops import stress


def counts(word):
    x = Counter(word)
    x.update(word[i : i + 2] for i in range(len(word) - 1))
    return x


def match(rule, x):
    return int(sum(x.get(f, 0) * a for f, a in rule["terms"]) == rule["bias"])


def predict(program, word):
    if "terms" in program:
        return match(program, counts(word))
    return int(run(program, word))


def expressions(alphabet, order):
    """Sparse integer normals. Remove sign and multiplier duplicates."""
    features = list(alphabet)
    if order == 2:
        features += [a + b for a in alphabet for b in alphabet]
    for k in range(1, 4):
        for f in combinations(features, k):
            if order == 2 and all(len(t) == 1 for t in f):
                continue
            for a in product((-2, -1, 1, 2), repeat=k):
                if a[0] > 0 and gcd(*a) == 1:
                    yield list(zip(f, a))


def infer(samples, alphabet, order=2):
    """Make a challenger only if it fits *all* observed examples."""
    if len(set(samples.values())) < 2:
        return []
    rows = [(counts(w), int(y)) for w, y in samples.items()]
    rows.sort(key=lambda r: -r[1])
    first = rows[0][0]
    for depth in range(1, order + 1):
        pool = []
        for terms in expressions(alphabet, depth):
            bias = sum(first[f] * a for f, a in terms)
            rule = {"terms": terms, "bias": bias}
            if all(match(rule, x) == y for x, y in rows):
                pool.append(rule)
        if pool:
            return sorted(
                pool,
                key=lambda r: (len(r["terms"]), sum(abs(a) for _, a in r["terms"])),
            )
    return []


def propose(pool, alphabet, seen, seed):
    """Maximize binary disagreement in a finite unlabelled pool."""
    rng = random.Random(seed)
    words = ["".join(rng.choices(alphabet, k=rng.randrange(1, 13))) for _ in range(96)]
    best, margin = None, 0
    for w in words:
        if w in seen:
            continue
        values = counts(w)
        votes = sum(match(p, values) for p in pool)
        if min(votes, len(pool) - votes) > margin:
            best, margin = w, min(votes, len(pool) - votes)
    return best


def choose(job, allow=True):
    """Prefer the state model unless description length favors a compact rule."""
    p = job["candidate"]
    exact = p and all(run(p, x) == y for x, y in job["seen"].items())
    states = len(p["out"]) if exact else None
    if allow:
        freq = Counter(job["seen"].values())
        if min(freq["0"], freq["1"]) >= 3:
            options = infer(job["seen"], job["alphabet"])
            if options and (
                not exact
                or 1 + 2 * len(options[0]["terms"])
                < states * (1 + len(job["alphabet"]))
            ):
                return options[0]
    return p if exact else None


def teach_binary(obj, alphabet, answer, budget, seed, policy="transfer", ask=True):
    """Only the answer to the requested word may enter the learner."""
    obj.start(alphabet, seed, policy)
    j = obj.live
    swaps = []
    for step in range(budget):
        q = stress(j)
        if ask and step >= 8 and step % 8 == 0:
            options = infer(j["seen"], alphabet)
            if len(options) > 1:
                new = propose(options, alphabet, j["seen"], f"{seed}-{step}")
                if new is not None:
                    j["waiting"] = q = new
                    swaps.append(step)
        teach(j, str(int(answer(q))))
    stress(j)
    p = choose(j)
    stats = {
        "labels": j["queries"],
        "symbols": j["cost"],
        "redirected": swaps,
        "state_only": choose(j, False),
        "program": p,
    }
    if p is None:
        obj.live = None
        return stats
    if "terms" in p:
        from .loom import digest

        obj.bank.append(p)
        obj.journal.append(
            {
                "queries": j["queries"],
                "symbols": j["cost"],
                "evidence": digest(j["seen"]),
                "program": digest(p),
            }
        )
        obj.live = None
    else:
        obj.commit()
    return stats
