"""Conjunctive extension. Learn a residual on the region an old program accepts."""

from itertools import combinations

from .workshop import counts, infer, predict


def execute(p, x):
    if p is None:
        return None
    if "both" in p:
        return int(all(execute(child, x) for child in p["both"]))
    return predict(p, x)


def solve(samples, alphabet, bank=(), scratch=False, first_fit=False):
    """Cost is integer fields in the marginal description, references cost one.
    No evaluation labels are read. Copy the executable for snapshot semantics.
    """
    if len(set(samples.values())) != 2:
        return None, 0
    good = [x for x, y in samples.items() if int(y)]
    bad = [x for x, y in samples.items() if not int(y)]
    if len(good) < 2:
        return None, 0
    choices = []
    computed = 0
    all_bad = (1 << len(bad)) - 1

    def add(p, cost, source):
        nonlocal computed
        computed += len(good) + len(bad)
        accepted = [execute(p, x) for x in good + bad]
        if not all(accepted[: len(good)]):
            return
        mask = sum((1 << i) for i, ok in enumerate(accepted[len(good) :]) if not ok)
        if mask:
            if first_fit:
                if mask == all_bad:
                    return p
                for _, old_mask, old, _ in choices:
                    if old_mask | mask == all_bad:
                        return {"both": [old, p]}
            choices.append((cost, mask, p, source))
        return None

    for p in bank:
        if hit := add(p, 1, "memory"):
            return hit, computed
    # New predicates are induced from positive support, with free integer intercept.
    f = list(alphabet) + [a + b for a in alphabet for b in alphabet]
    positive = counts(good[0])
    for symbol in f:
        if hit := add({"terms": [(symbol, 1)], "bias": positive[symbol]}, 3, "new"):
            return hit, computed
    if scratch:
        for a, b in combinations(f, 2):
            for i, j in [(1, -1), (1, 1), (1, -2), (2, -1), (1, 2), (2, 1)]:
                hit = add(
                    {
                        "terms": [(a, i), (b, j)],
                        "bias": positive[a] * i + positive[b] * j,
                    },
                    5,
                    "new",
                )
                if hit:
                    return hit, computed
    valid = [(c, p) for c, m, p, _ in choices if m == all_bad]
    for left, right in combinations(choices, 2):
        if left[1] | right[1] == all_bad:
            valid.append((1 + left[0] + right[0], {"both": [left[2], right[2]]}))
    prediction = min(valid, key=lambda pair: pair[0])[1] if valid else None
    return prediction, computed


def learn(samples, alphabet, bank):
    # Prefer a compact extension before a larger fresh description.
    solved, _ = solve(samples, alphabet, bank)
    if solved:
        return solved
    solved, _ = solve(samples, alphabet, (), True)
    if solved:
        return solved
    fallback = infer(samples, alphabet)
    return fallback[0] if fallback else None
