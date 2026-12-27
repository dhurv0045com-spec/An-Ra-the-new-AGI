"""Learn whether old observations can share one mapping of input positions."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from math import factorial, prod

from .positions import Copies, arrangements


def columns(words):
    return list(zip(*words, strict=True))


def compatible(rows):
    """A simultaneous column reordering exists iff column multisets agree."""
    if not rows:
        return True
    xs, ys = zip(*rows, strict=True)
    return Counter(columns(xs)) == Counter(columns(ys))


def partitions(rows):
    """Prefer one explanation. Enumerate unordered pairs with incremental pruning."""
    if compatible(rows):
        yield (rows,)
        return

    def visit(i, left, right):
        if i == len(rows):
            yield left, right
            return
        if compatible([*left, rows[i]]):
            yield from visit(i + 1, [*left, rows[i]], right)
        if compatible([*right, rows[i]]):
            yield from visit(i + 1, left, [*right, rows[i]])

    yield from visit(1, [rows[0]], [])


def possibilities(rows, query):
    """Number of compatible position mappings, then predicted strings with equal mass."""
    xs, ys = zip(*rows, strict=True)
    source = columns(xs)
    dest = columns(ys)
    keys = sorted(set(source))
    indices = [[i for i, v in enumerate(dest) if v == key] for key in keys]
    pieces = [
        arrangements("".join(c for c, k in zip(query, source, strict=True) if k == key))
        for key in keys
    ]
    words = []
    for chunks in product(*pieces):
        result = [""] * len(query)
        for positions, text in zip(indices, chunks, strict=True):
            for i, c in zip(positions, text, strict=True):
                result[i] = c
        words.append("".join(result))
    return prod(factorial(len(p)) for p in indices), words


@dataclass
class Grouping(Copies):
    """The observed pairs come only from paid replies, never from a task label."""

    def rank(self, word, mode):
        if mode == "single":
            return super().rank(word, "learn")
        if mode == "cold":
            return Copies().rank(word, "learn")
        if mode not in ("group", "unsplit"):
            raise ValueError(mode)
        rows = [
            (x, y)
            for x, y in self.examples
            if len(x) == len(word) and sorted(x) == sorted(y)
        ][-16:]
        baseline = super().rank(word, "learn")
        if not rows or (mode == "unsplit" and not compatible(rows)):
            return baseline
        scores = Counter()
        for split in partitions(rows):
            hypotheses = [possibilities(cluster, word) for cluster in split]
            # Uniform prior over position mappings and equal mixture over components.
            mass = prod(n for n, _ in hypotheses)
            for _, options in hypotheses:
                for y in options:
                    scores[y] += mass / len(options)
        return sorted(baseline, key=lambda w: -scores[w])
