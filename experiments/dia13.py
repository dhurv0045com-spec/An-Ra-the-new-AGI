"""DIA-13. Temporary inference from paid binary replies, outside DIA-12."""

from collections import Counter
from itertools import permutations, product
from math import factorial, prod

from experiments.dia03.active import Forecast, observe
from experiments.dia03.grouping import columns


def mappings(rows):
    """Uniformly enumerate the bijections compatible with one prior group."""
    xs, ys = zip(*rows, strict=True)
    src, dst = columns(xs), columns(ys)
    if Counter(src) != Counter(dst):
        raise ValueError("incompatible group")
    keys = sorted(set(src))
    blocks = [[i for i, col in enumerate(src) if col == k] for k in keys]
    positions = [[i for i, col in enumerate(dst) if col == k] for k in keys]
    count = prod(factorial(len(b)) for b in blocks)
    for assignment in product(*(permutations(b) for b in blocks)):
        order = [None] * len(src)
        for indices, values in zip(positions, assignment, strict=True):
            for i, v in zip(indices, values, strict=True):
                order[i] = v
        yield tuple(order), count


def apply(word, order):
    return "".join(word[i] for i in order)


class TemporaryVotes:
    """Only the paid transcript is conditioned on a single returning skill."""

    def __init__(self, prior, transcript, mode):
        if mode not in ("baseline", "positive", "all"):
            raise ValueError("unknown arm")
        if len(prior) != 4 or len(transcript) != 3:
            raise ValueError("expected four prior pairs and three purchases")
        seen = set()

        def check(word):
            if len(word) != 8 or set(word) != {"r", "s"} or word in seen:
                raise ValueError("invalid or repeated input")
            seen.add(word)

        memory = [list(pair) for pair in prior]
        for x, y in memory:
            check(x)
            if sorted(x) != sorted(y):
                raise ValueError("invalid prior")
        constraints = []
        for x, reply in transcript:
            check(x)
            memory = observe(memory, x, reply, "within")
            hit = next((q for q, bit in reply.items() if bit == "1"), None)
            if hit or mode == "all":
                constraints.append((x, hit, frozenset(reply)))
        self.baseline = Forecast(memory)
        self.votes = Counter()
        self.examined = 0
        self.fallback = False
        if mode == "baseline":
            return
        forecast = Forecast(prior)
        for ids, rows in forecast.groups.items():
            for order, count in mappings(rows):
                self.examined += 1
                for x, hit, guesses in constraints:
                    prediction = apply(x, order)
                    if prediction != hit if hit else prediction in guesses:
                        break
                else:
                    self.votes[order] += forecast.weights[ids] / count
        self.fallback = not self.votes

    def rank(self, word):
        baseline = self.baseline.predict(word)[0]
        if not self.votes:
            return baseline
        scores = Counter()
        for order, mass in self.votes.items():
            scores[apply(word, order)] += mass
        return sorted(
            baseline, key=lambda answer: -round(scores[answer] / self.total, 12)
        )

    @property
    def total(self):
        return sum(self.votes.values())
