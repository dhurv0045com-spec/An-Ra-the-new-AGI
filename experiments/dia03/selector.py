"""DIA-09. Rank previous representations with feedback acquired before this lesson."""

from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush
from math import log2

from .elastic import Elastic
from .positions import Copies


def interleave(queues, weights):
    """Weighted round-robin by local rank. Each string is purchased at most once."""
    ranked = {}
    for queue, weight in zip(queues, weights, strict=True):
        for i, word in enumerate(queue, 1):
            ranked[word] = min(ranked.get(word, float("inf")), i / weight)
    return sorted(ranked, key=ranked.get)


def coverage(queues, limit):
    """Greedy coverage of prefix and suffix hypotheses, conditional on misses.

    Rank discounts are a heuristic prior, not calibrated probabilities. A negative
    reply eliminates both directions of every compatible hypothesis.
    """
    mass = {}
    for queue in queues:
        for i, w in enumerate(queue, 1):
            mass[w] = mass.get(w, 0) + 1 / i
    probes = dict.fromkeys(mass)
    if limit > 8:
        for w in mass:
            if len(w) == 8:
                probes.update({w + c: None for c in "rs"})

    def support(q):
        for k in range(6, len(q) + 1):
            if q[:k] in mass:
                yield (0, q[:k])
            if q[-k:] in mass:
                yield (1, q[-k:])

    active = {w: list(support(w)) for w in probes}
    excluded = set()

    def priority(q):
        return -sum(
            mass[w] for side, w in active[q] if (side, w) not in excluded
        ) / len(q)

    heap = [(priority(q), i, q) for i, q in enumerate(probes)]
    heapify(heap)
    order = []
    while heap and len(order) < 128:
        score, i, q = heappop(heap)
        new = priority(q)
        if new > score:
            heappush(heap, (new, i, q))
        elif new < 0:
            order.append(q)
            excluded.update(active[q])
    return order


@dataclass
class Selector:
    examples: list = field(default_factory=list)
    credit: list = field(default_factory=lambda: [0.0, 0.0])
    seed: int = 0
    proposals: list = field(default_factory=list)

    def rank(self, word, mode):
        narrow = Copies([(x, y) for x, y in self.examples if sorted(x) == sorted(y)])
        # Separate contradictory experiences instead of training both on all words.
        wide = Elastic(
            [(x, y) for x, y in self.examples if sorted(x) != sorted(y)], self.seed
        )
        self.proposals = [narrow.rank(word, "learn"), wide.rank(word, "learn")]
        if mode == "copies":
            return self.proposals[0]
        if mode == "elastic":
            return Elastic(self.examples, self.seed).rank(word, "learn")
        if mode == "wide":
            return self.proposals[1]
        if mode == "cold_cover":
            return coverage(
                [
                    Copies().rank(word, "learn"),
                    Elastic(seed=self.seed).rank(word, "cold"),
                ],
                8,
            )
        if mode in ("cover8", "cover9"):
            return coverage(self.proposals, int(mode[-1]))
        if mode == "equal":
            return interleave(self.proposals, [1, 1])
        if mode == "select":
            return interleave(self.proposals, [1 + 4 * c for c in self.credit])
        raise ValueError(mode)

    def update(self, word, seen, decay=0.75):
        learned = Elastic()
        learned.observe(word, seen)
        for i, queue in enumerate(self.proposals):
            if learned.examples:
                contrast = learned.examples[0][1]
                reward = (
                    1 / log2(2 + queue.index(contrast)) if contrast in queue else 0.0
                )
                self.credit[i] = decay * self.credit[i] + reward
            elif any(q in seen for q in queue[:4]):
                self.credit[i] *= decay
        self.examples = (self.examples + learned.examples)[-16:]
        self.proposals = []
