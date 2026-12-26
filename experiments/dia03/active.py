"""DIA-12. Choose teaching inputs using only the learner's public history."""

from collections import Counter
from math import comb, fsum, log2

from .adaptive_groups import AdaptiveGroups, hypotheses
from .grouping import possibilities
from .positions import arrangements

SELECTORS = ("random", "within", "entropy", "hit", "shape")
CONTROLS = ("scratch", "frozen", "flat", "episodic")
GUESSES = 6


class Forecast:
    """Share DIA-10 partition inference across words, preserving its vote order."""

    def __init__(self, examples):
        self.memory = AdaptiveGroups([list(pair) for pair in examples])
        self.beam = hypotheses(self.memory.examples)
        self.groups = {
            ids: [self.memory.examples[i] for i in ids]
            for _, split in self.beam
            for ids in split
        }
        self.weights = Counter()
        for weight, split in self.beam:
            for ids in split:
                self.weights[ids] += weight * len(ids)

    def predict(self, word, mode="within", *, demo=False):
        if mode not in SELECTORS + CONTROLS:
            raise ValueError(mode)
        if mode == "episodic":
            seen = dict(self.memory.examples)
            cold = self.memory.rank(word, "cold")
            return sorted(cold, key=lambda q: q != seen.get(word)), {}
        baseline = self.memory.rank(word, "single")
        if mode == "flat":
            return baseline, {}
        if not self.groups:
            parts = {(): arrangements(word)}
            weights = {(): 1.0}
            ranked = baseline
        else:
            parts = {
                ids: possibilities(rows, word)[1] for ids, rows in self.groups.items()
            }
            weights = self.weights
            scores = Counter()
            # Do not coalesce additions across the beam for the rank tie breaker.
            for weight, split in self.beam:
                for ids in split:
                    mass = weight * len(ids) / len(parts[ids])
                    for answer in parts[ids]:
                        scores[answer] += mass
            ranked = sorted(baseline, key=lambda q: -scores[q])
        if mode in CONTROLS:
            return ranked, {}

        total = fsum(weights.values())
        first = set(ranked[:GUESSES])
        distribution = Counter()
        recoverable = []
        for ids, options in parts.items():
            n = len(options)
            prob = weights[ids] / total
            for answer in options:
                distribution[answer] += prob / n
            fraction = 1 if demo else len(first.intersection(options)) / n
            recoverable.append(prob * fraction * log2(n))
        count = comb(len(word), word.count("r"))
        return ranked, {
            "within": fsum(recoverable),
            "entropy": -fsum(p * log2(p) for p in distribution.values()),
            "hit": 1.0 if demo else fsum(distribution[q] for q in ranked[:GUESSES]),
            "shape": log2(count) * (1 if demo else min(1, GUESSES / count)),
        }

    def choose(self, pool, mode, demo=False):
        """Pool order is randomized upstream. Equal scores use that order."""
        if not pool or len(pool) != len(set(pool)):
            raise ValueError("need distinct choices")
        choices = pool if mode in SELECTORS else pool[:1]
        forecasts = [self.predict(x, mode, demo=demo) for x in choices]
        if mode in SELECTORS[1:]:
            # Avoid using numerical noise to arbitrate a mathematical tie.
            index = max(
                range(len(choices)), key=lambda i: round(forecasts[i][1][mode], 12)
            )
        else:
            index = 0
        ranked, _ = forecasts[index]
        return choices[index], ranked[:GUESSES], [stats for _, stats in forecasts]


def observe(examples, word, reply, mode):
    """Only a paid positive (or a disclosed demonstration) can add a pair."""
    if mode not in SELECTORS + CONTROLS:
        raise ValueError(mode)
    memory = AdaptiveGroups([list(row) for row in examples])
    if mode == "frozen":
        return memory.examples
    if isinstance(reply, str):
        if sorted(reply) != sorted(word):
            raise ValueError("invalid demonstration")
        memory.examples.append([word, reply])
    else:
        if (
            len(reply) != 1 + GUESSES
            or reply.get("") != "0"
            or set(reply.values()) - {"0", "1"}
            or sum(v == "1" for v in reply.values()) > 1
            or any(q and sorted(q) != sorted(word) for q in reply)
        ):
            raise ValueError("invalid binary transcript")
        memory.update(word, reply)
    return memory.examples
