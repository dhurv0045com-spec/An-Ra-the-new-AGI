"""Induce position correspondences from binary teacher feedback across lessons."""

import random
from dataclasses import dataclass, field
from itertools import combinations

from .trust import variants


def arrangements(word):
    symbols = sorted(set(word))
    if len(symbols) > 2 or len(word) > 12:
        raise ValueError("Expected a binary word of at most 12 characters")
    if len(symbols) < 2:
        return [word]
    a, b = symbols
    return [
        "".join(a if j in slots else b for j in range(len(word)))
        for slots in combinations(range(len(word)), word.count(a))
    ]


@dataclass
class Copies:
    examples: list = field(default_factory=list)

    def rank(self, word, mode):
        basic = list(dict.fromkeys(v for _, v in variants(word)))
        if mode == "menu":
            return basic
        if mode not in ("enumerate", "learn"):
            raise ValueError(mode)
        pool = arrangements(word)
        if mode == "enumerate":
            return list(dict.fromkeys(basic + pool))
        examples = [(x, y) for x, y in self.examples if len(x) == len(word)]
        if not examples:
            return list(dict.fromkeys(basic + pool))
        # Each output position can use any input position compatible with
        # previous replies. Independent votes avoid enumerating whole programs.
        votes = []
        for i in range(len(word)):
            errors = [sum(x[j] != y[i] for x, y in examples) for j in range(len(word))]
            votes.append([word[j] for j, e in enumerate(errors) if e == min(errors)])

        def score(w):
            return sum(v.count(c) / len(v) for c, v in zip(w, votes))

        ordered = list(dict.fromkeys(basic + pool))
        return sorted(ordered, key=score, reverse=True)

    def update(self, word, seen, decay=1.0):
        # Never use the judge or the forecast itself as an answer.
        if "" not in seen:
            return
        found = {
            x
            for x, y in seen.items()
            if len(x) == len(word) and y != seen.get("") and sorted(x) == sorted(word)
        }
        if len(found) == 1:
            self.examples.append([word, found.pop()])
            self.examples = self.examples[-16:]


@dataclass
class Switch(Copies):
    misses: int = 0
    seed: int = 0

    def rank(self, word, mode):
        if mode not in ("shuffle", "switch"):
            return super().rank(word, mode)
        shuffled = arrangements(word)
        random.Random(self.seed).shuffle(shuffled)
        if mode == "shuffle":
            return shuffled
        learned = super().rank(word, "learn")
        if self.misses < 2:
            return learned
        # Retain one prediction so that a successful forecast can reopen reuse.
        return list(dict.fromkeys([learned[0], *shuffled]))

    def update(self, word, seen, decay=1.0):
        prediction = super().rank(word, "learn")[0]
        if prediction in seen and "" in seen:
            self.misses = 0 if seen[prediction] != seen[""] else self.misses + 1
        super().update(word, seen, decay)
