"""Rank binary probes using correspondences induced from earlier observations."""

import random
from collections import Counter
from dataclasses import dataclass, field
from itertools import product
from math import log


@dataclass
class Elastic:
    examples: list = field(default_factory=list)
    seed: int = 0

    def observe(self, source, seen):
        """Retain only a unique shortest observed contrast. No judge calls."""
        if not source or "" not in seen:
            return
        changed = [w for w, y in seen.items() if y != seen[""] and 6 <= len(w) <= 8]
        if not changed:
            return
        n = min(map(len, changed))
        best = [w for w in changed if len(w) == n]
        if len(best) == 1:
            self.examples.append([source, best[0]])
            self.examples = self.examples[-16:]

    def distributions(self, source, examples):
        """Predict individual output symbols by marginalizing over noisy copy rules."""
        n = len(examples[0][1])
        dist = []
        for i in range(n):
            weights = Counter()
            for j, ch in enumerate(source):
                errors = sum(x[j] != y[i] for x, y in examples)
                weights[ch] += 0.04**errors
                weights["s" if ch == "r" else "r"] += 0.04 ** (len(examples) - errors)
            total = sum(weights.values())
            dist.append({c: log(max(1e-12, w / total)) for c, w in weights.items()})
        return dist

    def rank(self, word, mode):
        if not word or set(word) - set("rs"):
            raise ValueError("Expected a binary rs string")
        if mode not in ("learn", "cold", "broken", "length"):
            raise ValueError(mode)
        pool = ["".join(row) for n in (8, 7, 6) for row in product("rs", repeat=n)]
        rng = random.Random(self.seed)
        rng.shuffle(pool)
        # Long probes can also reveal shorter prefix or suffix rules.
        pool.sort(key=len, reverse=True)
        pairs = [(x, y) for x, y in self.examples if len(x) == len(word)]
        if mode == "cold" or not pairs:
            return pool
        width = Counter(len(y) for _, y in pairs).most_common(1)[0][0]
        pairs = [(x, y) for x, y in pairs if len(y) == width]
        if mode == "broken":
            pairs = [
                (x, pairs[(k + 1) % len(pairs)][1]) for k, (x, _) in enumerate(pairs)
            ]
        pool.sort(key=lambda q: len(q) != width)
        if mode == "length":
            return pool
        dist = self.distributions(word, pairs)

        def score(q):
            if len(q) != width:
                return float("-inf")
            return sum(row[ch] for ch, row in zip(q, dist))

        return sorted(pool, key=score, reverse=True)


def completions(programs, source):
    """When a uniform-width table has one unseen context, try every filling."""
    from .induce import apply_rule, tokens

    if not source:
        return []
    for rule in programs:
        if rule["phase"] != 0 or rule["score"] <= 0:
            continue
        table = rule["table"]
        widths = {len(v) for v in table.values()}
        keys = tokens(source, rule["reverse"], rule["depth"])
        missing = set(keys) - set(table)
        if len(widths) != 1 or len(missing) != 1:
            continue
        width = next(iter(widths))
        key = next(iter(missing))
        return [
            apply_rule({**rule, "table": {**table, key: "".join(v)}}, source)
            for v in product("01", repeat=width)
        ]
    return []


def recover(job, source, memory):
    """Interleave proposals so one tentative guess cannot exhaust the budget."""
    options = completions(job["rules"], source)
    if not options:
        return False
    queues = [
        memory.rank("".join(job["alphabet"][int(i)] for i in word), "learn")
        for word in options
    ]
    job["analogies"] = list(
        dict.fromkeys(q for group in zip(*queues, strict=True) for q in group)
    )
    return True
