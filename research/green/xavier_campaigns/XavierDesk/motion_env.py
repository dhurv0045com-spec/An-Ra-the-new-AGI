"""Simulator kept separate from the learner and policy."""

import random

MOVES = (-2, -1, 1, 2)
KINDS = ("wrap", "wall", "bounce", "current")
GAINS = (-2, -1, 1, 2)


def make(kind, gain):
    def transition(x, a):
        v = x + gain * a
        if kind == "wrap":
            return v % 11
        if kind == "wall":
            return max(0, min(v, 10))
        if kind == "bounce":
            return 10 - abs(10 - v % 20)
        if kind == "current":
            return (v + (1 if x < 5 else -1)) % 11
        raise ValueError(kind)

    return [transition(x, a) for x in range(11) for a in MOVES]


def unseen(seed):
    # Each action follows a different cycle through all eleven states.
    rng = random.Random(seed)
    cols = []
    for _ in MOVES:
        order = rng.sample(range(11), 11)
        cols.append({x: order[(i + 1) % 11] for i, x in enumerate(order)})
    return [c[x] for x in range(11) for c in cols]


class Machine:
    def __init__(self, table, start):
        self._table = table
        self.position = start

    def act(self, key):
        self.position = self._table[4 * self.position + key]
        return self.position
