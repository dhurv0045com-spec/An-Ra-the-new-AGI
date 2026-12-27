"""DIA-19 learner. Only public wiring and purchased readings enter here."""

from itertools import combinations

import numpy as np

N = 10
ACTIONS = tuple(range(5))
TARGETS = tuple(range(5, N))


def links(edges):
    adj = [set() for _ in range(N)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    return adj


def alternatives(edges):
    for leaf, near in enumerate(links(edges)):
        if len(near) != 1:
            continue
        for dest in range(N):
            if dest != leaf and dest not in near:
                yield tuple(e for e in edges if leaf not in e) + ((leaf, dest),)


def effects(edges):
    # Removing the forced node cuts off the root's component.
    adj = links(edges)
    out = np.full((N, N), (1 << N) - 1, dtype=int)
    for action in range(N):
        for side in adj[action]:
            seen = {side}
            queue = [side]
            for v in queue:
                for u in adj[v] - seen - {action}:
                    seen.add(u)
                    queue.append(u)
            out[list(seen), action] -= sum(1 << u for u in seen)
    return out


def modes(keys, mass):
    counts = np.bincount(keys, weights=mass)
    return int(np.round(counts, 13).argmax())


class Belief:
    def __init__(self, edges, extended):
        variants = list(alternatives(edges)) if extended else []
        self.table = np.concatenate([effects(e) for e in [edges, *variants]])
        self.prior = np.ones(len(self.table))
        if extended:
            self.prior[:N] = len(variants)
        self.prior /= self.prior.sum()
        self.roots = np.arange(len(self.table)) % N

    def update(self, w, action, seen):
        mismatches = np.array(
            [int(x).bit_count() for x in self.table[:, action] ^ seen]
        )
        posterior = w * (0.05 / 0.95) ** mismatches
        return posterior / posterior.sum()

    def predict(self, w):
        return [modes(self.table[:, k], w) for k in TARGETS], modes(self.roots, w)

    def utility(self, w, actions, entropy=False):
        keys = self.table[:, actions[0]]
        for a in actions[1:]:
            keys = keys * 1024 + self.table[:, a]
        _, group = np.unique(keys, return_inverse=True)
        if entropy:
            p = np.bincount(group, weights=w)
            return float(-(p * np.log2(p)).sum())
        total = 0.0
        for k in TARGETS:
            _, ids = np.unique(self.table[:, k], return_inverse=True)
            joint = np.bincount(
                group * (ids.max() + 1) + ids,
                weights=w,
                minlength=(group.max() + 1) * (ids.max() + 1),
            )
            total += joint.reshape(group.max() + 1, -1).max(axis=1).sum()
        return float(total / len(TARGETS))

    def choose(self, w, available, method):
        choices = (
            combinations(available, 2)
            if method == "pair"
            else [(a,) for a in available]
        )
        return max(
            choices, key=lambda a: round(self.utility(w, a, method == "entropy"), 12)
        )
