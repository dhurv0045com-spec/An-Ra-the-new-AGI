"""Active acquisition of four-state operators. No evaluation labels enter the learner."""

from dataclasses import dataclass
from itertools import permutations, product
from math import log
from random import Random


@dataclass(frozen=True)
class Decision:
    action: str
    rule: tuple | None
    rejected: bool
    confidence: float
    evidence: tuple


class RuleMemory:
    """Versioned context names bind once to immutable transitions."""

    def __init__(self, initial, unrestricted=False):
        self.space = tuple(
            product(range(4), repeat=4) if unrestricted else permutations(range(4))
        )
        self.index = {rule: i for i, rule in enumerate(self.space)}
        self.pool = []
        self.refs = {}
        self.base_count = len(initial)
        for key, rule in initial.items():
            rule = tuple(rule)
            if rule not in self.index:
                raise ValueError("initial rule outside hypothesis space")
            self.refs[key] = len(self.pool)
            self.pool.append(rule)

    def lookup(self, key):
        return self.pool[self.refs[key]]

    def execute(self, keys):
        y = tuple(range(4))
        for key in keys:
            rule = self.lookup(key)
            y = tuple(rule[i] for i in y)
        return y

    def acquire(
        self,
        key,
        donors,
        ask,
        *,
        budget=4,
        noise=0.0,
        policy="adaptive",
        seed=0,
        threshold=0.98,
    ):
        """Return a decision. ask(input_state) is the only label interface."""
        if key in self.refs:
            raise ValueError("use a fresh version for an existing context")
        if not 0 <= noise < 0.75 or budget < 0 or not 0 < threshold <= 1:
            raise ValueError("invalid acquisition settings")
        if policy not in (
            "adaptive",
            "legacy",
            "no_library",
            "random",
            "blind",
            "always_new",
            "forced",
            "uniform",
        ):
            raise ValueError(policy)
        first, second = (self.lookup(d) for d in donors)
        N = len(self.space)
        weights = [0.20 / N] * N
        weights[self.index[first]] += 0.55
        weights[self.index[second]] += 0.25
        if policy in ("uniform", "always_new"):
            weights = [1 / N] * N
        if policy in ("adaptive", "random"):
            # Reserve half the background mass for rules learned in this stream.
            learned = self.pool[self.base_count :]
            if learned:
                weights = [w - 0.1 / N for w in weights]
                for rule in learned:
                    weights[self.index[rule]] += 0.1 / len(learned)
        exact = noise == 0 and policy in ("adaptive", "random", "no_library")

        def ready():
            return (
                sum(w > 0 for w in weights) == 1 if exact else max(weights) >= threshold
            )

        evidence = []
        rng = Random(seed)
        if policy == "blind":
            self.refs[key] = self.refs[donors[0]]
            return Decision("reuse", first, False, weights[self.index[first]], ())
        for _ in range(budget):
            if ready():
                break
            # Symmetric response noise makes predictive entropy and mutual
            # information equivalent for ranking inputs.
            entropy = []
            for x in range(4):
                mass = [noise / 3] * 4
                for w, r in zip(weights, self.space):
                    mass[r[x]] += w * (1 - 4 * noise / 3)
                entropy.append(-sum(p * log(p) for p in mass if p > 0))
            if policy in ("random", "always_new"):
                chosen = [x for x, _ in evidence]
                x = rng.choice(
                    [i for i in range(4) if i not in chosen] or list(range(4))
                )
            else:
                x = max(range(4), key=entropy.__getitem__)
            y = ask(x)
            if y not in range(4):
                raise ValueError("response outside alphabet")
            evidence.append((x, y))
            post = [
                w * (1 - noise if r[x] == y else noise / 3)
                for r, w in zip(self.space, weights)
            ]
            total = sum(post)
            if not total:
                return Decision("abstain", None, True, 0.0, tuple(evidence))
            weights = [w / total for w in post]
        i = max(range(N), key=weights.__getitem__)
        rejected = weights[self.index[first]] <= 0.02
        if not ready() and policy not in ("always_new", "forced"):
            return Decision("abstain", None, rejected, weights[i], tuple(evidence))
        rule = self.space[i]
        if rule in self.pool and policy != "always_new":
            self.refs[key] = self.pool.index(rule)
            action = "reuse"
        else:
            self.refs[key] = len(self.pool)
            self.pool.append(rule)
            action = "grow"
        return Decision(action, rule, rejected, weights[i], tuple(evidence))
