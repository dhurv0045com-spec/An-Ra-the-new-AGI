"""Exact finite hypothesis audit. Units and targets are integer hundredths."""
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Offer:
    # Paying one whole unit plus a fractional fee, with known outside option.
    prize: int
    outside: int
    cents: int

    def query(self, unit):
        return self.prize - (unit + self.cents) > self.outside


def acquire(offers, observe, candidates=range(201)):
    """Choose the most balanced identifiable split, retaining all consistent rules."""
    remaining = set(candidates)
    if not remaining:
        raise ValueError("Empty prior")
    pool = set(offers)
    history = []
    while len(remaining) > 1 and pool:
        def imbalance(offer):
            return abs(2*sum(offer.query(u) for u in remaining) - len(remaining))
        choice = min(pool, key=lambda o: (imbalance(o), o))
        if imbalance(choice) == len(remaining):
            break
        response = observe(choice)
        if type(response) is not bool:
            raise TypeError("A strict binary preference is required")
        remaining = {u for u in remaining if choice.query(u) == response}
        pool.remove(choice)
        history.append((choice, response, len(remaining)))
    return sorted(remaining), history


def experiment():
    # Tie convention is always take the outside option. Distinct from A13.
    fixed = [Offer(100, 10, c) for c in range(90)]
    broad = [Offer(prize, 10, 0) for prize in range(11, 211)]
    def counts(pool):
        trials = [acquire(pool, lambda x: x.query(u)) for u in range(201)]
        return dict(unique=sum(len(s) == 1 for s, _ in trials),
                    worst_queries=max(len(h) for _, h in trials),
                    true_100_range=[min(trials[100][0]), max(trials[100][0])],
                    true_100_queries=len(trials[100][1]),
                    coverage=sum(u in s for u, (s, _) in enumerate(trials)))
    return {"fixed": counts(fixed), "variable": counts(broad)}


if __name__ == "__main__":
    import json
    print(json.dumps(experiment(), indent=2))
