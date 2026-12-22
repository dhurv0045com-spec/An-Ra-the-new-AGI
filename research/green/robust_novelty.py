"""Read-only novelty screening with a bounded number of unreliable sources."""

import math
from dataclasses import dataclass
from operator import index

import torch

if __package__:
    from .novelty_memory import NoveltyMemory, _tree
else:
    from novelty_memory import NoveltyMemory, _tree


@dataclass(frozen=True)
class RobustVerdict:
    status: str
    queries: int
    # Only states that passed the source and noise checks.
    resolved: tuple[tuple[int, int], ...]
    disputed: tuple[int, ...]


def _winner(votes, faults, threshold):
    """A winner must beat every rival after any up-to-faults sources are removed."""
    totals = [sum(col) for col in zip(*votes)]
    winner = max(range(4), key=totals.__getitem__)
    for rival in range(4):
        if rival == winner:
            continue
        margins = sorted(
            (max(0, row[winner] - row[rival]) for row in votes), reverse=True
        )
        if totals[winner] - totals[rival] - sum(margins[:faults]) < threshold:
            return None
    return winner


def _screen(tree, ask, sources, faults, threshold, budget):
    resolved = []
    disputed = []
    queries = 0
    while not isinstance(tree, str):
        state, branches = tree
        votes = [[0] * 4 for _ in range(sources)]
        seen = set()
        rounds = []
        for visit in range(budget - queries):
            source = visit % sources
            answer = ask(source, state)
            queries += 1
            if len(rounds) < 3 * sources:
                rounds.append(None if answer is None else index(answer))
            # Three identical rounds with too few supporting identities for any
            # value are a reason to abstain, never a reason to choose a side.
            if (
                visit + 1 == 3 * sources
                and rounds == rounds[:sources] * 3
                and all(
                    rounds[:sources].count(y) <= faults
                    or rounds[:sources].count(y) - faults
                    <= max(rounds[:sources].count(z) for z in range(4) if z != y)
                    for y in range(4)
                )
            ):
                if len(seen) > 1:
                    disputed.append(state)
                return RobustVerdict(
                    "uncertain", queries, tuple(resolved), tuple(disputed)
                )
            if answer is None:
                continue
            y = index(answer)
            if y not in range(4):
                raise ValueError("invalid source output")
            seen.add(y)
            votes[source][y] += 1
            winner = _winner(votes, faults, threshold)
            if winner is not None:
                resolved.append((state, winner))
                tree = branches[winner]
                break
        else:
            if len(seen) > 1:
                disputed.append(state)
            return RobustVerdict("uncertain", queries, tuple(resolved), tuple(disputed))
        if len(seen) > 1:
            disputed.append(state)
    return RobustVerdict(tree, queries, tuple(resolved), tuple(disputed))


class RobustNoveltyMemory(NoveltyMemory):
    def robust_screen(
        self, views, ask, *, sources=5, faults=1, noise=0.10, risk=0.01, budget=64
    ):
        """ask(row, source, state) returns 0..3 or None. Each call costs one.

        Assume at most faults arbitrary identities per row. Each other nonmissing
        response has conditional error probability <= noise given the past.
        risk is a per-row upper bound under those assumptions. Never writes.
        """
        if views.ndim != 2 or views.shape[1] != 16 or not torch.isfinite(views).all():
            raise ValueError("bad sensor batch")
        if any(type(n) is not int for n in (sources, faults, budget)) or not (
            0 <= faults < sources and budget >= 0 and 0 <= noise < 0.5 and 0 < risk < 1
        ):
            raise ValueError("invalid source, noise or budget settings")
        threshold = (
            1
            if noise == 0
            else math.ceil(
                (math.log(12) - math.log(risk)) / (math.log1p(-noise) - math.log(noise))
            )
        )
        tree = _tree(self.known_codes())
        return [
            _screen(
                tree,
                lambda src, s, i=i: ask(i, src, s),
                sources,
                faults,
                threshold,
                budget,
            )
            for i in range(len(views))
        ]
