"""Verified source feedback and conservative scheduling for five stable identities."""

from itertools import combinations
from operator import index

import torch

if __package__:
    from .robust_novelty import RobustNoveltyMemory, RobustVerdict, _screen, _tree
else:
    from robust_novelty import RobustNoveltyMemory, RobustVerdict, _screen, _tree

PAIRS = tuple(combinations(range(5), 2))
COUNTERS = ("cursor", "cursor_skill", "cursor_route")


class SourceTrustMemory(RobustNoveltyMemory):
    """Learn only from externally checked labels. Screening never trains itself."""

    def __init__(self, bank):
        super().__init__(bank)
        # All four counters are bounded by 205. Narrowing frees 24 bytes.
        for name in COUNTERS:
            setattr(bank, name, getattr(bank, name).short())
        # Verified rounds, 5 wrong, 5 missing, 10 matching wrong outputs.
        self.register_buffer("history", torch.zeros(21, dtype=torch.uint8))
        if self.nbytes() > bank.LIMIT:
            raise ValueError("memory limit exceeded")

    @classmethod
    def restore(cls, net, state, threshold=0.79):
        raw = dict(state)
        stats = raw.pop("history", None)
        base = RobustNoveltyMemory.restore(net, raw, threshold)
        obj = cls(base.bank)
        obj.views, obj.answers = base.views, base.answers
        if stats is not None:
            if (
                stats.shape != (21,)
                or stats.dtype != torch.uint8
                or int(stats[0]) > 64
                or (stats[1:] > stats[0]).any()
            ):
                raise ValueError("invalid trust checkpoint")
            obj.history.copy_(stats)
        return obj

    def feedback(self, truth, answers):
        """Record one independently verified state and five contemporaneous reports."""
        y = index(truth)
        values = [None if v is None else index(v) for v in answers]
        if (
            len(values) != 5
            or y not in range(4)
            or any(v is not None and v not in range(4) for v in values)
        ):
            raise ValueError("invalid verified panel")
        wrong = [v is not None and v != y for v in values]
        missing = [v is None for v in values]
        shared = [wrong[i] and values[i] == values[j] for i, j in PAIRS]
        if int(self.history[0]) >= 64:
            self.history.floor_divide_(2)
        self.history.add_(
            torch.tensor([1, *wrong, *missing, *shared], dtype=torch.uint8)
        )

    def profile(self):
        """Return transient diagnostics, ordered representatives and shared-error edges."""
        n, *counts = self.history.tolist()
        errors, missing = counts[:5], counts[5:10]
        reliability = [(n - errors[i] - missing[i] + 1) / (n + 2) for i in range(5)]
        groups = [{i} for i in range(5)]
        edges = []
        for (i, j), both in zip(PAIRS, counts[10:]):
            # Exclude ordinary coincidence. Also flag near-identical wrong histories.
            if both >= 3 and (
                both * n >= 2 * errors[i] * errors[j]
                or 4 * both >= 3 * max(errors[i], errors[j])
            ):
                edges.append((i, j))
                merged = groups[i] | groups[j]
                for k in merged:
                    groups[k] = merged
        selected = []
        for i in sorted(range(5), key=reliability.__getitem__, reverse=True):
            if n >= 16 and reliability[i] >= 0.70 and groups[i].isdisjoint(selected):
                selected.append(i)
        return reliability, edges, selected

    def adaptive_screen(self, views, ask, *, budget=64, noise=0.10, risk=0.01):
        """Schedule one representative per group, preserving the one-fault veto."""
        _, _, selected = self.profile()
        if len(selected) < 2:
            if (
                views.ndim != 2
                or views.shape[1] != 16
                or not torch.isfinite(views).all()
            ):
                raise ValueError("bad sensor batch")
            if (
                type(budget) is not int
                or budget < 0
                or not 0 <= noise < 0.5
                or not 0 < risk < 1
            ):
                raise ValueError("invalid screening settings")
            return [RobustVerdict("uncertain", 0, (), ()) for _ in views]
        return self.robust_screen(
            views,
            lambda row, src, state: ask(row, selected[src], state),
            sources=len(selected),
            faults=1,
            budget=budget,
            noise=noise,
            risk=risk,
        )

    def monitored_screen(self, views, ask, verify, *, budget=64, interval=8):
        """Monitor drift with independent spot checks and one dispute check per row.

        Returns (results, trusted calls). The source budget includes spot checks.
        Verified answers must come from outside the five-source panel.
        """
        if views.ndim != 2 or views.shape[1] != 16 or not torch.isfinite(views).all():
            raise ValueError("bad sensor batch")
        if (
            type(budget) is not int
            or budget < 0
            or type(interval) is not int
            or interval < 1
        ):
            raise ValueError("invalid budget or interval")
        known = self.known_codes()
        tree = _tree(known)
        results = []
        trusted = 0
        for i in range(len(views)):
            spent = 0
            gold = {}
            if i % interval == 0 and budget >= 5:
                s = (i // interval) % 4
                panel = [ask(i, j, s) for j in range(5)]
                gold[s] = index(verify(i, s))
                self.feedback(gold[s], panel)
                trusted += 1
                spent = 5
            _, _, selected = self.profile()
            if len(selected) < 2:
                results.append(RobustVerdict("uncertain", spent, (), ()))
                continue
            # The default 10% noise and 1% row risk imply a margin of four.
            raw = _screen(
                tree,
                lambda src, s, row=i, ids=selected: ask(row, ids[src], s),
                len(selected),
                1,
                4,
                budget - spent,
            )
            evidence = dict(raw.resolved)
            disputed = list(raw.disputed)
            if gold and any(
                evidence.get(k, v) != v and k not in disputed for k, v in gold.items()
            ):
                disputed.extend(
                    k
                    for k, v in gold.items()
                    if evidence.get(k, v) != v and k not in disputed
                )
            pending = [s for s in disputed if s not in gold]
            for s in pending:
                evidence.pop(s, None)
            if pending:
                s = pending[0]
                gold[s] = index(verify(i, s))
                trusted += 1
            evidence.update(gold)
            status = (
                _tree(known, 0, prior=evidence.items())
                if disputed or gold
                else raw.status
            )
            results.append(
                RobustVerdict(
                    status,
                    raw.queries + spent,
                    tuple(evidence.items()),
                    tuple(disputed),
                )
            )
        return results, trusted
