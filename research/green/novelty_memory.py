"""Exact membership tests for four-state rules with clean, priced evidence."""

from dataclasses import dataclass
from functools import cache
from operator import index

import torch

if __package__:
    from .correction_transfer import TransferMemory
else:
    from correction_transfer import TransferMemory


@dataclass(frozen=True)
class Verdict:
    status: str
    evidence: tuple[tuple[int, int], ...]


def _tree(known, budget=4, fixed=False, prior=()):
    """Minimize unresolved completions, then total questions over all 256 rules.

    A node is a decision string or (probe state, four child nodes). The planning
    cache belongs to one snapshot and is cleared before returning the tree.
    """
    if type(budget) is not int or not 0 <= budget <= 4:
        raise ValueError("budget must be an integer in 0..4")

    seen = {}
    for state, y in prior:
        state, y = index(state), index(y)
        if state not in range(4) or y not in range(4) or state in seen:
            raise ValueError("invalid or repeated prior evidence")
        seen[state] = y
    remaining_states = tuple(i for i in range(4) if i not in seen)
    compatible = tuple(
        c
        for c in range(256)
        if all(((c >> (6 - 2 * i)) & 3) == y for i, y in seen.items())
    )

    @cache
    def solve(codes, remaining):
        n = sum(c in known for c in codes)
        if not n or n == len(codes):
            return 0, 0, "familiar" if n else "novel"
        if len(remaining_states) - len(remaining) == budget:
            return len(codes), 0, "uncertain"
        best = None
        for state in remaining[:1] if fixed else remaining:
            groups = [[] for _ in range(4)]
            for c in codes:
                groups[(c >> (6 - 2 * state)) & 3].append(c)
            rest = tuple(s for s in remaining if s != state)
            children = [solve(tuple(g), rest) for g in groups]
            score = (
                sum(t[0] for t in children),
                len(codes) + sum(t[1] for t in children),
            )
            if best is None or score < best[:2]:
                best = (*score, (state, tuple(t[2] for t in children)))
        return best

    tree = solve(compatible, remaining_states)[2]
    solve.cache_clear()
    return tree


def _walk(node, ask):
    evidence = []
    while not isinstance(node, str):
        state, branches = node
        try:
            y = index(ask(state))
        except TypeError as exc:
            raise ValueError("expected an integer state output") from exc
        if not 0 <= y < 4:
            raise ValueError("state output outside 0..3")
        evidence.append((state, y))
        node = branches[y]
    return Verdict(node, tuple(evidence))


class NoveltyMemory(TransferMemory):
    """Read-only detection against stored skills and non-quarantined pins."""

    @torch.no_grad()
    def known_codes(self):
        k = int(self.bank.cursor[1])
        codes = self.bank.rule_table()[:k] @ torch.tensor([64, 16, 4, 1])
        return frozenset(codes.tolist() + self.answers[self.answers >= 0].tolist())

    def screen(self, views, ask, budget=4):
        """ask(row,state) supplies clean evidence for one fixed rule per row.

        Budget is per view. Similarity is deliberately excluded from membership.
        The callback must leave the bank unchanged during the batch.
        """
        if views.ndim != 2 or views.shape[1] != 16 or not torch.isfinite(views).all():
            raise ValueError("bad sensor batch")
        tree = _tree(self.known_codes(), budget)
        return [
            _walk(tree, lambda state, i=i: ask(i, state)) for i in range(len(views))
        ]

    def inspect_rule(self, view, ask, budget=4, *, learn=False, prior=()):
        """Optionally finish identifying a rule and use the existing clean audit.

        An early verdict alone never authorizes storage. Learning costs four
        labels total, reusing all answers from the detection step. Supply only
        clean (state, output) pairs for this same observation in prior. Budget
        counts additional calls. The verdict includes prior and new evidence.
        """
        self.bank.encode(view.reshape(1, 16))
        prior = tuple(prior)
        tree = _tree(self.known_codes(), budget, prior=prior)
        new = _walk(tree, ask)
        verdict = Verdict(new.status, prior + new.evidence)
        if not learn or budget + len(prior) < 4:
            return verdict, None
        seen = {index(s): index(y) for s, y in verdict.evidence}

        def reuse(s):
            if s not in seen:
                seen[s] = index(ask(s))
            return seen[s]

        rule, status, _ = self.check(view, reuse)
        return verdict, (rule, status, len(seen) - len(prior))
