"""DIA-10. Approximate inference over the number of compatible mappings."""

from collections import Counter
from functools import lru_cache
from math import factorial, prod

from .grouping import Grouping, columns, compatible, possibilities


def hypotheses(rows, width=32):
    """Return weighted partitions of indices in a bounded beam."""
    if width < 1:
        raise ValueError("positive beam size required")

    @lru_cache(maxsize=4096)
    def evidence(ids):
        group = [rows[i] for i in ids]
        if not compatible(group):
            return 0.0
        # Fraction of uniformly sampled position orders fitting this entire group.
        counts = Counter(columns([x for x, _ in group]))
        return prod(factorial(n) for n in counts.values()) / factorial(len(group[0][0]))

    beam = [(1.0, ())]
    for i in range(len(rows)):
        candidates = []
        for weight, groups in beam:
            # Chinese restaurant process with concentration one. The common
            # normalization cancels when comparing partitions at fixed depth.
            if prior := evidence((i,)):
                candidates.append((weight * prior, (*groups, (i,))))
            for j, group in enumerate(groups):
                new = (*group, i)
                if joint := evidence(new):
                    candidates.append(
                        (
                            weight * len(group) * joint / evidence(group),
                            (*groups[:j], new, *groups[j + 1 :]),
                        )
                    )
        beam = sorted(candidates, reverse=True)[:width]
    return beam


class AdaptiveGroups(Grouping):
    def rank(self, word, mode):
        if mode != "adaptive":
            return super().rank(word, mode)
        rows = [
            (x, y)
            for x, y in self.examples
            if len(x) == len(word) and sorted(x) == sorted(y)
        ][-16:]
        baseline = super().rank(word, "single")
        beam = hypotheses(rows)
        self.best_count = len(beam[0][1]) if beam else 0
        scores = Counter()
        cache = {}
        for weight, groups in beam:
            for ids in groups:
                if ids not in cache:
                    cache[ids] = possibilities([rows[i] for i in ids], word)[1]
                predictions = cache[ids]
                for q in predictions:
                    scores[q] += weight * len(ids) / len(predictions)
        return sorted(baseline, key=lambda q: -scores[q])
