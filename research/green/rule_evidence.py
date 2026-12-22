"""Exhaustive version-space audit for a four-state missing rule."""

from itertools import permutations, product
import json, sys
from pathlib import Path


def solve(worlds):
    byprefix = {}
    table = []
    for k in range(5):
        byprefix = {}
        for rule in worlds:
            byprefix.setdefault(rule[:k], []).append(rule)
        sizes = [len(x) for x in byprefix.values()]
        table.append(
            dict(
                observations=k,
                classes=len(sizes),
                worst_remaining=max(sizes),
                identifiable=sum(x == 1 for x in sizes),
                uniform_exact=len(sizes) / len(worlds),
            )
        )
    return table


if __name__ == "__main__":
    results = {
        name: solve(list(worlds))
        for name, worlds in [
            ("two_alternatives", [(1, 0, 2, 3), (0, 1, 3, 2)]),
            ("permutation", permutations(range(4))),
            ("any_map", product(range(4), repeat=4)),
        ]
    }
    assert [r["worst_remaining"] for r in results["permutation"]] == [24, 6, 2, 1, 1]
    assert [r["worst_remaining"] for r in results["any_map"]] == [256, 64, 16, 4, 1]
    assert results["two_alternatives"][1]["identifiable"] == 2
    Path(sys.argv[1]).write_text(json.dumps(results, indent=1) + "\n")
