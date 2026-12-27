"""Isolate ranking with oracle examples. This is not an acquisition score."""

import json
import random
import sys
from itertools import product
from pathlib import Path

from .adaptive_groups import AdaptiveGroups
from .provisional_study import MODES, schedule


def paired(seed):
    words = random.Random(193 * seed).sample(
        ["".join(w) for w in product("rs", repeat=8) if len(set(w)) == 2], 11
    )
    orders = schedule(seed, "returns")

    def apply(word, order):
        return "".join(word[j] for j in order)

    pairs = [[word, apply(word, orders[i])] for i, word in enumerate(words[:10])]
    query = words[10]
    rankings = [AdaptiveGroups(pairs).rank(query, mode) for mode in MODES]
    return {
        name: [ranking.index(apply(query, order)) + 1 for ranking in rankings]
        for name, order in [("common", orders[0]), ("rare", orders[10])]
    }


def control(start=3601, count=128):
    rows = [paired(seed) for seed in range(start, start + count)]
    stats = {}
    for name in ("common", "rare"):
        pairs = [row[name] for row in rows]
        stats[name] = {
            "rank_sum": [sum(ranks) for ranks in zip(*pairs, strict=True)],
            "first_six": [
                sum(x <= 6 for x in ranks) for ranks in zip(*pairs, strict=True)
            ],
            "provisional_wins": sum(b < a for a, b in pairs),
            "provisional_losses": sum(b > a for a, b in pairs),
        }
    return {
        "start": start,
        "count": count,
        "modes": MODES,
        "stats": stats,
        "rows": rows,
    }


if __name__ == "__main__":
    result = control()
    print(result["stats"])
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
