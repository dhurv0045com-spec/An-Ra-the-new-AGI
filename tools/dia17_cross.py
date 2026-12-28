"""Exploratory crossover. Reuse only purchases already made in DIA-17."""

import json
import sys
from pathlib import Path

from experiments.dia03.active_study import require
from experiments.dia16 import Belief, mask, table
from experiments.dia17 import UNIFORM, components, frozen

POLICIES = ("value", "uniform_active", "trained_active")


def cross(row, weights):
    state = Belief(row["prior"], row["prefix"])
    features = components(state)
    queries = row["queries"]
    predictions = table(queries, state.orders)
    ties = [state.forecast.predict(q)[0] for q in queries]
    counts = {}
    for buyer in POLICIES:
        saved = row["arms"][buyer]
        x, reply = saved["purchase"]
        fixed = state.weights(x, reply)
        compatible = mask(table([x], state.orders)[0], reply)
        for reader in POLICIES:
            if reader == "value":
                mass = fixed["equal"]
            else:
                mass = (weights[reader] @ features) * compatible
            if not mass.any():
                mass = fixed["filter"]
            answers = state.rank(mass, queries, predictions, ties)
            if buyer == reader:
                require(answers == saved["first"], "diagonal drift")
            counts[buyer + "/" + reader] = sum(
                a == b for a, b in zip(answers, row["gold"], strict=True)
            )
    return counts


def analyze(folder):
    weights = {"trained_active": frozen(), "uniform_active": UNIFORM}
    results = {}
    paths = sorted(folder.glob("history-*.json"))
    require(len(paths) == 432, "incomplete screen")
    for p in paths:
        row = json.loads(p.read_bytes())
        counts = cross(row, weights)
        for key in ("overall", row["block"]):
            block = results.setdefault(key, {})
            for pair, n in counts.items():
                block[pair] = block.get(pair, 0) + n
    return results


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
