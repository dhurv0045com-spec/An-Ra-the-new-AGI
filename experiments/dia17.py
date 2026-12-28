"""Learn schedule frequencies using only public demonstrations and paid replies."""

import json
from collections import Counter
from itertools import product
from math import factorial, prod
from pathlib import Path

import numpy as np

from experiments.dia03.active import observe
from experiments.dia03.active_study import require
from experiments.dia03.grouping import columns
from experiments.dia03.loom import digest
from experiments.dia16 import Belief, mask, normalize, table
from experiments.dia16b import BLOCKS as TRAIN

LABELS = ["one"] + [
    f"{group}_{switch}"
    for group, switch in product(
        ("balanced", "common", "rare"), ("stay", "early", "late")
    )
]
UNIFORM = np.full(10, 0.1)
PARAMS = Path(__file__).with_name("dia17_weights.json")


def components(state):
    """Joint P(prior, replies 1/2, current order | component), before purchase 3."""
    slices = {}
    start = 0
    for group, rows in state.forecast.groups.items():
        counts = Counter(columns([x for x, _ in rows]))
        n = prod(factorial(k) for k in counts.values())
        slices[group] = slice(start, start + n)
        start += n
    require(start == len(state.orders), "support mismatch")
    first, second = state.prefix_masks
    both = first & second
    out = np.zeros((10, start))
    for _, split in state.forecast.beam:
        if len(split) > 2:
            continue
        if len(split) == 1:
            s = slices[split[0]]
            out[0, s] = both[s] / factorial(8)
            continue
        for old, new in (split, split[::-1]):
            a, b = slices[old], slices[new]
            # Six ordered 2+2 assignments or four 3+1 assignments per orientation.
            i, assignments = {2: (1, 6), 3: (4, 4), 1: (7, 4)}[len(old)]
            unit = 1 / (assignments * factorial(8) ** 2)
            out[i, a] += unit * (b.stop - b.start) * both[a]
            out[i + 1, b] += unit * first[a].sum() * second[b]
            out[i + 2, b] += unit * both[a].sum()
    return out


def public(row):
    return row["prior"], [*row["prefix"], row["arms"]["filter"]["purchase"]]


def likelihood(prior, transcript):
    state = Belief(prior, transcript[:2])
    x, reply = transcript[2]
    observe(state.memory, x, reply, "within")
    allowed = mask(table([x], state.orders)[0], reply)
    return components(state)[:, allowed].sum(1)


def fit(evidence):
    matrix = np.asarray(evidence, dtype=float)
    require(
        matrix.ndim == 2
        and matrix.shape[1] == 10
        and np.isfinite(matrix).all()
        and (matrix >= 0).all()
        and (matrix.sum(1) > 0).all(),
        "unsupported episode",
    )
    weights = UNIFORM.copy()
    curve = []
    for i in range(65):
        joint = matrix * weights
        z = joint.sum(1)
        curve.append(float(np.log(z).sum() + np.log(weights).sum()))
        if i < 64:
            weights = normalize(1 + (joint / z[:, None]).sum(0))
    require(min(np.diff(curve)) >= -1e-8, "objective decreased")
    return {
        "weights": dict(zip(LABELS, weights.tolist(), strict=True)),
        "objective": curve,
    }


def train(folder):
    history = []
    for start in TRAIN.values():
        for s in range(start, start + 48):
            row = json.loads((folder / f"history-{s}.json").read_bytes())
            history.append(public(row))
    require(len(history) == 336, "training size")
    result = fit([likelihood(*r) for r in history])
    result.update(training_digest=digest(history), histories=len(history))
    return result


def frozen():
    doc = json.loads(PARAMS.read_bytes())
    weights = np.array([doc["weights"][label] for label in LABELS])
    require(
        (weights > 0).all() and abs(weights.sum() - 1) < 1e-10,
        "invalid learned weights",
    )
    return weights


if __name__ == "__main__":
    import sys

    result = train(Path(sys.argv[1]))
    if PARAMS.exists():
        require(json.loads(PARAMS.read_bytes()) == result, "fit did not reproduce")
    else:
        PARAMS.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(result["weights"])
