"""Resettable binary worlds. The learner never receives the evaluator's private inputs."""

import random

import numpy as np

from experiments.dia19 import ACTIONS, TARGETS, Belief, N, effects, links

BLOCKS = ("clean", "noisy", "rewired", "both")
ARMS = ("random", "degree", "entropy", "value", "extended_random", "pair", "repair")
PAIRS = (
    ("entropy", "random"),
    ("entropy", "degree"),
    ("value", "entropy"),
    ("repair", "value"),
    ("repair", "extended_random"),
    ("repair", "pair"),
)


def simulate(edges, root, action, initial=0):
    # Independent structural equations in parent-before-child order.
    state = {root: 1 if action == root else initial}
    visit = [root]
    for u in visit:
        for a, b in edges:
            if u not in (a, b):
                continue
            child = b if a == u else a
            if child not in state:
                state[child] = 1 if child == action else state[u]
                visit.append(child)
    if len(state) != N:
        raise ValueError("disconnected world")
    return sum(v << i for i, v in state.items())


def world(panel, seed):
    rng = random.Random(seed)
    order = rng.sample(range(N), N)
    edges = tuple(
        sorted(
            tuple(sorted((v, rng.choice(order[:i])))) for i, v in enumerate(order) if i
        )
    )
    root = rng.randrange(N)
    actual = edges
    if panel in ("rewired", "both"):
        leaves = [i for i in range(N) if sum(i in e for e in edges) == 1]
        leaf = rng.choice(leaves)
        dest = rng.choice(
            [
                i
                for i in range(N)
                if i != leaf and not any(leaf in e and i in e for e in edges)
            ]
        )
        actual = tuple(e for e in edges if leaf not in e) + ((leaf, dest),)
    reply = [simulate(actual, root, k) for k in ACTIONS]
    if panel in ("noisy", "both"):
        for k in ACTIONS:
            for j in range(N):
                if j != k and rng.random() < 0.1:
                    reply[k] ^= 1 << j
    return edges, actual, root, reply


def trial(panel, seed):
    edges, actual, root, replies = world(panel, seed)
    gold = [simulate(actual, root, t) for t in TARGETS]
    beliefs = [Belief(edges, False), Belief(edges, True)]
    random_pair = random.Random(seed + 10000000).sample(ACTIONS, 2)
    adj = links(edges)
    hub = sorted(ACTIONS, key=lambda k: -len(adj[k]))[:2]
    arms = {}
    for m in ARMS:
        model = beliefs[m in ("extended_random", "pair", "repair")]
        mass = model.prior
        fixed = (
            random_pair
            if m.endswith("random")
            else hub
            if m == "degree"
            else model.choose(mass, ACTIONS, "pair")
            if m == "pair"
            else None
        )
        history = []
        for i in range(3):
            pred, source = model.predict(mass)
            history.append(
                {
                    "pred": pred,
                    "source": source,
                    "correct": sum(a == b for a, b in zip(pred, gold, strict=True)),
                }
            )
            if i < 2:
                remaining = [
                    k for k in ACTIONS if all(r.get("action") != k for r in history)
                ]
                a = (
                    fixed[i]
                    if fixed is not None
                    else model.choose(mass, remaining, m)[0]
                )
                history[-1].update(action=a, reply=replies[a])
                mass = model.update(mass, a, replies[a])
        arms[m] = history
    return {
        "panel": panel,
        "seed": seed,
        "edges": edges,
        "actual": actual,
        "root": root,
        "replies": replies,
        "gold": gold,
        "arms": arms,
    }


def verify(row):
    _e, a, r, y = world(row["panel"], row["seed"])
    truth = effects(a)[r].tolist()
    if (
        row["gold"] != truth[5:]
        or row["root"] != r
        or row["replies"] != y
        or set(row["arms"]) != set(ARMS)
    ):
        raise ValueError("world drift")
    for hist in row["arms"].values():
        if len(hist) != 3 or len({v["action"] for v in hist[:2]}) != 2:
            raise ValueError("budget drift")
        for i, v in enumerate(hist):
            if i < 2 and (v["action"] not in ACTIONS or v["reply"] != y[v["action"]]):
                raise ValueError("feedback drift")
            if (
                sum(x == z for x, z in zip(v["pred"], truth[5:], strict=True))
                != v["correct"]
            ):
                raise ValueError("score drift")


def summarize(rows):
    blocks = {}
    for panel in (*BLOCKS, "overall"):
        sample = [r for r in rows if panel == "overall" or r["panel"] == panel]
        scores = {}
        for m in ARMS:
            histories = [r["arms"][m] for r in sample]
            scores[m] = {
                "curve": [sum(h[t]["correct"] for h in histories) for t in range(3)],
                "root": sum(
                    h[-1]["source"] == r["root"]
                    for h, r in zip(histories, sample, strict=True)
                ),
                "second_changed": sum(
                    h[1]["action"] != r["arms"]["pair"][1]["action"]
                    for h, r in zip(histories, sample, strict=True)
                ),
            }
        blocks[panel] = {"n": len(sample), "scores": scores}
    contrasts = {}
    for a, b in PAIRS:
        diff = np.array(
            [r["arms"][a][-1]["correct"] - r["arms"][b][-1]["correct"] for r in rows]
        )
        draws = np.random.default_rng(19).choice(diff, (10000, len(rows))).mean(1) * 20
        low, high = np.percentile(draws, [2.5, 97.5])
        worst = min(
            (d["scores"][a]["curve"][-1] - d["scores"][b]["curve"][-1]) * 20 / d["n"]
            for d in blocks.values()
        )
        contrasts[a + "_vs_" + b] = {
            "delta_pp": float(diff.mean() * 20),
            "interval_pp": [float(low), float(high)],
            "worst_pp": worst,
            "passed": bool(low > 0 and worst >= -2),
        }
    return {"blocks": blocks, "contrasts": contrasts, "scientifically_complete": False}
