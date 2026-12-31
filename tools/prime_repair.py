"""Post hoc search diagnostic. Keep all 3 questions fixed. Do not update the gate."""

import argparse
import itertools
from functools import lru_cache
from heapq import nsmallest
from pathlib import Path

from experiments import prime_worlds as worlds
from experiments.dia33 import OPS
from tools.audit_prime import SEEDS, read, require, scalar
from tools.run_united42 import save


@lru_cache(maxsize=1)
def family():
    unique = {}
    for a, b, c in itertools.permutations("01234567", 3):
        for left, right, root in itertools.product(OPS, repeat=3):
            program = a + b + left + a + c + right + root
            unique.setdefault(worlds.evaluate(program), program)
    return unique


def replace_edits(names, x, y):
    fixed = names[:128] + names[144:]
    seen = {worlds.evaluate(p) for p in fixed}
    mask = sum(1 << i for i in x)
    truth = sum(int(v) << i for i, v in zip(x, y, strict=True))
    choices = nsmallest(
        16,
        (
            (((bits ^ truth) & mask).bit_count(), p)
            for bits, p in family().items()
            if bits not in seen
        ),
    )
    return names[:128] + [p for _, p in choices] + names[144:]


def choose(names, order, obs, case):
    mask = sum(1 << i for i in order[:32])
    y = sum(int(v) << i for i, v in zip(order[:32], obs, strict=True))

    def cost(program):
        bits = worlds.evaluate(program)
        errors = sum(
            (bits >> order[32 + k] & 1) != v
            for k, v in zip(case["picks"], case["replies"], strict=True)
        )
        return 2 * ((bits ^ y) & mask).bit_count() + case["trust"] * errors

    return min(names, key=cost)


def fresh(root):
    """New disjoint same-template, varied-operator and ordinary controls."""
    import random

    import torch

    from experiments import prime_study as ps

    torch.set_num_threads(1)
    rng = random.Random(95503)
    seen = worlds.training_truths()
    for b in SEEDS:
        seen.update(worlds.evaluate(r["expr"]) for r in read(root / f"blind-{b}.json"))
    seen_same = {
        worlds.evaluate(a + b + "^" + a + c + "|&")
        for a, b, c in itertools.permutations("01234567", 3)
    }
    rows = []
    for panel in (44, 45, 37):
        for _ in range(48):
            for _ in range(2000):
                if panel == 45:
                    a, b, c = rng.sample("01234567", 3)
                    left, right, op = rng.choices(list(OPS), k=3)
                    expr = a + b + left + a + c + right + op
                else:
                    expr = worlds.target(rng, panel)
                t = worlds.evaluate(expr)
                if t not in seen and (panel != 45 or t not in seen_same):
                    break
            else:
                raise ValueError("family exhausted")
            seen.add(t)
            order = rng.sample(range(256), 256)
            x = order[:32]
            obs = [t >> i & 1 for i in x]
            initial = worlds.proposals(x, obs, True)
            names, _ = worlds.dia43.expand(x, obs, initial)
            rows.append(
                {
                    "panel": panel,
                    "expr": expr,
                    "order": order,
                    "obs": obs,
                    "names": worlds.extend(x, obs, names),
                }
            )
    rng.shuffle(rows)
    cases = ps.collect(ps.materialize(rows), 95503)
    save(root / "repair-fresh.json", {"rows": rows, "cases": cases})
    return rows, cases


def study(root):
    result = {}
    for b in (*SEEDS, 95503):
        if b == 95503:
            rows, cases = fresh(root)
        else:
            rows = read(root / f"blind-{b}.json")
            cases = read(root / f"controls-{b}.json")["decay"]
        stats = {}
        outcomes = []
        for r, case in zip(rows, cases, strict=True):
            names, order, obs = r["names"], r["order"], r["obs"]
            candidates = replace_edits(names, order[:32], obs)
            tables = {worlds.evaluate(p) for p in candidates}
            require(len(tables) == 160, "width")
            require(
                choose(names, order, obs, case) == names[case["winner"]],
                "original replay",
            )
            winner = choose(candidates, order, obs, case)
            target = worlds.evaluate(r["expr"])
            correct = sum(scalar(winner, x) << x for x in range(256)) == target
            group = {43: "conditional", 44: "repeated", 45: "varied"}.get(
                r["panel"], "standard"
            )
            counts = stats.setdefault(
                group,
                {
                    "n": 0,
                    "original": 0,
                    "coverage": 0,
                    "revised": 0,
                    "wins": 0,
                    "losses": 0,
                },
            )
            counts["n"] += 1
            counts["original"] += case["hit"]
            counts["coverage"] += target in tables
            counts["revised"] += correct
            counts["wins"] += correct and not case["hit"]
            counts["losses"] += not correct and case["hit"]
            outcomes.append(winner)
        save(root / f"repair-{b}.json", outcomes)
        result[b] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, study(args.root))
