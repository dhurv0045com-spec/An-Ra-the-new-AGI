"""Post hoc DIA-34B fixed-transcript diagnostic. Never choose a rule using hidden labels."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from experiments.dia03.loom import digest
from experiments.dia33 import LEAVES, PANELS, execute, join
from experiments.dia34 import bits
from experiments.dia34b import ARMS
from tools.audit_dia34b import audit, check


@lru_cache(maxsize=8192)
def scalar(expr):
    return bits(x for x in range(256) if execute(expr, x))


@lru_cache(maxsize=2)
def library(kind):
    if kind not in ("uniform", "mixed"):
        raise ValueError(kind)
    out = []
    for n in range(2, 6):
        for leaves in combinations(LEAVES, n):
            for start in range(3):
                node = leaves[0]
                for i, leaf in enumerate(leaves[1:]):
                    symbol = "&|^"[(start + (i if kind == "mixed" else 0)) % 3]
                    node = join(node, leaf, symbol)
                expr, _, table = node
                check(scalar(expr) == table, "library parity")
                out.append((expr, table))
    check(len(out) == 630, "proposal budget")
    return tuple(out)


def select(mask, labels, incumbent, candidates):
    if labels & ~mask:
        raise ValueError("nonpublic labels")

    def key(pair):
        expr, table = pair
        gates = len(expr) // 2
        return 2 * ((table & mask) ^ labels).bit_count() + gates, gates

    return min(((incumbent, scalar(incumbent)), *candidates), key=key)


def evaluate(rows):
    stats = {}
    decisions = []
    for kind in ("uniform", "mixed"):
        candidates = library(kind)
        panels = {
            p: {
                arm: Counter(exact=0, gains=0, losses=0, correct=0, changed=0)
                for arm in ARMS
            }
            for p in ("primary", *PANELS)
        }
        for row in rows:
            for arm, base in row["arms"].items():
                mask = int(row["mask"], 16)
                labels = int(row["labels"], 16)
                for q in base["history"]:
                    mask |= 1 << q["x"]
                    labels |= q["y"] << q["x"]
                expr, pred = select(mask, labels, base["program"], candidates)
                check(pred == scalar(expr), "winner parity")
                decisions.append((kind, row["seed"], arm, expr))
                error = pred ^ scalar(row["target"])
                correct = 96 - (error & int(row["reserved"], 16)).bit_count()
                exact = int(error == 0)
                for panel in ("primary", row["panel"]):
                    panels[panel][arm].update(
                        exact=exact,
                        correct=correct,
                        gains=int(exact > base["exact"]),
                        losses=int(exact < base["exact"]),
                        changed=int(expr != base["program"]),
                    )
        stats[kind] = panels
    return dict(results=stats, decisions_digest=digest(decisions))


def analyze(folder):
    evidence = audit(folder)
    report = json.loads((folder / "report.json").read_bytes())
    plan = json.loads((folder / "plan.json").read_bytes())

    def load():
        rows = [
            json.loads((folder / f"history-{seed}.json").read_bytes())
            for seed in plan["spec"]["seeds"]
        ]
        check(digest(rows) == report["history_digest"], "changed histories")
        return rows

    result = evaluate(load())
    library.cache_clear()
    scalar.cache_clear()
    check(evaluate(load()) == result, "refit replay")
    return dict(audit=evidence, refit=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(analyze(parser.parse_args().folder), indent=2))
