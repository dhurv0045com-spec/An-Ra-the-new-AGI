"""Conditional one-question verification on the saved Guard transcripts."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from experiments import dia34, dia35, dia38
from experiments.dia03.loom import digest
from tools.audit_dia36 import check


def candidates(prefix, history):
    return [
        node
        for node in prefix
        if sum((node[2] >> q["x"] & 1) != q["y"] for q in history) <= 1
    ]


def verify(viable, pool, program, policy, answer):
    """Use at most one fresh reliable answer, keeping the earlier decision if ambiguous."""
    if policy not in ("random", "targeted"):
        raise ValueError("verification policy")
    if len(viable) < 2 or not pool:
        return program, None

    def minority(x):
        yes = sum(t >> x & 1 for _, _, t in viable)
        return min(yes, len(viable) - yes)

    best = max(pool, key=minority)
    if not minority(best):
        return program, None
    x = best if policy == "targeted" else pool[0]
    y = answer(x)
    if type(y) is not int or y not in (0, 1):
        raise ValueError("expected a binary answer")
    kept = [node for node in viable if node[2] >> x & 1 == y]
    return kept[0][0] if len(kept) == 1 else program, dict(x=x, y=y)


def evaluate(row):
    xs = dia35.order(row["seed"])
    data = {}
    cached = lru_cache(maxsize=2)(dia38.fit)
    for condition, case in row["cases"].items():
        a = case["outcomes"]["guard"]
        used = {q["x"] for q in a["history"]}
        pool = [x for x in xs[32:160] if x not in used]
        _, _, prefix = cached(int(row["mask"], 16), int(case["labels"], 16))
        viable = candidates(prefix, a["history"])
        check(len(viable) == a["survivors"][-1], "survivor drift")
        result = dict(n=len(viable), guard=a["exact"])
        gold = dia38.scalar(row["target"])
        for policy in ("random", "targeted"):
            seen = []

            def answer(x):
                check(not seen and x in pool, "query leak")
                seen.append(x)
                return gold >> x & 1

            program, question = verify(viable, pool, a["program"], policy, answer)
            wrong = dia38.scalar(program) ^ gold
            result[policy] = dict(
                exact=int(wrong == 0),
                correct=96 - (wrong & dia34.bits(xs[160:])).bit_count(),
                question=question,
                program=program,
            )
        check(
            bool(result["random"]["question"]) == bool(result["targeted"]["question"]),
            "unequal purchases",
        )
        data[condition] = result
    return dict(seed=row["seed"], panel=row["panel"], cases=data)


def summarize(rows):
    stats = {}
    for condition in dia38.CONDITIONS:
        panels = {}
        for panel in ("primary", *dia38.PANELS):
            group = [
                r["cases"][condition]
                for r in rows
                if panel == "primary" or r["panel"] == panel
            ]
            n = len(group)
            diff = (
                np.array([g["targeted"]["exact"] - g["random"]["exact"] for g in group])
                * 100
            )
            draws = np.random.default_rng(38).integers(n, size=(10000, n))
            result = dict(
                purchases=sum(g["targeted"]["question"] is not None for g in group),
                mean=float(diff.mean()),
                ci=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist(),
                reserved_pp=sum(
                    g["targeted"]["correct"] - g["random"]["correct"] for g in group
                )
                * 100
                / (96 * n),
            )
            for i, label in enumerate(("none", "unique", "multiple")):
                bucket = [g for g in group if min(2, g["n"]) == i]
                result[label] = dict(
                    n=len(bucket), exact=sum(g["guard"] for g in bucket)
                )
            for policy in ("random", "targeted"):
                result[policy] = dict(
                    exact=sum(g[policy]["exact"] for g in group),
                    wins=sum(g[policy]["exact"] > g["guard"] for g in group),
                    losses=sum(g[policy]["exact"] < g["guard"] for g in group),
                    correct=sum(g[policy]["correct"] for g in group),
                )
            panels[panel] = result
        stats[condition] = panels
    return stats


def run(folder, replay=False):
    def read(name):
        return json.loads((folder / name).read_bytes())

    plan = read("plan.json")
    rows = [read(f"history-{s}.json") for s in plan["spec"]["seeds"]]
    check(digest(rows) == read("report.json")["history_digest"], "source drift")
    results = [evaluate(r) for r in rows]
    stats = summarize(results)
    passed = stats["late"]["primary"]["ci"][0] > 0 and all(
        stats[t][p]["reserved_pp"] >= -2 for t in dia38.CONDITIONS for p in dia38.PANELS
    )
    out = dict(
        results=results,
        stats=stats,
        passes=passed,
        source=digest(rows),
        decisions=digest(results),
    )
    if replay:
        check(read("verification.json") == out, "verification drift")
    else:
        with (folder / "verification.json").open("x") as f:
            json.dump(out, f)
    print(folder.name, replay, passed, stats["late"]["primary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
