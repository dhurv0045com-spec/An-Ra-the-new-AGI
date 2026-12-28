"""DIA-37 exploratory final-four purchase comparison on the fixed study's histories."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from experiments import dia34, dia34b, dia35, dia36, dia37
from experiments.dia03.loom import digest
from tools.audit_dia36 import check


def choices(nodes, mask, labels, remaining):
    def rank(node):
        expr, _, table = node
        gates = len(expr) // 2
        return 2 * ((table & mask) ^ labels).bit_count() + gates, gates, expr

    committee = {}
    for cand in sorted(nodes, key=rank):
        committee.setdefault(cand[2], rank(cand)[0])
        if len(committee) == 64:
            break
    # Use DIA-34 weighted disagreement for a single purchase.
    return dia34b.next_query(list(committee.items()), remaining, "frozen", 1)["x"]


def interview(mask, labels, purchased, remaining, answer):
    """Four new observations from an external teacher. No seed, target or private data."""
    remaining = list(remaining)
    if (
        mask.bit_count() != 32
        or purchased.bit_count() != 8
        or purchased & ~mask
        or len(set(remaining)) != len(remaining)
        or len(remaining) < 4
        or any(
            type(x) is not int or not 0 <= x < 256 or mask >> x & 1 for x in remaining
        )
    ):
        raise ValueError("invalid interview")
    union = {}
    history = []
    for step in range(5):
        nodes = dia36.proposals(
            mask, labels, dia37.scorer(mask, labels, purchased, "repair")
        )
        check(len(nodes) == 5420, "proposal mismatch")
        for node in nodes:
            expr, _, table = node
            prev = union.get(table)
            if prev is None or (len(expr), expr) < (len(prev[0]), prev[0]):
                union[table] = node
        if step == 4:
            break
        x = choices(nodes, mask, labels, remaining)
        q = dict(x=x, y=answer(x))
        mask, labels = dia35.transcript(mask, labels, [q])
        purchased |= 1 << x
        remaining.remove(x)
        history.append(q)
    active = (
        dia36.select(nodes, mask, labels),
        5 * len(nodes),
        {t for _, _, t in nodes},
    )
    combined = (dia36.select(union.values(), mask, labels), 5 * len(nodes), set(union))
    return history, active, combined


def trial(row, condition):
    seed = row["seed"]
    xs = dia35.order(seed)
    public = dia34.bits(xs[:32])
    observed = int(row["cases"][condition]["labels"], 16) & public
    gold = dia34.bits(x for x in range(256) if dia34.execute(row["target"], x))
    target = dia37.targets()[row["panel"], seed]
    check(gold == target[2], "target mismatch")
    seen = set()

    def buy(x):
        check(x in xs[32:160] and x not in seen, "query overlap")
        seen.add(x)
        return gold >> x & 1

    history, active, combined = interview(
        public, observed, dia34.bits(xs[24:32]), xs[32:160], buy
    )
    check(len(seen) == 4, "purchase count")
    return dict(
        panel=row["panel"],
        seed=seed,
        history=history,
        fixed=row["cases"][condition]["outcomes"]["repair"],
        active=dia36.judge(active, target, xs[160:]),
        union=dia36.judge(combined, target, xs[160:]),
    )


def summary(rows):
    report = {}
    for panel in ("primary", *dia37.PANELS):
        group = [r for r in rows if panel == "primary" or r["panel"] == panel]
        n = len(group)
        draws = np.random.default_rng(37).integers(n, size=(10000, n))
        panel_stats = {
            arm: {
                k: sum(r[arm][k] for r in group)
                for k in ("exact", "offered", "correct")
            }
            for arm in ("fixed", "active", "union")
        }
        for a, b in (("active", "fixed"), ("union", "active")):
            diff = np.array([r[a]["exact"] - r[b]["exact"] for r in group]) * 100
            panel_stats[a].update(
                wins=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                mean=float(diff.mean()),
                ci=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist(),
                reserved_pp=100
                * (panel_stats[a]["correct"] - panel_stats[b]["correct"])
                / (96 * n),
            )
        report[panel] = panel_stats
    return report


def run(folder, replay=False):
    plan = json.loads((folder / "plan.json").read_bytes())
    report = json.loads((folder / "report.json").read_bytes())
    rows = [
        json.loads((folder / f"history-{s}.json").read_bytes())
        for s in plan["spec"]["seeds"]
    ]
    check(digest(rows) == report["history_digest"], "source drift")
    start = process_time()
    results = {k: [trial(r, k) for r in rows] for k in dia37.CONDITIONS}
    cpu = process_time() - start
    stats = {k: summary(v) for k, v in results.items()}
    checks = {
        arm: stats["initial"]["primary"][arm]["ci"][0] > 0
        and all(
            stats[k][p][arm]["reserved_pp"] >= -2
            for p in dia37.PANELS
            for k in dia37.CONDITIONS
        )
        for arm in ("active", "union")
    }
    out = dict(
        stats=stats,
        checks=checks,
        decisions_digest=digest(results),
        source=digest(rows),
        results=results,
    )
    path = folder / "query.json"
    if replay:
        check(out == json.loads(path.read_bytes()), "query replay drift")
    else:
        with path.open("x") as f:
            json.dump(out, f)
    (folder / ("replay" if replay else "execution") / "query_cpu.json").write_text(
        json.dumps(cpu)
    )
    print(folder.name, replay, checks, stats["initial"]["primary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
