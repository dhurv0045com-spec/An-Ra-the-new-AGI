"""DIA-36 secondary comparison. Trust purchases and tolerate errors in initial observations."""

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from experiments import dia34, dia35, dia36
from experiments.dia03.loom import digest
from tools.audit_dia36 import check


def tolerant_choice(mask, labels, pool, prefix, fallback):
    if (
        len(prefix) != 11
        or not pool
        or len(set(pool)) != len(pool)
        or any(type(x) is not int or not 0 <= x < 256 or mask >> x & 1 for x in pool)
        or any(q["x"] not in pool for q in prefix)
        or labels & ~mask
    ):
        raise ValueError("invalid public data")
    observed, answers = dia35.transcript(mask, labels, prefix)
    remaining = [x for x in pool if not observed >> x & 1]
    if fallback not in remaining:
        raise ValueError("unavailable fallback")
    _, proposals, offered = dia36.search(observed, answers)
    trusted = observed ^ mask
    eligible = [t for t in offered if not (t ^ answers) & trusted]
    cost = [((t ^ labels) & mask).bit_count() for t in eligible]
    minimum = min(cost, default=None)
    voters = [t for t, c in zip(eligible, cost) if c == minimum]

    def minority(x):
        yes = sum(t >> x & 1 for t in voters)
        return min(yes, len(voters) - yes)

    x = max(remaining, key=minority)
    votes = minority(x)
    return dict(
        x=x if votes else fallback,
        minority=votes,
        errors=minimum,
        voters=len(voters),
        proposals=proposals,
    )


def refit(mask, labels, pool, prefix, fallback, answer):
    choice = tolerant_choice(mask, labels, pool, prefix, fallback)
    choice["y"] = answer(choice["x"])
    m, y = dia35.transcript(mask, labels, prefix + [choice])
    (expr, _, _), n, _ = dia36.search(m, y)
    return dict(choice, program=expr, total=n + choice["proposals"])


def evaluate(row, trace):
    xs = dia35.order(row["seed"])
    data = row[trace]
    history = data["history"]
    prefix = history[:11]

    def answer(x):
        return dia34.execute(row["target"], x)

    result = refit(
        int(row["mask"], 16),
        int(data["initial"], 16),
        xs[24:160],
        prefix,
        history[11]["x"],
        answer,
    )
    last = data["last"]
    check(result["total"] == 2 * last["proposals"], "proposal mismatch")
    if last["consistent"]:
        check(
            result["errors"] == 0
            and result["voters"] == last["consistent"]
            and result["x"] == last["x"],
            "zero-error drift",
        )
    base = row["arms" if trace == "clean" else "noise"]["last"]
    different = result["x"] != last["x"]
    check(different or base["program"] == result["program"], "unchanged refit drift")
    wrong = {x for x in range(256) if dia34.execute(result["program"], x) != answer(x)}
    correct = 96 - len(wrong.intersection(xs[160:]))
    return dict(
        result,
        seed=row["seed"],
        panel=row["panel"],
        changed=different,
        exact=int(not wrong),
        correct=correct,
        net=correct - base["correct"],
        delta=int(not wrong) - base["exact"],
    )


def summarize(values):
    stats = {}
    for panel in ("primary", *dia36.PANELS):
        sub = [r for r in values if panel == "primary" or panel == r["panel"]]
        n = len(sub)
        diff = np.array([r["delta"] for r in sub]) * 100
        draws = np.random.default_rng(36).integers(n, size=(10000, n))
        stats[panel] = dict(
            n=n,
            changed=sum(r["changed"] for r in sub),
            fallback=sum(not r["minority"] for r in sub),
            exact=sum(r["exact"] for r in sub),
            correct=sum(r["correct"] for r in sub),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            mean=float(diff.mean()),
            ci=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist(),
            reserved_pp=sum(r["net"] for r in sub) * 100 / (96 * n),
        )
    return stats


def run(folder, replay=False):
    plan = json.loads((folder / "plan.json").read_bytes())
    report = json.loads((folder / "report.json").read_bytes())
    rows = [
        json.loads((folder / f"history-{s}.json").read_bytes())
        for s in plan["spec"]["seeds"]
    ]
    check(digest(rows) == report["history_digest"], "history mismatch")
    start = process_time()
    results = {
        trace: [evaluate(r, trace) for r in rows] for trace in ("clean", "corrupt")
    }
    cost = process_time() - start
    budget = len(rows) * 4 * dia36.CPU_ALLOWANCE
    check(cost <= budget, "CPU overrun")
    stats = {k: summarize(v) for k, v in results.items()}
    passed = stats["corrupt"]["primary"]["ci"][0] > 0 and all(
        stats[t][p]["reserved_pp"] >= -2 for t in stats for p in dia36.PANELS
    )
    out = dict(
        stats=stats,
        passes=passed,
        history_digest=digest(rows),
        decisions_digest=digest(results),
        results=results,
    )
    path = folder / "tolerant.json"
    if replay:
        check(json.loads(path.read_bytes()) == out, "decision drift")
    else:
        with path.open("x") as f:
            json.dump(out, f)
    (folder / ("replay" if replay else "execution") / "tolerant_cost.json").write_text(
        json.dumps(dict(cpu=cost, budget=budget))
    )
    print(folder.name, replay, passed, stats["corrupt"]["primary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
