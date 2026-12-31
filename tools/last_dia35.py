"""DIA-35 post hoc last question. The proposal stage sees only 35 labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments import dia34, dia35
from experiments.dia03.loom import digest
from experiments.dia33 import LEAVES


def choose(mask, labels, pool, fallback):
    if (
        not pool
        or len(set(pool)) != len(pool)
        or fallback not in pool
        or any(type(x) is not int or not 0 <= x < 256 or mask >> x & 1 for x in pool)
    ):
        raise ValueError("invalid query pool")
    _, _, counts, offered, _ = dia35.search(mask, labels, "context")
    tables = {t for _, _, t in LEAVES}.union(*offered.values())
    consistent = [t for t in tables if t & mask == labels]
    n = len(consistent)

    def minority(x):
        yes = sum(t >> x & 1 for t in consistent)
        return min(yes, n - yes)

    x = max(pool, key=minority)
    split = minority(x)
    return dict(
        x=x if split else fallback,
        consistent=n,
        minority=split,
        extra_proposals=counts[-1],
    )


def last(mask, labels, pool, prefix, fallback, answer):
    if len(prefix) != 11 or any(q["x"] not in pool for q in prefix):
        raise ValueError("invalid prefix")
    mask, labels = dia35.transcript(mask, labels, prefix)
    remaining = [x for x in pool if not mask >> x & 1]
    decision = choose(mask, labels, remaining, fallback)
    x = decision["x"]
    decision["y"] = answer(x)
    mask, labels = dia35.transcript(mask, labels, [decision])
    _, best, counts, _, _ = dia35.search(mask, labels, "context")
    return dict(
        decision,
        program=best[0],
        total_refit_proposals=decision["extra_proposals"] + counts[-1],
    )


def trial(row):
    panel, seed = row["panel"], row["seed"]
    _, gold, mask, labels, pool, test = dia35.world(panel, seed)
    prefix = row["history"][:11]
    fallback = row["history"][11]["x"]
    purchases = []

    def buy(x):
        if x not in pool or x in {q["x"] for q in prefix} or purchases:
            raise ValueError("invalid purchase")
        purchases.append(x)
        return gold >> x & 1

    result = last(mask, labels, pool, prefix, fallback, buy)
    if len(purchases) != 1:
        raise ValueError("missing purchase")
    table = dia34.bits(x for x in range(256) if dia34.execute(result["program"], x))
    correct = 96 - ((table ^ gold) & dia34.bits(test)).bit_count()
    base = row["arms"]["context"]
    if fallback == result["x"] and result["program"] != base["program"]:
        raise ValueError("unchanged refit drift")
    return dict(
        result,
        seed=seed,
        panel=panel,
        changed=result["x"] != fallback,
        correct=correct,
        exact=int(table == gold),
        delta=int(table == gold) - base["exact"],
        net=correct - base["correct"],
    )


def summarize(results):
    stats = {}
    for panel in ("primary", *dia35.PANELS):
        rows = [r for r in results if panel == "primary" or r["panel"] == panel]
        n = len(rows)
        diff = np.array([r["delta"] for r in rows]) * 100
        draws = np.random.default_rng(35).integers(n, size=(10000, n))
        stats[panel] = dict(
            n=n,
            changed=sum(r["changed"] for r in rows),
            fallback=sum(not r["minority"] for r in rows),
            exact=sum(r["exact"] for r in rows),
            correct=sum(r["correct"] for r in rows),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            gain_pp=float(diff.mean()),
            ci=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist(),
            reserved_pp=100 * sum(r["net"] for r in rows) / (96 * n),
        )
    stats["passes"] = stats["primary"]["ci"][0] > 0 and all(
        stats[p]["reserved_pp"] >= -2 for p in dia35.PANELS
    )
    return stats


def run(folder, replay=False):
    plan = json.loads((folder / "plan.json").read_bytes())
    report = json.loads((folder / "report.json").read_bytes())
    rows = [
        json.loads((folder / f"history-{s}.json").read_bytes())
        for s in plan["spec"]["seeds"]
    ]
    if digest(rows) != report["history_digest"]:
        raise ValueError("history drift")
    results = [trial(r) for r in rows]
    path = folder / "last.json"
    out = dict(
        stats=summarize(results),
        results=results,
        source_history=digest(rows),
        decisions_digest=digest(results),
    )
    if replay:
        if json.loads(path.read_bytes()) != out:
            raise ValueError("last question replay drift")
    else:
        with path.open("x") as f:
            json.dump(out, f)
    print(folder.name, replay, out["stats"]["primary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
