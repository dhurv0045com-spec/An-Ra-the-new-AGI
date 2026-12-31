"""Independent post-run audit. The exhaustive teacher catalog is never available to search."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import permutations, product
import json
import operator
from pathlib import Path

import numpy as np

from experiments import dia35
from experiments.dia03.loom import digest
from experiments.dia33 import execute
from experiments.dia34 import bits


@lru_cache(maxsize=1)
def catalog():
    """Enumerate clean mixed teacher functions, ignoring how often each syntax occurs."""
    ops = (operator.and_, operator.or_, operator.xor)
    patterns = [p for p in product(ops, repeat=4) if len(set(p)) == 3]
    input_tables = [bits(x for x in range(256) if (x >> j) & 1) for j in range(8)]
    tables = set()
    for a, b, c, d, e in permutations(input_tables, 5):
        if a > b:  # Every root construction starts with a commutative pair.
            continue
        for f, g, h, j in patterns:
            left = f(a, b)
            tables.add(j(h(g(left, c), d), e))
            tables.add(j(h(left, g(c, d)), e))
            tables.add(j(g(left, c), h(d, e)))
    # Column x flags functions that return one at input x.
    raw = b"".join(table.to_bytes(32, "little") for table in tables)
    arr = np.unpackbits(
        np.frombuffer(raw, dtype=np.uint8).reshape(-1, 32), axis=1, bitorder="little"
    )
    columns = tuple(
        int.from_bytes(row.tobytes(), "little")
        for row in np.packbits(arr.T, axis=1, bitorder="little")
    )
    return frozenset(tables), columns


def compatible(mask, labels):
    tables, columns = catalog()
    candidates = (1 << len(tables)) - 1
    for x in range(256):
        if mask >> x & 1:
            candidates &= columns[x] if labels >> x & 1 else ~columns[x]
    return candidates.bit_count()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def audit(folder):
    report = read(folder / "report.json")
    plan = read(folder / "plan.json")
    check(plan["protocol_sha256"] == report["protocol"], "protocol mismatch")
    seeds = plan["spec"]["seeds"]
    rows = [read(folder / f"history-{s}.json") for s in seeds]
    check(digest(rows) == report["history_digest"], "history drift")
    totals = {p: Counter() for p in ("primary", *dia35.PANELS)}
    tables, _ = catalog()
    seen = set()
    for row, seed in zip(rows, seeds):
        panel = row["panel"]
        check(
            seed == row["seed"] and seed in dia35.seeds(panel, report["cohort"]),
            "world mismatch",
        )
        gold = bits(x for x in range(256) if execute(row["target"], x))
        check(
            gold in tables and gold not in seen, "target outside catalog or duplicate"
        )
        seen.add(gold)
        xs = dia35.order(seed)
        history = row["history"]
        buys = {q["x"] for q in history}
        mask = bits(xs[:24] + list(buys))
        test = bits(xs[160:])
        check(len(buys) == len(history) == 12 and buys <= set(xs[24:160]), "query leak")
        check(all(q["y"] == (gold >> q["x"] & 1) for q in history), "teacher error")
        check(
            (mask, mask & gold, test)
            == tuple(int(row[k], 16) for k in ("mask", "labels", "reserved")),
            "label leak",
        )
        n_before = compatible(bits(xs[:24]), bits(xs[:24]) & gold)
        n_after = compatible(mask, mask & gold)
        check(n_before >= n_after >= 1, "contradictory clean observations")
        outcome = Counter(
            worlds=1, unique_before=int(n_before == 1), unique_after=int(n_after == 1)
        )
        check(bool(row["noise"]) == (seed % 1000 < 16), "noise case missing")
        for condition in ("arms", "noise"):
            if not row[condition]:
                continue
            check(set(row[condition]) == set(dia35.ARMS), "missing arm")
            for arm, v in row[condition].items():
                wrong = bits(x for x in range(256) if execute(v["program"], x)) ^ gold
                check(
                    v["exact"] == int(not wrong)
                    and v["correct"] == 96 - (wrong & test).bit_count()
                    and v["first"] == (not (wrong >> xs[160] & 1)),
                    "scalar scoring mismatch",
                )
                check(not v["better_target"] or not v["offered"], "missed lower cost")
                if condition == "arms":
                    outcome[arm + "_unique_misses"] += int(n_after == 1 and wrong != 0)
                    outcome[arm + "_ambiguous_misses"] += int(
                        n_after > 1 and wrong != 0
                    )
                    outcome[arm + "_exact"] += int(not wrong)
                    outcome[arm + "_correct"] += v["correct"]
                else:
                    outcome[arm + "_noise_exact"] += int(not wrong)
        for p in (panel, "primary"):
            totals[p].update(outcome)
    for p, summary in totals.items():
        for arm in dia35.ARMS:
            check(
                all(
                    summary[arm + "_" + k] == report[p]["counts"][arm][k]
                    for k in ("exact", "correct")
                ),
                "aggregate drift",
            )
    return dict(catalog_size=len(tables), totals=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
