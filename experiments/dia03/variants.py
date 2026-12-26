"""Cross three previously taught concepts with simple conditions on short words.
All arms get identical examples and may search the full two-predicate space.
"""

import json
import random
import sys
from itertools import product
from pathlib import Path
from statistics import mean

from .extrapolate import labels
from .loom import Loom
from .reuse import learn, solve
from .workshop import counts, match, teach_binary


def words(lengths):
    return ["".join(s) for n in lengths for s in product("uv", repeat=n)]


def study():
    mind = Loom()
    for i in range(3):
        teach_binary(
            mind, "uv", lambda w, i=i: labels(i, w), 64, 171 + 100 * i, ask=False
        )
    bank = Loom.restore(mind.dump()).bank
    assert len(bank) == 3
    small = words(range(10))
    test = words((10, 11))
    features = {x: counts(x) for x in small + test}

    def predict(rule, x):
        if rule is None:
            return None
        if "both" in rule:
            return int(all(predict(c, x) for c in rule["both"]))
        return match(rule, features[x])

    rows = []
    for i, key, bias in product(range(3), ["u", "v", "uu", "uv", "vu", "vv"], range(4)):
        task = f"{i}/{key}/{bias}"
        rng = random.Random(task)
        groups = {(a, b): [] for a, b in product(range(2), repeat=2)}
        for x in small:
            groups[labels(i, x), features[x][key] == bias].append(x)
        # Each conjunct alone must give false positives. No holdout-dependent filtering.
        sizes = {(1, 1): 8, (1, 0): 16, (0, 1): 16, (0, 0): 24}
        if any(len(groups[k]) < n for k, n in sizes.items()):
            continue
        sample = {
            x: int(all(k)) for k, n in sizes.items() for x in rng.sample(groups[k], n)
        }
        gold = [int(labels(i, x) and features[x][key] == bias) for x in test]
        other = [x for x in small if x not in sample]
        short = [int(labels(i, x) and features[x][key] == bias) for x in other]
        results = {}
        for name, memory in [
            ("warm", bank),
            ("drop", bank[:i] + bank[i + 1 :]),
            ("cold", []),
        ]:
            p, checks = solve(sample, "uv", memory, scratch=True, first_fit=True)
            for tag, prog, work in [
                (name, p, checks),
                ("desk_" + name, learn(sample, "uv", memory), None),
            ]:
                errors = sum(predict(prog, x) != y for x, y in zip(test, gold))
                misses = sum(predict(prog, x) != y for x, y in zip(other, short))
                results[tag] = {
                    "checks": work,
                    "errors": errors,
                    "other_errors": misses,
                }
        rows.append(
            {
                "task": task,
                "positives": sum(gold),
                "short_positives": sum(short),
                "results": results,
            }
        )
    summary = {}
    for name in rows[0]["results"]:
        arms = [r["results"][name] for r in rows]
        summary[name] = {
            "exact": sum(a["errors"] == 0 for a in arms),
            "all_exact": sum(a["errors"] + a["other_errors"] == 0 for a in arms),
            "mean_checks": mean(a["checks"] for a in arms)
            if arms[0]["checks"]
            else None,
            "errors": sum(a["errors"] for a in arms),
        }
    wins = [
        r["results"]["warm"]["checks"] - r["results"]["cold"]["checks"] for r in rows
    ]
    return {
        "learned": bank,
        "candidates": 72,
        "included": len(rows),
        "n_test": len(test),
        "warm_cheaper": sum(x < 0 for x in wins),
        "cold_cheaper": sum(x > 0 for x in wins),
        "summary": summary,
        "rows": rows,
    }


if __name__ == "__main__":
    report = study()
    print({k: v for k, v in report.items() if k != "rows"})
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
