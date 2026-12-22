"""Rebuild the evaluation tables from per-stream receipts. No training."""

import sys, json, csv
from collections import Counter, defaultdict
from pathlib import Path

p = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)


def read(n):
    return json.loads((p / (n + ".json")).read_bytes())


def save(name, headers, records):
    with (out / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(records)


stats = defaultdict(Counter)
receipts = []
for panel, expected in [("neural", 240), ("packed", 192)]:
    rows = read(panel)
    assert len(rows) == expected
    seen = set()
    for row in rows:
        k = panel, row["policy"], row.get("packed", False), row["regime"], row["noise"]
        assert (k, row["seed"]) not in seen
        seen.add((k, row["seed"]))
        c = Counter(row["counts"])
        assert c["final"] + c["wrong"] + c["silent"] == 128
        assert (
            sum(
                c[a]
                for a in (
                    "hit",
                    "grow",
                    "reuse",
                    "route_full",
                    "skill_full",
                    "uncertain",
                )
            )
            == 104
        )
        assert c["queries"] <= 104 * (16 if k[-1] else 4)
        assert row["bytes"] == (14336 if k[2] else 14384)
        if k[1] == "protected":
            assert c["lost"] == c["changed"] == 0
            for cut in row["cuts"]:
                assert cut["capacity"][0] <= (22 if k[2] else 12)
                assert cut["capacity"][1] <= (12 if k[2] else 6)
        c["runs"] = 1
        stats[k].update(c)
        receipts.append((k, row["seed"], c))
assert len(stats) == 54 and all(c["runs"] == 8 for c in stats.values())
fields = "pre post final wrong silent queries hit grow reuse reject wrong_hit uncertain route_full skill_full old_correct_checks lost changed".split()
head = ["study", "policy", "int8", "condition", "label_error"]
save(
    "streams.csv",
    head + ["seed"] + fields,
    [[*k, s, *[c[f] for f in fields]] for k, s, c in receipts],
)
save(
    "summary.csv",
    head + ["runs"] + fields,
    [[*k, 8, *[c[f] for f in fields]] for k, c in sorted(stats.items())],
)
r = read("resolution")
assert len(set((x["seed"], x["ambiguous"], x["mode"]) for x in r)) == len(r) == 48
for x in r:
    c = Counter(x["counts"])
    assert c["tried"] == 256 and c["test_queries"] <= 256
    if x["mode"] == "active":
        assert c["exact"] == c["hidden_correct"]
print("verified", len(receipts) + len(r), "streams")
for condition in ("separated", "drift", "ambiguous"):
    for rate in (0.0, 0.1):
        c = stats["packed", "protected", True, condition, rate]
        print(
            condition,
            rate,
            *[
                c[k]
                for k in (
                    "pre",
                    "post",
                    "final",
                    "wrong",
                    "silent",
                    "old_correct_checks",
                    "reject",
                )
            ],
        )
