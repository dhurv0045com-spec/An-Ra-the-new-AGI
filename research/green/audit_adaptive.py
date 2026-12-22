"""Validate experiment counts and summarize all matched decisions."""

from pathlib import Path
import json, csv, sys
from collections import defaultdict, Counter

rows = json.loads(Path(sys.argv[1]).read_bytes())
groups = defaultdict(Counter)
seen = set()
traces = []
for r in rows:
    k = (r["space"], r["noise"], r["budget"], r["policy"])
    ident = k + (r["seed"], r["reverse"])
    assert ident not in seen
    seen.add(ident)
    c = Counter(r["counts"])
    assert c["episodes"] == c["correct"] + c["wrong"] + c["abstain"] == 24
    assert c["grow"] + c["reuse"] + c["abstain"] == 24 and c["changed"] == 0
    assert c["queries"] <= 24 * r["budget"] and c["conflicts"] == 12
    assert (
        abs(
            c["utility"]
            - (c["correct"] - c["wrong"] - 0.02 * c["queries"] - 0.05 * c["grow"])
        )
        < 1e-8
    )
    if k[1:] == (0, 4, "adaptive"):
        assert c["correct"] == 24 and c["grow"] == 3 and c["reject_conflict"] == 12
    groups[k].update(c)
    if r["trace"]:
        traces.append(r)
assert len(seen) == 3072 and len(groups) == 192
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
(out / "examples.json").write_text(json.dumps(traces, indent=1) + "\n")
fields = "episodes correct wrong abstain reuse grow wrong_reuse reject_conflict reject_true queries retention_checks changed program".split()
with (out / "results.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["space", "noise", "budget", "policy", *fields, "utility_per_episode"])
    for k, c in sorted(groups.items()):
        assert c["episodes"] == 384
        w.writerow([*k, *[c[v] for v in fields], round(c["utility"] / 384, 6)])
        if k[2] in (4, 16) and k[3] in (
            "adaptive",
            "forced",
            "random",
            "no_library",
            "legacy",
        ):
            print(
                k,
                *[
                    c[t]
                    for t in "correct wrong abstain grow reject_conflict queries retention_checks".split()
                ],
                round(c["utility"] / 384, 4),
            )
print(
    "retention checks",
    sum(c["retention_checks"] for k, c in groups.items() if k[-1] == "adaptive"),
)
