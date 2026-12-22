"""Check inventories and generate seed-paired development tables."""

from pathlib import Path
from statistics import mean
import sys, json

root = Path(sys.argv[1])


def read(n):
    return json.loads((root / (n + ".json")).read_bytes())


rows = read("growth_results")["rows"] + read("wide")
key = lambda x: (x["timing"] + "_" + x["replay"], x["reverse"], x["seed"])
index = {key(x): x for x in rows}
assert len(rows) == len(index) == 180
arms = sorted(set(k[0] for k in index))
seeds = sorted(set(k[-1] for k in index))
assert len(seeds) == 6 and len(arms) == 15
for x in rows:
    assert sum(x["correct"]) == x["accuracy"] * 1024
    assert x["active_steps"] == {"early": 3968, "fixed": 2048, "wide": 5120}.get(
        x["timing"], 3584
    )
text = [
    "# Growth and execution pilot tables",
    "",
    "Means over six matched seeds. Accuracy and deltas are in percent and percentage points respectively. Forward introduces shared tasks first. Reverse introduces the two novel tasks first.",
    "",
]
for rev in (False, True):
    text += [
        "## " + ("Reverse" if rev else "Forward"),
        "",
        "| Arm | Accuracy | Shared | Novel | Forgetting |",
        "|---|---:|---:|---:|---:|",
    ]
    for a in arms:
        text.append(
            "| "
            + a
            + " | "
            + " | ".join(
                f"{100 * mean(index[a, rev, s][m] for s in seeds):.2f}"
                for m in ("accuracy", "shared", "novel", "forgetting")
            )
            + " |"
        )
    text += [
        "",
        "| Contrast | Mean | Positive seeds | Minimum | Maximum |",
        "|---|---:|---:|---:|---:|",
    ]
    for a, b in [
        ("early_rotate", "wide_rotate"),
        ("early_fresh", "late_prefix"),
        ("early_fresh", "late_fresh"),
        ("early_rotate", "late_rotate"),
        ("late_rotate", "late_prefix"),
        ("late_rotate", "late_fresh"),
        ("late_rotate", "matched_rotate"),
        ("late_rotate", "fixed_rotate"),
        ("residual_rotate", "late_rotate"),
        ("residual_rotate", "sham_rotate"),
    ]:
        ds = [
            100 * (index[a, rev, s]["accuracy"] - index[b, rev, s]["accuracy"])
            for s in seeds
        ]
        text.append(
            f"| {a} minus {b} | {mean(ds):+.2f} | {sum(d > 0 for d in ds)}/6 | {min(ds):+.2f} | {max(ds):+.2f} |"
        )
    text.append("")
r = read("rollout_final")
assert len(r) == 288
text += [
    "## Operator learning at length 64",
    "",
    "| Mode | Reversible | Local | Soft | Hard | Path survived | Wrong start scored against original | Changed targets | Both correct on changed |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|",
]
for rev in (True, False):
    for mode in ("terminal", "first", "random", "step1"):
        sub = [
            x
            for x in r
            if x["length"] == 64 and x["mode"] == mode and x["reversible"] == rev
        ]
        assert len(sub) == 6
        text.append(
            f"| {mode} | {rev} | "
            + " | ".join(
                f"{100 * mean(x[k] / 512 / (64 if k == 'local' else 1) for x in sub):.2f}"
                for k in ("local", "soft", "hard", "survival", "wrong_key")
            )
            + f" | {sum(x['changed'] for x in sub)} | {sum(x['changed_joint'] for x in sub)} |"
        )
(root / "TABLES.md").write_text("\n".join(text) + "\n", encoding="utf8")
