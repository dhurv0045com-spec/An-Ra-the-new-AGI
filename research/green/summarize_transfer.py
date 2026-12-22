from pathlib import Path
from statistics import mean
import json, sys

root = Path(sys.argv[1])


def read(n):
    return json.loads((root / (n + ".json")).read_bytes())


rows = read("online")
by = {(r["seed"], r["timing"]): r for r in rows}
seeds = sorted(set(k for k, a in by))
assert len(by) == len(rows) == 60 and len(seeds) == 12
lines = [
    "# Curriculum and composition results",
    "",
    "## Growth on twelve shuffled curricula",
    "",
    "| Arm | Accuracy | Shared | Novel | Forgetting | Active steps |",
    "|---|---:|---:|---:|---:|---:|",
]
for arm in ("online", "yoked", "early", "shuffle", "wide"):
    g = [by[k, arm] for k in seeds]
    lines.append(
        "| "
        + arm
        + " | "
        + " | ".join(
            f"{100 * mean(r[m] for r in g):.2f}"
            for m in ("accuracy", "shared", "novel", "forgetting")
        )
        + f" | {mean(r['active_steps'] for r in g):.1f} |"
    )
    for i, s in enumerate(seeds):
        r = by[s, arm]
        assert (
            r["order"] == by[s, "online"]["order"]
            and sum(r["correct"]) == r["accuracy"] * 1024
        )
        if arm == "yoked":
            assert r["events"] == by[seeds[i - 1], "online"]["events"]
        if r["events"] == by[s, "online"]["events"]:
            assert r["correct"] == by[s, "online"]["correct"]
    if arm != "online":
        delta = [by[k, "online"]["accuracy"] - by[k, arm]["accuracy"] for k in seeds]
        print(
            "online vs",
            arm,
            round(100 * mean(delta), 3),
            sum(d > 0 for d in delta),
            sum(d == 0 for d in delta),
        )
for filename in ("projected", "pairs"):
    rows = read(filename)
    assert len(rows) == (288 if filename == "projected" else 192)
    lines += [
        "",
        "## " + filename,
        "",
        "All-start accuracy in percent. Each row pools eight seeds and 256 program presentations per seed. Duplicate programs may occur.",
        "",
        "| Input | Training | Length | Program | Soft | FP64 | Sharp | Hard | Assignment | Wrong assignment code |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]

    def key(r):
        return (
            "pair" if r.get("paired") else "factor",
            r["mode"],
            r["length"],
            r["kind"],
        )

    for k in sorted(set(map(key, rows))):
        group = [r for r in rows if key(r) == k]
        assert len(group) == len(set(r["seed"] for r in group)) == 8
        lines.append(
            "| "
            + " | ".join(map(str, k))
            + " | "
            + " | ".join(
                f"{100 * mean(r['stats'][a]['families'] / 256 for r in group):.2f}"
                for a in ("soft", "double", "sharp", "hard", "project", "project_wrong")
            )
            + " |"
        )
        if k[-1] == "collapse":
            assert all(r["stats"]["project"]["families"] == 0 for r in group)
        if filename == "pairs" and k[2:] == (64, "independent"):
            print(
                k,
                round(mean(sum(r["transition_correct"]) / 48 for r in group), 3),
                lines[-1],
            )
(root / "TABLES.md").write_text("\n".join(lines) + "\n")
