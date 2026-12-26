"""Keep matched contrasts, outcome traces and denominators without the raw logs."""

import json
import sys
from pathlib import Path


def paired(rows, a, b):
    diffs = [int(r[a]["exact"][-1]) - int(r[b]["exact"][-1]) for r in rows]
    return {"wins": diffs.count(1), "ties": diffs.count(0), "losses": diffs.count(-1)}


def reduce_screen(d):
    reports = d["summary"]
    for task, arms in reports.items():
        rows = [row["tasks"][task] for row in d["rows"]]
        for name, arm in arms.items():
            arm["adaptive_vs_arm"] = paired(rows, "adaptive", name)
            arm["outcomes"] = "".join(outcome(row[name]) for row in rows)
    return reports


def outcome(row):
    return "+" if row["exact"][-1] else "x" if row["committed"] else "-"


def collect(folder):
    def read(name):
        return json.loads((folder / f"transfer-{name}.json").read_text(encoding="utf8"))

    replay, new, cross, mixed, guard = map(
        read, ("replay", "new", "cross", "mixed", "guard")
    )
    for dataset in mixed.values():
        for group, report in dataset["summary"].items():
            rows = [
                r["tests"]
                for batch in dataset["data"]
                for r in batch["rows"]
                if r["group"] == group
            ]
            for name, arm in report["scores"].items():
                arm["analogy_vs_arm"] = paired(rows, "analogy", name)
                arm["outcomes"] = "".join(outcome(r[name]) for r in rows)
                arm["mean_symbols"] = round(
                    sum(r[name]["symbols"] for r in rows) / len(rows), 2
                )
    for group, report in guard["summary"].items():
        cases = [r for r in guard["rows"] if r["group"] == group]
        report["outcomes"] = "".join(
            "?"
            if r["status"] == "ambiguous"
            else "-"
            if r["status"] == "incomplete"
            else "+"
            if r["before_exact"]
            else "x"
            for r in cases
        )
        report["empty_exact"] = "".join(str(int(r["empty"])) for r in cases)
        report["fresh_exact"] = "".join(str(int(r["fresh"])) for r in cases)
    return {
        "limits": new["limits"],
        "key": "Seed then within-seed index. + exact, x wrong, - incomplete, ? deferred",
        "replay31_40": reduce_screen(replay),
        "new101_124": reduce_screen(new),
        "cross211_222": cross["summary"],
        "mixed211_222": mixed["prior"]["summary"],
        "generated311_322": mixed["generated"]["summary"],
        "guard411_422": guard["summary"],
    }


if __name__ == "__main__":
    result = collect(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
