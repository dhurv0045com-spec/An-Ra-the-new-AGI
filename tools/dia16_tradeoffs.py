"""Post hoc contrasts. A changed reply need not identify a switch to the learner."""

import json
from pathlib import Path

from experiments.dia03.active_study import world
from experiments.dia16_study import paired


def tradeoffs(folder):
    panels = {}
    for path in sorted(folder.glob("history-*.json")):
        row = json.loads(path.read_bytes())
        panels.setdefault(row["block"], []).append(row)
    late = panels["switch"] + panels["switch_repeat"]
    steady = [
        r for k in ("rare", "repeat", "recurring", "stable") for r in panels.get(k, [])
    ]
    modes = list(late[0]["arms"])

    def score(rows):
        return {
            "histories": len(rows),
            "correct": {m: sum(r["arms"][m]["correct"] for r in rows) for m in modes},
        }

    visibility = {m: 0 for m in modes}
    for row in late:
        old = world("recurring", row["seed"])
        for m, arm in row["arms"].items():
            x, reply = arm["purchase"]
            visibility[m] += int(
                any(bit != str(int(q == old.answer(x))) for q, bit in reply.items())
            )
    groups = {}
    for name, rows in [
        ("late", late),
        ("steady", steady),
        ("all", [r for block in panels.values() for r in block]),
    ]:
        groups[name] = score(rows)
        groups[name]["vs_filter"] = {
            m: paired([r["arms"] for r in rows], m, "filter")
            for m in modes
            if m != "filter"
        }
    gate = json.loads((folder / "execution/stage2.json").read_bytes())
    comparison = next(v for v in gate["verdicts"] if v["test_id"] == "G02")
    return {
        "post_hoc": True,
        "groups": groups,
        "late_reply_changes": visibility,
        "G02": {"status": comparison["status"], "reason": comparison["reason"]},
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(tradeoffs(Path(sys.argv[1])), indent=2))
