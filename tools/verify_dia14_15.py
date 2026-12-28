"""Rescore receipts without invoking the forecasting policy or the switch builder."""

import argparse
import json
from pathlib import Path

from experiments.dia03.active_study import require, world
from experiments.dia03.loom import digest
from experiments.dia14_15 import ARMS
from experiments.dia14_15_campaign import behavior, design
from experiments.dia14_15_study import BLOCKS, summarize


def validate(row, name, seed):
    regime = {
        "rare": "rare",
        "repeat": "rare",
        "to_rare": "rare",
        "stable": "stable",
        "independent": "independent",
    }.get(name, "recurring")
    case = world(regime, seed)
    require(row["seed"] == seed and row["block"] == name, "wrong history")
    require(
        row["prior"] == case.prior and tuple(row["queries"]) == case.test,
        "wrong inputs",
    )
    require(
        len(row["transcript"]) == 3 and len({x for x, _ in row["transcript"]}) == 3,
        "wrong purchases",
    )

    # Reconstruct the rule by purchase number, independent of the panel's
    # assignment of mappings to words in the candidate pool.
    def answer(x, turn):
        if name == "to_rare":
            order = case.inactive if turn < 2 else case.orders[-1]
        elif name in ("switch", "switch_repeat", "early"):
            pivot = 1 if name == "early" else 2
            order = case.orders[-1] if turn < pivot else case.inactive
        else:
            return case.answer(x)
        return "".join(x[i] for i in order)

    for turn, (x, reply) in enumerate(row["transcript"]):
        require(
            x in case.pool
            and len(reply) == 7
            and reply[""] == "0"
            and all(sorted(k) == sorted(x) for k in reply if k),
            "bad budget",
        )
        require(
            all(v == str(int(k == answer(x, turn))) for k, v in reply.items()),
            "stale reply",
        )
    gold = [answer(x, 3) for x in case.test]
    require(gold == row["gold"], "hidden answer mismatch")
    require(set(row["arms"]) == set(ARMS), "missing arm")
    for a in row["arms"].values():
        matches = [q == y for q, y in zip(a["first"], gold, strict=True)]
        require(
            sum(matches) == a["correct"] and matches[0] == a["first_correct"],
            "wrong score",
        )
    return row["arms"]


def breakdown(rows):
    return {
        "histories": len(rows),
        "correct": {arm: sum(r[arm]["correct"] for r in rows) for arm in ARMS},
    }


def verify(root):
    def read(name):
        return json.loads((root / name).read_bytes())

    report = read("report.json")
    plan = read("plan.json")
    require(
        design(report["source"], False) == plan
        and plan["protocol_sha256"] == report["protocol"],
        "plan mismatch",
    )
    require(
        len(list(root.glob("history-*.json"))) == 576 and report["jobs"] == 3456,
        "incorrect coverage",
    )
    records = []
    panels = {}
    diagnostics = {}
    for name, start in BLOCKS.items():
        rows = []
        for s in range(start, start + 64):
            record = read(f"history-{s}.json")
            require(record["protocol"] == report["protocol"], "foreign history")
            validate(record, name, s)
            records.append(digest(behavior(record)))
            rows.append(record)
        panels[name] = [r["arms"] for r in rows]
        diagnostics[name] = {}
        for group, check in [
            ("joint_conflict", lambda r: r["arms"]["all"]["fallback"]),
            ("joint_support", lambda r: not r["arms"]["all"]["fallback"]),
            ("final_hit", lambda r: "1" in r["transcript"][-1][1].values()),
            ("final_miss", lambda r: "1" not in r["transcript"][-1][1].values()),
        ]:
            diagnostics[name][group] = breakdown([r["arms"] for r in rows if check(r)])
    require(digest(records) == report["history_digest"], "behavior digest mismatch")
    require(
        all(report[k] == v for k, v in summarize(panels).items()), "aggregate mismatch"
    )
    for stage in ("execution", "replay"):
        require(read(stage + "/parity.json")["passed"], "parity error")
        for n, expected in [(0, 4), (2, 2)]:
            gate = read(f"{stage}/stage{n}.json")
            require(
                not gate["has_adapter_error"]
                and gate["counts"]["PASS"] == expected
                and gate["counts"]["FAIL"] == 0,
                "Gauntlet issue",
            )
    return diagnostics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(verify(parser.parse_args().folder), indent=2))
