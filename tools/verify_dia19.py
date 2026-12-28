"""Independent recount of saved histories, including the cost of changing one's mind."""

import json
import sys
from pathlib import Path

from experiments.dia03.loom import digest
from experiments.dia19_study import BLOCKS, summarize, verify


def audit(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    report = read("report.json")
    matched = read("plan.json")["spec"]["campaign_id"] == "BALAH-DIA19D"
    rows = []
    for i, panel in enumerate(BLOCKS):
        first = (201000 if matched else 191000) + 1000 * i
        for seed in range(first, first + 128):
            row = read(f"history-{seed}.json")
            if row["seed"] != seed or row["panel"] != panel:
                raise ValueError("identity changed")
            verify(row, matched)
            rows.append(row)
    if len(list(folder.glob("history-*.json"))) != 512 or report[
        "history_digest"
    ] != digest(rows):
        raise ValueError("history drift")
    for stage in ("execution", "replay"):
        if (
            not read(stage + "/parity.json")["passed"]
            or not read(stage + "/stage0.json")["preflight_passed"]
            or read(stage + "/stage2.json")["counts"] != report["stage2"]
        ):
            raise ValueError("gate drift")
    summary = summarize(rows, matched)
    if report["contrasts"] != summary["contrasts"]:
        raise ValueError("contrast mismatch")
    for panel, block in report["blocks"].items():
        for m, stats in block["scores"].items():
            current = summary["blocks"][panel]["scores"][m]
            if (
                any(current[key] != v for key, v in stats.items())
                or current["fixed"] - current["broke"]
                != current["curve"][2] - current["curve"][1]
            ):
                raise ValueError("score drift")
    return summary["blocks"]["overall"]["scores"]["repair"]


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, audit(Path(path)))
