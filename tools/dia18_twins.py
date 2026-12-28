"""Exploratory paired endings. Each stored question is asked before the fork is revealed."""

import json
import sys
from pathlib import Path

from experiments import dia18
from experiments.dia03.active_study import require
from experiments.dia14_15_study import panel
from experiments.dia18 import ARMS, BLOCKS, trial
from tools.verify_dia16 import check


def twin(row):
    seed = row["seed"]
    stay = row["block"] == "recurring"
    other = "switch" if stay else "recurring"
    alt = trial(panel(other, seed)) | {"seed": seed, "block": other}
    check(alt, other, seed, dia18)
    require(
        all(alt[k] == row[k] for k in ("prior", "prefix", "queries")), "prefix changed"
    )
    scores = {}
    for m in ARMS:
        a, b = row["arms"][m], alt["arms"][m]
        x, qs = a["purchase"]
        y, rs = b["purchase"]
        require(x == y and set(qs) == set(rs), "purchase anticipates ending")
        low, high = (a, b) if stay else (b, a)
        scores[m] = (
            low["correct"],
            high["correct"],
            int(qs != rs),
            "1" in low["purchase"][1].values(),
            "1" in high["purchase"][1].values(),
        )
    return scores


def analyze(folder):
    data = []
    for block in ("recurring", "switch", "switch_repeat"):
        for seed in range(BLOCKS[block], BLOCKS[block] + 48):
            row = json.loads((folder / f"history-{seed}.json").read_bytes())
            require(row["seed"] == seed and row["block"] == block, "wrong history")
            data.append(twin(row))
    out = {}
    for m in ARMS:
        same, changed, revealed, stay_hit, switch_hit = zip(
            *(r[m] for r in data), strict=True
        )
        out[m] = {
            "stay_hits": sum(stay_hit),
            "switch_hits": sum(switch_hit),
            "stay_correct_on_hit": sum(
                n for n, h in zip(same, stay_hit, strict=True) if h
            ),
            "switch_correct_on_hit": sum(
                n for n, h in zip(changed, switch_hit, strict=True) if h
            ),
            "stay": sum(same),
            "switch": sum(changed),
            "distinguishable": sum(revealed),
            "sum_of_minima": sum(min(a, b) for a, b in zip(same, changed, strict=True)),
        }
    return {"histories": len(data), "per_ending": 8 * len(data), "arms": out}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = analyze(folder)
    result["history_digest"] = json.loads((folder / "report.json").read_bytes())[
        "history_digest"
    ]
    Path(sys.argv[2]).write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(result)
