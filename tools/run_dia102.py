"""DIA-102 Runner: Generates versioned benchmark audit, disjointness proof & shortcut baseline report."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from janus_nova_three.dia102_benchmark import (
    SPLITS,
    audit_disjointness,
    build_benchmark_suite,
)
from janus_nova_three.dia102_controls import evaluate_controls


def main() -> None:
    suite = build_benchmark_suite(seed=102000)
    disj = audit_disjointness(suite)
    split_stats: dict[str, Any] = {}
    for sp in SPLITS:
        exs = suite["splits"][sp]
        fams = Counter(ex.problem.family for ex in exs)
        plan_dist = Counter(ex.gold for ex in exs if ex.problem.family == "planning")
        mem_dist = Counter(ex.gold for ex in exs if ex.problem.family in ("memory", "memory_hop"))
        split_stats[sp] = {
            "n_examples": len(exs),
            "families": dict(fams),
            "planning_gold_dist": dict(plan_dist),
            "memory_gold_dist": dict(mem_dist),
            "n_cf_pairs": len(suite["cf_pairs"].get(sp, [])),
        }

    # Evaluate shortcut controls on VALIDATION, DEV_STRESS, and LOCKED_TEST (controls only — zero model tuning!)
    controls = {
        sp: evaluate_controls(suite["splits"]["TRAIN"], suite["splits"][sp], suite["cf_pairs"][sp])
        for sp in ("VALIDATION", "DEV_STRESS", "LOCKED_TEST")
    }

    res = {
        "schema": "dia102-disjoint-benchmark-v1",
        "seed": 102000,
        "disjointness": disj,
        "splits": split_stats,
        "shortcut_controls": controls,
    }
    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA102" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print("DISJOINTNESS:", {k: disj[k] for k in ("all_zero_byte_overlap", "all_zero_entity_overlap", "all_zero_perm_overlap")})
    print("DEV_STRESS CONTROLS:")
    for name, rec in controls["DEV_STRESS"].items():
        print(f"  {name:30s} | single={rec['single_acc']*100:5.1f}% | cf_pair={rec['cf_pair_mean']*100:5.1f}% | priv={rec['privileged']}")
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
