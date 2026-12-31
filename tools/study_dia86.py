"""DIA-86 study runner: Temporal world models, POMDP belief filtering, switching dynamics & planning.

All raw receipts stay outside Git in `<out_dir>`.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from experiments.nova.temporal_world_model import (
    TEMP_ARMS,
    eval_delayed_control,
    eval_key_door_planning,
    eval_pomdp_agent,
    eval_switching_dynamics,
)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    folder = args.out_dir / "envs"
    folder.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter_ns()
    n_worlds = 24

    specs = (
        ("hidden_state_pomdp", 986000000, eval_pomdp_agent),
        ("delayed_consequence_control", 986200000, eval_delayed_control),
        ("switching_dynamics_world", 986400000, eval_switching_dynamics),
        ("key_door_planning_world", 986600000, eval_key_door_planning),
    )
    for name, sbase, fn in specs:
        print(f"[DIA-86] Running {name} ({n_worlds}w x {len(TEMP_ARMS)} agents)...", flush=True)
        with gzip.open(folder / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            for rep in range(n_worlds):
                sid = sbase + rep
                arms = {a: fn(a, sid) for a in TEMP_ARMS}
                f.write(json.dumps({"sid": sid, "env": name, "arms": arms}) + "\n")

    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    _save_json(args.out_dir / "timing.json", {"wall_s": wall})
    print(f"[DIA-86] Finished all 4 temporal suites (96w) in {wall:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
