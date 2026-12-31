"""DIA-87 runner: 6 independent evolutionary lineages G0 -> G1 -> G2 -> G3."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from experiments.nova.recursive_learner import run_lineage


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--lineages", type=int, default=6)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    lin_dir = out_dir / "lineages"
    lin_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    gz_path = lin_dir / "lineages.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        for i in range(int(args.lineages)):
            print(f"[DIA-87] Lineage {i + 1}/{args.lineages} (G0->G1->G2->G3)...", flush=True)
            row = run_lineage(i)
            f.write(json.dumps(row, sort_keys=True) + "\n")

    elapsed = round(time.perf_counter() - t0, 2)
    (out_dir / "meta.json").write_text(
        json.dumps({"lineages": args.lineages, "elapsed_s": elapsed}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"[DIA-87] Finished {args.lineages} lineages in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
