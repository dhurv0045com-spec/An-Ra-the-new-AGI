"""DIA-88 runner: 6 diverse non-binary domains (4 source + 2 held-out), 16 worlds each."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from experiments.nova.cross_domain import (
    CROSS_ARMS,
    CROSS_DOMAINS,
    CROSS_DOMAINS_SOURCE,
    estimate_shared_prior,
    evaluate_world,
    make_domain_world,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--per-domain", type=int, default=16)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Estimate shared empirical-Bayes prior strictly on separate source-calibration worlds!
    cal_worlds = [
        make_domain_world(dom, 988000000 + di * 10000 + k)
        for di, dom in enumerate(CROSS_DOMAINS_SOURCE)
        for k in range(6)
    ]
    shared_prior = estimate_shared_prior(cal_worlds)
    (out_dir / "shared_prior.json").write_text(
        json.dumps({"group_scales": [round(float(v), 5) for v in shared_prior]}, indent=2),
        encoding="utf-8",
    )

    gz_path = out_dir / "worlds.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        for di, dom in enumerate(CROSS_DOMAINS):
            print(f"[DIA-88] Domain {di + 1}/{len(CROSS_DOMAINS)}: {dom} ({args.per_domain} worlds)...", flush=True)
            for k in range(int(args.per_domain)):
                seed = 988100000 + di * 100000 + k
                w = make_domain_world(dom, seed)
                arms_out = {arm: evaluate_world(w, arm, shared_prior=shared_prior) for arm in CROSS_ARMS}
                f.write(json.dumps({"domain": dom, "seed": seed, "task_type": w["task_type"], "arms": arms_out}, sort_keys=True) + "\n")

    elapsed = round(time.perf_counter() - t0, 2)
    (out_dir / "meta.json").write_text(json.dumps({"per_domain": args.per_domain, "elapsed_s": elapsed}, indent=2), encoding="utf-8")
    print(f"[DIA-88] Finished {len(CROSS_DOMAINS) * args.per_domain} worlds in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
