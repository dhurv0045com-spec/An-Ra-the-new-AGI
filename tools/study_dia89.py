"""DIA-89 runner: 48 main difficulty-tier worlds + N & D scaling curves."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from experiments.nova.arch_scaling import ARCH_ARMS, make_arch_world, run_arch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Main difficulty tiers: 16 easy + 16 hard + 16 null = 48 worlds
    with gzip.open(out_dir / "main.jsonl.gz", "wt", encoding="utf-8") as f:
        for ti, tier in enumerate(("easy", "hard", "null")):
            print(f"[DIA-89] Main tier: {tier} (16 worlds)...", flush=True)
            for k in range(16):
                seed = 989000000 + ti * 10000 + k
                w = make_arch_world(tier, seed, d=16, n_tr=48, n_q=48)
                arms_out = {arm: run_arch(w, arm) for arm in ARCH_ARMS}
                f.write(json.dumps({"tier": tier, "kind": w["kind"], "seed": seed, "arms": arms_out}, sort_keys=True) + "\n")

    # Scaling curve in N at D=16
    with gzip.open(out_dir / "scale_n.jsonl.gz", "wt", encoding="utf-8") as f:
        for n_tr in (16, 32, 64, 128):
            print(f"[DIA-89] Scale N={n_tr} (8 worlds)...", flush=True)
            for k in range(8):
                seed = 989200000 + n_tr * 100 + k
                w = make_arch_world("scale_n", seed, d=16, n_tr=n_tr, n_q=48)
                arms_out = {arm: run_arch(w, arm) for arm in ("monolithic_mlp", "parallel_ensemble", "adaptive_compute_router")}
                f.write(json.dumps({"n_tr": n_tr, "d": 16, "seed": seed, "arms": arms_out}, sort_keys=True) + "\n")

    # Scaling curve in D at N=48
    with gzip.open(out_dir / "scale_d.jsonl.gz", "wt", encoding="utf-8") as f:
        for d in (16, 20, 24, 32):
            print(f"[DIA-89] Scale D={d} (8 worlds)...", flush=True)
            for k in range(8):
                seed = 989400000 + d * 100 + k
                w = make_arch_world("scale_d", seed, d=d, n_tr=48, n_q=48)
                arms_out = {arm: run_arch(w, arm) for arm in ("monolithic_mlp", "parallel_ensemble", "adaptive_compute_router")}
                f.write(json.dumps({"n_tr": 48, "d": d, "seed": seed, "arms": arms_out}, sort_keys=True) + "\n")

    elapsed = round(time.perf_counter() - t0, 2)
    (out_dir / "meta.json").write_text(json.dumps({"elapsed_s": elapsed}, indent=2), encoding="utf-8")
    print(f"[DIA-89] Finished in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
