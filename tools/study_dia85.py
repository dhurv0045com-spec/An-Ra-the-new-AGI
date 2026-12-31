"""DIA-85 study runner: 6 independent 120-episode interleaved lifelong memory streams (`K_max=12`).

All raw receipts stay outside Git in `<out_dir>`.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from experiments.nova.lifelong_memory import (
    EWCContinualMLP,
    LifelongMemoryBank,
    build_120_episode_stream,
    run_fresh_episode,
)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _score(p: np.ndarray, t: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    pv = np.asarray(p, dtype=np.float64)
    tv = np.asarray(t, dtype=np.intp)
    corr = int(((pv >= 0.5).astype(np.intp) == tv).sum())
    sq = float(((pv - tv) ** 2).sum())
    out: dict[str, Any] = {"n_q": len(tv), "correct": corr, "exact": int(corr == len(tv)), "squared": round(sq, 6)}
    if extra:
        out.update(extra)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    folder = args.out_dir / "streams"
    folder.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter_ns()
    n_streams = 6
    noise_stats: dict[str, list[int]] = {"naive_fifo_bank": [], "lru_skillbank_v2": [], "consolidated_lifelong_memory": []}
    max_slots_stats: dict[str, int] = {"naive_fifo_bank": 0, "lru_skillbank_v2": 0, "consolidated_lifelong_memory": 0}

    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for s_idx in range(n_streams):
            print(f"[DIA-85] Stream {s_idx + 1}/{n_streams} (120 episodes)...", flush=True)
            eps = build_120_episode_stream(s_idx)
            b_fifo = LifelongMemoryBank("naive_fifo", max_slots=12)
            b_lru = LifelongMemoryBank("lru_v2", max_slots=12)
            b_con = LifelongMemoryBank("consolidated", max_slots=12)
            ewc = EWCContinualMLP(d=16, width=64, lam=25.0, seed=8500 + s_idx)

            for ep in eps:
                is_n = ep["etype"] == "noise"
                pf = run_fresh_episode(ep)
                rf = b_fifo.process_episode(ep["x_tr"], ep["y_tr"], ep["x_te"], seed=ep["sid"], is_noise=is_n)
                rl = b_lru.process_episode(ep["x_tr"], ep["y_tr"], ep["x_te"], seed=ep["sid"], is_noise=is_n)
                rc = b_con.process_episode(ep["x_tr"], ep["y_tr"], ep["x_te"], seed=ep["sid"], is_noise=is_n)
                pe = ewc.process_episode(ep["x_tr"], ep["y_tr"], ep["x_te"])

                f.write(json.dumps({
                    "stream": s_idx,
                    "ep": ep["ep"],
                    "etype": ep["etype"],
                    "sid": ep["sid"],
                    "arms": {
                        "fresh_no_memory": _score(pf, ep["y_te"]),
                        "naive_fifo_bank": _score(rf["p"], ep["y_te"], {"recalled": bool(rf["recalled"]), "n_slots": rf["n_slots"]}),
                        "lru_skillbank_v2": _score(rl["p"], ep["y_te"], {"recalled": bool(rl["recalled"]), "n_slots": rl["n_slots"]}),
                        "consolidated_lifelong_memory": _score(rc["p"], ep["y_te"], {"recalled": bool(rc["recalled"]), "n_slots": rc["n_slots"]}),
                        "ewc_mlp_continual": _score(pe, ep["y_te"]),
                    },
                }) + "\n")

            noise_stats["naive_fifo_bank"].append(b_fifo.noise_admitted)
            noise_stats["lru_skillbank_v2"].append(b_lru.noise_admitted)
            noise_stats["consolidated_lifelong_memory"].append(b_con.noise_admitted)
            max_slots_stats["naive_fifo_bank"] = max(max_slots_stats["naive_fifo_bank"], b_fifo.max_len_seen)
            max_slots_stats["lru_skillbank_v2"] = max(max_slots_stats["lru_skillbank_v2"], b_lru.max_len_seen)
            max_slots_stats["consolidated_lifelong_memory"] = max(max_slots_stats["consolidated_lifelong_memory"], b_con.max_len_seen)

    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    _save_json(args.out_dir / "summary_meta.json", {
        "wall_s": wall,
        "n_streams": n_streams,
        "noise_admitted": noise_stats,
        "noise_total": n_streams * 12,
        "max_slots_seen": max_slots_stats,
    })
    print(f"[DIA-85] Finished {n_streams}x120=720 episodes in {wall:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
