"""Cold audit, 9-episode replay, paired bootstraps, GAUNTLET Stage 2 & DIA85.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.lifelong_memory import (
    MEM_ARMS,
    LifelongMemoryBank,
    build_120_episode_stream,
)

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA85.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 85085) -> list[float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return [round(float(arr.mean()), 5), round(float(lo), 5), round(float(hi), 5)]


def _read_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(items))
    out: dict[str, Any] = {
        "n_ep": len(items),
        "acc": round(100.0 * sum(d["correct"] / d["n_q"] for d in items) / n, 4),
        "perfect": round(100.0 * sum(d["exact"] for d in items) / n, 4),
        "brier": round(sum(d["squared"] / d["n_q"] for d in items) / n, 5),
    }
    if "recalled" in items[0]:
        out["recall_pct"] = round(100.0 * sum(int(d["recalled"]) for d in items) / n, 2)
    return out


def _cold_replay(rows: list[dict[str, Any]]) -> dict[str, Any]:
    # Cold replay first 9 episodes of stream 0 on consolidated bank
    eps = build_120_episode_stream(0)
    s0 = [r for r in rows if r["stream"] == 0]
    bank = LifelongMemoryBank("consolidated", max_slots=12)
    max_diff = 0.0
    for i in range(9):
        ep = eps[i]
        out = bank.process_episode(ep["x_tr"], ep["y_tr"], ep["x_te"], seed=ep["sid"], is_noise=(ep["etype"] == "noise"))
        corr = int(((out["p"] >= 0.5).astype(np.intp) == ep["y_te"]).sum())
        sq = float(((out["p"] - ep["y_te"]) ** 2).sum())
        rec = s0[i]["arms"]["consolidated_lifelong_memory"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]))
    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"episodes_replayed": 9, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    rows = _read_gz(raw_dir / "streams" / "rows.jsonl.gz")
    meta = json.loads((raw_dir / "summary_meta.json").read_text(encoding="utf-8"))
    replay = _cold_replay(rows)

    core_all = [r for r in rows if r["etype"] == "core"]
    core_30 = [r for r in rows if r["etype"] == "core" and r["ep"] >= 30]
    core_early = [r for r in rows if r["etype"] == "core" and r["ep"] < 40]
    core_late = [r for r in rows if r["etype"] == "core" and r["ep"] >= 80]
    drift_post = [r for r in rows if r["etype"] == "drift_post"]
    novel = [r for r in rows if r["etype"] == "novel"]
    noise = [r for r in rows if r["etype"] == "noise"]

    def _sum(rs: list[dict[str, Any]]) -> dict[str, Any]:
        return {a: _agg([r["arms"][a] for r in rs]) for a in MEM_ARMS}

    def _pdiff(rs: list[dict[str, Any]], a: str, b: str) -> list[float]:
        return _bootstrap_ci(np.array([100.0 * (r["arms"][a]["correct"] - r["arms"][b]["correct"]) / 64.0 for r in rs]))

    paired = {
        "core30_con_minus_fresh_pp": _pdiff(core_30, "consolidated_lifelong_memory", "fresh_no_memory"),
        "core30_con_minus_fifo_pp": _pdiff(core_30, "consolidated_lifelong_memory", "naive_fifo_bank"),
        "core30_con_minus_lru_pp": _pdiff(core_30, "consolidated_lifelong_memory", "lru_skillbank_v2"),
        "core30_con_minus_ewc_pp": _pdiff(core_30, "consolidated_lifelong_memory", "ewc_mlp_continual"),
        "novel_con_minus_fresh_pp": _pdiff(novel, "consolidated_lifelong_memory", "fresh_no_memory"),
        "drift_post_con_minus_fifo_pp": _pdiff(drift_post, "consolidated_lifelong_memory", "naive_fifo_bank"),
    }

    s_core30 = _sum(core_30)
    s_early = _sum(core_early)
    s_late = _sum(core_late)
    s_novel = _sum(novel)
    s_drift = _sum(drift_post)
    noise_adm_pct = 100.0 * sum(meta["noise_admitted"]["consolidated_lifelong_memory"]) / max(meta["noise_total"], 1)
    max_slots = int(meta["max_slots_seen"]["consolidated_lifelong_memory"])

    # Trajectory bins of 20 episodes for SVG curve
    bins = {}
    for b0 in range(0, 120, 20):
        sub = [r for r in core_all if b0 <= r["ep"] < b0 + 20]
        bins[f"{b0}-{b0+19}"] = {a: round(100.0 * sum(r["arms"][a]["correct"] / 64.0 for r in sub) / max(len(sub), 1), 2) for a in MEM_ARMS}

    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        {
            "model_id": a,
            "device": "cpu",
            "case_outcomes": {f"s{r['stream']}_e{r['ep']}": bool(r["arms"][a]["exact"]) for r in core_30},
            "training_metadata": {"seed": 85, "n_seeds": 6, "effective_batch_size": 1, "attempted_updates": len(core_30), "successful_updates": len(core_30)},
        }
        for a in ("consolidated_lifelong_memory", "lru_skillbank_v2", "naive_fifo_bank", "fresh_no_memory")
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    c1_pass = (
        paired["core30_con_minus_fresh_pp"][1] > 8.0
        and paired["core30_con_minus_fifo_pp"][1] > 3.0
        and paired["core30_con_minus_ewc_pp"][1] > 15.0
    )
    c2_pass = (
        paired["novel_con_minus_fresh_pp"][1] >= -1.0
        and s_novel["consolidated_lifelong_memory"]["recall_pct"] <= 3.0
        and noise_adm_pct <= 10.0
    )
    c3_pass = (
        paired["drift_post_con_minus_fifo_pp"][1] > 5.0
        and (s_late["consolidated_lifelong_memory"]["acc"] - s_early["consolidated_lifelong_memory"]["acc"]) >= 3.0
        and max_slots <= 12
    )
    c4_pass = replay["passed"] and (not s2["has_adapter_error"])
    decision = "ADOPT_CONSOLIDATED_LIFELONG_MEMORY" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia85-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_recurring_and_late_retention": bool(c1_pass),
            "c2_zero_novel_interference_and_noise_gate": bool(c2_pass),
            "c3_obsolete_correction_and_efficiency": bool(c3_pass),
            "c4_integrity_and_gauntlet": bool(c4_pass),
        },
        "noise_admitted_pct": {
            k: round(100.0 * sum(v) / max(meta["noise_total"], 1), 2)
            for k, v in meta["noise_admitted"].items()
        },
        "max_slots_seen": meta["max_slots_seen"],
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "slices": {
            "core_all": _sum(core_all),
            "core_ge30": s_core30,
            "core_early_lt40": s_early,
            "core_late_ge80": s_late,
            "drift_post": s_drift,
            "novel": s_novel,
            "noise": _sum(noise),
        },
        "recurring_trajectory_bins": bins,
        "paired": paired,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("--dest", type=Path, default=DEST_DEFAULT)
    args = ap.parse_args()
    out = audit(args.raw_dir, args.dest)
    print(json.dumps({
        "decision": out["decision"],
        "criteria": out["criteria"],
        "noise_admitted_pct": out["noise_admitted_pct"],
        "replay_check": out["replay_check"],
        "stage2_counts": out["stage2_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
