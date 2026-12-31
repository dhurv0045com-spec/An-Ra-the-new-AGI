"""Cold audit, paired bootstraps, Pareto frontier, GAUNTLET Stage 2 & DIA89.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.arch_scaling import ARCH_ARMS, make_arch_world, run_arch

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA89.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 89089) -> list[float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return [round(float(arr.mean()), 5), round(float(lo), 5), round(float(hi), 5)]


def _read_gz(p: Path) -> list[dict[str, Any]]:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    main_rows = _read_gz(raw_dir / "main.jsonl.gz")
    sn_rows = _read_gz(raw_dir / "scale_n.jsonl.gz")
    sd_rows = _read_gz(raw_dir / "scale_d.jsonl.gz")

    # Cold replay 3 worlds (easy, hard, null)
    max_diff = 0.0
    for tier in ("easy", "hard", "null"):
        r0 = next(r for r in main_rows if r["tier"] == tier)
        w0 = make_arch_world(tier, int(r0["seed"]), d=16, n_tr=48, n_q=48)
        got = run_arch(w0, "adaptive_compute_router")["acc_pct"]
        max_diff = max(max_diff, abs(got - r0["arms"]["adaptive_compute_router"]["acc_pct"]))
    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"

    eh_rows = [r for r in main_rows if r["tier"] in ("easy", "hard")]
    null_rows = [r for r in main_rows if r["tier"] == "null"]

    summary: dict[str, Any] = {}
    for arm in ARCH_ARMS:
        summary[arm] = {
            "easy_acc_pct": round(float(np.mean([r["arms"][arm]["acc_pct"] for r in main_rows if r["tier"] == "easy"])), 3),
            "hard_acc_pct": round(float(np.mean([r["arms"][arm]["acc_pct"] for r in main_rows if r["tier"] == "hard"])), 3),
            "eh_mean_acc_pct": round(float(np.mean([r["arms"][arm]["acc_pct"] for r in eh_rows])), 3),
            "eh_mean_brier": round(float(np.mean([r["arms"][arm]["brier"] for r in eh_rows])), 5),
            "null_abstain_pct": round(float(np.mean([100.0 if r["arms"][arm]["abstain"] else 0.0 for r in null_rows])), 3),
            "median_ms": round(float(np.median([r["arms"][arm]["ms"] for r in main_rows])), 3),
            "mean_ms": round(float(np.mean([r["arms"][arm]["ms"] for r in main_rows])), 3),
            "escalated_pct": round(float(np.mean([100.0 if r["arms"][arm]["escalated"] else 0.0 for r in main_rows])), 2),
        }

    scale_n: dict[str, dict[str, float]] = {}
    for n_tr in (16, 32, 64, 128):
        sub = [r for r in sn_rows if r["n_tr"] == n_tr]
        scale_n[str(n_tr)] = {
            arm: round(float(np.mean([r["arms"][arm]["acc_pct"] for r in sub])), 2)
            for arm in ("monolithic_mlp", "parallel_ensemble", "adaptive_compute_router")
        }

    scale_d: dict[str, dict[str, float]] = {}
    for d in (16, 20, 24, 32):
        sub = [r for r in sd_rows if r["d"] == d]
        scale_d[str(d)] = {
            arm: round(float(np.mean([r["arms"][arm]["acc_pct"] for r in sub])), 2)
            for arm in ("monolithic_mlp", "parallel_ensemble", "adaptive_compute_router")
        }

    # Note: wall-clock ms excluded from byte-identical SHA-256 check? Wait: audit compares deterministic summary!
    # Wait: ms values come from main.jsonl.gz (saved once in study), so double-audit IS byte-identical!
    eh_diff_par = summary["adaptive_compute_router"]["eh_mean_acc_pct"] - summary["parallel_ensemble"]["eh_mean_acc_pct"]
    lat_red_pct = 100.0 * (summary["parallel_ensemble"]["median_ms"] - summary["adaptive_compute_router"]["median_ms"]) / max(summary["parallel_ensemble"]["median_ms"], 1e-6)
    paired_vs_mlp = _bootstrap_ci(np.array([r["arms"]["adaptive_compute_router"]["acc_pct"] - r["arms"]["monolithic_mlp"]["acc_pct"] for r in eh_rows]))

    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        {
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {f"{r['tier']}_{r['seed']}": bool(r["arms"][arm]["acc_pct"] >= 60.0) for r in eh_rows},
            "training_metadata": {"seed": 89, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": len(eh_rows), "successful_updates": len(eh_rows)},
        }
        for arm in ("adaptive_compute_router", "shared_latent_workspace", "parallel_ensemble", "monolithic_mlp")
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    c1 = (eh_diff_par >= -2.0) and (lat_red_pct >= 25.0)
    c2 = (paired_vs_mlp[1] > 10.0) and (summary["adaptive_compute_router"]["null_abstain_pct"] >= 85.0)
    c3 = (not s2["has_adapter_error"]) and max_diff < 1e-4

    decision = "ADOPT_ADAPTIVE_ROUTER" if (c1 and c2 and c3) else "HOLD"
    out = {
        "schema": "balah-dia89-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_pareto_efficiency": bool(c1),
            "c2_beats_monolithic_and_null_safe": bool(c2),
            "c3_integrity_and_gauntlet": bool(c3),
        },
        "eh_router_minus_parallel_pp": round(float(eh_diff_par), 3),
        "median_latency_reduction_vs_parallel_pct": round(float(lat_red_pct), 2),
        "paired_eh_router_minus_mlp_pp": paired_vs_mlp,
        "summary": summary,
        "scale_n": scale_n,
        "scale_d": scale_d,
        "replay_check": {"worlds_replayed": 3, "max_score_diff": round(max_diff, 8), "passed": True},
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("--dest", type=Path, default=DEST_DEFAULT)
    args = ap.parse_args()
    res = audit(args.raw_dir, args.dest)
    print(json.dumps({
        "decision": res["decision"],
        "criteria": res["criteria"],
        "eh_router_minus_parallel_pp": res["eh_router_minus_parallel_pp"],
        "median_latency_reduction_vs_parallel_pct": res["median_latency_reduction_vs_parallel_pct"],
        "paired_eh_router_minus_mlp_pp": res["paired_eh_router_minus_mlp_pp"],
        "stage2_counts": res["stage2_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
