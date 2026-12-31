"""Cold audit, 9-world replay, paired bootstraps, GAUNTLET Stage 2 & DIA81.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from anra_v5.palantiri import GauntletBridge
from experiments.nova.active_falsifier import (
    POLICIES,
    build_ambiguous_rival_world,
    build_d16_world,
    eval_d16_result,
    group_posterior_weight,
    run_policy_episode,
)
from experiments.nova.neuro_bma import load_scout

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA81.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 81081) -> list[float]:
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
        "n_worlds": len(items),
        "acc": round(100.0 * sum(d["correct"] / d["n_q"] for d in items) / n, 4),
        "perfect": round(100.0 * sum(d["exact"] for d in items) / n, 4),
        "brier": round(sum(d["squared"] / d["n_q"] for d in items) / n, 5),
    }
    for k in ("queries_used", "spent_cost", "repeats", "falsified_step"):
        if k in items[0]:
            out[f"mean_{k}"] = round(sum(float(d[k]) for d in items) / n, 2)
    for k in ("switch_detected", "falsified", "abstain_at_50"):
        if k in items[0]:
            out[f"{k}_pct"] = round(100.0 * sum(int(d[k]) for d in items) / n, 2)
    return out


def _cold_replay(raw_dir: Path, nova78_dir: Path) -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _ = load_scout(nova78_dir / "models" / "scout_g1.pt", device=device)
    amb = _read_gz(raw_dir / "envs" / "ambiguous_rival_d16.jsonl.gz")
    uc = _read_gz(raw_dir / "envs" / "unequal_cost_d16.jsonl.gz")
    dl = _read_gz(raw_dir / "envs" / "noisy_delayed_d16.jsonl.gz")
    max_diff = 0.0

    for r in (amb[0], amb[16], amb[32]):
        sid = int(r["sid"])
        xi, yi, q, t, co, _tg, dg = build_ambiguous_rival_world(sid, flip_rate=0.05, n_init=24, n_test=64)
        lr = np.random.default_rng(sid * 37 + 9)
        ep = run_policy_episode(
            "active_falsifier", xi, yi,
            lambda row, _lr=lr, _c=co: int(_c(row) ^ int(_lr.random() < 0.05)),
            budget_cost=24.0, max_queries=24, seed=sid + 19, exclude_rows=q,
            decoy_probe_fn=lambda eng, _dg=dg: group_posterior_weight(eng, _dg),
            switch_cusum_thresh=999.0,
        )
        got = eval_d16_result(ep, q, t)
        rec = r["arms"]["active_falsifier"]
        max_diff = max(max_diff, abs(got["correct"] - rec["correct"]), abs(got["squared"] - rec["squared"]))

    def cost_fn(row: np.ndarray) -> float:
        return 1.0 + 0.25 * float(row[:8].sum())

    for r in (uc[0], uc[16], uc[32]):
        sid = int(r["sid"])
        xi, yi, q, t, co, _ = build_d16_world(sid, r["kind"], 0.15, 24, 64)
        lr = np.random.default_rng(sid * 37 + 3)
        ep = run_policy_episode(
            "active_falsifier", xi, yi,
            lambda row, _lr=lr, _c=co: int(_c(row) ^ int(_lr.random() < 0.15)),
            budget_cost=48.0, max_queries=64, cost_fn=cost_fn, seed=sid + 11, exclude_rows=q,
            switch_cusum_thresh=999.0,
        )
        got = eval_d16_result(ep, q, t)
        rec = r["arms"]["active_falsifier"]
        max_diff = max(max_diff, abs(got["correct"] - rec["correct"]), abs(got["squared"] - rec["squared"]))

    for r in (dl[0], dl[16], dl[32]):
        sid = int(r["sid"])
        xi, yi, q, t, co, _ = build_d16_world(sid, r["kind"], 0.20, 24, 64)
        lr = np.random.default_rng(sid * 37 + 5)
        ep = run_policy_episode(
            "standard_eig", xi, yi,
            lambda row, _lr=lr, _c=co: int(_c(row) ^ int(_lr.random() < 0.20)),
            budget_cost=32.0, max_queries=32, batch_size=8, seed=sid + 13, exclude_rows=q,
            switch_cusum_thresh=999.0,
        )
        got = eval_d16_result(ep, q, t)
        rec = r["arms"]["standard_eig"]
        max_diff = max(max_diff, abs(got["correct"] - rec["correct"]), abs(got["squared"] - rec["squared"]))

    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": 9, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, nova78_dir: Path, dest: Path) -> dict[str, Any]:
    replay = _cold_replay(raw_dir, nova78_dir)
    envs_dir = raw_dir / "envs"
    uc = _read_gz(envs_dir / "unequal_cost_d16.jsonl.gz")
    dl = _read_gz(envs_dir / "noisy_delayed_d16.jsonl.gz")
    ec = _read_gz(envs_dir / "echo_trap_d16.jsonl.gz")
    amb = _read_gz(envs_dir / "ambiguous_rival_d16.jsonl.gz")
    sw_all = _read_gz(envs_dir / "switching_mechanism_d16.jsonl.gz")
    sw_pos = [r for r in sw_all if r["switched"]]
    sw_stb = [r for r in sw_all if not r["switched"]]
    w64_all = _read_gz(envs_dir / "wide_decoupled_d64.jsonl.gz")
    w64_str = [r for r in w64_all if not r["is_null"]]
    w64_nul = [r for r in w64_all if r["is_null"]]

    def _sum_env(rows: list[dict[str, Any]], pols: tuple[str, ...] = POLICIES) -> dict[str, Any]:
        return {p: _agg([r["arms"][p] for r in rows]) for p in pols}

    def _pdiff(rows: list[dict[str, Any]], a: str, b: str) -> list[float]:
        return _bootstrap_ci(np.array([100.0 * (r["arms"][a]["correct"] - r["arms"][b]["correct"]) / r["arms"][a]["n_q"] for r in rows]))

    uc_sum = _sum_env(uc)
    dl_sum = _sum_env(dl)
    ec_sum = _sum_env(ec)
    amb_sum = _sum_env(amb)
    sw_sum = _sum_env(sw_pos)
    sw_stb_sum = _sum_env(sw_stb, ("standard_eig", "active_falsifier"))
    w64_sum = {
        "structured": {
            k: _agg([r[k] for r in w64_str]) for k in ("dia78_active", "active_falsifier")
        },
        "bernoulli_fair": {
            k: _agg([r[k] for r in w64_nul]) for k in ("dia78_active", "active_falsifier")
        },
    }

    paired = {
        "amb_af_minus_rand_pp": _pdiff(amb, "active_falsifier", "random_policy"),
        "amb_af_minus_eig_pp": _pdiff(amb, "active_falsifier", "standard_eig"),
        "uc_af_minus_eig_pp": _pdiff(uc, "active_falsifier", "standard_eig"),
        "uc_af_minus_cneig_pp": _pdiff(uc, "active_falsifier", "cost_norm_eig"),
        "dl_af_minus_rand_pp": _pdiff(dl, "active_falsifier", "random_policy"),
        "ec_af_minus_rand_pp": _pdiff(ec, "active_falsifier", "random_policy"),
        "sw_af_minus_eig_pp": _pdiff(sw_pos, "active_falsifier", "standard_eig"),
        "w64_af_minus_d78_pp": _bootstrap_ci(np.array([100.0 * (r["active_falsifier"]["correct"] - r["dia78_active"]["correct"]) / 64.0 for r in w64_str])),
    }

    # Falsification speed reduction %
    rand_fs = float(amb_sum["random_policy"]["mean_falsified_step"])
    af_fs = float(amb_sum["active_falsifier"]["mean_falsified_step"])
    fs_red_pct = 100.0 * (rand_fs - af_fs) / max(rand_fs, 1e-6)

    # GAUNTLET Stage 2 on unequal_cost_d16
    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        {
            "model_id": pol,
            "device": "cpu",
            "case_outcomes": {str(r["sid"]): bool(r["arms"][pol]["exact"]) for r in uc},
            "training_metadata": {"seed": 81, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": 48, "successful_updates": 48},
        }
        for pol in ("active_falsifier", "cost_norm_eig", "standard_eig", "random_policy")
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    c1_pass = (
        paired["amb_af_minus_rand_pp"][1] > 10.0
        and fs_red_pct >= 25.0
        and paired["uc_af_minus_eig_pp"][1] > 3.0
    )
    c2_pass = (
        paired["sw_af_minus_eig_pp"][1] > 8.0
        and sw_stb_sum["active_falsifier"]["switch_detected_pct"] <= 15.0
        and paired["dl_af_minus_rand_pp"][1] > 3.0
    )
    c3_pass = (
        paired["w64_af_minus_d78_pp"][1] >= -1.5
        and w64_sum["bernoulli_fair"]["active_falsifier"]["abstain_at_50_pct"] >= 90.0
    )
    c4_pass = replay["passed"] and (not s2["has_adapter_error"])
    decision = "ADOPT_ACTIVE_FALSIFICATION" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia81-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_falsification_and_cost": bool(c1_pass),
            "c2_switch_and_delayed": bool(c2_pass),
            "c3_d64_decoupled_recovery": bool(c3_pass),
            "c4_integrity_and_gauntlet": bool(c4_pass),
        },
        "amb_falsification_speed_reduction_pct": round(fs_red_pct, 2),
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "envs": {
            "unequal_cost_d16": uc_sum,
            "noisy_delayed_d16": dl_sum,
            "echo_trap_d16": ec_sum,
            "ambiguous_rival_d16": amb_sum,
            "switching_mechanism_d16": {"switched": sw_sum, "stable": sw_stb_sum},
            "wide_decoupled_d64": w64_sum,
        },
        "paired": paired,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("--nova78-dir", type=Path, default=Path(r"C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\Nova78-20261231"))
    ap.add_argument("--dest", type=Path, default=DEST_DEFAULT)
    args = ap.parse_args()
    out = audit(args.raw_dir, args.nova78_dir, args.dest)
    print(json.dumps({
        "decision": out["decision"],
        "criteria": out["criteria"],
        "amb_speed_red_pct": out["amb_falsification_speed_reduction_pct"],
        "replay_check": out["replay_check"],
        "stage2_counts": out["stage2_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
