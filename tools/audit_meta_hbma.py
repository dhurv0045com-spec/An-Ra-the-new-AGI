"""Cold audit, replay verification, paired bootstraps & curated DIA75.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.meta_hbma import meta_hierarchical_bma
from tools.study_hbma import build_world
from tools.study_hbma_v2 import ALL_74B, build_zero_corr_world
from tools.study_meta_hbma import DRIFT_FAMILIES

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA75.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 75075) -> list[float]:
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
        "acc": round(100.0 * sum(d["correct"] / d["n_q"] for d in items) / n, 4),
        "perfect": round(100.0 * sum(d["exact"] for d in items) / n, 4),
        "brier": round(sum(d["squared"] / d["n_q"] for d in items) / n, 5),
        "mean_w_null": round(sum(d["w_null"] for d in items) / n, 4),
        "abstain_pct": round(100.0 * sum(int(d["abstain"]) for d in items) / n, 2),
        "eps_hat": round(sum(d["eps_hat"] for d in items) / n, 5),
    }
    ex = [d["explore_steps"] for d in items if "explore_steps" in d]
    if ex:
        out["mean_explore_steps"] = round(sum(ex) / len(ex), 2)
    ei = [d["eig_steps"] for d in items if "eig_steps" in d]
    if ei:
        out["mean_eig_steps"] = round(sum(ei) / len(ei), 2)
    sw = [int(d["switched"]) for d in items if "switched" in d]
    if sw:
        out["flag_rate_pct"] = round(100.0 * sum(sw) / len(sw), 2)
    return out


def _cold_replay(r_a: list[dict[str, Any]], r_b: list[dict[str, Any]]) -> dict[str, Any]:
    max_diff = 0.0
    for r in (r_a[0], r_a[12], r_a[36]):
        x, y, q64, t64, _ = build_zero_corr_world(int(r["sid"]), r["kind"], 0.15, 96)
        res = meta_hierarchical_bma(x, y, q64, use_retrieval=True)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == t64).sum())
        sq = float(((res["p"] - t64) ** 2).sum())
        rec = r["arms"]["passive96_meta"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(res["w_null"] - rec["w_null"]))
    for r in (r_b[0], r_b[32], r_b[72]):
        x, y, q64, t64, _ = build_world(int(r["sid"]), r["kind"], 0.15, 96)
        res = meta_hierarchical_bma(x, y, q64, use_retrieval=True)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == t64).sum())
        sq = float(((res["p"] - t64) ** 2).sum())
        rec = r["arms"]["passive96_meta"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(res["w_null"] - rec["w_null"]))
    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": 6, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    r_a = _read_gz(raw_dir / "dia75a" / "rows.jsonl.gz")
    r_b = _read_gz(raw_dir / "dia75b" / "rows.jsonl.gz")
    r_c = _read_gz(raw_dir / "dia75c" / "rows.jsonl.gz")

    replay = _cold_replay(r_a, r_b)
    arms_ab = ("passive96_meta", "active96_ungated_v2", "active96_meta", "shuffled96_meta")

    a_sum = {
        "pooled": {a: _agg([r["arms"][a] for r in r_a]) for a in arms_ab},
        "by_family": {
            fk: {a: _agg([r["arms"][a] for r in r_a if r["kind"] == fk]) for a in arms_ab}
            for fk in ("parity6", "xor_gates6")
        },
        "paired": {
            "meta_minus_ungated_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_meta"]["correct"] - r["arms"]["active96_ungated_v2"]["correct"]) / 64.0 for r in r_a])
            ),
            "meta_minus_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_meta"]["correct"] - r["arms"]["passive96_meta"]["correct"]) / 64.0 for r in r_a])
            ),
            "ungated_minus_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_ungated_v2"]["correct"] - r["arms"]["passive96_meta"]["correct"]) / 64.0 for r in r_a])
            ),
        },
    }

    hi_b = [r for r in r_b if r["is_higher"]]
    gd_b = [r for r in r_b if not r["is_higher"]]
    b_sum = {
        "all": {a: _agg([r["arms"][a] for r in r_b]) for a in arms_ab},
        "higher_order": {a: _agg([r["arms"][a] for r in hi_b]) for a in arms_ab},
        "guards": {a: _agg([r["arms"][a] for r in gd_b]) for a in arms_ab},
        "by_family": {
            fk: {a: _agg([r["arms"][a] for r in r_b if r["kind"] == fk]) for a in arms_ab[:3]}
            for fk in ALL_74B
        },
        "paired": {
            "all_meta_minus_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_meta"]["correct"] - r["arms"]["passive96_meta"]["correct"]) / 64.0 for r in r_b])
            ),
            "all_meta_minus_ungated_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_meta"]["correct"] - r["arms"]["active96_ungated_v2"]["correct"]) / 64.0 for r in r_b])
            ),
            "higher_meta_minus_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_meta"]["correct"] - r["arms"]["passive96_meta"]["correct"]) / 64.0 for r in hi_b])
            ),
        },
    }

    c_arms = ("full_passive", "recent48_passive", "meta_cp_passive", "meta_cp_active")
    c_st = [r for r in r_c if r["condition"] == "stable"]
    c_sw = [r for r in r_c if r["condition"] == "switched"]
    c_sum = {
        "stable": {a: _agg([r["arms"][a] for r in c_st]) for a in c_arms},
        "switched": {a: _agg([r["arms"][a] for r in c_sw]) for a in c_arms},
        "by_family_switched": {
            fk: {a: _agg([r["arms"][a] for r in c_sw if r["kind_b"] == fk]) for a in c_arms}
            for fk in DRIFT_FAMILIES
        },
        "paired": {
            "switched_cp_active_minus_full_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["meta_cp_active"]["correct"] - r["arms"]["full_passive"]["correct"]) / 64.0 for r in c_sw])
            ),
            "switched_cp_active_minus_cp_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["meta_cp_active"]["correct"] - r["arms"]["meta_cp_passive"]["correct"]) / 64.0 for r in c_sw])
            ),
            "switched_cp_passive_minus_full_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["meta_cp_passive"]["correct"] - r["arms"]["full_passive"]["correct"]) / 64.0 for r in c_sw])
            ),
            "stable_cp_active_minus_full_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["meta_cp_active"]["correct"] - r["arms"]["full_passive"]["correct"]) / 64.0 for r in c_st])
            ),
        },
    }

    # Shuffled calibration pooling DIA-75A + DIA-75B
    shuf_all = [r["arms"]["shuffled96_meta"] for r in r_a] + [r["arms"]["shuffled96_meta"] for r in r_b]
    shuf_agg = _agg(shuf_all)

    # GAUNTLET Stage 2 on DIA-75B
    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for arm in ("active96_meta", "passive96_meta", "active96_ungated_v2"):
        reports.append({
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {str(r["sid"]): bool(r["arms"][arm]["exact"]) for r in r_b},
            "training_metadata": {
                "seed": 75,
                "n_seeds": 1,
                "effective_batch_size": 1,
                "attempted_updates": 96,
                "successful_updates": 96,
            },
        })
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    # Pre-registered 4-criterion rule
    c1_pass = (
        a_sum["paired"]["meta_minus_ungated_pp"][1] > 0.0
        and a_sum["paired"]["meta_minus_passive_pp"][0] >= -3.0
    )
    c2_pass = (
        b_sum["paired"]["all_meta_minus_passive_pp"][1] > 0.0
        and b_sum["paired"]["all_meta_minus_ungated_pp"][1] >= -2.0
    )
    c3_pass = (
        c_sum["paired"]["switched_cp_active_minus_full_pp"][1] > 0.0
        and c_sum["paired"]["switched_cp_active_minus_cp_passive_pp"][1] > 0.0
        and c_sum["paired"]["stable_cp_active_minus_full_pp"][1] >= -2.5
    )
    c4_pass = (
        45.0 <= shuf_agg["acc"] <= 55.0
        and shuf_agg["brier"] < 0.270
        and shuf_agg["abstain_pct"] >= 70.0
        and b_sum["all"]["active96_meta"]["abstain_pct"] <= 15.0
        and replay["passed"]
        and (not s2["has_adapter_error"])
    )
    decision = "ADOPT_META_HIERARCHICAL_RESEARCH_DEFAULT" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia75-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_zero_corr_meta_gating": bool(c1_pass),
            "c2_core_confirmation": bool(c2_pass),
            "c3_drift_recovery": bool(c3_pass),
            "c4_calibration_and_integrity": bool(c4_pass),
        },
        "shuffled_calibration_pooled": shuf_agg,
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "dia75a": a_sum,
        "dia75b": b_sum,
        "dia75c": c_sum,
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
        "shuffled_calibration_pooled": out["shuffled_calibration_pooled"],
        "replay_check": out["replay_check"],
        "stage2_counts": out["stage2_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
