"""Cold audit, replay verification, paired bootstraps & curated DIA74.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.hbma_v2 import hierarchical_bma_v2
from tools.study_hbma import build_world
from tools.study_hbma_v2 import ALL_74B, build_zero_corr_world

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA74.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 74074) -> list[float]:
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
    acc = 100.0 * sum(d["correct"] / d["n_q"] for d in items) / n
    perf = 100.0 * sum(d["exact"] for d in items) / n
    brier = sum(d["squared"] / d["n_q"] for d in items) / n
    out: dict[str, Any] = {"acc": round(acc, 4), "perfect": round(perf, 4), "brier": round(brier, 5)}
    eh = [d["eps_hat"] for d in items if "eps_hat" in d]
    if eh:
        out["eps_hat"] = round(sum(eh) / len(eh), 5)
    ms = [d["ms"] for d in items if "ms" in d]
    if ms:
        out["median_ms"] = round(float(np.median(ms)), 3)
    tws = [d["tier_weights"] for d in items if "tier_weights" in d]
    if tws:
        keys = sorted(tws[0].keys())
        out["mean_tier_weights"] = {k: round(float(np.mean([tw[k] for tw in tws])), 4) for k in keys}
    return out


def _cold_replay(rows_zc: list[dict[str, Any]], rows_74b: list[dict[str, Any]]) -> dict[str, Any]:
    max_diff = 0.0
    checked = 0
    for r in (rows_zc[0], rows_zc[12], rows_zc[36]):
        x, y, q64, t64, _ = build_zero_corr_world(int(r["sid"]), r["kind"], float(r["noise"]), 96)
        res = hierarchical_bma_v2(x, y, q64, use_retrieval=True)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == t64).sum())
        sq = float(((res["p"] - t64) ** 2).sum())
        rec = r["arms"]["hier_v2_retrieved"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]))
        checked += 1
    for r in (rows_74b[0], rows_74b[50], rows_74b[120]):
        x, y, q64, t64, _ = build_world(int(r["sid"]), r["kind"], 0.15, 96)
        res = hierarchical_bma_v2(x, y, q64, use_retrieval=True)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == t64).sum())
        sq = float(((res["p"] - t64) ** 2).sum())
        rec = r["arms"]["passive96_hier_v2"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]))
        checked += 1
    assert max_diff < 1e-6, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": checked, "max_score_diff": round(max_diff, 10), "passed": True}


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    r_spd = _read_gz(raw_dir / "dia74a" / "speed.jsonl.gz")
    r_zc = _read_gz(raw_dir / "dia74a" / "zero_corr.jsonl.gz")
    r_74b = _read_gz(raw_dir / "dia74b" / "rows.jsonl.gz")
    r_74c = _read_gz(raw_dir / "dia74c" / "rows.jsonl.gz")

    replay = _cold_replay(r_zc, r_74b)

    # DIA-74A speedup/parity summary
    max_t2_diff = float(max(max(r["t2_p_diff"], r["t2_q_diff"], r["t2_ll_diff"]) for r in r_spd))
    spd_sum = {
        "n_worlds": len(r_spd),
        "median_ms_v1": round(float(np.median([r["ms_v1"] for r in r_spd])), 3),
        "median_ms_v2_noret": round(float(np.median([r["ms_v2_noret"] for r in r_spd])), 3),
        "median_ms_v2_ret": round(float(np.median([r["ms_v2_ret"] for r in r_spd])), 3),
        "median_speedup_noret": round(float(np.median([r["speedup_noret"] for r in r_spd])), 3),
        "median_speedup_ret": round(float(np.median([r["speedup_ret"] for r in r_spd])), 3),
        "max_t2_diff": max_t2_diff,
    }

    # DIA-74A zero-correlation summary
    zc_arms = ("flat_bma", "hier_v1_corr", "hier_v2_retrieved", "active96_hier_v2", "shuffled_v2")
    zc_sum: dict[str, Any] = {}
    zc_paired: dict[str, Any] = {}
    for nkey, nval in (("0%", 0.0), ("15%", 0.15)):
        sub = [r for r in r_zc if r["noise"] == nval]
        zc_sum[nkey] = {
            "pooled": {a: _agg([r["arms"][a] for r in sub]) for a in zc_arms},
            "by_family": {
                fk: {a: _agg([r["arms"][a] for r in sub if r["kind"] == fk]) for a in zc_arms}
                for fk in ("parity6", "xor_gates6")
            },
        }
        zc_paired[nkey] = {
            "hier_v2_minus_hier_v1_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["hier_v2_retrieved"]["correct"] - r["arms"]["hier_v1_corr"]["correct"]) / 64.0 for r in sub])
            ),
            "active_v2_minus_hier_v1_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_hier_v2"]["correct"] - r["arms"]["hier_v1_corr"]["correct"]) / 64.0 for r in sub])
            ),
        }

    # DIA-74B summary (144 noisy 15% worlds)
    b_arms = ("passive96_flat", "passive96_hier_v2", "active96_flat_eig", "active96_hier_v2", "shuffled_hier_v2")
    hi_b = [r for r in r_74b if r["is_higher"]]
    gd_b = [r for r in r_74b if not r["is_higher"]]
    b_sum = {
        "all": {a: _agg([r["arms"][a] for r in r_74b]) for a in b_arms},
        "higher_order": {a: _agg([r["arms"][a] for r in hi_b]) for a in b_arms},
        "guards": {a: _agg([r["arms"][a] for r in gd_b]) for a in b_arms},
    }
    b_paired = {
        "all_active_v2_minus_passive_v2_pp": _bootstrap_ci(
            np.array([100.0 * (r["arms"]["active96_hier_v2"]["correct"] - r["arms"]["passive96_hier_v2"]["correct"]) / 64.0 for r in r_74b])
        ),
        "higher_active_v2_minus_passive_v2_pp": _bootstrap_ci(
            np.array([100.0 * (r["arms"]["active96_hier_v2"]["correct"] - r["arms"]["passive96_hier_v2"]["correct"]) / 64.0 for r in hi_b])
        ),
        "guards_active_v2_minus_passive_v2_pp": _bootstrap_ci(
            np.array([100.0 * (r["arms"]["active96_hier_v2"]["correct"] - r["arms"]["passive96_hier_v2"]["correct"]) / 64.0 for r in gd_b])
        ),
        "all_active_v2_minus_active_flat_pp": _bootstrap_ci(
            np.array([100.0 * (r["arms"]["active96_hier_v2"]["correct"] - r["arms"]["active96_flat_eig"]["correct"]) / 64.0 for r in r_74b])
        ),
        "higher_active_v2_minus_active_flat_pp": _bootstrap_ci(
            np.array([100.0 * (r["arms"]["active96_hier_v2"]["correct"] - r["arms"]["active96_flat_eig"]["correct"]) / 64.0 for r in hi_b])
        ),
        "all_active_flat_minus_passive_flat_pp": _bootstrap_ci(
            np.array([100.0 * (r["arms"]["active96_flat_eig"]["correct"] - r["arms"]["passive96_flat"]["correct"]) / 64.0 for r in r_74b])
        ),
    }
    b_by_fam = {
        fam: {
            a: _agg([r["arms"][a] for r in r_74b if r["kind"] == fam])
            for a in ("passive96_flat", "passive96_hier_v2", "active96_flat_eig", "active96_hier_v2")
        }
        for fam in ALL_74B
    }

    # DIA-74C echo summary (48 higher-order 15% echo worlds)
    c_sum = {
        "all": {a: _agg([r["arms"][a] for r in r_74c]) for a in ("passive96_hier_v2", "active96_hier_v2")},
        "by_family": {
            fam: {
                a: _agg([r["arms"][a] for r in r_74c if r["kind"] == fam])
                for a in ("passive96_hier_v2", "active96_hier_v2")
            }
            for fam in ("cascade", "major_pairs")
        },
        "paired_active_minus_passive_pp": _bootstrap_ci(
            np.array([100.0 * (r["arms"]["active96_hier_v2"]["correct"] - r["arms"]["passive96_hier_v2"]["correct"]) / 64.0 for r in r_74c])
        ),
    }

    # Negative controls
    shuf_zc = round(100.0 * float(np.mean([r["arms"]["shuffled_v2"]["correct"] / 64.0 for r in r_zc])), 4)
    shuf_b = b_sum["all"]["shuffled_hier_v2"]["acc"]
    assert 45.0 <= shuf_zc <= 55.0, f"DIA-74A negative control out of band: {shuf_zc}"
    assert 45.0 <= shuf_b <= 55.0, f"DIA-74B negative control out of band: {shuf_b}"

    # GAUNTLET Stage 2 on DIA-74B
    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for arm in ("active96_hier_v2", "passive96_hier_v2", "active96_flat_eig"):
        reports.append({
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {str(r["sid"]): bool(r["arms"][arm]["exact"]) for r in r_74b},
            "training_metadata": {
                "seed": 74,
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
        max_t2_diff < 1e-12
        and spd_sum["median_speedup_ret"] >= 1.5
        and zc_paired["0%"]["hier_v2_minus_hier_v1_pp"][1] > 0.0
        and zc_paired["15%"]["hier_v2_minus_hier_v1_pp"][1] > 0.0
    )
    c2_pass = (
        b_paired["all_active_v2_minus_passive_v2_pp"][1] > 0.0
        and b_paired["higher_active_v2_minus_passive_v2_pp"][1] > 0.0
        and b_paired["all_active_v2_minus_active_flat_pp"][1] > 0.0
    )
    c3_pass = c_sum["paired_active_minus_passive_pp"][1] > 0.0
    c4_pass = (
        (45.0 <= shuf_zc <= 55.0)
        and (45.0 <= shuf_b <= 55.0)
        and replay["passed"]
        and (not s2["has_adapter_error"])
    )
    decision = "ADOPT_HIERARCHICAL_V2_RESEARCH_DEFAULT" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia74-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_speed_parity_zero_corr": bool(c1_pass),
            "c2_high_power_active_15pct": bool(c2_pass),
            "c3_echo_confirmation": bool(c3_pass),
            "c4_controls_and_integrity": bool(c4_pass),
        },
        "replay_check": replay,
        "negative_controls": {"dia74a_shuffled_v2_acc": shuf_zc, "dia74b_shuffled_hier_v2_acc": shuf_b},
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "dia74a": {"speed": spd_sum, "zero_corr": zc_sum, "zero_corr_paired": zc_paired},
        "dia74b": {"summary": b_sum, "paired": b_paired, "by_family": b_by_fam},
        "dia74c": c_sum,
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
        "speed": out["dia74a"]["speed"],
        "replay_check": out["replay_check"],
        "negative_controls": out["negative_controls"],
        "stage2_counts": out["stage2_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
