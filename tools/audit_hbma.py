"""Cold audit, replay verification, paired bootstraps & curated DIA73.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.hbma import IncrementalBMA, hierarchical_bma
from tools.study_hbma import ALL_FAMILIES, GUARD_FAMILIES, build_world

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA73.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 73073) -> list[float]:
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


def _cold_replay_73b(rows_73b: list[dict[str, Any]]) -> dict[str, Any]:
    # Pick 6 diverse worlds spanning flat & higher-order, clean & noisy
    picks = [rows_73b[i] for i in (0, 24, 52, 76, 100, 148)]
    max_diff = 0.0
    for r in picks:
        x_obs, y_obs, q64, t64, _ = build_world(int(r["sid"]), r["kind"], float(r["noise"]), int(r["n_obs"]))
        res_h = hierarchical_bma(x_obs, y_obs, q64, tiers=("flat", "gated", "comp"))
        pred_bin = (res_h["p"] >= 0.5).astype(np.intp)
        corr = int((pred_bin == t64).sum())
        sq = float(((res_h["p"] - t64) ** 2).sum())
        rec = r["arms"]["hier_bma"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]))
        # Also verify IncrementalBMA matches flat_bma score exactly
        eng = IncrementalBMA(x_obs, y_obs)
        pf = eng.predict(q64, use_backoff=False)
        sq_f = float(((pf - t64) ** 2).sum())
        max_diff = max(max_diff, abs(sq_f - r["arms"]["flat_bma"]["squared"]))
    assert max_diff < 1e-6, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": len(picks), "max_score_diff": round(max_diff, 10), "passed": True}


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    r73a = _read_gz(raw_dir / "dia73a" / "rows.jsonl.gz")
    r73b = _read_gz(raw_dir / "dia73b" / "rows.jsonl.gz")
    r73c = _read_gz(raw_dir / "dia73c" / "main.jsonl.gz")
    r73e = _read_gz(raw_dir / "dia73c" / "echo.jsonl.gz")

    replay = _cold_replay_73b(r73b)

    # DIA-73A summary
    median_ref_ms = round(float(np.median([r["ms_ref"] for r in r73a])), 3)
    median_fast_ms = round(float(np.median([r["ms_fast"] for r in r73a])), 3)
    median_speedup = round(float(np.median([r["speedup"] for r in r73a])), 3)
    max_eig_diff = float(max(r["max_eig_diff"] for r in r73a))
    max_pred_diff = float(max(r["max_pred_diff"] for r in r73a))
    same_rows_pct = round(100.0 * float(np.mean([r["same_rows"] for r in r73a])), 2)
    a_sum = {
        "n_worlds": len(r73a),
        "median_ms_ref": median_ref_ms,
        "median_ms_fast": median_fast_ms,
        "median_speedup": median_speedup,
        "max_eig_diff": max_eig_diff,
        "max_pred_diff": max_pred_diff,
        "same_rows_pct": same_rows_pct,
    }

    # DIA-73B summary
    b_arms = ("flat_bma", "gated_bma", "comp_bma", "hier_bma", "shuffled_hier")
    b_sum: dict[str, Any] = {}
    for n_obs in (48, 96):
        b_sum[f"N{n_obs}"] = {}
        for nkey, nval in (("all", None), ("0%", 0.0), ("15%", 0.15)):
            sub = [r for r in r73b if r["n_obs"] == n_obs and (nval is None or r["noise"] == nval)]
            hi_sub = [r for r in sub if r["is_higher"]]
            gd_sub = [r for r in sub if not r["is_higher"]]
            b_sum[f"N{n_obs}"][nkey] = {
                "all": {a: _agg([r["arms"][a] for r in sub]) for a in b_arms},
                "higher_order": {a: _agg([r["arms"][a] for r in hi_sub]) for a in b_arms},
                "guards": {a: _agg([r["arms"][a] for r in gd_sub]) for a in b_arms},
            }

    b_paired_96: dict[str, Any] = {}
    for nkey, nval in (("0%", 0.0), ("15%", 0.15), ("all", None)):
        sub = [r for r in r73b if r["n_obs"] == 96 and (nval is None or r["noise"] == nval)]
        hi_sub = [r for r in sub if r["is_higher"]]
        gd_sub = [r for r in sub if not r["is_higher"]]
        b_paired_96[nkey] = {
            "all_hier_minus_flat_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["hier_bma"]["correct"] - r["arms"]["flat_bma"]["correct"]) / 64.0 for r in sub])
            ),
            "higher_hier_minus_flat_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["hier_bma"]["correct"] - r["arms"]["flat_bma"]["correct"]) / 64.0 for r in hi_sub])
            ),
            "higher_gated_minus_flat_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["gated_bma"]["correct"] - r["arms"]["flat_bma"]["correct"]) / 64.0 for r in hi_sub])
            ),
            "higher_comp_minus_flat_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["comp_bma"]["correct"] - r["arms"]["flat_bma"]["correct"]) / 64.0 for r in hi_sub])
            ),
            "guards_hier_minus_flat_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["hier_bma"]["correct"] - r["arms"]["flat_bma"]["correct"]) / 64.0 for r in gd_sub])
            ),
        }

    b_by_fam_96: dict[str, Any] = {}
    worst_guard_drop = 0.0
    for fam in ALL_FAMILIES:
        b_by_fam_96[fam] = {}
        for nkey, nval in (("0%", 0.0), ("15%", 0.15)):
            sub = [r for r in r73b if r["n_obs"] == 96 and r["kind"] == fam and r["noise"] == nval]
            d_fam = float(np.mean([100.0 * (r["arms"]["hier_bma"]["correct"] - r["arms"]["flat_bma"]["correct"]) / 64.0 for r in sub]))
            if fam in GUARD_FAMILIES:
                worst_guard_drop = min(worst_guard_drop, d_fam)
            b_by_fam_96[fam][nkey] = {
                a: round(100.0 * float(np.mean([r["arms"][a]["correct"] / 64.0 for r in sub])), 2)
                for a in ("flat_bma", "gated_bma", "comp_bma", "hier_bma")
            }
            b_by_fam_96[fam][nkey]["hier_tier_weights"] = _agg([r["arms"]["hier_bma"] for r in sub])["mean_tier_weights"]

    # DIA-73C summary
    c_arms = (
        "init48_flat", "init48_hier", "passive96_flat", "passive96_hier",
        "active96_flat_eig", "active96_hier_eig", "shuffled_hier96",
    )
    c_sum: dict[str, Any] = {}
    for nkey, nval in (("all", None), ("0%", 0.0), ("15%", 0.15)):
        sub = [r for r in r73c if (nval is None or r["noise"] == nval)]
        hi_sub = [r for r in sub if r["is_higher"]]
        gd_sub = [r for r in sub if not r["is_higher"]]
        c_sum[nkey] = {
            "all": {a: _agg([r["arms"][a] for r in sub]) for a in c_arms},
            "higher_order": {a: _agg([r["arms"][a] for r in hi_sub]) for a in c_arms},
            "guards": {a: _agg([r["arms"][a] for r in gd_sub]) for a in c_arms},
        }

    c_paired: dict[str, Any] = {}
    for nkey, nval in (("0%", 0.0), ("15%", 0.15), ("all", None)):
        sub = [r for r in r73c if (nval is None or r["noise"] == nval)]
        hi_sub = [r for r in sub if r["is_higher"]]
        c_paired[nkey] = {
            "hier_active_minus_hier_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_hier_eig"]["correct"] - r["arms"]["passive96_hier"]["correct"]) / 64.0 for r in sub])
            ),
            "hier_active_minus_flat_active_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_hier_eig"]["correct"] - r["arms"]["active96_flat_eig"]["correct"]) / 64.0 for r in sub])
            ),
            "higher_hier_active_minus_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_hier_eig"]["correct"] - r["arms"]["passive96_hier"]["correct"]) / 64.0 for r in hi_sub])
            ),
            "higher_hier_active_minus_flat_active_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_hier_eig"]["correct"] - r["arms"]["active96_flat_eig"]["correct"]) / 64.0 for r in hi_sub])
            ),
            "flat_active_minus_flat_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_flat_eig"]["correct"] - r["arms"]["passive96_flat"]["correct"]) / 64.0 for r in sub])
            ),
        }

    c_by_fam: dict[str, Any] = {}
    for fam in ALL_FAMILIES:
        c_by_fam[fam] = {}
        for nkey, nval in (("0%", 0.0), ("15%", 0.15)):
            sub = [r for r in r73c if r["kind"] == fam and r["noise"] == nval]
            c_by_fam[fam][nkey] = {
                a: round(100.0 * float(np.mean([r["arms"][a]["correct"] / 64.0 for r in sub])), 2)
                for a in ("passive96_flat", "passive96_hier", "active96_flat_eig", "active96_hier_eig")
            }

    echo_sum = {
        "all": {
            a: _agg([r["arms"][a] for r in r73e])
            for a in ("passive96_hier", "active96_hier_eig")
        },
        "paired_active_minus_passive_pp": _bootstrap_ci(
            np.array([100.0 * (r["arms"]["active96_hier_eig"]["correct"] - r["arms"]["passive96_hier"]["correct"]) / 64.0 for r in r73e])
        ),
        "by_family": {
            fam: {
                a: round(100.0 * float(np.mean([r["arms"][a]["correct"] / 64.0 for r in r73e if r["kind"] == fam])), 2)
                for a in ("passive96_hier", "active96_hier_eig")
            }
            for fam in ("cascade", "major_pairs")
        },
    }

    # Negative controls check
    shuf_b = b_sum["N96"]["all"]["all"]["shuffled_hier"]["acc"]
    shuf_c = c_sum["all"]["all"]["shuffled_hier96"]["acc"]
    assert 45.0 <= shuf_b <= 55.0, f"DIA-73B negative control out of band: {shuf_b}"
    assert 45.0 <= shuf_c <= 55.0, f"DIA-73C negative control out of band: {shuf_c}"

    # GAUNTLET Stage 2 on DIA-73C
    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for arm in ("active96_hier_eig", "passive96_hier", "active96_flat_eig"):
        reports.append({
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {str(r["sid"]): bool(r["arms"][arm]["exact"]) for r in r73c},
            "training_metadata": {
                "seed": 73,
                "n_seeds": 1,
                "effective_batch_size": 1,
                "attempted_updates": 96,
                "successful_updates": 96,
            },
        })
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    # Pre-registered 4-criterion decision rule
    c1_pass = (max_eig_diff < 1e-10) and (median_speedup >= 3.0)
    c2_pass = (
        b_paired_96["0%"]["higher_hier_minus_flat_pp"][1] > 0.0
        and b_paired_96["15%"]["higher_hier_minus_flat_pp"][1] > 0.0
        and worst_guard_drop >= -1.5
    )
    c3_pass = (
        c_paired["15%"]["hier_active_minus_hier_passive_pp"][1] > 0.0
        and c_paired["all"]["hier_active_minus_hier_passive_pp"][1] > 0.0
        and c_paired["all"]["hier_active_minus_flat_active_pp"][1] > 0.0
    )
    c4_pass = (
        (45.0 <= shuf_b <= 55.0)
        and (45.0 <= shuf_c <= 55.0)
        and replay["passed"]
        and (not s2["has_adapter_error"])
    )
    decision = "ADOPT_HIERARCHICAL_RESEARCH_DEFAULT" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia73-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_speed_and_parity": bool(c1_pass),
            "c2_passive_higher_no_guard_drop": bool(c2_pass),
            "c3_active_hier_gains": bool(c3_pass),
            "c4_controls_and_integrity": bool(c4_pass),
            "worst_guard_drop_n96_pp": round(worst_guard_drop, 3),
        },
        "replay_check": replay,
        "negative_controls": {"dia73b_shuffled_hier_acc": shuf_b, "dia73c_shuffled_hier96_acc": shuf_c},
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "dia73a": a_sum,
        "dia73b": {"summary": b_sum, "paired_n96": b_paired_96, "by_family_n96": b_by_fam_96},
        "dia73c": {"summary": c_sum, "paired": c_paired, "by_family": c_by_fam, "echo": echo_sum},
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
        "dia73a": out["dia73a"],
        "replay_check": out["replay_check"],
        "negative_controls": out["negative_controls"],
        "stage2_counts": out["stage2_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
