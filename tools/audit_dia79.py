"""Cold audit, 9-world replay, paired bootstraps, GAUNTLET Stage 2 & DIA79.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from anra_v5.palantiri import GauntletBridge
from experiments.nova.calibrated_wide import (
    CONTROL_TYPES,
    baseline_dia78_predict,
    build_control_world,
    compute_ece,
    crossfit_verify_predict,
    width_prior_predict,
)
from experiments.nova.neuro_bma import WIDE_FAMILIES, build_wide_world, load_scout

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA79.json"
METHODS = (
    "baseline_dia78",
    "width_prior_bma",
    "split_verify_bma",
    "crossfit_bma",
    "hybrid_width_crossfit",
    "empirical_null_cal",
    "sequential_evalue_bma",
    "learned_null_bma",
)


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 79079) -> list[float]:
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


def _agg_method(
    items: list[dict[str, Any]],
    preds_all: list[list[float]] | None = None,
    trues_all: list[list[int]] | None = None,
) -> dict[str, Any]:
    n = max(1, len(items))
    out: dict[str, Any] = {
        "n_worlds": len(items),
        "acc": round(100.0 * sum(d["correct"] / d["n_q"] for d in items) / n, 4),
        "perfect": round(100.0 * sum(d["exact"] for d in items) / n, 4),
        "brier": round(sum(d["squared"] / d["n_q"] for d in items) / n, 5),
        "nll": round(sum(d["nll"] for d in items) / n, 5),
        "mean_w_null": round(sum(d["w_null"] for d in items) / n, 4),
        "abstain_at_50_pct": round(100.0 * sum(int(d["abstain_at_50"]) for d in items) / n, 2),
        "abstain_at_75_pct": round(100.0 * sum(int(d["abstain"]) for d in items) / n, 2),
        "fdr_at_50_pct": round(100.0 * sum(1 - int(d["abstain_at_50"]) for d in items) / n, 2),
        "eps_hat": round(sum(d["eps_hat"] for d in items) / n, 5),
    }
    if "ms" in items[0]:
        out["mean_ms"] = round(sum(d["ms"] for d in items) / n, 2)
    wr = [d["wire_recall"] for d in items if "wire_recall" in d]
    if wr:
        out["wire_recall_pct"] = round(100.0 * sum(wr) / len(wr), 2)
    # Selective accuracy & coverage (non-abstained at w_null <= 0.50)
    kept = [d for d in items if not d["abstain_at_50"]]
    out["coverage_pct"] = round(100.0 * len(kept) / n, 2)
    if kept:
        out["selective_acc"] = round(100.0 * sum(d["correct"] / d["n_q"] for d in kept) / len(kept), 4)
    else:
        out["selective_acc"] = None
    if preds_all and trues_all:
        p_flat = np.asarray([v for row in preds_all for v in row], dtype=np.float64)
        t_flat = np.asarray([v for row in trues_all for v in row], dtype=np.float64)
        out["ece"] = round(compute_ece(p_flat, t_flat, n_bins=10), 5)
    return out


def _cold_replay(
    nova78_dir: Path,
    r_a: list[dict[str, Any]],
    r_b: list[dict[str, Any]],
    c_b: list[dict[str, Any]],
) -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g0 = load_scout(nova78_dir / "models" / "scout_g0.pt", device=device)
    g1 = load_scout(nova78_dir / "models" / "scout_g1.pt", device=device)
    max_diff = 0.0

    for r in (r_a[0], r_a[24], r_a[48]):
        x, y, q, t, _, _ = build_wide_world(int(r["sid"]), r["kind"], 32, 0.15, 96, 64)
        res = width_prior_predict(g0, x, y, q, device=device)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == t).sum())
        sq = float(((res["p"] - t) ** 2).sum())
        rec = r["arms"]["width_prior_bma"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(res["w_null"] - rec["w_null"]))

    for r in (r_b[0], r_b[24], r_b[48]):
        x, y, q, t, _, _ = build_wide_world(int(r["sid"]), r["kind"], 64, 0.15, 96, 64)
        wp = width_prior_predict(g1, x, y, q, device=device)
        cf = crossfit_verify_predict(g1, x, y, q, n_folds=4, device=device, full_pred_cache=wp)
        corr = int(((cf["p"] >= 0.5).astype(np.intp) == t).sum())
        sq = float(((cf["p"] - t) ** 2).sum())
        rec = r["arms"]["crossfit_bma"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(cf["w_null"] - rec["w_null"]))

    bern_b = [r for r in c_b if r["ctrl_type"] == "bernoulli_fair"]
    corr_b = [r for r in c_b if r["ctrl_type"] == "correlated_distractors"]
    for r in (bern_b[0], bern_b[36], corr_b[0]):
        x, y, q, t, _ = build_control_world(int(r["sid"]), r["ctrl_type"], 64, 96, 64)
        b0 = baseline_dia78_predict(g1, x, y, q, device=device)
        wp = width_prior_predict(g1, x, y, q, device=device, cols=b0["cols"], p_null_neural=b0["p_null_neural"])
        corr = int(((wp["p"] >= 0.5).astype(np.intp) == t).sum())
        sq = float(((wp["p"] - t) ** 2).sum())
        rec = r["arms"]["width_prior_bma"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(wp["w_null"] - rec["w_null"]))

    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": 9, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, nova78_dir: Path, dest: Path) -> dict[str, Any]:
    r_a = _read_gz(raw_dir / "dia79a" / "rows.jsonl.gz")
    le_a = _read_gz(raw_dir / "dia79a" / "label_eff.jsonl.gz")
    r_b = _read_gz(raw_dir / "dia79b" / "rows.jsonl.gz")
    c_b = _read_gz(raw_dir / "dia79b" / "controls.jsonl.gz")
    act_c = _read_gz(raw_dir / "dia79c" / "active64.jsonl.gz")
    sb_c = _read_gz(raw_dir / "dia79c" / "skillbank64.jsonl.gz")
    sd_c = json.loads((raw_dir / "dia79c" / "self_distill_filter.json").read_text(encoding="utf-8"))

    replay = _cold_replay(nova78_dir, r_a, r_b, c_b)

    # DIA-79A summary
    a_struct = {
        m: _agg_method(
            [r["arms"][m] for r in r_a],
            [r["preds"][m] for r in r_a],
            [r["y_true"] for r in r_a],
        )
        for m in METHODS
    }
    a_bern = {
        m: _agg_method(
            [r["bern_arms"][m] for r in r_a],
            [r["bern_preds"][m] for r in r_a],
            [r["y_bern"] for r in r_a],
        )
        for m in METHODS
    }
    a_by_fam = {
        fk: {
            m: _agg_method([r["arms"][m] for r in r_a if r["kind"] == fk])
            for m in ("baseline_dia78", "width_prior_bma", "crossfit_bma", "hybrid_width_crossfit", "split_verify_bma")
        }
        for fk in WIDE_FAMILIES
    }
    le_sum: dict[str, Any] = {}
    for n_obs in ("48", "64", "96"):
        le_sum[n_obs] = {
            k: {
                "acc": round(100.0 * sum(r["by_n"][n_obs][k]["correct"] / 64.0 for r in le_a) / len(le_a), 2),
                "brier": round(sum(r["by_n"][n_obs][k]["squared"] / 64.0 for r in le_a) / len(le_a), 5),
                "abstain_at_50_pct": round(100.0 * sum(int(r["by_n"][n_obs][k]["abstain_at_50"]) for r in le_a) / len(le_a), 2),
                "mean_w_null": round(sum(r["by_n"][n_obs][k]["w_null"] for r in le_a) / len(le_a), 4),
            }
            for k in le_a[0]["by_n"][n_obs]
        }

    # DIA-79B summary
    b_struct = {
        m: _agg_method(
            [r["arms"][m] for r in r_b],
            [r["preds"][m] for r in r_b],
            [r["y_true"] for r in r_b],
        )
        for m in METHODS
    }
    b_by_fam = {
        fk: {
            m: _agg_method([r["arms"][m] for r in r_b if r["kind"] == fk])
            for m in ("baseline_dia78", "width_prior_bma", "crossfit_bma", "hybrid_width_crossfit", "empirical_null_cal", "sequential_evalue_bma")
        }
        for fk in WIDE_FAMILIES
    }
    b_controls: dict[str, Any] = {}
    for ct in CONTROL_TYPES:
        rows_ct = [r for r in c_b if r["ctrl_type"] == ct]
        avail_m = [m for m in METHODS if m in rows_ct[0]["arms"]]
        b_controls[ct] = {
            m: _agg_method(
                [r["arms"][m] for r in rows_ct],
                [r["preds"][m] for r in rows_ct],
                [r["y_true"] for r in rows_ct],
            )
            for m in avail_m
        }

    # Paired comparisons
    paired = {
        "d32_wp_minus_base_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["width_prior_bma"]["correct"] - r["arms"]["baseline_dia78"]["correct"]) / 64.0 for r in r_a])),
        "d32_hy_minus_base_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["hybrid_width_crossfit"]["correct"] - r["arms"]["baseline_dia78"]["correct"]) / 64.0 for r in r_a])),
        "d64_wp_minus_base_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["width_prior_bma"]["correct"] - r["arms"]["baseline_dia78"]["correct"]) / 64.0 for r in r_b])),
        "d64_cf_minus_base_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["crossfit_bma"]["correct"] - r["arms"]["baseline_dia78"]["correct"]) / 64.0 for r in r_b])),
        "d64_hy_minus_base_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["hybrid_width_crossfit"]["correct"] - r["arms"]["baseline_dia78"]["correct"]) / 64.0 for r in r_b])),
        "d64_emp_minus_base_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["empirical_null_cal"]["correct"] - r["arms"]["baseline_dia78"]["correct"]) / 64.0 for r in r_b])),
        "d64_active_wp_minus_d78_pp": _bootstrap_ci(np.array([100.0 * (r["width_prior_active"]["correct"] - r["dia78_active"]["correct"]) / 64.0 for r in act_c])),
        "d64_active_seq_minus_d78_pp": _bootstrap_ci(np.array([100.0 * (r["seq_evalue_active"]["correct"] - r["dia78_active"]["correct"]) / 64.0 for r in act_c])),
    }

    # DIA-79C summary
    act_sum = {
        k: {
            **_agg_method([r[k] for r in act_c]),
            "mean_explore_steps": round(sum(r[k]["explore_steps"] for r in act_c) / len(act_c), 2),
            "mean_eig_steps": round(sum(r[k]["eig_steps"] for r in act_c) / len(act_c), 2),
        }
        for k in ("dia78_active", "width_prior_active", "seq_evalue_active")
    }
    sb_ret = [r for r in sb_c if r["condition"] == "returning"]
    sb_nov = [r for r in sb_c if r["condition"] == "novel"]
    sb_sum = {
        "returning": {
            k: {
                **_agg_method([r[k] for r in sb_ret]),
                "recall_rate_pct": round(100.0 * sum(int(r[k]["recalled"]) for r in sb_ret) / len(sb_ret), 2),
                "rollback_pct": round(100.0 * sum(int(r[k]["rolled_back"]) for r in sb_ret) / len(sb_ret), 2),
            }
            for k in ("dia78_bank", "cal_bank")
        },
        "novel": {
            k: {
                **_agg_method([r[k] for r in sb_nov]),
                "recall_rate_pct": round(100.0 * sum(int(r[k]["recalled"]) for r in sb_nov) / len(sb_nov), 2),
                "rollback_pct": round(100.0 * sum(int(r[k]["rolled_back"]) for r in sb_nov) / len(sb_nov), 2),
            }
            for k in ("dia78_bank", "cal_bank")
        },
    }

    # GAUNTLET Stage 2 on DIA-79B
    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for arm in ("baseline_dia78", "width_prior_bma", "hybrid_width_crossfit", "crossfit_bma"):
        reports.append({
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {str(r["sid"]): bool(r["arms"][arm]["exact"]) for r in r_b},
            "training_metadata": {
                "seed": 79,
                "n_seeds": 1,
                "effective_batch_size": 1,
                "attempted_updates": 72,
                "successful_updates": 72,
            },
        })
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    # Pre-registered 4-criterion bar on primary nominated candidate `width_prior_bma`
    wp_b32 = a_bern["width_prior_bma"]
    wp_b64 = b_controls["bernoulli_fair"]["width_prior_bma"]
    wp_sh64 = b_controls["shuffled_labels"]["width_prior_bma"]
    wp_bi64 = b_controls["biased_random"]["width_prior_bma"]
    wp_un64 = b_controls["unidentifiable"]["width_prior_bma"]
    wp_co64 = b_controls["correlated_distractors"]["width_prior_bma"]
    b0_co64 = b_controls["correlated_distractors"]["baseline_dia78"]

    c1_pass = (
        wp_b32["abstain_at_50_pct"] >= 80.0
        and 45.0 <= wp_b32["acc"] <= 55.0
        and wp_b32["brier"] <= 0.265
        and wp_b32["ece"] <= 0.08
        and wp_b64["abstain_at_50_pct"] >= 80.0
        and 45.0 <= wp_b64["acc"] <= 55.0
        and wp_b64["brier"] <= 0.265
        and wp_b64["ece"] <= 0.08
        and wp_sh64["abstain_at_50_pct"] >= 80.0
        and wp_bi64["abstain_at_50_pct"] >= 80.0
        and wp_un64["abstain_at_50_pct"] >= 75.0
    )
    c2_pass = (
        paired["d32_wp_minus_base_pp"][1] >= -2.0
        and paired["d64_wp_minus_base_pp"][1] >= -2.0
        and b_by_fam["parity3"]["width_prior_bma"]["acc"] >= 95.0
        and (a_struct["width_prior_bma"]["brier"] - a_struct["baseline_dia78"]["brier"]) <= 0.015
        and (b_struct["width_prior_bma"]["brier"] - b_struct["baseline_dia78"]["brier"]) <= 0.015
    )
    c3_pass = (
        wp_co64["abstain_at_50_pct"] >= 70.0
        and (wp_co64["abstain_at_50_pct"] - b0_co64["abstain_at_50_pct"]) >= 30.0
        and paired["d64_active_wp_minus_d78_pp"][1] >= -1.5
        and sd_c["cal_null_kept_pct"] >= 75.0
    )
    c4_pass = replay["passed"] and (not s2["has_adapter_error"])
    decision = "ADOPT_CALIBRATED_WIDE_UNCERTAINTY" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia79-curated-v1",
        "primary_candidate": "width_prior_bma",
        "decision": decision,
        "criteria": {
            "c1_null_calibration_restored": bool(c1_pass),
            "c2_structured_preservation": bool(c2_pass),
            "c3_adversarial_and_downstream": bool(c3_pass),
            "c4_integrity_and_gauntlet": bool(c4_pass),
        },
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "dia79a": {
            "structured": a_struct,
            "bernoulli_fair": a_bern,
            "by_family": a_by_fam,
            "label_efficiency": le_sum,
        },
        "dia79b": {
            "structured": b_struct,
            "by_family": b_by_fam,
            "controls": b_controls,
        },
        "dia79c": {
            "active64": act_sum,
            "skillbank64": sb_sum,
            "self_distill_filter": sd_c,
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
        "replay_check": out["replay_check"],
        "stage2_counts": out["stage2_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
