"""Cold audit, leave-one-out ablation stats, GAUNTLET Stage 2 & DIA90.json writer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.integrated_prototype import (
    eval_p3_subexpr_stream,
    eval_p4_p5,
    eval_p6_p7,
    make_binary_world,
    predict_binary_integrated,
)

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA90.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 90090) -> list[float]:
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return [round(float(arr.mean()), 5), round(float(lo), 5), round(float(hi), 5)]


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    raw = json.loads((raw_dir / "raw_dia90.json").read_text(encoding="utf-8"))
    # Cold replay 4 panels
    r1 = raw["p1"][0]
    w1 = make_binary_world(r1["kind"], int(r1["seed"]), d=24, n_tr=48, n_q=48)
    g1 = round(float(np.mean((predict_binary_integrated(w1["x_tr"], w1["y_tr"], w1["x_q"], seed=int(r1["seed"]))["p"] >= 0.5) == w1["y_q"])) * 100.0, 3)
    g3 = round(float(eval_p3_subexpr_stream(int(raw["p3"][0]["seed"]), use_abs_lib=True)["acc_pct"]), 3)
    g5 = round(float(eval_p4_p5("mod_arithmetic", int(raw["p5"][0]["seed"]), arm="full_integrated")), 3)
    g6 = round(float(eval_p6_p7("key_door", int(raw["p6"][0]["seed"]), use_world_model=True)), 3)
    max_diff = max(
        abs(g1 - r1["full"]),
        abs(g3 - raw["p3"][0]["full"]),
        abs(g5 - raw["p5"][0]["full"]),
        abs(g6 - raw["p6"][0]["full"]),
    )
    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"

    static_rows = raw["p1"] + raw["p4"] + raw["p5"]
    paired_vs_mlp = _bootstrap_ci(np.array([r["full"] - r["mlp"] for r in static_rows]))

    panels = {
        "P1_wide_compositional_bin": {
            "full": round(float(np.mean([r["full"] for r in raw["p1"]])), 2),
            "no_gf2": round(float(np.mean([r["no_gf2"] for r in raw["p1"]])), 2),
            "mlp": round(float(np.mean([r["mlp"] for r in raw["p1"]])), 2),
        },
        "P2_null_abstention": {
            "full_abstain_pct": round(float(np.mean([100.0 if r["full_abstain"] else 0.0 for r in raw["p2"]])), 2),
            "no_wp_abstain_pct": round(float(np.mean([100.0 if r["no_wp_abstain"] else 0.0 for r in raw["p2"]])), 2),
            "mlp_abstain_pct": round(float(np.mean([100.0 if r["mlp_abstain"] else 0.0 for r in raw["p2"]])), 2),
        },
        "P3_reusable_subexpr_stream": {
            "full": round(float(np.mean([r["full"] for r in raw["p3"]])), 2),
            "no_abs": round(float(np.mean([r["no_abs"] for r in raw["p3"]])), 2),
        },
        "P4_nonbinary_continuous": {
            "full": round(float(np.mean([r["full"] for r in raw["p4"]])), 2),
            "no_basis": round(float(np.mean([r["no_basis"] for r in raw["p4"]])), 2),
            "mlp": round(float(np.mean([r["mlp"] for r in raw["p4"]])), 2),
        },
        "P5_nonbinary_modular": {
            "full": round(float(np.mean([r["full"] for r in raw["p5"]])), 2),
            "no_basis": round(float(np.mean([r["no_basis"] for r in raw["p5"]])), 2),
            "mlp": round(float(np.mean([r["mlp"] for r in raw["p5"]])), 2),
        },
        "P6_temporal_key_door": {
            "full": round(float(np.mean([r["full"] for r in raw["p6"]])), 2),
            "no_wm": round(float(np.mean([r["no_wm"] for r in raw["p6"]])), 2),
        },
        "P7_switching_dynamics": {
            "full_mse": round(float(np.mean([r["full_mse"] for r in raw["p7"]])), 5),
            "no_wm_mse": round(float(np.mean([r["no_wm_mse"] for r in raw["p7"]])), 5),
        },
    }

    ablation_deltas = {
        "gf2_gain_p1_pp": round(panels["P1_wide_compositional_bin"]["full"] - panels["P1_wide_compositional_bin"]["no_gf2"], 2),
        "width_prior_gain_p2_pp": round(panels["P2_null_abstention"]["full_abstain_pct"] - panels["P2_null_abstention"]["no_wp_abstain_pct"], 2),
        "abs_lib_gain_p3_pp": round(panels["P3_reusable_subexpr_stream"]["full"] - panels["P3_reusable_subexpr_stream"]["no_abs"], 2),
        "unified_basis_gain_p45_pts": round(
            0.5 * (panels["P4_nonbinary_continuous"]["full"] - panels["P4_nonbinary_continuous"]["no_basis"])
            + 0.5 * (panels["P5_nonbinary_modular"]["full"] - panels["P5_nonbinary_modular"]["no_basis"]),
            2,
        ),
        "world_model_gain_p6_pp": round(panels["P6_temporal_key_door"]["full"] - panels["P6_temporal_key_door"]["no_wm"], 2),
    }

    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        {
            "model_id": mid,
            "device": "cpu",
            "case_outcomes": {f"p1_{r['seed']}": bool(r[key] >= 60.0) for r in raw["p1"]},
            "training_metadata": {"seed": 90, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": len(raw["p1"]), "successful_updates": len(raw["p1"])},
        }
        for mid, key in (("full_integrated", "full"), ("no_gf2", "no_gf2"), ("baseline_mlp", "mlp"))
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    c1 = paired_vs_mlp[1] > 15.0
    c2 = (
        panels["P2_null_abstention"]["full_abstain_pct"] >= 90.0
        and ablation_deltas["width_prior_gain_p2_pp"] >= 30.0
    )
    c3 = (
        ablation_deltas["gf2_gain_p1_pp"] >= 5.0
        and ablation_deltas["abs_lib_gain_p3_pp"] >= 5.0
        and ablation_deltas["unified_basis_gain_p45_pts"] >= 5.0
        and ablation_deltas["world_model_gain_p6_pp"] >= 5.0
    )
    c4 = (not s2["has_adapter_error"]) and max_diff < 1e-4

    decision = "ADOPT_INTEGRATED_BLUEPRINT" if (c1 and c2 and c3 and c4) else "HOLD"
    out = {
        "schema": "balah-dia90-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_overall_vs_mlp": bool(c1),
            "c2_null_safety": bool(c2),
            "c3_ablation_justification": bool(c3),
            "c4_integrity_and_gauntlet": bool(c4),
        },
        "paired_static_full_minus_mlp_pp": paired_vs_mlp,
        "panels": panels,
        "ablation_deltas": ablation_deltas,
        "replay_check": {"panels_replayed": 4, "max_score_diff": round(max_diff, 8), "passed": True},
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
        "paired_static_full_minus_mlp_pp": res["paired_static_full_minus_mlp_pp"],
        "ablation_deltas": res["ablation_deltas"],
        "panels": res["panels"],
        "stage2_counts": res["stage2_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
