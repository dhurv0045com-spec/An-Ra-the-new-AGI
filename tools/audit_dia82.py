"""Cold audit, 9-world replay, paired bootstraps, GAUNTLET Stage 2 & DIA82.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from anra_v5.palantiri import GauntletBridge
from experiments.nova.rep_discovery import (
    REP_ENVS,
    SetInteractionInContextNet,
    build_rep_world,
    residual_basis_discover,
)
from tools.study_dia82 import ALL_ARMS

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA82.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 82082) -> list[float]:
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
    if "n_latent" in items[0]:
        out["mean_n_latent"] = round(sum(float(d["n_latent"]) for d in items) / n, 2)
        out["latent_probe_acc"] = round(100.0 * sum(d["probe_correct"] / d["n_q"] for d in items) / n, 4)
    return out


def _cold_replay(raw_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(raw_dir / "models" / "set_interaction_incontext.pt", map_location=device, weights_only=True)
    ic_net = SetInteractionInContextNet(d_max=ckpt["d_max"], width=ckpt["width"], n_layers=ckpt["n_layers"]).to(device)
    ic_net.load_state_dict(ckpt["state_dict"])
    ic_net.eval()

    max_diff = 0.0
    sample_idx = [0, 48, 96, 144, 192, 10, 58, 106, 202]
    for i in sample_idx:
        r = rows[i]
        x_tr, y_tr, x_te, y_te, _ = build_rep_world(int(r["sid"]), r["env"], n_train=192, n_test=64, noise_rate=0.10)
        if i % 2 == 0:
            rb = residual_basis_discover(x_tr, y_tr, x_te, device=device, max_latent=6, seed=int(r["sid"]))
            corr = int(((rb["p"] >= 0.5).astype(np.intp) == y_te).sum())
            sq = float(((rb["p"] - y_te) ** 2).sum())
            rec = r["arms"]["residual_basis_discoverer"]
        else:
            with torch.no_grad():
                p = torch.sigmoid(ic_net(
                    torch.from_numpy(x_tr.astype(np.float32))[None, ...].to(device),
                    torch.from_numpy(y_tr.astype(np.float32))[None, ...].to(device),
                    torch.from_numpy(x_te.astype(np.float32))[None, ...].to(device),
                )[0]).cpu().numpy().astype(np.float64)
            corr = int(((p >= 0.5).astype(np.intp) == y_te).sum())
            sq = float(((p - y_te) ** 2).sum())
            rec = r["arms"]["set_interaction_incontext"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]))

    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": 9, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    rows = _read_gz(raw_dir / "envs" / "rows.jsonl.gz")
    meta_train = json.loads((raw_dir / "meta_train_summary.json").read_text(encoding="utf-8"))
    replay = _cold_replay(raw_dir, rows)

    by_env = {
        env: {arm: _agg([r["arms"][arm] for r in rows if r["env"] == env]) for arm in ALL_ARMS}
        for env in REP_ENVS
    }
    overall = {arm: _agg([r["arms"][arm] for r in rows]) for arm in ALL_ARMS}

    cont_rows = [r for r in rows if r["env"] in ("rotated_linear_quad_cont", "nonlinear_warped_cont")]
    cont_sum = {arm: _agg([r["arms"][arm] for r in cont_rows]) for arm in ALL_ARMS}

    def _pdiff(rs: list[dict[str, Any]], a: str, b: str) -> list[float]:
        return _bootstrap_ci(np.array([100.0 * (r["arms"][a]["correct"] - r["arms"][b]["correct"]) / 64.0 for r in rs]))

    paired = {
        "cont_rb_minus_walsh_pp": _pdiff(cont_rows, "residual_basis_discoverer", "engineered_walsh_bma"),
        "cont_rb_minus_gbdt_pp": _pdiff(cont_rows, "residual_basis_discoverer", "gbdt_raw"),
        "cont_rb_minus_linear_pp": _pdiff(cont_rows, "residual_basis_discoverer", "linear_ridge_raw"),
        "cont_rb_minus_mlp_pp": _pdiff(cont_rows, "residual_basis_discoverer", "raw_mlp_baseline"),
        "all_rb_minus_walsh_pp": _pdiff(rows, "residual_basis_discoverer", "engineered_walsh_bma"),
        "all_rb_minus_mlp_pp": _pdiff(rows, "residual_basis_discoverer", "raw_mlp_baseline"),
        "all_bi_minus_walsh_pp": _pdiff(rows, "bilinear_coord_learner", "engineered_walsh_bma"),
        "all_bi_minus_mlp_pp": _pdiff(rows, "bilinear_coord_learner", "raw_mlp_baseline"),
    }

    # GAUNTLET Stage 2 on all 240 worlds
    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        {
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {f"{r['env']}_{r['sid']}": bool(r["arms"][arm]["exact"]) for r in rows},
            "training_metadata": {"seed": 82, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": 240, "successful_updates": 240},
        }
        for arm in ("residual_basis_discoverer", "bilinear_coord_learner", "raw_mlp_baseline", "engineered_walsh_bma")
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    # Pre-registered 4-criterion bar on `residual_basis_discoverer`
    c1_pass = (
        paired["cont_rb_minus_walsh_pp"][1] > 8.0
        and paired["cont_rb_minus_gbdt_pp"][1] > 8.0
        and paired["cont_rb_minus_linear_pp"][1] > 8.0
    )
    c2_pass = (
        paired["all_rb_minus_walsh_pp"][1] > 5.0
        and paired["all_rb_minus_mlp_pp"][1] > 2.0
    )
    rb_cont = cont_sum["residual_basis_discoverer"]
    lin_cont = cont_sum["linear_ridge_raw"]
    c3_pass = (
        rb_cont["latent_probe_acc"] >= 0.90 * rb_cont["acc"]
        and (rb_cont["latent_probe_acc"] - lin_cont["acc"]) >= 10.0
    )
    c4_pass = replay["passed"] and (not s2["has_adapter_error"])
    decision = "ADOPT_AUTONOMOUS_REP_DISCOVERY" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia82-curated-v1",
        "primary_candidate": "residual_basis_discoverer",
        "decision": decision,
        "criteria": {
            "c1_beats_walsh_and_classical_on_hidden": bool(c1_pass),
            "c2_breaks_dia80_blind_spots": bool(c2_pass),
            "c3_representation_compression_verified": bool(c3_pass),
            "c4_integrity_and_gauntlet": bool(c4_pass),
        },
        "meta_train_summary": meta_train,
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "overall": overall,
        "cont_hidden_combined": cont_sum,
        "by_env": by_env,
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
        "replay_check": out["replay_check"],
        "stage2_counts": out["stage2_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
