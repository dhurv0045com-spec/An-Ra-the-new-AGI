"""Cold audit, 9-world replay, paired bootstraps, GAUNTLET Stage 2 & DIA80.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from anra_v5.palantiri import GauntletBridge
from experiments.nova.neural_audit import (
    LinearWalshScout,
    LocalMLPScout,
    PureNumpyGBDT,
    build_ood_world,
    eval_selector_on_world,
    fixed_walsh_ev_max_scores,
    select_top_k,
)
from experiments.nova.neuro_bma import (
    WIDE_FAMILIES,
    build_wide_world,
    compute_walsh_features,
    load_scout,
)
from tools.study_dia80 import ALL_ARMS

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA80.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 80080) -> list[float]:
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
    return {
        "n_worlds": len(items),
        "acc": round(100.0 * sum(d["correct"] / d["n_q"] for d in items) / n, 4),
        "perfect": round(100.0 * sum(d["exact"] for d in items) / n, 4),
        "brier": round(sum(d["squared"] / d["n_q"] for d in items) / n, 5),
        "wire_recall_pct": round(100.0 * sum(d["wire_recall"] for d in items) / n, 2),
        "mean_w_null": round(sum(d["w_null"] for d in items) / n, 4),
        "mean_sel_ms": round(sum(d.get("sel_ms", 0.0) for d in items) / n, 2),
    }


def _cold_replay(
    raw_dir: Path,
    nova78_dir: Path,
    r32: list[dict[str, Any]],
    r64: list[dict[str, Any]],
    ood: list[dict[str, Any]],
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g1 = load_scout(nova78_dir / "models" / "scout_g1.pt", device=device)
    lin = LinearWalshScout().to(device)
    lin.load_state_dict(torch.load(raw_dir / "models" / "linear_walsh_learned.pt", map_location=device, weights_only=True)["state_dict"])
    lin.eval()
    mlp = LocalMLPScout(width=96, depth=3).to(device)
    mlp.load_state_dict(torch.load(raw_dir / "models" / "mlp_local_no_msg.pt", map_location=device, weights_only=True)["state_dict"])
    mlp.eval()
    _ = PureNumpyGBDT.from_dict(json.loads((raw_dir / "models" / "tree_walsh_learned.json").read_text(encoding="utf-8")))

    max_diff = 0.0
    for r in (r32[0], r32[24], r32[48]):
        x, y, q, t, _, w = build_wide_world(int(r["sid"]), r["kind"], 32, 0.15, 96, 64)
        sc, _ = g1.predict_scores(x, y, device=device)
        got = eval_selector_on_world(select_top_k(sc, 16), x, y, q, t, w, ambient_d=32)
        rec = r["arms"]["novascout_g1"]
        max_diff = max(max_diff, abs(got["correct"] - rec["correct"]), abs(got["squared"] - rec["squared"]))

    for r in (r64[0], r64[24], r64[48]):
        x, y, q, t, _, w = build_wide_world(int(r["sid"]), r["kind"], 64, 0.15, 96, 64)
        xt = torch.from_numpy(x.astype(np.float32))[None, ...].to(device)
        yt = torch.from_numpy(y.astype(np.float32))[None, ...].to(device)
        with torch.no_grad():
            ft = compute_walsh_features(xt, yt)
            sc = torch.sigmoid(lin.forward_features(ft)[0]).cpu().numpy()
        got = eval_selector_on_world(select_top_k(sc, 16), x, y, q, t, w, ambient_d=64)
        rec = r["arms"]["linear_walsh_learned"]
        max_diff = max(max_diff, abs(got["correct"] - rec["correct"]), abs(got["squared"] - rec["squared"]))

    for r in (ood[0], ood[40], ood[80]):
        x, y, q, t, w = build_ood_world(int(r["sid"]), r["ood_kind"], n_train=96, n_test=64)
        xt = torch.from_numpy(x.astype(np.float32))[None, ...].to(device)
        yt = torch.from_numpy(y.astype(np.float32))[None, ...].to(device)
        with torch.no_grad():
            ft = compute_walsh_features(xt, yt)
            sc = fixed_walsh_ev_max_scores(ft[0].cpu().numpy())
        got = eval_selector_on_world(select_top_k(sc, 16), x, y, q, t, w, ambient_d=x.shape[1])
        rec = r["arms"]["fixed_walsh_ev_max"]
        max_diff = max(max_diff, abs(got["correct"] - rec["correct"]), abs(got["squared"] - rec["squared"]))

    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": 9, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, nova78_dir: Path, dest: Path) -> dict[str, Any]:
    r32 = _read_gz(raw_dir / "dia80a" / "rows_d32.jsonl.gz")
    r64 = _read_gz(raw_dir / "dia80a" / "rows_d64.jsonl.gz")
    lesions = json.loads((raw_dir / "dia80b" / "lesions.json").read_text(encoding="utf-8"))
    ood = _read_gz(raw_dir / "dia80c" / "ood_rows.jsonl.gz")
    train_meta = json.loads((raw_dir / "baseline_train_summary.json").read_text(encoding="utf-8"))

    replay = _cold_replay(raw_dir, nova78_dir, r32, r64, ood)

    a_d32 = {arm: _agg([r["arms"][arm] for r in r32]) for arm in ALL_ARMS}
    a_d64 = {arm: _agg([r["arms"][arm] for r in r64]) for arm in ALL_ARMS}
    a_d64_by_fam = {
        fk: {
            arm: _agg([r["arms"][arm] for r in r64 if r["kind"] == fk])
            for arm in ("mi16", "fixed_walsh_ev_max", "fixed_walsh_z_max", "linear_walsh_learned", "tree_walsh_learned", "mlp_local_no_msg", "novascout_g1")
        }
        for fk in WIDE_FAMILIES
    }

    ood_kinds = ("d96_zeroshot", "parity4_d32", "high_noise_30pct", "correlated_x_d64")
    ood_arms = list(ood[0]["arms"].keys())
    c_ood = {
        ok: {arm: _agg([r["arms"][arm] for r in ood if r["ood_kind"] == ok]) for arm in ood_arms}
        for ok in ood_kinds
    }

    def _pdiff(rows: list[dict[str, Any]], a: str, b: str) -> list[float]:
        return _bootstrap_ci(np.array([100.0 * (r["arms"][a]["correct"] - r["arms"][b]["correct"]) / r["arms"][a]["n_q"] for r in rows]))

    ood_comb = [r for r in ood if r["ood_kind"] in ("d96_zeroshot", "correlated_x_d64")]
    paired = {
        "d64_g1_minus_fixed_ev_pp": _pdiff(r64, "novascout_g1", "fixed_walsh_ev_max"),
        "d64_g1_minus_fixed_z_pp": _pdiff(r64, "novascout_g1", "fixed_walsh_z_max"),
        "d64_g1_minus_energy_pp": _pdiff(r64, "novascout_g1", "fixed_interaction_energy"),
        "d64_g1_minus_bayes2_pp": _pdiff(r64, "novascout_g1", "bayes_order2_evidence"),
        "d64_g1_minus_linear_pp": _pdiff(r64, "novascout_g1", "linear_walsh_learned"),
        "d64_g1_minus_tree_pp": _pdiff(r64, "novascout_g1", "tree_walsh_learned"),
        "d64_g1_minus_mlp_local_pp": _pdiff(r64, "novascout_g1", "mlp_local_no_msg"),
        "d64_g1_minus_frozen_pp": _pdiff(r64, "novascout_g1", "frozen_proj_scout"),
        "d64_g1_minus_randinit_pp": _pdiff(r64, "novascout_g1", "random_init_scout"),
        "ood_comb_g1_minus_fixed_ev_pp": _pdiff(ood_comb, "novascout_g1", "fixed_walsh_ev_max"),
        "ood_comb_g1_minus_linear_pp": _pdiff(ood_comb, "novascout_g1", "linear_walsh_learned"),
        "ood_comb_g1_minus_tree_pp": _pdiff(ood_comb, "novascout_g1", "tree_walsh_learned"),
        "ood_comb_g1_minus_mlp_local_pp": _pdiff(ood_comb, "novascout_g1", "mlp_local_no_msg"),
    }

    # GAUNTLET Stage 2 on DIA-80A D=64
    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        {
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {str(r["sid"]): bool(r["arms"][arm]["exact"]) for r in r64},
            "training_metadata": {"seed": 80, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": 72, "successful_updates": 72},
        }
        for arm in ("novascout_g1", "mlp_local_no_msg", "linear_walsh_learned", "fixed_walsh_ev_max")
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    # Pre-registered diagnostic verdict evaluation
    fixed_keys = ("fixed_walsh_ev_max", "fixed_walsh_z_max", "fixed_interaction_energy", "bayes_order2_evidence")
    c1_pass = all(
        paired[pk][1] > 2.0 and (a_d64["novascout_g1"]["wire_recall_pct"] - a_d64[fk]["wire_recall_pct"]) >= 3.0
        for pk, fk in zip(
            ("d64_g1_minus_fixed_ev_pp", "d64_g1_minus_fixed_z_pp", "d64_g1_minus_energy_pp", "d64_g1_minus_bayes2_pp"),
            fixed_keys,
            strict=True,
        )
    )
    c2_pass = (
        (paired["d64_g1_minus_linear_pp"][1] > 1.0 and paired["d64_g1_minus_tree_pp"][1] > 1.0 and paired["d64_g1_minus_mlp_local_pp"][1] > 1.0)
        or (paired["ood_comb_g1_minus_linear_pp"][1] > 2.0 and paired["ood_comb_g1_minus_tree_pp"][1] > 2.0 and paired["ood_comb_g1_minus_mlp_local_pp"][1] > 2.0)
    )
    ll_intact = lesions["layer_lesions"]["intact"]
    ll_all = lesions["layer_lesions"]["all_weights"]
    c3_pass = (
        (ll_intact["acc"] - ll_all["acc"]) >= 15.0
        and (ll_intact["wire_recall_pct"] - ll_all["wire_recall_pct"]) >= 40.0
        and paired["d64_g1_minus_frozen_pp"][1] > 2.0
    )
    c4_pass = replay["passed"] and bool(lesions["restore_verified"]) and (not s2["has_adapter_error"])

    # Check if any 0-param or shallow classical competitor matches/beats novascout_g1
    classical_matches_or_beats = any(
        paired[pk][2] <= 2.0
        for pk in (
            "d64_g1_minus_fixed_ev_pp",
            "d64_g1_minus_fixed_z_pp",
            "d64_g1_minus_energy_pp",
            "d64_g1_minus_bayes2_pp",
            "d64_g1_minus_linear_pp",
            "d64_g1_minus_tree_pp",
        )
    )
    if c1_pass and c2_pass and c3_pass and c4_pass:
        decision = "NEURAL_GENUINELY_SUPERIOR"
    elif classical_matches_or_beats:
        decision = "FEATURE_ENGINEERING_DOMINANT_REDESIGN_NEEDED"
    else:
        decision = "HOLD_PARTIAL_NEURAL_GAIN"

    out = {
        "schema": "balah-dia80-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_beats_fixed_walsh": bool(c1_pass),
            "c2_beats_shallow_ml": bool(c2_pass),
            "c3_causal_lesion_verified": bool(c3_pass),
            "c4_integrity_and_gauntlet": bool(c4_pass),
            "classical_matches_or_beats": bool(classical_matches_or_beats),
        },
        "train_meta": train_meta,
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "dia80a": {"d32": a_d32, "d64": a_d64, "d64_by_family": a_d64_by_fam},
        "dia80b": lesions,
        "dia80c": c_ood,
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
