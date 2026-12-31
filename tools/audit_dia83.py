"""Cold audit, 9-world replay, paired bootstraps, GAUNTLET Stage 2 & DIA83.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.compositional_lib import compositional_predict
from tools.study_dia83 import ARMS, _invertible_gf2

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA83.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 83083) -> list[float]:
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
    }


def _cold_replay(raw_dir: Path) -> dict[str, Any]:
    envs = raw_dir / "envs"
    p4 = _read_gz(envs / "noisy_parity4_gf2.jsonl.gz")
    d2 = _read_gz(envs / "unseen_depth2_comp.jsonl.gz")
    wt = _read_gz(envs / "width_rename_transfer.jsonl.gz")
    max_diff = 0.0

    for r in (p4[0], p4[12], p4[30]):
        sid = int(r["sid"])
        rep = sid - 971000000
        rng = np.random.default_rng(sid)
        x_all = rng.integers(0, 2, size=(192, 16), dtype=np.intp)
        if rep < 24:
            ws = rng.choice(16, size=4, replace=False)
            yc = np.bitwise_xor.reduce(x_all[:, ws], axis=1)
        else:
            z_all = x_all
            m = _invertible_gf2(rng, 16)
            x_all = (z_all @ m) % 2
            k_w = int(rng.integers(3, 6))
            ws = rng.choice(16, size=k_w, replace=False)
            yc = np.bitwise_xor.reduce(z_all[:, ws], axis=1)
        x_tr, x_te = x_all[:128], x_all[128:]
        y_tr = yc[:128] ^ (rng.random(128) < 0.10).astype(np.intp)
        y_te = yc[128:]
        res = compositional_predict(x_tr, y_tr, x_te, seed=sid, n_gf2_trials=120)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == y_te).sum())
        sq = float(((res["p"] - y_te) ** 2).sum())
        rec = r["arms"]["compositional_abstraction_engine"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]))

    for r in (d2[0], d2[16], d2[32]):
        sid = int(r["sid"])
        rep = sid - 971500000
        rng = np.random.default_rng(sid)
        ws = rng.choice(16, size=6, replace=False)
        x_all = rng.integers(0, 2, size=(120, 16), dtype=np.intp)
        f1 = x_all[:, ws[0]] ^ x_all[:, ws[1]] ^ x_all[:, ws[2]]
        if rep % 2 == 0:
            yc = f1 ^ (x_all[:, ws[3]] ^ x_all[:, ws[4]])
        else:
            yc = np.where(x_all[:, ws[5]] == 1, f1, x_all[:, ws[3]] & x_all[:, ws[4]])
        x_tr, x_te = x_all[:56], x_all[56:]
        y_tr = yc[:56] ^ (rng.random(56) < 0.10).astype(np.intp)
        y_te = yc[56:]
        res = compositional_predict(x_tr, y_tr, x_te, seed=sid, n_gf2_trials=96)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == y_te).sum())
        sq = float(((res["p"] - y_te) ** 2).sum())
        rec = r["arms"]["compositional_abstraction_engine"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]))

    for r in (wt[0], wt[16], wt[32]):
        sid = int(r["sid"])
        rng = np.random.default_rng(sid)
        ws = rng.choice(32, size=5, replace=False)
        x_all = rng.integers(0, 2, size=(136, 32), dtype=np.intp)
        yc = np.bitwise_xor.reduce(x_all[:, ws], axis=1)
        x_tr, x_te = x_all[:72], x_all[72:]
        y_tr = yc[:72] ^ (rng.random(72) < 0.10).astype(np.intp)
        y_te = yc[72:]
        res = compositional_predict(x_tr, y_tr, x_te, seed=sid, n_gf2_trials=160)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == y_te).sum())
        sq = float(((res["p"] - y_te) ** 2).sum())
        rec = r["arms"]["compositional_abstraction_engine"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]))

    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": 9, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    replay = _cold_replay(raw_dir)
    envs = raw_dir / "envs"
    p4 = _read_gz(envs / "noisy_parity4_gf2.jsonl.gz")
    d2 = _read_gz(envs / "unseen_depth2_comp.jsonl.gz")
    wt = _read_gz(envs / "width_rename_transfer.jsonl.gz")
    sh = _read_gz(envs / "shared_subexpr_stream.jsonl.gz")
    un = _read_gz(envs / "unrelated_control.jsonl.gz")
    sh_flat = [t for r in sh for t in r["tasks"]]
    dw_comb = d2 + wt

    def _sum(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {a: _agg([r["arms"][a] for r in rows]) for a in ARMS}

    def _pdiff(rows: list[dict[str, Any]], a: str, b: str) -> list[float]:
        return _bootstrap_ci(np.array([100.0 * (r["arms"][a]["correct"] - r["arms"][b]["correct"]) / 64.0 for r in rows]))

    paired = {
        "p4_comp_minus_scratch_pp": _pdiff(p4, "compositional_abstraction_engine", "scratch_bma"),
        "dw_comp_minus_scratch_pp": _pdiff(dw_comb, "compositional_abstraction_engine", "scratch_bma"),
        "dw_comp_minus_episodic_pp": _pdiff(dw_comb, "compositional_abstraction_engine", "episodic_retrieval_only"),
        "dw_comp_minus_mlp_pp": _pdiff(dw_comb, "compositional_abstraction_engine", "param_matched_mlp"),
        "sh_comp_minus_scratch_pp": _pdiff(sh_flat, "compositional_abstraction_engine", "scratch_bma"),
        "sh_comp_minus_episodic_pp": _pdiff(sh_flat, "compositional_abstraction_engine", "episodic_retrieval_only"),
        "un_comp_minus_scratch_pp": _pdiff(un, "compositional_abstraction_engine", "scratch_bma"),
    }

    s_p4, s_d2, s_wt, s_sh, s_un = _sum(p4), _sum(d2), _sum(wt), _sum(sh_flat), _sum(un)

    # GAUNTLET Stage 2 on noisy_parity4_gf2 + unseen_depth2_comp
    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    comb_s2 = p4 + d2
    reports = [
        {
            "model_id": a,
            "device": "cpu",
            "case_outcomes": {str(r["sid"]): bool(r["arms"][a]["exact"]) for r in comb_s2},
            "training_metadata": {"seed": 83, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": len(comb_s2), "successful_updates": len(comb_s2)},
        }
        for a in ("compositional_abstraction_engine", "scratch_bma", "episodic_retrieval_only", "param_matched_mlp")
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    c1_pass = (
        s_p4["compositional_abstraction_engine"]["acc"] >= 85.0
        and paired["p4_comp_minus_scratch_pp"][1] > 20.0
    )
    c2_pass = (
        paired["dw_comp_minus_scratch_pp"][1] > 4.0
        and paired["dw_comp_minus_episodic_pp"][1] > 4.0
        and paired["dw_comp_minus_mlp_pp"][1] > 4.0
    )
    c3_pass = (
        paired["sh_comp_minus_scratch_pp"][1] > 6.0
        and paired["sh_comp_minus_episodic_pp"][1] > 4.0
        and paired["un_comp_minus_scratch_pp"][0] >= -1.5
    )
    c4_pass = replay["passed"] and (not s2["has_adapter_error"])
    decision = "ADOPT_COMPOSITIONAL_ABSTRACTIONS" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia83-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_cracks_parity4_and_gf2": bool(c1_pass),
            "c2_compositional_depth_and_width": bool(c2_pass),
            "c3_shared_subexpr_reuse_gain": bool(c3_pass),
            "c4_integrity_and_gauntlet": bool(c4_pass),
        },
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "envs": {
            "noisy_parity4_gf2": s_p4,
            "unseen_depth2_comp": s_d2,
            "width_rename_transfer": s_wt,
            "shared_subexpr_stream": s_sh,
            "unrelated_control": s_un,
        },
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
