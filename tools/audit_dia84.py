"""Cold audit, 9-world replay, paired bootstraps, GAUNTLET Stage 2 & DIA84.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.causal_scm import CAUSAL_LEARNERS, BinarySCM, fit_and_eval_causal

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA84.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 84084) -> list[float]:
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
        "int_acc": round(100.0 * sum(float(d["int_acc"]) for d in items) / n, 4),
        "int_brier": round(sum(float(d["int_brier"]) for d in items) / n, 5),
        "parent_f1": round(sum(float(d["parent_f1"]) for d in items) / n, 4),
        "cf_acc": round(100.0 * sum(float(d["cf_acc"]) for d in items) / n, 4),
        "abstain_pct": round(100.0 * sum(int(d["abstained"]) for d in items) / n, 2),
    }


def _cold_replay(raw_dir: Path) -> dict[str, Any]:
    envs = raw_dir / "envs"
    max_diff = 0.0
    for kind in ("confounded_spurious", "mediator_chain", "collider_and_multi_cause"):
        rows = _read_gz(envs / f"{kind}.jsonl.gz")
        for r in (rows[0], rows[16], rows[32]):
            sid = int(r["sid"])
            scm = BinarySCM(sid, kind, d=12)
            xo, yo = scm.sample_obs(128)
            got = fit_and_eval_causal("causal_eig_scm", scm, xo, yo, b_int=32, seed=sid + 17)
            rec = r["arms"]["causal_eig_scm"]
            max_diff = max(
                max_diff,
                abs(got["int_acc"] - rec["int_acc"]),
                abs(got["int_brier"] - rec["int_brier"]),
                abs(got["parent_f1"] - rec["parent_f1"]),
            )
    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": 9, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    replay = _cold_replay(raw_dir)
    envs = raw_dir / "envs"
    cs = _read_gz(envs / "confounded_spurious.jsonl.gz")
    mc = _read_gz(envs / "mediator_chain.jsonl.gz")
    cm = _read_gz(envs / "collider_and_multi_cause.jsonl.gz")
    un = _read_gz(envs / "unidentifiable_obs_only.jsonl.gz")
    tr = _read_gz(envs / "causal_transfer_stream.jsonl.gz")
    comb = cs + mc + cm
    cf_rows = cs + mc

    def _sum(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {lrn: _agg([r["arms"][lrn] for r in rows]) for lrn in CAUSAL_LEARNERS}

    def _pdiff(rows: list[dict[str, Any]], a: str, b: str, key: str = "int_acc") -> list[float]:
        return _bootstrap_ci(np.array([100.0 * (r["arms"][a][key] - r["arms"][b][key]) for r in rows]))

    s_cs, s_mc, s_cm, s_un, s_comb = _sum(cs), _sum(mc), _sum(cm), _sum(un), _sum(comb)
    s_tr = {
        k: _agg([r["arms"][k] for r in tr]) for k in ("no_transfer", "with_transfer")
    }
    cf_eig = 100.0 * float(np.mean([r["arms"]["causal_eig_scm"]["cf_acc"] for r in cf_rows]))
    cf_obs = 100.0 * float(np.mean([r["arms"]["observational_bma"]["cf_acc"] for r in cf_rows]))

    paired = {
        "comb_eig_minus_obs_pp": _pdiff(comb, "causal_eig_scm", "observational_bma"),
        "comb_eig_minus_rand_pp": _pdiff(comb, "causal_eig_scm", "random_int_learner"),
        "cm_eig_minus_pc_pp": _pdiff(cm, "causal_eig_scm", "classical_pc_ate"),
        "tr_gain_f1_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["with_transfer"]["parent_f1"] - r["arms"]["no_transfer"]["parent_f1"]) for r in tr])),
        "tr_gain_acc_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["with_transfer"]["int_acc"] - r["arms"]["no_transfer"]["int_acc"]) for r in tr])),
    }

    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        {
            "model_id": lrn,
            "device": "cpu",
            "case_outcomes": {f"{r['kind']}_{r['sid']}": bool(r["arms"][lrn]["parent_f1"] >= 0.99) for r in comb},
            "training_metadata": {"seed": 84, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": len(comb), "successful_updates": len(comb)},
        }
        for lrn in ("causal_eig_scm", "classical_pc_ate", "random_int_learner", "observational_bma")
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    c1_pass = (
        paired["comb_eig_minus_obs_pp"][1] > 15.0
        and s_comb["causal_eig_scm"]["parent_f1"] >= 0.80
    )
    c2_pass = (
        paired["comb_eig_minus_rand_pp"][1] > 6.0
        and paired["cm_eig_minus_pc_pp"][1] > 3.0
    )
    c3_pass = (
        cf_eig >= 80.0
        and (cf_eig - cf_obs) >= 10.0
        and s_un["causal_eig_scm"]["abstain_pct"] >= 85.0
        and (paired["tr_gain_acc_pp"][1] > 0.0 or paired["tr_gain_f1_pp"][1] > 0.0)
    )
    c4_pass = replay["passed"] and (not s2["has_adapter_error"])
    decision = "ADOPT_CAUSAL_EIG_SCM" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia84-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_beats_observational_under_intervention": bool(c1_pass),
            "c2_beats_random_and_classical_interventions": bool(c2_pass),
            "c3_counterfactual_unidentifiable_and_transfer": bool(c3_pass),
            "c4_integrity_and_gauntlet": bool(c4_pass),
        },
        "cf_identifiable_eig_pct": round(cf_eig, 2),
        "cf_identifiable_obs_pct": round(cf_obs, 2),
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "envs": {
            "confounded_spurious": s_cs,
            "mediator_chain": s_mc,
            "collider_and_multi_cause": s_cm,
            "unidentifiable_obs_only": s_un,
            "combined_144": s_comb,
            "causal_transfer_stream": s_tr,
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
