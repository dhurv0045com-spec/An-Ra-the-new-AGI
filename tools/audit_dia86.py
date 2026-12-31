"""Cold audit, 9-world replay, paired bootstraps, GAUNTLET Stage 2 & DIA86.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.temporal_world_model import (
    TEMP_ARMS,
    eval_delayed_control,
    eval_key_door_planning,
    eval_pomdp_agent,
    eval_switching_dynamics,
)

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA86.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 86086) -> list[float]:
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


def _cold_replay(raw_dir: Path) -> dict[str, Any]:
    envs = raw_dir / "envs"
    p_rows = _read_gz(envs / "hidden_state_pomdp.jsonl.gz")
    d_rows = _read_gz(envs / "delayed_consequence_control.jsonl.gz")
    k_rows = _read_gz(envs / "key_door_planning_world.jsonl.gz")
    max_diff = 0.0
    for r in (p_rows[0], p_rows[8], p_rows[16]):
        got = eval_pomdp_agent("latent_world_model_planner", int(r["sid"]))["success_pct"]
        max_diff = max(max_diff, abs(got - r["arms"]["latent_world_model_planner"]["success_pct"]))
    for r in (d_rows[0], d_rows[8], d_rows[16]):
        got = eval_delayed_control("latent_world_model_planner", int(r["sid"]))["return_pct"]
        max_diff = max(max_diff, abs(got - r["arms"]["latent_world_model_planner"]["return_pct"]))
    for r in (k_rows[0], k_rows[8], k_rows[16]):
        got = eval_key_door_planning("latent_world_model_planner", int(r["sid"]))["success_pct"]
        max_diff = max(max_diff, abs(got - r["arms"]["latent_world_model_planner"]["success_pct"]))
    # Quick replay sanity on switching dynamics
    s_rows = _read_gz(envs / "switching_dynamics_world.jsonl.gz")
    got_s = eval_switching_dynamics("latent_world_model_planner", int(s_rows[0]["sid"]))["mse_1step"]
    max_diff = max(max_diff, abs(got_s - s_rows[0]["arms"]["latent_world_model_planner"]["mse_1step"]))
    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": 10, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    replay = _cold_replay(raw_dir)
    envs = raw_dir / "envs"
    p_rows = _read_gz(envs / "hidden_state_pomdp.jsonl.gz")
    d_rows = _read_gz(envs / "delayed_consequence_control.jsonl.gz")
    s_rows = _read_gz(envs / "switching_dynamics_world.jsonl.gz")
    k_rows = _read_gz(envs / "key_door_planning_world.jsonl.gz")
    pk_comb = p_rows + k_rows

    pomdp_sum = {a: {"success_pct": round(float(np.mean([r["arms"][a]["success_pct"] for r in p_rows])), 2)} for a in TEMP_ARMS}
    delay_sum = {a: {"return_pct": round(float(np.mean([r["arms"][a]["return_pct"] for r in d_rows])), 2)} for a in TEMP_ARMS}
    kd_sum = {a: {"success_pct": round(float(np.mean([r["arms"][a]["success_pct"] for r in k_rows])), 2)} for a in TEMP_ARMS}
    sw_sum = {
        a: {
            "mse_1step": round(float(np.mean([r["arms"][a]["mse_1step"] for r in s_rows])), 5),
            "mse_4step": round(float(np.mean([r["arms"][a]["mse_4step"] for r in s_rows])), 5),
        }
        for a in TEMP_ARMS
    }

    def _mse_red(base: str, key: str) -> list[float]:
        diffs = np.array([
            100.0 * (r["arms"][base][key] - r["arms"]["latent_world_model_planner"][key]) / max(r["arms"][base][key], 1e-6)
            for r in s_rows
        ])
        return _bootstrap_ci(diffs)

    paired = {
        "pk_wm_minus_reactive_pp": _bootstrap_ci(np.array([r["arms"]["latent_world_model_planner"]["success_pct"] - r["arms"]["reactive_mlp"]["success_pct"] for r in pk_comb])),
        "pk_wm_minus_gru_pp": _bootstrap_ci(np.array([r["arms"]["latent_world_model_planner"]["success_pct"] - r["arms"]["gru_recurrent"]["success_pct"] for r in pk_comb])),
        "del_wm_minus_reactive_pp": _bootstrap_ci(np.array([r["arms"]["latent_world_model_planner"]["return_pct"] - r["arms"]["reactive_mlp"]["return_pct"] for r in d_rows])),
        "del_wm_minus_tr_pp": _bootstrap_ci(np.array([r["arms"]["latent_world_model_planner"]["return_pct"] - r["arms"]["causal_transformer"]["return_pct"] for r in d_rows])),
        "sw_mse1_red_vs_gru_pct": _mse_red("gru_recurrent", "mse_1step"),
        "sw_mse4_red_vs_gru_pct": _mse_red("gru_recurrent", "mse_4step"),
        "sw_mse1_red_vs_tr_pct": _mse_red("causal_transformer", "mse_1step"),
        "sw_mse4_red_vs_tr_pct": _mse_red("causal_transformer", "mse_4step"),
    }

    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        {
            "model_id": a,
            "device": "cpu",
            "case_outcomes": {f"{r['env']}_{r['sid']}": bool(r["arms"][a]["success_pct"] >= 50.0) for r in pk_comb},
            "training_metadata": {"seed": 86, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": len(pk_comb), "successful_updates": len(pk_comb)},
        }
        for a in ("latent_world_model_planner", "causal_transformer", "gru_recurrent", "reactive_mlp")
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    c1_pass = paired["pk_wm_minus_reactive_pp"][1] > 20.0 and paired["pk_wm_minus_gru_pp"][1] > 5.0
    c2_pass = paired["del_wm_minus_reactive_pp"][1] > 15.0 and paired["del_wm_minus_tr_pp"][1] > 3.0
    c3_pass = (
        paired["sw_mse1_red_vs_gru_pct"][1] > 15.0
        and paired["sw_mse4_red_vs_gru_pct"][1] > 15.0
        and paired["sw_mse1_red_vs_tr_pct"][1] > 15.0
        and paired["sw_mse4_red_vs_tr_pct"][1] > 15.0
    )
    c4_pass = replay["passed"] and (not s2["has_adapter_error"])
    decision = "ADOPT_TEMPORAL_WORLD_MODEL" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia86-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_pomdp_and_planning_dominance": bool(c1_pass),
            "c2_delayed_consequence_return": bool(c2_pass),
            "c3_switching_dynamics_recovery": bool(c3_pass),
            "c4_integrity_and_gauntlet": bool(c4_pass),
        },
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "envs": {
            "hidden_state_pomdp": pomdp_sum,
            "delayed_consequence_control": delay_sum,
            "switching_dynamics_world": sw_sum,
            "key_door_planning_world": kd_sum,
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
