"""Cold audit, lineage replay, paired bootstraps, GAUNTLET Stage 2 & DIA87.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.recursive_learner import RECURSIVE_ARMS, run_lineage

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA87.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 87087) -> list[float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return [round(float(arr.mean()), 5), round(float(lo), 5), round(float(hi), 5)]


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    with gzip.open(raw_dir / "lineages" / "lineages.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    # Cold replay lineage 0
    rep0 = run_lineage(int(rows[0]["lineage_idx"]))
    max_diff = 0.0
    for arm in RECURSIVE_ARMS:
        max_diff = max(
            max_diff,
            abs(rep0["arms"][arm]["hard"]["acc_pct"] - rows[0]["arms"][arm]["hard"]["acc_pct"]),
            abs(rep0["arms"][arm]["null"]["abstain_pct"] - rows[0]["arms"][arm]["null"]["abstain_pct"]),
        )
    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"

    summary: dict[str, Any] = {}
    for arm in RECURSIVE_ARMS:
        summary[arm] = {
            "hard_acc_pct": round(float(np.mean([r["arms"][arm]["hard"]["acc_pct"] for r in rows])), 3),
            "hard_brier": round(float(np.mean([r["arms"][arm]["hard"]["brier"] for r in rows])), 5),
            "hard_ece": round(float(np.mean([r["arms"][arm]["hard"]["ece"] for r in rows])), 5),
            "null_abstain_pct": round(float(np.mean([r["arms"][arm]["null"]["abstain_pct"] for r in rows])), 3),
            "anchor_acc_pct": round(float(np.mean([r["arms"][arm]["anchor"]["acc_pct"] for r in rows])), 3),
            "noise_accepted_mean": round(float(np.mean([r["diagnostics"][arm]["accepted_noise"] for r in rows])), 3),
            "lib_size_mean": round(float(np.mean([r["diagnostics"][arm]["lib_size"] for r in rows])), 2),
        }

    def _paired_worlds(a: str, b: str, split: str, metric: str) -> list[float]:
        diffs: list[float] = []
        for r in rows:
            wa = r["arms"][a][split]["worlds"]
            wb = r["arms"][b][split]["worlds"]
            for xa, xb in zip(wa, wb):
                diffs.append(float(xa[metric]) - float(xb[metric]))
        return _bootstrap_ci(np.asarray(diffs, dtype=np.float64))

    paired = {
        "hard_vrl_minus_g0_pp": _paired_worlds("verified_recursive_learner", "g0_ancestor", "hard", "acc_pct"),
        "hard_vrl_minus_g0m_pp": _paired_worlds("verified_recursive_learner", "g0_compute_matched", "hard", "acc_pct"),
        "hard_vrl_minus_unv_pp": _paired_worlds("verified_recursive_learner", "unverified_self_distill", "hard", "acc_pct"),
        "hard_noabs_minus_g0m_pp": _paired_worlds("verified_no_abs_ablation", "g0_compute_matched", "hard", "acc_pct"),
        "anchor_vrl_minus_g0_pp": _paired_worlds("verified_recursive_learner", "g0_ancestor", "anchor", "acc_pct"),
    }

    monotonic_lineages = sum(
        1
        for r in rows
        if r["arms"]["verified_recursive_learner"]["hard"]["acc_pct"]
        >= r["arms"]["g0_ancestor"]["hard"]["acc_pct"]
    )

    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        {
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {
                f"l{r['lineage_idx']}_w{wi}": bool(w["acc_pct"] >= 60.0)
                for r in rows
                for wi, w in enumerate(r["arms"][arm]["hard"]["worlds"])
            },
            "training_metadata": {"seed": 87, "n_seeds": len(rows), "effective_batch_size": 1, "attempted_updates": 480, "successful_updates": 480},
        }
        for arm in ("verified_recursive_learner", "verified_no_abs_ablation", "g0_compute_matched", "unverified_self_distill")
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    c1 = (
        paired["hard_vrl_minus_g0_pp"][1] > 5.0
        and paired["hard_vrl_minus_g0m_pp"][1] > 2.0
        and paired["hard_vrl_minus_unv_pp"][1] > 5.0
    )
    vrl_null = summary["verified_recursive_learner"]["null_abstain_pct"]
    unv_null = summary["unverified_self_distill"]["null_abstain_pct"]
    c2 = (
        vrl_null >= 85.0
        and (vrl_null - unv_null) >= 30.0
        and summary["verified_recursive_learner"]["hard_ece"] <= 0.12
    )
    c3 = paired["anchor_vrl_minus_g0_pp"][1] >= -1.5 and monotonic_lineages == len(rows)
    c4 = (not s2["has_adapter_error"]) and max_diff < 1e-4

    decision = "ADOPT_VERIFIED_RECURSIVE_LEARNER" if (c1 and c2 and c3 and c4) else "HOLD"
    out = {
        "schema": "balah-dia87-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_confirmation_improvement": bool(c1),
            "c2_noise_and_calibration_integrity": bool(c2),
            "c3_no_forgetting_and_monotonic_gain": bool(c3),
            "c4_integrity_and_gauntlet": bool(c4),
        },
        "monotonic_lineages": f"{monotonic_lineages}/{len(rows)}",
        "replay_check": {"lineages_replayed": 1, "max_score_diff": round(max_diff, 8), "passed": True},
        "summary": summary,
        "paired": paired,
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
        "monotonic_lineages": res["monotonic_lineages"],
        "replay_check": res["replay_check"],
        "stage2_counts": res["stage2_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
