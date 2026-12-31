"""Cold audit, paired bootstraps, GAUNTLET Stage 2 & DIA88.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.cross_domain import (
    CROSS_ARMS,
    CROSS_DOMAINS,
    CROSS_DOMAINS_HELDOUT,
    CROSS_DOMAINS_SOURCE,
    evaluate_world,
    make_domain_world,
)

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA88.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 88088) -> list[float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return [round(float(arr.mean()), 5), round(float(lo), 5), round(float(hi), 5)]


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    prior = np.asarray(json.loads((raw_dir / "shared_prior.json").read_text(encoding="utf-8"))["group_scales"], dtype=np.float64)
    with gzip.open(raw_dir / "worlds.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    # Cold replay 6 worlds (1 per domain)
    max_diff = 0.0
    for dom in CROSS_DOMAINS:
        r0 = next(r for r in rows if r["domain"] == dom)
        w0 = make_domain_world(dom, int(r0["seed"]))
        got = evaluate_world(w0, "janus_shared_core", shared_prior=prior)["score"]
        max_diff = max(max_diff, abs(got - r0["arms"]["janus_shared_core"]["score"]))
    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"

    by_domain: dict[str, dict[str, float]] = {}
    for dom in CROSS_DOMAINS:
        sub = [r for r in rows if r["domain"] == dom]
        by_domain[dom] = {
            arm: round(float(np.mean([r["arms"][arm]["score"] for r in sub])), 3)
            for arm in CROSS_ARMS
        }

    src_rows = [r for r in rows if r["domain"] in CROSS_DOMAINS_SOURCE]
    ho_rows = [r for r in rows if r["domain"] in CROSS_DOMAINS_HELDOUT]

    def _p(subset: list[dict[str, Any]], a: str, b: str) -> list[float]:
        return _bootstrap_ci(np.array([r["arms"][a]["score"] - r["arms"][b]["score"] for r in subset]))

    paired = {
        "src_shared_minus_mlp": _p(src_rows, "janus_shared_core", "mlp_scratch"),
        "src_shared_minus_knn": _p(src_rows, "janus_shared_core", "knn_memory"),
        "ho_shared_minus_mlp": _p(ho_rows, "janus_shared_core", "mlp_scratch"),
        "ho_shared_minus_mean": _p(ho_rows, "janus_shared_core", "mean_baseline"),
        "ho_shared_minus_notransfer": _p(ho_rows, "janus_shared_core", "janus_no_transfer_ablation"),
    }

    max_ho_reg = min(
        by_domain[dom]["janus_shared_core"] - by_domain[dom]["janus_no_transfer_ablation"]
        for dom in CROSS_DOMAINS_HELDOUT
    )

    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        {
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {f"{r['domain']}_{r['seed']}": bool(r["arms"][arm]["score"] >= 60.0) for r in rows},
            "training_metadata": {"seed": 88, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": len(rows), "successful_updates": len(rows)},
        }
        for arm in ("janus_shared_core", "janus_no_transfer_ablation", "mlp_scratch", "knn_memory")
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    c1 = paired["src_shared_minus_mlp"][1] > 5.0 and paired["src_shared_minus_knn"][1] > 10.0
    c2 = paired["ho_shared_minus_mlp"][1] > 5.0 and paired["ho_shared_minus_mean"][1] > 15.0
    c3 = paired["ho_shared_minus_notransfer"][0] >= 0.5 and max_ho_reg >= -2.0
    c4 = (not s2["has_adapter_error"]) and max_diff < 1e-4

    decision = "ADOPT_CROSS_DOMAIN_CORE" if (c1 and c2 and c3 and c4) else "HOLD"
    out = {
        "schema": "balah-dia88-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_source_domain_dominance": bool(c1),
            "c2_heldout_generalization": bool(c2),
            "c3_positive_transfer_ablation": bool(c3),
            "c4_integrity_and_gauntlet": bool(c4),
        },
        "shared_prior": [round(float(v), 5) for v in prior],
        "by_domain": by_domain,
        "paired": paired,
        "max_heldout_regression_vs_notransfer": round(float(max_ho_reg), 3),
        "replay_check": {"worlds_replayed": len(CROSS_DOMAINS), "max_score_diff": round(max_diff, 8), "passed": True},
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
        "by_domain": res["by_domain"],
        "paired": res["paired"],
        "stage2_counts": res["stage2_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
