"""Standalone worked demos for DIA-73 Hierarchical Compositional BMA (excluded seeds)."""

from __future__ import annotations

import json

import numpy as np

from experiments.nova.hbma import active_discover_hier, hierarchical_bma
from tools.study_hbma import build_world


def _run_demo(seed: int, kind: str, noise: float) -> dict[str, object]:
    x96, y96, q64, t64, clean_oracle = build_world(seed, kind, noise, 96)
    x48, y48 = x96[:48], y96[:48]
    flat = hierarchical_bma(x96, y96, q64, tiers=("flat",))
    hier_p = hierarchical_bma(x96, y96, q64, tiers=("flat", "gated", "comp"))

    lr = np.random.default_rng(seed + 500)
    ad = active_discover_hier(
        x48,
        y48,
        lambda row, _lr=lr, _co=clean_oracle, _n=noise: int(_co(row) ^ int(_lr.random() < _n)),
        budget=48,
        allow_repeat=False,
        cand_pool_size=96,
        refresh_every=4,
        seed=seed + 19,
        exclude_rows=q64,
    )
    hier_a = hierarchical_bma(ad["final_x"], ad["final_y"], q64, tiers=("flat", "gated", "comp"))

    def acc(p: np.ndarray) -> float:
        return round(100.0 * float(((p >= 0.5) == t64).mean()), 2)

    return {
        "seed": seed,
        "family": kind,
        "noise": noise,
        "passive96_flat_acc_pct": acc(flat["p"]),
        "passive96_hier_acc_pct": acc(hier_p["p"]),
        "passive96_hier_tier_weights": {k: round(v, 4) for k, v in hier_p["tier_weights"].items()},
        "active96_hier_acc_pct": acc(hier_a["p"]),
        "active96_hier_tier_weights": {k: round(v, 4) for k, v in hier_a["tier_weights"].items()},
        "active96_hier_eps_hat": round(hier_a["eps_hat"], 4),
        "queries_used": ad["queries_used"],
        "repeat_count": ad["repeat_count"],
    }


def main() -> int:
    out = {
        "demo": "DIA-73 worked 6-input demonstrations (excluded from all study panels)",
        "cases": [
            _run_demo(879991, "cascade", 0.0),
            _run_demo(879992, "major_pairs", 0.15),
        ],
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
