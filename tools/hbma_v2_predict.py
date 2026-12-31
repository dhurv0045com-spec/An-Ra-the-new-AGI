"""Standalone worked demos for DIA-74 zero-correlation 6-input retrieval (excluded seeds)."""

from __future__ import annotations

import json

import numpy as np

from experiments.nova.hbma import hierarchical_bma
from experiments.nova.hbma_v2 import active_discover_hier_v2, hierarchical_bma_v2
from tools.study_hbma_v2 import build_zero_corr_world


def _run_case(seed: int, kind: str, noise: float) -> dict[str, object]:
    x96, y96, q64, t64, co = build_zero_corr_world(seed, kind, noise, 96)
    x48, y48 = x96[:48], y96[:48]
    v1 = hierarchical_bma(x96, y96, q64)
    v2 = hierarchical_bma_v2(x96, y96, q64, use_retrieval=True)
    lr = np.random.default_rng(seed + 700)
    ad = active_discover_hier_v2(
        x48,
        y48,
        lambda row, _lr=lr, _c=co, _n=noise: int(_c(row) ^ int(_lr.random() < _n)),
        budget=48,
        allow_repeat=False,
        cand_pool_size=96,
        refresh_every=4,
        use_retrieval=True,
        seed=seed + 23,
        exclude_rows=q64,
    )
    v2_a = hierarchical_bma_v2(ad["final_x"], ad["final_y"], q64, use_retrieval=True)

    def acc(p: np.ndarray) -> float:
        return round(100.0 * float(((p >= 0.5) == t64).mean()), 2)

    return {
        "seed": seed,
        "family": kind,
        "noise": noise,
        "dia73_hier_v1_corr_acc_pct": acc(v1["p"]),
        "dia74_hier_v2_retrieved_acc_pct": acc(v2["p"]),
        "dia74_retrieval_hits": int(v2["retrieval_hits"]),
        "dia74_comp_weight": round(v2["tier_weights"]["comp"], 4),
        "dia74_active96_acc_pct": acc(v2_a["p"]),
        "dia74_active_retrieval_hits": int(v2_a["retrieval_hits"]),
        "repeat_count": int(ad["repeat_count"]),
    }


def main() -> int:
    print(json.dumps({
        "demo": "DIA-74 zero-correlation 6-input demonstrations (excluded from all study panels)",
        "cases": [
            _run_case(889991, "parity6", 0.0),
            _run_case(889992, "xor_gates6", 0.15),
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
