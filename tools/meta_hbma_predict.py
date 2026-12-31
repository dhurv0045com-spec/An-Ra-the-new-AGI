"""Standalone worked demos for DIA-75 `MetaHierarchicalBMA` (excluded seeds)."""

from __future__ import annotations

import json

import numpy as np

from experiments.nova.meta_hbma import (
    active_discover_meta,
    meta_changepoint_v2,
    meta_hierarchical_bma,
)
from tools.study_hbma import build_world
from tools.study_hbma_v2 import build_zero_corr_world


def main() -> int:
    # 1) Pure noise abstention demo (seed 899991)
    rng = np.random.default_rng(899991)
    xn = rng.integers(0, 2, size=(96, 16), dtype=np.intp)
    yn = rng.integers(0, 2, size=96, dtype=np.intp)
    qn = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    tn = rng.integers(0, 2, size=64, dtype=np.intp)
    rn = meta_hierarchical_bma(xn, yn, qn)
    noise_case = {
        "seed": 899991,
        "case": "pure_noise",
        "w_null": round(rn["w_null"], 4),
        "abstain": bool(rn["abstain"]),
        "brier": round(float(((rn["p"] - tn) ** 2).mean()), 4),
    }

    # 2) Noisy parity6 metacognitive exploration -> lock-on demo (seed 899992)
    xp, yp, qp, tp, cop = build_zero_corr_world(899992, "parity6", 0.15, 96)
    lrp = np.random.default_rng(899992 + 5)
    amp = active_discover_meta(
        xp[:48], yp[:48],
        lambda row, _lr=lrp, _c=cop: int(_c(row) ^ int(_lr.random() < 0.15)),
        budget=48, cand_pool_size=96, refresh_every=4, seed=899992, exclude_rows=qp,
    )
    rmp = meta_hierarchical_bma(amp["final_x"], amp["final_y"], qp)
    parity_case = {
        "seed": 899992,
        "case": "parity6_15pct_meta_active",
        "explore_steps": int(amp["explore_steps"]),
        "eig_steps": int(amp["eig_steps"]),
        "acc_pct": round(100.0 * float(((rmp["p"] >= 0.5) == tp).mean()), 2),
        "w_null_final": round(rmp["w_null"], 4),
        "abstain": bool(rmp["abstain"]),
        "retrieval_hits": int(rmp["retrieval_hits"]),
    }

    # 3) Unmarked cascade -> major_pairs switch at t=48 + active recovery (seed 899993)
    xd, yb, qd, td, cob = build_world(899993, "major_pairs", 0.15, 96)
    _, _, _, _, coa = build_world(899993 + 500000, "cascade", 0.15, 96)
    lra = np.random.default_rng(899993 + 11)
    ya48 = np.array([int(coa(r) ^ int(lra.random() < 0.15)) for r in xd[:48]], dtype=np.intp)
    ysw = np.concatenate([ya48, yb[48:]])
    cp0 = meta_changepoint_v2(xd, ysw, None, use_retrieval=False)
    lrc = np.random.default_rng(899993 + 17)
    amc = active_discover_meta(
        cp0["suffix_x"], cp0["suffix_y"],
        lambda row, _lr=lrc, _c=cob: int(_c(row) ^ int(_lr.random() < 0.15)),
        budget=32, cand_pool_size=96, refresh_every=4, use_retrieval=False, seed=899993, exclude_rows=qd,
    )
    rmc = meta_hierarchical_bma(amc["final_x"], amc["final_y"], qd, use_retrieval=False)
    drift_case = {
        "seed": 899993,
        "case": "cascade_to_major_pairs_15pct_switch",
        "switched_detected": bool(cp0["switched"]),
        "best_split": int(cp0["best_split"]),
        "recovery_acc_pct": round(100.0 * float(((rmc["p"] >= 0.5) == td).mean()), 2),
        "w_null_final": round(rmc["w_null"], 4),
    }

    print(json.dumps({
        "demo": "DIA-75 worked demos (excluded from all study panels)",
        "cases": [noise_case, parity_case, drift_case],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
