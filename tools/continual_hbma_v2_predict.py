"""Worked standalone demo for DIA-77 `online_drift_recover_v2` & `BayesianSkillBankV2`."""

from __future__ import annotations

import json

import numpy as np

from experiments.nova.continual_hbma import calibrated_meta_bma
from experiments.nova.continual_hbma_v2 import (
    BayesianSkillBankV2,
    online_drift_recover_v2,
)
from tools.study_hbma import build_world


def main() -> int:
    # 1. Pure Bernoulli(0.5) noise calibration (excluded seed 919991)
    rng = np.random.default_rng(919991)
    x_n, _, q_n, _, _ = build_world(919991, "cascade", 0.0, 96)
    y_n = rng.integers(0, 2, size=96, dtype=np.intp)
    t_n = rng.integers(0, 2, size=64, dtype=np.intp)
    rn = calibrated_meta_bma(x_n, y_n, q_n, use_retrieval=True)
    demo_noise = {
        "w_null": round(float(rn["w_null"]), 4),
        "abstain": bool(rn["abstain"]),
        "acc_pct": round(100.0 * float(np.mean((rn["p"] >= 0.5) == t_n)), 2),
        "brier": round(float(np.mean((rn["p"] - t_n) ** 2)), 4),
    }

    # 2. Online drift recovery V2 (excluded seeds 919992/919993)
    x_d, y_b, q_d, t_d, co_b = build_world(919992, "cascade", 0.15, 96)
    _, _, _, _, co_a = build_world(919993, "major_pairs", 0.15, 96)
    lr_a = np.random.default_rng(919992 * 13)
    y_sw = np.concatenate([
        np.array([int(co_a(r) ^ int(lr_a.random() < 0.15)) for r in x_d[:48]], dtype=np.intp),
        y_b[48:],
    ])
    lr_o = np.random.default_rng(919992 * 29)
    rd = online_drift_recover_v2(
        x_d, y_sw,
        lambda row: int(co_b(row) ^ int(lr_o.random() < 0.15)),
        budget=32, chunk_size=16, seed=919992, exclude_rows=q_d,
    )
    pd = calibrated_meta_bma(rd["final_x"], rd["final_y"], q_d, use_retrieval=False)
    demo_drift = {
        "switched": bool(rd["switched"]),
        "detect_at": int(rd["detect_at"]),
        "best_split": int(rd["best_split"]),
        "final_acc_pct": round(100.0 * float(np.mean((pd["p"] >= 0.5) == t_d)), 2),
    }

    # 3. BayesianSkillBankV2 A->B->A recall vs A->B->C rejection (excluded seeds 919994..919996)
    xA, yA, qA, tA, coA = build_world(919994, "unseen_gated6", 0.15, 96)
    xB, yB, _, _, _ = build_world(919995, "major_pairs", 0.15, 64)
    xC, yC, qC, tC, coC = build_world(919996, "cascade", 0.15, 32)
    bank = BayesianSkillBankV2(max_slots=4)
    bank.archive(xA[:64], yA[:64], label="A")
    bank.archive(xB[:64], yB[:64], label="B")
    lr_r = np.random.default_rng(919994 * 31)
    lr_c = np.random.default_rng(919996 * 31)
    er = bank.self_correcting_active_episode(
        xA[64:96], yA[64:96],
        lambda row: int(coA(row) ^ int(lr_r.random() < 0.15)),
        qA, budget=32, mid_check=16, seed=919994, exclude_rows=qA,
    )
    en = bank.self_correcting_active_episode(
        xC, yC,
        lambda row: int(coC(row) ^ int(lr_c.random() < 0.15)),
        qC, budget=32, mid_check=16, seed=919996, exclude_rows=qC,
    )
    demo_bank = {
        "returning": {
            "initial_recalled": bool(er["initial_recalled"]),
            "late_recalled": bool(er["late_recalled"]),
            "rolled_back": bool(er["rolled_back"]),
            "final_recalled": bool(er["final_recalled"]),
            "slot_label": er["slot_label"],
            "final_acc_pct": round(100.0 * float(np.mean((er["final"]["p"] >= 0.5) == tA)), 2),
        },
        "novel": {
            "initial_recalled": bool(en["initial_recalled"]),
            "late_recalled": bool(en["late_recalled"]),
            "rolled_back": bool(en["rolled_back"]),
            "final_recalled": bool(en["final_recalled"]),
            "final_acc_pct": round(100.0 * float(np.mean((en["final"]["p"] >= 0.5) == tC)), 2),
        },
    }
    print(json.dumps({
        "demo_bernoulli_919991": demo_noise,
        "demo_online_drift_v2_919992": demo_drift,
        "demo_skillbank_v2_919994": demo_bank,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
