"""Worked standalone demo for DIA-76 `calibrated_meta_bma`, `online_drift_recover`, & `BayesianSkillBank`."""

from __future__ import annotations

import json

import numpy as np

from experiments.nova.continual_hbma import (
    BayesianSkillBank,
    calibrated_meta_bma,
    online_drift_recover,
)
from tools.study_hbma import build_world


def main() -> int:
    # 1. Pure noise calibration & abstention (excluded seed 909991)
    rng = np.random.default_rng(909991)
    x_n, _, q_n, t_n, _ = build_world(909991, "cascade", 0.0, 96)
    y_n = rng.integers(0, 2, size=96, dtype=np.intp)
    r_noise = calibrated_meta_bma(x_n, y_n, q_n, use_retrieval=True)
    demo_noise = {
        "w_null": round(float(r_noise["w_null"]), 4),
        "abstain": bool(r_noise["abstain"]),
        "abstain_at_50": bool(r_noise["abstain_at_50"]),
        "brier": round(float(np.mean((r_noise["p"] - t_n) ** 2)), 4),
    }

    # 2. Online mid-recovery drift detection (excluded seeds 909992/909993)
    x_d, y_b, q_d, t_d, co_b = build_world(909992, "cascade", 0.15, 96)
    _, _, _, _, co_a = build_world(909993, "major_pairs", 0.15, 96)
    lr_a = np.random.default_rng(909992 * 13)
    y_sw = np.concatenate([
        np.array([int(co_a(r) ^ int(lr_a.random() < 0.15)) for r in x_d[:48]], dtype=np.intp),
        y_b[48:],
    ])
    lr_o = np.random.default_rng(909992 * 29)
    rec_d = online_drift_recover(
        x_d, y_sw,
        lambda row: int(co_b(row) ^ int(lr_o.random() < 0.15)),
        budget=32, chunk_size=16, seed=909992, exclude_rows=q_d,
    )
    p_d = calibrated_meta_bma(rec_d["final_x"], rec_d["final_y"], q_d, use_retrieval=False)
    demo_drift = {
        "switched": bool(rec_d["switched"]),
        "detect_at": int(rec_d["detect_at"]),
        "best_split": int(rec_d["best_split"]),
        "final_acc_pct": round(100.0 * float(np.mean((p_d["p"] >= 0.5) == t_d)), 2),
        "final_w_null": round(float(p_d["w_null"]), 4),
    }

    # 3. Bayesian SkillBank A->B->A recall vs A->B->C rejection (excluded seeds 909994..909996)
    xA, yA, qA, tA, _ = build_world(909994, "cascade", 0.15, 96)
    xB, yB, _, _, _ = build_world(909995, "major_pairs", 0.15, 64)
    xC, yC, qC, tC, _ = build_world(909996, "unseen_gated6", 0.15, 32)
    bank = BayesianSkillBank(max_slots=4)
    bank.archive(xA[:64], yA[:64], label="A")
    bank.archive(xB[:64], yB[:64], label="B")
    ret = bank.query_recall(xA[64:96], yA[64:96], qA)
    nov = bank.query_recall(xC, yC, qC)
    fr_ret = calibrated_meta_bma(xA[64:96], yA[64:96], qA, use_retrieval=False)
    demo_bank = {
        "returning": {
            "recalled": bool(ret["recalled"]),
            "slot_label": ret["slot_label"],
            "best_bf": round(float(ret["best_bf"]), 3),
            "fresh_acc_pct": round(100.0 * float(np.mean((fr_ret["p"] >= 0.5) == tA)), 2),
            "bank_acc_pct": round(100.0 * float(np.mean((ret["pred"]["p"] >= 0.5) == tA)), 2),
        },
        "novel": {
            "recalled": bool(nov["recalled"]),
            "best_bf": round(float(nov["best_bf"]), 3),
            "pooled_w_null": round(float(nov["pooled_w_null"]), 4),
            "acc_pct": round(100.0 * float(np.mean((nov["pred"]["p"] >= 0.5) == tC)), 2),
        },
    }

    print(json.dumps({
        "demo_noise_909991": demo_noise,
        "demo_online_drift_909992": demo_drift,
        "demo_skillbank_909994": demo_bank,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
