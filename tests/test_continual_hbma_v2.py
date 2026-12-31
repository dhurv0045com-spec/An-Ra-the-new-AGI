"""Unit tests for DIA-77 `experiments/nova/continual_hbma_v2.py`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.nova.continual_hbma_v2 import (
    V2_CP_P_SWITCH,
    V2_CP_SPLITS,
    BayesianSkillBankV2,
    online_drift_recover_v2,
)
from tools.study_hbma import build_world


def test_online_drift_recover_v2_clean_switch_and_stable() -> None:
    x96, y_b, q64, t64, co_b = build_world(910101, "cascade", 0.0, 96)
    _, _, _, _, co_a = build_world(910102, "major_pairs", 0.0, 96)
    y_a48 = np.array([int(co_a(r)) for r in x96[:48]], dtype=np.intp)
    y_sw = np.concatenate([y_a48, y_b[48:]])

    r_st = online_drift_recover_v2(x96, y_b, co_b, budget=32, seed=910101, exclude_rows=q64)
    assert r_st["switched"] is False
    assert r_st["repeat_count"] == 0
    assert r_st["queries_used"] == 32
    assert len({tuple(r.tolist()) for r in r_st["hist_x"]} & {tuple(r.tolist()) for r in q64}) == 0

    r_sw = online_drift_recover_v2(x96, y_sw, co_b, budget=32, seed=910101, exclude_rows=q64)
    assert r_sw["switched"] is True
    assert r_sw["best_split"] in V2_CP_SPLITS
    assert r_sw["detect_at"] in (96, 112, 128)
    assert V2_CP_P_SWITCH == 0.14
    assert r_sw["repeat_count"] == 0
    assert len(t64) == 64


def test_skillbank_v2_validation() -> None:
    with pytest.raises(ValueError):
        BayesianSkillBankV2(rollback_max_w_null=0.0)
    with pytest.raises(ValueError):
        BayesianSkillBankV2(gate_thresh=1.0)
    bank = BayesianSkillBankV2()
    x, y, q64, _, co = build_world(910201, "novel", 0.0, 32)
    with pytest.raises(ValueError):
        bank.self_correcting_active_episode(x, y, co, q64, budget=-1)
    with pytest.raises(ValueError):
        bank.self_correcting_active_episode(x, y, co, q64, mid_check=-1)


def test_skillbank_v2_returning_recall_and_determinism() -> None:
    xA, yA, qA, tA, coA = build_world(910301, "cascade", 0.0, 96)
    xB, yB, _, _, _ = build_world(910302, "major_pairs", 0.0, 64)

    def _run() -> dict:
        bank = BayesianSkillBankV2(max_slots=4)
        bank.archive(xA[:64], yA[:64], label="A")
        bank.archive(xB[:64], yB[:64], label="B")
        return bank.self_correcting_active_episode(
            xA[64:96], yA[64:96], coA, qA,
            budget=32, mid_check=16, seed=910309, exclude_rows=qA,
        )

    r1 = _run()
    r2 = _run()
    assert r1["initial_recalled"] is True
    assert r1["final_recalled"] is True
    assert r1["rolled_back"] is False
    assert r1["slot_label"] == "A"
    assert r1["repeat_count"] == 0
    assert r1["queries_used"] == 32
    assert math.isfinite(r1["verify_bf"])
    assert np.allclose(r1["final"]["p"], r2["final"]["p"], atol=0.0, rtol=0.0)
    acc = float(np.mean((r1["final"]["p"] >= 0.5).astype(np.intp) == tA))
    assert acc >= 0.90


def test_skillbank_v2_rejects_novel_rule() -> None:
    xA, yA, _, _, _ = build_world(910401, "cascade", 0.0, 64)
    xB, yB, _, _, _ = build_world(910402, "major_pairs", 0.0, 64)
    xC, yC, qC, _, coC = build_world(910403, "unseen_gated6", 0.0, 32)
    bank = BayesianSkillBankV2(max_slots=4)
    bank.archive(xA, yA, label="A")
    bank.archive(xB, yB, label="B")
    res = bank.self_correcting_active_episode(
        xC, yC, coC, qC, budget=32, mid_check=16, seed=910409, exclude_rows=qC
    )
    assert res["initial_recalled"] is False
    assert res["final_recalled"] is False
    assert res["slot_id"] == -1


def test_skillbank_v2_forced_false_recall_rolls_back() -> None:
    """Deliberately force an initial wrong recall (tau=-100) and verify Step D un-pools it."""
    xA, yA, _, _, _ = build_world(910501, "cascade", 0.0, 64)
    xC, yC, qC, _, coC = build_world(910502, "unseen_gated6", 0.0, 32)
    bank = BayesianSkillBankV2(
        max_slots=4,
        tau_recall=-100.0,
        max_w_null_pool=1.0,
        rollback_tau=1.0,
        rollback_max_w_null=0.25,
    )
    bank.archive(xA, yA, label="WRONG_A")
    res = bank.self_correcting_active_episode(
        xC, yC, coC, qC, budget=32, mid_check=16, seed=910509, exclude_rows=qC
    )
    assert res["initial_recalled"] is True
    assert res["rolled_back"] is True
    assert res["final_recalled"] is False
    assert res["slot_label"] == ""


def test_skillbank_v2_archive_after_keeps_slot_bounds() -> None:
    bank = BayesianSkillBankV2(max_slots=2)
    for i in range(3):
        x, y, q, _, co = build_world(910600 + i, "novel", 0.0, 24)
        bank.self_correcting_active_episode(
            x, y, co, q, budget=8, mid_check=4, seed=910600 + i,
            exclude_rows=q, archive_after=True, label=f"E{i}", max_rows=32,
        )
        assert len(bank) <= 2
