"""Unit tests for DIA-76 `experiments/nova/continual_hbma.py`."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.nova.continual_hbma import (
    DEFAULT_ABSTAIN_THRESH,
    BayesianSkillBank,
    calibrated_meta_bma,
    online_drift_recover,
)
from experiments.nova.meta_hbma import meta_hierarchical_bma
from tools.study_hbma import _draw_disjoint_rows, build_world


def test_calibrated_meta_bma_matches_base_and_decouples_abstain() -> None:
    x, y, q64, _, _ = build_world(900101, "cascade", 0.15, 64)
    base = meta_hierarchical_bma(x, y, q64, null_prior=0.50, use_retrieval=False)
    cal = calibrated_meta_bma(
        x, y, q64, null_prior=0.50, abstain_thresh=0.75, use_retrieval=False
    )
    assert np.allclose(cal["p"], base["p"], atol=0.0, rtol=0.0)
    assert cal["w_null"] == base["w_null"]
    assert cal["log_marginal"] == base["log_marginal"]
    assert cal["abstain_thresh"] == DEFAULT_ABSTAIN_THRESH
    assert cal["abstain_at_50"] == bool(base["w_null"] > 0.50)
    assert cal["abstain"] == bool(base["w_null"] > 0.75)

    # Raising abstain_thresh above w_null disables abstention without altering p.
    hi_thr = min(0.9999, max(0.01, float(base["w_null"]) + 0.01))
    cal_hi = calibrated_meta_bma(x, y, q64, abstain_thresh=hi_thr, use_retrieval=False)
    assert not cal_hi["abstain"]
    assert np.allclose(cal_hi["p"], base["p"], atol=0.0, rtol=0.0)


def test_calibrated_meta_bma_validates_abstain_thresh() -> None:
    x, y, q64, _, _ = build_world(900102, "novel", 0.0, 24)
    with pytest.raises(ValueError):
        calibrated_meta_bma(x, y, q64, abstain_thresh=0.0)
    with pytest.raises(ValueError):
        calibrated_meta_bma(x, y, q64, abstain_thresh=1.0)


def test_calibrated_meta_bma_abstains_on_pure_noise() -> None:
    rng = np.random.default_rng(900103)
    x, _, q64, _, _ = build_world(900103, "cascade", 0.0, 96)
    y_sh = rng.integers(0, 2, size=96, dtype=np.intp)
    cal = calibrated_meta_bma(x, y_sh, q64, abstain_thresh=0.75, use_retrieval=False)
    assert cal["w_null"] > 0.50
    assert cal["abstain_at_50"] is True


def test_online_drift_recover_no_repeats_and_no_query_leakage() -> None:
    x, y, q64, _, co = build_world(900201, "cascade", 0.0, 96)
    res = online_drift_recover(
        x, y, co, budget=32, chunk_size=16, seed=900201, exclude_rows=q64
    )
    assert res["queries_used"] == 32
    assert res["repeat_count"] == 0
    hist_set = {tuple(r.tolist()) for r in res["hist_x"]}
    q_set = {tuple(r.tolist()) for r in q64}
    assert len(hist_set) == len(res["hist_x"])
    assert len(hist_set & q_set) == 0
    assert res["switched"] is False


def test_online_drift_recover_detects_clean_switch_mid_recovery() -> None:
    x96, y_b, q64, t64, co_b = build_world(900202, "cascade", 0.0, 96)
    _, _, _, _, co_a = build_world(900203, "major_pairs", 0.0, 96)
    y_a48 = np.array([int(co_a(r)) for r in x96[:48]], dtype=np.intp)
    y_sw = np.concatenate([y_a48, y_b[48:]])
    res = online_drift_recover(
        x96, y_sw, co_b, budget=32, chunk_size=16, seed=900202, exclude_rows=q64
    )
    assert res["switched"] is True
    assert 16 <= res["best_split"] <= 112
    assert res["detect_at"] in (96, 112, 128)
    pred = calibrated_meta_bma(res["final_x"], res["final_y"], q64, use_retrieval=False)
    acc = float(np.mean((pred["p"] >= 0.5).astype(np.intp) == t64))
    assert acc >= 0.80


def test_online_drift_recover_validates_args() -> None:
    x, y, _, _, co = build_world(900204, "novel", 0.0, 32)
    with pytest.raises(ValueError):
        online_drift_recover(x, y, co, budget=-1)
    with pytest.raises(ValueError):
        online_drift_recover(x, y, co, chunk_size=0)


def test_skillbank_lru_eviction_and_bounds() -> None:
    bank = BayesianSkillBank(max_slots=2)
    for i in range(4):
        x, y, _, _, _ = build_world(900300 + i, "novel", 0.0, 32)
        bank.archive(x, y, label=f"S{i}", max_rows=24)
        assert len(bank) <= 2
        assert len(bank.slots[-1].x) == 24
    labels = [s.label for s in bank.slots]
    assert labels == ["S2", "S3"]


def test_skillbank_validation() -> None:
    with pytest.raises(ValueError):
        BayesianSkillBank(max_slots=0)
    with pytest.raises(ValueError):
        BayesianSkillBank(max_w_null_pool=0.0)
    with pytest.raises(ValueError):
        BayesianSkillBank(null_prior=1.0)
    with pytest.raises(ValueError):
        BayesianSkillBank(abstain_thresh=0.0)


def test_skillbank_recalls_returning_skill_and_rejects_unrelated_rule() -> None:
    xA, yA, qA, tA, _ = build_world(900401, "cascade", 0.0, 96)
    xB, yB, _, _, _ = build_world(900402, "major_pairs", 0.0, 64)
    xC, yC, qC, _, _ = build_world(900403, "unseen_gated6", 0.0, 32)

    bank = BayesianSkillBank(max_slots=4, tau_recall=3.0, max_w_null_pool=0.25)
    bank.archive(xA[:64], yA[:64], label="A")
    bank.archive(xB[:64], yB[:64], label="B")

    rec_ret = bank.query_recall(xA[64:96], yA[64:96], qA)
    assert rec_ret["recalled"] is True
    assert rec_ret["slot_label"] == "A"
    assert rec_ret["pooled_w_null"] < 0.25
    acc_ret = float(np.mean((rec_ret["pred"]["p"] >= 0.5).astype(np.intp) == tA))
    assert acc_ret >= 0.90

    rec_nov = bank.query_recall(xC, yC, qC)
    assert rec_nov["recalled"] is False
    assert rec_nov["slot_id"] == -1


def test_skillbank_structured_guard_blocks_pure_noise_pooling() -> None:
    rng = np.random.default_rng(900501)
    x_all = _draw_disjoint_rows(rng, 160, set())
    y_mem = rng.integers(0, 2, size=64, dtype=np.intp)
    y_cur = rng.integers(0, 2, size=32, dtype=np.intp)

    bank = BayesianSkillBank(max_slots=4, tau_recall=3.0, max_w_null_pool=0.25)
    bank.archive(x_all[:64], y_mem, label="NOISE")

    rec_safe = bank.query_recall(x_all[64:96], y_cur, x_all[96:], naive_pool=False)
    assert rec_safe["recalled"] is False
    assert rec_safe["pooled_w_null"] > 0.25

    # Verify naive_pool ablation actually computes positive null-pooling BF on pure noise
    rec_naive = bank.query_recall(x_all[64:96], y_cur, x_all[96:], naive_pool=True, naive_tau=0.0)
    assert rec_naive["best_bf"] > 0.0
    assert rec_naive["recalled"] is True


def test_skillbank_continual_active_episode_disjoint_and_deterministic() -> None:
    xA, yA, qA, tA, coA = build_world(900601, "cascade", 0.0, 96)
    xB, yB, _, _, _ = build_world(900602, "major_pairs", 0.0, 64)

    def _run() -> dict:
        b = BayesianSkillBank(max_slots=4, tau_recall=3.0, max_w_null_pool=0.25)
        b.archive(xA[:64], yA[:64], label="A")
        b.archive(xB[:64], yB[:64], label="B")
        return b.continual_active_episode(
            xA[64:96],
            yA[64:96],
            coA,
            qA,
            budget=16,
            seed=900609,
            exclude_rows=qA,
            archive_after=True,
            label="A_refined",
        )

    r1 = _run()
    r2 = _run()
    assert r1["recalled"] is True and r1["slot_label"] == "A"
    assert r1["repeat_count"] == 0
    assert r1["queries_used"] == 16
    assert np.allclose(r1["final"]["p"], r2["final"]["p"], atol=0.0, rtol=0.0)
    acc = float(np.mean((r1["final"]["p"] >= 0.5).astype(np.intp) == tA))
    assert acc >= 0.90


def test_skillbank_empty_recall_falls_back_gracefully() -> None:
    x, y, q64, _, _ = build_world(900701, "novel", 0.0, 32)
    bank = BayesianSkillBank(max_slots=2)
    rec = bank.query_recall(x, y, q64)
    assert rec["recalled"] is False
    assert rec["slot_id"] == -1
    assert rec["pooled_x"].shape == x.shape
