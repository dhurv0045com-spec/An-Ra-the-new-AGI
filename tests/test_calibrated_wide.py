"""Unit tests for DIA-79 `experiments/nova/calibrated_wide.py`."""

from __future__ import annotations

import numpy as np
import torch

from experiments.nova.calibrated_wide import (
    CONTROL_TYPES,
    CalibratedWideSkillBank,
    baseline_dia78_predict,
    build_control_world,
    calibrated_wide_active_discover,
    compute_ece,
    compute_nll,
    crossfit_verify_predict,
    empirical_null_predict,
    hybrid_width_crossfit_predict,
    learned_null_predict,
    sequential_evalue_predict,
    split_verify_predict,
    width_adjusted_meta_bma,
    width_prior_predict,
)
from experiments.nova.continual_hbma import calibrated_meta_bma
from experiments.nova.neuro_bma import NovaScoutV2, build_wide_world


def test_width_adjusted_exact_identity_at_d16() -> None:
    x, y, q, _, _, _ = build_wide_world(930001, "parity3", 16, 0.15, 64, 16)
    ref = calibrated_meta_bma(x, y, q, use_retrieval=False, return_components=True)
    got = width_adjusted_meta_bma(x, y, q, ambient_d=16, use_retrieval=False, return_components=True)
    assert abs(ref["log_marginal"] - got["log_marginal"]) < 1e-12
    assert abs(ref["w_null"] - got["w_null"]) < 1e-12
    assert abs(ref["ll_struct"] - got["ll_struct"]) < 1e-12
    assert np.allclose(ref["p"], got["p"], atol=1e-12, rtol=1e-12)
    assert np.allclose(ref["q_noisy"], got["q_noisy"], atol=1e-12, rtol=1e-12)


def test_width_penalty_monotonic_on_noise_and_structured() -> None:
    rng = np.random.default_rng(930002)
    x = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    y = rng.integers(0, 2, size=64, dtype=np.intp)
    r16 = width_adjusted_meta_bma(x, y, None, ambient_d=16)
    r32 = width_adjusted_meta_bma(x, y, None, ambient_d=32)
    r64 = width_adjusted_meta_bma(x, y, None, ambient_d=64)
    assert r16["ll_struct"] > r32["ll_struct"] > r64["ll_struct"]
    assert r16["w_null"] <= r32["w_null"] <= r64["w_null"]


def test_all_calibration_methods_finite_and_deterministic() -> None:
    torch.manual_seed(79)
    scout = NovaScoutV2(width=32, depth=2).eval()
    x, y, q, t, _, _ = build_wide_world(930010, "novel", 32, 0.15, 64, 16)

    b0 = baseline_dia78_predict(scout, x, y, q)
    wp = width_prior_predict(scout, x, y, q)
    sp = split_verify_predict(scout, x, y, q)
    cf = crossfit_verify_predict(scout, x, y, q, n_folds=4, full_pred_cache=wp)
    hy = hybrid_width_crossfit_predict(wp, cf)
    em = empirical_null_predict(scout, x, y, q, n_perm=4, seed=99, base_dia78=b0)
    sq = sequential_evalue_predict(scout, x, y, q, n_start=32, block_size=16, full_pred_cache=wp)
    ln = learned_null_predict(b0)

    for res in (b0, wp, sp, cf, hy, em, sq, ln):
        assert 0.0 <= res["w_null"] <= 1.0
        assert res["p"].shape == (16,)
        assert np.isfinite(res["p"]).all()
        assert 0.0 <= compute_ece(res["p"], t) <= 1.0
        assert compute_nll(res["p"], t) >= 0.0

    # Determinism check
    em2 = empirical_null_predict(scout, x, y, q, n_perm=4, seed=99, base_dia78=b0)
    assert em["w_null"] == em2["w_null"]
    assert np.array_equal(em["p"], em2["p"])

    # Hybrid conservativeness
    assert hy["w_null"] == max(wp["w_null"], cf["w_null"])


def test_control_world_generators_properties() -> None:
    for ct in CONTROL_TYPES:
        x, y, q, t, is_null = build_control_world(930050, ct, 32, 96, 64)
        assert x.shape == (96, 32) and q.shape == (64, 32)
        assert y.shape == (96,) and t.shape == (64,)
        assert set(np.unique(x)).issubset({0, 1})
        assert set(np.unique(y)).issubset({0, 1})
        assert isinstance(is_null, bool)

    # Biased random has high positive rate
    _, y_b, _, t_b, _ = build_control_world(930051, "biased_random", 32, 500, 500)
    assert 0.72 <= float(y_b.mean()) <= 0.88
    assert 0.72 <= float(t_b.mean()) <= 0.88

    # Correlated distractors have strong within-block correlation
    x_c, _, _, _, _ = build_control_world(930052, "correlated_distractors", 32, 400, 64)
    c_within = float(np.corrcoef(x_c[:, 0], x_c[:, 1])[0, 1])
    c_across = float(np.corrcoef(x_c[:, 0], x_c[:, 8])[0, 1])
    assert c_within > 0.35 and abs(c_across) < 0.20


def test_calibrated_active_and_skillbank_no_leakage() -> None:
    torch.manual_seed(79)
    scout = NovaScoutV2(width=32, depth=2).eval()
    x, y, q, _, co, _ = build_wide_world(930060, "parity3", 32, 0.0, 48, 16)
    res = calibrated_wide_active_discover(
        scout, x, y, co, q, mode="width_prior", budget=16, rescout_every=8, seed=930060, exclude_rows=q
    )
    assert res["queries_used"] == 16
    assert len({r.tobytes() for r in res["final_x"]} & {r.tobytes() for r in q}) == 0

    bank = CalibratedWideSkillBank(max_slots=2)
    bank.archive(x, y, tuple(range(16)), label="A")
    qr = bank.query_recall(x[:32], y[:32], q, scout=scout)
    assert "recalled" in qr and np.isfinite(qr["pred"]["p"]).all()
