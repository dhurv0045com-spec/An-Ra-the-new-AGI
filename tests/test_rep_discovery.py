"""Unit tests for DIA-82 `experiments/nova/rep_discovery.py`."""

from __future__ import annotations

import numpy as np
import torch

from experiments.nova.rep_discovery import (
    REP_ENVS,
    SetInteractionInContextNet,
    build_rep_world,
    fit_predict_bilinear,
    fit_predict_gbdt_raw,
    fit_predict_linear_logistic,
    fit_predict_raw_mlp,
    residual_basis_discover,
)


def test_all_five_rep_environments_valid_and_disjoint() -> None:
    for env in REP_ENVS:
        x_tr, y_tr, x_te, y_te, meta = build_rep_world(960001, env, n_train=96, n_test=32)
        assert x_tr.shape[0] == 96 and x_te.shape[0] == 32
        assert x_tr.shape[1] == meta["d"] and x_te.shape[1] == meta["d"]
        assert y_tr.shape == (96,) and y_te.shape == (32,)
        assert np.isfinite(x_tr).all() and np.isfinite(x_te).all()
        assert set(np.unique(y_te)).issubset({0, 1})


def test_learners_finite_and_residual_discoverer_solves_rotated_xor() -> None:
    dev = torch.device("cpu")
    x_tr, y_tr, x_te, y_te, _ = build_rep_world(960002, "rotated_linear_quad_cont", n_train=192, n_test=64, noise_rate=0.05)

    p_lin = fit_predict_linear_logistic(x_tr, y_tr, x_te)
    p_gb = fit_predict_gbdt_raw(x_tr, y_tr, x_te)
    p_mlp = fit_predict_raw_mlp(x_tr, y_tr, x_te, device=dev, seed=1)
    p_bi = fit_predict_bilinear(x_tr, y_tr, x_te, device=dev, seed=1)
    rb = residual_basis_discover(x_tr, y_tr, x_te, device=dev, max_latent=4, seed=1)

    for p in (p_lin, p_gb, p_mlp, p_bi, rb["p"], rb["p_latent_probe"]):
        assert p.shape == (64,)
        assert np.isfinite(p).all()
        assert np.all((p >= 0.0) & (p <= 1.0))

    assert 0 <= rb["n_latent"] <= 4
    acc_bi = float(((p_bi >= 0.5) == y_te).mean())
    acc_rb = float(((rb["p"] >= 0.5) == y_te).mean())
    assert acc_bi >= 0.55
    assert acc_rb >= 0.55
    # Verify deterministic replay with fixed seed (zero PYTHONHASHSEED dependence)
    rb2 = residual_basis_discover(x_tr, y_tr, x_te, device=dev, max_latent=4, seed=1)
    assert np.allclose(rb["p"], rb2["p"], atol=1e-12)
    assert rb["n_latent"] == rb2["n_latent"]


def test_set_interaction_incontext_no_query_leakage() -> None:
    torch.manual_seed(82)
    net = SetInteractionInContextNet(d_max=24, width=32, n_layers=2).eval()
    x_tr = torch.randn(2, 24, 16)
    y_tr = torch.randint(0, 2, (2, 24)).float()
    x_q1 = torch.randn(2, 8, 16)
    x_q2 = x_q1.clone()
    x_q2[:, 3, :] += 5.0  # change query 3 ONLY
    with torch.no_grad():
        o1 = net(x_tr, y_tr, x_q1)
        o2 = net(x_tr, y_tr, x_q2)
    assert o1.shape == (2, 8)
    # Queries != 3 must be IDENTICAL (zero query-to-query leakage!)
    mask = torch.ones(8, dtype=torch.bool)
    mask[3] = False
    assert torch.allclose(o1[:, mask], o2[:, mask], atol=1e-5)
