"""Unit tests for DIA-83 `experiments/nova/compositional_lib.py`."""

from __future__ import annotations

import numpy as np

from experiments.nova.compositional_lib import (
    AbstractionLibrary,
    GroundedSubexpr,
    compositional_predict,
    predict_gf2,
    ransac_gf2_discover,
)


def test_ransac_gf2_solves_noisy_parity4_and_mixed() -> None:
    rng = np.random.default_rng(970001)
    x = rng.integers(0, 2, size=(128, 16), dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    y_clean = x[:, 1] ^ x[:, 4] ^ x[:, 9] ^ x[:, 14]
    y = y_clean ^ (rng.random(128) < 0.10).astype(np.intp)
    t = q[:, 1] ^ q[:, 4] ^ q[:, 9] ^ q[:, 14]

    res = ransac_gf2_discover(x, y, n_trials=96, seed=42)
    assert res["found"] is True
    assert res["wires"] == (1, 4, 9, 14)
    p = predict_gf2(res, q)
    assert float(((p >= 0.5) == t).mean()) == 1.0


def test_ransac_gf2_rejects_fair_noise() -> None:
    rng = np.random.default_rng(970002)
    x = rng.integers(0, 2, size=(128, 16), dtype=np.intp)
    y = rng.integers(0, 2, size=128, dtype=np.intp)
    res = ransac_gf2_discover(x, y, n_trials=64, seed=43)
    assert res["found"] is False


def test_abstraction_library_reuse_on_shared_subexpr() -> None:
    rng = np.random.default_rng(970003)
    lib = AbstractionLibrary()
    # Grounded hidden subexpression h(x) = x_2 ^ x_7 ^ x_11
    h_sub = GroundedSubexpr("par_3", "gf2_parity", (2, 7, 11), inv=0, log_bf=12.0)
    lib.register_subexpr(h_sub)

    x_tr = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    x_te = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    # New task composes h(x) & x_5
    y_tr = (h_sub.eval_rows(x_tr) & x_tr[:, 5]) ^ (rng.random(64) < 0.05).astype(np.intp)
    y_te = h_sub.eval_rows(x_te) & x_te[:, 5]

    out = compositional_predict(x_tr, y_tr, x_te, library=lib, seed=97)
    acc = float(((out["p"] >= 0.5) == y_te).mean())
    assert acc >= 0.90
    assert out["source"].startswith("lib_reuse")
