"""Focused unit tests for DIA-75 `experiments.nova.meta_hbma`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.nova.hbma_v2 import hierarchical_bma_v2
from experiments.nova.meta_hbma import (
    active_discover_meta,
    meta_changepoint_v2,
    meta_hierarchical_bma,
    null_log_marginal,
)


def _make_novel(seed: int, n: int = 96, noise: float = 0.0):
    rng = np.random.default_rng(seed)
    sup = rng.choice(16, 4, replace=False)
    tbl = rng.integers(0, 2, size=16, dtype=np.intp)
    while tbl.sum() in (0, 1, 15, 16):
        tbl = rng.integers(0, 2, size=16, dtype=np.intp)
    pw = np.array([1, 2, 4, 8], dtype=np.intp)
    x = rng.integers(0, 2, size=(n, 16), dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    yc = tbl[x[:, sup] @ pw]
    y = yc ^ (rng.random(n) < noise).astype(np.intp) if noise > 0 else yc.copy()
    return x, y, q, tbl[q[:, sup] @ pw]


def _make_cascade(seed: int, n: int = 96, noise: float = 0.0):
    rng = np.random.default_rng(seed)
    ids = rng.choice(16, 6, replace=False)

    def fn(arr: np.ndarray) -> np.ndarray:
        a, b, c, d, e, f = [arr[:, i] for i in ids]
        return np.where(a, np.where(b, c, d), np.where(e, b, f)).astype(np.intp)

    x = rng.integers(0, 2, size=(n, 16), dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    yc = fn(x)
    y = yc ^ (rng.random(n) < noise).astype(np.intp) if noise > 0 else yc.copy()
    return x, y, q, fn(q), fn


def _make_major_pairs(seed: int, n: int = 96, noise: float = 0.0):
    rng = np.random.default_rng(seed)
    ids = rng.choice(16, 6, replace=False)

    def fn(arr: np.ndarray) -> np.ndarray:
        a, b, c, d, e, f = [arr[:, i] for i in ids]
        return (((a != b).astype(np.intp) + (c != d).astype(np.intp) + (e != f).astype(np.intp)) >= 2).astype(np.intp)

    x = rng.integers(0, 2, size=(n, 16), dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    yc = fn(x)
    y = yc ^ (rng.random(n) < noise).astype(np.intp) if noise > 0 else yc.copy()
    return x, y, q, fn(q), fn


def _make_zero_corr(seed: int, kind: str, n: int = 96, noise: float = 0.0):
    rng = np.random.default_rng(seed)
    cols = rng.choice(16, 6, replace=False)

    def fn(arr: np.ndarray) -> np.ndarray:
        if kind == "parity6":
            return (
                arr[:, cols[0]] ^ arr[:, cols[1]] ^ arr[:, cols[2]]
                ^ arr[:, cols[3]] ^ arr[:, cols[4]] ^ arr[:, cols[5]]
            ).astype(np.intp)
        return (
            (arr[:, cols[0]] ^ arr[:, cols[1]])
            ^ (arr[:, cols[2]] & arr[:, cols[3]])
            ^ (arr[:, cols[4]] ^ arr[:, cols[5]])
        ).astype(np.intp)

    x = rng.integers(0, 2, size=(n, 16), dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    yc = fn(x)
    y = yc ^ (rng.random(n) < noise).astype(np.intp) if noise > 0 else yc.copy()
    return x, y, q, fn(q)


def test_null_log_marginal_matches_exact_beta_binomial():
    for y in (
        np.array([0, 0, 0, 0]),
        np.array([1, 1, 1, 1, 1]),
        np.array([0, 1, 0, 1, 1, 0, 1]),
    ):
        ll, pn = null_log_marginal(y)
        n1 = int(y.sum())
        n0 = len(y) - n1
        expected = math.lgamma(n0 + 0.5) + math.lgamma(n1 + 0.5) - 2.0 * math.lgamma(0.5) - math.lgamma(len(y) + 1.0)
        assert abs(ll - expected) < 1e-12
        assert abs(pn - (n1 + 0.5) / (len(y) + 1.0)) < 1e-12


def test_null_log_marginal_empty():
    ll, pn = null_log_marginal(np.array([], dtype=np.intp))
    assert ll == 0.0 and pn == 0.5


def test_meta_hierarchical_four_tiers_sum_to_one():
    x, y, q, _ = _make_novel(301, n=64, noise=0.15)
    r = meta_hierarchical_bma(x, y, q, return_components=True)
    assert set(r["tier_weights"].keys()) == {"null", "flat", "gated", "comp"}
    assert abs(sum(r["tier_weights"].values()) - 1.0) < 1e-12
    assert 0.0 <= r["w_null"] <= 1.0
    assert np.all((r["q_noisy"] >= 0.0) & (r["q_noisy"] <= 1.0))


def test_meta_hierarchical_abstains_and_improves_brier_on_pure_noise():
    rng = np.random.default_rng(302)
    x = rng.integers(0, 2, size=(96, 16), dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    y = rng.integers(0, 2, size=96, dtype=np.intp)
    t = rng.integers(0, 2, size=64, dtype=np.intp)
    rm = meta_hierarchical_bma(x, y, q, null_prior=0.50)
    rv = hierarchical_bma_v2(x, y, q)
    assert rm["w_null"] > 0.50 and rm["abstain"] is True
    bm = float(((rm["p"] - t) ** 2).mean())
    bv = float(((rv["p"] - t) ** 2).mean())
    assert bm < bv


def test_meta_hierarchical_accepts_clean_rules_high_accuracy():
    makers = (
        lambda: _make_novel(303, n=96, noise=0.0),
        lambda: _make_cascade(304, n=96, noise=0.0)[:4],
        lambda: _make_major_pairs(305, n=96, noise=0.0)[:4],
        lambda: _make_zero_corr(306, "parity6", n=96, noise=0.0),
        lambda: _make_zero_corr(307, "xor_gates6", n=96, noise=0.0),
    )
    for mk in makers:
        x, y, q, t = mk()
        r = meta_hierarchical_bma(x, y, q)
        assert r["w_null"] < 0.05 and r["abstain"] is False
        assert float(((r["p"] >= 0.5) == t).mean()) >= 0.98


def test_meta_hierarchical_invalid_null_prior():
    x, y, q, _ = _make_novel(308, n=32, noise=0.0)
    with pytest.raises(ValueError, match="null_prior"):
        meta_hierarchical_bma(x, y, q, null_prior=0.0)
    with pytest.raises(ValueError, match="null_prior"):
        active_discover_meta(x, y, lambda row: 0, null_prior=1.0)


def test_active_discover_meta_humble_on_noise():
    rng = np.random.default_rng(309)
    x = rng.integers(0, 2, size=(48, 16), dtype=np.intp)
    y = rng.integers(0, 2, size=48, dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    or_rng = np.random.default_rng(310)
    res = active_discover_meta(
        x, y, lambda row: int(or_rng.integers(0, 2)),
        budget=16, cand_pool_size=64, refresh_every=4, seed=311, exclude_rows=q,
    )
    assert res["queries_used"] == 16 and res["repeat_count"] == 0
    assert res["explore_steps"] > 0


def test_active_discover_meta_engages_eig_on_clean_rule():
    x, y, q, _ = _make_novel(312, n=48, noise=0.0)
    # Use constant clean oracle derived from known 48 rows isn't needed; just verify real rule engages EIG
    rng = np.random.default_rng(313)
    sup = [0, 1, 2, 3]
    x48 = rng.integers(0, 2, size=(48, 16), dtype=np.intp)
    y48 = (x48[:, sup[0]] ^ x48[:, sup[1]] ^ x48[:, sup[2]] ^ x48[:, sup[3]]).astype(np.intp)
    res = active_discover_meta(
        x48, y48, lambda row: int(row[0] ^ row[1] ^ row[2] ^ row[3]),
        budget=12, cand_pool_size=64, refresh_every=4, seed=314, exclude_rows=q,
    )
    assert res["eig_steps"] == 12 and res["explore_steps"] == 0
    assert res["repeat_count"] == 0
    del x, y


def test_active_discover_meta_no_leak_distinct_deterministic():
    x, y, q, _, fn = _make_cascade(315, n=48, noise=0.15)
    q_set = {tuple(row.tolist()) for row in q}
    init_set = {tuple(row.tolist()) for row in x}

    def run_once():
        lr = np.random.default_rng(400)
        return active_discover_meta(
            x, y, lambda row: int(fn(row[None, :])[0]) ^ int(lr.random() < 0.15),
            budget=12, cand_pool_size=64, refresh_every=4, seed=500, exclude_rows=q,
        )

    r1 = run_once()
    r2 = run_once()
    all_rows = [tuple(row.tolist()) for row in r1["final_x"]]
    asked = all_rows[len(x) :]
    assert len(set(all_rows) & q_set) == 0
    assert len(set(asked)) == 12 and len(set(asked) & init_set) == 0
    assert np.array_equal(r1["final_x"], r2["final_x"])
    assert np.array_equal(r1["final_y"], r2["final_y"])
    assert r1["explore_steps"] + r1["eig_steps"] == 12


def test_active_discover_meta_early_stop():
    x, y, q, _ = _make_novel(316, n=64, noise=0.0)
    res = active_discover_meta(
        x, y, lambda row: 0, budget=12, stop_eig=0.99, cand_pool_size=32, seed=317, exclude_rows=q
    )
    assert res["stopped_early"] is True and res["queries_used"] < 12


def test_meta_changepoint_v2_detects_switch():
    x, y_b, q, t_b, _ = _make_cascade(318, n=96, noise=0.0)
    _, _, _, _, fn_a = _make_major_pairs(319, n=96, noise=0.0)
    y_a = fn_a(x[:48])
    y_sw = np.concatenate([y_a, y_b[48:]])
    cp = meta_changepoint_v2(x, y_sw, q)
    assert cp["switched"] is True
    assert cp["best_split"] in (36, 48, 60)
    assert float(((cp["p"] >= 0.5) == t_b).mean()) >= 0.85


def test_meta_changepoint_v2_stable_no_false_alarm():
    x, y, q, t, _ = _make_cascade(320, n=96, noise=0.0)
    cp = meta_changepoint_v2(x, y, q)
    assert cp["switched"] is False and cp["best_split"] == 0
    assert float(((cp["p"] >= 0.5) == t).mean()) >= 0.98


def test_meta_changepoint_v2_invalid_p_switch():
    x, y, q, _ = _make_novel(321, n=48, noise=0.0)
    with pytest.raises(ValueError, match="p_switch"):
        meta_changepoint_v2(x, y, q, p_switch=1.0)


def test_meta_changepoint_v2_short_stream_fallback():
    x, y, q, _ = _make_novel(322, n=24, noise=0.0)
    cp = meta_changepoint_v2(x, y, q)
    assert cp["switched"] is False and cp["best_split"] == 0
