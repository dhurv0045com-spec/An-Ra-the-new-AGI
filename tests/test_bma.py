"""Focused unit tests for DIA-72 Shared-Noise Complete-Table BMA & EIG active discovery."""

from __future__ import annotations

import math

import numpy as np

from experiments.nova.bma import (
    EPS_GRID,
    EPS_PRIOR,
    H_EPS,
    LOG_EPS_PRIOR,
    active_discover_bma,
    beta_changepoint,
    beta_table_bma,
    bma_changepoint,
    eig_scores,
    noisy_bool_bma,
    noisy_bool_tables,
)
from experiments.nova.routes import exhaustive, indices


def _scalar_noisy_cell_ll(neg: int, pos: int, eps: float) -> tuple[float, float]:
    l1 = pos * math.log(1.0 - eps) + neg * math.log(eps)
    l0 = pos * math.log(eps) + neg * math.log(1.0 - eps)
    m = max(l1, l0)
    ll = m + math.log(math.exp(l1 - m) + math.exp(l0 - m)) - math.log(2.0)
    p1 = 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, l0 - l1))))
    return ll, p1


def _scalar_noisy_bma(x, y, q, groups):
    d = x.shape[1]
    joint = []
    for k, g in enumerate(groups, 1):
        prior_g = -math.log(math.comb(d, k))
        for grp in g:
            counts: dict[tuple[int, ...], list[int]] = {}
            for row, lbl in zip(x, y):
                key = tuple(int(row[i]) for i in grp)
                c = counts.setdefault(key, [0, 0])
                c[int(lbl)] += 1
            for ei, eps in enumerate(EPS_GRID):
                ll = LOG_EPS_PRIOR[ei] + prior_g
                for neg, pos in counts.values():
                    cll, _ = _scalar_noisy_cell_ll(neg, pos, float(eps))
                    ll += cll
                joint.append((ll, float(eps), tuple(int(i) for i in grp), counts))
    m = max(t[0] for t in joint)
    z = sum(math.exp(t[0] - m) for t in joint)
    preds = np.zeros(len(q), dtype=np.float64)
    inc = np.zeros(d, dtype=np.float64)
    eps_hat = 0.0
    for ll, eps, grp, counts in joint:
        w = math.exp(ll - m) / z
        eps_hat += w * eps
        for i in grp:
            inc[i] += w
        for qi, row in enumerate(q):
            key = tuple(int(row[i]) for i in grp)
            neg, pos = counts.get(key, [0, 0])
            _, p1 = _scalar_noisy_cell_ll(neg, pos, eps)
            preds[qi] += w * p1
    return preds, inc, eps_hat


def _scalar_beta_bma(x, y, q, groups):
    d = x.shape[1]
    items = []
    for k, g in enumerate(groups, 1):
        prior_g = -math.log(math.comb(d, k))
        for grp in g:
            counts: dict[tuple[int, ...], list[int]] = {}
            for row, lbl in zip(x, y):
                key = tuple(int(row[i]) for i in grp)
                c = counts.setdefault(key, [0, 0])
                c[int(lbl)] += 1
            ll = prior_g
            for neg, pos in counts.values():
                ll += math.lgamma(neg + 0.5) + math.lgamma(pos + 0.5) - math.lgamma(neg + pos + 1.0) - math.log(math.pi)
            items.append((ll, tuple(int(i) for i in grp), counts))
    m = max(t[0] for t in items)
    z = sum(math.exp(t[0] - m) for t in items)
    preds = np.zeros(len(q), dtype=np.float64)
    inc = np.zeros(d, dtype=np.float64)
    for ll, grp, counts in items:
        w = math.exp(ll - m) / z
        for i in grp:
            inc[i] += w
        for qi, row in enumerate(q):
            key = tuple(int(row[i]) for i in grp)
            neg, pos = counts.get(key, [0, 0])
            preds[qi] += w * ((pos + 0.5) / (neg + pos + 1.0))
    return preds, inc


def _small_groups(d=6):
    return [indices(d, k) for k in (1, 2, 3)]


def _parity_world(n=48, d=16, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, size=(n, d))
    sup = np.array([1, 4, 7, 12])
    y_clean = np.bitwise_xor.reduce(x[:, sup], axis=1)
    y = y_clean ^ (rng.random(n) < noise).astype(np.intp)
    q = rng.integers(0, 2, size=(32, d))
    t = np.bitwise_xor.reduce(q[:, sup], axis=1)
    return x, y, q, t, sup


def test_eps_prior_normalized():
    assert abs(float(EPS_PRIOR.sum()) - 1.0) < 1e-12
    assert np.all(EPS_GRID > 0.0) and np.all(EPS_GRID < 0.5)
    assert np.all(H_EPS > 0.0) and np.all(H_EPS < 1.0)


def test_noisy_bool_tables_scalar_parity():
    ll, p1 = noisy_bool_tables(24)
    for ei, eps in enumerate(EPS_GRID):
        for neg in (0, 1, 5, 12):
            for pos in (0, 2, 7):
                sll, sp1 = _scalar_noisy_cell_ll(neg, pos, float(eps))
                assert abs(ll[ei, neg, pos] - sll) < 1e-12
                assert abs(p1[ei, neg, pos] - sp1) < 1e-12


def test_noisy_bool_bma_scalar_parity():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 2, size=(20, 6))
    y = (x[:, 0] ^ x[:, 2] ^ x[:, 5]) ^ (rng.random(20) < 0.15).astype(np.intp)
    q = rng.integers(0, 2, size=(12, 6))
    grps = _small_groups(6)
    res = noisy_bool_bma(x, y, q, grps, use_backoff=False)
    sp, sinc, seps = _scalar_noisy_bma(x, y, q, grps)
    np.testing.assert_allclose(res["p"], sp, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(res["inclusion"], sinc, atol=1e-10, rtol=1e-10)
    assert abs(res["eps_hat"] - seps) < 1e-10


def test_beta_table_bma_scalar_parity():
    rng = np.random.default_rng(43)
    x = rng.integers(0, 2, size=(22, 6))
    y = (x[:, 1] & x[:, 3]) ^ x[:, 4]
    q = rng.integers(0, 2, size=(10, 6))
    grps = _small_groups(6)
    res = beta_table_bma(x, y, q, grps, use_backoff=False)
    sp, sinc = _scalar_beta_bma(x, y, q, grps)
    np.testing.assert_allclose(res["p"], sp, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(res["inclusion"], sinc, atol=1e-10, rtol=1e-10)


def test_eig_nonnegative_and_full_ge_struct():
    rng = np.random.default_rng(44)
    x = rng.integers(0, 2, size=(20, 6))
    y = (x[:, 0] ^ x[:, 1]) ^ (rng.random(20) < 0.10).astype(np.intp)
    cands = rng.integers(0, 2, size=(24, 6))
    grps = _small_groups(6)
    ef, mf, _ = eig_scores(x, y, cands, grps, mode="eig_full")
    es, ms, _ = eig_scores(x, y, cands, grps, mode="eig_struct")
    eh, mh, _ = eig_scores(x, y, cands, grps, mode="eig_hybrid")
    assert np.all(ef >= -1e-12) and np.all(es >= -1e-12)
    assert np.all(ef + 1e-9 >= es)
    np.testing.assert_allclose(eh, ef + es, atol=1e-12)
    assert mf >= ms - 1e-9 and mh >= mf - 1e-9


def test_eig_full_values_empty_cell_unlike_eig_struct():
    # Single winning group (0, 1) where cell (1, 1) is completely missing from x!
    x2 = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 1, 0]] * 4, dtype=np.intp)
    y2 = np.array([0, 0, 1, 1, 1, 1] * 4, dtype=np.intp)
    cand_unseen = np.array([[1, 1, 0, 0]], dtype=np.float64)
    single_grp = [np.empty((0, 1), dtype=np.intp), np.array([[0, 1]], dtype=np.intp)]
    ef, _, _ = eig_scores(x2, y2, cand_unseen, single_grp, mode="eig_full")
    es, _, _ = eig_scores(x2, y2, cand_unseen, single_grp, mode="eig_struct")
    assert ef[0] > 0.90, f"Expected near-1-bit eig_full on unseen cell, got {ef[0]}"
    assert es[0] < 1e-6, f"Expected 0 eig_struct on unseen cell of unique group, got {es[0]}"
    # Also on multi-group posterior, eig_full strictly exceeds eig_struct by > 0.4 bits
    grps = [indices(4, 1), indices(4, 2)]
    ef_m, _, _ = eig_scores(x2, y2, cand_unseen, grps, mode="eig_full")
    es_m, _, _ = eig_scores(x2, y2, cand_unseen, grps, mode="eig_struct")
    assert ef_m[0] > es_m[0] + 0.4


def test_eps_hat_clean_vs_noisy():
    xc, yc, qc, _, _ = _parity_world(n=64, d=16, noise=0.0, seed=10)
    xn, yn, qn, _, _ = _parity_world(n=64, d=16, noise=0.15, seed=11)
    g = exhaustive()
    rc = noisy_bool_bma(xc, yc, qc, g)
    rn = noisy_bool_bma(xn, yn, qn, g)
    assert rc["eps_hat"] < 0.02, f"Clean eps_hat too high: {rc['eps_hat']}"
    assert 0.08 < rn["eps_hat"] < 0.25, f"Noisy eps_hat out of range: {rn['eps_hat']}"


def test_inputs_not_mutated():
    x, y, q, _, _ = _parity_world(n=32, d=16, noise=0.05, seed=12)
    x_cp, y_cp, q_cp = x.copy(), y.copy(), q.copy()
    g = exhaustive()
    _ = noisy_bool_bma(x, y, q, g)
    _ = beta_table_bma(x, y, q, g)
    _ = eig_scores(x, y, q[:8], g)
    assert np.array_equal(x, x_cp) and np.array_equal(y, y_cp) and np.array_equal(q, q_cp)


def test_backoff_handles_empty_cells_and_bounds_probs():
    rng = np.random.default_rng(13)
    x = rng.integers(0, 2, size=(12, 6))
    y = x[:, 0] ^ x[:, 1]
    q = rng.integers(0, 2, size=(16, 6))
    grps = _small_groups(6)
    r_raw = noisy_bool_bma(x, y, q, grps, use_backoff=False)
    r_bo = noisy_bool_bma(x, y, q, grps, use_backoff=True)
    b_raw = beta_table_bma(x, y, q, grps, use_backoff=False)
    b_bo = beta_table_bma(x, y, q, grps, use_backoff=True)
    for r in (r_raw, r_bo, b_raw, b_bo):
        assert np.all(np.isfinite(r["p"]))
        assert np.all((r["p"] >= 0.0) & (r["p"] <= 1.0))
        assert np.all((r["inclusion"] >= 0.0) & (r["inclusion"] <= 1.0))


def test_active_discover_allow_repeat_false_unique_and_disjoint():
    x, y, q, _t, sup = _parity_world(n=32, d=16, noise=0.15, seed=21)
    rng = np.random.default_rng(22)

    def oracle(row):
        return int(np.bitwise_xor.reduce(row[sup])) ^ int(rng.random() < 0.15)

    res = active_discover_bma(
        x, y, oracle, budget=16, mode="eig_full", allow_repeat=False, cand_pool_size=64, seed=23, exclude_rows=q
    )
    assert res["repeat_count"] == 0
    assert res["queries_used"] == 16
    all_seen = {tuple(r.astype(int).tolist()) for r in res["final_x"]}
    q_set = {tuple(r.astype(int).tolist()) for r in q}
    assert len(all_seen & q_set) == 0
    assert len(all_seen) == len(res["final_x"])


def test_active_discover_stop_eig_halts_early_on_clean_table():
    x, y, q, _, sup = _parity_world(n=48, d=16, noise=0.0, seed=31)

    def oracle(row):
        return int(np.bitwise_xor.reduce(row[sup]))

    res = active_discover_bma(
        x, y, oracle, budget=24, mode="eig_full", stop_eig=0.15, cand_pool_size=64, seed=32, exclude_rows=q
    )
    assert res["stopped_early"] is True
    assert res["queries_used"] < 24


def test_active_discover_echo_noise_distinct_rows_learn():
    x, y, q, t, sup = _parity_world(n=48, d=16, noise=0.15, seed=41)
    echo_map: dict[tuple[int, ...], int] = {}
    rng_e = np.random.default_rng(41)

    def echo_oracle(row):
        key = tuple(int(v) for v in row)
        if key not in echo_map:
            echo_map[key] = int(np.bitwise_xor.reduce(row[sup])) ^ int(rng_e.random() < 0.15)
        return echo_map[key]

    res = active_discover_bma(
        x, y, echo_oracle, budget=16, mode="eig_full", allow_repeat=False, cand_pool_size=64, seed=42, exclude_rows=q
    )
    assert res["repeat_count"] == 0
    pred = noisy_bool_bma(res["final_x"], res["final_y"], q, exhaustive())["p"]
    acc = float(((pred >= 0.5) == t).mean())
    assert acc >= 0.70, f"Unexpectedly low echo-safe accuracy: {acc}"


def test_active_discover_sparse_groups_fn():
    import torch

    from experiments.nova.routes import augment, extend, rank, retrieve

    x, y, q, _, sup = _parity_world(n=48, d=16, noise=0.0, seed=51)

    def sparse_fn(xa, ya):
        order = rank("energy", torch.from_numpy(xa).float()[None], torch.from_numpy(ya).float()[None])
        g = extend(xa.astype(np.float32), ya.astype(np.intp), order)
        hits, _ = retrieve(xa.astype(np.float32), ya.astype(np.intp))
        return augment(g, hits)

    def oracle(row):
        return int(np.bitwise_xor.reduce(row[sup]))

    res = active_discover_bma(
        x, y, oracle, budget=8, groups_fn=sparse_fn, refresh_every=4, cand_pool_size=32, seed=52, exclude_rows=q
    )
    assert res["queries_used"] == 8
    assert sum(len(g) for g in res["final_groups"]) <= 382


def test_bma_changepoint_detects_switch_and_stays_quiet_stable():
    rng = np.random.default_rng(61)
    x = rng.integers(0, 2, size=(96, 16))
    s1 = np.array([0, 3, 7])
    s2 = np.array([2, 5, 11])
    y_stable = np.bitwise_xor.reduce(x[:, s1], axis=1) ^ (rng.random(96) < 0.10).astype(np.intp)
    y_switch = np.concatenate([
        np.bitwise_xor.reduce(x[:48, s1], axis=1),
        np.bitwise_xor.reduce(x[48:, s2], axis=1),
    ]) ^ (rng.random(96) < 0.10).astype(np.intp)
    q = rng.integers(0, 2, size=(32, 16))
    grps = exhaustive()
    rs = bma_changepoint(x, y_stable, q, grps)
    rc = bma_changepoint(x, y_switch, q, grps)
    assert rs["switched"] is False
    assert rc["switched"] is True
    assert rc["best_split"] in (40, 48, 56)


def test_beta_changepoint_detects_switch():
    rng = np.random.default_rng(62)
    x = rng.integers(0, 2, size=(96, 16))
    s1 = np.array([1, 4, 8])
    s2 = np.array([6, 9, 13])
    y_switch = np.concatenate([
        np.bitwise_xor.reduce(x[:48, s1], axis=1),
        np.bitwise_xor.reduce(x[48:, s2], axis=1),
    ])
    q = rng.integers(0, 2, size=(16, 16))
    rc = beta_changepoint(x, y_switch, q, exhaustive())
    assert rc["switched"] is True
    assert rc["best_split"] == 48


def test_eig_zero_noise_converges_clean_prediction():
    x, y, q, t, sup = _parity_world(n=48, d=16, noise=0.0, seed=71)

    def oracle(row):
        return int(np.bitwise_xor.reduce(row[sup]))

    res = active_discover_bma(x, y, oracle, budget=12, mode="eig_full", cand_pool_size=64, seed=72, exclude_rows=q)
    pred = noisy_bool_bma(res["final_x"], res["final_y"], q, exhaustive())["p"]
    assert float(((pred >= 0.5) == t).mean()) >= 0.90


def test_active_discover_invalid_mode_raises():
    x, y, q, _, _ = _parity_world(n=16, d=16, noise=0.0, seed=81)
    try:
        eig_scores(x, y, q[:4], exhaustive(), mode="invalid_mode")
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass


def test_noisy_bma_top_group_recovers_exact_parity_support():
    x, y, q, _, sup = _parity_world(n=64, d=16, noise=0.0, seed=91)
    res = noisy_bool_bma(x, y, q, exhaustive())
    assert sorted(res["top_group"]) == sorted(sup.tolist())
    assert res["eps_hat"] < 0.01
