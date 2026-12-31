"""Focused unit tests for DIA-73 `experiments.nova.hbma`."""

from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.nova.bma import active_discover_bma, eig_scores, noisy_bool_bma
from experiments.nova.hbma import (
    IncrementalBMA,
    _default_layouts,
    _groups_upto,
    _pairs_for_width,
    _tier3_adjustment,
    active_discover_fast,
    active_discover_hier,
    build_latent_features,
    hierarchical_bma,
    select_diverse_features,
)
from experiments.nova.routes import exhaustive

EXHAUSTIVE = exhaustive()


def _make_novel(seed: int, n: int = 48, noise: float = 0.0):
    rng = np.random.default_rng(seed)
    sup = rng.choice(16, 4, replace=False)
    tbl = rng.integers(0, 2, size=16, dtype=np.intp)
    while tbl.sum() in (0, 1, 15, 16):
        tbl = rng.integers(0, 2, size=16, dtype=np.intp)
    pw = np.array([1, 2, 4, 8], dtype=np.intp)
    x = rng.integers(0, 2, size=(n, 16), dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    y_clean = tbl[x[:, sup] @ pw]
    y = y_clean ^ (rng.random(n) < noise).astype(np.intp) if noise > 0 else y_clean.copy()
    t = tbl[q[:, sup] @ pw]
    return x, y, q, t, sup, tbl


def _make_gated6(seed: int, n: int = 96, noise: float = 0.0):
    rng = np.random.default_rng(seed)
    cols = rng.choice(16, 7, replace=False)
    gate, s0, s1 = int(cols[0]), cols[1:4], cols[4:7]
    t0 = rng.integers(0, 2, size=8, dtype=np.intp)
    t1 = rng.integers(0, 2, size=8, dtype=np.intp)
    pw = np.array([1, 2, 4], dtype=np.intp)

    def fn(arr: np.ndarray) -> np.ndarray:
        return np.where(arr[:, gate], t1[arr[:, s1] @ pw], t0[arr[:, s0] @ pw]).astype(np.intp)

    x = rng.integers(0, 2, size=(n, 16), dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    y_clean = fn(x)
    y = y_clean ^ (rng.random(n) < noise).astype(np.intp) if noise > 0 else y_clean.copy()
    return x, y, q, fn(q), fn


def _make_comp6(seed: int, n: int = 96, noise: float = 0.0):
    rng = np.random.default_rng(seed)
    cols = rng.choice(16, 6, replace=False)
    tbl3 = np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.intp)  # asymmetric 3-input table over 3 gates

    def fn(arr: np.ndarray) -> np.ndarray:
        z0 = arr[:, cols[0]] ^ arr[:, cols[1]]
        z1 = arr[:, cols[2]] & arr[:, cols[3]]
        z2 = arr[:, cols[4]] ^ arr[:, cols[5]]
        return tbl3[z0 + 2 * z1 + 4 * z2]

    x = rng.integers(0, 2, size=(n, 16), dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    y_clean = fn(x)
    y = y_clean ^ (rng.random(n) < noise).astype(np.intp) if noise > 0 else y_clean.copy()
    return x, y, q, fn(q), fn


def _make_major_pairs(seed: int, n: int = 96, noise: float = 0.0):
    rng = np.random.default_rng(seed)
    ids = rng.choice(16, 6, replace=False)

    def fn(arr: np.ndarray) -> np.ndarray:
        a, b, c, d, e, f = [arr[:, i] for i in ids]
        return (((a != b).astype(np.intp) + (c != d).astype(np.intp) + (e != f).astype(np.intp)) >= 2).astype(np.intp)

    x = rng.integers(0, 2, size=(n, 16), dtype=np.intp)
    q = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    y_clean = fn(x)
    y = y_clean ^ (rng.random(n) < noise).astype(np.intp) if noise > 0 else y_clean.copy()
    return x, y, q, fn(q), fn


def test_prior_normalization_sums_to_one():
    layouts = _default_layouts()
    for name in ("L16_4", "L15_3", "L16_3"):
        prior_norm = layouts[name][2]
        total = float(np.exp(-prior_norm).sum())
        assert abs(total - 1.0) < 1e-12, f"{name} prior sum={total}"


def test_tier3_adjustment_masks_pure_raw_and_matches_universe():
    adj = _tier3_adjustment(16, 12, 3)
    groups = _groups_upto(16, 3)
    prior_norm = _default_layouts()["L16_3"][2]
    idx = 0
    for k, g in enumerate(groups, 1):
        expected_pen = math.log(math.comb(616, k) - math.comb(16, k)) + math.log(3.0)
        for grp in g:
            if all(int(c) >= 12 for c in grp):
                assert adj[idx] <= -1e17
            else:
                assert abs((prior_norm[idx] - adj[idx]) - expected_pen) < 1e-12
            idx += 1


def test_incremental_bma_matches_dia72_posterior_and_predict_exact():
    x, y, q, _, _, _ = _make_novel(101, n=48, noise=0.15)
    eng = IncrementalBMA(x, y)
    ref = noisy_bool_bma(x, y, q, EXHAUSTIVE, use_backoff=False)
    post = eng.posterior()
    p_inc = eng.predict(q, use_backoff=False)
    assert np.max(np.abs(post["w_eg"] - ref["w_eg"])) < 1e-13
    assert abs(post["eps_hat"] - ref["eps_hat"]) < 1e-13
    assert np.max(np.abs(p_inc - ref["p"])) < 1e-13


def test_incremental_bma_backoff_predict_matches_dia72():
    x, y, q, _, _, _ = _make_novel(102, n=48, noise=0.15)
    eng = IncrementalBMA(x, y)
    ref = noisy_bool_bma(x, y, q, EXHAUSTIVE, use_backoff=True)
    p_inc = eng.predict(q, use_backoff=True)
    assert np.max(np.abs(p_inc - ref["p"])) < 1e-12


def test_incremental_bma_observe_24_steps_exact_eig_parity():
    x, y, q, _, _, _ = _make_novel(103, n=48, noise=0.15)
    rng = np.random.default_rng(104)
    new_x = rng.integers(0, 2, size=(24, 16), dtype=np.intp)
    new_y = rng.integers(0, 2, size=24, dtype=np.intp)
    cands = rng.integers(0, 2, size=(96, 16), dtype=np.intp)

    eng = IncrementalBMA(x, y)
    xa, ya = x.copy(), y.copy()
    max_eig_diff = 0.0
    for i in range(24):
        s_inc, _, eh_inc = eng.eig_scores(cands, mode="eig_full")
        s_ref, _, eh_ref = eig_scores(xa, ya, cands, EXHAUSTIVE, mode="eig_full")
        max_eig_diff = max(max_eig_diff, float(np.max(np.abs(s_inc - s_ref))))
        assert abs(eh_inc - eh_ref) < 1e-12
        eng.observe(new_x[i], int(new_y[i]))
        xa = np.vstack([xa, new_x[i : i + 1]])
        ya = np.concatenate([ya, [new_y[i]]])
    assert max_eig_diff < 1e-10
    ref_p = noisy_bool_bma(xa, ya, q, EXHAUSTIVE, use_backoff=False)["p"]
    inc_p = eng.predict(q, use_backoff=False)
    assert np.max(np.abs(inc_p - ref_p)) < 1e-12


def test_incremental_bma_eig_modes_finite_nonnegative():
    x, y, _, _, _, _ = _make_novel(105, n=48, noise=0.15)
    rng = np.random.default_rng(106)
    cands = rng.integers(0, 2, size=(32, 16), dtype=np.intp)
    eng = IncrementalBMA(x, y)
    for mode in ("eig_full", "eig_struct", "eig_hybrid"):
        sc, mx, eh = eng.eig_scores(cands, mode=mode)
        s_ref, _, _ = eig_scores(x, y, cands, EXHAUSTIVE, mode=mode)
        assert np.all(np.isfinite(sc)) and np.all(sc >= 0.0)
        assert 0.0 <= mx and 0.0 <= eh <= 0.30
        assert np.max(np.abs(sc - s_ref)) < 1e-10


def test_incremental_bma_invalid_label_raises():
    x, y, _, _, _, _ = _make_novel(107, n=16, noise=0.0)
    eng = IncrementalBMA(x, y)
    with pytest.raises(ValueError, match="binary"):
        eng.observe(x[0], 2)


def test_active_discover_fast_matches_dia72_decisions():
    x, y, q, _, sup, tbl = _make_novel(108, n=48, noise=0.15)
    pw = np.array([1, 2, 4, 8], dtype=np.intp)

    def make_oracle(seed_val: int):
        lr = np.random.default_rng(seed_val)
        return lambda row: int(tbl[int(row[sup] @ pw)] ^ int(lr.random() < 0.15))

    ref = active_discover_bma(
        x, y, make_oracle(55), budget=12, mode="eig_full", allow_repeat=False,
        cand_pool_size=64, seed=77, exclude_rows=q,
    )
    fast = active_discover_fast(
        x, y, make_oracle(55), budget=12, mode="eig_full", allow_repeat=False,
        cand_pool_size=64, seed=77, exclude_rows=q,
    )
    assert np.array_equal(fast["final_x"].astype(np.intp), ref["final_x"].astype(np.intp))
    assert np.array_equal(fast["final_y"].astype(np.intp), ref["final_y"].astype(np.intp))
    assert fast["repeat_count"] == 0


def test_active_discover_fast_early_stop():
    x, y, q, _, sup, tbl = _make_novel(109, n=48, noise=0.0)
    pw = np.array([1, 2, 4, 8], dtype=np.intp)
    res = active_discover_fast(
        x, y, lambda row: int(tbl[int(row[sup] @ pw)]), budget=24,
        allow_repeat=False, stop_eig=0.05, cand_pool_size=64, seed=88, exclude_rows=q,
    )
    assert res["stopped_early"] is True
    assert res["queries_used"] < 24


def test_build_latent_features_shape_and_binary():
    rng = np.random.default_rng(110)
    x = rng.integers(0, 2, size=(20, 16), dtype=np.intp)
    feats = build_latent_features(x)
    assert feats.shape == (20, 600)
    assert set(np.unique(feats).tolist()).issubset({0, 1})


def test_select_diverse_features_unique_pairs():
    x, y, _, _, _ = _make_major_pairs(111, n=96, noise=0.0)
    top_lat, top_raw = select_diverse_features(x, y, k_lat=12, k_raw=4)
    assert len(top_lat) == 12 and len(top_raw) == 4
    n_pairs = len(_pairs_for_width(16))
    pair_ids = [int(i) % n_pairs for i in top_lat]
    assert len(set(pair_ids)) == 12, "Expected 12 distinct unordered pairs"
    assert len(set(top_raw.tolist())) == 4


def test_select_diverse_features_constant_y_no_nan():
    rng = np.random.default_rng(112)
    x = rng.integers(0, 2, size=(32, 16), dtype=np.intp)
    y = np.zeros(32, dtype=np.intp)
    top_lat, top_raw = select_diverse_features(x, y, k_lat=12, k_raw=4)
    assert len(top_lat) == 12 and len(top_raw) == 4


def test_hierarchical_bma_recovers_gated6_clean():
    x, y, q, t, _ = _make_gated6(113, n=120, noise=0.0)
    flat = hierarchical_bma(x, y, q, tiers=("flat",))
    hier = hierarchical_bma(x, y, q, tiers=("flat", "gated", "comp"))
    acc_flat = float(((flat["p"] >= 0.5) == t).mean())
    acc_hier = float(((hier["p"] >= 0.5) == t).mean())
    assert hier["tier_weights"]["gated"] > 0.7
    assert acc_hier >= acc_flat + 0.08


def test_hierarchical_bma_recovers_major_pairs_clean():
    x, y, q, t, _ = _make_major_pairs(114, n=120, noise=0.0)
    flat = hierarchical_bma(x, y, q, tiers=("flat",))
    hier = hierarchical_bma(x, y, q, tiers=("flat", "gated", "comp"))
    acc_flat = float(((flat["p"] >= 0.5) == t).mean())
    acc_hier = float(((hier["p"] >= 0.5) == t).mean())
    assert hier["tier_weights"]["comp"] > 0.5
    assert acc_hier >= 0.90 and acc_hier > acc_flat


def test_hierarchical_bma_flat_occam_preference_on_novel_clean():
    x, y, q, t, _, _ = _make_novel(115, n=64, noise=0.0)
    hier = hierarchical_bma(x, y, q, return_components=True)
    assert hier["tier_weights"]["flat"] > 0.65
    assert float(((hier["p"] >= 0.5) == t).mean()) >= 0.95
    assert abs(sum(hier["tier_weights"].values()) - 1.0) < 1e-12
    assert np.all((hier["q_noisy"] >= 0.0) & (hier["q_noisy"] <= 1.0))


def test_hierarchical_bma_subset_tiers_valid():
    x, y, q, _, _, _ = _make_novel(116, n=48, noise=0.15)
    for sub in (("flat",), ("flat", "gated"), ("flat", "comp"), ("flat", "gated", "comp")):
        r = hierarchical_bma(x, y, q, tiers=sub)
        assert set(r["tier_weights"].keys()) == set(sub)
        assert abs(sum(r["tier_weights"].values()) - 1.0) < 1e-12
        assert np.all(np.isfinite(r["p"]))


def test_active_discover_hier_distinct_no_leak_and_deterministic():
    x, y, q, _, fn = _make_major_pairs(117, n=48, noise=0.15)
    q_set = {tuple(row.tolist()) for row in q}
    init_set = {tuple(row.tolist()) for row in x}

    def run_once():
        lr = np.random.default_rng(200)
        return active_discover_hier(
            x, y, lambda row: int(fn(row[None, :])[0]) ^ int(lr.random() < 0.15),
            budget=12, allow_repeat=False, cand_pool_size=64, refresh_every=4,
            seed=303, exclude_rows=q,
        )

    r1 = run_once()
    r2 = run_once()
    assert r1["queries_used"] == 12
    assert r1["repeat_count"] == 0
    all_rows = [tuple(row.tolist()) for row in r1["final_x"]]
    assert len(set(all_rows) & q_set) == 0
    asked = all_rows[len(x) :]
    assert len(set(asked)) == 12
    assert len(set(asked) & init_set) == 0
    assert np.array_equal(r1["final_x"], r2["final_x"])
    assert np.array_equal(r1["final_y"], r2["final_y"])
    assert r1["tier_weight_trace"] == r2["tier_weight_trace"]


def test_hierarchical_bma_comp6_recovers():
    x, y, q, t, _ = _make_comp6(118, n=120, noise=0.0)
    hier = hierarchical_bma(x, y, q)
    assert float(((hier["p"] >= 0.5) == t).mean()) >= 0.85
