"""Focused unit tests for DIA-74 `experiments.nova.hbma_v2`."""

from __future__ import annotations

import numpy as np

from experiments.nova.hbma import (
    _eval_tier2_queries,
    _fit_tier2_gated,
    _pairs_for_width,
    hierarchical_bma,
)
from experiments.nova.hbma_v2 import (
    _quad_structures,
    active_discover_hier_v2,
    eval_tier2_fast,
    fit_tier2_fast,
    hierarchical_bma_v2,
    retrieve_comp_xor,
    select_diverse_mi_retrieved,
)


def _make_zero_corr(seed: int, kind: str, n: int = 96, noise: float = 0.0):
    rng = np.random.default_rng(seed)
    cols = rng.choice(16, 6, replace=False)

    def fn(arr: np.ndarray) -> np.ndarray:
        if kind == "parity6":
            return (
                arr[:, cols[0]]
                ^ arr[:, cols[1]]
                ^ arr[:, cols[2]]
                ^ arr[:, cols[3]]
                ^ arr[:, cols[4]]
                ^ arr[:, cols[5]]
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
    return x, y, q, fn(q), cols, fn


def _make_novel(seed: int, n: int = 64, noise: float = 0.0):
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


def test_fit_tier2_fast_exact_parity_clean_and_noisy():
    for seed, noise in ((201, 0.0), (202, 0.15)):
        x, y, q, _, _ = _make_cascade(seed, n=96, noise=noise)
        st_ref = _fit_tier2_gated(x, y)
        p_ref, q_ref = _eval_tier2_queries(st_ref, q)
        st_fast = fit_tier2_fast(x, y)
        p_fast, q_fast = eval_tier2_fast(st_fast, q)
        assert abs(st_ref["log_marginal"] - st_fast["log_marginal"]) < 1e-12
        assert np.max(np.abs(st_ref["eps_post"] - st_fast["eps_post"])) < 1e-12
        assert np.max(np.abs(p_ref - p_fast)) < 1e-12
        assert np.max(np.abs(q_ref - q_fast)) < 1e-12


def test_fit_tier2_fast_small_n_fallback():
    rng = np.random.default_rng(203)
    x = np.zeros((6, 16), dtype=np.intp)
    y = rng.integers(0, 2, size=6, dtype=np.intp)
    st = fit_tier2_fast(x, y)
    assert st["valid"] is False
    p, qv = eval_tier2_fast(st, x[:4])
    assert np.allclose(p, 0.5) and np.allclose(qv, 0.5)


def test_retrieve_comp_xor_recovers_clean_parity6():
    x, y, _, _, cols, _ = _make_zero_corr(204, "parity6", n=96, noise=0.0)
    triple, hits = retrieve_comp_xor(x, y, n_slices=48, slice_len=16, min_hits=3)
    assert triple is not None and hits == 48
    fi, qi, _ = triple
    quads, _, pairs = _quad_structures(16)
    got = set(pairs[fi % len(pairs)].tolist()) | set(quads[qi].tolist())
    assert got == set(cols.tolist())


def test_retrieve_comp_xor_recovers_clean_xor_gates6():
    x, y, _, _, cols, _ = _make_zero_corr(205, "xor_gates6", n=96, noise=0.0)
    triple, hits = retrieve_comp_xor(x, y, n_slices=48, slice_len=16, min_hits=3)
    assert triple is not None and hits == 48
    fi, qi, _ = triple
    quads, _, pairs = _quad_structures(16)
    got = set(pairs[fi % len(pairs)].tolist()) | set(quads[qi].tolist())
    assert got == set(cols.tolist())


def test_retrieve_comp_xor_rejects_random_noise():
    rng = np.random.default_rng(206)
    x = rng.integers(0, 2, size=(96, 16), dtype=np.intp)
    y = rng.integers(0, 2, size=96, dtype=np.intp)
    triple, hits = retrieve_comp_xor(x, y, n_slices=48, slice_len=16, min_hits=4)
    assert triple is None or hits < 6


def test_select_diverse_mi_retrieved_unique_pairs():
    x, y, _, _, _, _ = _make_zero_corr(207, "xor_gates6", n=96, noise=0.0)
    top_lat, top_raw, ret_hits = select_diverse_mi_retrieved(x, y, k_lat=12, k_raw=4)
    assert len(top_lat) == 12 and len(top_raw) == 4 and ret_hits == 48
    n_pairs = len(_pairs_for_width(16))
    pair_ids = [int(i) % n_pairs for i in top_lat]
    assert len(set(pair_ids)) == 12
    assert len(set(top_raw.tolist())) == 4


def test_select_diverse_mi_retrieved_constant_y_no_nan():
    rng = np.random.default_rng(208)
    x = rng.integers(0, 2, size=(48, 16), dtype=np.intp)
    y = np.zeros(48, dtype=np.intp)
    top_lat, top_raw, _ = select_diverse_mi_retrieved(x, y, k_lat=12, k_raw=4, use_retrieval=False)
    assert len(top_lat) == 12 and len(top_raw) == 4


def test_hierarchical_bma_v2_solves_parity6_clean():
    x, y, q, t, _, _ = _make_zero_corr(209, "parity6", n=96, noise=0.0)
    r_v2 = hierarchical_bma_v2(x, y, q, use_retrieval=True)
    acc_v2 = float(((r_v2["p"] >= 0.5) == t).mean())
    assert acc_v2 >= 0.98
    assert r_v2["tier_weights"]["comp"] > 0.95


def test_hierarchical_bma_v2_solves_xor_gates6_clean():
    x, y, q, t, _, _ = _make_zero_corr(210, "xor_gates6", n=96, noise=0.0)
    r_v1 = hierarchical_bma(x, y, q)
    r_v2 = hierarchical_bma_v2(x, y, q, use_retrieval=True)
    acc_v1 = float(((r_v1["p"] >= 0.5) == t).mean())
    acc_v2 = float(((r_v2["p"] >= 0.5) == t).mean())
    assert acc_v2 >= 0.98 and acc_v2 > acc_v1 + 0.15


def test_hierarchical_bma_v2_solves_cascade_clean():
    x, y, q, t, _ = _make_cascade(211, n=96, noise=0.0)
    r = hierarchical_bma_v2(x, y, q)
    assert float(((r["p"] >= 0.5) == t).mean()) >= 0.98
    assert r["tier_weights"]["gated"] > 0.90


def test_hierarchical_bma_v2_flat_occam_on_novel():
    x, y, q, t = _make_novel(212, n=64, noise=0.0)
    r = hierarchical_bma_v2(x, y, q, return_components=True)
    assert r["tier_weights"]["flat"] > 0.65
    assert float(((r["p"] >= 0.5) == t).mean()) >= 0.95
    assert abs(sum(r["tier_weights"].values()) - 1.0) < 1e-12
    assert np.all((r["q_noisy"] >= 0.0) & (r["q_noisy"] <= 1.0))


def test_hierarchical_bma_v2_subset_tiers():
    x, y, q, _ = _make_novel(213, n=48, noise=0.15)
    for sub in (("flat",), ("flat", "gated"), ("flat", "comp"), ("flat", "gated", "comp")):
        r = hierarchical_bma_v2(x, y, q, tiers=sub)
        assert set(r["tier_weights"].keys()) == set(sub)
        assert abs(sum(r["tier_weights"].values()) - 1.0) < 1e-12


def test_active_discover_hier_v2_distinct_no_leak_deterministic():
    x, y, q, _, _, fn = _make_zero_corr(214, "xor_gates6", n=48, noise=0.15)
    q_set = {tuple(row.tolist()) for row in q}
    init_set = {tuple(row.tolist()) for row in x}

    def run_once():
        lr = np.random.default_rng(500)
        return active_discover_hier_v2(
            x, y, lambda row: int(fn(row[None, :])[0]) ^ int(lr.random() < 0.15),
            budget=12, allow_repeat=False, cand_pool_size=64, refresh_every=4,
            seed=606, exclude_rows=q,
        )

    r1 = run_once()
    r2 = run_once()
    assert r1["queries_used"] == 12 and r1["repeat_count"] == 0
    all_rows = [tuple(row.tolist()) for row in r1["final_x"]]
    assert len(set(all_rows) & q_set) == 0
    asked = all_rows[len(x) :]
    assert len(set(asked)) == 12 and len(set(asked) & init_set) == 0
    assert np.array_equal(r1["final_x"], r2["final_x"])
    assert np.array_equal(r1["final_y"], r2["final_y"])


def test_active_discover_hier_v2_early_stop():
    x, y, q, _ = _make_novel(215, n=64, noise=0.0)
    res = active_discover_hier_v2(
        x, y, lambda row: 0, budget=16, allow_repeat=False, stop_eig=0.99,
        cand_pool_size=32, seed=707, exclude_rows=q,
    )
    assert res["stopped_early"] is True and res["queries_used"] < 16
