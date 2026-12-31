"""Fast Tier-2 Gating & Meet-in-the-Middle Retrieval for Zero-Correlation 6-Input Circuits.

DIA-74 core module (`BALAH / Janus Nova`). Leaves `bma.py` and `hbma.py` untouched:
  1. `fit_tier2_fast` / `eval_tier2_fast`: Exact `< 1e-12` Tier-2 (`gated`) acceleration using
     `int32` addressing, single `reduceat` per side, active-gate pruning (`>= 1e-7`), and
     contiguous per-order `np.einsum` weight folding directly into four `(4090,)` vectors.
  2. `retrieve_comp_xor`: 48-slice Meet-in-the-Middle bucket hashing finding disjoint
     `parity4(a,b,c,d) ^ g(e,f) == y` (or `~y`) signatures that zero-correlation ranking misses.
  3. `select_diverse_mi_retrieved`: Exact 1-feature Noisy-Boolean marginal log-likelihood ranking
     combined with top retrieved 3-gate XOR triples (guaranteed <= 1 gate per unordered pair).
  4. `hierarchical_bma_v2` / `active_discover_hier_v2`: Unified 3-tier BMA and echo-safe active
     discovery using fast Tier-2 and retrieval-augmented MI Tier-3.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from itertools import combinations
from typing import Any

import numpy as np

from .bma import EPS_GRID, H_EPS, LOG_EPS_PRIOR, _bin_entropy
from .hbma import (
    DEFAULT_TIER_PRIOR,
    TIER_ORDER,
    IncrementalBMA,
    _default_layouts,
    _ensure_tables_capacity,
    _eval_tier3_queries,
    _eval_tier_layout,
    _pairs_for_width,
    _tier3_adjustment,
    build_latent_features,
)

_SPLITS_15 = (
    (0, 15, 0, 30, 2),
    (15, 120, 30, 450, 4),
    (120, 575, 450, 4090, 8),
)


@lru_cache(maxsize=2)
def _quad_structures(width: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(quads, quad_pair_ids, pair_cols)` for Meet-in-the-Middle 6-input retrieval."""
    pairs = _pairs_for_width(width)
    pair_idx = {(int(p[0]), int(p[1])): i for i, p in enumerate(pairs)}
    quads = np.asarray(list(combinations(range(width), 4)), dtype=np.intp)
    quad_pair_ids = np.empty((len(quads), 6), dtype=np.intp)
    for qi, (a, b, c, d) in enumerate(quads.tolist()):
        quad_pair_ids[qi] = (
            pair_idx[(a, b)],
            pair_idx[(c, d)],
            pair_idx[(a, c)],
            pair_idx[(b, d)],
            pair_idx[(a, d)],
            pair_idx[(b, c)],
        )
    return quads, quad_pair_ids, pairs


def fit_tier2_fast(x: np.ndarray, y: np.ndarray, *, need_clean: bool = True) -> dict[str, Any]:
    """Exact fast Tier-2 (`gated`) depth-1 split fit under shared `eps` (parity `< 1e-12`)."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    l15_3 = _default_layouts()["L15_3"]
    off15, nc15, pr15, cd15, _, _ = l15_3
    off15_i32 = off15.astype(np.int32)
    ll_tab, p1_tab, q1_tab = _ensure_tables_capacity(max(len(yi), 64))
    n_eps = len(EPS_GRID)
    log_16 = math.log(16.0)

    ll2_ge = np.full((16, n_eps), -1e18, dtype=np.float64)
    raw_cache: dict[int, tuple[Any, ...]] = {}

    for g in range(16):
        m0 = xi[:, g] == 0
        m1 = ~m0
        if int(m0.sum()) < 4 or int(m1.sum()) < 4:
            continue
        cols = [c for c in range(16) if c != g]

        x0 = xi[m0][:, cols].astype(np.float32)
        y0 = yi[m0]
        ax0 = (x0 @ cd15).astype(np.int32) + off15_i32[None, :]
        neg0, pos0 = np.bincount((ax0 + y0[:, None] * nc15).ravel(), minlength=2 * nc15).reshape(
            2, nc15
        )
        ll0 = np.add.reduceat(ll_tab[:, neg0, pos0], off15, axis=1) - pr15[None, :]
        m0_r = ll0.max(axis=1, keepdims=True)
        e0 = np.exp(ll0 - m0_r)
        z0 = e0.sum(axis=1)
        l0_e = m0_r[:, 0] + np.log(np.maximum(z0, 1e-300))

        x1 = xi[m1][:, cols].astype(np.float32)
        y1 = yi[m1]
        ax1 = (x1 @ cd15).astype(np.int32) + off15_i32[None, :]
        neg1, pos1 = np.bincount((ax1 + y1[:, None] * nc15).ravel(), minlength=2 * nc15).reshape(
            2, nc15
        )
        ll1 = np.add.reduceat(ll_tab[:, neg1, pos1], off15, axis=1) - pr15[None, :]
        m1_r = ll1.max(axis=1, keepdims=True)
        e1 = np.exp(ll1 - m1_r)
        z1 = e1.sum(axis=1)
        l1_e = m1_r[:, 0] + np.log(np.maximum(z1, 1e-300))

        ll2_ge[g] = l0_e + l1_e + LOG_EPS_PRIOR - log_16
        raw_cache[g] = (cols, neg0, pos0, e0, z0, neg1, pos1, e1, z1)

    if not raw_cache:
        return {
            "valid": False,
            "log_marginal": -1e18,
            "eps_post": np.full(n_eps, 1.0 / n_eps, dtype=np.float64),
            "eps_hat": float(EPS_GRID.mean()),
            "gates": {},
            "off_i32": off15_i32,
            "cd": cd15,
        }

    m2 = float(ll2_ge.max())
    exp2 = np.exp(ll2_ge - m2)
    z2 = float(exp2.sum())
    log_marg = m2 + math.log(max(z2, 1e-300))
    w2 = exp2 / max(z2, 1e-300)
    eps_post = w2.sum(axis=0)

    gates: dict[int, tuple[list[int], np.ndarray | None, np.ndarray, np.ndarray | None, np.ndarray]] = {}
    for g, (cols, neg0, pos0, e0, z0, neg1, pos1, e1, z1) in raw_cache.items():
        wg = w2[g]
        if float(wg.sum()) < 1e-7:
            continue
        w0_j = (wg / np.maximum(z0, 1e-300))[:, None] * e0
        w1_j = (wg / np.maximum(z1, 1e-300))[:, None] * e1
        p0_sum: np.ndarray | None = np.empty(nc15, dtype=np.float64) if need_clean else None
        q0_sum = np.empty(nc15, dtype=np.float64)
        p1_sum: np.ndarray | None = np.empty(nc15, dtype=np.float64) if need_clean else None
        q1_sum = np.empty(nc15, dtype=np.float64)
        qv0 = q1_tab[:, neg0, pos0]
        qv1 = q1_tab[:, neg1, pos1]
        if need_clean and p0_sum is not None and p1_sum is not None:
            pv0 = p1_tab[:, neg0, pos0]
            pv1 = p1_tab[:, neg1, pos1]
            for g0, g1, c0, c1, ar in _SPLITS_15:
                ngk = g1 - g0
                p0_sum[c0:c1] = np.einsum(
                    "eg,egc->gc", w0_j[:, g0:g1], pv0[:, c0:c1].reshape(n_eps, ngk, ar)
                ).ravel()
                q0_sum[c0:c1] = np.einsum(
                    "eg,egc->gc", w0_j[:, g0:g1], qv0[:, c0:c1].reshape(n_eps, ngk, ar)
                ).ravel()
                p1_sum[c0:c1] = np.einsum(
                    "eg,egc->gc", w1_j[:, g0:g1], pv1[:, c0:c1].reshape(n_eps, ngk, ar)
                ).ravel()
                q1_sum[c0:c1] = np.einsum(
                    "eg,egc->gc", w1_j[:, g0:g1], qv1[:, c0:c1].reshape(n_eps, ngk, ar)
                ).ravel()
        else:
            for g0, g1, c0, c1, ar in _SPLITS_15:
                ngk = g1 - g0
                q0_sum[c0:c1] = np.einsum(
                    "eg,egc->gc", w0_j[:, g0:g1], qv0[:, c0:c1].reshape(n_eps, ngk, ar)
                ).ravel()
                q1_sum[c0:c1] = np.einsum(
                    "eg,egc->gc", w1_j[:, g0:g1], qv1[:, c0:c1].reshape(n_eps, ngk, ar)
                ).ravel()
        gates[g] = (cols, p0_sum, q0_sum, p1_sum, q1_sum)

    return {
        "valid": bool(gates),
        "log_marginal": log_marg,
        "eps_post": eps_post,
        "eps_hat": float(eps_post @ EPS_GRID),
        "gates": gates,
        "off_i32": off15_i32,
        "cd": cd15,
    }


def eval_tier2_fast(
    state: dict[str, Any], q: np.ndarray, *, need_clean: bool = True
) -> tuple[np.ndarray | None, np.ndarray]:
    """Evaluate fast Tier-2 state on query rows `q` returning `(clean_p_or_none, noisy_q)`."""
    qf = np.asarray(q, dtype=np.intp)
    if not state["valid"] or len(qf) == 0:
        half = np.full(len(qf), 0.5, dtype=np.float64)
        return (half if need_clean else None), half
    qf32 = qf.astype(np.float32)
    off_i32 = state["off_i32"]
    cd = state["cd"]
    p_out = np.zeros(len(qf), dtype=np.float64) if need_clean else None
    q_out = np.zeros(len(qf), dtype=np.float64)
    for g, (cols, p0s, q0s, p1s, q1s) in state["gates"].items():
        qm0 = qf[:, g] == 0
        qm1 = ~qm0
        if qm0.any():
            aq0 = (qf32[qm0][:, cols] @ cd).astype(np.int32) + off_i32[None, :]
            if p_out is not None and p0s is not None:
                p_out[qm0] += p0s[aq0].sum(axis=1)
            q_out[qm0] += q0s[aq0].sum(axis=1)
        if qm1.any():
            aq1 = (qf32[qm1][:, cols] @ cd).astype(np.int32) + off_i32[None, :]
            if p_out is not None and p1s is not None:
                p_out[qm1] += p1s[aq1].sum(axis=1)
            q_out[qm1] += q1s[aq1].sum(axis=1)
    return p_out, q_out


def retrieve_comp_xor(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_slices: int = 48,
    slice_len: int = 16,
    min_hits: int = 3,
    feats: np.ndarray | None = None,
) -> tuple[tuple[int, int, int] | None, int]:
    """Find disjoint `parity4(a,b,c,d) ^ g(e,f) == y` (or `~y`) via complement-invariant hashing.

    Returns `(best_triple_or_none, top_hit_count)` where `best_triple` is `(fi, qi, count)`.
    """
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    n, d = xi.shape
    sl = min(int(slice_len), n)
    if sl < 10 or d != 16:
        return None, 0
    quads, _, pairs = _quad_structures(16)
    f_mat = build_latent_features(xi) if feats is None else feats
    q_par = xi[:, quads[:, 0]] ^ xi[:, quads[:, 1]] ^ xi[:, quads[:, 2]] ^ xi[:, quads[:, 3]]
    weights = 1 << np.arange(sl, dtype=np.int32)
    mask = (1 << sl) - 1
    rng = np.random.default_rng(74074 + n)
    triple_hits: dict[tuple[int, int], int] = {}
    n_pairs = len(pairs)

    for _ in range(int(n_slices)):
        rows = rng.choice(n, size=sl, replace=False)
        ys = int(yi[rows] @ weights)
        f_codes = (f_mat[rows].T @ weights) ^ ys
        f_keys = np.minimum(f_codes, f_codes ^ mask)
        q_codes = q_par[rows].T @ weights
        q_keys = np.minimum(q_codes, q_codes ^ mask)

        # Dictionary built on 600 latent gates (3x smaller than 1820 quads)
        f_map: dict[int, list[int]] = {}
        for fi, ck in enumerate(f_keys.tolist()):
            f_map.setdefault(ck, []).append(fi)
        for qi, ck in enumerate(q_keys.tolist()):
            fis = f_map.get(ck)
            if fis is None:
                continue
            qc = quads[qi]
            q0, q1, q2, q3 = int(qc[0]), int(qc[1]), int(qc[2]), int(qc[3])
            for fi in fis:
                p_idx = fi % n_pairs
                p0 = int(pairs[p_idx, 0])
                p1 = int(pairs[p_idx, 1])
                if p0 not in (q0, q1, q2, q3) and p1 not in (q0, q1, q2, q3):
                    key = (fi, qi)
                    triple_hits[key] = triple_hits.get(key, 0) + 1

    if not triple_hits:
        return None, 0
    best_key, best_cnt = max(triple_hits.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
    if best_cnt >= int(min_hits):
        return (best_key[0], best_key[1], int(best_cnt)), int(best_cnt)
    return None, int(best_cnt)


def select_diverse_mi_retrieved(
    x: np.ndarray,
    y: np.ndarray,
    *,
    k_lat: int = 12,
    k_raw: int = 4,
    use_retrieval: bool = True,
    n_slices: int = 48,
    slice_len: int = 16,
    min_hits: int = 3,
    feats: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Select pair-diverse latent gates using exact 1-feature Noisy-Boolean log-likelihood + retrieval.

    Returns `(top_lat_indices, top_raw_indices, retrieval_top_hits)`.
    """
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    n, d = xi.shape
    ll_tab, _, _ = _ensure_tables_capacity(max(n, 64))
    n_pairs = math.comb(d, 2)
    f_mat = build_latent_features(xi) if feats is None else feats

    y1 = yi[:, None]
    y0 = 1 - y1
    f0 = 1 - f_mat
    n1_f1 = (f_mat & y1).sum(axis=0)
    n0_f1 = (f_mat & y0).sum(axis=0)
    n1_f0 = (f0 & y1).sum(axis=0)
    n0_f0 = (f0 & y0).sum(axis=0)
    ll_e = ll_tab[:, n0_f0, n1_f0] + ll_tab[:, n0_f1, n1_f1] + LOG_EPS_PRIOR[:, None]
    m_f = ll_e.max(axis=0)
    f_scores = m_f + np.log(np.exp(ll_e - m_f[None, :]).sum(axis=0))

    gate_mat = f_scores.reshape(5, n_pairs)
    best_gate = np.argmax(gate_mat, axis=0)
    best_pair_score = gate_mat[best_gate, np.arange(n_pairs)]

    r0 = 1 - xi
    rn1_1 = (xi & y1).sum(axis=0)
    rn0_1 = (xi & y0).sum(axis=0)
    rn1_0 = (r0 & y1).sum(axis=0)
    rn0_0 = (r0 & y0).sum(axis=0)
    rll = ll_tab[:, rn0_0, rn1_0] + ll_tab[:, rn0_1, rn1_1] + LOG_EPS_PRIOR[:, None]
    m_r = rll.max(axis=0)
    r_scores = m_r + np.log(np.exp(rll - m_r[None, :]).sum(axis=0))
    top_raw = np.argsort(-r_scores, kind="stable")[:k_raw].astype(np.intp)

    chosen_lat: list[int] = []
    used_pairs: set[int] = set()
    ret_hits = 0
    if use_retrieval and d == 16 and n >= 14:
        sl = 14 if n < 64 else int(slice_len)
        triple, ret_hits = retrieve_comp_xor(
            xi, yi, n_slices=n_slices, slice_len=sl, min_hits=min_hits, feats=f_mat
        )
        if triple is not None:
            fi, qi, _ = triple
            _, quad_pair_ids, _ = _quad_structures(16)
            pids = quad_pair_ids[qi].tolist()
            # Choose the disjoint pairing maximizing exact 1-feature marginal evidence
            pairings = ((pids[0], pids[1]), (pids[2], pids[3]), (pids[4], pids[5]))
            p1, p2 = max(
                pairings,
                key=lambda pr: (float(best_pair_score[pr[0]] + best_pair_score[pr[1]]), -pr[0], -pr[1]),
            )
            chosen_lat.extend([fi, int(p1), int(p2)])
            used_pairs.update([fi % n_pairs, int(p1), int(p2)])

    order_pairs = np.argsort(-best_pair_score, kind="stable").tolist()
    for pid in order_pairs:
        if len(chosen_lat) >= k_lat:
            break
        if pid in used_pairs:
            continue
        chosen_lat.append(int(best_gate[pid] * n_pairs + pid))
        used_pairs.add(int(pid))

    return np.asarray(chosen_lat[:k_lat], dtype=np.intp), top_raw, ret_hits


def _fit_tier3_v2(
    x: np.ndarray, y: np.ndarray, *, use_retrieval: bool = True, n_slices: int = 48
) -> dict[str, Any]:
    """Fit cached Tier-3 (`comp`) state using exact MI + Meet-in-the-Middle XOR retrieval."""
    l16_3 = _default_layouts()["L16_3"]
    off, _, _, cd, c2g, _ = l16_3
    t3_adj = _tier3_adjustment(16, 12, 3)
    f_x = build_latent_features(x)
    top_lat, top_raw, ret_hits = select_diverse_mi_retrieved(
        x, y, k_lat=12, k_raw=4, use_retrieval=use_retrieval, n_slices=n_slices, feats=f_x
    )
    z_x = np.hstack([f_x[:, top_lat], x[:, top_raw]])
    res = _eval_tier_layout(z_x, y, None, l16_3, extra_adj=t3_adj)
    _, p1_tab, q1_tab = _ensure_tables_capacity(max(len(y), 64))
    p_cell = (res["w_eg"][:, c2g] * p1_tab[:, res["neg"], res["pos"]]).sum(axis=0)
    q_cell = (res["w_eg"][:, c2g] * q1_tab[:, res["neg"], res["pos"]]).sum(axis=0)
    return {
        "log_marginal": res["log_marginal"],
        "eps_post": res["eps_post"],
        "eps_hat": res["eps_hat"],
        "top_lat": top_lat,
        "top_raw": top_raw,
        "retrieval_hits": ret_hits,
        "p_cell": p_cell,
        "q_cell": q_cell,
        "off": off,
        "cd": cd,
    }


def hierarchical_bma_v2(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    tiers: Sequence[str] = TIER_ORDER,
    tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
    use_retrieval: bool = True,
    return_components: bool = False,
) -> dict[str, Any]:
    """Unified normalized 3-tier BMA with fast Tier-2 and MI+retrieval Tier-3."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    qi = None if q is None else np.asarray(q, dtype=np.intp)
    active_tiers = tuple(tiers)
    if not active_tiers:
        raise ValueError("At least one tier must be requested")
    prior_map = dict(zip(TIER_ORDER, tier_prior, strict=True))
    raw_priors = np.array([float(prior_map[t]) for t in active_tiers], dtype=np.float64)
    raw_priors /= raw_priors.sum()
    log_priors = np.log(raw_priors)

    tier_lls: list[float] = []
    tier_p: list[np.ndarray] = []
    tier_q: list[np.ndarray] = []
    tier_eps_post: list[np.ndarray] = []
    tier_eps_hat: list[float] = []
    ret_hits = 0

    for t in active_tiers:
        if t == "flat":
            res1 = _eval_tier_layout(xi, yi, qi, _default_layouts()["L16_4"])
            tier_lls.append(res1["log_marginal"])
            tier_eps_post.append(res1["eps_post"])
            tier_eps_hat.append(res1["eps_hat"])
            if qi is not None:
                tier_p.append(res1["p"])
                tier_q.append(res1["q"])
        elif t == "gated":
            st2 = fit_tier2_fast(xi, yi)
            tier_lls.append(st2["log_marginal"])
            tier_eps_post.append(st2["eps_post"])
            tier_eps_hat.append(st2["eps_hat"])
            if qi is not None:
                p2, q2 = eval_tier2_fast(st2, qi)
                tier_p.append(p2)
                tier_q.append(q2)
        elif t == "comp":
            st3 = _fit_tier3_v2(xi, yi, use_retrieval=use_retrieval)
            ret_hits = int(st3["retrieval_hits"])
            tier_lls.append(st3["log_marginal"])
            tier_eps_post.append(st3["eps_post"])
            tier_eps_hat.append(st3["eps_hat"])
            if qi is not None:
                p3, q3 = _eval_tier3_queries(st3, qi)
                tier_p.append(p3)
                tier_q.append(q3)
        else:
            raise ValueError(f"Unknown tier: {t!r}")

    scores = np.asarray(tier_lls, dtype=np.float64) + log_priors
    ms = float(scores.max())
    tw = np.exp(scores - ms)
    log_marg = ms + math.log(float(tw.sum()))
    tw /= tw.sum()
    tier_weights = {t: float(tw[i]) for i, t in enumerate(active_tiers)}
    eps_hat = float(sum(tw[i] * tier_eps_hat[i] for i in range(len(active_tiers))))
    noise_floor = float(sum(tw[i] * float(tier_eps_post[i] @ H_EPS) for i in range(len(active_tiers))))

    p_comb = None
    q_comb = None
    if qi is not None:
        p_comb = sum(tw[i] * tier_p[i] for i in range(len(active_tiers)))
        q_comb = sum(tw[i] * tier_q[i] for i in range(len(active_tiers)))

    out: dict[str, Any] = {
        "p": p_comb,
        "tier_weights": tier_weights,
        "log_marginal": log_marg,
        "eps_hat": eps_hat,
        "noise_floor": noise_floor,
        "retrieval_hits": ret_hits,
    }
    if return_components:
        out["q_noisy"] = q_comb
        out["tier_log_marginals"] = {t: float(tier_lls[i]) for i, t in enumerate(active_tiers)}
    return out


def active_discover_hier_v2(
    x_init: np.ndarray,
    y_init: np.ndarray,
    oracle_fn: Callable[[np.ndarray], int],
    *,
    budget: int = 48,
    tiers: Sequence[str] = TIER_ORDER,
    tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
    allow_repeat: bool = False,
    stop_eig: float = 0.0,
    cand_pool_size: int = 96,
    refresh_every: int = 4,
    use_retrieval: bool = True,
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
) -> dict[str, Any]:
    """Echo-safe hierarchical v2 active discovery with fast Tier-2 and retrieval-backed Tier-3."""
    xa = np.asarray(x_init, dtype=np.intp).copy()
    ya = np.asarray(y_init, dtype=np.intp).copy()
    n_init, d = xa.shape
    rng = np.random.default_rng(seed)

    active_tiers = tuple(tiers)
    prior_map = dict(zip(TIER_ORDER, tier_prior, strict=True))
    raw_priors = np.array([float(prior_map[t]) for t in active_tiers], dtype=np.float64)
    raw_priors /= raw_priors.sum()
    log_priors = np.log(raw_priors)

    excluded: set[tuple[int, ...]] = set()
    if exclude_rows is not None:
        for row in np.asarray(exclude_rows, dtype=np.intp):
            excluded.add(tuple(row.tolist()))
    seen_rows: set[tuple[int, ...]] = {tuple(row.tolist()) for row in xa}

    use_flat = "flat" in active_tiers
    use_gated = "gated" in active_tiers
    use_comp = "comp" in active_tiers
    flat_eng = (
        IncrementalBMA(xa, ya, max_n=max(128, n_init + int(budget) + 8)) if use_flat else None
    )
    st2: dict[str, Any] | None = None
    st3: dict[str, Any] | None = None
    refresh_count = 0

    def _refresh_hi(cur_x: np.ndarray, cur_y: np.ndarray, *, final: bool = False) -> None:
        nonlocal st2, st3, refresh_count
        if use_gated:
            st2 = fit_tier2_fast(cur_x, cur_y, need_clean=final)
        if use_comp:
            if final:
                st3 = _fit_tier3_v2(
                    cur_x, cur_y, use_retrieval=(use_retrieval and len(cur_y) >= 32), n_slices=48
                )
            else:
                do_ret = use_retrieval and len(cur_y) >= 32 and (refresh_count % 2 == 0)
                st3 = _fit_tier3_v2(cur_x, cur_y, use_retrieval=do_ret, n_slices=24)
        refresh_count += 1

    _refresh_hi(xa, ya)

    eps_trace: list[float] = []
    eig_trace: list[float] = []
    tier_trace: list[dict[str, float]] = []
    repeat_count = 0
    queries_used = 0
    stopped_early = False

    for step in range(int(budget)):
        if step > 0 and (use_gated or use_comp) and (step % max(1, int(refresh_every)) == 0):
            _refresh_hi(xa, ya)

        n_fresh = cand_pool_size if not allow_repeat else max(16, cand_pool_size - min(32, len(xa)))
        fresh: list[np.ndarray] = []
        tries = 0
        max_tries = n_fresh * 20 + 200
        while len(fresh) < n_fresh and tries < max_tries:
            tries += 1
            cand = rng.integers(0, 2, size=d, dtype=np.intp)
            ct = tuple(cand.tolist())
            if ct in excluded or ((not allow_repeat) and (ct in seen_rows)):
                continue
            fresh.append(cand)

        if allow_repeat:
            hist_tail = xa[-min(32, len(xa)) :]
            cands_list = fresh + [row for row in hist_tail if tuple(row.tolist()) not in excluded]
        else:
            cands_list = fresh
        if not cands_list:
            stopped_early = True
            break

        cand_x = np.asarray(cands_list, dtype=np.intp)
        t_lls: list[float] = []
        t_qs: list[np.ndarray] = []
        t_nf: list[float] = []
        t_eps: list[float] = []
        for t in active_tiers:
            if t == "flat" and flat_eng is not None:
                fp = flat_eng.posterior()
                qf, nf = flat_eng.noisy_probs(cand_x, w_thresh=1e-6)
                t_lls.append(fp["log_marginal"])
                t_qs.append(qf)
                t_nf.append(nf)
                t_eps.append(fp["eps_hat"])
            elif t == "gated" and st2 is not None:
                _, q2 = eval_tier2_fast(st2, cand_x, need_clean=False)
                t_lls.append(st2["log_marginal"])
                t_qs.append(q2)
                t_nf.append(float(st2["eps_post"] @ H_EPS))
                t_eps.append(st2["eps_hat"])
            elif t == "comp" and st3 is not None:
                _, q3 = _eval_tier3_queries(st3, cand_x)
                t_lls.append(st3["log_marginal"])
                t_qs.append(q3)
                t_nf.append(float(st3["eps_post"] @ H_EPS))
                t_eps.append(st3["eps_hat"])

        sc = np.asarray(t_lls, dtype=np.float64) + log_priors
        ms = float(sc.max())
        tw = np.exp(sc - ms)
        tw /= tw.sum()
        q_hier = sum(tw[i] * t_qs[i] for i in range(len(active_tiers)))
        nf_hier = float(sum(tw[i] * t_nf[i] for i in range(len(active_tiers))))
        eps_hier = float(sum(tw[i] * t_eps[i] for i in range(len(active_tiers))))
        eig = np.maximum(0.0, _bin_entropy(q_hier) - nf_hier)
        max_eig = float(eig.max())

        eps_trace.append(round(eps_hier, 6))
        eig_trace.append(round(max_eig, 6))
        tier_trace.append({t: round(float(tw[i]), 4) for i, t in enumerate(active_tiers)})

        if stop_eig > 0.0 and max_eig < float(stop_eig):
            stopped_early = True
            break

        best_i = int(np.argmax(eig))
        xq = cand_x[best_i]
        qt = tuple(xq.tolist())
        if qt in seen_rows:
            repeat_count += 1
        seen_rows.add(qt)
        yq = int(oracle_fn(xq))
        if flat_eng is not None:
            flat_eng.observe(xq, yq)
        xa = np.vstack([xa, xq[None, :]])
        ya = np.concatenate([ya, [yq]])
        queries_used += 1

    _refresh_hi(xa, ya, final=True)
    return {
        "final_x": xa,
        "final_y": ya,
        "n_init": n_init,
        "queries_used": queries_used,
        "repeat_count": repeat_count,
        "stopped_early": stopped_early,
        "eps_hat_trace": eps_trace,
        "max_eig_trace": eig_trace,
        "tier_weight_trace": tier_trace,
        "tiers": active_tiers,
        "tier_prior": tuple(float(p) for p in raw_priors),
    }


__all__ = [
    "active_discover_hier_v2",
    "eval_tier2_fast",
    "fit_tier2_fast",
    "hierarchical_bma_v2",
    "retrieve_comp_xor",
    "select_diverse_mi_retrieved",
]
