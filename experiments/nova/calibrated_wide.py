"""Post-Selection Uncertainty Calibration & Independent Verification for Wide-World Discovery.

DIA-79 core module (`BALAH / Janus Nova`). Leaves all prior modules (`bma.py`, `hbma.py`,
`hbma_v2.py`, `meta_hbma.py`, `continual_hbma.py`, `continual_hbma_v2.py`, `neuro_bma.py`)
completely untouched.

Selection-Proof Subspace Marginal Lower Bound Theorem:
    For ANY data-dependent selector C_hat(X, y) of size k_sub <= D over ambient width D:
        Z_struct(C_hat; D) = sum_{S subset C_hat} P_D(S) P(y | X_S)
                          <= sum_{S subset [D]}   P_D(S) P(y | X_S) = Z_struct(D),
    where P_D(S) is the exact ambient-width hierarchical prior over all D inputs.
    Therefore under H_0 (y independent of X), E_{H_0}[Z_struct(C_hat; D) / Z_null] <= 1
    UNCONDITIONALLY without sample loss, for arbitrarily adaptive selection rules!

Implements 7 competing calibration / verification mechanisms plus 7 adversarial null/shift
control generators, width-calibrated active discovery, and proper calibration metrics.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from .bma import EPS_GRID, H_EPS, LOG_EPS_PRIOR
from .continual_hbma import calibrated_meta_bma
from .hbma import (
    DEFAULT_TIER_PRIOR,
    _default_layouts,
    _ensure_tables_capacity,
    _eval_tier3_queries,
    _eval_tier_layout,
    _groups_upto,
    _tier3_adjustment,
    build_latent_features,
)
from .hbma_v2 import _SPLITS_15, eval_tier2_fast, select_diverse_mi_retrieved
from .meta_hbma import active_discover_meta, null_log_marginal
from .neuro_bma import (
    WIDE_FAMILIES,
    NovaScoutV2,
    WideSkillBank,
    WideSkillSlot,
    build_wide_world,
    neuro_bma_predict,
    select_top_k,
)


def _sigmoid(z: float) -> float:
    zc = max(-60.0, min(60.0, float(z)))
    return 1.0 / (1.0 + math.exp(-zc))


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -1e18
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


@lru_cache(maxsize=64)
def _width_adjustments(k_sub: int, ambient_d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return `(flat_adj, branch15_adj, comp_adj, gate_shift)` for exact ambient-width priors.

    All adjustments are <= 0.0 and equal 0.0 identically whenever `ambient_d == k_sub`.
    """
    if ambient_d < k_sub:
        raise ValueError(f"ambient_d={ambient_d} must be >= k_sub={k_sub}")

    # Tier 1 (`flat`): orders 1..4 over k_sub vs ambient_d
    flat_groups = _groups_upto(k_sub, 4)
    flat_adj_list: list[float] = []
    for k, g in enumerate(flat_groups, 1):
        delta = _log_comb(k_sub, k) - _log_comb(ambient_d, k)
        flat_adj_list.extend([delta] * len(g))
    flat_adj = np.asarray(flat_adj_list, dtype=np.float64)

    # Tier 2 (`gated`): gate choice log(k_sub / D) + branch orders 1..3 over (k_sub-1) vs (D-1)
    gate_shift = math.log(float(k_sub) / float(ambient_d))
    br_groups = _groups_upto(k_sub - 1, 3)
    br_adj_list: list[float] = []
    for k, g in enumerate(br_groups, 1):
        delta = _log_comb(k_sub - 1, k) - _log_comb(ambient_d - 1, k)
        br_adj_list.extend([delta] * len(g))
    branch_adj = np.asarray(br_adj_list, dtype=np.float64)

    # Tier 3 (`comp`): latent universe N_u(D) = 5 * comb(D, 2) + D, orders 1..3
    nu_sub = 5 * math.comb(k_sub, 2) + k_sub
    nu_amb = 5 * math.comb(ambient_d, 2) + ambient_d
    comp_groups = _groups_upto(k_sub, 3)
    comp_adj_list: list[float] = []
    for k, g in enumerate(comp_groups, 1):
        n_sub_valid = math.comb(nu_sub, k) - math.comb(k_sub, k)
        n_amb_valid = math.comb(nu_amb, k) - math.comb(ambient_d, k)
        delta = math.log(float(n_sub_valid)) - math.log(float(n_amb_valid))
        comp_adj_list.extend([delta] * len(g))
    comp_adj = np.asarray(comp_adj_list, dtype=np.float64)

    return flat_adj, branch_adj, comp_adj, float(gate_shift)


def fit_tier2_width_adjusted(
    x: np.ndarray,
    y: np.ndarray,
    *,
    ambient_d: int,
    need_clean: bool = True,
) -> dict[str, Any]:
    """Exact fast Tier-2 (`gated`) fit with ambient-width combinatorial prior adjustment."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    k_sub = xi.shape[1]
    _, br_adj, _, gate_shift = _width_adjustments(k_sub, ambient_d)
    l15_3 = _default_layouts()["L15_3"]
    off15, nc15, pr15, cd15, _, _ = l15_3
    off15_i32 = off15.astype(np.int32)
    ll_tab, p1_tab, q1_tab = _ensure_tables_capacity(max(len(yi), 64))
    n_eps = len(EPS_GRID)
    log_k = math.log(float(k_sub))

    ll2_ge = np.full((k_sub, n_eps), -1e18, dtype=np.float64)
    raw_cache: dict[int, tuple[Any, ...]] = {}

    for g in range(k_sub):
        m0 = xi[:, g] == 0
        m1 = ~m0
        if int(m0.sum()) < 4 or int(m1.sum()) < 4:
            continue
        cols = [c for c in range(k_sub) if c != g]

        x0 = xi[m0][:, cols].astype(np.float32)
        y0 = yi[m0]
        ax0 = (x0 @ cd15).astype(np.int32) + off15_i32[None, :]
        neg0, pos0 = np.bincount((ax0 + y0[:, None] * nc15).ravel(), minlength=2 * nc15).reshape(
            2, nc15
        )
        ll0 = np.add.reduceat(ll_tab[:, neg0, pos0], off15, axis=1) - pr15[None, :] + br_adj[None, :]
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
        ll1 = np.add.reduceat(ll_tab[:, neg1, pos1], off15, axis=1) - pr15[None, :] + br_adj[None, :]
        m1_r = ll1.max(axis=1, keepdims=True)
        e1 = np.exp(ll1 - m1_r)
        z1 = e1.sum(axis=1)
        l1_e = m1_r[:, 0] + np.log(np.maximum(z1, 1e-300))

        ll2_ge[g] = l0_e + l1_e + LOG_EPS_PRIOR - log_k + gate_shift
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


def _fit_tier3_width_adjusted(
    x: np.ndarray,
    y: np.ndarray,
    *,
    ambient_d: int,
    use_retrieval: bool = False,
    n_slices: int = 48,
) -> dict[str, Any]:
    """Exact Tier-3 (`comp`) fit with ambient-width combinatorial prior adjustment."""
    k_sub = x.shape[1]
    _, _, comp_adj, _ = _width_adjustments(k_sub, ambient_d)
    l16_3 = _default_layouts()["L16_3"]
    off, _, _, cd, c2g, _ = l16_3
    t3_adj = _tier3_adjustment(k_sub, 12, 3) + comp_adj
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


def width_adjusted_meta_bma(
    x_sub: np.ndarray,
    y: np.ndarray,
    q_sub: np.ndarray | None,
    *,
    ambient_d: int,
    null_prior: float = 0.50,
    abstain_thresh: float = 0.75,
    tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
    use_retrieval: bool = False,
    return_components: bool = False,
) -> dict[str, Any]:
    """4-tier Meta-BMA with exact ambient-width combinatorial prior over `ambient_d` inputs.

    Matches `calibrated_meta_bma` identically (< 1e-12) when `ambient_d == x_sub.shape[1]`.
    """
    xi = np.asarray(x_sub, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    qi = None if q_sub is None else np.asarray(q_sub, dtype=np.intp)
    k_sub = xi.shape[1]
    if k_sub != 16:
        raise ValueError(f"Expected 16-column subspace, got {k_sub}")
    if ambient_d < k_sub:
        raise ValueError(f"ambient_d={ambient_d} must be >= k_sub={k_sub}")

    flat_adj, _, _, _ = _width_adjustments(k_sub, int(ambient_d))
    raw_priors = np.asarray(tier_prior, dtype=np.float64)
    raw_priors /= raw_priors.sum()
    log_priors = np.log(raw_priors)

    res1 = _eval_tier_layout(xi, yi, qi, _default_layouts()["L16_4"], extra_adj=flat_adj)
    st2 = fit_tier2_width_adjusted(xi, yi, ambient_d=int(ambient_d), need_clean=(qi is not None))
    st3 = _fit_tier3_width_adjusted(xi, yi, ambient_d=int(ambient_d), use_retrieval=use_retrieval)

    tier_lls = np.array([res1["log_marginal"], st2["log_marginal"], st3["log_marginal"]], dtype=np.float64)
    sc = tier_lls + log_priors
    ms = float(sc.max())
    tw = np.exp(sc - ms)
    ll_struct = ms + math.log(float(tw.sum()))
    tw /= tw.sum()
    eps_hat = float(tw[0] * res1["eps_hat"] + tw[1] * st2["eps_hat"] + tw[2] * st3["eps_hat"])
    noise_floor = float(
        tw[0] * float(res1["eps_post"] @ H_EPS)
        + tw[1] * float(st2["eps_post"] @ H_EPS)
        + tw[2] * float(st3["eps_post"] @ H_EPS)
    )

    p_struct = None
    q_struct = None
    if qi is not None:
        p2, q2 = eval_tier2_fast(st2, qi, need_clean=True)
        p3, q3 = _eval_tier3_queries(st3, qi)
        p_struct = tw[0] * res1["p"] + tw[1] * p2 + tw[2] * p3
        q_struct = tw[0] * res1["q"] + tw[1] * q2 + tw[2] * q3

    ll_null, p_null = null_log_marginal(yi)
    log_bf = ll_struct - ll_null
    s_null = ll_null + math.log(float(null_prior))
    s_struct = ll_struct + math.log(1.0 - float(null_prior))
    m_all = max(s_null, s_struct)
    en = math.exp(s_null - m_all)
    es = math.exp(s_struct - m_all)
    w_null = en / (en + es)
    w_struct = 1.0 - w_null
    log_marg = m_all + math.log(en + es)

    p_comb = None if p_struct is None else (w_null * p_null + w_struct * p_struct)
    q_comb = None if q_struct is None else (w_null * p_null + w_struct * q_struct)

    out: dict[str, Any] = {
        "p": p_comb,
        "w_null": float(w_null),
        "abstain": bool(w_null > float(abstain_thresh)),
        "abstain_at_50": bool(w_null > 0.50),
        "abstain_thresh": float(abstain_thresh),
        "log_bf_struct": float(log_bf),
        "log_marginal": float(log_marg),
        "ll_null": float(ll_null),
        "ll_struct": float(ll_struct),
        "p_null": float(p_null),
        "eps_hat": float(eps_hat),
        "noise_floor": float(noise_floor),
        "ambient_d": int(ambient_d),
        "tier_weights": {
            "null": float(w_null),
            "flat": float(w_struct * tw[0]),
            "gated": float(w_struct * tw[1]),
            "comp": float(w_struct * tw[2]),
        },
        "retrieval_hits": int(st3["retrieval_hits"]),
    }
    if return_components:
        out["p_struct"] = p_struct
        out["q_noisy"] = q_comb
        out["q_struct"] = q_struct
        out["tier_log_marginals"] = {
            "flat": float(tier_lls[0]),
            "gated": float(tier_lls[1]),
            "comp": float(tier_lls[2]),
        }
    return out


# ---------------------------------------------------------------------------
# 7 Competing Calibration / Verification Predictors
# ---------------------------------------------------------------------------

def _blend_with_null(p_struct: np.ndarray, p_null: float, w_null: float) -> np.ndarray:
    wn = max(0.0, min(1.0, float(w_null)))
    return wn * float(p_null) + (1.0 - wn) * np.asarray(p_struct, dtype=np.float64)


def baseline_dia78_predict(
    scout: NovaScoutV2,
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    k: int = 16,
    device: str | torch.device = "cpu",
    cols: tuple[int, ...] | None = None,
    p_null_neural: float | None = None,
) -> dict[str, Any]:
    """Unmodified DIA-78 baseline (no post-selection correction)."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    if cols is None or p_null_neural is None:
        scores, pnn = scout.predict_scores(xi, yi, device=device)
        chosen = cols if cols is not None else select_top_k(scores, k=k)
        p_null_neural = pnn
    else:
        chosen = cols
    q_sub = None if q is None else np.asarray(q, dtype=np.intp)[:, chosen]
    res = calibrated_meta_bma(xi[:, chosen], yi, q_sub, use_retrieval=False, return_components=True)
    res["cols"] = chosen
    res["p_null_neural"] = float(p_null_neural)
    return res


def width_prior_predict(
    scout: NovaScoutV2,
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    k: int = 16,
    device: str | torch.device = "cpu",
    cols: tuple[int, ...] | None = None,
    p_null_neural: float | None = None,
) -> dict[str, Any]:
    """Exact ambient-width combinatorial prior adjustment over `D = x.shape[1]`."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    d = xi.shape[1]
    if cols is None or p_null_neural is None:
        scores, pnn = scout.predict_scores(xi, yi, device=device)
        chosen = cols if cols is not None else select_top_k(scores, k=k)
        p_null_neural = pnn
    else:
        chosen = cols
    q_sub = None if q is None else np.asarray(q, dtype=np.intp)[:, chosen]
    res = width_adjusted_meta_bma(
        xi[:, chosen], yi, q_sub, ambient_d=d, use_retrieval=False, return_components=True
    )
    res["cols"] = chosen
    res["p_null_neural"] = float(p_null_neural)
    return res


def split_verify_predict(
    scout: NovaScoutV2,
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    k: int = 16,
    device: str | torch.device = "cpu",
    full_pred_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Independent split-sample verification (`N/2` scout, `N/2` untouched verifier)."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    n = len(yi)
    n1 = n // 2
    scores, _ = scout.predict_scores(xi[:n1], yi[:n1], device=device)
    chosen = select_top_k(scores, k=k)
    q_sub = None if q is None else np.asarray(q, dtype=np.intp)[:, chosen]
    ver = calibrated_meta_bma(xi[n1:, chosen], yi[n1:], q_sub, use_retrieval=False, return_components=True)
    # Also note: pure split-sample uses untouched N/2 for both w_null and predictions (100% unbiased)
    ver["cols"] = chosen
    ver["split_n1"] = n1
    ver["split_n2"] = n - n1
    return ver


def crossfit_verify_predict(
    scout: NovaScoutV2,
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    k: int = 16,
    n_folds: int = 4,
    device: str | torch.device = "cpu",
    full_pred_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """K-fold cross-fitted out-of-fold predictive log-BF verification (zero double-dipping)."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    n = len(yi)
    kf = max(2, min(int(n_folds), n // 8))
    folds = np.arange(n) % kf
    log_bf_oof = 0.0
    oof_p_struct: list[float] = []
    oof_y: list[int] = []

    for fi in range(kf):
        va = folds == fi
        tr = ~va
        sc, _ = scout.predict_scores(xi[tr], yi[tr], device=device)
        cols_f = select_top_k(sc, k=k)
        rf = calibrated_meta_bma(
            xi[tr][:, cols_f], yi[tr], xi[va][:, cols_f], use_retrieval=False, return_components=True
        )
        # Predictive noisy likelihood on held-out fold vs training base-rate Beta(1/2, 1/2)
        qn = np.clip(rf["q_noisy"], 1e-6, 1.0 - 1e-6)
        pn = float(np.clip(rf["p_null"], 1e-6, 1.0 - 1e-6))
        yv = yi[va]
        ll_s = np.where(yv == 1, np.log(qn), np.log(1.0 - qn))
        ll_0 = np.where(yv == 1, math.log(pn), math.log(1.0 - pn))
        log_bf_oof += float((ll_s - ll_0).sum())
        oof_p_struct.extend(qn.tolist())
        oof_y.extend(yv.tolist())

    w_null_oof = _sigmoid(-log_bf_oof)
    if full_pred_cache is not None:
        base = full_pred_cache
    else:
        base = width_prior_predict(scout, xi, yi, q, k=k, device=device)

    p_null_full = float(base["p_null"])
    p_comb = None
    if q is not None and base.get("p_struct") is not None:
        p_comb = _blend_with_null(base["p_struct"], p_null_full, w_null_oof)
    return {
        "p": p_comb,
        "w_null": float(w_null_oof),
        "abstain": bool(w_null_oof > 0.75),
        "abstain_at_50": bool(w_null_oof > 0.50),
        "log_bf_struct": float(log_bf_oof),
        "p_null": p_null_full,
        "eps_hat": float(base["eps_hat"]),
        "cols": base["cols"],
        "n_folds": kf,
    }


def hybrid_width_crossfit_predict(
    width_res: dict[str, Any],
    crossfit_res: dict[str, Any],
) -> dict[str, Any]:
    """Conservative synthesis combining exact ambient-width prior and OOF cross-fit verification."""
    w_null = max(float(width_res["w_null"]), float(crossfit_res["w_null"]))
    log_bf = min(float(width_res["log_bf_struct"]), float(crossfit_res["log_bf_struct"]))
    p_null = float(width_res["p_null"])
    p_comb = None
    if width_res.get("p_struct") is not None:
        p_comb = _blend_with_null(width_res["p_struct"], p_null, w_null)
    return {
        "p": p_comb,
        "w_null": w_null,
        "abstain": bool(w_null > 0.75),
        "abstain_at_50": bool(w_null > 0.50),
        "log_bf_struct": log_bf,
        "p_null": p_null,
        "eps_hat": float(width_res["eps_hat"]),
        "cols": width_res["cols"],
        "w_null_width": float(width_res["w_null"]),
        "w_null_oof": float(crossfit_res["w_null"]),
    }


def empirical_null_predict(
    scout: NovaScoutV2,
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    k: int = 16,
    n_perm: int = 12,
    seed: int = 7901,
    device: str | torch.device = "cpu",
    base_dia78: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Covariate-preserving permutation null calibration (handles correlated distractors)."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    base = base_dia78 if base_dia78 is not None else baseline_dia78_predict(scout, xi, yi, q, k=k, device=device)
    obs_bf = float(base["log_bf_struct"])
    rng = np.random.default_rng(int(seed))
    null_bfs: list[float] = []
    for _ in range(int(n_perm)):
        yp = rng.permutation(yi)
        sc_p, _ = scout.predict_scores(xi, yp, device=device)
        cols_p = select_top_k(sc_p, k=k)
        rp = calibrated_meta_bma(xi[:, cols_p], yp, None, use_retrieval=False, return_components=True)
        null_bfs.append(float(rp["log_bf_struct"]))

    q90 = float(np.quantile(null_bfs, 0.90))
    # Excess evidence above the 90th-percentile covariate-matched null (prior odds shifted by q90)
    log_bf_cal = obs_bf - q90
    w_null_emp = _sigmoid(-log_bf_cal)
    p_null = float(base["p_null"])
    p_struct = base.get("p_struct")
    if p_struct is None and base["p"] is not None:
        wn_b = float(base["w_null"])
        denom = max(1.0 - wn_b, 1e-6)
        p_struct = np.clip((base["p"] - wn_b * p_null) / denom, 0.0, 1.0)
    p_comb = None if p_struct is None else _blend_with_null(p_struct, p_null, w_null_emp)
    return {
        "p": p_comb,
        "w_null": float(w_null_emp),
        "abstain": bool(w_null_emp > 0.75),
        "abstain_at_50": bool(w_null_emp > 0.50),
        "log_bf_struct": float(log_bf_cal),
        "obs_log_bf": obs_bf,
        "null_q90_bf": q90,
        "p_null": p_null,
        "eps_hat": float(base["eps_hat"]),
        "cols": base["cols"],
        "n_perm": int(n_perm),
    }


def sequential_evalue_predict(
    scout: NovaScoutV2,
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    k: int = 16,
    n_start: int = 32,
    block_size: int = 16,
    device: str | torch.device = "cpu",
    full_pred_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Anytime-valid sequential predictive e-value test martingale (valid under active queries)."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    n = len(yi)
    log_e = 0.0
    n_steps = 0
    t = min(int(n_start), n)
    while t < n:
        t_end = min(n, t + int(block_size))
        sc, _ = scout.predict_scores(xi[:t], yi[:t], device=device)
        cols_t = select_top_k(sc, k=k)
        rt = calibrated_meta_bma(
            xi[:t][:, cols_t], yi[:t], xi[t:t_end][:, cols_t], use_retrieval=False, return_components=True
        )
        qn = np.clip(rt["q_noisy"], 1e-6, 1.0 - 1e-6)
        pn = float(np.clip(rt["p_null"], 1e-6, 1.0 - 1e-6))
        yb = yi[t:t_end]
        ll_s = np.where(yb == 1, np.log(qn), np.log(1.0 - qn))
        ll_0 = np.where(yb == 1, math.log(pn), math.log(1.0 - pn))
        log_e += float((ll_s - ll_0).sum())
        n_steps += int(t_end - t)
        t = t_end

    # Clamp to prevent exp overflow; E_t = exp(log_e) => w_null = 1 / (1 + E_t)
    w_null_seq = _sigmoid(-log_e)
    base = full_pred_cache if full_pred_cache is not None else width_prior_predict(scout, xi, yi, q, k=k, device=device)
    p_null = float(base["p_null"])
    p_comb = None
    if q is not None and base.get("p_struct") is not None:
        p_comb = _blend_with_null(base["p_struct"], p_null, w_null_seq)
    return {
        "p": p_comb,
        "w_null": float(w_null_seq),
        "abstain": bool(w_null_seq > 0.75),
        "abstain_at_50": bool(w_null_seq > 0.50),
        "log_bf_struct": float(log_e),
        "p_null": p_null,
        "eps_hat": float(base["eps_hat"]),
        "cols": base["cols"],
        "evalue_steps": n_steps,
    }


def learned_null_predict(base_dia78: dict[str, Any]) -> dict[str, Any]:
    """Use `NovaScoutV2`'s learned `p_null_neural` head directly as the epistemic null weight."""
    w_null = max(0.0, min(1.0, float(base_dia78["p_null_neural"])))
    p_null = float(base_dia78["p_null"])
    p_struct = base_dia78.get("p_struct")
    if p_struct is None and base_dia78["p"] is not None:
        wn_b = float(base_dia78["w_null"])
        denom = max(1.0 - wn_b, 1e-6)
        p_struct = np.clip((base_dia78["p"] - wn_b * p_null) / denom, 0.0, 1.0)
    p_comb = None if p_struct is None else _blend_with_null(p_struct, p_null, w_null)
    return {
        "p": p_comb,
        "w_null": w_null,
        "abstain": bool(w_null > 0.75),
        "abstain_at_50": bool(w_null > 0.50),
        "log_bf_struct": math.log(max(1.0 - w_null, 1e-6) / max(w_null, 1e-6)),
        "p_null": p_null,
        "eps_hat": float(base_dia78["eps_hat"]),
        "cols": base_dia78["cols"],
    }


# ---------------------------------------------------------------------------
# 7 Adversarial Null / Weak-Signal / Shift / Unidentifiable Control Generators
# ---------------------------------------------------------------------------

CONTROL_TYPES = (
    "bernoulli_fair",
    "shuffled_labels",
    "biased_random",
    "weak_signal",
    "correlated_distractors",
    "misleading_corr",
    "unidentifiable",
)


def _sample_block_correlated_binary(
    rng: np.random.Generator, n: int, width: int, block_size: int = 8, rho: float = 0.70
) -> np.ndarray:
    """Generate binary covariates with within-block latent-Gaussian correlation `rho`."""
    x = np.empty((n, width), dtype=np.intp)
    s_shared = math.sqrt(max(0.0, min(1.0, rho)))
    s_ind = math.sqrt(max(0.0, 1.0 - s_shared * s_shared))
    for start in range(0, width, block_size):
        end = min(width, start + block_size)
        g = rng.standard_normal((n, 1))
        e = rng.standard_normal((n, end - start))
        x[:, start:end] = ((s_shared * g + s_ind * e) >= 0.0).astype(np.intp)
    return x


def build_control_world(
    sid: int,
    ctrl_type: str,
    width: int,
    n_train: int = 96,
    n_test: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Build adversarial/null control world returning `(x_tr, y_tr, q_te, t_te, is_null)`."""
    rng = np.random.default_rng(int(sid))
    if ctrl_type == "bernoulli_fair":
        x_tr = rng.integers(0, 2, size=(n_train, width), dtype=np.intp)
        q_te = rng.integers(0, 2, size=(n_test, width), dtype=np.intp)
        y_tr = rng.integers(0, 2, size=n_train, dtype=np.intp)
        t_te = rng.integers(0, 2, size=n_test, dtype=np.intp)
        return x_tr, y_tr, q_te, t_te, True

    if ctrl_type == "shuffled_labels":
        fam = WIDE_FAMILIES[int(sid) % len(WIDE_FAMILIES)]
        x_tr, y_tr, q_te, t_te, _, _ = build_wide_world(sid, fam, width, 0.15, n_train, n_test)
        y_shuf = rng.permutation(y_tr)
        t_shuf = rng.permutation(t_te)
        return x_tr, y_shuf, q_te, t_shuf, True

    if ctrl_type == "biased_random":
        x_tr = rng.integers(0, 2, size=(n_train, width), dtype=np.intp)
        q_te = rng.integers(0, 2, size=(n_test, width), dtype=np.intp)
        y_tr = (rng.random(n_train) < 0.80).astype(np.intp)
        t_te = (rng.random(n_test) < 0.80).astype(np.intp)
        return x_tr, y_tr, q_te, t_te, True

    if ctrl_type == "weak_signal":
        fams = ("parity3", "novel", "xor_pair_and")
        fam = fams[int(sid) % len(fams)]
        x_tr, y_tr, q_te, t_te, _, _ = build_wide_world(sid, fam, width, 0.40, n_train, n_test)
        return x_tr, y_tr, q_te, t_te, False

    if ctrl_type == "correlated_distractors":
        x_all = _sample_block_correlated_binary(rng, n_train + n_test, width, block_size=8, rho=0.70)
        y_tr = rng.integers(0, 2, size=n_train, dtype=np.intp)
        t_te = rng.integers(0, 2, size=n_test, dtype=np.intp)
        return x_all[:n_train], y_tr, x_all[n_train:], t_te, True

    if ctrl_type == "misleading_corr":
        # Spurious 1st-order correlation with wire w_spurious in train that REVERSES on test!
        w_sp = int(rng.integers(0, width))
        x_tr = rng.integers(0, 2, size=(n_train, width), dtype=np.intp)
        q_te = rng.integers(0, 2, size=(n_test, width), dtype=np.intp)
        flip_tr = (rng.random(n_train) < 0.15).astype(np.intp)
        y_tr = x_tr[:, w_sp] ^ flip_tr
        t_te = q_te[:, w_sp] ^ 1  # Inverted under distribution shift!
        return x_tr, y_tr, q_te, t_te, False

    if ctrl_type == "unidentifiable":
        # y = x_w0 ^ h where h ~ Bernoulli(0.5) is an unobserved hidden coin => 0 mutual info with X!
        w0 = int(rng.integers(0, width))
        x_tr = rng.integers(0, 2, size=(n_train, width), dtype=np.intp)
        q_te = rng.integers(0, 2, size=(n_test, width), dtype=np.intp)
        h_tr = rng.integers(0, 2, size=n_train, dtype=np.intp)
        h_te = rng.integers(0, 2, size=n_test, dtype=np.intp)
        return x_tr, x_tr[:, w0] ^ h_tr, q_te, q_te[:, w0] ^ h_te, True

    raise ValueError(f"Unknown ctrl_type: {ctrl_type!r}")


# ---------------------------------------------------------------------------
# Calibration & Proper Scoring Metrics
# ---------------------------------------------------------------------------

def compute_nll(p: np.ndarray, t: np.ndarray) -> float:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    ti = np.asarray(t, dtype=np.float64)
    return float(-np.mean(ti * np.log(pc) + (1.0 - ti) * np.log(1.0 - pc)))


def compute_ece(p: np.ndarray, t: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error over binary predictive probabilities."""
    pv = np.clip(np.asarray(p, dtype=np.float64).ravel(), 0.0, 1.0)
    tv = np.asarray(t, dtype=np.float64).ravel()
    if len(pv) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bi in range(n_bins):
        if bi < n_bins - 1:
            m = (pv >= edges[bi]) & (pv < edges[bi + 1])
        else:
            m = (pv >= edges[bi]) & (pv <= edges[bi + 1])
        if m.any():
            ece += (float(m.sum()) / len(pv)) * abs(float(pv[m].mean() - tv[m].mean()))
    return float(ece)


def score_prediction(p: np.ndarray, t: np.ndarray, res: dict[str, Any], wires: tuple[int, ...] | None = None) -> dict[str, Any]:
    pv = np.asarray(p, dtype=np.float64)
    tv = np.asarray(t, dtype=np.intp)
    preds = (pv >= 0.5).astype(np.intp)
    correct = int((preds == tv).sum())
    sq = float(((pv - tv) ** 2).sum())
    nll = compute_nll(pv, tv)
    wn = float(res["w_null"])
    out: dict[str, Any] = {
        "n_q": len(tv),
        "correct": correct,
        "exact": int(correct == len(tv)),
        "squared": round(sq, 6),
        "nll": round(nll, 6),
        "w_null": round(wn, 5),
        "abstain": bool(res.get("abstain", wn > 0.75)),
        "abstain_at_50": bool(res.get("abstain_at_50", wn > 0.50)),
        "eps_hat": round(float(res.get("eps_hat", 0.25)), 5),
    }
    if wires is not None and "cols" in res:
        out["wire_recall"] = round(len(set(res["cols"]) & set(wires)) / max(len(wires), 1), 4)
    return out


# ---------------------------------------------------------------------------
# Width-Calibrated Lifted Active Discovery & WideSkillBank
# ---------------------------------------------------------------------------

def calibrated_wide_active_discover(
    scout: NovaScoutV2,
    x_init: np.ndarray,
    y_init: np.ndarray,
    oracle_fn: Callable[[np.ndarray], int],
    q: np.ndarray | None,
    *,
    mode: str = "width_prior",
    budget: int = 48,
    rescout_every: int = 24,
    k: int = 16,
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Lifted active discovery using ambient-width-calibrated or sequential-e-value gating."""
    cur_x = np.asarray(x_init, dtype=np.intp).copy()
    cur_y = np.asarray(y_init, dtype=np.intp).copy()
    d = cur_x.shape[1]
    rng = np.random.default_rng(int(seed))

    seen: set[bytes] = {row.astype(np.int8).tobytes() for row in cur_x}
    if exclude_rows is not None and len(exclude_rows) > 0:
        for row in np.asarray(exclude_rows, dtype=np.intp):
            seen.add(row.astype(np.int8).tobytes())

    remaining = int(budget)
    round_idx = 0
    explore_steps = 0
    eig_steps = 0
    queries_used = 0
    while remaining > 0:
        bsz = min(int(rescout_every), remaining)
        scores, _ = scout.predict_scores(cur_x, cur_y, device=device)
        cols = select_top_k(scores, k=k)
        # Gate exploration using calibrated width-prior w_null (prevents premature exploitation!)
        force_explore = False
        if mode == "width_prior":
            cal_gate = width_adjusted_meta_bma(cur_x[:, cols], cur_y, None, ambient_d=d, use_retrieval=False)
            force_explore = float(cal_gate["w_null"]) > 0.50
        elif mode == "seq_evalue":
            seq_r = sequential_evalue_predict(scout, cur_x, cur_y, None, k=k, n_start=32, block_size=16, device=device)
            force_explore = float(seq_r["w_null"]) > 0.50

        non_cols = [j for j in range(d) if j not in set(cols)]
        col_arr = np.asarray(cols, dtype=np.intp)
        non_arr = np.asarray(non_cols, dtype=np.intp)
        new_full_rows: list[np.ndarray] = []
        new_ys: list[int] = []

        def _lifted_oracle(
            sub_row: np.ndarray,
            _col_arr: np.ndarray = col_arr,
            _non_arr: np.ndarray = non_arr,
            _rows: list[np.ndarray] = new_full_rows,
            _ys: list[int] = new_ys,
        ) -> int:
            for _ in range(200):
                full = np.empty(d, dtype=np.intp)
                full[_col_arr] = sub_row
                if len(_non_arr) > 0:
                    full[_non_arr] = rng.integers(0, 2, size=len(_non_arr), dtype=np.intp)
                key = full.astype(np.int8).tobytes()
                if key not in seen:
                    seen.add(key)
                    yv = int(oracle_fn(full))
                    _rows.append(full)
                    _ys.append(yv)
                    return yv
            full = np.empty(d, dtype=np.intp)
            full[_col_arr] = sub_row
            if len(_non_arr) > 0:
                full[_non_arr] = rng.integers(0, 2, size=len(_non_arr), dtype=np.intp)
            yv = int(oracle_fn(full))
            _rows.append(full)
            _ys.append(yv)
            return yv

        if force_explore:
            # Draw uniform distinct rows while calibrated evidence says H_0
            for _ in range(bsz):
                cand_sub = rng.integers(0, 2, size=len(cols), dtype=np.intp)
                _lifted_oracle(cand_sub)
                explore_steps += 1
        else:
            am = active_discover_meta(
                cur_x[:, cols],
                cur_y,
                _lifted_oracle,
                budget=bsz,
                null_prior=0.50,
                gate_thresh=0.50,
                allow_repeat=False,
                cand_pool_size=96,
                refresh_every=4,
                use_retrieval=False,
                seed=int(seed) + round_idx * 13,
            )
            explore_steps += int(am["explore_steps"])
            eig_steps += int(am["eig_steps"])

        round_idx += 1
        if new_full_rows:
            cur_x = np.vstack([cur_x, np.asarray(new_full_rows, dtype=np.intp)])
            cur_y = np.concatenate([cur_y, np.asarray(new_ys, dtype=np.intp)])
        n_got = len(new_ys)
        queries_used += n_got
        remaining -= n_got
        if n_got == 0:
            break

    if mode == "width_prior":
        pred = width_prior_predict(scout, cur_x, cur_y, q, k=k, device=device)
    elif mode == "seq_evalue":
        pred = sequential_evalue_predict(scout, cur_x, cur_y, q, k=k, n_start=32, block_size=16, device=device)
    else:
        pred = neuro_bma_predict(scout, cur_x, cur_y, q, k=k, device=device)
    pred["final_x"] = cur_x
    pred["final_y"] = cur_y
    pred["queries_used"] = queries_used
    pred["explore_steps"] = explore_steps
    pred["eig_steps"] = eig_steps
    return pred


class CalibratedWideSkillBank(WideSkillBank):
    """`WideSkillBank` using exact ambient-width combinatorial prior adjustment for recall/rollback."""

    def archive(
        self,
        x_full: np.ndarray,
        y: np.ndarray,
        cols: tuple[int, ...],
        *,
        label: str = "",
        max_rows: int = 64,
    ) -> WideSkillSlot:
        xf = np.asarray(x_full, dtype=np.intp)[-int(max_rows) :]
        ys = np.asarray(y, dtype=np.intp)[-int(max_rows) :].copy()
        d = xf.shape[1]
        ct = tuple(int(c) for c in cols)
        x_sub = xf[:, ct].copy()
        stats = width_adjusted_meta_bma(x_sub, ys, None, ambient_d=d, use_retrieval=False)
        if len(self._slots) >= self.max_slots:
            victim = min(
                range(len(self._slots)),
                key=lambda i: (self._slots[i].last_used, self._slots[i].slot_id),
            )
            self._slots.pop(victim)
        slot = WideSkillSlot(
            slot_id=self._next_id,
            label=label or f"cwide_slot_{self._next_id}",
            cols=ct,
            x_sub=x_sub,
            y=ys,
            log_marginal=float(stats["log_marginal"]),
            w_null=float(stats["w_null"]),
            last_used=self._tick(),
        )
        self._next_id += 1
        self._slots.append(slot)
        return slot

    def query_recall(
        self,
        x_cur_full: np.ndarray,
        y_cur: np.ndarray,
        q_full: np.ndarray | None = None,
        *,
        scout: NovaScoutV2 | None = None,
        device: str | torch.device = "cpu",
        naive_pool: bool = False,
        naive_tau: float = 2.0,
    ) -> dict[str, Any]:
        xc = np.asarray(x_cur_full, dtype=np.intp)
        yc = np.asarray(y_cur, dtype=np.intp)
        d = xc.shape[1]
        best_any_bf = float("-inf")
        best_any_wn = 1.0
        best_elig: tuple[float, WideSkillSlot, np.ndarray, np.ndarray, float] | None = None

        for slot in self._slots:
            xc_sub = xc[:, slot.cols]
            r_cur = width_adjusted_meta_bma(xc_sub, yc, None, ambient_d=d, use_retrieval=False)
            xp = np.vstack([slot.x_sub, xc_sub])
            yp = np.concatenate([slot.y, yc])
            rp = width_adjusted_meta_bma(xp, yp, None, ambient_d=d, use_retrieval=False)
            indep_ll = float(r_cur["log_marginal"]) + float(slot.log_marginal)
            wn_p = float(rp["w_null"])
            bf = float(rp["ll_struct"]) - indep_ll
            ok = (bf > self.tau_recall) and (wn_p < self.max_w_null_pool)
            if bf > best_any_bf:
                best_any_bf = bf
                best_any_wn = wn_p
            if ok and (best_elig is None or bf > best_elig[0]):
                best_elig = (bf, slot, xp, yp, wn_p)

        if best_elig is not None:
            bf, slot, xp, yp, wn_p = best_elig
            slot.last_used = self._tick()
            q_sub = None if q_full is None else np.asarray(q_full, dtype=np.intp)[:, slot.cols]
            pred = width_adjusted_meta_bma(xp, yp, q_sub, ambient_d=d, use_retrieval=False)
            pred["cols"] = slot.cols
            return {
                "recalled": True,
                "slot_id": int(slot.slot_id),
                "slot_label": str(slot.label),
                "cols": slot.cols,
                "best_bf": float(bf),
                "pooled_w_null": float(wn_p),
                "pred": pred,
            }

        assert scout is not None
        pred = width_prior_predict(scout, xc, yc, q_full, k=self.k, device=device)
        return {
            "recalled": False,
            "slot_id": -1,
            "slot_label": "",
            "cols": pred["cols"],
            "best_bf": float(best_any_bf),
            "pooled_w_null": float(best_any_wn),
            "pred": pred,
        }

    def continual_active_episode(
        self,
        x_init: np.ndarray,
        y_init: np.ndarray,
        oracle_fn: Callable[[np.ndarray], int],
        q_full: np.ndarray | None,
        *,
        scout: NovaScoutV2,
        budget: int = 32,
        chunk_size: int = 16,
        seed: int = 0,
        exclude_rows: np.ndarray | None = None,
        device: str | torch.device = "cpu",
        naive_pool: bool = False,
        naive_tau: float = 2.0,
    ) -> dict[str, Any]:
        ep_x = np.asarray(x_init, dtype=np.intp).copy()
        ep_y = np.asarray(y_init, dtype=np.intp).copy()
        d = ep_x.shape[1]
        rng = np.random.default_rng(int(seed))
        seen: set[bytes] = {row.astype(np.int8).tobytes() for row in ep_x}
        if exclude_rows is not None and len(exclude_rows) > 0:
            for row in np.asarray(exclude_rows, dtype=np.intp):
                seen.add(row.astype(np.int8).tobytes())

        rec0 = self.query_recall(ep_x, ep_y, q_full, scout=scout, device=device)
        initial_recalled = bool(rec0["recalled"])
        late_recalled = False
        rolled_back = False
        active_slot: WideSkillSlot | None = (
            self._slot_by_id(int(rec0["slot_id"])) if initial_recalled else None
        )
        best_bf = float(rec0["best_bf"])
        pooled_w_null = float(rec0["pooled_w_null"])
        verify_bf = float("nan")

        remaining = int(budget)
        chunk_idx = 0
        explore_steps = 0
        eig_steps = 0
        queries_used = 0
        while remaining > 0:
            bsz = min(int(chunk_size), remaining)
            if active_slot is not None:
                cols = active_slot.cols
                wx = np.vstack([active_slot.x_sub, ep_x[:, cols]])
                wy = np.concatenate([active_slot.y, ep_y])
            else:
                cols = select_top_k(scout.predict_scores(ep_x, ep_y, device=device)[0], k=self.k)
                wx = ep_x[:, cols]
                wy = ep_y

            non_cols = [j for j in range(d) if j not in set(cols)]
            col_arr = np.asarray(cols, dtype=np.intp)
            non_arr = np.asarray(non_cols, dtype=np.intp)
            new_full_rows: list[np.ndarray] = []
            new_ys: list[int] = []

            def _lifted_oracle(
                sub_row: np.ndarray,
                _col_arr: np.ndarray = col_arr,
                _non_arr: np.ndarray = non_arr,
                _rows: list[np.ndarray] = new_full_rows,
                _ys: list[int] = new_ys,
            ) -> int:
                for _ in range(200):
                    full = np.empty(d, dtype=np.intp)
                    full[_col_arr] = sub_row
                    if len(_non_arr) > 0:
                        full[_non_arr] = rng.integers(0, 2, size=len(_non_arr), dtype=np.intp)
                    key = full.astype(np.int8).tobytes()
                    if key not in seen:
                        seen.add(key)
                        yv = int(oracle_fn(full))
                        _rows.append(full)
                        _ys.append(yv)
                        return yv
                full = np.empty(d, dtype=np.intp)
                full[_col_arr] = sub_row
                if len(_non_arr) > 0:
                    full[_non_arr] = rng.integers(0, 2, size=len(_non_arr), dtype=np.intp)
                yv = int(oracle_fn(full))
                _rows.append(full)
                _ys.append(yv)
                return yv

            am = active_discover_meta(
                wx, wy, _lifted_oracle,
                budget=bsz,
                null_prior=self.null_prior,
                gate_thresh=0.50,
                allow_repeat=False,
                cand_pool_size=96,
                refresh_every=4,
                use_retrieval=False,
                seed=int(seed) + chunk_idx * 13,
            )
            chunk_idx += 1
            if new_full_rows:
                ep_x = np.vstack([ep_x, np.asarray(new_full_rows, dtype=np.intp)])
                ep_y = np.concatenate([ep_y, np.asarray(new_ys, dtype=np.intp)])
            n_got = len(new_ys)
            queries_used += n_got
            remaining -= n_got
            explore_steps += int(am["explore_steps"])
            eig_steps += int(am["eig_steps"])

            if active_slot is None and remaining > 0:
                rec_mid = self.query_recall(ep_x, ep_y, None, scout=scout, device=device)
                if rec_mid["recalled"]:
                    late_recalled = True
                    active_slot = self._slot_by_id(int(rec_mid["slot_id"]))
                    best_bf = float(rec_mid["best_bf"])
                    pooled_w_null = float(rec_mid["pooled_w_null"])
            if n_got == 0:
                break

        final_recalled = False
        slot_id = -1
        slot_label = ""
        if active_slot is not None:
            cols = active_slot.cols
            xp = np.vstack([active_slot.x_sub, ep_x[:, cols]])
            yp = np.concatenate([active_slot.y, ep_y])
            r_ep = width_adjusted_meta_bma(ep_x[:, cols], ep_y, None, ambient_d=d, use_retrieval=False)
            r_pool = width_adjusted_meta_bma(xp, yp, None, ambient_d=d, use_retrieval=False)
            verify_bf = float(r_pool["ll_struct"]) - (
                float(r_ep["log_marginal"]) + float(active_slot.log_marginal)
            )
            wn_v = float(r_pool["w_null"])
            if (verify_bf <= self.rollback_tau) or (wn_v >= self.rollback_max_w_null):
                rolled_back = True
                final_recalled = False
            else:
                final_recalled = True

            if final_recalled:
                slot_id = int(active_slot.slot_id)
                slot_label = str(active_slot.label)
                q_sub = None if q_full is None else np.asarray(q_full, dtype=np.intp)[:, cols]
                final_pred = width_adjusted_meta_bma(xp, yp, q_sub, ambient_d=d, use_retrieval=False)
                final_pred["cols"] = cols
            else:
                final_pred = width_prior_predict(scout, ep_x, ep_y, q_full, k=self.k, device=device)
        else:
            final_pred = width_prior_predict(scout, ep_x, ep_y, q_full, k=self.k, device=device)

        return {
            "initial_recalled": initial_recalled,
            "late_recalled": late_recalled,
            "rolled_back": rolled_back,
            "final_recalled": final_recalled,
            "slot_id": slot_id,
            "slot_label": slot_label,
            "best_bf": best_bf,
            "verify_bf": verify_bf,
            "pooled_w_null": pooled_w_null,
            "immediate": rec0["pred"],
            "final": final_pred,
            "explore_steps": explore_steps,
            "eig_steps": eig_steps,
            "queries_used": queries_used,
        }


__all__ = [
    "CONTROL_TYPES",
    "CalibratedWideSkillBank",
    "baseline_dia78_predict",
    "build_control_world",
    "calibrated_wide_active_discover",
    "compute_ece",
    "compute_nll",
    "crossfit_verify_predict",
    "empirical_null_predict",
    "fit_tier2_width_adjusted",
    "hybrid_width_crossfit_predict",
    "learned_null_predict",
    "score_prediction",
    "sequential_evalue_predict",
    "split_verify_predict",
    "width_adjusted_meta_bma",
    "width_prior_predict",
]
