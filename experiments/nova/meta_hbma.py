"""4-Tier `MetaHierarchicalBMA`: Null-Calibrated Humility, Exploration Gating & Drift Recovery.

DIA-75 core module (`BALAH / Janus Nova`). Leaves `bma.py`, `hbma.py`, and `hbma_v2.py` untouched:
  1. `null_log_marginal`: Exact Beta(1/2, 1/2) input-independent base-rate marginal log-likelihood.
  2. `meta_hierarchical_bma`: 4-tier BMA adding `null` to `(flat, gated, comp)` for calibrated
     `w_null`, `log_bf_struct`, abstention (`w_null > 0.50`), and noise-safe Brier predictions.
  3. `active_discover_meta`: Metacognitive exploration gating — draws uniform distinct unseen
     rows (with full 48-slice Tier-3 retrieval) while `w_null > gate_thresh`, then hands off to
     exact Hierarchical EIG once structure evidence crosses threshold.
  4. `meta_changepoint_v2`: Higher-order unmarked rule-switch detection over `meta_hierarchical_bma`
     log-marginals with configurable switch prior `p_switch`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .bma import H_EPS, _bin_entropy
from .hbma import DEFAULT_TIER_PRIOR, TIER_ORDER, IncrementalBMA, _eval_tier3_queries
from .hbma_v2 import _fit_tier3_v2, eval_tier2_fast, fit_tier2_fast, hierarchical_bma_v2
from .routes import lookup


def null_log_marginal(y: np.ndarray) -> tuple[float, float]:
    """Return `(log_marginal, p_null)` for the exact Beta(1/2, 1/2) constant base-rate model."""
    yi = np.asarray(y, dtype=np.intp)
    n = len(yi)
    if n == 0:
        return 0.0, 0.5
    n1 = int(yi.sum())
    n0 = n - n1
    tab = lookup(max(n, 1))
    ll_null = float(tab[n0, n1])
    p_null = (n1 + 0.5) / (n + 1.0)
    return ll_null, p_null


def _sigmoid_diff(a: float, b: float) -> float:
    d = max(-60.0, min(60.0, a - b))
    return 1.0 / (1.0 + math.exp(-d))


def meta_hierarchical_bma(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    null_prior: float = 0.50,
    tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
    use_retrieval: bool = True,
    return_components: bool = False,
) -> dict[str, Any]:
    """Unified 4-tier BMA combining `null` (Beta(1/2, 1/2)) with `hierarchical_bma_v2`."""
    if not (0.0 < null_prior < 1.0):
        raise ValueError(f"null_prior must lie in (0, 1), got {null_prior!r}")
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    ll_null, p_null = null_log_marginal(yi)
    r_struct = hierarchical_bma_v2(
        xi, yi, q, tier_prior=tier_prior, use_retrieval=use_retrieval, return_components=return_components
    )
    ll_struct = float(r_struct["log_marginal"])
    log_bf_struct = ll_struct - ll_null

    s_null = ll_null + math.log(float(null_prior))
    s_struct = ll_struct + math.log(1.0 - float(null_prior))
    m = max(s_null, s_struct)
    en = math.exp(s_null - m)
    es = math.exp(s_struct - m)
    w_null = en / (en + es)
    w_struct = 1.0 - w_null
    log_marg = m + math.log(en + es)

    st_tw = r_struct["tier_weights"]
    tier_weights = {
        "null": float(w_null),
        "flat": float(w_struct * st_tw["flat"]),
        "gated": float(w_struct * st_tw["gated"]),
        "comp": float(w_struct * st_tw["comp"]),
    }

    p_comb = None
    if q is not None and r_struct["p"] is not None:
        p_comb = w_null * p_null + w_struct * r_struct["p"]

    out: dict[str, Any] = {
        "p": p_comb,
        "w_null": float(w_null),
        "abstain": bool(w_null > 0.50),
        "log_bf_struct": float(log_bf_struct),
        "log_marginal": float(log_marg),
        "tier_weights": tier_weights,
        "eps_hat": float(r_struct["eps_hat"]),
        "retrieval_hits": int(r_struct["retrieval_hits"]),
    }
    if return_components:
        out["p_null"] = float(p_null)
        out["ll_null"] = float(ll_null)
        out["ll_struct"] = float(ll_struct)
        out["q_noisy"] = None if r_struct["q_noisy"] is None else (w_null * p_null + w_struct * r_struct["q_noisy"])
    return out


def active_discover_meta(
    x_init: np.ndarray,
    y_init: np.ndarray,
    oracle_fn: Callable[[np.ndarray], int],
    *,
    budget: int = 48,
    null_prior: float = 0.50,
    gate_thresh: float = 0.50,
    tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
    allow_repeat: bool = False,
    stop_eig: float = 0.0,
    cand_pool_size: int = 96,
    refresh_every: int = 4,
    use_retrieval: bool = True,
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
) -> dict[str, Any]:
    """Echo-safe active discovery with null-calibrated metacognitive exploration gating.

    While `w_null > gate_thresh`, draws uniform random distinct unseen rows (keeping Tier-3
    retrieval at full `n_slices=48`). Once `w_null <= gate_thresh`, switches to exact
    Hierarchical EIG (using `n_slices=24` every 2nd refresh).
    """
    if not (0.0 < null_prior < 1.0):
        raise ValueError(f"null_prior must lie in (0, 1), got {null_prior!r}")
    xa = np.asarray(x_init, dtype=np.intp).copy()
    ya = np.asarray(y_init, dtype=np.intp).copy()
    n_init, d = xa.shape
    rng = np.random.default_rng(seed)

    active_tiers = TIER_ORDER
    raw_priors = np.asarray(tier_prior, dtype=np.float64)
    raw_priors /= raw_priors.sum()
    log_priors = np.log(raw_priors)
    logit_null_prior = math.log(float(null_prior) / (1.0 - float(null_prior)))

    excluded: set[tuple[int, ...]] = set()
    if exclude_rows is not None:
        for row in np.asarray(exclude_rows, dtype=np.intp):
            excluded.add(tuple(row.tolist()))
    seen_rows: set[tuple[int, ...]] = {tuple(row.tolist()) for row in xa}

    flat_eng = IncrementalBMA(xa, ya, max_n=max(128, n_init + int(budget) + 8))
    st2: dict[str, Any] | None = None
    st3: dict[str, Any] | None = None
    refresh_count = 0

    def _current_struct_ll_and_w_null() -> tuple[float, float]:
        fp_ll = float(flat_eng.posterior()["log_marginal"])
        s2_ll = float(st2["log_marginal"]) if st2 is not None else -1e18
        s3_ll = float(st3["log_marginal"]) if st3 is not None else -1e18
        sc = np.array([fp_ll, s2_ll, s3_ll], dtype=np.float64) + log_priors
        ms = float(sc.max())
        ll_struct = ms + math.log(float(np.exp(sc - ms).sum()))
        ll_null, _ = null_log_marginal(ya)
        w_n = _sigmoid_diff(ll_null + logit_null_prior, ll_struct)
        return ll_struct, w_n

    def _refresh_hi(
        cur_x: np.ndarray, cur_y: np.ndarray, *, humble_mode: bool = True, final: bool = False
    ) -> None:
        nonlocal st2, st3, refresh_count
        st2 = fit_tier2_fast(cur_x, cur_y, need_clean=final)
        if final or humble_mode:
            st3 = _fit_tier3_v2(
                cur_x, cur_y, use_retrieval=(use_retrieval and len(cur_y) >= 32), n_slices=48
            )
        else:
            do_ret = use_retrieval and len(cur_y) >= 32 and (refresh_count % 2 == 0)
            st3 = _fit_tier3_v2(cur_x, cur_y, use_retrieval=do_ret, n_slices=24)
        refresh_count += 1

    # Bootstrap refresh in humble mode (full 48-slice retrieval when len >= 32)
    _refresh_hi(xa, ya, humble_mode=True, final=False)

    explore_steps = 0
    eig_steps = 0
    repeat_count = 0
    queries_used = 0
    stopped_early = False
    w_null_trace: list[float] = []
    eig_trace: list[float] = []

    for step in range(int(budget)):
        _, w_null = _current_struct_ll_and_w_null()
        humble = w_null > float(gate_thresh)
        if step > 0 and (step % max(1, int(refresh_every)) == 0):
            _refresh_hi(xa, ya, humble_mode=humble, final=False)
            _, w_null = _current_struct_ll_and_w_null()
            humble = w_null > float(gate_thresh)
        w_null_trace.append(round(w_null, 4))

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
        if humble:
            best_i = int(rng.integers(0, len(cand_x)))
            explore_steps += 1
            eig_trace.append(-1.0)
        else:
            fp = flat_eng.posterior()
            qf, nf_f = flat_eng.noisy_probs(cand_x, w_thresh=1e-6)
            assert st2 is not None and st3 is not None
            _, q2 = eval_tier2_fast(st2, cand_x, need_clean=False)
            _, q3 = _eval_tier3_queries(st3, cand_x)
            t_lls = np.array(
                [fp["log_marginal"], st2["log_marginal"], st3["log_marginal"]], dtype=np.float64
            )
            sc = t_lls + log_priors
            ms = float(sc.max())
            tw = np.exp(sc - ms)
            tw /= tw.sum()
            q_hier = tw[0] * qf + tw[1] * q2 + tw[2] * q3
            nf_hier = float(
                tw[0] * nf_f
                + tw[1] * float(st2["eps_post"] @ H_EPS)
                + tw[2] * float(st3["eps_post"] @ H_EPS)
            )
            eig = np.maximum(0.0, _bin_entropy(q_hier) - nf_hier)
            max_eig = float(eig.max())
            eig_trace.append(round(max_eig, 6))
            if stop_eig > 0.0 and max_eig < float(stop_eig):
                stopped_early = True
                break
            best_i = int(np.argmax(eig))
            eig_steps += 1

        xq = cand_x[best_i]
        qt = tuple(xq.tolist())
        if qt in seen_rows:
            repeat_count += 1
        seen_rows.add(qt)
        yq = int(oracle_fn(xq))
        flat_eng.observe(xq, yq)
        xa = np.vstack([xa, xq[None, :]])
        ya = np.concatenate([ya, [yq]])
        queries_used += 1

    _refresh_hi(xa, ya, humble_mode=False, final=True)
    return {
        "final_x": xa,
        "final_y": ya,
        "n_init": n_init,
        "queries_used": queries_used,
        "explore_steps": explore_steps,
        "eig_steps": eig_steps,
        "repeat_count": repeat_count,
        "stopped_early": stopped_early,
        "w_null_trace": w_null_trace,
        "max_eig_trace": eig_trace,
        "tiers": ("null", *active_tiers),
    }


def meta_changepoint_v2(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    splits: Sequence[int] = (24, 36, 48, 60, 72),
    p_switch: float = 0.25,
    null_prior: float = 0.50,
    use_retrieval: bool = False,
) -> dict[str, Any]:
    """Detect unmarked mid-stream rule switches over higher-order `meta_hierarchical_bma`."""
    if not (0.0 < p_switch < 1.0):
        raise ValueError(f"p_switch must lie in (0, 1), got {p_switch!r}")
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    n = len(yi)
    valid_splits = [int(s) for s in splits if 16 <= int(s) <= n - 16]

    whole = meta_hierarchical_bma(xi, yi, q, null_prior=null_prior, use_retrieval=use_retrieval)
    ll_no_change = float(whole["log_marginal"])
    if not valid_splits:
        return {
            "switched": False,
            "best_split": 0,
            "log_bf_cp": 0.0,
            "suffix_x": xi,
            "suffix_y": yi,
            "p": whole["p"],
            "w_null": whole["w_null"],
            "abstain": whole["abstain"],
            "eps_hat": whole["eps_hat"],
        }

    split_lls: list[float] = []
    for s in valid_splits:
        left = meta_hierarchical_bma(
            xi[:s], yi[:s], None, null_prior=null_prior, use_retrieval=use_retrieval
        )
        right = meta_hierarchical_bma(
            xi[s:], yi[s:], None, null_prior=null_prior, use_retrieval=use_retrieval
        )
        split_lls.append(float(left["log_marginal"]) + float(right["log_marginal"]))

    m_s = max(split_lls)
    ll_one_change = m_s + math.log(sum(math.exp(v - m_s) for v in split_lls)) - math.log(len(valid_splits))
    log_bf_cp = ll_one_change - ll_no_change
    prior_odds = math.log(float(p_switch) / (1.0 - float(p_switch)))
    switched = (log_bf_cp + prior_odds) > 0.0
    best_split = valid_splits[int(np.argmax(split_lls))] if switched else 0

    sx = xi[best_split:]
    sy = yi[best_split:]
    if switched:
        pred = meta_hierarchical_bma(sx, sy, q, null_prior=null_prior, use_retrieval=use_retrieval)
    else:
        pred = whole

    return {
        "switched": bool(switched),
        "best_split": int(best_split),
        "log_bf_cp": float(log_bf_cp),
        "suffix_x": sx,
        "suffix_y": sy,
        "p": pred["p"],
        "w_null": pred["w_null"],
        "abstain": pred["abstain"],
        "eps_hat": pred["eps_hat"],
    }


__all__ = [
    "active_discover_meta",
    "meta_changepoint_v2",
    "meta_hierarchical_bma",
    "null_log_marginal",
]
