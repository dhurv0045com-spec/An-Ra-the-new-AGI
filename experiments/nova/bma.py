"""Shared-Noise Complete-Table BMA, Exact EIG Active Experimentation & Changepoint Detection.

DIA-72 core module (`BALAH / Janus Nova`). Pure NumPy `float64` implementation with:
  1. `beta_table_bma`: Complete-table Bayesian Model Averaging under Beta(1/2, 1/2) cell priors.
  2. `noisy_bool_bma`: Shared-flip-rate Noisy-Boolean Complete-Table BMA integrating `eps` over
     `EPS_GRID` with optional weighted-Hamming empty-cell backoff.
  3. `eig_scores`: Exact mutual information acquisition (`eig_full`, `eig_struct`, `eig_hybrid`)
     in Shannon bits over noisy observation probabilities `q_{S, eps}(x)`.
  4. `active_discover_bma`: Closed-loop active discovery with echo-safe distinct-row constraint
     (`allow_repeat=False`), EIG early stopping (`stop_eig`), and zero test-row leakage.
  5. `bma_changepoint` / `beta_changepoint`: Unmarked mid-stream rule-switch detection via
     exact marginal log-evidence ratios over candidate split points.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from .routes import exhaustive, lookup

EPS_GRID = np.array([1e-4, 0.01, 0.03, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30], dtype=np.float64)
_RAW_EPS_PRIOR = np.array([0.25, 0.14, 0.14, 0.13, 0.11, 0.09, 0.06, 0.05, 0.03], dtype=np.float64)
EPS_PRIOR = _RAW_EPS_PRIOR / _RAW_EPS_PRIOR.sum()
LOG_EPS_PRIOR = np.log(EPS_PRIOR)


def _bin_entropy(p: np.ndarray | float) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return -(arr * np.log2(arr) + (1.0 - arr) * np.log2(1.0 - arr))


H_EPS = _bin_entropy(EPS_GRID)


@lru_cache(maxsize=16)
def noisy_bool_tables(max_n: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Return `(log_lik, p_clean_one)` each shape `[E, max_n + 1, max_n + 1]` in `float64`."""
    n = max(1, int(max_n))
    neg = np.arange(n + 1, dtype=np.float64)[:, None]
    pos = np.arange(n + 1, dtype=np.float64)[None, :]
    ll = np.empty((len(EPS_GRID), n + 1, n + 1), dtype=np.float64)
    p1 = np.empty((len(EPS_GRID), n + 1, n + 1), dtype=np.float64)
    log_half = math.log(2.0)
    for ei, eps in enumerate(EPS_GRID):
        log_keep = math.log(1.0 - float(eps))
        log_flip = math.log(float(eps))
        l1 = pos * log_keep + neg * log_flip
        l0 = pos * log_flip + neg * log_keep
        m = np.maximum(l1, l0)
        ll[ei] = m + np.log(np.exp(l1 - m) + np.exp(l0 - m)) - log_half
        p1[ei] = 1.0 / (1.0 + np.exp(np.clip(l0 - l1, -60.0, 60.0)))
    return ll, p1


@lru_cache(maxsize=128)
def _group_layout(width: int, sizes: tuple[int, ...]) -> tuple[np.ndarray, int, np.ndarray]:
    arities = [1 << k for k in range(1, len(sizes) + 1)]
    counts = np.repeat(arities, sizes)
    offsets = counts.cumsum() - counts
    prior = np.repeat(
        [math.log(math.comb(width, k)) for k in range(1, len(sizes) + 1)], sizes
    )
    return offsets, int(counts.sum()), prior


def _encode_groups(
    x: np.ndarray,
    y: np.ndarray,
    groups: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Count `(neg, pos)` across all cells of all candidate groups without mutating inputs."""
    xf = np.asarray(x, dtype=np.float64)
    yi = np.asarray(y, dtype=np.intp)
    _n, d = xf.shape
    sizes = tuple(len(g) for g in groups)
    offset, ncell, prior = _group_layout(d, sizes)
    ng = len(offset)
    codes = np.zeros((d, ng), dtype=np.float64)
    start = 0
    for k, g in enumerate(groups, 1):
        arr = np.asarray(g, dtype=np.intp)
        if len(arr) > 0:
            codes[arr, np.arange(start, start + len(arr))[:, None]] = (1 << np.arange(k)).astype(np.float64)
            start += len(arr)
    addr_x = (xf @ codes).astype(np.intp) + offset[None, :]
    neg, pos = np.bincount((addr_x + yi[:, None] * ncell).ravel(), minlength=2 * ncell).reshape(2, ncell)
    return neg, pos, codes, offset, prior, (codes > 0.0).astype(np.float64)


def _weighted_hamming_fallback(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    inclusion: np.ndarray,
) -> np.ndarray:
    """Exact Nova weighted-Hamming predictor using `logit(inclusion)` weights."""
    eps = 1e-6
    inc = np.clip(np.asarray(inclusion, dtype=np.float64), eps, 1.0 - eps)
    # Note: sigmoid(logit(inc)) == inc cleanly!
    a_x = 2.0 * np.asarray(x, dtype=np.float64) - 1.0
    a_q = 2.0 * np.asarray(q, dtype=np.float64) - 1.0
    sc = (a_q * inc[None, :]) @ a_x.T
    sc = sc - sc.max(axis=1, keepdims=True)
    hw = np.exp(2.5 * sc)
    hw /= hw.sum(axis=1, keepdims=True)
    return hw @ np.asarray(y, dtype=np.float64)


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _group_members(groups: Sequence[np.ndarray], flat_idx: int) -> list[int]:
    pos = int(flat_idx)
    for g in groups:
        if pos < len(g):
            return [int(c) for c in g[pos]]
        pos -= len(g)
    return []


def beta_table_bma(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    groups: Sequence[np.ndarray],
    *,
    use_backoff: bool = True,
) -> dict[str, Any]:
    """Complete-table Bayesian Model Averaging with Beta(1/2, 1/2) per-cell posteriors."""
    xf = np.asarray(x, dtype=np.float64)
    yi = np.asarray(y, dtype=np.intp)
    qf = np.asarray(q, dtype=np.float64)
    n = len(xf)
    neg, pos, codes, offset, prior, inc_mat = _encode_groups(xf, yi, groups)
    tot = neg + pos
    log_ev_cells = lookup(n)[neg, pos]
    ll = np.add.reduceat(log_ev_cells, offset) - prior
    m_ll = float(ll.max())
    log_marg = m_ll + math.log(float(np.exp(ll - m_ll).sum()))
    w_g = np.exp(ll - m_ll)
    w_g /= w_g.sum()
    inclusion = inc_mat @ w_g
    cell_p = (pos + 0.5) / (tot + 1.0)

    addr_q = (qf @ codes).astype(np.intp) + offset[None, :]
    act = np.nonzero(w_g > 1e-9)[0]
    p_ham = _weighted_hamming_fallback(xf, yi, qf, inclusion) if use_backoff else None
    if len(act) == 0:
        p_out = p_ham if p_ham is not None else np.full(len(qf), 0.5, dtype=np.float64)
    else:
        aq = addr_q[:, act]
        pm = cell_p[aq]
        if p_ham is not None:
            empty = tot[aq] == 0
            if empty.any():
                pm = np.where(empty, p_ham[:, None], pm)
        p_out = pm @ (w_g[act] / w_g[act].sum())

    top_idx = int(np.argmax(w_g))
    return {
        "p": p_out,
        "inclusion": inclusion,
        "z": _safe_logit(inclusion),
        "group_weights": w_g,
        "log_marginal": log_marg,
        "top_group": _group_members(groups, top_idx),
    }


def noisy_bool_bma(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    groups: Sequence[np.ndarray],
    *,
    use_backoff: bool = True,
) -> dict[str, Any]:
    """Shared-noise Noisy-Boolean Complete-Table BMA integrating flip rate `eps` over `EPS_GRID`."""
    xf = np.asarray(x, dtype=np.float64)
    yi = np.asarray(y, dtype=np.intp)
    n = len(xf)
    neg, pos, codes, offset, prior, inc_mat = _encode_groups(xf, yi, groups)
    tot = neg + pos
    ll_tab, p1_tab = noisy_bool_tables(max(n, 64))
    ll_cells = ll_tab[:, neg, pos]  # [E, ncell]
    ll_e = np.add.reduceat(ll_cells, offset, axis=1) - prior[None, :] + LOG_EPS_PRIOR[:, None]
    m_e = float(ll_e.max())
    exp_e = np.exp(ll_e - m_e)
    z_sum = float(exp_e.sum())
    log_marg = m_e + math.log(z_sum)
    w_eg = exp_e / z_sum
    w_g = w_eg.sum(axis=0)
    eps_post = w_eg.sum(axis=1)
    eps_hat = float(eps_post @ EPS_GRID)
    inclusion = inc_mat @ w_g

    p_out = None
    if q is not None:
        qf = np.asarray(q, dtype=np.float64)
        addr_q = (qf @ codes).astype(np.intp) + offset[None, :]
        p_ham = _weighted_hamming_fallback(xf, yi, qf, inclusion) if use_backoff else None
        p_out = np.zeros(len(qf), dtype=np.float64)
        w_acc = 0.0
        for ei in range(len(EPS_GRID)):
            we = w_eg[ei]
            if float(we.sum()) < 1e-15:
                continue
            act = np.nonzero(we > 1e-14)[0]
            if len(act) == 0:
                continue
            aq = addr_q[:, act]
            pm = p1_tab[ei, neg[aq], pos[aq]]
            if p_ham is not None:
                empty = tot[aq] == 0
                if empty.any():
                    pm = np.where(empty, p_ham[:, None], pm)
            w_act = we[act]
            p_out += pm @ w_act
            w_acc += float(w_act.sum())
        if w_acc > 0.0:
            p_out /= w_acc
        else:
            p_out = p_ham if p_ham is not None else np.full(len(qf), 0.5, dtype=np.float64)

    top_idx = int(np.argmax(w_g))
    return {
        "p": p_out,
        "inclusion": inclusion,
        "z": _safe_logit(inclusion),
        "group_weights": w_g,
        "eps_posterior": eps_post,
        "eps_hat": eps_hat,
        "log_marginal": log_marg,
        "w_eg": w_eg,
        "neg": neg,
        "pos": pos,
        "codes": codes,
        "offset": offset,
        "top_group": _group_members(groups, top_idx),
    }


def eig_scores(
    x: np.ndarray,
    y: np.ndarray,
    cand_x: np.ndarray,
    groups: Sequence[np.ndarray],
    *,
    mode: str = "eig_full",
) -> tuple[np.ndarray, float, float]:
    """Compute exact Shannon EIG (bits) for every candidate row in `cand_x`.

    Modes:
      - `eig_full`:   `I(Y(x); S, eps, f_S | D) = H2(E[q(x)]) - E[H2(eps)]`
      - `eig_struct`: `I(Y(x); S, eps | D)      = H2(E[q(x)]) - E[H2(q(x))]`
      - `eig_hybrid`: `eig_full + eig_struct`
    """
    if mode not in ("eig_full", "eig_struct", "eig_hybrid"):
        raise ValueError(f"Unknown EIG mode: {mode!r}")
    post = noisy_bool_bma(x, y, None, groups, use_backoff=False)
    w_eg = post["w_eg"]
    neg = post["neg"]
    pos = post["pos"]
    codes = post["codes"]
    offset = post["offset"]
    eps_post = post["eps_posterior"]
    _, p1_tab = noisy_bool_tables(max(len(x), 64))

    cf = np.asarray(cand_x, dtype=np.float64)
    addr_c = (cf @ codes).astype(np.intp) + offset[None, :]
    q_mean = np.zeros(len(cf), dtype=np.float64)
    exp_ent = np.zeros(len(cf), dtype=np.float64)
    noise_floor = float(eps_post @ H_EPS)

    for ei, eps in enumerate(EPS_GRID):
        we = w_eg[ei]
        if float(we.sum()) < 1e-8:
            continue
        act = np.nonzero(we > 1e-6)[0]
        if len(act) == 0:
            continue
        ac = addr_c[:, act]
        pc = p1_tab[ei, neg[ac], pos[ac]]
        qc = (1.0 - float(eps)) * pc + float(eps) * (1.0 - pc)
        w_act = we[act]
        q_mean += qc @ w_act
        if mode != "eig_full":
            exp_ent += _bin_entropy(qc) @ w_act

    w_norm = float(w_eg[w_eg > 1e-6].sum())
    if w_norm > 0.0 and w_norm < 0.999999:
        q_mean = np.clip(q_mean / w_norm, 1e-12, 1.0 - 1e-12)
        if mode != "eig_full":
            exp_ent = exp_ent / w_norm

    h_mean = _bin_entropy(q_mean)
    e_full = np.maximum(0.0, h_mean - noise_floor)
    if mode == "eig_full":
        scores = e_full
    elif mode == "eig_struct":
        scores = np.maximum(0.0, h_mean - exp_ent)
    else:
        scores = e_full + np.maximum(0.0, h_mean - exp_ent)

    return scores, float(scores.max()) if len(scores) else 0.0, float(post["eps_hat"])


def active_discover_bma(
    x_init: np.ndarray,
    y_init: np.ndarray,
    oracle_fn: Callable[[np.ndarray], int],
    *,
    budget: int = 24,
    groups_fn: Callable[[np.ndarray, np.ndarray], Sequence[np.ndarray]] | None = None,
    mode: str = "eig_full",
    allow_repeat: bool = True,
    stop_eig: float = 0.0,
    cand_pool_size: int = 96,
    refresh_every: int = 4,
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
) -> dict[str, Any]:
    """Closed-loop noise-aware active discovery with echo-safe constraint & EIG early stopping."""
    xa = np.asarray(x_init, dtype=np.float64).copy()
    ya = np.asarray(y_init, dtype=np.intp).copy()
    n_init, d = xa.shape
    rng = np.random.default_rng(seed)

    excluded: set[tuple[int, ...]] = set()
    if exclude_rows is not None:
        for r in np.asarray(exclude_rows, dtype=np.intp):
            excluded.add(tuple(r.tolist()))

    seen_rows: set[tuple[int, ...]] = {tuple(r.astype(np.intp).tolist()) for r in xa}
    if groups_fn is None:
        cur_groups: Sequence[np.ndarray] = exhaustive()
    else:
        cur_groups = groups_fn(xa, ya)

    eps_trace: list[float] = []
    eig_trace: list[float] = []
    repeat_count = 0
    queries_used = 0
    stopped_early = False

    for step in range(int(budget)):
        if groups_fn is not None and step > 0 and (step % max(1, int(refresh_every)) == 0):
            cur_groups = groups_fn(xa, ya)

        # Build candidate pool strictly disjoint from `exclude_rows`
        n_fresh = cand_pool_size if not allow_repeat else max(16, cand_pool_size - min(32, len(xa)))
        fresh: list[np.ndarray] = []
        tries = 0
        max_tries = n_fresh * 20 + 200
        while len(fresh) < n_fresh and tries < max_tries:
            tries += 1
            r = rng.integers(0, 2, size=d, dtype=np.intp)
            rt = tuple(r.tolist())
            if rt in excluded:
                continue
            if (not allow_repeat) and (rt in seen_rows):
                continue
            fresh.append(r)

        if allow_repeat:
            hist_tail = xa[-min(32, len(xa)) :].astype(np.intp)
            hist_list = [r for r in hist_tail if tuple(r.tolist()) not in excluded]
            cands_list = fresh + hist_list
        else:
            cands_list = fresh

        if not cands_list:
            stopped_early = True
            break

        cand_x = np.asarray(cands_list, dtype=np.float64)
        scores, max_eig, eps_hat = eig_scores(xa, ya, cand_x, cur_groups, mode=mode)
        eps_trace.append(round(eps_hat, 6))
        eig_trace.append(round(max_eig, 6))

        if stop_eig > 0.0 and max_eig < float(stop_eig):
            stopped_early = True
            break

        best_i = int(np.argmax(scores))
        xq = cand_x[best_i : best_i + 1]
        rt = tuple(xq[0].astype(np.intp).tolist())
        if rt in seen_rows:
            repeat_count += 1
        seen_rows.add(rt)
        yq = int(oracle_fn(xq[0].astype(np.intp)))
        xa = np.vstack([xa, xq])
        ya = np.concatenate([ya, [yq]])
        queries_used += 1

    # Refresh sparse groups once after final acquisition before returning
    if groups_fn is not None:
        cur_groups = groups_fn(xa, ya)

    return {
        "final_x": xa,
        "final_y": ya,
        "final_groups": cur_groups,
        "n_init": n_init,
        "queries_used": queries_used,
        "repeat_count": repeat_count,
        "stopped_early": stopped_early,
        "eps_hat_trace": eps_trace,
        "max_eig_trace": eig_trace,
    }


def _log_add_exp(a: float, b: float) -> float:
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _log_sum_exp(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def bma_changepoint(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    groups: Sequence[np.ndarray],
    *,
    splits: Sequence[int] = (16, 24, 32, 40, 48, 56, 64, 72, 80),
) -> dict[str, Any]:
    """Detect an unmarked mid-stream rule switch using Shared-`eps` Noisy-Boolean log-evidence."""
    xf = np.asarray(x, dtype=np.float64)
    yi = np.asarray(y, dtype=np.intp)
    qf = np.asarray(q, dtype=np.float64)
    n = len(xf)
    valid_splits = [int(s) for s in splits if 8 <= int(s) <= n - 8]
    whole = noisy_bool_bma(xf, yi, None, groups, use_backoff=False)
    ll_no_change = float(whole["log_marginal"])

    if not valid_splits:
        res = noisy_bool_bma(xf, yi, qf, groups, use_backoff=True)
        return {
            "switched": False,
            "best_split": None,
            "log_bayes_factor": 0.0,
            "p": res["p"],
            "eps_hat": res["eps_hat"],
            "inclusion": res["inclusion"],
        }

    split_lls: list[float] = []
    for s in valid_splits:
        left = noisy_bool_bma(xf[:s], yi[:s], None, groups, use_backoff=False)
        right = noisy_bool_bma(xf[s:], yi[s:], None, groups, use_backoff=False)
        split_lls.append(float(left["log_marginal"]) + float(right["log_marginal"]))

    ll_one_change = _log_sum_exp(split_lls) - math.log(len(valid_splits))
    log_bf = ll_one_change - ll_no_change
    switched = log_bf > 0.0
    best_split = valid_splits[int(np.argmax(split_lls))] if switched else None
    sx = xf[best_split:] if best_split is not None else xf
    sy = yi[best_split:] if best_split is not None else yi
    pred = noisy_bool_bma(sx, sy, qf, groups, use_backoff=True)
    return {
        "switched": switched,
        "best_split": best_split,
        "log_bayes_factor": float(log_bf),
        "p": pred["p"],
        "eps_hat": pred["eps_hat"],
        "inclusion": pred["inclusion"],
    }


def beta_changepoint(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    groups: Sequence[np.ndarray],
    *,
    splits: Sequence[int] = (16, 24, 32, 40, 48, 56, 64, 72, 80),
) -> dict[str, Any]:
    """DIA-70C Beta(1/2, 1/2) changepoint baseline paired with `beta_table_bma` prediction."""
    xf = np.asarray(x, dtype=np.float64)
    yi = np.asarray(y, dtype=np.intp)
    qf = np.asarray(q, dtype=np.float64)
    n = len(xf)
    valid_splits = [int(s) for s in splits if 8 <= int(s) <= n - 8]
    whole = beta_table_bma(xf, yi, qf, groups, use_backoff=True)
    ll_no_change = float(whole["log_marginal"])

    if not valid_splits:
        return {
            "switched": False,
            "best_split": None,
            "log_bayes_factor": 0.0,
            "p": whole["p"],
            "inclusion": whole["inclusion"],
        }

    split_lls: list[float] = []
    for s in valid_splits:
        left = beta_table_bma(xf[:s], yi[:s], qf[:1], groups, use_backoff=False)
        right = beta_table_bma(xf[s:], yi[s:], qf[:1], groups, use_backoff=False)
        split_lls.append(float(left["log_marginal"]) + float(right["log_marginal"]))

    ll_one_change = _log_sum_exp(split_lls) - math.log(len(valid_splits))
    log_bf = ll_one_change - ll_no_change
    switched = log_bf > 0.0
    best_split = valid_splits[int(np.argmax(split_lls))] if switched else None
    if switched and best_split is not None:
        pred = beta_table_bma(xf[best_split:], yi[best_split:], qf, groups, use_backoff=True)
    else:
        pred = whole
    return {
        "switched": switched,
        "best_split": best_split,
        "log_bayes_factor": float(log_bf),
        "p": pred["p"],
        "inclusion": pred["inclusion"],
    }


__all__ = [
    "EPS_GRID",
    "EPS_PRIOR",
    "H_EPS",
    "LOG_EPS_PRIOR",
    "active_discover_bma",
    "beta_changepoint",
    "beta_table_bma",
    "bma_changepoint",
    "eig_scores",
    "noisy_bool_bma",
    "noisy_bool_tables",
]
