"""Fast Incremental Exact BMA & Hierarchical Compositional Active Discovery Beyond Order 4.

DIA-73 core module (`BALAH / Janus Nova`). Pure NumPy `float64` inference with `float32`
bit-address matrix multiplies (exact for 0/1 inputs and powers of two <= 8):
  1. `IncrementalBMA`: Exact O(ng * E) incremental observation updates and folded-cell
     prediction/EIG matching `experiments.nova.bma` without recomputing full bit-addresses.
  2. `build_latent_features` / `select_diverse_features`: 120 unordered pairs x 5 Boolean gate
     equivalence classes (600 features) with pair-diverse top-`k_lat` + top-`k_raw` selection.
  3. `hierarchical_bma`: Normalized 3-tier Bayesian Model Averaging combining:
       - Tier 1 (`flat`):  order-1..4 over 16 raw inputs (exact normalized prior),
       - Tier 2 (`gated`): depth-1 branch on gate `x_g` with shared `eps`, order-1..3 per side,
       - Tier 3 (`comp`):  top-12 diverse 2-input latent gates + top-4 raw, order-1..3,
                           pure-raw masked, conservative full-space prior `comb(616, k) - comb(16, k)`.
  4. `active_discover_hier`: Echo-safe (`allow_repeat=False`) hierarchical noise-aware EIG
     active discovery with incremental Tier-1 updates and periodic Tier-2/3 refreshes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from itertools import combinations
from typing import Any

import numpy as np

from .bma import EPS_GRID, H_EPS, LOG_EPS_PRIOR, _bin_entropy, noisy_bool_tables
from .routes import exhaustive

TIER_ORDER = ("flat", "gated", "comp")
DEFAULT_TIER_PRIOR = (0.55, 0.25, 0.20)


@lru_cache(maxsize=8)
def _noisy_q_tables(max_n: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached `(ll_tab, p1_tab, q1_tab)` each shape `[E, max_n + 1, max_n + 1]`."""
    ll_tab, p1_tab = noisy_bool_tables(max_n)
    eps = EPS_GRID[:, None, None]
    q1_tab = (1.0 - eps) * p1_tab + eps * (1.0 - p1_tab)
    return ll_tab, p1_tab, q1_tab


@lru_cache(maxsize=16)
def _groups_upto(width: int, max_k: int) -> tuple[np.ndarray, ...]:
    return tuple(
        np.asarray(list(combinations(range(width), k)), dtype=np.intp)
        for k in range(1, max_k + 1)
    )


def _prep_layout(
    width: int, groups: Sequence[np.ndarray]
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(offset, ncell, prior_norm, codes_f32, cell_to_g, inc_mat)`.

    `prior_norm = log(comb(width, k)) + log(len(groups))` guarantees `sum_S exp(-prior_norm) == 1.0`
    strictly when `groups` enumerates all subsets of orders `1..len(groups)`.
    """
    n_orders = len(groups)
    sizes = tuple(len(g) for g in groups)
    arities = [1 << k for k in range(1, n_orders + 1)]
    counts = np.repeat(arities, sizes)
    offsets = counts.cumsum() - counts
    ncell = int(counts.sum())
    log_k = math.log(n_orders) if n_orders > 0 else 0.0
    prior_norm = np.repeat(
        [math.log(math.comb(width, k)) + log_k for k in range(1, n_orders + 1)], sizes
    ).astype(np.float64)
    ng = len(offsets)
    codes_f32 = np.zeros((width, ng), dtype=np.float32)
    start = 0
    for k, g in enumerate(groups, 1):
        arr = np.asarray(g, dtype=np.intp)
        if len(arr) > 0:
            codes_f32[arr, np.arange(start, start + len(arr))[:, None]] = (
                1 << np.arange(k)
            ).astype(np.float32)
            start += len(arr)
    cell_to_g = np.repeat(np.arange(ng, dtype=np.intp), counts)
    inc_mat = (codes_f32 > 0.0).astype(np.float64)
    return offsets, ncell, prior_norm, codes_f32, cell_to_g, inc_mat


@lru_cache(maxsize=8)
def _default_layouts() -> dict[str, tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    return {
        "L16_4": _prep_layout(16, exhaustive()),
        "L15_3": _prep_layout(15, _groups_upto(15, 3)),
        "L16_3": _prep_layout(16, _groups_upto(16, 3)),
    }


@lru_cache(maxsize=4)
def _pairs_for_width(width: int) -> np.ndarray:
    return np.asarray(list(combinations(range(width), 2)), dtype=np.intp)


@lru_cache(maxsize=4)
def _tier3_adjustment(width: int = 16, k_lat: int = 12, max_k: int = 3) -> np.ndarray:
    """Exact full-space combinatorial prior adjustment for `comp` tier (pure-raw masked to -1e18).

    Universe size for `width` raw inputs is `n_lat_total = comb(width, 2) * 5` latent gates plus
    `width` raw inputs. Valid order-`k` groups with >= 1 latent feature number
    `comb(n_lat_total + width, k) - comb(width, k)`.
    """
    n_lat_total = math.comb(width, 2) * 5
    n_univ = n_lat_total + width
    groups = _groups_upto(width, max_k)
    log_max_k = math.log(max_k)
    adj: list[float] = []
    for k, g in enumerate(groups, 1):
        base_pen = math.log(math.comb(width, k)) + log_max_k
        true_pen = math.log(math.comb(n_univ, k) - math.comb(width, k)) + log_max_k
        delta = base_pen - true_pen
        for grp in g:
            if all(int(c) >= k_lat for c in grp):
                adj.append(-1e18)
            else:
                adj.append(delta)
    return np.asarray(adj, dtype=np.float64)


def _group_members(groups: Sequence[np.ndarray], flat_idx: int) -> list[int]:
    pos = int(flat_idx)
    for g in groups:
        if pos < len(g):
            return [int(c) for c in g[pos]]
        pos -= len(g)
    return []


def _log_sum_exp(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _ensure_tables_capacity(max_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cap = 128
    while cap < max_n:
        cap *= 2
    return _noisy_q_tables(cap)


def _eval_tier_layout(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    layout: tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    extra_adj: np.ndarray | None = None,
    need_per_eps: bool = False,
) -> dict[str, Any]:
    """Evaluate a complete normalized BMA tier returning exact log-marginal, clean `p`, noisy `q`."""
    off, nc, pr_norm, cd, c2g, _ = layout
    xf32 = np.asarray(x, dtype=np.float32)
    yi = np.asarray(y, dtype=np.intp)
    n_obs = len(yi)
    ll_tab, p1_tab, q1_tab = _ensure_tables_capacity(max(n_obs, 64))

    ax = (xf32 @ cd).astype(np.intp) + off[None, :]
    neg, pos = np.bincount((ax + yi[:, None] * nc).ravel(), minlength=2 * nc).reshape(2, nc)
    ll_e = np.add.reduceat(ll_tab[:, neg, pos], off, axis=1) - pr_norm[None, :]
    if extra_adj is not None:
        ll_e = ll_e + extra_adj[None, :]

    m_row = ll_e.max(axis=1, keepdims=True)
    exp_row = np.exp(ll_e - m_row)
    z_row = exp_row.sum(axis=1)
    ll_per_eps = m_row[:, 0] + np.log(np.maximum(z_row, 1e-300))

    ll_joint = ll_e + LOG_EPS_PRIOR[:, None]
    m_j = float(ll_joint.max())
    exp_j = np.exp(ll_joint - m_j)
    z_j = float(exp_j.sum())
    log_marg = m_j + math.log(max(z_j, 1e-300))
    w_eg = exp_j / max(z_j, 1e-300)
    eps_post = w_eg.sum(axis=1)
    eps_hat = float(eps_post @ EPS_GRID)

    p_marg = None
    q_marg = None
    p_per_eps = None
    q_per_eps = None
    if q is not None and len(q) > 0:
        qf32 = np.asarray(q, dtype=np.float32)
        aq = (qf32 @ cd).astype(np.intp) + off[None, :]
        p1_v = p1_tab[:, neg, pos]
        q1_v = q1_tab[:, neg, pos]
        P_joint = (w_eg[:, c2g] * p1_v).sum(axis=0)
        Q_joint = (w_eg[:, c2g] * q1_v).sum(axis=0)
        p_marg = P_joint[aq].sum(axis=1)
        q_marg = Q_joint[aq].sum(axis=1)
        if need_per_eps:
            w_cond = exp_row / np.maximum(z_row[:, None], 1e-300)
            p_per_eps = np.empty((len(EPS_GRID), len(q)), dtype=np.float64)
            q_per_eps = np.empty((len(EPS_GRID), len(q)), dtype=np.float64)
            for ei in range(len(EPS_GRID)):
                we_c = w_cond[ei, c2g]
                p_per_eps[ei] = (we_c * p1_v[ei])[aq].sum(axis=1)
                q_per_eps[ei] = (we_c * q1_v[ei])[aq].sum(axis=1)

    return {
        "log_marginal": log_marg,
        "ll_per_eps": ll_per_eps,
        "eps_post": eps_post,
        "eps_hat": eps_hat,
        "w_eg": w_eg,
        "neg": neg,
        "pos": pos,
        "p": p_marg,
        "q": q_marg,
        "p_per_eps": p_per_eps,
        "q_per_eps": q_per_eps,
    }


def _weighted_hamming_fallback(
    x: np.ndarray, y: np.ndarray, q: np.ndarray, inclusion: np.ndarray
) -> np.ndarray:
    inc = np.clip(np.asarray(inclusion, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    ax = 2.0 * np.asarray(x, dtype=np.float64) - 1.0
    aq = 2.0 * np.asarray(q, dtype=np.float64) - 1.0
    sc = (aq * inc[None, :]) @ ax.T
    sc = sc - sc.max(axis=1, keepdims=True)
    hw = np.exp(2.5 * sc)
    hw /= hw.sum(axis=1, keepdims=True)
    return hw @ np.asarray(y, dtype=np.float64)


class IncrementalBMA:
    """Exact incremental Shared-Noise Complete-Table BMA engine.

    Maintains `(neg, pos, ll_e, p1_vals, q1_vals)` across all cells and `E=9` noise points so each
    new observation updates only `ng` cells in O(ng * E) without re-addressing past observations.
    """

    def __init__(
        self,
        x_init: np.ndarray,
        y_init: np.ndarray,
        groups: Sequence[np.ndarray] | None = None,
        *,
        max_n: int = 128,
        extra_adj: np.ndarray | None = None,
        layout: tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        xf = np.asarray(x_init, dtype=np.float32)
        yi = np.asarray(y_init, dtype=np.intp)
        n, d = xf.shape
        self.width = d
        self.groups: Sequence[np.ndarray] = exhaustive() if groups is None else groups
        if layout is None:
            if d == 16 and len(self.groups) == 4 and len(self.groups[3]) == 1820:
                layout = _default_layouts()["L16_4"]
            else:
                layout = _prep_layout(d, self.groups)
        off, nc, pr_norm, cd, c2g, inc_mat = layout
        self._offset = off
        self._ncell = nc
        self._prior_norm = pr_norm
        self._extra_adj = None if extra_adj is None else np.asarray(extra_adj, dtype=np.float64)
        self._codes_f32 = cd
        self._cell_to_g = c2g
        self._inc_mat = inc_mat
        self._ng = len(off)
        self._max_n = max(128, int(max_n), n + 64)
        self._ll_tab, self._p1_tab, self._q1_tab = _ensure_tables_capacity(self._max_n)
        self.n_obs = n

        ax = (xf @ cd).astype(np.intp) + off[None, :]
        neg, pos = np.bincount((ax + yi[:, None] * nc).ravel(), minlength=2 * nc).reshape(2, nc)
        self.neg = neg.astype(np.intp, copy=True)
        self.pos = pos.astype(np.intp, copy=True)
        self._p1_vals = self._p1_tab[:, self.neg, self.pos].copy()
        self._q1_vals = self._q1_tab[:, self.neg, self.pos].copy()
        self._offset_i32 = off.astype(np.int32)
        self._order_slices: list[tuple[int, int, int, int, int]] = []
        g_pos = 0
        c_pos = 0
        for k, grp in enumerate(self.groups, 1):
            ng_k = len(grp)
            if ng_k > 0:
                arity = 1 << k
                nc_k = ng_k * arity
                self._order_slices.append((g_pos, g_pos + ng_k, c_pos, c_pos + nc_k, arity))
                g_pos += ng_k
                c_pos += nc_k
        self._fold_buf = np.empty(nc, dtype=np.float64)
        base = np.add.reduceat(self._ll_tab[:, self.neg, self.pos], off, axis=1) - pr_norm[None, :]
        if self._extra_adj is not None:
            base = base + self._extra_adj[None, :]
        self._ll_e = base + LOG_EPS_PRIOR[:, None]
        self._hist_x = xf.astype(np.float64, copy=True)
        self._hist_y = yi.copy()
        self._pending_x: list[np.ndarray] = []
        self._pending_y: list[int] = []

    def _grow_tables_if_needed(self, target_n: int) -> None:
        if target_n >= self._ll_tab.shape[1]:
            self._max_n = max(self._max_n * 2, target_n + 64)
            self._ll_tab, self._p1_tab, self._q1_tab = _ensure_tables_capacity(self._max_n)

    def _flush_history(self) -> None:
        if self._pending_x:
            self._hist_x = np.vstack([self._hist_x, np.asarray(self._pending_x, dtype=np.float64)])
            self._hist_y = np.concatenate([self._hist_y, np.asarray(self._pending_y, dtype=np.intp)])
            self._pending_x.clear()
            self._pending_y.clear()

    def observe(self, x_row: np.ndarray, y_bit: int) -> None:
        """Incrementally assimilate one binary observation `(x_row, y_bit)` in O(ng * E)."""
        xr = np.asarray(x_row, dtype=np.float32).reshape(self.width)
        yb = int(y_bit)
        if yb not in (0, 1):
            raise ValueError(f"Expected binary label in {{0, 1}}, got {y_bit!r}")
        a_new = (xr @ self._codes_f32).astype(np.intp) + self._offset
        n0 = self.neg[a_new]
        n1 = self.pos[a_new]
        self._grow_tables_if_needed(int(np.maximum(n0.max(), n1.max())) + 1)
        old_ll = self._ll_tab[:, n0, n1]
        if yb == 1:
            n1_new = n1 + 1
            self.pos[a_new] = n1_new
            n0_new = n0
        else:
            n0_new = n0 + 1
            self.neg[a_new] = n0_new
            n1_new = n1
        self._ll_e += self._ll_tab[:, n0_new, n1_new] - old_ll
        self._p1_vals[:, a_new] = self._p1_tab[:, n0_new, n1_new]
        self._q1_vals[:, a_new] = self._q1_tab[:, n0_new, n1_new]
        self.n_obs += 1
        self._pending_x.append(xr)
        self._pending_y.append(yb)

    def _fold_weighted_cells(
        self, w_eg: np.ndarray, eps_post: np.ndarray, vals: np.ndarray, e_lim: float, g_lim: float
    ) -> tuple[np.ndarray, float]:
        """Fold `(eps, group)` weights into one contiguous cell vector via per-order `einsum`."""
        e_act = [ei for ei in range(len(EPS_GRID)) if float(eps_post[ei]) >= e_lim]
        if not e_act:
            return np.zeros(self._ncell, dtype=np.float64), 0.0
        w_masked = np.where(w_eg[e_act] > g_lim, w_eg[e_act], 0.0)
        w_norm = float(w_masked.sum())
        if w_norm <= 0.0:
            return np.zeros(self._ncell, dtype=np.float64), 0.0
        v_sub = vals[e_act]
        n_e = len(e_act)
        out = self._fold_buf
        for g0, g1, c0, c1, arity in self._order_slices:
            qv = v_sub[:, c0:c1].reshape(n_e, g1 - g0, arity)
            out[c0:c1] = np.einsum("eg,egc->gc", w_masked[:, g0:g1], qv).ravel()
        return out, w_norm

    def posterior(self) -> dict[str, Any]:
        """Return exact joint posterior `(w_eg, w_g, eps_post, eps_hat, log_marginal, inclusion)`."""
        m_e = float(self._ll_e.max())
        exp_e = np.exp(self._ll_e - m_e)
        z_sum = float(exp_e.sum())
        log_marg = m_e + math.log(z_sum)
        w_eg = exp_e / z_sum
        w_g = w_eg.sum(axis=0)
        eps_post = w_eg.sum(axis=1)
        eps_hat = float(eps_post @ EPS_GRID)
        inclusion = self._inc_mat @ w_g
        return {
            "w_eg": w_eg,
            "w_g": w_g,
            "eps_post": eps_post,
            "eps_hat": eps_hat,
            "log_marginal": log_marg,
            "inclusion": inclusion,
            "top_group": _group_members(self.groups, int(np.argmax(w_g))),
        }

    def predict(
        self, q: np.ndarray, *, use_backoff: bool = False, w_thresh: float = 0.0
    ) -> np.ndarray:
        """Predict clean `P(y=1 | x=q, D)` by folding active `(eps, group)` weights over cells."""
        qf = np.asarray(q, dtype=np.float32)
        post = self.posterior()
        w_eg = post["w_eg"]
        eps_post = post["eps_post"]
        e_lim = 1e-15 if w_thresh == 0.0 else max(1e-15, w_thresh * 0.01)
        g_lim = 1e-14 if w_thresh == 0.0 else w_thresh

        if use_backoff:
            self._flush_history()
            p_ham = _weighted_hamming_fallback(
                self._hist_x, self._hist_y, qf.astype(np.float64), post["inclusion"]
            )
            tot = self.neg + self.pos
            p_out = np.zeros(len(qf), dtype=np.float64)
            w_acc = 0.0
            act_g = np.nonzero((w_eg > g_lim).any(axis=0))[0]
            if len(act_g) == 0:
                return p_ham
            addr_q = (qf @ self._codes_f32[:, act_g]).astype(np.intp) + self._offset[act_g][None, :]
            for ei in range(len(EPS_GRID)):
                if float(eps_post[ei]) < e_lim:
                    continue
                we_act = w_eg[ei, act_g]
                sub = np.nonzero(we_act > g_lim)[0]
                if len(sub) == 0:
                    continue
                aq = addr_q[:, sub]
                pm = self._p1_vals[ei, aq]
                empty = tot[aq] == 0
                if empty.any():
                    pm = np.where(empty, p_ham[:, None], pm)
                w_sub = we_act[sub]
                p_out += pm @ w_sub
                w_acc += float(w_sub.sum())
            return p_out / w_acc if w_acc > 0.0 else p_ham

        p_cell, w_norm = self._fold_weighted_cells(
            w_eg, eps_post, self._p1_vals, e_lim, g_lim
        )
        if w_norm <= 0.0:
            return np.full(len(qf), 0.5, dtype=np.float64)
        addr_q = (qf @ self._codes_f32).astype(np.int32) + self._offset_i32[None, :]
        return p_cell[addr_q].sum(axis=1) / w_norm

    def noisy_probs(self, cand_x: np.ndarray, *, w_thresh: float = 1e-6) -> tuple[np.ndarray, float]:
        """Return `(q_mean, noise_floor)` matching `bma.eig_scores` normalization."""
        cf = np.asarray(cand_x, dtype=np.float32)
        post = self.posterior()
        eps_post = post["eps_post"]
        noise_floor = float(eps_post @ H_EPS)
        e_lim = 1e-8 if w_thresh >= 1e-6 else 1e-15
        g_lim = 1e-14 if w_thresh == 0.0 else w_thresh

        q_cell, w_norm = self._fold_weighted_cells(
            post["w_eg"], eps_post, self._q1_vals, e_lim, g_lim
        )
        if w_norm <= 0.0:
            return np.full(len(cf), 0.5, dtype=np.float64), noise_floor
        addr_c = (cf @ self._codes_f32).astype(np.int32) + self._offset_i32[None, :]
        q_mean = q_cell[addr_c].sum(axis=1)
        if 0.0 < w_norm < 0.999999:
            q_mean = np.clip(q_mean / w_norm, 1e-12, 1.0 - 1e-12)
        return q_mean, noise_floor

    def eig_scores(
        self,
        cand_x: np.ndarray,
        *,
        mode: str = "eig_full",
        w_thresh: float = 1e-6,
    ) -> tuple[np.ndarray, float, float]:
        """Compute exact Shannon EIG (bits) matching `experiments.nova.bma.eig_scores`."""
        if mode not in ("eig_full", "eig_struct", "eig_hybrid"):
            raise ValueError(f"Unknown EIG mode: {mode!r}")
        cf = np.asarray(cand_x, dtype=np.float32)
        post = self.posterior()
        w_eg = post["w_eg"]
        eps_post = post["eps_post"]
        noise_floor = float(eps_post @ H_EPS)
        e_lim = 1e-8 if w_thresh >= 1e-6 else 1e-15
        g_lim = 1e-14 if w_thresh == 0.0 else w_thresh

        if mode == "eig_full":
            q_cell, w_norm = self._fold_weighted_cells(
                w_eg, eps_post, self._q1_vals, e_lim, g_lim
            )
            if w_norm <= 0.0:
                return np.zeros(len(cf), dtype=np.float64), 0.0, float(post["eps_hat"])
            addr_c = (cf @ self._codes_f32).astype(np.int32) + self._offset_i32[None, :]
            q_mean = q_cell[addr_c].sum(axis=1)
            if 0.0 < w_norm < 0.999999:
                q_mean = np.clip(q_mean / w_norm, 1e-12, 1.0 - 1e-12)
            scores = np.maximum(0.0, _bin_entropy(q_mean) - noise_floor)
            return scores, float(scores.max()) if len(scores) else 0.0, float(post["eps_hat"])

        e_act = [ei for ei in range(len(EPS_GRID)) if float(eps_post[ei]) >= e_lim]
        g_mask = np.zeros(self._ng, dtype=bool)
        for ei in e_act:
            g_mask |= w_eg[ei] > g_lim
        act_g = np.nonzero(g_mask)[0]
        if len(act_g) == 0:
            zeros = np.zeros(len(cf), dtype=np.float64)
            return zeros, 0.0, float(post["eps_hat"])

        addr_c = (cf @ self._codes_f32[:, act_g]).astype(np.intp) + self._offset[act_g][None, :]
        q_mean = np.zeros(len(cf), dtype=np.float64)
        exp_ent = np.zeros(len(cf), dtype=np.float64)
        for ei in e_act:
            we_act = w_eg[ei, act_g]
            sub = np.nonzero(we_act > g_lim)[0]
            if len(sub) == 0:
                continue
            qc = self._q1_vals[ei, addr_c[:, sub]]
            w_sub = we_act[sub]
            q_mean += qc @ w_sub
            exp_ent += _bin_entropy(qc) @ w_sub

        w_norm = float(w_eg[w_eg > g_lim].sum())
        if 0.0 < w_norm < 0.999999:
            q_mean = np.clip(q_mean / w_norm, 1e-12, 1.0 - 1e-12)
            exp_ent = exp_ent / w_norm

        h_mean = _bin_entropy(q_mean)
        e_full = np.maximum(0.0, h_mean - noise_floor)
        if mode == "eig_struct":
            scores = np.maximum(0.0, h_mean - exp_ent)
        else:
            scores = e_full + np.maximum(0.0, h_mean - exp_ent)
        return scores, float(scores.max()) if len(scores) else 0.0, float(post["eps_hat"])


def active_discover_fast(
    x_init: np.ndarray,
    y_init: np.ndarray,
    oracle_fn: Callable[[np.ndarray], int],
    *,
    budget: int = 24,
    mode: str = "eig_full",
    allow_repeat: bool = False,
    stop_eig: float = 0.0,
    cand_pool_size: int = 96,
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
    w_thresh: float = 1e-6,
) -> dict[str, Any]:
    """Echo-safe closed-loop active discovery backed by `IncrementalBMA`."""
    xa = np.asarray(x_init, dtype=np.intp).copy()
    ya = np.asarray(y_init, dtype=np.intp).copy()
    n_init, d = xa.shape
    rng = np.random.default_rng(seed)

    excluded: set[tuple[int, ...]] = set()
    if exclude_rows is not None:
        for row in np.asarray(exclude_rows, dtype=np.intp):
            excluded.add(tuple(row.tolist()))
    seen_rows: set[tuple[int, ...]] = {tuple(row.tolist()) for row in xa}

    engine = IncrementalBMA(xa, ya, max_n=max(128, n_init + int(budget) + 8))
    eps_trace: list[float] = []
    eig_trace: list[float] = []
    repeat_count = 0
    queries_used = 0
    stopped_early = False

    for _ in range(int(budget)):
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
        scores, max_eig, eps_hat = engine.eig_scores(cand_x, mode=mode, w_thresh=w_thresh)
        eps_trace.append(round(eps_hat, 6))
        eig_trace.append(round(max_eig, 6))
        if stop_eig > 0.0 and max_eig < float(stop_eig):
            stopped_early = True
            break

        best_i = int(np.argmax(scores))
        xq = cand_x[best_i]
        qt = tuple(xq.tolist())
        if qt in seen_rows:
            repeat_count += 1
        seen_rows.add(qt)
        yq = int(oracle_fn(xq))
        engine.observe(xq, yq)
        xa = np.vstack([xa, xq[None, :]])
        ya = np.concatenate([ya, [yq]])
        queries_used += 1

    return {
        "final_x": xa,
        "final_y": ya,
        "engine": engine,
        "n_init": n_init,
        "queries_used": queries_used,
        "repeat_count": repeat_count,
        "stopped_early": stopped_early,
        "eps_hat_trace": eps_trace,
        "max_eig_trace": eig_trace,
    }


def build_latent_features(x: np.ndarray) -> np.ndarray:
    """Build all `comb(d, 2) * 5` Boolean gate features (`a^b, a&b, a&~b, ~a&b, ~a&~b`)."""
    xi = np.asarray(x, dtype=np.intp)
    pairs = _pairs_for_width(xi.shape[1])
    a = xi[:, pairs[:, 0]]
    b = xi[:, pairs[:, 1]]
    return np.concatenate([a ^ b, a & b, a & (1 - b), (1 - a) & b, (1 - a) & (1 - b)], axis=1)


def select_diverse_features(
    x: np.ndarray, y: np.ndarray, *, k_lat: int = 12, k_raw: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Select pair-diverse top-`k_lat` latent gates (<=1 gate per unordered pair) + top-`k_raw` raw.

    Uses training rows `(x, y)` only. Returns `(top_latent_indices, top_raw_indices)`.
    """
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.float64)
    yc = yi - yi.mean()
    d = xi.shape[1]
    n_pairs = math.comb(d, 2)

    feats = build_latent_features(xi).astype(np.float64)
    fc = feats - feats.mean(axis=0, keepdims=True)
    f_den = np.sqrt((fc * fc).sum(axis=0) + 1e-12)
    f_scores = np.abs(fc.T @ yc) / f_den  # length 5 * n_pairs

    # Keep ONLY the single highest-scoring gate among the 5 types for each unordered pair
    gate_mat = f_scores.reshape(5, n_pairs)
    best_gate = np.argmax(gate_mat, axis=0)
    best_pair_score = gate_mat[best_gate, np.arange(n_pairs)]
    top_pairs = np.argsort(-best_pair_score, kind="stable")[:k_lat]
    top_lat = (best_gate[top_pairs] * n_pairs + top_pairs).astype(np.intp)

    xf = xi.astype(np.float64)
    xc = xf - xf.mean(axis=0, keepdims=True)
    r_den = np.sqrt((xc * xc).sum(axis=0) + 1e-12)
    r_scores = np.abs(xc.T @ yc) / r_den
    top_raw = np.argsort(-r_scores, kind="stable")[:k_raw].astype(np.intp)
    return top_lat, top_raw


def _fit_tier2_gated(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit cached Tier-2 (`gated`) depth-1 split state across all 16 gates under shared `eps`."""
    l15_3 = _default_layouts()["L15_3"]
    off, nc, _, cd, c2g, _ = l15_3
    n_obs = len(y)
    ll_tab, p1_tab, q1_tab = _ensure_tables_capacity(max(n_obs, 64))
    ll2_ge = np.full((16, len(EPS_GRID)), -1e18, dtype=np.float64)
    gates: dict[int, dict[str, Any]] = {}

    for g in range(16):
        m0 = x[:, g] == 0
        m1 = ~m0
        if int(m0.sum()) < 4 or int(m1.sum()) < 4:
            continue
        cols = [c for c in range(16) if c != g]
        r0 = _eval_tier_layout(x[m0][:, cols], y[m0], None, l15_3)
        r1 = _eval_tier_layout(x[m1][:, cols], y[m1], None, l15_3)
        ll2_ge[g] = r0["ll_per_eps"] + r1["ll_per_eps"] + LOG_EPS_PRIOR - math.log(16.0)
        # Precompute per-eps conditional cell prediction tables [E, ncell]
        w0_cond = np.exp(
            np.add.reduceat(ll_tab[:, r0["neg"], r0["pos"]], off, axis=1) - l15_3[2][None, :]
        )
        # Normalize safely per row using log-shift
        def _cond_tables(res: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            ll_c = np.add.reduceat(ll_tab[:, res["neg"], res["pos"]], off, axis=1) - l15_3[2][None, :]
            ll_c -= ll_c.max(axis=1, keepdims=True)
            ex_c = np.exp(ll_c)
            w_c = ex_c / np.maximum(ex_c.sum(axis=1, keepdims=True), 1e-300)
            p_c = w_c[:, c2g] * p1_tab[:, res["neg"], res["pos"]]
            q_c = w_c[:, c2g] * q1_tab[:, res["neg"], res["pos"]]
            return p_c, q_c

        del w0_cond
        p0_c, q0_c = _cond_tables(r0)
        p1_c, q1_c = _cond_tables(r1)
        gates[g] = {"cols": cols, "p0_c": p0_c, "q0_c": q0_c, "p1_c": p1_c, "q1_c": q1_c}

    if not gates:
        return {
            "valid": False,
            "log_marginal": -1e18,
            "eps_post": np.full(len(EPS_GRID), 1.0 / len(EPS_GRID)),
            "eps_hat": float(EPS_GRID.mean()),
            "gates": {},
            "w2": np.zeros((16, len(EPS_GRID))),
        }

    m2 = float(ll2_ge.max())
    exp2 = np.exp(ll2_ge - m2)
    z2 = float(exp2.sum())
    log_marg = m2 + math.log(max(z2, 1e-300))
    w2 = exp2 / max(z2, 1e-300)
    eps_post = w2.sum(axis=0)
    return {
        "valid": True,
        "log_marginal": log_marg,
        "eps_post": eps_post,
        "eps_hat": float(eps_post @ EPS_GRID),
        "w2": w2,
        "gates": gates,
        "off": off,
        "cd": cd,
        "nc": nc,
    }


def _eval_tier2_queries(state: dict[str, Any], q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qf = np.asarray(q, dtype=np.intp)
    if not state["valid"] or len(qf) == 0:
        half = np.full(len(qf), 0.5, dtype=np.float64)
        return half, half
    w2 = state["w2"]
    off = state["off"]
    cd = state["cd"]
    p_out = np.zeros(len(qf), dtype=np.float64)
    q_out = np.zeros(len(qf), dtype=np.float64)
    for g, gd in state["gates"].items():
        wg = w2[g]
        if float(wg.sum()) < 1e-7:
            continue
        qm0 = qf[:, g] == 0
        qm1 = ~qm0
        cols = gd["cols"]
        if qm0.any():
            aq0 = (qf[qm0][:, cols].astype(np.float32) @ cd).astype(np.intp) + off[None, :]
            p0_sum = (wg[:, None] * gd["p0_c"]).sum(axis=0)
            q0_sum = (wg[:, None] * gd["q0_c"]).sum(axis=0)
            p_out[qm0] += p0_sum[aq0].sum(axis=1)
            q_out[qm0] += q0_sum[aq0].sum(axis=1)
        if qm1.any():
            aq1 = (qf[qm1][:, cols].astype(np.float32) @ cd).astype(np.intp) + off[None, :]
            p1_sum = (wg[:, None] * gd["p1_c"]).sum(axis=0)
            q1_sum = (wg[:, None] * gd["q1_c"]).sum(axis=0)
            p_out[qm1] += p1_sum[aq1].sum(axis=1)
            q_out[qm1] += q1_sum[aq1].sum(axis=1)
    return p_out, q_out


def _fit_tier3_comp(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit cached Tier-3 (`comp`) pair-diverse compositional state on training rows `(x, y)`."""
    l16_3 = _default_layouts()["L16_3"]
    off, _, _, cd, c2g, _ = l16_3
    t3_adj = _tier3_adjustment(16, 12, 3)
    top_lat, top_raw = select_diverse_features(x, y, k_lat=12, k_raw=4)
    f_x = build_latent_features(x)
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
        "p_cell": p_cell,
        "q_cell": q_cell,
        "off": off,
        "cd": cd,
    }


def _eval_tier3_queries(state: dict[str, Any], q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qf = np.asarray(q, dtype=np.intp)
    if len(qf) == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    f_q = build_latent_features(qf)
    z_q = np.hstack([f_q[:, state["top_lat"]], qf[:, state["top_raw"]]]).astype(np.float32)
    aq = (z_q @ state["cd"]).astype(np.intp) + state["off"][None, :]
    return state["p_cell"][aq].sum(axis=1), state["q_cell"][aq].sum(axis=1)


def hierarchical_bma(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    tiers: Sequence[str] = TIER_ORDER,
    tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
    return_components: bool = False,
) -> dict[str, Any]:
    """Unified normalized 3-tier Hierarchical Compositional BMA."""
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
    extra_meta: dict[str, Any] = {}

    for t in active_tiers:
        if t == "flat":
            res1 = _eval_tier_layout(xi, yi, qi, _default_layouts()["L16_4"])
            tier_lls.append(res1["log_marginal"])
            tier_eps_post.append(res1["eps_post"])
            tier_eps_hat.append(res1["eps_hat"])
            if qi is not None:
                tier_p.append(res1["p"])
                tier_q.append(res1["q"])
            extra_meta["flat_eps_hat"] = res1["eps_hat"]
        elif t == "gated":
            st2 = _fit_tier2_gated(xi, yi)
            tier_lls.append(st2["log_marginal"])
            tier_eps_post.append(st2["eps_post"])
            tier_eps_hat.append(st2["eps_hat"])
            if qi is not None:
                p2, q2 = _eval_tier2_queries(st2, qi)
                tier_p.append(p2)
                tier_q.append(q2)
            extra_meta["gated_eps_hat"] = st2["eps_hat"]
        elif t == "comp":
            st3 = _fit_tier3_comp(xi, yi)
            tier_lls.append(st3["log_marginal"])
            tier_eps_post.append(st3["eps_post"])
            tier_eps_hat.append(st3["eps_hat"])
            if qi is not None:
                p3, q3 = _eval_tier3_queries(st3, qi)
                tier_p.append(p3)
                tier_q.append(q3)
            extra_meta["comp_eps_hat"] = st3["eps_hat"]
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
    }
    if return_components:
        out["q_noisy"] = q_comb
        out["tier_log_marginals"] = {t: float(tier_lls[i]) for i, t in enumerate(active_tiers)}
        out["tier_meta"] = extra_meta
    return out


def active_discover_hier(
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
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
) -> dict[str, Any]:
    """Echo-safe hierarchical noise-aware EIG active discovery.

    Maintains an `IncrementalBMA` instance for Tier 1 (`flat`) updated every step and refreshes
    cached Tier 2 (`gated`) and Tier 3 (`comp`) states every `refresh_every` steps and post-loop.
    """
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

    def _refresh_hi(cur_x: np.ndarray, cur_y: np.ndarray) -> None:
        nonlocal st2, st3
        if use_gated:
            st2 = _fit_tier2_gated(cur_x, cur_y)
        if use_comp:
            st3 = _fit_tier3_comp(cur_x, cur_y)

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
                _, q2 = _eval_tier2_queries(st2, cand_x)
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

    _refresh_hi(xa, ya)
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
    "DEFAULT_TIER_PRIOR",
    "TIER_ORDER",
    "IncrementalBMA",
    "active_discover_fast",
    "active_discover_hier",
    "build_latent_features",
    "hierarchical_bma",
    "select_diverse_features",
]
