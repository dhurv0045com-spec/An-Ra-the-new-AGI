"""DIA-81: Active Falsification, Rival-Committee Counterexamples & Surprise Switch Detection.

Leaves all prior modules untouched. Implements 7 matched experimental policies:
  1. random_policy        - Uniform distinct unseen queries within cost budget.
  2. standard_eig         - Noise-aware EIG (allow_repeat=False, cost-blind, no switch detector).
  3. max_disagreement_qbc - Posterior disagreement (Jensen-Shannon mutual info) of top-M rivals.
  4. expected_elim_policy - Expected reduction in active rival count (P(h) > 0.02).
  5. cost_norm_eig        - Cost-normalized noise-aware EIG (EIG(x) / cost(x)).
  6. active_falsifier     - Decoupled cost-normalized (EIG + lambda_f * Disagreement) / cost
                            with CUSUM surprise-triggered switch reset & calibrated width_prior reporting.
  7. learned_policy       - Linear query-value policy trained on D=16 worlds over
                            (eig, disagreement, inv_cost, novel_bit_frac, w_null_internal).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from .bma import _bin_entropy
from .calibrated_wide import width_adjusted_meta_bma
from .continual_hbma import calibrated_meta_bma
from .hbma import IncrementalBMA
from .neuro_bma import WIDE_FAMILIES, NovaScoutV2, build_wide_world, select_top_k

POLICIES = (
    "random_policy",
    "standard_eig",
    "max_disagreement_qbc",
    "expected_elim_policy",
    "cost_norm_eig",
    "active_falsifier",
    "learned_policy",
)


def _top_m_rival_predictions(
    eng: IncrementalBMA, cand_x: np.ndarray, m_rivals: int = 16
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(w_top, q_top, active_mask)` for the top-M posterior `(eps, group)` hypotheses.

    `w_top`: `[M]`, normalized weights. `q_top`: `[M, C]` noisy predictive P(y=1|x, h).
    """
    post = eng.posterior()
    w_eg = post["w_eg"]  # [E, G]
    flat_w = w_eg.ravel()
    m = min(int(m_rivals), len(flat_w))
    top_idx = np.argpartition(-flat_w, m - 1)[:m]
    top_idx = top_idx[np.argsort(-flat_w[top_idx])]
    w_raw = flat_w[top_idx]
    w_sum = float(w_raw.sum())
    w_top = w_raw / max(w_sum, 1e-12)

    n_g = w_eg.shape[1]
    cf = np.asarray(cand_x, dtype=np.float32)
    q_top = np.empty((m, len(cf)), dtype=np.float64)
    for ri, fi in enumerate(top_idx.tolist()):
        ei = fi // n_g
        gi = fi % n_g
        addr_g = (cf @ eng._codes_f32[:, gi : gi + 1]).astype(np.intp)[:, 0] + int(eng._offset[gi])
        q_top[ri] = eng._q1_vals[ei, addr_g]
    active_mask = w_raw > 0.02
    return w_top, q_top, active_mask


def _committee_disagreement(w_top: np.ndarray, q_top: np.ndarray) -> np.ndarray:
    """Jensen-Shannon mutual information across the top-M rival committee `[C]`."""
    q_bar = np.clip(w_top @ q_top, 1e-9, 1.0 - 1e-9)
    h_bar = _bin_entropy(q_bar)
    h_ind = w_top @ _bin_entropy(np.clip(q_top, 1e-9, 1.0 - 1e-9))
    return np.maximum(0.0, h_bar - h_ind)


def _expected_elim(w_top: np.ndarray, q_top: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Expected reduction in active rival count (posterior drops below 0.02) for each candidate."""
    if not active_mask.any():
        return np.zeros(q_top.shape[1], dtype=np.float64)
    w_a = w_top[active_mask]
    q_a = np.clip(q_top[active_mask], 1e-6, 1.0 - 1e-6)
    p1 = np.clip(w_top @ q_top, 1e-6, 1.0 - 1e-6)  # [C]
    p0 = 1.0 - p1
    # Posterior after observing y=1: w1_h = w_h * q_h / p1
    w1_post = (w_a[:, None] * q_a) / p1[None, :]
    w0_post = (w_a[:, None] * (1.0 - q_a)) / p0[None, :]
    rem1 = (w1_post > 0.02).sum(axis=0).astype(np.float64)
    rem0 = (w0_post > 0.02).sum(axis=0).astype(np.float64)
    cur = float((w_a > 0.02).sum())
    return np.maximum(0.0, cur - (p1 * rem1 + p0 * rem0))


def _query_cost(rows: np.ndarray, cost_fn: Callable[[np.ndarray], float] | None) -> np.ndarray:
    if cost_fn is None:
        return np.ones(len(rows), dtype=np.float64)
    return np.array([max(0.1, float(cost_fn(r))) for r in rows], dtype=np.float64)


def run_policy_episode(
    policy: str,
    x_init: np.ndarray,
    y_init: np.ndarray,
    oracle_fn: Callable[[np.ndarray], int],
    *,
    budget_cost: float = 48.0,
    max_queries: int = 64,
    batch_size: int = 1,
    cost_fn: Callable[[np.ndarray], float] | None = None,
    cand_pool_size: int = 96,
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
    learned_weights: np.ndarray | None = None,
    switch_cusum_thresh: float = 4.2,
    switch_drift: float = 0.08,
    switch_min_obs: int = 4,
    decoy_probe_fn: Callable[[IncrementalBMA], float] | None = None,
    allow_repeat_echo_trap: bool = False,
) -> dict[str, Any]:
    """Execute one active discovery episode under any of the 7 matched experimental policies."""
    xa = np.asarray(x_init, dtype=np.intp).copy()
    ya = np.asarray(y_init, dtype=np.intp).copy()
    d = xa.shape[1]
    rng = np.random.default_rng(int(seed))

    excluded: set[bytes] = set()
    if exclude_rows is not None and len(exclude_rows) > 0:
        for row in np.asarray(exclude_rows, dtype=np.intp):
            excluded.add(row.astype(np.int8).tobytes())
    seen: set[bytes] = {row.astype(np.int8).tobytes() for row in xa}

    eng = IncrementalBMA(xa, ya, max_n=max(128, len(ya) + int(max_queries) + 8))
    cur_x = xa.copy()
    cur_y = ya.copy()

    spent = 0.0
    queries_used = 0
    repeats = 0
    cusum = 0.0
    obs_since_reset = 0
    switch_detected = False
    switch_detect_step = -1
    falsified_step = -1
    n_resets = 0

    while spent < float(budget_cost) - 1e-9 and queries_used < int(max_queries):
        rem_q = int(max_queries) - queries_used
        bsz = min(int(batch_size), rem_q)

        # Build candidate pool of distinct unseen rows
        cands: list[np.ndarray] = []
        tries = 0
        max_tries = int(cand_pool_size) * 20 + 200
        while len(cands) < int(cand_pool_size) and tries < max_tries:
            tries += 1
            cand = rng.integers(0, 2, size=d, dtype=np.intp)
            key = cand.astype(np.int8).tobytes()
            if key in excluded:
                continue
            if (not allow_repeat_echo_trap) and (key in seen):
                continue
            if (key in seen) and policy != "random_policy":
                continue
            cands.append(cand)
        if not cands:
            break
        cand_x = np.asarray(cands, dtype=np.intp)
        costs = _query_cost(cand_x, cost_fn)
        # Filter to affordable candidates when unequal costs exist
        afford = costs <= (float(budget_cost) - spent + 1e-9)
        if not afford.any():
            break
        cand_x = cand_x[afford]
        costs = costs[afford]

        # Score candidates according to policy
        if policy == "random_policy":
            scores = rng.random(len(cand_x))
        elif policy == "standard_eig":
            qf, nf = eng.noisy_probs(cand_x, w_thresh=1e-6)
            scores = np.maximum(0.0, _bin_entropy(qf) - nf)
        elif policy == "cost_norm_eig":
            qf, nf = eng.noisy_probs(cand_x, w_thresh=1e-6)
            eig = np.maximum(0.0, _bin_entropy(qf) - nf)
            scores = eig / costs
        elif policy == "max_disagreement_qbc":
            w_t, q_t, _ = _top_m_rival_predictions(eng, cand_x, m_rivals=16)
            scores = _committee_disagreement(w_t, q_t)
        elif policy == "expected_elim_policy":
            w_t, q_t, am = _top_m_rival_predictions(eng, cand_x, m_rivals=16)
            scores = _expected_elim(w_t, q_t, am)
        elif policy == "active_falsifier":
            qf, nf = eng.noisy_probs(cand_x, w_thresh=1e-6)
            eig = np.maximum(0.0, _bin_entropy(qf) - nf)
            w_t, q_t, _ = _top_m_rival_predictions(eng, cand_x, m_rivals=16)
            dis = _committee_disagreement(w_t, q_t)
            scores = (eig + 0.35 * dis) / costs
        elif policy == "learned_policy":
            qf, nf = eng.noisy_probs(cand_x, w_thresh=1e-6)
            eig = np.maximum(0.0, _bin_entropy(qf) - nf)
            w_t, q_t, _ = _top_m_rival_predictions(eng, cand_x, m_rivals=16)
            dis = _committee_disagreement(w_t, q_t)
            # Novelty: fraction of bits differing from nearest recent observed row
            ref = cur_x[-min(16, len(cur_x)) :]
            dists = np.abs(cand_x[:, None, :] - ref[None, :, :]).mean(axis=2)
            nov = dists.min(axis=1)
            inv_c = 1.0 / costs
            # 5-dim feature matrix [C, 5]
            fmat = np.column_stack([eig, dis, inv_c, nov, np.full(len(cand_x), float(1.0 / (1.0 + math.exp(-eng.posterior()["log_marginal"] * 0.01))))])
            w_pol = (
                np.asarray(learned_weights, dtype=np.float64)
                if learned_weights is not None
                else np.array([1.2, 0.5, 0.8, 0.2, 0.0], dtype=np.float64)
            )
            scores = fmat @ w_pol
        else:
            raise ValueError(f"Unknown policy: {policy!r}")

        # Pick batch of `bsz` diverse high-scoring queries (for delayed feedback, greedily penalize similarity!)
        chosen_idx: list[int] = []
        avail = np.ones(len(cand_x), dtype=bool)
        batch_cost = 0.0
        for bi in range(bsz):
            if not avail.any():
                break
            sc_cur = np.where(avail, scores, -1e18).copy()
            if bi > 0 and chosen_idx:
                prev_rows = cand_x[chosen_idx]
                ham = np.abs(cand_x[:, None, :] - prev_rows[None, :, :]).mean(axis=2).min(axis=1)
                sc_cur = sc_cur + 0.08 * ham
            best = int(np.argmax(sc_cur))
            if batch_cost + float(costs[best]) > float(budget_cost) - spent + 1e-9:
                avail[best] = False
                continue
            chosen_idx.append(best)
            avail[best] = False
            batch_cost += float(costs[best])

        if not chosen_idx:
            break

        # Score pre-reply predictions for surprise-triggered switch detection (BEFORE seeing replies!)
        q_pred_batch, _ = eng.noisy_probs(cand_x[chosen_idx], w_thresh=1e-6)
        q_pred_batch = np.clip(q_pred_batch, 0.05, 0.95)

        # Acquire replies (delayed batch: ALL chosen queries sent before ANY model update!)
        new_rows: list[np.ndarray] = []
        new_ys: list[int] = []
        for ii, idx_c in enumerate(chosen_idx):
            xq = cand_x[idx_c]
            key = xq.astype(np.int8).tobytes()
            if key in seen:
                repeats += 1
            seen.add(key)
            yq = int(oracle_fn(xq))
            new_rows.append(xq)
            new_ys.append(yq)
            spent += float(costs[idx_c])
            queries_used += 1

            # Surprise CUSUM only enabled on `active_falsifier`
            if policy == "active_falsifier":
                p_obs = float(q_pred_batch[ii]) if yq == 1 else (1.0 - float(q_pred_batch[ii]))
                # Log-likelihood ratio vs fair coin (positive when model is surprised!)
                llr = math.log(0.5 / max(p_obs, 0.05)) - float(switch_drift)
                cusum = max(0.0, cusum + llr)
                obs_since_reset += 1
                if obs_since_reset >= int(switch_min_obs) and cusum >= float(switch_cusum_thresh):
                    # Confirmed mechanism switch! Reset working engine to recent 6 post-switch obs
                    switch_detected = True
                    if switch_detect_step < 0:
                        switch_detect_step = queries_used
                    n_resets += 1
                    keep_x = np.asarray(new_rows[-min(6, len(new_rows)) :], dtype=np.intp)
                    keep_y = np.asarray(new_ys[-min(6, len(new_ys)) :], dtype=np.intp)
                    cur_x = keep_x.copy()
                    cur_y = keep_y.copy()
                    eng = IncrementalBMA(cur_x, cur_y, max_n=max(128, int(max_queries) + 16))
                    cusum = 0.0
                    obs_since_reset = 0
                    # Re-zero batch-append since we already included recent obs
                    new_rows = []
                    new_ys = []

        if new_rows:
            rx = np.asarray(new_rows, dtype=np.intp)
            ry = np.asarray(new_ys, dtype=np.intp)
            for row_i, y_i in zip(rx, ry, strict=True):
                eng.observe(row_i, int(y_i))
            cur_x = np.vstack([cur_x, rx])
            cur_y = np.concatenate([cur_y, ry])

        if decoy_probe_fn is not None and falsified_step < 0:
            p_dec = float(decoy_probe_fn(eng))
            if p_dec < 0.05:
                falsified_step = queries_used

    return {
        "final_x": cur_x,
        "final_y": cur_y,
        "queries_used": queries_used,
        "spent_cost": round(spent, 3),
        "repeats": repeats,
        "switch_detected": switch_detected,
        "switch_detect_step": switch_detect_step,
        "n_resets": n_resets,
        "falsified_step": falsified_step if falsified_step >= 0 else int(max_queries),
        "falsified": bool(falsified_step >= 0),
    }


def eval_d16_result(ep: dict[str, Any], q_te: np.ndarray, t_te: np.ndarray) -> dict[str, Any]:
    res = calibrated_meta_bma(ep["final_x"], ep["final_y"], q_te, use_retrieval=False)
    pv = res["p"]
    preds = (pv >= 0.5).astype(np.intp)
    correct = int((preds == t_te).sum())
    sq = float(((pv - t_te) ** 2).sum())
    return {
        "n_q": len(t_te),
        "correct": correct,
        "exact": int(correct == len(t_te)),
        "squared": round(sq, 6),
        "w_null": round(float(res["w_null"]), 5),
        "queries_used": int(ep["queries_used"]),
        "spent_cost": float(ep["spent_cost"]),
        "repeats": int(ep["repeats"]),
        "switch_detected": bool(ep["switch_detected"]),
        "n_resets": int(ep["n_resets"]),
        "falsified": bool(ep["falsified"]),
        "falsified_step": int(ep["falsified_step"]),
    }


def build_ambiguous_rival_world(
    sid: int, *, flip_rate: float = 0.05, n_init: int = 24, n_test: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Callable[[np.ndarray], int], tuple[int, ...], tuple[int, ...]]:
    """Construct confounded `N_init=24` world where `g_decoy` agrees 100% with `g_true`.

    `g_true(x) = x_a ^ x_b`, `g_decoy(x) = x_a ^ x_b ^ (x_c0 & x_c1)`.
    All `N_init` rows enforce `not (x_c0 == 1 and x_c1 == 1)`, so ONLY querying `(c0=1, c1=1)`
    falsifies `g_decoy`!
    """
    rng = np.random.default_rng(int(sid))
    a, b, c0, c1 = (int(v) for v in sorted(rng.choice(16, size=4, replace=False).tolist()))
    true_grp = (a, b)
    decoy_grp = tuple(sorted((a, b, c0, c1)))

    def _clean(r: np.ndarray) -> int:
        return int(r[a]) ^ int(r[b])

    # Draw N_init unique rows with (x[c0] & x[c1]) == 0
    seen: set[bytes] = set()
    x_init_list: list[np.ndarray] = []
    while len(x_init_list) < n_init:
        row = rng.integers(0, 2, size=16, dtype=np.intp)
        if row[c0] == 1 and row[c1] == 1:
            continue
        k = row.tobytes()
        if k in seen:
            continue
        seen.add(k)
        x_init_list.append(row)
    x_init = np.asarray(x_init_list, dtype=np.intp)
    y_init = np.array([_clean(r) for r in x_init], dtype=np.intp)
    y_init ^= (rng.random(n_init) < float(flip_rate)).astype(np.intp)

    # Disjoint test rows including balanced (c0=1, c1=1) region where decoy fails!
    q_list: list[np.ndarray] = []
    while len(q_list) < n_test:
        row = rng.integers(0, 2, size=16, dtype=np.intp)
        if len(q_list) < n_test // 2:
            row[c0] = 1
            row[c1] = 1
        k = row.tobytes()
        if k in seen:
            continue
        seen.add(k)
        q_list.append(row)
    q_te = np.asarray(q_list, dtype=np.intp)
    t_te = np.array([_clean(r) for r in q_te], dtype=np.intp)
    return x_init, y_init, q_te, t_te, _clean, true_grp, decoy_grp


def group_posterior_weight(eng: IncrementalBMA, target_group: tuple[int, ...]) -> float:
    """Return exact marginal posterior weight assigned to `target_group` in `IncrementalBMA`."""
    target = tuple(int(v) for v in sorted(target_group))
    wg = eng.posterior()["w_g"]
    pos = 0
    for g in eng.groups:
        if len(g) > 0 and len(g[0]) == len(target):
            matches = np.where((g == np.asarray(target, dtype=np.intp)).all(axis=1))[0]
            if len(matches) > 0:
                return float(wg[pos + int(matches[0])])
            return 0.0
        pos += len(g)
    return 0.0


def decoupled_wide_active_discover(
    scout: NovaScoutV2,
    x_init: np.ndarray,
    y_init: np.ndarray,
    oracle_fn: Callable[[np.ndarray], int],
    q: np.ndarray | None,
    *,
    budget: int = 48,
    rescout_every: int = 24,
    k: int = 16,
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Decoupled `D=64` active falsifier: aggressive unpenalized EIG+Disagreement exploration,
    reporting calibrated `width_adjusted_meta_bma` (`ambient_d = D`) ONLY at output!
    """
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
    while remaining > 0:
        bsz = min(int(rescout_every), remaining)
        sc, _ = scout.predict_scores(cur_x, cur_y, device=device)
        cols = select_top_k(sc, k=k)
        non_cols = [j for j in range(d) if j not in set(cols)]
        col_arr = np.asarray(cols, dtype=np.intp)
        non_arr = np.asarray(non_cols, dtype=np.intp)
        new_full: list[np.ndarray] = []
        new_ys: list[int] = []

        def _lifted(
            sub_row: np.ndarray,
            _ca: np.ndarray = col_arr,
            _na: np.ndarray = non_arr,
            _rf: list[np.ndarray] = new_full,
            _ry: list[int] = new_ys,
        ) -> int:
            for _ in range(200):
                full = np.empty(d, dtype=np.intp)
                full[_ca] = sub_row
                if len(_na) > 0:
                    full[_na] = rng.integers(0, 2, size=len(_na), dtype=np.intp)
                key = full.astype(np.int8).tobytes()
                if key not in seen:
                    seen.add(key)
                    yv = int(oracle_fn(full))
                    _rf.append(full)
                    _ry.append(yv)
                    return yv
            full = np.empty(d, dtype=np.intp)
            full[_ca] = sub_row
            if len(_na) > 0:
                full[_na] = rng.integers(0, 2, size=len(_na), dtype=np.intp)
            yv = int(oracle_fn(full))
            _rf.append(full)
            _ry.append(yv)
            return yv

        # Aggressive internal exploration (NO width_prior gating!)
        run_policy_episode(
            "active_falsifier",
            cur_x[:, cols],
            cur_y,
            _lifted,
            budget_cost=float(bsz),
            max_queries=bsz,
            seed=int(seed) + round_idx * 17,
            switch_cusum_thresh=999.0,  # disable switch reset on static D=64 benchmark
        )
        round_idx += 1
        if new_full:
            cur_x = np.vstack([cur_x, np.asarray(new_full, dtype=np.intp)])
            cur_y = np.concatenate([cur_y, np.asarray(new_ys, dtype=np.intp)])
        if not new_ys:
            break
        remaining -= len(new_ys)

    # Report strictly with exact ambient-width calibrated `width_adjusted_meta_bma`!
    sc_f, _ = scout.predict_scores(cur_x, cur_y, device=device)
    final_cols = select_top_k(sc_f, k=k)
    q_sub = None if q is None else np.asarray(q, dtype=np.intp)[:, final_cols]
    pred = width_adjusted_meta_bma(cur_x[:, final_cols], cur_y, q_sub, ambient_d=d, use_retrieval=False)
    pred["cols"] = final_cols
    pred["final_x"] = cur_x
    pred["final_y"] = cur_y
    return pred


def build_d16_world(
    sid: int, kind: str, flip_rate: float = 0.15, n_init: int = 24, n_test: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Callable[[np.ndarray], int], tuple[int, ...]]:
    return build_wide_world(sid, kind, 16, flip_rate, n_init, n_test)


__all__ = [
    "POLICIES",
    "WIDE_FAMILIES",
    "build_ambiguous_rival_world",
    "build_d16_world",
    "decoupled_wide_active_discover",
    "eval_d16_result",
    "group_posterior_weight",
    "run_policy_episode",
]
