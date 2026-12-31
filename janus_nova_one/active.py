"""Decoupled Cost-Normalized EIG (DIA-81) & Causal I-EIG (DIA-84) experiment proposal."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _binary_entropy(p: float) -> float:
    pc = max(1e-7, min(1.0 - 1e-7, float(p)))
    return -(pc * math.log2(pc) + (1.0 - pc) * math.log2(1.0 - pc))


def propose_cost_norm_eig(
    candidates: np.ndarray,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    *,
    costs: np.ndarray | None = None,
    seed: int = 9102,
) -> dict[str, Any]:
    """Rank candidate queries by decoupled uncertainty / cost-normalized information gain.

    Uses an ensemble of regularized bootstrap linear-XOR predictors so exploration
    never starves under DIA-79's strict reporting calibration (DIA-81 decoupling lesson!).
    """
    xc = np.asarray(candidates, dtype=np.float64)
    xo = np.asarray(x_obs, dtype=np.float64)
    yo = np.asarray(y_obs, dtype=np.float64).reshape(-1)
    if xc.ndim == 1:
        xc = xc[None, :]
    m, d = xc.shape
    c_arr = np.ones(m, dtype=np.float64) if costs is None else np.maximum(np.asarray(costs, dtype=np.float64), 1e-4)

    if len(xo) < 4:
        # Cold start: pick highest variance / lowest cost candidate
        scores = np.linalg.norm(xc, axis=1) / c_arr
        best = int(np.argmax(scores))
        return {"best_index": best, "scores": [round(float(v), 5) for v in scores], "method": "cold_start_cost_norm"}

    rng = np.random.default_rng(int(seed))
    mean = xo.mean(axis=0)
    std = np.maximum(xo.std(axis=0), 1e-4)
    xt = (xo - mean) / std
    xq = (xc - mean) / std
    is_bin_y = bool(np.all(np.isin(np.unique(yo), [0.0, 1.0])))

    # 12 bootstrap ridge committee members capture genuine epistemic disagreement!
    n_members = 12
    preds = np.zeros((n_members, m), dtype=np.float64)
    eye = np.eye(d + 1, dtype=np.float64)
    for k in range(n_members):
        idx = rng.integers(0, len(xt), size=len(xt))
        xb = np.hstack([np.ones((len(idx), 1)), xt[idx]])
        yb = yo[idx]
        lam = 0.5 + 0.15 * k
        w = np.linalg.solve(xb.T @ xb + lam * eye, xb.T @ yb)
        pq = np.hstack([np.ones((m, 1)), xq]) @ w
        if is_bin_y:
            pq = np.clip(pq, 0.01, 0.99)
        preds[k] = pq

    if is_bin_y:
        # Jensen-Shannon / BALD approximation: H(mean p) - mean H(p_k) + disagreement bonus
        p_mean = preds.mean(axis=0)
        eig = np.array([
            _binary_entropy(float(p_mean[i])) - float(np.mean([_binary_entropy(float(preds[k, i])) for k in range(n_members)]))
            + 0.25 * float(np.std(preds[:, i]))
            for i in range(m)
        ])
    else:
        # Continuous predictive variance ~= expected Gaussian information gain
        eig = 0.5 * np.log1p(np.var(preds, axis=0))

    # Also add distance novelty bonus so echo/repeated points never trap acquisition!
    min_dist = np.min(np.linalg.norm(xq[:, None, :] - xt[None, :, :], axis=2), axis=1)
    eig = eig + 0.05 * np.tanh(min_dist)
    scores = eig / c_arr
    best = int(np.argmax(scores))
    return {
        "best_index": best,
        "best_score": round(float(scores[best]), 6),
        "scores": [round(float(v), 5) for v in scores],
        "eig_raw": [round(float(v), 5) for v in eig],
        "method": "cost_norm_bald_eig_echo_safe",
    }
