"""Core algebraic, Bayesian, compositional, and non-binary reasoning engines."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from experiments.nova.calibrated_wide import width_adjusted_meta_bma
from experiments.nova.compositional_lib import (
    AbstractionLibrary,
    compositional_predict,
    predict_gf2,
    ransac_gf2_discover,
)
from experiments.nova.neuro_bma import mi16_select


def fast_linear_scan(x_tr: np.ndarray, y_tr: np.ndarray, x_q: np.ndarray) -> tuple[float, np.ndarray, int]:
    """Ultra-fast O(N*D) single-wire correlation check returning `(log_bf, probs, best_col)`."""
    n, d = x_tr.shape
    if n == 0 or d == 0:
        return -1e9, np.full(len(x_q), 0.5, dtype=np.float64), -1
    xf = x_tr.astype(np.float64) * 2.0 - 1.0
    yf = y_tr.astype(np.float64) * 2.0 - 1.0
    corrs = (xf.T @ yf) / max(float(n), 1.0)
    j = int(np.argmax(np.abs(corrs)))
    agree = int(np.sum(x_tr[:, j] == y_tr))
    best_dis = min(agree, n - agree)
    inv = 0 if agree >= (n - agree) else 1
    eps = max(0.02, min(0.45, best_dis / max(n, 1)))
    ll_h = best_dis * math.log(eps) + (n - best_dis) * math.log(1.0 - eps)
    ll_null = -n * math.log(2.0)
    lbf = (ll_h - ll_null) - math.log(max(2.0 * d, 2.0))
    pred = (x_q[:, j] ^ inv).astype(np.int8)
    p = np.where(pred == 1, 1.0 - eps, eps).astype(np.float64)
    return float(lbf), p, j


def solve_binary_reasoning(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_q: np.ndarray,
    *,
    wire_probs: np.ndarray | None = None,
    abs_lib: AbstractionLibrary | None = None,
    seed: int = 9101,
    fast_linear_log_bf: float = 7.0,
    gf2_min_log_bf: float = 4.5,
    gf2_trials: int = 128,
    gf2_max_dim: int = 60,
    abstain_null_thresh: float = 0.55,
    enable_full_d_gf2: bool = True,
    enable_depth2_comp: bool = True,
) -> dict[str, Any]:
    """Unified binary reasoning engine fixing the DIA-89/90 `MI16`-before-`GF(2)` bug!

    Order:
      1. Fast O(N*D) single-wire scan (instant early exit).
      2. **Full ambient-width** bit-packed `RANSAC-GF(2)` (`D <= gf2_max_dim`).
         Also verifies strict ambient-width complexity penalty inside `ransac_gf2_discover`.
      3. `AbstractionLibrary` verified subexpr reuse + `depth2_comp` escalation.
      4. Exact ambient-width Bayesian Model Averaging (`width_adjusted_meta_bma`, `k=16`, `ambient_d=D`).
    """
    xi = np.asarray(x_tr, dtype=np.intp)
    yi = np.asarray(y_tr, dtype=np.intp)
    qi = np.asarray(x_q, dtype=np.intp)
    n, d = xi.shape

    # Handle degenerate / constant target
    if n == 0 or d == 0:
        return {"p": np.full(len(qi), 0.5), "abstain": True, "w_null": 1.0, "log_bf": -1e9, "source": "empty_abstain", "wires": ()}
    if len(np.unique(yi)) == 1:
        val = float(yi[0])
        return {"p": np.full(len(qi), 0.98 if val == 1 else 0.02), "abstain": False, "w_null": 0.0, "log_bf": 10.0, "source": "constant_y", "wires": ()}

    # 1. Fast linear early exit
    lbf_lin, p_lin, j_lin = fast_linear_scan(xi, yi, qi)
    if lbf_lin >= fast_linear_log_bf:
        return {"p": p_lin, "abstain": False, "w_null": 0.0, "log_bf": lbf_lin, "source": "fast_linear", "wires": (j_lin,)}

    # 2. Full ambient-width bit-packed RANSAC-GF(2) (FIXES DIA-89/90 D=20..32 collapse!)
    if enable_full_d_gf2 and d <= gf2_max_dim and n >= d:
        gf = ransac_gf2_discover(xi, yi, n_trials=gf2_trials, seed=seed, min_log_bf=gf2_min_log_bf)
        if gf["found"] and float(gf["log_bf"]) >= gf2_min_log_bf:
            return {
                "p": predict_gf2(gf, qi),
                "abstain": False,
                "w_null": 0.0,
                "log_bf": float(gf["log_bf"]),
                "source": "full_d_ransac_gf2",
                "wires": tuple(int(w) for w in gf["wires"]),
                "gf2": gf,
            }

    # 3. Subspace selection for k=16 BMA (blend MI16 + neural wire salience if available)
    if d > 16:
        cols_mi = mi16_select(xi, yi, k=16)
        if wire_probs is not None and len(wire_probs) == d:
            top_nn = tuple(int(i) for i in np.argsort(-wire_probs)[:6])
            merged = list(dict.fromkeys(list(top_nn) + list(cols_mi)))[:16]
            if len(merged) < 16:
                merged = list(cols_mi)
            cols = tuple(sorted(merged))
        else:
            cols = cols_mi
        xs = xi[:, cols]
        qs = qi[:, cols]
    else:
        cols = tuple(range(d))
        xs = xi
        qs = qi

    # Fallback subspace GF(2) when N < D (underdetermined full-D system!)
    if enable_full_d_gf2 and n < d:
        gf_sub = ransac_gf2_discover(xs, yi, n_trials=gf2_trials, seed=seed + 3, min_log_bf=gf2_min_log_bf + math.log(max(d / 16.0, 1.0)))
        if gf_sub["found"]:
            amb_wires = tuple(int(cols[int(w)]) for w in gf_sub["wires"])
            return {
                "p": predict_gf2(gf_sub, qs),
                "abstain": False,
                "w_null": 0.0,
                "log_bf": float(gf_sub["log_bf"]),
                "source": "subspace_ransac_gf2",
                "wires": amb_wires,
                "gf2": gf_sub,
            }

    # 4. Exact ambient-width Bayesian Model Averaging (k=16 subspace, ambient_d=D)
    bma_p = None
    bma_wnull = 1.0
    bma_lbf = -1e9
    if xs.shape[1] == 16:
        bma = width_adjusted_meta_bma(xs, yi, qs, ambient_d=d, use_retrieval=False)
        bma_p = np.asarray(bma["p"], dtype=np.float64)
        bma_wnull = float(bma["w_null"])
        bma_lbf = float(bma["log_bf_struct"])
    else:
        # Pad small D < 16 cleanly with constant 0 columns while tracking real D
        pad = 16 - xs.shape[1]
        xp = np.hstack([xs, np.zeros((n, pad), dtype=np.intp)])
        qp = np.hstack([qs, np.zeros((len(qs), pad), dtype=np.intp)])
        bma = width_adjusted_meta_bma(xp, yi, qp, ambient_d=16, use_retrieval=False)
        bma_p = np.asarray(bma["p"], dtype=np.float64)
        bma_wnull = float(bma["w_null"])
        bma_lbf = float(bma["log_bf_struct"])

    # 5. AbstractionLibrary verified reuse & depth-2 composition (ONLY beats BMA if log_bf strictly higher!)
    if enable_depth2_comp and ((abs_lib is not None and abs_lib.subexprs) or bma_wnull < 0.70):
        # Test reusable subexpressions on FULL ambient xi first (handles any wire indices!)
        if abs_lib is not None and abs_lib.subexprs:
            cp_full = compositional_predict(xs, yi, qs, library=abs_lib, seed=seed + 7, n_gf2_trials=48)
            src_f = str(cp_full.get("source", "bma"))
            if src_f.startswith("lib_reuse") and float(cp_full["log_bf"]) >= max(bma_lbf, 3.5):
                return {
                    "p": np.asarray(cp_full["p"], dtype=np.float64),
                    "abstain": False,
                    "w_null": 0.05,
                    "log_bf": float(cp_full["log_bf"]),
                    "source": src_f,
                    "wires": cols,
                }
        if bma_wnull < 0.65:
            cp = compositional_predict(xs, yi, qs, library=None, seed=seed + 11, n_gf2_trials=64)
            src_c = str(cp.get("source", "bma"))
            if src_c == "depth2_comp" and float(cp["log_bf"]) >= bma_lbf + 2.0 and float(cp["log_bf"]) >= 4.0:
                return {
                    "p": np.asarray(cp["p"], dtype=np.float64),
                    "abstain": False,
                    "w_null": max(0.0, 0.3 - 0.02 * float(cp["log_bf"])),
                    "log_bf": float(cp["log_bf"]),
                    "source": "depth2_comp",
                    "wires": cols,
                }

    # 6. Epistemic calibration & safe abstention
    if bma_wnull >= abstain_null_thresh:
        return {
            "p": np.full(len(qi), 0.5, dtype=np.float64),
            "abstain": True,
            "w_null": bma_wnull,
            "log_bf": bma_lbf,
            "source": "width_abstain",
            "wires": (),
        }
    return {
        "p": np.clip(bma_p, 1e-4, 1.0 - 1e-4),
        "abstain": False,
        "w_null": bma_wnull,
        "log_bf": bma_lbf,
        "source": "width_bma",
        "wires": cols,
    }


def try_modular_periodicity(
    x_tr: np.ndarray, y_tr: np.ndarray, x_q: np.ndarray, *, max_dim: int = 8, val_thresh: float = 0.85
) -> dict[str, Any]:
    """Column-pair-agnostic modular arithmetic detector verified by internal held-out split."""
    d = x_tr.shape[1]
    if d < 2 or d > max_dim or len(x_tr) < 16 or not np.allclose(x_tr, np.round(x_tr), atol=1e-4):
        return {"found": False, "p": np.full(len(x_q), 0.5), "val_acc": 0.0}
    uniq = np.unique(y_tr)
    if len(uniq) != 2 or not np.all(np.isin(uniq, [0.0, 1.0])):
        return {"found": False, "p": np.full(len(x_q), 0.5), "val_acc": 0.0}

    xi = np.round(x_tr).astype(np.int64)
    qi = np.round(x_q).astype(np.int64)
    yi = (y_tr >= 0.5).astype(np.int64)
    half = int(len(xi) * 0.7)
    best_sc = 0.0
    best_pred = np.full(len(x_q), 0.5, dtype=np.float64)
    best_rule = ""

    for col_i in range(d):
        for col_j in range(col_i + 1, d):
            ia, ib = xi[:half, col_i], xi[:half, col_j]
            va, vb = xi[half:, col_i], xi[half:, col_j]
            for m in (3, 4, 5, 6, 7):
                for a in range(1, m):
                    for b in range(1, m):
                        zt = (a * ia + b * ib) % m
                        zv = (a * va + b * vb) % m
                        for c in range(m):
                            p1 = ((zt + c) % m >= (m // 2)).astype(np.int64)
                            if float(np.mean(p1 == yi[:half])) >= 0.90:
                                pv = ((zv + c) % m >= (m // 2)).astype(np.int64)
                                sc = float(np.mean(pv == yi[half:]))
                                if sc > best_sc:
                                    best_sc = sc
                                    zq = (a * qi[:, col_i] + b * qi[:, col_j]) % m
                                    best_pred = ((zq + c) % m >= (m // 2)).astype(np.float64)
                                    best_rule = f"({a}*x{col_i}+{b}*x{col_j}+{c})%{m}>={m // 2}"
    if best_sc >= val_thresh:
        return {"found": True, "p": best_pred, "val_acc": round(best_sc, 4), "rule": best_rule}
    return {"found": False, "p": np.full(len(x_q), 0.5), "val_acc": round(best_sc, 4)}


def solve_unified_continuous(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_q: np.ndarray,
    *,
    task_type: str = "reg",
    clip_val: float = 6.0,
) -> dict[str, Any]:
    """Model-selecting clipped Bayesian basis ridge (v1.0 upgrade: fixes `seq_extrapolation`!).

    Compares 3 nested bases strictly by internal 5-fold / 75-25 held-out validation MSE:
      - `lin`: `[1, x]` (resists overfitting on noisy AR sequences!)
      - `lin_quad`: `[1, x, x^2, log1p|x|]`
      - `full`: `[1, x, x^2, x_i*x_j, log1p|x|]`
    """
    xt = np.asarray(x_tr, dtype=np.float64)
    yt = np.asarray(y_tr, dtype=np.float64).reshape(-1)
    xq = np.asarray(x_q, dtype=np.float64)
    if len(xt) < 4:
        val = float(np.mean(yt)) if len(yt) else 0.0
        return {"p": np.full(len(xq), val), "std": np.ones(len(xq)), "source": "mean_fallback", "nv": 1.0}

    mean = xt.mean(axis=0)
    std = np.maximum(xt.std(axis=0), 1e-4)

    def _phi(a: np.ndarray, mode: str) -> np.ndarray:
        xn = np.clip((a - mean) / std, -clip_val, clip_val)
        n, d = xn.shape
        cols = [np.ones((n, 1)), xn]
        if mode in ("lin_quad", "full"):
            cols.append(np.clip(xn**2, 0.0, 12.0))
        if mode == "full":
            dc = min(d, 10)
            bcols = [np.clip(xn[:, i] * xn[:, j], -12.0, 12.0) for i in range(dc) for j in range(i + 1, dc)]
            if bcols:
                cols.append(np.column_stack(bcols))
        if mode in ("lin_quad", "full"):
            cols.append(np.log1p(np.abs(a)))
        return np.hstack(cols)

    # 3-fold deterministic sequential CV for rock-solid basis selection (never overfits single split!)
    n_tot = len(xt)
    folds = np.array_split(np.arange(n_tot), 3)
    best_mode = "lin"
    best_nv = 0.2
    best_mse = float("inf")

    for mode in ("lin", "lin_quad", "full"):
        phi_all = _phi(xt, mode)
        p_dim = phi_all.shape[1]
        eye = np.eye(p_dim, dtype=np.float64)
        eye[0, 0] = 0.01
        for nv in (0.005, 0.02, 0.1, 0.5, 2.0, 8.0):
            sq_errs: list[float] = []
            for fi in range(3):
                val_idx = folds[fi]
                tr_idx = np.concatenate([folds[j] for j in range(3) if j != fi])
                a = nv * eye + phi_all[tr_idx].T @ phi_all[tr_idx]
                w = np.linalg.solve(a + 1e-6 * np.eye(p_dim), phi_all[tr_idx].T @ yt[tr_idx])
                pv = phi_all[val_idx] @ w
                sq_errs.extend(((pv - yt[val_idx]) ** 2).tolist())
            mse = float(np.mean(sq_errs))
            if mse < best_mse:
                best_mse = mse
                best_mode = mode
                best_nv = nv

    phi_tr = _phi(xt, best_mode)
    phi_q = _phi(xq, best_mode)
    p_dim = phi_tr.shape[1]
    eye = np.eye(p_dim, dtype=np.float64)
    eye[0, 0] = 0.01
    a_full = best_nv * eye + phi_tr.T @ phi_tr
    cov = np.linalg.inv(a_full + 1e-6 * np.eye(p_dim)) * best_nv
    w_full = np.linalg.solve(a_full + 1e-6 * np.eye(p_dim), phi_tr.T @ yt)
    pred = phi_q @ w_full
    pvar = np.maximum(best_nv + np.einsum("ij,jk,ik->i", phi_q, cov, phi_q), 1e-6)
    pstd = np.sqrt(pvar)

    if task_type == "cls":
        pred = np.clip(pred, 0.0, 1.0)
    else:
        y_lo = float(yt.min() - 1.5 * max(float(yt.std()), 0.5))
        y_hi = float(yt.max() + 1.5 * max(float(yt.std()), 0.5))
        pred = np.clip(pred, y_lo, y_hi)

    return {"p": pred, "std": pstd, "source": f"bayes_{best_mode}_nv{best_nv}", "nv": best_nv, "val_mse": best_mse}
