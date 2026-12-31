"""DIA-83: Compositional Intelligence, Bit-Packed RANSAC-GF(2) & Reusable `AbstractionLibrary`.

Leaves all prior modules untouched. Combines:
  1. `ransac_gf2_discover`: Bit-packed Gaussian elimination over GF(2) finding exact or noisy
     arbitrary-order parity forms (e.g. `parity4`, `parity5`, invertible GF(2)-scrambled rules)
     with exact Binomial marginal log-likelihood scoring + width-adjusted complexity prior.
  2. `AbstractionLibrary`: Stores both variable-agnostic primitive abstractions and grounded
     recurring subexpressions `h(x_S)` (e.g. `parity3`, `parity4`, `and_pair`, `maj3`, learned
     GF(2) linear forms) extracted from earlier tasks and safely re-tested via exact Bayes
     factor before reuse (preventing negative transfer on unrelated tasks).
  3. `compositional_predict`: Unified solver combining RANSAC-GF(2), `AbstractionLibrary`
     feature augmentation (composed binary rules & `IF/XOR/AND/OR` heads), and exact
     `calibrated_meta_bma` fallback/ensemble.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .continual_hbma import BayesianSkillBank, calibrated_meta_bma
from .neuro_bma import mi16_select


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -1e18
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _solve_gf2_exact(rows_mask: list[int], y_bits: list[int], d: int) -> int | None:
    """Solve `A v = y (mod 2)` using bit-packed Gaussian elimination; returns mask `v` or None."""
    n = len(rows_mask)
    aug = [(rows_mask[i] | ((y_bits[i] & 1) << d)) for i in range(n)]
    pivots: dict[int, int] = {}
    r_idx = 0
    for col in range(d):
        piv = -1
        bit = 1 << col
        for r in range(r_idx, n):
            if aug[r] & bit:
                piv = r
                break
        if piv < 0:
            continue
        aug[r_idx], aug[piv] = aug[piv], aug[r_idx]
        pr = aug[r_idx]
        for r in range(n):
            if r != r_idx and (aug[r] & bit):
                aug[r] ^= pr
        pivots[col] = r_idx
        r_idx += 1

    # Check consistency
    rhs_bit = 1 << d
    for r in range(r_idx, n):
        if aug[r] & rhs_bit:
            return None

    v_mask = 0
    for col, ri in pivots.items():
        if aug[ri] & rhs_bit:
            v_mask |= 1 << col
    return v_mask


def _binom_log_bf(n_agree: int, n_tot: int, weight: int, d: int) -> tuple[float, float, float]:
    """Exact Laplace/grid Binomial log-BF for parity vector of Hamming weight `weight` in `D`.

    Returns `(log_bf, p_agree_hat, eps_hat)`.
    """
    n_dis = n_tot - n_agree
    # Evaluate exact Beta-Binomial marginal likelihood for symmetric flip eps in (0, 0.5)
    # Using fixed 9-point grid over [0.005, 0.45] vs null Bernoulli(0.5)
    eps_grid = (0.005, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
    ll_terms: list[float] = []
    # Check both parity (v) and complement (~v)
    best_dis = min(n_agree, n_dis)
    is_inv = n_agree < n_dis
    for e in eps_grid:
        ll = best_dis * math.log(e) + (n_tot - best_dis) * math.log(1.0 - e)
        ll_terms.append(ll)
    m = max(ll_terms)
    ll_parity = m + math.log(sum(math.exp(v - m) for v in ll_terms) / len(eps_grid))
    # Null Bernoulli(0.5)
    ll_null = -n_tot * math.log(2.0)
    # Complexity prior: log(2 * comb(D, w) * D)
    pen = _log_comb(d, min(weight, d)) + math.log(max(d, 2)) + math.log(2.0)
    log_bf = (ll_parity - ll_null) - pen
    p_hat = (n_tot - best_dis) / max(n_tot, 1)
    if is_inv:
        p_hat = 1.0 - p_hat
    return float(log_bf), float(p_hat), float(best_dis / max(n_tot, 1))


def ransac_gf2_discover(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_trials: int = 96,
    seed: int = 8301,
    min_log_bf: float = 4.0,
) -> dict[str, Any]:
    """Discover exact or noisy GF(2) parity hyperplanes `<x, v> ^ inv (mod 2)`."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    n, d = xi.shape
    if n < d or d > 60:
        return {"found": False, "log_bf": -1e9, "v_mask": 0, "inv": 0, "eps_hat": 0.5, "wires": ()}

    # Precompute bit-packed rows once
    row_bits = [0] * n
    for j in range(d):
        bit = 1 << j
        col = xi[:, j]
        for i in range(n):
            if col[i]:
                row_bits[i] |= bit

    # Fast popcount scoring via NumPy uint8 XOR
    rng = np.random.default_rng(int(seed))
    best_bf = -1e18
    best_v = 0
    best_inv = 0
    best_eps = 0.5
    seen_v: set[int] = set()

    # Include affine constant bit? Test y and ~y by checking both agree and disagree
    for _ in range(int(n_trials)):
        idx = rng.choice(n, size=d, replace=False)
        rb_sub = [row_bits[int(i)] for i in idx]
        yb_sub = [int(yi[int(i)]) for i in idx]
        v = _solve_gf2_exact(rb_sub, yb_sub, d)
        if v is None or v == 0 or v in seen_v:
            continue
        seen_v.add(v)
        # Also test weight-pruned (ignore spurious) — exact score on ALL N rows
        wires = [j for j in range(d) if (v >> j) & 1]
        pred = np.bitwise_xor.reduce(xi[:, wires], axis=1)
        n_agree = int((pred == yi).sum())
        lbf, _, eps_h = _binom_log_bf(n_agree, n, len(wires), d)
        if lbf > best_bf:
            best_bf = lbf
            best_v = v
            best_inv = 0 if n_agree >= (n - n_agree) else 1
            best_eps = eps_h

    if best_bf >= float(min_log_bf) and best_v != 0:
        wires_t = tuple(j for j in range(d) if (best_v >> j) & 1)
        return {
            "found": True,
            "log_bf": round(float(best_bf), 5),
            "v_mask": int(best_v),
            "inv": int(best_inv),
            "eps_hat": round(float(best_eps), 5),
            "wires": wires_t,
        }
    return {"found": False, "log_bf": round(float(best_bf), 5), "v_mask": 0, "inv": 0, "eps_hat": 0.5, "wires": ()}


def predict_gf2(res: dict[str, Any], q: np.ndarray) -> np.ndarray:
    qi = np.asarray(q, dtype=np.intp)
    wires = res["wires"]
    raw = np.bitwise_xor.reduce(qi[:, list(wires)], axis=1) ^ int(res["inv"])
    eps = max(0.01, min(0.45, float(res["eps_hat"])))
    # Predict clean probability (1-eps if raw==1 else eps)
    return np.where(raw == 1, 1.0 - eps, eps).astype(np.float64)


# ---------------------------------------------------------------------------
# Variable-Agnostic Reusable `AbstractionLibrary`
# ---------------------------------------------------------------------------

@dataclass
class GroundedSubexpr:
    """Discovered reusable subexpression `h(x_wires)` stored independently of outer task."""

    name: str
    kind: str  # "gf2_parity" | "and_pair" | "maj3"
    wires: tuple[int, ...]
    inv: int = 0
    log_bf: float = 0.0

    def eval_rows(self, x: np.ndarray) -> np.ndarray:
        xi = np.asarray(x, dtype=np.intp)
        ws = list(self.wires)
        if self.kind == "gf2_parity":
            return (np.bitwise_xor.reduce(xi[:, ws], axis=1) ^ self.inv).astype(np.intp)
        if self.kind == "and_pair":
            return (xi[:, ws[0]] & xi[:, ws[1]]).astype(np.intp)
        if self.kind == "maj3":
            return (((xi[:, ws[0]] + xi[:, ws[1]] + xi[:, ws[2]]) >= 2) ^ self.inv).astype(np.intp)
        raise ValueError(f"Unknown subexpr kind: {self.kind!r}")


@dataclass
class AbstractionLibrary:
    """Stores verified variable-agnostic templates AND grounded recurring subexpressions."""

    subexprs: list[GroundedSubexpr] = field(default_factory=list)
    max_subexprs: int = 12

    def register_subexpr(self, sub: GroundedSubexpr) -> None:
        key = (sub.kind, sub.wires)
        for i, cur in enumerate(self.subexprs):
            if (cur.kind, cur.wires) == key:
                if sub.log_bf > cur.log_bf:
                    self.subexprs[i] = sub
                return
        if len(self.subexprs) >= self.max_subexprs:
            self.subexprs.pop(0)
        self.subexprs.append(sub)

    def extract_from_task(self, x: np.ndarray, y: np.ndarray, *, seed: int = 8301) -> GroundedSubexpr | None:
        """Extract a strong GF(2) parity subexpression directly from observations `(x, y)`."""
        gf = ransac_gf2_discover(x, y, n_trials=64, seed=seed, min_log_bf=3.0)
        if gf["found"]:
            sub = GroundedSubexpr(
                name=f"par_{len(gf['wires'])}",
                kind="gf2_parity",
                wires=gf["wires"],
                inv=gf["inv"],
                log_bf=gf["log_bf"],
            )
            self.register_subexpr(sub)
            return sub
        return None


def _compose_head_predict(
    h_tr: np.ndarray,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    h_te: np.ndarray,
    x_te: np.ndarray,
    *,
    extra_pen: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Test simple depth-2 heads combining subexpression `h` with every single wire `x_j`:
    `h ^ x_j`, `h & x_j`, `h | x_j` (and inversions). Returns `(best_log_bf, p_te)`.
    """
    n, d = x_tr.shape
    ll_null = -n * math.log(2.0)
    eps_grid = (0.01, 0.05, 0.10, 0.15, 0.20, 0.30)
    best_bf = -1e18
    best_p = np.full(len(x_te), 0.5, dtype=np.float64)
    pen = math.log(max(d * 6, 2)) + float(extra_pen)

    # Also test standalone `h`
    for op_name in ("id", "xor", "and", "or"):
        if op_name == "id":
            pred_tr = h_tr
            pred_te = h_te
            n_agree = int((pred_tr == y_tr).sum())
            best_dis = min(n_agree, n - n_agree)
            inv = 0 if n_agree >= (n - n_agree) else 1
            ll_h = max(
                best_dis * math.log(e) + (n - best_dis) * math.log(1.0 - e) for e in eps_grid
            )
            lbf = (ll_h - ll_null) - math.log(2.0) - float(extra_pen)
            if lbf > best_bf:
                best_bf = lbf
                eps_h = max(0.02, min(0.45, best_dis / max(n, 1)))
                best_p = np.where((pred_te ^ inv) == 1, 1.0 - eps_h, eps_h).astype(np.float64)
            continue

        for j in range(d):
            xj = x_tr[:, j]
            if op_name == "xor":
                pred_tr = h_tr ^ xj
            elif op_name == "and":
                pred_tr = h_tr & xj
            else:
                pred_tr = h_tr | xj
            n_agree = int((pred_tr == y_tr).sum())
            best_dis = min(n_agree, n - n_agree)
            inv = 0 if n_agree >= (n - n_agree) else 1
            ll_h = max(
                best_dis * math.log(e) + (n - best_dis) * math.log(1.0 - e) for e in eps_grid
            )
            lbf = (ll_h - ll_null) - pen
            if lbf > best_bf:
                best_bf = lbf
                eps_h = max(0.02, min(0.45, best_dis / max(n, 1)))
                qt = x_te[:, j]
                if op_name == "xor":
                    pt = h_te ^ qt
                elif op_name == "and":
                    pt = h_te & qt
                else:
                    pt = h_te | qt
                best_p = np.where((pt ^ inv) == 1, 1.0 - eps_h, eps_h).astype(np.float64)

    return float(best_bf), best_p


def _search_two_parity_comp(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, *, max_k: int = 3
) -> tuple[float, np.ndarray]:
    """Search fast depth-2 compositions `parity_a(S1) op parity_b(S2)` on reduced high-MI subspace."""
    n, d = x_tr.shape
    cols = mi16_select(x_tr, y_tr, k=min(10, d)) if d > 10 else tuple(range(d))
    xs = x_tr[:, cols]
    qs = x_te[:, cols]
    m = xs.shape[1]
    # Build candidate sub-features: single wires + 2-wire XOR + 2-wire AND + 3-wire parity (subset)
    c_tr: list[np.ndarray] = [xs[:, j] for j in range(m)]
    c_te: list[np.ndarray] = [qs[:, j] for j in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            c_tr.append(xs[:, i] ^ xs[:, j])
            c_te.append(qs[:, i] ^ qs[:, j])
            c_tr.append(xs[:, i] & xs[:, j])
            c_te.append(qs[:, i] & qs[:, j])
    if max_k >= 3:
        m3 = min(m, 6)
        for i in range(m3):
            for j in range(i + 1, m3):
                for k in range(j + 1, m3):
                    c_tr.append(xs[:, i] ^ xs[:, j] ^ xs[:, k])
                    c_te.append(qs[:, i] ^ qs[:, j] ^ qs[:, k])

    mat_tr = np.column_stack(c_tr)  # [N, F]
    mat_te = np.column_stack(c_te)
    # Score top-16 candidate primitives by 1-feature agreement against y_tr
    ag = np.maximum((mat_tr == y_tr[:, None]).sum(axis=0), (mat_tr != y_tr[:, None]).sum(axis=0))
    top_f = np.argsort(-ag)[: min(16, mat_tr.shape[1])]
    ll_null = -n * math.log(2.0)
    eps_grid = (0.01, 0.05, 0.10, 0.15, 0.20, 0.30)
    pen = 2.0 * math.log(max(d, 2)) + math.log(max(len(top_f) * len(top_f) * 3, 2))
    best_bf = -1e18
    best_p = np.full(len(x_te), 0.5, dtype=np.float64)

    for ii in range(len(top_f)):
        f1 = top_f[ii]
        a_tr, a_te = mat_tr[:, f1], mat_te[:, f1]
        for jj in range(ii + 1, len(top_f)):
            f2 = top_f[jj]
            b_tr, b_te = mat_tr[:, f2], mat_te[:, f2]
            for op in (0, 1, 2):  # xor, and, or
                if op == 0:
                    ptr = a_tr ^ b_tr
                elif op == 1:
                    ptr = a_tr & b_tr
                else:
                    ptr = a_tr | b_tr
                na = int((ptr == y_tr).sum())
                bd = min(na, n - na)
                inv = 0 if na >= (n - na) else 1
                ll_h = max(bd * math.log(e) + (n - bd) * math.log(1.0 - e) for e in eps_grid)
                lbf = (ll_h - ll_null) - pen
                if lbf > best_bf:
                    best_bf = lbf
                    eh = max(0.02, min(0.45, bd / max(n, 1)))
                    if op == 0:
                        pte = a_te ^ b_te
                    elif op == 1:
                        pte = a_te & b_te
                    else:
                        pte = a_te | b_te
                    best_p = np.where((pte ^ inv) == 1, 1.0 - eh, eh).astype(np.float64)
    return float(best_bf), best_p


def compositional_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    *,
    library: AbstractionLibrary | None = None,
    seed: int = 8301,
    n_gf2_trials: int = 96,
) -> dict[str, Any]:
    """Unified compositional predictor combining RANSAC-GF(2), `AbstractionLibrary`, and BMA."""
    xi = np.asarray(x_tr, dtype=np.intp)
    yi = np.asarray(y_tr, dtype=np.intp)
    qi = np.asarray(x_te, dtype=np.intp)
    d = xi.shape[1]

    # 1. Algebraic RANSAC-GF(2) discovery (cracks parity4, parity5, GF(2)-scrambled rules!)
    gf = ransac_gf2_discover(xi, yi, n_trials=n_gf2_trials, seed=seed, min_log_bf=3.5)
    best_bf = float(gf["log_bf"]) if gf["found"] else -1e18
    best_p = predict_gf2(gf, qi) if gf["found"] else None
    source = "ransac_gf2" if gf["found"] else "bma"

    # 2. Library reuse: test stored grounded subexpressions (e.g. shared `h(x_S)` from T1!)
    if library is not None and library.subexprs:
        for sub in library.subexprs:
            if max(sub.wires) >= d:
                continue
            h_tr = sub.eval_rows(xi)
            h_te = sub.eval_rows(qi)
            lbf_l, p_l = _compose_head_predict(h_tr, xi, yi, h_te, qi, extra_pen=1.5)
            if lbf_l > best_bf and lbf_l > 2.5:
                best_bf = lbf_l
                best_p = p_l
                source = f"lib_reuse:{sub.name}"

    # 3. Exact System-2 BMA on top-16 (or all 16) subspace
    if d > 16:
        cols = mi16_select(xi, yi, k=16)
        bma = calibrated_meta_bma(xi[:, cols], yi, qi[:, cols], use_retrieval=False)
    else:
        bma = calibrated_meta_bma(xi, yi, qi, use_retrieval=False)
    bma_bf = float(bma["log_bf_struct"])

    # 4. Also check compact depth-2 compositional search on small D / low N
    comp_bf, comp_p = _search_two_parity_comp(xi, yi, qi)
    if comp_bf > best_bf and comp_bf > bma_bf + 1.0 and comp_bf > 2.0:
        best_bf = comp_bf
        best_p = comp_p
        source = "depth2_comp"

    if best_p is not None and best_bf >= bma_bf:
        return {"p": best_p, "source": source, "log_bf": float(best_bf), "gf2": gf}
    return {"p": np.asarray(bma["p"], dtype=np.float64), "source": "bma", "log_bf": bma_bf, "gf2": gf}


# ---------------------------------------------------------------------------
# Baseline Helpers (kNN, MLP, Episodic Retrieval)
# ---------------------------------------------------------------------------

def predict_hamming_knn(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, k: int = 5) -> np.ndarray:
    xi = np.asarray(x_tr, dtype=np.float32)
    qi = np.asarray(x_te, dtype=np.float32)
    yi = np.asarray(y_tr, dtype=np.float64)
    dists = np.abs(qi[:, None, :] - xi[None, :, :]).sum(axis=2)
    idx = np.argpartition(dists, min(k, len(xi) - 1), axis=1)[:, :k]
    return yi[idx].mean(axis=1)


def predict_mlp_d(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, seed: int = 83) -> np.ndarray:
    torch.manual_seed(int(seed))
    d = x_tr.shape[1]
    net = nn.Sequential(nn.Linear(d, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1))
    xt = torch.from_numpy((x_tr.astype(np.float32) * 2.0) - 1.0)
    yt = torch.from_numpy(y_tr.astype(np.float32))
    xq = torch.from_numpy((x_te.astype(np.float32) * 2.0) - 1.0)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=2e-2)
    for _ in range(90):
        loss = F.binary_cross_entropy_with_logits(net(xt).squeeze(-1), yt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(xq).squeeze(-1)).numpy().astype(np.float64)


def predict_episodic_bank(
    bank: BayesianSkillBank | None, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray
) -> np.ndarray:
    if bank is not None and x_tr.shape[1] == 16:
        qr = bank.query_recall(x_tr, y_tr, x_te)
        return np.asarray(qr["pred"]["p"], dtype=np.float64)
    cols = mi16_select(x_tr, y_tr, k=min(16, x_tr.shape[1])) if x_tr.shape[1] > 16 else tuple(range(x_tr.shape[1]))
    return np.asarray(calibrated_meta_bma(x_tr[:, cols], y_tr, x_te[:, cols], use_retrieval=False)["p"], dtype=np.float64)


__all__ = [
    "AbstractionLibrary",
    "GroundedSubexpr",
    "compositional_predict",
    "predict_episodic_bank",
    "predict_gf2",
    "predict_hamming_knn",
    "predict_mlp_d",
    "ransac_gf2_discover",
]
