"""DIA-89: Architecture Discovery & Computational Scaling Curves.

Compares 5 system organizations over the exact same verified components:
  1. `monolithic_mlp`          (single generic MLP baseline)
  2. `sequential_pipeline`     (runs full chain on every problem)
  3. `parallel_ensemble`       (runs all engines and evidence-weights them)
  4. `shared_latent_workspace` (2-round residual/epistemic workspace refinement)
  5. `adaptive_compute_router` (cheap check -> early exit / escalate / abstain)

Measures accuracy, null abstention, Brier, ECE, and wall-clock ms/world across
difficulty tiers (`easy`, `hard`, `null`) plus scaling curves in `N` and `D`.
Deterministic (zero Python `hash()`).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .calibrated_wide import width_adjusted_meta_bma
from .compositional_lib import compositional_predict, predict_gf2, ransac_gf2_discover
from .neuro_bma import mi16_select

ARCH_ARMS = (
    "monolithic_mlp",
    "sequential_pipeline",
    "parallel_ensemble",
    "shared_latent_workspace",
    "adaptive_compute_router",
)


def make_arch_world(tier: str, seed: int, *, d: int = 16, n_tr: int = 48, n_q: int = 48) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    x_tr = rng.integers(0, 2, size=(n_tr, d), dtype=np.int8)
    x_q = rng.integers(0, 2, size=(n_q, d), dtype=np.int8)
    wires = tuple(int(w) for w in rng.choice(d, size=min(4, d), replace=False))
    inv = int(rng.integers(0, 2))

    if tier == "easy":
        kind = ("lin1", "par2")[int(seed) % 2]
        noise = 0.05
    elif tier == "hard":
        kind = ("par4", "xor_and", "cascade")[int(seed) % 3]
        noise = 0.10
    elif tier == "scale_n":
        kind = ("par3", "xor_and", "cascade")[int(seed) % 3]
        noise = 0.08
    elif tier == "scale_d":
        kind = ("par3", "par4")[int(seed) % 2]
        noise = 0.08
    elif tier == "null":
        kind = "null"
        noise = 0.0
    else:
        raise ValueError(f"Unknown tier: {tier}")

    def _fn(x: np.ndarray) -> np.ndarray:
        if kind == "lin1":
            return (x[:, wires[0]] ^ inv).astype(np.int8)
        if kind == "par2":
            return (x[:, wires[0]] ^ x[:, wires[1]] ^ inv).astype(np.int8)
        if kind == "par3":
            return (x[:, wires[0]] ^ x[:, wires[1]] ^ x[:, wires[2]] ^ inv).astype(np.int8)
        if kind == "par4":
            return (x[:, wires[0]] ^ x[:, wires[1]] ^ x[:, wires[2]] ^ x[:, wires[3]] ^ inv).astype(np.int8)
        if kind == "xor_and":
            return (((x[:, wires[0]] ^ x[:, wires[1]]) & x[:, wires[2]]) ^ inv).astype(np.int8)
        if kind == "cascade":
            return (((x[:, wires[0]] ^ x[:, wires[1]]) ^ (x[:, wires[2]] & x[:, wires[3]])) ^ inv).astype(np.int8)
        return np.zeros(len(x), dtype=np.int8)

    if kind == "null":
        y_tr = rng.integers(0, 2, size=n_tr, dtype=np.int8)
        y_q = rng.integers(0, 2, size=n_q, dtype=np.int8)
    else:
        yc = _fn(x_tr)
        flips = rng.random(n_tr) < noise
        y_tr = (yc ^ flips.astype(np.int8)).astype(np.int8)
        y_q = _fn(x_q)

    return {"tier": tier, "kind": kind, "seed": int(seed), "d": d, "n_tr": n_tr, "x_tr": x_tr, "y_tr": y_tr, "x_q": x_q, "y_q": y_q}


def _fast_linear_scan(x_tr: np.ndarray, y_tr: np.ndarray, x_q: np.ndarray) -> tuple[float, np.ndarray]:
    """Ultra-fast O(N*D) single-wire correlation check returning `(log_bf, probs)`."""
    n, d = x_tr.shape
    xf = x_tr.astype(np.float64) * 2.0 - 1.0
    yf = y_tr.astype(np.float64) * 2.0 - 1.0
    corrs = (xf.T @ yf) / max(float(n), 1.0)
    j = int(np.argmax(np.abs(corrs)))
    c = float(corrs[j])
    agree = int(np.sum(x_tr[:, j] == y_tr))
    best_dis = min(agree, n - agree)
    inv = 0 if agree >= (n - agree) else 1
    eps = max(0.02, min(0.45, best_dis / max(n, 1)))
    ll_h = best_dis * math.log(eps) + (n - best_dis) * math.log(1.0 - eps)
    ll_null = -n * math.log(2.0)
    lbf = (ll_h - ll_null) - math.log(max(2.0 * d, 2.0))
    pred = (x_q[:, j] ^ inv).astype(np.int8)
    p = np.where(pred == 1, 1.0 - eps, eps).astype(np.float64)
    _ = c
    return float(lbf), p


def _mlp_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_q: np.ndarray, seed: int) -> np.ndarray:
    torch.manual_seed(int(seed) % (2**31 - 1))
    d = x_tr.shape[1]
    net = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
    xt = torch.from_numpy(x_tr.astype(np.float32) * 2.0 - 1.0)
    yt = torch.from_numpy(y_tr.astype(np.float32))
    xq = torch.from_numpy(x_q.astype(np.float32) * 2.0 - 1.0)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=2e-2)
    for _ in range(90):
        loss = F.binary_cross_entropy_with_logits(net(xt).squeeze(-1), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(xq).squeeze(-1)).numpy().astype(np.float64)


def _subspace(x_tr: np.ndarray, y_tr: np.ndarray, x_q: np.ndarray, k: int = 16) -> tuple[np.ndarray, np.ndarray, int]:
    d = x_tr.shape[1]
    if d <= k:
        return x_tr, x_q, d
    cols = mi16_select(x_tr, y_tr, k=k)
    return x_tr[:, cols], x_q[:, cols], d


def run_arch(world: dict[str, Any], arm: str) -> dict[str, Any]:
    x_tr, y_tr, x_q, y_q = world["x_tr"], world["y_tr"], world["x_q"], world["y_q"]
    seed = int(world["seed"])
    t0 = time.perf_counter()
    abstain = False
    path = arm
    escalated = False

    if arm == "monolithic_mlp":
        p = _mlp_predict(x_tr, y_tr, x_q, seed + 19)
        abstain = False
    elif arm == "sequential_pipeline":
        xs, qs, amb_d = _subspace(x_tr, y_tr, x_q, k=16)
        bma = width_adjusted_meta_bma(xs, y_tr, qs, ambient_d=amb_d, use_retrieval=False)
        cp = compositional_predict(xs, y_tr, qs, seed=seed)
        if float(cp["log_bf"]) >= float(bma["log_bf_struct"]):
            p = np.asarray(cp["p"], dtype=np.float64)
            path = str(cp["source"])
        else:
            p = np.asarray(bma["p"], dtype=np.float64)
            abstain = bool(bma["w_null"] >= 0.55)
            if abstain:
                p = np.full(len(x_q), 0.5)
        escalated = True
    elif arm == "parallel_ensemble":
        xs, qs, amb_d = _subspace(x_tr, y_tr, x_q, k=16)
        lbf_lin, p_lin = _fast_linear_scan(x_tr, y_tr, x_q)
        bma = width_adjusted_meta_bma(xs, y_tr, qs, ambient_d=amb_d, use_retrieval=False)
        gf = ransac_gf2_discover(xs, y_tr, n_trials=96, seed=seed, min_log_bf=3.5)
        lbf_gf = float(gf["log_bf"]) if gf["found"] else -1e9
        p_gf = predict_gf2(gf, qs) if gf["found"] else np.full(len(x_q), 0.5)
        lbf_bma = float(bma["log_bf_struct"])
        p_bma = np.asarray(bma["p"], dtype=np.float64)
        # Softmax evidence weighting across all 3 engines + null
        scores = np.array([lbf_lin, lbf_bma, lbf_gf, 0.0], dtype=np.float64)
        scores = scores - np.max(scores)
        ws = np.exp(scores)
        ws = ws / ws.sum()
        p = ws[0] * p_lin + ws[1] * p_bma + ws[2] * p_gf + ws[3] * 0.5
        if ws[3] >= 0.55:
            abstain = True
            p = np.full(len(x_q), 0.5)
        escalated = True
    elif arm == "shared_latent_workspace":
        xs, qs, amb_d = _subspace(x_tr, y_tr, x_q, k=16)
        # Round 1: cheap epistemic summary
        lbf_lin, p_lin = _fast_linear_scan(x_tr, y_tr, x_q)
        bma = width_adjusted_meta_bma(xs, y_tr, qs, ambient_d=amb_d, use_retrieval=False)
        w_null = float(bma["w_null"])
        # Round 2: workspace routes based on residual uncertainty
        if lbf_lin >= 6.0 and w_null <= 0.15:
            p = p_lin
            path = "ws_fast_lin"
        elif w_null <= 0.12:
            p = np.asarray(bma["p"], dtype=np.float64)
            path = "ws_bma"
        else:
            gf = ransac_gf2_discover(xs, y_tr, n_trials=96, seed=seed, min_log_bf=3.5)
            if gf["found"]:
                p = predict_gf2(gf, qs)
                path = "ws_gf2"
            elif w_null >= 0.55:
                p = np.full(len(x_q), 0.5)
                abstain = True
                path = "ws_abstain"
            else:
                p = np.asarray(bma["p"], dtype=np.float64)
                path = "ws_bma_fallback"
            escalated = True
    elif arm == "adaptive_compute_router":
        # Fast O(N*D) gate first (< 0.2 ms)!
        lbf_lin, p_lin = _fast_linear_scan(x_tr, y_tr, x_q)
        if lbf_lin >= 7.0:
            p = p_lin
            path = "route_fast_lin"
        else:
            xs, qs, amb_d = _subspace(x_tr, y_tr, x_q, k=16)
            # Check exact GF(2) parity next (bit-packed, very fast for D<=16!)
            gf = ransac_gf2_discover(xs, y_tr, n_trials=72, seed=seed, min_log_bf=3.5)
            if gf["found"] and float(gf["log_bf"]) >= 5.0:
                p = predict_gf2(gf, qs)
                path = "route_gf2"
                escalated = True
            else:
                # Escalate to exact ambient-width BMA for compositional/noisy/null calibration
                bma = width_adjusted_meta_bma(xs, y_tr, qs, ambient_d=amb_d, use_retrieval=False)
                if float(bma["w_null"]) >= 0.55:
                    p = np.full(len(x_q), 0.5)
                    abstain = True
                    path = "route_abstain"
                else:
                    p = np.asarray(bma["p"], dtype=np.float64)
                    path = "route_bma"
                escalated = True
    else:
        raise ValueError(f"Unknown arm: {arm}")

    ms = (time.perf_counter() - t0) * 1000.0
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    pred = (p >= 0.5).astype(np.int8)
    acc = float(np.mean(pred == y_q)) * 100.0
    brier = float(np.mean((p - y_q) ** 2))
    return {
        "arm": arm,
        "acc_pct": round(acc, 3),
        "brier": round(brier, 5),
        "abstain": bool(abstain),
        "ms": round(ms, 3),
        "escalated": bool(escalated),
        "path": path,
    }
