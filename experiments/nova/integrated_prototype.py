"""DIA-90: Integrated Intelligence Prototype & Leave-One-Out Ablation Engine.

Unifies the surviving mechanisms from DIA-79..DIA-89 under an adaptive compute router:
  - Ambient-width calibration (`width_adjusted_meta_bma`, DIA-79)
  - Bit-packed `RANSAC-GF(2)` + `AbstractionLibrary` (DIA-83)
  - Unified non-binary basis + modular periodicity check (DIA-88)
  - Online Bellman VI + surprise-RLS temporal world model (DIA-86)

Provides exact leave-one-out ablation flags (`no_gf2`, `no_width_prior`,
`no_abstraction_lib`, `no_unified_basis`, `no_world_model`) and `baseline_mlp`
so every mechanism must earn its place in `JANUS NOVA ONE`.
Deterministic (zero Python `hash()`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .calibrated_wide import width_adjusted_meta_bma
from .compositional_lib import (
    AbstractionLibrary,
    GroundedSubexpr,
    compositional_predict,
    predict_gf2,
    ransac_gf2_discover,
)
from .continual_hbma import calibrated_meta_bma
from .cross_domain import evaluate_world as eval_cross_world
from .cross_domain import make_domain_world
from .neuro_bma import mi16_select
from .temporal_world_model import eval_key_door_planning, eval_switching_dynamics


def _mlp_binary(x_tr: np.ndarray, y_tr: np.ndarray, x_q: np.ndarray, seed: int) -> np.ndarray:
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


def _score_linear_ridge(w_dom: dict[str, Any]) -> float:
    x_tr, y_tr, x_q, y_q, tt = w_dom["x_tr"], w_dom["y_tr"], w_dom["x_q"], w_dom["y_q"], w_dom["task_type"]
    m = x_tr.mean(axis=0)
    s = np.maximum(x_tr.std(axis=0), 1e-4)
    xt = np.hstack([np.ones((len(x_tr), 1)), (x_tr - m) / s])
    xq = np.hstack([np.ones((len(x_q), 1)), (x_q - m) / s])
    a = xt.T @ xt + 1.0 * np.eye(xt.shape[1])
    w = np.linalg.solve(a, xt.T @ y_tr)
    pred = xq @ w
    if tt == "cls":
        return float(np.mean((pred >= 0.5).astype(np.float64) == y_q)) * 100.0
    rmse = float(np.sqrt(np.mean((pred - y_q) ** 2)))
    return float(max(0.0, 1.0 - rmse / max(float(np.std(y_q)), 1e-4)) * 100.0)


def make_binary_world(kind: str, seed: int, *, d: int = 24, n_tr: int = 48, n_q: int = 48) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    x_tr = rng.integers(0, 2, size=(n_tr, d), dtype=np.int8)
    x_q = rng.integers(0, 2, size=(n_q, d), dtype=np.int8)
    wires = tuple(int(w) for w in rng.choice(d, size=4, replace=False))
    inv = int(rng.integers(0, 2))

    def _fn(x: np.ndarray) -> np.ndarray:
        if kind == "parity3":
            return (x[:, wires[0]] ^ x[:, wires[1]] ^ x[:, wires[2]] ^ inv).astype(np.int8)
        if kind == "parity4":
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
        flips = rng.random(n_tr) < 0.08
        y_tr = (yc ^ flips.astype(np.int8)).astype(np.int8)
        y_q = _fn(x_q)
    return {"kind": kind, "seed": int(seed), "d": d, "x_tr": x_tr, "y_tr": y_tr, "x_q": x_q, "y_q": y_q}


def predict_binary_integrated(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_q: np.ndarray,
    *,
    seed: int,
    use_gf2: bool = True,
    use_width_prior: bool = True,
    abs_lib: AbstractionLibrary | None = None,
    use_mlp: bool = False,
) -> dict[str, Any]:
    if use_mlp:
        p = _mlp_binary(x_tr, y_tr, x_q, seed + 13)
        return {"p": p, "abstain": False, "source": "mlp"}

    d = x_tr.shape[1]
    cols = mi16_select(x_tr, y_tr, k=16) if d > 16 else tuple(range(d))
    xs = x_tr[:, cols]
    qs = x_q[:, cols]

    if use_gf2:
        gf = ransac_gf2_discover(xs, y_tr, n_trials=96, seed=seed, min_log_bf=3.5)
        if gf["found"] and float(gf["log_bf"]) >= 5.0:
            return {"p": predict_gf2(gf, qs), "abstain": False, "source": "ransac_gf2"}

    if abs_lib is not None and abs_lib.subexprs:
        cp = compositional_predict(xs, y_tr, qs, library=abs_lib, seed=seed)
        if str(cp["source"]).startswith("lib_reuse") and float(cp["log_bf"]) >= 3.0:
            return {"p": np.asarray(cp["p"], dtype=np.float64), "abstain": False, "source": str(cp["source"])}

    if use_width_prior:
        bma = width_adjusted_meta_bma(xs, y_tr, qs, ambient_d=d, use_retrieval=False)
        if float(bma["w_null"]) >= 0.55:
            return {"p": np.full(len(x_q), 0.5), "abstain": True, "source": "width_abstain"}
        return {"p": np.asarray(bma["p"], dtype=np.float64), "abstain": False, "source": "width_bma"}

    # Uncalibrated no-width-prior ablation (double-dips on D=24!)
    bma_raw = calibrated_meta_bma(xs, y_tr, qs, use_retrieval=False)
    abstain_raw = bool(float(bma_raw["w_null"]) >= 0.78)
    p_raw = np.full(len(x_q), 0.5) if abstain_raw else np.asarray(bma_raw["p"], dtype=np.float64)
    return {"p": p_raw, "abstain": abstain_raw, "source": "uncalibrated_bma"}


def eval_p3_subexpr_stream(seed: int, *, use_abs_lib: bool) -> dict[str, float]:
    """3-task stream sharing a hidden `h = x_i ^ x_j ^ x_k` subexpression on `D=16`."""
    rng = np.random.default_rng(int(seed))
    d, n_tr, n_q = 16, 48, 48
    shared = tuple(int(w) for w in rng.choice(d, size=3, replace=False))
    extra = [int(w) for w in range(d) if w not in shared]
    z1, z2, z3 = int(extra[0]), int(extra[1]), int(extra[2])

    def _task(y_fn, s_off: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rr = np.random.default_rng(int(seed) + s_off)
        x1 = rr.integers(0, 2, size=(n_tr, d), dtype=np.int8)
        x2 = rr.integers(0, 2, size=(n_q, d), dtype=np.int8)
        y1 = (y_fn(x1) ^ (rr.random(n_tr) < 0.06).astype(np.int8)).astype(np.int8)
        y2 = y_fn(x2).astype(np.int8)
        return x1, y1, x2, y2

    x1_tr, y1_tr, _, _ = _task(lambda x: x[:, shared[0]] ^ x[:, shared[1]] ^ x[:, shared[2]], 10)
    x2_tr, y2_tr, _, _ = _task(lambda x: (x[:, shared[0]] ^ x[:, shared[1]] ^ x[:, shared[2]]) ^ x[:, z1], 20)
    x3_tr, y3_tr, x3_q, y3_q = _task(lambda x: (x[:, shared[0]] ^ x[:, shared[1]] ^ x[:, shared[2]]) & x[:, z2], 30)
    _ = (x2_tr, y2_tr, z3)

    lib = AbstractionLibrary() if use_abs_lib else None
    if lib is not None:
        gf1 = ransac_gf2_discover(x1_tr, y1_tr, n_trials=96, seed=seed + 10)
        if gf1["found"] and float(gf1["log_bf"]) >= 5.0:  # tightened DIA-85 admission!
            lib.register_subexpr(
                GroundedSubexpr(
                    name="shared_h",
                    kind="gf2_parity",
                    wires=tuple(int(w) for w in gf1["wires"]),
                    inv=int(gf1["inv"]),
                    log_bf=float(gf1["log_bf"]),
                )
            )
    if lib is not None and lib.subexprs:
        cp = compositional_predict(x3_tr, y3_tr, x3_q, library=lib, seed=seed + 30)
        p3 = np.asarray(cp["p"], dtype=np.float64)
    else:
        bma = width_adjusted_meta_bma(x3_tr, y3_tr, x3_q, ambient_d=d, use_retrieval=False)
        p3 = np.asarray(bma["p"], dtype=np.float64)
    return {"acc_pct": round(float(np.mean((p3 >= 0.5).astype(np.int8) == y3_q)) * 100.0, 3)}


def eval_p4_p5(dom: str, seed: int, *, arm: str) -> float:
    w = make_domain_world(dom, seed)
    if arm == "baseline_mlp":
        return float(eval_cross_world(w, "mlp_scratch")["score"])
    if arm == "no_unified_basis":
        return _score_linear_ridge(w)
    return float(eval_cross_world(w, "janus_shared_core")["score"])


def eval_p6_p7(kind: str, seed: int, *, use_world_model: bool) -> float:
    if kind == "key_door":
        arm = "latent_world_model_planner" if use_world_model else "reactive_mlp"
        return float(eval_key_door_planning(arm, seed)["success_pct"])
    arm = "latent_world_model_planner" if use_world_model else "reactive_mlp"
    return float(eval_switching_dynamics(arm, seed)["mse_1step"])
