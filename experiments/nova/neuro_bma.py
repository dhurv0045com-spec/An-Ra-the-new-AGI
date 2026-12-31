"""Neuro-Bayesian Wide-World Scaling (`D=16 -> 32 -> 64`), Self-Distillation & `WideSkillBank`.

DIA-78 core module (`BALAH / Janus Nova`). Couples a variable-width permutation-equivariant
PyTorch Neural Scout (`NovaScoutV2`, trained purely via System-2 causal bit-sensitivity
self-distillation with zero oracle wire labels) to the unmodified exact Bayesian System-2
engine (`continual_hbma.py` / `meta_hbma.py`):
  1. `build_wide_world`: Embeds 6 Boolean families (including zero-1st-order `parity3`,
     `xor_pair_and`, `major_pairs`, and 6-7 wire `unseen_gated6`) inside `D` binary inputs.
  2. `extract_system2_support`: Computes causal bit-flip sensitivity directly from exact
     `calibrated_meta_bma` predictions (zero oracle wire labels).
  3. `compute_walsh_features`: GPU-accelerated width-invariant 1st/2nd/3rd-order Walsh
     features with extreme-value Gaussian thresholds for zero-shot `D=16 -> 32 -> 64` transfer.
  4. `NovaScoutV2`: Variable-width permutation-equivariant dual-head neural scout
     (per-variable support logits + global epistemic `null` logit).
  5. `neuro_bma_predict` / `neuro_bma_active_discover`: Iterative re-scouting + echo-safe
     System-2 EIG active experimentation lifted into full `D`-bit space.
  6. `WideSkillBank`: Bounded LRU continual skill memory storing 16-bit subspaces across
     arbitrary input width `D`, with structured-pooling guard, late recall, and rollback.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .continual_hbma import calibrated_meta_bma
from .meta_hbma import active_discover_meta, meta_hierarchical_bma

WIDE_FAMILIES = (
    "novel",
    "parity3",
    "xor_pair_and",
    "cascade",
    "major_pairs",
    "unseen_gated6",
)
HIGHER_WIDE_FAMILIES = ("parity3", "xor_pair_and", "major_pairs", "unseen_gated6")
N_WALSH_FEATURES = 18


def _make_wide_oracle(
    kind: str,
    wires: tuple[int, ...],
    rng: np.random.Generator,
) -> Callable[[np.ndarray], int]:
    """Return a clean Boolean oracle evaluating `kind` over `wires` inside any width `D`."""
    if kind == "novel":
        k = len(wires)  # 4
        table = rng.integers(0, 2, size=1 << k, dtype=np.intp)
        # Ensure non-degenerate output
        if table.sum() < 4 or table.sum() > (1 << k) - 4:
            table[:4] = 0
            table[4:8] = 1
        w0, w1, w2, w3 = wires

        def _fn_novel(r: np.ndarray) -> int:
            idx = (int(r[w0]) << 3) | (int(r[w1]) << 2) | (int(r[w2]) << 1) | int(r[w3])
            return int(table[idx])

        return _fn_novel

    if kind == "parity3":
        w0, w1, w2 = wires

        def _fn_p3(r: np.ndarray) -> int:
            return int(r[w0]) ^ int(r[w1]) ^ int(r[w2])

        return _fn_p3

    if kind == "xor_pair_and":
        w0, w1, w2, w3 = wires
        inv = int(rng.integers(0, 2))

        def _fn_xpa(r: np.ndarray) -> int:
            return ((int(r[w0]) ^ int(r[w1])) & (int(r[w2]) ^ int(r[w3]))) ^ inv

        return _fn_xpa

    if kind == "cascade":
        w0, w1, w2, w3, w4 = wires
        inv = int(rng.integers(0, 2))

        def _fn_cas(r: np.ndarray) -> int:
            a, b, c, d, e = int(r[w0]), int(r[w1]), int(r[w2]), int(r[w3]), int(r[w4])
            return (((a & b) ^ (c & (d | e))) ^ inv) & 1

        return _fn_cas

    if kind == "major_pairs":
        w0, w1, w2, w3, w4, w5 = wires
        inv = int(rng.integers(0, 2))

        def _fn_mp(r: np.ndarray) -> int:
            p0 = int(r[w0]) ^ int(r[w1])
            p1 = int(r[w2]) ^ int(r[w3])
            p2 = int(r[w4]) ^ int(r[w5])
            return (1 if (p0 + p1 + p2) >= 2 else 0) ^ inv

        return _fn_mp

    if kind == "unseen_gated6":
        wg, w1, w2, w3, w4, w5 = wires
        inv = int(rng.integers(0, 2))

        def _fn_ug(r: np.ndarray) -> int:
            g = int(r[wg])
            left = int(r[w1]) & (int(r[w2]) ^ int(r[w3]))
            right = (int(r[w4]) | int(r[w5])) ^ int(r[w1])
            return ((right if g else left) ^ inv) & 1

        return _fn_ug

    raise ValueError(f"Unknown wide family: {kind!r}")


_WIRE_COUNTS = {
    "novel": 4,
    "parity3": 3,
    "xor_pair_and": 4,
    "cascade": 5,
    "major_pairs": 6,
    "unseen_gated6": 6,
}


def _draw_unique_rows(
    rng: np.random.Generator,
    n: int,
    width: int,
    seen: set[bytes] | None = None,
) -> np.ndarray:
    used = seen if seen is not None else set()
    rows: list[np.ndarray] = []
    max_tries = n * 40 + 400
    tries = 0
    while len(rows) < n and tries < max_tries:
        tries += 1
        row = rng.integers(0, 2, size=width, dtype=np.int8)
        key = row.tobytes()
        if key in used:
            continue
        used.add(key)
        rows.append(row)
    if len(rows) < n:
        raise RuntimeError(f"Failed to sample {n} unique rows of width {width}")
    return np.asarray(rows, dtype=np.intp)


def build_wide_world(
    sid: int,
    kind: str,
    width: int,
    flip_rate: float,
    n_train: int,
    n_test: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Callable[[np.ndarray], int], tuple[int, ...]]:
    """Build a disjoint train/test wide binary world of arbitrary `width >= 6`."""
    if kind not in _WIRE_COUNTS:
        raise ValueError(f"Unknown kind: {kind!r}")
    k = _WIRE_COUNTS[kind]
    if width < k:
        raise ValueError(f"width={width} < required wires={k} for {kind!r}")
    rng = np.random.default_rng(int(sid))
    wires = tuple(int(v) for v in sorted(rng.choice(width, size=k, replace=False).tolist()))
    oracle = _make_wide_oracle(kind, wires, rng)
    seen: set[bytes] = set()
    all_x = _draw_unique_rows(rng, int(n_train) + int(n_test), int(width), seen)
    x_tr = all_x[: int(n_train)]
    q_te = all_x[int(n_train) :]
    y_clean = np.array([oracle(r) for r in x_tr], dtype=np.intp)
    flips = (rng.random(int(n_train)) < float(flip_rate)).astype(np.intp)
    y_tr = y_clean ^ flips
    t_te = np.array([oracle(r) for r in q_te], dtype=np.intp)
    return x_tr, y_tr, q_te, t_te, oracle, wires


def extract_system2_support(
    x16: np.ndarray,
    y16: np.ndarray,
    *,
    probe_seed: int = 78000,
    n_probe: int = 32,
) -> tuple[np.ndarray, float]:
    """Compute oracle-free soft support targets via exact System-2 causal bit-flip attribution."""
    xi = np.asarray(x16, dtype=np.intp)
    yi = np.asarray(y16, dtype=np.intp)
    d = xi.shape[1]
    rng = np.random.default_rng(int(probe_seed))
    probe = rng.integers(0, 2, size=(int(n_probe), d), dtype=np.intp)
    blocks = [probe]
    for j in range(d):
        p2 = probe.copy()
        p2[:, j] ^= 1
        blocks.append(p2)
    q_batch = np.vstack(blocks)
    res = calibrated_meta_bma(xi, yi, q_batch, use_retrieval=False)
    w_null = float(res["w_null"])
    if w_null > 0.75:
        return np.zeros(d, dtype=np.float32), w_null
    p = res["p"].reshape(d + 1, int(n_probe))
    sens = np.mean(np.abs(p[1:] - p[0:1]), axis=1)
    q_s2 = np.clip((sens - 0.03) / 0.15, 0.0, 1.0).astype(np.float32)
    return q_s2, w_null


def compute_walsh_features(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute 18 width-invariant 1st/2nd/3rd-order Walsh features `[B, D, 18]`."""
    xf = x.float()
    yf = y.float()
    b, n, d = xf.shape
    inv_n = 1.0 / max(float(n), 1.0)
    sqrt_n = math.sqrt(max(float(n), 1.0))

    z = xf * 2.0 - 1.0  # [B, N, D]
    t = yf * 2.0 - 1.0  # [B, N]
    zt = z * t.unsqueeze(-1)  # [B, N, D]

    # 1st order [B, D]
    c1 = zt.mean(dim=1).abs()
    c1_s = c1 * sqrt_n
    c1_mu = c1.mean(dim=1, keepdim=True)
    c1_sd = c1.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    c1_z = ((c1 - c1_mu) / c1_sd).clamp(-5.0, 10.0)
    ev1 = math.sqrt(2.0 * math.log(max(d, 2)))
    c1_ev = c1_s - ev1
    c1_rel = c1 / (c1.amax(dim=1, keepdim=True) + 1e-6)

    # 2nd order [B, D, D]
    p2 = (z.transpose(1, 2) @ zt).abs() * inv_n
    eye = torch.eye(d, device=x.device, dtype=torch.bool).unsqueeze(0)
    p2_m = p2.masked_fill(eye, 0.0)
    p2_top2_vals = p2_m.topk(k=min(2, d), dim=2).values
    p2_max = p2_top2_vals[:, :, 0]
    p2_top2 = p2_top2_vals[:, :, 1] if d >= 2 else torch.zeros_like(p2_max)
    p2_med = p2_m.median(dim=2).values
    p2_exc = (p2_max - p2_med).clamp_min(0.0)
    p2_top2_exc = (p2_top2 - p2_med).clamp_min(0.0)
    p2_s = p2_max * sqrt_n
    p2_mu = p2_max.mean(dim=1, keepdim=True)
    p2_sd = p2_max.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    p2_z = ((p2_max - p2_mu) / p2_sd).clamp(-5.0, 10.0)
    n_pairs = max(d * (d - 1) / 2.0, 2.0)
    p2_ev = p2_s - math.sqrt(2.0 * math.log(n_pairs))

    # 3rd order [B, D, D, D]
    # Process in chunks if B*D*D is large (safe for D=64 on 6GB VRAM)
    if d >= 3:
        idx = torch.arange(d, device=x.device)
        neq = idx[:, None] != idx[None, :]  # [D, D]
        tri_mask = (neq[:, :, None] & neq[:, None, :] & neq[None, :, :]).reshape(d, d * d)
        p3_max_list = []
        p3_t3_exc_list = []
        for bi in range(b):
            zb = z[bi]  # [N, D]
            ztb = zt[bi]  # [N, D]
            zzb = (zb[:, :, None] * zb[:, None, :]).reshape(n, d * d)
            p3b = (ztb.transpose(0, 1) @ zzb).abs() * inv_n  # [D, D*D]
            p3b = p3b.masked_fill(~tri_mask, 0.0)
            t3 = p3b.topk(k=min(3, d * d), dim=1).values
            med3 = p3b.median(dim=1).values
            p3_max_list.append(t3[:, 0])
            p3_t3_exc_list.append((t3.mean(dim=1) - med3).clamp_min(0.0))
        p3_max = torch.stack(p3_max_list, dim=0)
        p3_t3_exc = torch.stack(p3_t3_exc_list, dim=0)
    else:
        p3_max = torch.zeros_like(c1)
        p3_t3_exc = torch.zeros_like(c1)

    p3_s = p3_max * sqrt_n
    p3_mu = p3_max.mean(dim=1, keepdim=True)
    p3_sd = p3_max.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    p3_z = ((p3_max - p3_mu) / p3_sd).clamp(-5.0, 10.0)
    n_trips = max(d * (d - 1) * (d - 2) / 6.0, 2.0)
    p3_ev = p3_s - math.sqrt(2.0 * math.log(n_trips))

    # Global label bias (broadcast to [B, D])
    y_bias = t.mean(dim=1, keepdim=True).abs().expand(b, d)

    feats = torch.stack(
        [
            c1,
            c1_s,
            c1_z,
            c1_ev,
            c1_rel,
            p2_max,
            p2_s,
            p2_z,
            p2_ev,
            p2_top2,
            p2_exc,
            p2_top2_exc,
            p3_max,
            p3_s,
            p3_z,
            p3_ev,
            p3_t3_exc,
            y_bias,
        ],
        dim=-1,
    )
    return feats


class EquivariantBlock(nn.Module):
    """Permutation-equivariant message passing block with mean+max global pooling."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.msg = nn.Sequential(
            nn.Linear(3 * width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.norm1(h)
        g_mean = z.mean(dim=1, keepdim=True).expand_as(z)
        g_max = z.amax(dim=1, keepdim=True).expand_as(z)
        h = h + self.msg(torch.cat((z, g_mean, g_max), dim=-1))
        h = h + self.ff(self.norm2(h))
        return h


class NovaScoutV2(nn.Module):
    """Variable-width permutation-equivariant dual-head Neural Scout."""

    def __init__(self, width: int = 96, depth: int = 3) -> None:
        super().__init__()
        self.width = int(width)
        self.depth = int(depth)
        self.in_proj = nn.Sequential(
            nn.Linear(N_WALSH_FEATURES, self.width),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(EquivariantBlock(self.width) for _ in range(self.depth))
        self.support_head = nn.Sequential(
            nn.LayerNorm(self.width),
            nn.Linear(self.width, 1),
        )
        self.null_head = nn.Sequential(
            nn.LayerNorm(2 * self.width),
            nn.Linear(2 * self.width, self.width),
            nn.SiLU(),
            nn.Linear(self.width, 1),
        )

    def forward_features(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(feats)
        for blk in self.blocks:
            h = blk(h)
        sup_logits = self.support_head(h).squeeze(-1)  # [B, D]
        g = torch.cat((h.mean(dim=1), h.amax(dim=1)), dim=-1)
        null_logit = self.null_head(g).squeeze(-1)  # [B]
        return sup_logits, null_logit

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = compute_walsh_features(x, y)
        return self.forward_features(feats)

    @torch.no_grad()
    def predict_scores(
        self,
        x_np: np.ndarray,
        y_np: np.ndarray,
        device: str | torch.device = "cpu",
    ) -> tuple[np.ndarray, float]:
        self.eval()
        dev = torch.device(device)
        xt = torch.from_numpy(np.asarray(x_np, dtype=np.float32))[None, ...].to(dev)
        yt = torch.from_numpy(np.asarray(y_np, dtype=np.float32))[None, ...].to(dev)
        sup_logits, null_logit = self.forward(xt, yt)
        scores = torch.sigmoid(sup_logits[0]).detach().cpu().numpy().astype(np.float64)
        p_null = float(torch.sigmoid(null_logit[0]).item())
        return scores, p_null


def mi16_select(x_np: np.ndarray, y_np: np.ndarray, k: int = 16) -> tuple[int, ...]:
    """Select top-`k` features strictly by exact 1-feature binary mutual information."""
    xi = np.asarray(x_np, dtype=np.intp)
    yi = np.asarray(y_np, dtype=np.intp)
    n, d = xi.shape
    kk = min(int(k), d)
    if n == 0:
        return tuple(range(kk))
    p_y1 = float(yi.sum()) / n
    p_y0 = 1.0 - p_y1
    scores = np.zeros(d, dtype=np.float64)
    for j in range(d):
        xj = xi[:, j]
        n1 = float(xj.sum())
        n0 = float(n - n1)
        if n1 == 0 or n0 == 0:
            continue
        p_x1 = n1 / n
        p_x0 = n0 / n
        n11 = float(((xj == 1) & (yi == 1)).sum())
        n10 = n1 - n11
        n01 = float(((xj == 0) & (yi == 1)).sum())
        n00 = n0 - n01
        mi = 0.0
        for pxy, px, py in (
            (n11 / n, p_x1, p_y1),
            (n10 / n, p_x1, p_y0),
            (n01 / n, p_x0, p_y1),
            (n00 / n, p_x0, p_y0),
        ):
            if pxy > 0.0 and px > 0.0 and py > 0.0:
                mi += pxy * math.log(pxy / (px * py))
        scores[j] = mi
    # Stable descending sort with deterministic column-index tie break
    order = np.argsort(-scores, kind="mergesort")[:kk]
    return tuple(int(c) for c in sorted(order.tolist()))


def select_top_k(scores: np.ndarray, k: int = 16) -> tuple[int, ...]:
    kk = min(int(k), len(scores))
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")[:kk]
    return tuple(int(c) for c in sorted(order.tolist()))


def neuro_bma_predict(
    scout: NovaScoutV2,
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    k: int = 16,
    device: str | torch.device = "cpu",
    cols: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Scout top-`k` variables from width `D`, then run exact System-2 `calibrated_meta_bma`."""
    xi = np.asarray(x, dtype=np.intp)
    yi = np.asarray(y, dtype=np.intp)
    scores, p_null_neural = scout.predict_scores(xi, yi, device=device)
    chosen = cols if cols is not None else select_top_k(scores, k=k)
    q_sub = None if q is None else np.asarray(q, dtype=np.intp)[:, chosen]
    res = calibrated_meta_bma(xi[:, chosen], yi, q_sub, use_retrieval=False)
    res["cols"] = chosen
    res["scores"] = scores
    res["p_null_neural"] = float(p_null_neural)
    return res


def _run_lifted_active_loop(
    selector_fn: Callable[[np.ndarray, np.ndarray], tuple[int, ...]],
    x_init: np.ndarray,
    y_init: np.ndarray,
    oracle_fn: Callable[[np.ndarray], int],
    q: np.ndarray | None,
    *,
    budget: int = 48,
    rescout_every: int = 24,
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
    gate_thresh: float = 0.50,
    cand_pool_size: int = 96,
    refresh_every: int = 4,
) -> dict[str, Any]:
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
    last_cols: tuple[int, ...] = ()

    while remaining > 0:
        bsz = min(int(rescout_every), remaining)
        cols = selector_fn(cur_x, cur_y)
        last_cols = cols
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
            # Fallback if subspace row collided repeatedly (practically impossible for D>=16)
            full = np.empty(d, dtype=np.intp)
            full[_col_arr] = sub_row
            if len(_non_arr) > 0:
                full[_non_arr] = rng.integers(0, 2, size=len(_non_arr), dtype=np.intp)
            yv = int(oracle_fn(full))
            _rows.append(full)
            _ys.append(yv)
            return yv

        # Prevent System-2 from picking sub-rows already in cur_x[:, cols] when d==k
        am = active_discover_meta(
            cur_x[:, cols],
            cur_y,
            _lifted_oracle,
            budget=bsz,
            null_prior=0.50,
            gate_thresh=gate_thresh,
            allow_repeat=False,
            cand_pool_size=cand_pool_size,
            refresh_every=refresh_every,
            use_retrieval=False,
            seed=int(seed) + round_idx * 13,
            exclude_rows=None,
        )
        round_idx += 1
        if new_full_rows:
            cur_x = np.vstack([cur_x, np.asarray(new_full_rows, dtype=np.intp)])
            cur_y = np.concatenate([cur_y, np.asarray(new_ys, dtype=np.intp)])
        n_got = len(new_ys)
        queries_used += n_got
        remaining -= n_got
        explore_steps += int(am["explore_steps"])
        eig_steps += int(am["eig_steps"])
        if n_got == 0:
            break

    final_cols = selector_fn(cur_x, cur_y)
    q_sub = None if q is None else np.asarray(q, dtype=np.intp)[:, final_cols]
    pred = calibrated_meta_bma(cur_x[:, final_cols], cur_y, q_sub, use_retrieval=False)
    pred["cols"] = final_cols
    pred["last_active_cols"] = last_cols
    pred["final_x"] = cur_x
    pred["final_y"] = cur_y
    pred["queries_used"] = queries_used
    pred["explore_steps"] = explore_steps
    pred["eig_steps"] = eig_steps
    return pred


def neuro_bma_active_discover(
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
    """Iterative neural re-scouting + lifted System-2 echo-safe EIG active discovery."""

    def _sel(cx: np.ndarray, cy: np.ndarray) -> tuple[int, ...]:
        sc, _ = scout.predict_scores(cx, cy, device=device)
        return select_top_k(sc, k=k)

    res = _run_lifted_active_loop(
        _sel,
        x_init,
        y_init,
        oracle_fn,
        q,
        budget=budget,
        rescout_every=rescout_every,
        seed=seed,
        exclude_rows=exclude_rows,
    )
    _, pn = scout.predict_scores(res["final_x"], res["final_y"], device=device)
    res["p_null_neural"] = float(pn)
    return res


def mi16_active_discover(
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
) -> dict[str, Any]:
    """Equal-budget baseline replacing neural scout with exact 1-feature MI ranking."""
    return _run_lifted_active_loop(
        lambda cx, cy: mi16_select(cx, cy, k=k),
        x_init,
        y_init,
        oracle_fn,
        q,
        budget=budget,
        rescout_every=rescout_every,
        seed=seed,
        exclude_rows=exclude_rows,
    )


@dataclass
class WideSkillSlot:
    """Single bounded slot in `WideSkillBank` holding a discovered 16-bit subspace."""

    slot_id: int
    label: str
    cols: tuple[int, ...]
    x_sub: np.ndarray
    y: np.ndarray
    log_marginal: float
    w_null: float
    last_used: int


class WideSkillBank:
    """Bounded LRU continual memory for arbitrary input width `D` (tested up to `D=64`)."""

    def __init__(
        self,
        *,
        max_slots: int = 4,
        tau_recall: float = 4.0,
        max_w_null_pool: float = 0.20,
        rollback_tau: float = 1.0,
        rollback_max_w_null: float = 0.25,
        null_prior: float = 0.50,
        abstain_thresh: float = 0.75,
        k: int = 16,
    ) -> None:
        if max_slots <= 0:
            raise ValueError(f"max_slots must be positive, got {max_slots!r}")
        self.max_slots = int(max_slots)
        self.tau_recall = float(tau_recall)
        self.max_w_null_pool = float(max_w_null_pool)
        self.rollback_tau = float(rollback_tau)
        self.rollback_max_w_null = float(rollback_max_w_null)
        self.null_prior = float(null_prior)
        self.abstain_thresh = float(abstain_thresh)
        self.k = int(k)
        self._slots: list[WideSkillSlot] = []
        self._next_id = 0
        self._clock = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    @property
    def slots(self) -> tuple[WideSkillSlot, ...]:
        return tuple(self._slots)

    def __len__(self) -> int:
        return len(self._slots)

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
        ct = tuple(int(c) for c in cols)
        x_sub = xf[:, ct].copy()
        stats = meta_hierarchical_bma(
            x_sub, ys, None, null_prior=self.null_prior, use_retrieval=False, return_components=True
        )
        if len(self._slots) >= self.max_slots:
            victim = min(
                range(len(self._slots)),
                key=lambda i: (self._slots[i].last_used, self._slots[i].slot_id),
            )
            self._slots.pop(victim)
        slot = WideSkillSlot(
            slot_id=self._next_id,
            label=label or f"wide_slot_{self._next_id}",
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

    def _slot_by_id(self, slot_id: int) -> WideSkillSlot | None:
        for s in self._slots:
            if s.slot_id == slot_id:
                return s
        return None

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
        best_any_bf = float("-inf")
        best_any_wn = 1.0
        best_elig: tuple[float, WideSkillSlot, np.ndarray, np.ndarray, float] | None = None

        for slot in self._slots:
            xc_sub = xc[:, slot.cols]
            r_cur = calibrated_meta_bma(
                xc_sub, yc, None,
                null_prior=self.null_prior, abstain_thresh=self.abstain_thresh,
                use_retrieval=False, return_components=True,
            )
            xp = np.vstack([slot.x_sub, xc_sub])
            yp = np.concatenate([slot.y, yc])
            rp = meta_hierarchical_bma(
                xp, yp, None,
                null_prior=self.null_prior, use_retrieval=False, return_components=True,
            )
            indep_ll = float(r_cur["log_marginal"]) + float(slot.log_marginal)
            wn_p = float(rp["w_null"])
            if naive_pool:
                bf = float(rp["log_marginal"]) - indep_ll
                ok = bf > float(naive_tau)
            else:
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
            pred = calibrated_meta_bma(
                xp, yp, q_sub,
                null_prior=self.null_prior, abstain_thresh=self.abstain_thresh,
                use_retrieval=False, return_components=True,
            )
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

        if scout is not None:
            pred = neuro_bma_predict(scout, xc, yc, q_full, k=self.k, device=device)
        else:
            cols = mi16_select(xc, yc, k=self.k)
            q_sub = None if q_full is None else np.asarray(q_full, dtype=np.intp)[:, cols]
            pred = calibrated_meta_bma(
                xc[:, cols], yc, q_sub,
                null_prior=self.null_prior, abstain_thresh=self.abstain_thresh,
                use_retrieval=False, return_components=True,
            )
            pred["cols"] = cols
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
        """Run matched `chunk_size`+`chunk_size` active episode with immediate/late recall & rollback."""
        ep_x = np.asarray(x_init, dtype=np.intp).copy()
        ep_y = np.asarray(y_init, dtype=np.intp).copy()
        d = ep_x.shape[1]
        rng = np.random.default_rng(int(seed))
        seen: set[bytes] = {row.astype(np.int8).tobytes() for row in ep_x}
        if exclude_rows is not None and len(exclude_rows) > 0:
            for row in np.asarray(exclude_rows, dtype=np.intp):
                seen.add(row.astype(np.int8).tobytes())

        rec0 = self.query_recall(
            ep_x, ep_y, q_full, scout=scout, device=device,
            naive_pool=naive_pool, naive_tau=naive_tau,
        )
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

            if active_slot is None and remaining > 0 and (not naive_pool):
                rec_mid = self.query_recall(ep_x, ep_y, None, scout=scout, device=device)
                if rec_mid["recalled"]:
                    late_recalled = True
                    active_slot = self._slot_by_id(int(rec_mid["slot_id"]))
                    best_bf = float(rec_mid["best_bf"])
                    pooled_w_null = float(rec_mid["pooled_w_null"])
            if n_got == 0:
                break

        # Bayesian rollback check at end of episode (skip only for naive_pool ablation)
        final_recalled = False
        slot_id = -1
        slot_label = ""
        if active_slot is not None:
            cols = active_slot.cols
            xp = np.vstack([active_slot.x_sub, ep_x[:, cols]])
            yp = np.concatenate([active_slot.y, ep_y])
            if not naive_pool:
                r_ep = calibrated_meta_bma(
                    ep_x[:, cols], ep_y, None,
                    null_prior=self.null_prior, abstain_thresh=self.abstain_thresh,
                    use_retrieval=False, return_components=True,
                )
                r_pool = meta_hierarchical_bma(
                    xp, yp, None,
                    null_prior=self.null_prior, use_retrieval=False, return_components=True,
                )
                verify_bf = float(r_pool["ll_struct"]) - (
                    float(r_ep["log_marginal"]) + float(active_slot.log_marginal)
                )
                wn_v = float(r_pool["w_null"])
                if (verify_bf <= self.rollback_tau) or (wn_v >= self.rollback_max_w_null):
                    rolled_back = True
                    final_recalled = False
                else:
                    final_recalled = True
            else:
                final_recalled = True

            if final_recalled:
                slot_id = int(active_slot.slot_id)
                slot_label = str(active_slot.label)
                q_sub = None if q_full is None else np.asarray(q_full, dtype=np.intp)[:, cols]
                final_pred = calibrated_meta_bma(
                    xp, yp, q_sub,
                    null_prior=self.null_prior, abstain_thresh=self.abstain_thresh,
                    use_retrieval=False, return_components=True,
                )
                final_pred["cols"] = cols
            else:
                final_pred = neuro_bma_predict(scout, ep_x, ep_y, q_full, k=self.k, device=device)
        else:
            final_pred = neuro_bma_predict(scout, ep_x, ep_y, q_full, k=self.k, device=device)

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


def save_scout(scout: NovaScoutV2, path: Any, meta: dict[str, Any] | None = None) -> None:
    torch.save(
        {
            "width": scout.width,
            "depth": scout.depth,
            "state_dict": scout.state_dict(),
            "meta": meta or {},
        },
        path,
    )


def load_scout(path: Any, device: str | torch.device = "cpu") -> NovaScoutV2:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = NovaScoutV2(width=int(ckpt["width"]), depth=int(ckpt["depth"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


def weighted_support_loss(
    sup_logits: torch.Tensor,
    null_logit: torch.Tensor,
    target_sup: torch.Tensor,
    target_null: torch.Tensor,
    *,
    pos_weight: float = 4.0,
) -> torch.Tensor:
    """Weighted BCE on soft System-2 support targets + BCE on epistemic `w_null`."""
    weights = 1.0 + (float(pos_weight) - 1.0) * target_sup
    l_sup = (F.binary_cross_entropy_with_logits(sup_logits, target_sup, reduction="none") * weights).mean()
    l_null = F.binary_cross_entropy_with_logits(null_logit, target_null)
    return l_sup + 0.5 * l_null


__all__ = [
    "HIGHER_WIDE_FAMILIES",
    "N_WALSH_FEATURES",
    "WIDE_FAMILIES",
    "NovaScoutV2",
    "WideSkillBank",
    "WideSkillSlot",
    "build_wide_world",
    "compute_walsh_features",
    "extract_system2_support",
    "load_scout",
    "mi16_active_discover",
    "mi16_select",
    "neuro_bma_active_discover",
    "neuro_bma_predict",
    "save_scout",
    "select_top_k",
    "weighted_support_loss",
]
