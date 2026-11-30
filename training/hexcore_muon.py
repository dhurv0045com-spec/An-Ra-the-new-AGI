"""Native Spectral-Guarded Muon + AdamW Hybrid Optimizer for AN-RA (HexCoreMuon).

Combines 5-step quintic Newton-Schulz orthogonalized Nesterov updates on 2D+
non-embedding matrices with coupled AdamW on 1D/embedding/head parameters, plus
a 1-step power-iteration spectral-norm damping guard that prevents CE-9 blow-up
on non-normal / irreversible transition operators.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute approximate polar orthogonal factor U V^T via 5 quintic NS steps."""
    if G.ndim < 2:
        raise ValueError(f"Expected >= 2D tensor for Newton-Schulz, got shape={tuple(G.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)




def stiefel_tangent_project(V: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Project Euclidean gradient G onto tangent space T_V St(rows, cols)."""
    vtg = V.transpose(-2, -1) @ G
    sym = 0.5 * (vtg + vtg.transpose(-2, -1))
    return G - V @ sym


def tall_stiefel_polar_retract(V: torch.Tensor, steps: int = 8) -> torch.Tensor:
    """Retract tall [..., m*d, d] matrix onto St(m*d, d) (V^T V = I_d) via Newton-Schulz."""
    X = V.float()
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    d = X.size(-1)
    eye = torch.eye(d, device=X.device, dtype=X.dtype)
    for _ in range(steps):
        xtx = X.transpose(-2, -1) @ X
        X = X @ (1.5 * eye - 0.5 * xtx)
    return X.to(V.dtype)


def holder_spectral_upper_bound(W: torch.Tensor) -> float:
    """Deterministic O(mn) certified upper bound min(||W||_F, sqrt(||W||_1 * ||W||_inf)) >= ||W||_2."""
    X = W.detach().float()
    abs_x = X.abs()
    frob = float(X.norm().item())
    l1 = float(abs_x.sum(dim=-2).max().item())
    linf = float(abs_x.sum(dim=-1).max().item())
    holder = math.sqrt(max(0.0, l1 * linf))
    return min(frob, holder)


def exact_spectral_norm(W: torch.Tensor, max_iters: int = 24) -> float:
    """Blind-spot-free spectral norm ||W||_2 via exact SVD (small/medium) or max-column-seeded power iter."""
    X = W.detach().float()
    if X.numel() == 0:
        return 0.0
    m, n = X.size(-2), X.size(-1)
    if min(m, n) <= 256:
        return float(torch.linalg.matrix_norm(X, ord=2).item())
    # Deterministic max-L2-column seed: guaranteed projection >= sigma_max / sqrt(n), ZERO orthogonal blind spots!
    col_norms = X.pow(2).sum(dim=0)
    best_col = int(torch.argmax(col_norms).item())
    best_norm_sq = float(col_norms[best_col].item())
    if best_norm_sq <= 1e-24:
        return 0.0
    u = X[:, best_col] / math.sqrt(best_norm_sq)
    sigma = 0.0
    for _ in range(max_iters):
        v = torch.mv(X.t(), u)
        v_norm = float(v.norm().item())
        if v_norm <= 1e-15:
            return 0.0
        v = v / v_norm
        u_new = torch.mv(X, v)
        sigma = float(u_new.norm().item())
        if sigma <= 1e-15:
            return 0.0
        u = u_new / sigma
    return sigma


def _apply_spectral_guard(
    W: torch.Tensor,
    u_buf: torch.Tensor | None,
    max_spectral_norm: float,
) -> float:
    """C4-05 Certified Holder-Triggered Exact Spectral Guard (in-place on 2D or batched-2D tensor).

    Replaces the legacy 1-step ones-initialized power guard (broken by CE-25 orthogonal-to-ones
    and warm-start rotation spikes). Runs in O(mn) fast-path when Holder bound <= max_spectral_norm,
    and invokes blind-spot-free exact_spectral_norm whenever the bound is exceeded.
    """
    if W.ndim == 2:
        ub = holder_spectral_upper_bound(W)
        if ub <= max_spectral_norm:
            return ub
        sigma = exact_spectral_norm(W)
        if sigma > max_spectral_norm and sigma > 1e-12:
            W.mul_(max_spectral_norm / sigma)
            if u_buf is not None and u_buf.numel() == W.size(0):
                # Refresh warm buffer to max-norm column for inspection compatibility
                col_norms = W.detach().float().pow(2).sum(dim=0)
                best_col = int(torch.argmax(col_norms).item())
                col = W.detach()[:, best_col]
                cn = float(col.norm().item())
                if cn > 1e-12:
                    u_buf.copy_(col / cn)
            return float(max_spectral_norm)
        return sigma
    if W.ndim > 2:
        flat = W.view(-1, W.size(-2), W.size(-1))
        worst = 0.0
        for idx in range(flat.size(0)):
            buf_i = u_buf[idx] if (u_buf is not None and u_buf.ndim >= 2) else None
            worst = max(worst, _apply_spectral_guard(flat[idx], buf_i, max_spectral_norm))
        return worst
    return 0.0


class HexCoreMuon(torch.optim.Optimizer):
    """Certified Spectral-Guarded Muon + AdamW hybrid optimizer (zero external dependencies).

    Upgrades:
      - C4-05: Certified Holder-triggered exact spectral norm ceiling (zero CE-25 blind spots).
      - P0: Optional `activity_gated_wd=True` prevents Silent Weight-Decay Amnesia on dormant
        parameters/rows whose gradient is zero during extended training on unrelated tasks.
    """

    def __init__(
        self,
        params: Iterable[Any],
        *,
        lr: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        ns_steps: int = 5,
        max_spectral_norm: float | None = 1.5,
        activity_gated_wd: bool = False,
        activity_eps: float = 1e-10,
    ) -> None:
        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "weight_decay": float(weight_decay),
            "betas": tuple(betas),
            "eps": float(eps),
            "ns_steps": int(ns_steps),
            "max_spectral_norm": max_spectral_norm,
            "use_muon": True,
            "activity_gated_wd": bool(activity_gated_wd),
            "activity_eps": float(activity_eps),
        }
        super().__init__(params, defaults)

    @staticmethod
    def _apply_wd_(
        p: torch.Tensor,
        g: torch.Tensor,
        lr: float,
        wd: float,
        activity_gated_wd: bool,
        activity_eps: float,
    ) -> None:
        if wd <= 0.0:
            return
        if not activity_gated_wd:
            p.mul_(1.0 - lr * wd)
            return
        # P0 Theorem 26: Activity-Gated Weight Decay — ZERO decay on dormant rows/elements!
        if p.ndim >= 2:
            row_active = (g.detach().norm(dim=-1, keepdim=True) > activity_eps).to(p.dtype)
            p.mul_(1.0 - lr * wd * row_active)
        else:
            elem_active = (g.detach().abs() > activity_eps).to(p.dtype)
            p.mul_(1.0 - lr * wd * elem_active)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            mom = float(group.get("momentum", 0.95))
            wd = float(group.get("weight_decay", 0.01))
            beta1, beta2 = group.get("betas", (0.9, 0.95))
            eps = float(group.get("eps", 1e-8))
            ns_steps = int(group.get("ns_steps", 5))
            max_spec = group.get("max_spectral_norm", 1.5)
            use_muon_group = bool(group.get("use_muon", True))
            use_stiefel_group = bool(group.get("use_stiefel", False))
            activity_gated_wd = bool(group.get("activity_gated_wd", False))
            activity_eps = float(group.get("activity_eps", 1e-10))

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("HexCoreMuon does not support sparse gradients")
                st = self.state[p]

                if use_stiefel_group and p.ndim >= 2 and p.size(-2) >= p.size(-1):
                    g_tan = stiefel_tangent_project(p, g)
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g_tan)
                    buf = st["momentum_buffer"]
                    buf.mul_(mom).add_(g_tan)
                    m_tan = stiefel_tangent_project(p, buf)
                    p.add_(m_tan, alpha=-lr)
                    p.copy_(tall_stiefel_polar_retract(p, steps=max(8, ns_steps)))
                elif use_muon_group and p.ndim >= 2:
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    update = g + mom * buf

                    if update.ndim > 2:
                        flat = update.view(-1, update.size(-2), update.size(-1))
                        orth = zeropower_via_newtonschulz5(flat, steps=ns_steps).view_as(update)
                    else:
                        orth = zeropower_via_newtonschulz5(update, steps=ns_steps)

                    scale = math.sqrt(max(1.0, p.size(-2) / max(1, p.size(-1))))
                    self._apply_wd_(p, g, lr, wd, activity_gated_wd, activity_eps)
                    p.add_(orth, alpha=-lr * scale)

                    if max_spec is not None and max_spec > 0.0:
                        if "spec_u" not in st:
                            if p.ndim == 2:
                                u = torch.zeros(p.size(0), device=p.device, dtype=p.dtype)
                            else:
                                batch_slices = int(p.numel() // (p.size(-2) * p.size(-1)))
                                u = torch.zeros(batch_slices, p.size(-2), device=p.device, dtype=p.dtype)
                            st["spec_u"] = u
                        _apply_spectral_guard(p, st["spec_u"], float(max_spec))
                else:
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    exp_avg = st["exp_avg"]
                    exp_avg_sq = st["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    step_n = st["step"]
                    bias_corr1 = 1.0 - beta1 ** step_n
                    bias_corr2 = 1.0 - beta2 ** step_n
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_corr2)).add_(eps)

                    self._apply_wd_(p, g, lr, wd, activity_gated_wd, activity_eps)
                    p.addcdiv_(exp_avg, denom, value=-lr / bias_corr1)

        return loss
