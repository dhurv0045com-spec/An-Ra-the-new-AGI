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


def _apply_spectral_guard(
    W: torch.Tensor,
    u_buf: torch.Tensor,
    max_spectral_norm: float,
) -> None:
    """In-place 1-step power-iteration spectral ceiling on a 2D or batched-2D tensor."""
    if W.ndim == 2:
        # u_buf: [out_dim]
        v = torch.mv(W.t(), u_buf)
        v_norm = v.norm() + 1e-12
        v = v / v_norm
        u_new = torch.mv(W, v)
        sigma = float(u_new.norm().item())
        if sigma > 1e-12:
            u_buf.copy_(u_new / sigma)
        if sigma > max_spectral_norm:
            W.mul_(max_spectral_norm / sigma)
    elif W.ndim > 2:
        flat = W.view(-1, W.size(-2), W.size(-1))
        for idx in range(flat.size(0)):
            _apply_spectral_guard(flat[idx], u_buf[idx], max_spectral_norm)


class HexCoreMuon(torch.optim.Optimizer):
    """Spectral-guarded Muon + AdamW hybrid optimizer (zero external dependencies)."""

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
        }
        super().__init__(params, defaults)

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

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("HexCoreMuon does not support sparse gradients")
                st = self.state[p]

                if use_stiefel_group and p.ndim >= 2 and p.size(-2) >= p.size(-1):
                    # Exact Riemannian Stiefel update + polar retraction for Stinespring-CPTP Kraus banks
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
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)

                    if max_spec is not None and max_spec > 0.0:
                        if "spec_u" not in st:
                            if p.ndim == 2:
                                u = torch.ones(p.size(0), device=p.device, dtype=p.dtype)
                                u = u / u.norm()
                            else:
                                batch_slices = int(p.numel() // (p.size(-2) * p.size(-1)))
                                u = torch.ones(batch_slices, p.size(-2), device=p.device, dtype=p.dtype)
                                u = u / u.norm(dim=-1, keepdim=True)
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

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-lr / bias_corr1)

        return loss
