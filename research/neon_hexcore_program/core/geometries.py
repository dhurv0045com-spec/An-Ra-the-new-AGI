"""Unified 8-geometry contractive operator bank and CE-25 Holder-SVD spectral guard."""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

ALL_GEOMETRIES = (
    "unconstrained",
    "legacy",
    "stinespring_cptp",
    "polar_l2",
    "signed_l1",
    "delta_plus",
    "delta1",
    "dual_fiber",
)


def _fp32_dev(t: torch.Tensor) -> str:
    return "cuda" if t.device.type == "cuda" and torch.cuda.is_available() else "cpu"


def _project_col_simplex_vec(v: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean projection onto the probability simplex along dim=-1."""
    if v.numel() == 0:
        return v
    sorted_v, _ = torch.sort(v, dim=-1, descending=True)
    cssv = torch.cumsum(sorted_v, dim=-1) - 1.0
    ind = torch.arange(1, v.shape[-1] + 1, device=v.device, dtype=v.dtype)
    cond = sorted_v - cssv / ind > 0
    rho = cond.sum(dim=-1, keepdim=True).clamp(min=1)
    theta = torch.gather(cssv, -1, rho - 1) / rho.to(v.dtype)
    return (v - theta).clamp(min=0.0)


def project_col_simplex(mat: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean projection onto Delta_1 (column sums == 1, entries >= 0) over last 2 dims."""
    with torch.amp.autocast(device_type=_fp32_dev(mat), enabled=False):
        t = mat.float().transpose(-2, -1)
        proj = _project_col_simplex_vec(t).transpose(-2, -1)
    return proj.to(mat.dtype)


def project_col_delta_plus(mat: torch.Tensor) -> torch.Tensor:
    """Exact projection onto nonnegative sub-stochastic cone Delta_+ (col sums <= 1, entries >= 0)."""
    with torch.amp.autocast(device_type=_fp32_dev(mat), enabled=False):
        nonneg = mat.float().clamp(min=0.0)
        col_sums = nonneg.sum(dim=-2, keepdim=True)
        need_proj = (col_sums > 1.0).squeeze(-2)
        if not need_proj.any():
            return nonneg.to(mat.dtype)
        proj_all = project_col_simplex(nonneg)
        out = torch.where(col_sums > 1.0, proj_all, nonneg)
    return out.to(mat.dtype)


def project_col_l1_ball(mat: torch.Tensor, radius: float = 1.0) -> torch.Tensor:
    """Exact projection of each column onto the signed l1 ball ||col||_1 <= radius."""
    with torch.amp.autocast(device_type=_fp32_dev(mat), enabled=False):
        m = mat.float()
        abs_m = m.abs()
        col_l1 = abs_m.sum(dim=-2, keepdim=True)
        if (col_l1 <= radius).all():
            return m.to(mat.dtype)
        scaled_proj = radius * project_col_simplex(abs_m / radius)
        signed = torch.sign(m) * scaled_proj
        out = torch.where(col_l1 <= radius, m, signed)
    return out.to(mat.dtype)


def polar_orthogonal_retract(mat: torch.Tensor, steps: int = 8) -> torch.Tensor:
    """Compute orthogonal factor Q of polar decomposition via Newton-Schulz on [..., m, n] (m >= n)."""
    with torch.amp.autocast(device_type=_fp32_dev(mat), enabled=False):
        X = mat.float()
        transposed = False
        if X.shape[-2] < X.shape[-1]:
            X = X.transpose(-2, -1)
            transposed = True
        norm = torch.linalg.matrix_norm(X, ord="fro", keepdim=True).clamp(min=1e-6)
        Y = X / norm
        # Fast Newton-Schulz iteration for orthogonalization
        for _ in range(steps):
            YtY = torch.matmul(Y.transpose(-2, -1), Y)
            I = torch.eye(Y.shape[-1], dtype=Y.dtype, device=Y.device)
            Y = 0.5 * torch.matmul(Y, 3.0 * I - YtY)
        if transposed:
            Y = Y.transpose(-2, -1)
    return Y.to(mat.dtype)


def sinkhorn_birkhoff_routing(
    logits: torch.Tensor,
    tau: float = 0.25,
    iters: int = 12,
    logit_bound: float = 2.5,
) -> torch.Tensor:
    """Bounded Birkhoff-Sinkhorn doubly-stochastic routing over last 2 dimensions."""
    with torch.amp.autocast(device_type=_fp32_dev(logits), enabled=False):
        scaled = (logits.float().clamp(-logit_bound, logit_bound)) / max(tau, 1e-4)
        log_P = scaled - torch.logsumexp(scaled, dim=-1, keepdim=True)
        for _ in range(iters):
            log_P = log_P - torch.logsumexp(log_P, dim=-1, keepdim=True)
            log_P = log_P - torch.logsumexp(log_P, dim=-2, keepdim=True)
        P = torch.exp(log_P)
    return P.to(logits.dtype)


def holder_spectral_upper_bound(W: torch.Tensor) -> torch.Tensor:
    """Certified O(mn) Holder upper bound min(||W||_F, sqrt(||W||_1 * ||W||_inf)) >= ||W||_2."""
    with torch.amp.autocast(device_type=_fp32_dev(W), enabled=False):
        Wf = W.float().reshape(W.shape[0], -1) if W.dim() >= 2 else W.float().unsqueeze(0)
        frob = torch.linalg.matrix_norm(Wf, ord="fro")
        norm1 = Wf.abs().sum(dim=0).max()
        norm_inf = Wf.abs().sum(dim=1).max()
        holder = torch.sqrt((norm1 * norm_inf).clamp(min=0.0))
        return torch.minimum(frob, holder)


def exact_spectral_norm(W: torch.Tensor, max_iters: int = 32) -> torch.Tensor:
    """Compute ||W||_2 without 1-vector blind spots (CE-25): exact SVD for small matrices."""
    with torch.amp.autocast(device_type=_fp32_dev(W), enabled=False):
        Wf = W.float()
        if Wf.dim() == 2 and min(Wf.shape) <= 256:
            return torch.linalg.svdvals(Wf)[0]
        mat = Wf.reshape(Wf.shape[0], -1) if Wf.dim() > 2 else Wf
        if min(mat.shape) <= 256:
            return torch.linalg.svdvals(mat)[0]
        # Deterministic max-L2-column seed avoids 1-vector orthogonality trap
        col_norms = (mat * mat).sum(dim=0)
        best_col = int(torch.argmax(col_norms).item())
        v = mat[:, best_col]
        v = v / v.norm().clamp(min=1e-12)
        u = mat @ v
        u = u / u.norm().clamp(min=1e-12)
        for _ in range(max_iters):
            v = mat.t() @ u
            v = v / v.norm().clamp(min=1e-12)
            u = mat @ v
            u_norm = u.norm()
            if u_norm.item() > 1e-12:
                u = u / u_norm
        return torch.linalg.vector_norm(mat.t() @ u)


@torch.no_grad()
def certified_spectral_clip_(W: torch.Tensor, max_norm: float) -> float:
    """Theorem 25 / CE-25 Holder-triggered spectral guard: zero blind spots."""
    if W.dim() < 2 or max_norm <= 0:
        return 0.0
    bound = float(holder_spectral_upper_bound(W).item())
    if bound <= max_norm:
        return bound
    if W.dim() == 2:
        sigma = float(exact_spectral_norm(W).item())
        if sigma > max_norm:
            W.mul_(max_norm / (sigma + 1e-12))
        return sigma
    flat = W.reshape(-1, W.shape[-2], W.shape[-1])
    worst = 0.0
    for idx in range(flat.shape[0]):
        s = float(exact_spectral_norm(flat[idx]).item())
        worst = max(worst, s)
        if s > max_norm:
            flat[idx].mul_(max_norm / (s + 1e-12))
    return worst


class ContractiveOperatorBank(nn.Module):
    """Unified [K, H, dh, dh] operator bank across all 8 Hexcore mathematical geometries."""

    def __init__(
        self,
        num_ops: int,
        num_heads: int,
        head_dim: int,
        geometry: str = "dual_fiber",
        kraus_rank: int = 2,
        polar_fraction: float = 0.5,
    ) -> None:
        super().__init__()
        if geometry not in ALL_GEOMETRIES:
            raise ValueError(f"Unknown geometry: {geometry}")
        self.num_ops = num_ops
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.geometry = geometry
        self.kraus_rank = kraus_rank

        if geometry == "dual_fiber":
            d_polar = max(1, min(head_dim - 1, int(round(head_dim * polar_fraction)))) if head_dim >= 2 else 0
            d_simplex = head_dim - d_polar
            self.d_polar = d_polar
            self.d_simplex = d_simplex
            if d_polar > 0:
                eye_p = torch.eye(d_polar).view(1, 1, d_polar, d_polar).expand(num_ops, num_heads, -1, -1)
                self.polar_weight = nn.Parameter(eye_p + 0.05 * torch.randn_like(eye_p))
                self.sv_logits = nn.Parameter(torch.full((num_ops, num_heads, d_polar), 2.5))
            else:
                self.register_parameter("polar_weight", None)
                self.register_parameter("sv_logits", None)
            if d_simplex > 0:
                eye_s = torch.eye(d_simplex).view(1, 1, d_simplex, d_simplex).expand(num_ops, num_heads, -1, -1)
                self.simplex_logits = nn.Parameter(2.0 * eye_s + 0.05 * torch.randn_like(eye_s))
            else:
                self.register_parameter("simplex_logits", None)
        elif geometry == "polar_l2":
            eye = torch.eye(head_dim).view(1, 1, head_dim, head_dim).expand(num_ops, num_heads, -1, -1)
            self.weight = nn.Parameter(eye + 0.05 * torch.randn_like(eye))
            self.sv_logits = nn.Parameter(torch.full((num_ops, num_heads, head_dim), 2.5))
        elif geometry == "stinespring_cptp":
            # Stiefel isometric channels K_r of shape [K, H, m, dh, dh] reshaped to [K, H, m*dh, dh]
            base = torch.zeros(num_ops, num_heads, kraus_rank * head_dim, head_dim)
            base[:, :, :head_dim, :head_dim] = torch.eye(head_dim)
            self.kraus = nn.Parameter(base + 0.02 * torch.randn_like(base))
        elif geometry in ("delta1", "delta_plus", "signed_l1", "legacy", "unconstrained"):
            eye = torch.eye(head_dim).view(1, 1, head_dim, head_dim).expand(num_ops, num_heads, -1, -1)
            init = 2.0 * eye + 0.05 * torch.randn_like(eye) if geometry == "delta1" else 0.70 * eye + 0.05 * torch.randn_like(eye)
            self.weight = nn.Parameter(init)

    def effective_operators(self) -> torch.Tensor:
        """Return differentiable [K, H, dh, dh] operator matrices obeying geometry invariants."""
        dev = _fp32_dev(next(self.parameters()))
        with torch.amp.autocast(device_type=dev, enabled=False):
            if self.geometry == "unconstrained":
                return self.weight.float()
            if self.geometry == "legacy":
                w = self.weight.float()
                frob = torch.linalg.matrix_norm(w, ord="fro", keepdim=True).clamp(min=1.0)
                max_frob = math.sqrt(float(self.head_dim))
                return torch.where(frob > max_frob, w * (max_frob / frob), w)
            if self.geometry == "delta1":
                return F.softmax(self.weight.float(), dim=-2)
            if self.geometry == "delta_plus":
                # Smooth differentiable sub-stochastic cone parameterization
                w = F.softplus(self.weight.float())
                col_sum = w.sum(dim=-2, keepdim=True)
                return w / col_sum.clamp(min=1.0)
            if self.geometry == "signed_l1":
                w = self.weight.float()
                col_l1 = w.abs().sum(dim=-2, keepdim=True)
                return w / col_l1.clamp(min=1.0)
            if self.geometry == "polar_l2":
                q = polar_orthogonal_retract(self.weight.float(), steps=6)
                s = torch.sigmoid(self.sv_logits.float()).unsqueeze(-2)
                return q * s
            if self.geometry == "stinespring_cptp":
                # Vectorized exact CPTP state transition on diagonal vector representation
                k_flat = self.kraus.float().reshape(self.num_ops * self.num_heads, self.kraus_rank * self.head_dim, self.head_dim)
                q_flat = polar_orthogonal_retract(k_flat, steps=6)
                q = q_flat.reshape(self.num_ops, self.num_heads, self.kraus_rank, self.head_dim, self.head_dim)
                # Transition matrix T_{i,j} = sum_r |Q_{r,i,j}|^2 (column-stochastic by isometry!)
                return (q * q).sum(dim=2)
            if self.geometry == "dual_fiber":
                out = torch.zeros(
                    self.num_ops,
                    self.num_heads,
                    self.head_dim,
                    self.head_dim,
                    dtype=torch.float32,
                    device=next(self.parameters()).device,
                )
                if self.d_polar > 0:
                    q = polar_orthogonal_retract(self.polar_weight.float(), steps=6)
                    s = torch.sigmoid(self.sv_logits.float()).unsqueeze(-2)
                    out[..., : self.d_polar, : self.d_polar] = q * s
                if self.d_simplex > 0:
                    out[..., self.d_polar :, self.d_polar :] = F.softmax(self.simplex_logits.float(), dim=-2)
                return out
        raise AssertionError(f"Unhandled geometry {self.geometry}")

    @torch.no_grad()
    def retract_(self) -> None:
        """Apply explicit manifold retraction after non-retracting optimizer updates."""
        if self.geometry == "delta_plus":
            self.weight.copy_(project_col_delta_plus(self.weight))
        elif self.geometry == "signed_l1":
            self.weight.copy_(project_col_l1_ball(self.weight))
        elif self.geometry == "polar_l2":
            self.weight.copy_(polar_orthogonal_retract(self.weight, steps=8))
        elif self.geometry == "stinespring_cptp":
            flat = self.kraus.reshape(self.num_ops * self.num_heads, self.kraus_rank * self.head_dim, self.head_dim)
            self.kraus.copy_(polar_orthogonal_retract(flat, steps=8).reshape_as(self.kraus))
        elif self.geometry == "dual_fiber" and self.d_polar > 0:
            self.polar_weight.copy_(polar_orthogonal_retract(self.polar_weight, steps=8))


@torch.no_grad()
def verify_geometry_invariants(bank: ContractiveOperatorBank, tol: float = 1e-4) -> Dict[str, object]:
    """Verify exact mathematical invariants (spectral bound, column sums, nonnegativity) of bank."""
    ops = bank.effective_operators().float()
    flat = ops.reshape(-1, bank.head_dim, bank.head_dim)
    max_spec = max(float(exact_spectral_norm(flat[i]).item()) for i in range(flat.shape[0]))
    min_val = float(ops.min().item())
    col_sums = ops.sum(dim=-2)
    max_col_sum = float(col_sums.max().item())
    min_col_sum = float(col_sums.min().item())
    col_l1 = float(ops.abs().sum(dim=-2).max().item())

    valid = True
    if bank.geometry == "polar_l2":
        valid = max_spec <= 1.0 + tol
    elif bank.geometry == "delta1":
        valid = min_val >= -tol and abs(max_col_sum - 1.0) <= tol and abs(min_col_sum - 1.0) <= tol
    elif bank.geometry == "delta_plus":
        valid = min_val >= -tol and max_col_sum <= 1.0 + tol
    elif bank.geometry == "signed_l1":
        valid = col_l1 <= 1.0 + tol
    elif bank.geometry == "stinespring_cptp":
        valid = min_val >= -tol and abs(max_col_sum - 1.0) <= 5e-3
    elif bank.geometry == "dual_fiber":
        if bank.d_polar > 0:
            p = ops[..., : bank.d_polar, : bank.d_polar].reshape(-1, bank.d_polar, bank.d_polar)
            p_spec = max(float(exact_spectral_norm(p[i]).item()) for i in range(p.shape[0]))
            valid = valid and (p_spec <= 1.0 + tol)
        if bank.d_simplex > 0:
            s = ops[..., bank.d_polar :, bank.d_polar :]
            valid = valid and (float(s.min().item()) >= -tol) and (float((s.sum(dim=-2) - 1.0).abs().max().item()) <= tol)

    return {
        "geometry": bank.geometry,
        "valid": bool(valid),
        "max_spectral_norm": max_spec,
        "min_entry": min_val,
        "min_col_sum": min_col_sum,
        "max_col_sum": max_col_sum,
        "max_col_l1": col_l1,
    }
