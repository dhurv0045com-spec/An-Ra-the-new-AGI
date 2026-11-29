"""HEXCORE-PGC: Dual-Conservation Perron-Gauge Canonicalization, Muon, & AN-RA Layer.

Implements Theorem 5 (zero-retraining bilinear Rayleigh scale/sign canonicalization
and basis-free oblique Householder Klein-4 teleportation in arbitrary latent
dimension d >= n), Dual-Conservation regularizer, Newton-Schulz Muon optimizer,
and a reusable drop-in PyTorch HexCoreOperatorLayer for AN-RA.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentOpNet(nn.Module):
    """Overparameterized latent compositional operator network (d >= n)."""

    def __init__(
        self,
        state_size: int,
        alphabet_size: int,
        latent_dim: int = 64,
        fixed_ed: bool = False,
        init_std: float = 0.2,
    ) -> None:
        super().__init__()
        self.state_size = state_size
        self.alphabet_size = alphabet_size
        self.latent_dim = latent_dim
        self.fixed_ed = fixed_ed

        if fixed_ed:
            if latent_dim != state_size:
                raise ValueError("fixed_ed=True requires latent_dim == state_size")
            self.register_buffer("E_buf", torch.eye(state_size))
            self.register_buffer("D_buf", torch.eye(state_size))
        else:
            self.E_param = nn.Parameter(torch.randn(latent_dim, state_size) * (1.0 / math.sqrt(latent_dim)))
            self.D_param = nn.Parameter(torch.randn(state_size, latent_dim) * (1.0 / math.sqrt(latent_dim)))

        self.M = nn.Parameter(torch.randn(alphabet_size, latent_dim, latent_dim) * (init_std / math.sqrt(latent_dim)))

    @property
    def E(self) -> torch.Tensor:
        return self.E_buf if self.fixed_ed else self.E_param

    @property
    def D(self) -> torch.Tensor:
        return self.D_buf if self.fixed_ed else self.D_param

    def forward_word_batch(self, x_idx: torch.Tensor, word_ids: torch.Tensor) -> torch.Tensor:
        """Compute D M_{w_L} ... M_{w_1} E e_x for batch of same-length words."""
        # h: [B, d, 1]
        h = self.E[:, x_idx].t().unsqueeze(-1)
        seq_len = word_ids.size(1)
        for t in range(seq_len):
            mats = self.M[word_ids[:, t]]  # [B, d, d]
            h = torch.bmm(mats, h)
        return F.linear(h.squeeze(-1), self.D)

    def forward_obs_by_len(
        self, obs_by_len: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, float, float]:
        """Compute total MSE loss, exact argmax accuracy, and mean output L2 norm."""
        total_loss = torch.zeros((), device=self.M.device, dtype=self.M.dtype)
        total_count = 0
        correct = 0
        norm_sum = 0.0
        for _L, (xs, ws, ys) in obs_by_len.items():
            preds = self.forward_word_batch(xs, ws)
            targets = F.one_hot(ys, num_classes=self.state_size).to(preds.dtype)
            bsz = xs.size(0)
            total_loss = total_loss + 0.5 * ((preds - targets) ** 2).sum()
            total_count += bsz
            correct += int((preds.argmax(dim=-1) == ys).sum().item())
            norm_sum += float(preds.norm(dim=-1).sum().item())
        return (
            total_loss / max(1, total_count),
            correct / max(1, total_count),
            norm_sum / max(1, total_count),
        )


def dual_conservation_loss(model: LatentOpNet) -> torch.Tensor:
    """Enforce decoder/encoder mass conservation v_D^T M_a = v_D^T and v_D^T u_E = n."""
    v_D = model.D.sum(dim=0)  # [d]
    u_E = model.E.sum(dim=1)  # [d]
    n = float(model.state_size)
    vu = torch.dot(v_D, u_E)
    v_D_next = torch.einsum("d,kdc->kc", v_D, model.M)
    loss_m = ((v_D_next - v_D.unsqueeze(0)) ** 2).mean()
    loss_vu = ((vu - n) / n) ** 2
    return loss_m + loss_vu


def endomorphic_closure_loss(model: LatentOpNet) -> torch.Tensor:
    """Theorem 6B: Enforce D E = I_n and (I_d - E D) M_a E = 0 (subspace invariance)."""
    n = model.state_size
    d = model.latent_dim
    k = model.alphabet_size
    eye_n = torch.eye(n, device=model.M.device, dtype=model.M.dtype)
    eye_d = torch.eye(d, device=model.M.device, dtype=model.M.dtype)

    DE = model.D @ model.E
    loss_de = ((DE - eye_n) ** 2).sum() / float(n)

    I_minus_ED = eye_d - (model.E @ model.D)
    ME = torch.einsum("kdc,cn->kdn", model.M, model.E)
    leak = torch.einsum("ij,kjn->kin", I_minus_ED, ME)
    loss_inv = (leak ** 2).sum() / float(k * n)
    return loss_de + loss_inv


@torch.no_grad()
def subspace_leakage_norm(model: LatentOpNet) -> tuple[float, float]:
    """Measure ||D E - I_n||_F and max_a ||(I_d - E D) M_a E||_F (Theorem 6 metrics)."""
    n = model.state_size
    d = model.latent_dim
    eye_n = torch.eye(n, device=model.M.device, dtype=model.M.dtype)
    eye_d = torch.eye(d, device=model.M.device, dtype=model.M.dtype)
    de_err = float((model.D @ model.E - eye_n).norm().item())
    I_minus_ED = eye_d - (model.E @ model.D)
    ME = torch.einsum("kdc,cn->kdn", model.M, model.E)
    leak = torch.einsum("ij,kjn->kin", I_minus_ED, ME)
    max_leak = float(leak.flatten(1).norm(dim=1).max().item())
    return de_err, max_leak


@torch.no_grad()
def _eval_mse_no_grad(
    model: LatentOpNet, obs_by_len: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
) -> float:
    loss, _, _ = model.forward_obs_by_len(obs_by_len)
    return float(loss.item())


@torch.no_grad()
def _one_step_negativity(model: LatentOpNet) -> float:
    """Total squared negativity of one-step decoded operator predictions D M_a E."""
    neg = 0.0
    for a in range(model.alphabet_size):
        mat_1 = model.D @ model.M[a] @ model.E
        neg += float((torch.clamp(-mat_1, min=0.0) ** 2).sum().item())
    return neg


@torch.no_grad()
def canonicalize_pgc(
    model: LatentOpNet,
    train_obs_by_len: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    accept_tol: float = 0.05,
) -> dict[str, Any]:
    """Theorem 5: Zero-retraining Dual-Conservation Perron-Gauge Canonicalization.

    1. Extracts exact Rayleigh-quotient scale & global sign kappa_a = (v_D^T M_a u_E) / (v_D^T u_E)
       and rescales M_a <- M_a / kappa_a, D <- (n / (v_D^T u_E)) * D.
    2. Applies basis-free latent oblique Householder involution H_lat = 2 Pi_1 - I_d
       iff it preserves training loss (within accept_tol) AND strictly reduces
       one-step negativity (protecting irreversible monoids while curing reflected groups).
    """
    v_D = model.D.sum(dim=0)
    u_E = model.E.sum(dim=1)
    vu = float(torch.dot(v_D, u_E).item())
    if abs(vu) < 1e-8:
        return {"applied": False, "reason": "degenerate_vu", "vu": vu}

    kappas: list[float] = []
    for a in range(model.alphabet_size):
        num = float(torch.dot(v_D, model.M[a] @ u_E).item())
        kappa = num / vu
        kappas.append(round(kappa, 6))
        if abs(kappa) > 1e-8:
            model.M[a].div_(kappa)

    ed_scale = float(model.state_size) / vu
    if not model.fixed_ed:
        model.D_param.mul_(ed_scale)

    pre_mse = _eval_mse_no_grad(model, train_obs_by_len)
    pre_neg = _one_step_negativity(model)

    # Refresh conservation vectors after D rescaling
    v_D2 = model.D.sum(dim=0)
    u_E2 = model.E.sum(dim=1)
    vu2 = float(torch.dot(v_D2, u_E2).item())
    householder_applied = False
    post_mse = pre_mse
    post_neg = pre_neg

    if abs(vu2) > 1e-8:
        d = model.latent_dim
        pi1 = torch.outer(u_E2, v_D2) / vu2
        H_lat = 2.0 * pi1 - torch.eye(d, device=model.M.device, dtype=model.M.dtype)

        orig_M = model.M.data.clone()
        model.M.data.copy_(torch.einsum("ij,kjl->kil", H_lat, orig_M))
        ref_mse = _eval_mse_no_grad(model, train_obs_by_len)
        ref_neg = _one_step_negativity(model)

        if ref_mse <= pre_mse + accept_tol and ref_neg < pre_neg - 1e-6:
            householder_applied = True
            post_mse = ref_mse
            post_neg = ref_neg
        else:
            model.M.data.copy_(orig_M)

    return {
        "applied": True,
        "vu_pre": round(vu, 6),
        "ed_scale": round(ed_scale, 6),
        "kappas": kappas,
        "householder_applied": householder_applied,
        "pre_mse": round(pre_mse, 6),
        "post_mse": round(post_mse, 6),
        "pre_negativity": round(pre_neg, 6),
        "post_negativity": round(post_neg, 6),
    }


# ---------------------------------------------------------------------------
# Newton-Schulz Muon Optimizer (matches AN-RA training/anra_optimizer.py)
# ---------------------------------------------------------------------------

def _zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (standard Muon polar update)."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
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


class NewtonSchulzMuon(torch.optim.Optimizer):
    """Self-contained Muon optimizer for 2D/batched-2D operator matrices."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(mom).add_(g)
                update = g + mom * buf  # Nesterov lookahead

                if update.ndim >= 2:
                    # Apply 2D NS orthogonalization per matrix slice (supports [k, d, d] and [d, n])
                    orig_shape = update.shape
                    if update.ndim > 2:
                        flat = update.view(-1, orig_shape[-2], orig_shape[-1])
                        orth = torch.stack([_zeropower_via_newtonschulz5(m, steps=ns_steps) for m in flat], dim=0)
                        orth = orth.view(orig_shape)
                    else:
                        orth = _zeropower_via_newtonschulz5(update, steps=ns_steps)
                    scale = math.sqrt(max(1.0, orig_shape[-2] / orig_shape[-1]))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)
                else:
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr)
        return loss


# ---------------------------------------------------------------------------
# Drop-in AN-RA Reusable Latent Operator Block
# ---------------------------------------------------------------------------

class HexCoreOperatorLayer(nn.Module):
    """Drop-in associative latent operator transport block for AN-RA.

    Accepts a starting state embedding/index and a sequence of operator tokens
    (or soft router weights over k operators), composes them associatively in
    d-dimensional latent space, and supports zero-retraining PGC canonicalization.
    """

    def __init__(self, state_size: int, num_ops: int, latent_dim: int = 64) -> None:
        super().__init__()
        self.core = LatentOpNet(
            state_size=state_size,
            alphabet_size=num_ops,
            latent_dim=latent_dim,
            fixed_ed=False,
        )

    def forward(self, state_vec: torch.Tensor, op_probs: torch.Tensor) -> torch.Tensor:
        """Transport `state_vec` [B, n] through sequence of soft/hard ops `op_probs` [B, L, k]."""
        h = F.linear(state_vec, self.core.E).unsqueeze(-1)  # [B, d, 1]
        for t in range(op_probs.size(1)):
            # Blend operators according to op_probs[:, t, :]
            mats = torch.einsum("bk,kdc->bdc", op_probs[:, t, :], self.core.M)
            h = torch.bmm(mats, h)
        return F.linear(h.squeeze(-1), self.core.D)

    def canonicalize_pgc(
        self, train_obs_by_len: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> dict[str, Any]:
        return canonicalize_pgc(self.core, train_obs_by_len)

    def endomorphic_loss(self) -> torch.Tensor:
        return endomorphic_closure_loss(self.core)
