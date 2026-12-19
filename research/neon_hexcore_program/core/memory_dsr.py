"""M21 Repaired MemorylessDSRLayerV2, New Invention N03 LowRankSubspaceDSR, and Continual Baselines."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _BaseSubspaceDSR(nn.Module):
    """Memoryless continual retention layer protecting real input/hidden right-nullspaces."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        logit_scale: float = 2.5,
        energy_ratio: float = 1e-5,
        abs_floor: float = 1e-6,
        max_rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.logit_scale = logit_scale
        self.energy_ratio = energy_ratio
        self.abs_floor = abs_floor
        self.max_rank = max_rank

        self.w1 = nn.Parameter(torch.empty(hidden_dim, in_dim))
        self.w2 = nn.Parameter(torch.empty(out_dim, hidden_dim))
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))
        # Flag so standard optimizer WD ignores DSR weights (only activity_gated_wd_step_ applies)
        self.w1.no_standard_wd = True  # type: ignore[attr-defined]
        self.w2.no_standard_wd = True  # type: ignore[attr-defined]

        self.register_buffer("q1", torch.empty(0, in_dim))
        self.register_buffer("q2", torch.empty(0, hidden_dim))
        self.register_buffer("w1_q1_anchor", torch.empty(hidden_dim, 0))
        self.register_buffer("w2_q2_anchor", torch.empty(out_dim, 0))
        self.register_buffer("hidden_act_ema", torch.zeros(hidden_dim))

        # Live forward buffers fixing Gen-B's token_embed.mean(1) subspace mismatch bug
        self._collect_activations: bool = False
        self._captured_x: List[torch.Tensor] = []
        self._captured_h: List[torch.Tensor] = []
        self.enable_grad_projection: bool = True

        self._install_hooks()

    def _install_hooks(self) -> None:
        def _hook_w1(grad: torch.Tensor) -> torch.Tensor:
            if not self.enable_grad_projection or self.q1.shape[0] == 0:
                return grad
            proj = torch.matmul(grad, self.q1.t())
            return grad - torch.matmul(proj, self.q1)

        def _hook_w2(grad: torch.Tensor) -> torch.Tensor:
            if not self.enable_grad_projection or self.q2.shape[0] == 0:
                return grad
            proj = torch.matmul(grad, self.q2.t())
            return grad - torch.matmul(proj, self.q2)

        self._h1 = self.w1.register_hook(_hook_w1)
        self._h2 = self.w2.register_hook(_hook_w2)

    def start_subspace_capture(self) -> None:
        self._captured_x.clear()
        self._captured_h.clear()
        self._collect_activations = True

    def stop_subspace_capture(self) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        self._collect_activations = False
        if not self._captured_x:
            return None, None
        x_cat = torch.cat(self._captured_x, dim=0)
        h_cat = torch.cat(self._captured_h, dim=0)
        self._captured_x.clear()
        self._captured_h.clear()
        return x_cat, h_cat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        pre = F.linear(x_flat, self.w1)
        h = F.leaky_relu(pre, negative_slope=0.1)
        h_dir = h / h.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        if self.training:
            with torch.no_grad():
                batch_act = h.detach().abs().mean(dim=0)
                if batch_act.shape[0] == self.hidden_act_ema.shape[0]:
                    self.hidden_act_ema.mul_(0.9).add_(batch_act, alpha=0.1)
            if self._collect_activations:
                self._captured_x.append(x_flat.detach().cpu())
                self._captured_h.append(h_dir.detach().cpu())

        logits = self.logit_scale * F.linear(h_dir, self.w2)
        return logits.view(*orig_shape, self.out_dim)

    def _update_basis(self, old_q: torch.Tensor, samples: torch.Tensor, ambient_dim: int) -> torch.Tensor:
        s = samples.to(old_q.device, dtype=torch.float32)
        if old_q.shape[0] > 0:
            s = s - torch.matmul(torch.matmul(s, old_q.t()), old_q)
        cov = torch.matmul(s.t(), s) / max(1, s.shape[0])
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals = evals[order]
        evecs = evecs[:, order]
        top_ev = float(evals[0].item()) if evals.numel() > 0 else 0.0
        thresh = max(self.abs_floor, self.energy_ratio * top_ev)
        keep = evals > thresh
        new_dirs = evecs[:, keep].t()
        merged = torch.cat([old_q, new_dirs], dim=0) if old_q.shape[0] > 0 else new_dirs
        if merged.shape[0] > 0:
            # Orthonormalize clean QR rows
            q_mat, _ = torch.linalg.qr(merged.t())
            merged = q_mat.t()[: min(merged.shape[0], ambient_dim)]
        if self.max_rank is not None and merged.shape[0] > self.max_rank:
            merged = merged[: self.max_rank]
        return merged

    @torch.no_grad()
    def consolidate_subspace(self, x_samples: Optional[torch.Tensor] = None) -> Dict[str, int]:
        """Consolidate true input & normalized hidden covariance directions."""
        if x_samples is not None:
            x_flat = x_samples.reshape(-1, self.in_dim).to(self.w1.device, dtype=self.w1.dtype)
            h = F.leaky_relu(F.linear(x_flat, self.w1), negative_slope=0.1)
            h_dir = h / h.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            x_flat, h_dir = self.stop_subspace_capture()
            if x_flat is None or h_dir is None:
                return {"rank_q1": int(self.q1.shape[0]), "rank_q2": int(self.q2.shape[0])}
            x_flat = x_flat.to(self.w1.device)
            h_dir = h_dir.to(self.w1.device)

        self.q1 = self._update_basis(self.q1, x_flat, self.in_dim)
        self.q2 = self._update_basis(self.q2, h_dir, self.hidden_dim)
        # Anchor current weights' projections onto (q1, q2) to neutralize anisotropic AdamW leakage (CE-30)
        self.w1_q1_anchor = torch.matmul(self.w1.data, self.q1.t()) if self.q1.shape[0] > 0 else torch.empty(self.hidden_dim, 0, device=self.w1.device)
        self.w2_q2_anchor = torch.matmul(self.w2.data, self.q2.t()) if self.q2.shape[0] > 0 else torch.empty(self.out_dim, 0, device=self.w2.device)
        return {"rank_q1": int(self.q1.shape[0]), "rank_q2": int(self.q2.shape[0]), "nullity_q2": int(self.hidden_dim - self.q2.shape[0])}

    @torch.no_grad()
    def enforce_nullspace_invariance_(self) -> None:
        """Project actual parameter update back into right-nullspace (fixes CE-30 AdamW coordinate scaling leakage)."""
        if self.q1.shape[0] > 0 and self.w1_q1_anchor.shape[1] == self.q1.shape[0]:
            cur1 = torch.matmul(self.w1.data, self.q1.t())
            self.w1.data.add_(torch.matmul(self.w1_q1_anchor - cur1, self.q1))
        if self.q2.shape[0] > 0 and self.w2_q2_anchor.shape[1] == self.q2.shape[0]:
            cur2 = torch.matmul(self.w2.data, self.q2.t())
            self.w2.data.add_(torch.matmul(self.w2_q2_anchor - cur2, self.q2))

    @torch.no_grad()
    def activity_gated_wd_step_(self, lr: float, weight_decay: float, act_eps: float = 1e-6) -> int:
        """Apply decoupled WD strictly on active units, projected orthogonal to (q1, q2) to protect nullspaces."""
        if weight_decay <= 0:
            return 0
        decayed = 0
        if self.w1.grad is not None:
            active_rows = self.w1.grad.abs().sum(dim=1) > act_eps
            if active_rows.any():
                dw1 = torch.zeros_like(self.w1)
                dw1[active_rows] = -lr * weight_decay * self.w1[active_rows]
                if self.q1.shape[0] > 0:
                    dw1 = dw1 - torch.matmul(torch.matmul(dw1, self.q1.t()), self.q1)
                self.w1.add_(dw1)
                decayed += int(active_rows.sum().item())
        if self.w2.grad is not None:
            active_cols = self.w2.grad.abs().sum(dim=0) > act_eps
            if active_cols.any():
                dw2 = torch.zeros_like(self.w2)
                dw2[:, active_cols] = -lr * weight_decay * self.w2[:, active_cols]
                if self.q2.shape[0] > 0:
                    dw2 = dw2 - torch.matmul(torch.matmul(dw2, self.q2.t()), self.q2)
                self.w2.add_(dw2)
        return decayed

    @torch.no_grad()
    def expand_and_register_(self, n_new_units: int, optimizer: Optional[torch.optim.Optimizer] = None) -> None:
        """CSE-FP-OSE width expansion preserving exact old outputs (zero new w2 columns) and optimizer links."""
        if n_new_units <= 0:
            return
        dev, dtype = self.w1.device, self.w1.dtype
        new_w1_rows = torch.empty(n_new_units, self.in_dim, device=dev, dtype=dtype)
        nn.init.kaiming_uniform_(new_w1_rows, a=math.sqrt(5))
        # Project expanded rows into q1 nullspace so old inputs yield 0 activation & keep ||h|| invariant!
        if self.q1.shape[0] > 0:
            new_w1_rows = new_w1_rows - torch.matmul(torch.matmul(new_w1_rows, self.q1.t()), self.q1)
        new_w2_cols = torch.zeros(self.out_dim, n_new_units, device=dev, dtype=dtype)

        old_w1, old_w2 = self.w1, self.w2
        cat_w1 = torch.cat([old_w1.data, new_w1_rows], dim=0)
        cat_w2 = torch.cat([old_w2.data, new_w2_cols], dim=1)

        # Pad protected hidden basis q2 with zero columns for the new orthogonal capacity
        if self.q2.shape[0] > 0:
            pad_q2 = torch.zeros(self.q2.shape[0], n_new_units, device=dev, dtype=self.q2.dtype)
            self.q2 = torch.cat([self.q2, pad_q2], dim=1)
        self.w1_q1_anchor = torch.matmul(cat_w1, self.q1.t()) if self.q1.shape[0] > 0 else torch.empty(cat_w1.shape[0], 0, device=dev, dtype=dtype)
        self.w2_q2_anchor = torch.matmul(cat_w2, self.q2.t()) if self.q2.shape[0] > 0 else torch.empty(self.out_dim, 0, device=dev, dtype=dtype)
        self.hidden_act_ema = torch.cat([self.hidden_act_ema, torch.zeros(n_new_units, device=dev, dtype=self.hidden_act_ema.dtype)], dim=0)
        self.hidden_dim += n_new_units

        self._h1.remove()
        self._h2.remove()
        new_p1 = nn.Parameter(cat_w1)
        new_p2 = nn.Parameter(cat_w2)
        new_p1.no_standard_wd = True  # type: ignore[attr-defined]
        new_p2.no_standard_wd = True  # type: ignore[attr-defined]
        self.w1 = new_p1
        self.w2 = new_p2
        self._install_hooks()

        if optimizer is not None:
            for group in optimizer.param_groups:
                for idx, param in enumerate(group["params"]):
                    if param is old_w1:
                        group["params"][idx] = new_p1
                    elif param is old_w2:
                        group["params"][idx] = new_p2


class MemorylessDSRLayerV2(_BaseSubspaceDSR):
    """Full-rank nullspace protection + live activation consolidation + activity-gated WD."""


class LowRankSubspaceDSR(_BaseSubspaceDSR):
    """New Invention N03: Bounded-rank spectral sketch DSR preventing width saturation on dense NLP features."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, max_rank: int = 32, **kwargs: Any) -> None:
        super().__init__(in_dim, hidden_dim, out_dim, max_rank=max_rank, **kwargs)


class EWCHelper:
    """Diagonal Fisher Elastic Weight Consolidation reference comparator."""

    def __init__(self, model: nn.Module, strength: float = 50.0) -> None:
        self.strength = strength
        self.snapshots: List[tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = []

    def consolidate(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> None:
        fisher: Dict[str, torch.Tensor] = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
        params: Dict[str, torch.Tensor] = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        model.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] = p.grad.detach().pow(2)
        self.snapshots.append((params, fisher))
        model.zero_grad(set_to_none=True)

    def penalty(self, model: nn.Module) -> torch.Tensor:
        if not self.snapshots:
            return torch.tensor(0.0, device=next(model.parameters()).device)
        loss = torch.tensor(0.0, device=next(model.parameters()).device)
        for params, fisher in self.snapshots:
            for n, p in model.named_parameters():
                if n in params:
                    loss = loss + 0.5 * self.strength * (fisher[n] * (p - params[n]).pow(2)).sum()
        return loss


class ReplayBuffer:
    """Explicit episodic replay comparator (for quantifying memoryless DSR vs replay trade-offs)."""

    def __init__(self, max_per_task: int = 128) -> None:
        self.max_per_task = max_per_task
        self.xs: List[torch.Tensor] = []
        self.ys: List[torch.Tensor] = []

    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.xs.append(x[: self.max_per_task].detach().cpu())
        self.ys.append(y[: self.max_per_task].detach().cpu())

    def sample(self, batch_size: int, device: torch.device) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if not self.xs:
            return None
        x_all = torch.cat(self.xs, dim=0)
        y_all = torch.cat(self.ys, dim=0)
        idx = torch.randint(0, x_all.shape[0], (min(batch_size, x_all.shape[0]),))
        return x_all[idx].to(device), y_all[idx].to(device)


class LoRAAdapterHead(nn.Module):
    """Rank-bounded LoRA adapter readout comparator."""

    def __init__(self, in_dim: int, out_dim: int, rank: int = 8) -> None:
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim)
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def freeze_base(self) -> None:
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.up(self.down(x))
