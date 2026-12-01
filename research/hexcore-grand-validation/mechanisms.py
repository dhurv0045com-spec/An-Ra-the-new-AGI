"""Composable initialization and continual-retention utilities.

These are explicit opt-in mechanisms. They do not claim retention unless the
caller records an anchor/Fisher/subspace or supplies replay examples.
"""
from __future__ import annotations

from collections import deque
from typing import Iterable, Optional

import torch
from torch import nn


def structural_initialize(module: nn.Module, mode: str = "orthogonal") -> nn.Module:
    """Apply reproducible variance-aware or orthogonal initialization in-place."""
    if mode not in {"orthogonal", "xavier"}:
        raise ValueError("mode must be 'orthogonal' or 'xavier'")
    for m in module.modules():
        if isinstance(m, nn.Linear):
            (nn.init.orthogonal_ if mode == "orthogonal" else nn.init.xavier_uniform_)(m.weight)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=m.embedding_dim ** -0.5)
            if m.padding_idx is not None: m.weight[m.padding_idx].zero_()
    return module


class EWC:
    """Diagonal Fisher EWC penalty; caller estimates Fisher on public data."""
    def __init__(self, model: nn.Module, fisher: dict[str, torch.Tensor], strength: float = 1.0):
        self.anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
        self.fisher = {n: fisher[n].detach().clone() for n in self.anchor if n in fisher}
        self.strength = float(strength)

    def penalty(self, model: nn.Module) -> torch.Tensor:
        params = dict(model.named_parameters())
        if not params: return torch.tensor(0.)
        terms = [self.fisher[n].to(p) * (p - self.anchor[n].to(p)).square() for n, p in params.items() if n in self.fisher]
        return self.strength * (0.5 * torch.stack([t.sum() for t in terms]).sum() if terms else next(iter(params.values())).new_zeros(()))


class FixedNullProjector:
    """Project selected parameter gradients off a supplied protected subspace."""
    def __init__(self, parameter: nn.Parameter, basis: torch.Tensor):
        if parameter.ndim != 2: raise ValueError("fixed-null projection requires a matrix parameter")
        if basis.ndim != 2 or basis.shape[0] != parameter.shape[1]:
            raise ValueError("basis must have shape [parameter columns, protected rank]")
        q, _ = torch.linalg.qr(basis.to(parameter), mode="reduced")
        self.q = q.detach()
        self.handle = parameter.register_hook(self._project)

    def _project(self, grad):
        q = self.q.to(grad)
        return grad - (grad @ q) @ q.T

    def close(self): self.handle.remove()


class MemorylessDSR:
    """Online covariance sketch and gradient protection with no replay/task IDs."""
    def __init__(self, parameter: nn.Parameter, rank: int = 8, decay: float = 0.99):
        if parameter.ndim != 2: raise ValueError("DSR requires a matrix parameter")
        self.parameter, self.rank, self.decay = parameter, min(rank, parameter.shape[1]), decay
        self.basis = parameter.new_zeros((parameter.shape[1], 0))
        self.handle = parameter.register_hook(self._project)

    def observe(self, activations: torch.Tensor):
        """Update protected column-space sketch from public hidden activations."""
        a = activations.detach().reshape(-1, activations.shape[-1]).to(self.parameter)
        if a.shape[-1] != self.parameter.shape[1]: raise ValueError("activation width does not match parameter input width")
        cov = a.T @ a / max(1, a.shape[0])
        if self.basis.numel(): cov = self.decay * (self.basis @ self.basis.T) + (1 - self.decay) * cov
        _, vec = torch.linalg.eigh(cov)
        q = vec[:, -self.rank:]
        self.basis, _ = torch.linalg.qr(q, mode="reduced")

    def _project(self, grad):
        if self.basis.numel() == 0: return grad
        q = self.basis.to(grad)
        return grad - (grad @ q) @ q.T

    def close(self): self.handle.remove()


class ReplayBuffer:
    """Bounded public-example reservoir with explicit sampling."""
    def __init__(self, capacity: int):
        if capacity <= 0: raise ValueError("capacity must be positive")
        self.capacity, self.items, self.seen = capacity, [], 0

    def add(self, item):
        self.seen += 1
        if len(self.items) < self.capacity: self.items.append(item)
        else:
            j = int(torch.randint(self.seen, ()).item())
            if j < self.capacity: self.items[j] = item

    def sample(self, count: int):
        if not self.items: raise ValueError("cannot sample an empty replay buffer")
        idx = torch.randperm(len(self.items))[:min(count, len(self.items))].tolist()
        return [self.items[i] for i in idx]
