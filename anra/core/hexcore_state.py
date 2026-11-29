"""HEXCORE Endomorphic State-Transport Block for AN-RA CausalTransformerV2.

Implements token-conditioned associative state routing inside a biorthogonal
endomorphic subspace (E_in, D_out) with dual mass-conservation regularization,
spectral stability bounds, recurrent KV-compatible state caching, and
zero-retraining Perron-Gauge Canonicalization (PGC).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class HexCoreStateBlock(nn.Module):
    """Associative endomorphic operator-transport residual block."""

    def __init__(
        self,
        n_embd: int,
        state_dim: int = 32,
        num_ops: int = 8,
    ) -> None:
        super().__init__()
        self.n_embd = int(n_embd)
        self.state_dim = int(state_dim)
        self.num_ops = int(num_ops)

        scale_ed = 1.0 / math.sqrt(max(1, self.state_dim))
        self.e_in = nn.Linear(self.n_embd, self.state_dim, bias=False)
        self.d_out = nn.Linear(self.state_dim, self.n_embd, bias=False)
        nn.init.normal_(self.e_in.weight, mean=0.0, std=scale_ed)
        nn.init.normal_(self.d_out.weight, mean=0.0, std=scale_ed)

        eye_r = torch.eye(self.state_dim).unsqueeze(0).repeat(self.num_ops, 1, 1)
        noise = torch.randn(self.num_ops, self.state_dim, self.state_dim) * 0.05
        self.op_bank = nn.Parameter(eye_r + noise)

        self.router = nn.Linear(self.n_embd, self.num_ops, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

        self.gate = nn.Linear(self.n_embd, 2)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

        self.out_scale = nn.Parameter(torch.tensor(0.1))
        self._cache_enabled: bool = False
        self._state_cache: torch.Tensor | None = None

    def enable_state_cache(self) -> None:
        self._cache_enabled = True
        self._state_cache = None

    def disable_state_cache(self) -> None:
        self._cache_enabled = False
        self._state_cache = None

    def clear_state_cache(self) -> None:
        self._state_cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transport token stream x [B, T, d] through associative latent operators."""
        bsz, seq_len, _ = x.shape
        device, dtype = x.device, x.dtype

        if (
            self._cache_enabled
            and self._state_cache is not None
            and self._state_cache.size(0) == bsz
            and seq_len == 1
        ):
            s = self._state_cache.to(device=device, dtype=dtype)
        else:
            s = torch.zeros(bsz, self.state_dim, device=device, dtype=dtype)

        weights = F.softmax(self.router(x), dim=-1)  # [B, T, K]
        gates = torch.sigmoid(self.gate(x))  # [B, T, 2]
        driven = self.e_in(x)  # [B, T, r]

        states: list[torch.Tensor] = []
        for t in range(seq_len):
            w_t = weights[:, t, :]  # [B, K]
            m_t = torch.einsum("bk,kij->bij", w_t, self.op_bank)  # [B, r, r]
            alpha_t = gates[:, t, 0:1]
            beta_t = gates[:, t, 1:2]
            transported = torch.bmm(m_t, s.unsqueeze(-1)).squeeze(-1)
            s = (1.0 - alpha_t) * s + alpha_t * transported + beta_t * driven[:, t, :]
            states.append(s)

        if self._cache_enabled:
            self._state_cache = s.detach()

        stacked = torch.stack(states, dim=1)  # [B, T, r]
        return x + self.out_scale * self.d_out(stacked)

    def aux_loss(self) -> torch.Tensor:
        """Biorthogonal endomorphic closure + mass conservation + spectral bound."""
        device, dtype = self.op_bank.device, self.op_bank.dtype
        r = self.state_dim
        eye_r = torch.eye(r, device=device, dtype=dtype)

        # e_in.weight is [r, d], d_out.weight is [d, r] -> product is [r, r]
        de = self.e_in.weight @ self.d_out.weight
        loss_de = ((de - eye_r) ** 2).mean()

        ones = torch.ones(r, device=device, dtype=dtype)
        col_sums = torch.einsum("i,kij->kj", ones, self.op_bank)
        loss_cons = ((col_sums - ones.unsqueeze(0)) ** 2).mean()

        frob_per_dim = (self.op_bank ** 2).sum(dim=(-2, -1)) / float(r)
        loss_spec = torch.clamp(frob_per_dim - 1.0, min=0.0).mean()

        return loss_de + 0.5 * loss_cons + 0.25 * loss_spec

    @torch.no_grad()
    def canonicalize_pgc(self) -> dict[str, Any]:
        """Zero-retraining Rayleigh conservation normalization of operator bank."""
        r = self.state_dim
        ones = torch.ones(r, device=self.op_bank.device, dtype=self.op_bank.dtype)
        kappas: list[float] = []
        adjusted = 0
        for j in range(self.num_ops):
            kappa = float((ones @ self.op_bank[j] @ ones).item() / float(r))
            kappas.append(round(kappa, 6))
            if abs(kappa) > 1e-4:
                self.op_bank.data[j].div_(kappa)
                adjusted += 1
        return {
            "num_ops": self.num_ops,
            "adjusted_ops": adjusted,
            "kappas": kappas,
        }


def health_check() -> dict[str, Any]:
    """Subsystem health probe for AN-RA unified trainer."""
    blk = HexCoreStateBlock(n_embd=32, state_dim=8, num_ops=4)
    x = torch.zeros(1, 4, 32)
    y = blk(x)
    loss = blk.aux_loss()
    ok = y.shape == x.shape and bool(torch.isfinite(loss).item())
    return {"status": "ok" if ok else "error", "state_dim": 8, "num_ops": 4}
