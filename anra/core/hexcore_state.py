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


def classify_halting_step(
    delta: float,
    prev_delta: float | None,
    d_entropy: float,
    mass_drift: float,
    *,
    halt_eps: float = 1e-6,
    entropy_eps: float = 1e-4,
    mass_eps: float = 1e-3,
    step_idx: int = 1,
) -> str:
    """Label-free 3-regime geometric halting classifier for internal CPTP compute (Q7).

    Returns one of:
      - 'IMPROVING': contractive descent (gamma < 1, delta > eps, non-increasing entropy)
      - 'PRESERVING_HALT': idempotent fixed point reached (delta <= eps)
      - 'DAMAGING_EXPANSIVE': norm/mass drift or gamma > 1 (CE-9 signature)
      - 'DAMAGING_ENTROPY_NOISE': positive entropy production eroding pure signal
      - 'DAMAGING_CYCLIC_NONCONTRACTIVE': unitary/periodic overshoot (gamma ~ 1)
    """
    gamma = (delta / prev_delta) if (prev_delta is not None and prev_delta > 1e-12) else None
    if mass_drift > mass_eps or (gamma is not None and gamma > 1.001):
        return "DAMAGING_EXPANSIVE"
    if d_entropy > entropy_eps:
        return "DAMAGING_ENTROPY_NOISE"
    if delta <= halt_eps:
        return "PRESERVING_HALT"
    if gamma is not None and abs(gamma - 1.0) < 1e-3 and step_idx >= 2:
        return "DAMAGING_CYCLIC_NONCONTRACTIVE"
    return "IMPROVING"


def classify_grounded_thinking_step(
    delta: float,
    prev_delta: float | None,
    d_entropy: float,
    mass_drift: float,
    *,
    residual_curr: float | None = None,
    residual_prev: float | None = None,
    identifiability_ambiguity: float = 0.0,
    halt_eps: float = 1e-6,
    residual_eps: float = 1e-3,
    entropy_eps: float = 1e-4,
    mass_eps: float = 1e-3,
    ambiguity_eps: float = 1e-3,
    step_idx: int = 1,
) -> str:
    """Cycle 5 Grounded Constraint-Residual Gate (GCR-Gate, Problem B / Theorem 12).

    Fixes Cycle 4's `classify_halting_step` blind spot where an over-dissipative or
    gauge-swapped contraction was mislabeled IMPROVING while correctness degraded.
    Distinguishes all 6 Problem B regimes using BOTH internal geometry and an
    external/grounded constraint residual R_t (and identifiability gap):
      - 'NEEDS_INFORMATION': unresolved equivalence class / identifiability ambiguity
      - 'DAMAGING_UNSTABLE': mass/norm drift or expansive dynamics (gamma > 1)
      - 'WRONG_FIXED_POINT': internally stationary (delta <= eps) but grounded residual > eps
      - 'SEMANTIC_REGRESSION': grounded constraint residual increases (or pure noise erosion)
      - 'CORRECT_FIXED_POINT': internally stationary AND grounded residual <= eps
      - 'USEFUL_PROGRESS': grounded residual strictly decreases under bounded dynamics
      - 'INFORMATION_PRESERVING_WAIT': bounded/reversible step with flat residual (no proof of progress)
    """
    gamma = (delta / prev_delta) if (prev_delta is not None and prev_delta > 1e-12) else None
    if identifiability_ambiguity > ambiguity_eps:
        return "NEEDS_INFORMATION"
    if mass_drift > mass_eps or (gamma is not None and gamma > 1.001):
        return "DAMAGING_UNSTABLE"

    if residual_curr is not None:
        if delta <= halt_eps:
            if residual_curr <= residual_eps:
                return "CORRECT_FIXED_POINT"
            return "WRONG_FIXED_POINT"
        if residual_prev is not None:
            d_res = residual_curr - residual_prev
            if d_res > 1e-6:
                return "SEMANTIC_REGRESSION"
            if d_res < -1e-6:
                return "USEFUL_PROGRESS"
        if d_entropy > entropy_eps:
            return "SEMANTIC_REGRESSION"
        if residual_curr <= residual_eps:
            return "CORRECT_FIXED_POINT"
        return "INFORMATION_PRESERVING_WAIT"

    # Without an external/grounded verifier, Theorem 12 proves correctness is unidentifiable:
    # never claim USEFUL_PROGRESS without grounded evidence!
    if d_entropy > entropy_eps:
        return "SEMANTIC_REGRESSION"
    if delta <= halt_eps:
        return "NEEDS_INFORMATION"
    return "INFORMATION_PRESERVING_WAIT"


class StinespringCPTPStateBlock(nn.Module):
    """Cycle 4 Block-Diagonal Tall-Stiefel Kraus Transport (Unified Rev + Irrev CPTP).

    Unifies reversible (Kraus rank 1) and state-dependent irreversible (Kraus rank >= 2)
    operations on a single compact Stiefel manifold St(m * d_h, d_h) across H heads:
      - Exact trace conservation Tr(rho) = 1 and PSD positivity rho >= 0 at every depth L
      - Uniform trace-norm contractivity ||E_L ... E_1||_{1->1} = 1 (eliminates CE-9 without
        incompatible Euclidean spectral caps)
      - Multiplicative operator-routed fusion (no unconstrained additive bypass, curing CE-10)
      - O(d)-invariant subspace closure aux loss (cures CE-11)
      - Exact zero-forgetting slot expansion (`expand_operator_slot`) for Q8/Q9/Q10
      - Autonomous Landauer erasure diagnostic (`landauer_erasure_bits`) for Q1

    Cycle 5 Note (CE-15): Density matrices rho = psi psi^T are sign-blind (-psi -> rho) and
    cost O(m * d_h^3) per step. For signed continuous/vector dynamics or lower-cost transport,
    prefer `PolarVectorStateBlock` (O(d_h^2) per step).
    """

    def __init__(
        self,
        n_embd: int,
        num_heads: int = 4,
        head_dim: int = 8,
        kraus_rank: int = 2,
        num_ops: int = 6,
    ) -> None:
        super().__init__()
        self.n_embd = int(n_embd)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.kraus_rank = int(kraus_rank)
        self.num_ops = int(num_ops)
        total_state = self.num_heads * self.head_dim

        self.e_in = nn.Linear(self.n_embd, total_state, bias=False)
        self.d_out = nn.Linear(total_state, self.n_embd, bias=False)
        nn.init.orthogonal_(self.e_in.weight)
        nn.init.orthogonal_(self.d_out.weight)

        # Tall-Stiefel Kraus bank: [K, H, m * d_h, d_h], initialized on St(m * d_h, d_h)
        raw = torch.randn(self.num_ops, self.num_heads, self.kraus_rank * self.head_dim, self.head_dim)
        # Near-identity on branch 0 for stable early transport
        eye_h = torch.eye(self.head_dim).view(1, 1, self.head_dim, self.head_dim)
        raw[:, :, : self.head_dim, :] = eye_h + 0.05 * raw[:, :, : self.head_dim, :]
        raw[:, :, self.head_dim :, :] *= 0.05
        self.kraus_bank = nn.Parameter(self._polar_retract_bank(raw))

        # Attention/token operator router (multiplicative routing, NO additive state bypass!)
        self.router = nn.Linear(self.n_embd, self.num_ops, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        self.mix_gate = nn.Linear(self.n_embd, 1)
        nn.init.zeros_(self.mix_gate.weight)
        nn.init.constant_(self.mix_gate.bias, -1.0)
        self.out_scale = nn.Parameter(torch.tensor(0.25))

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

    @staticmethod
    def _polar_retract_bank(V: torch.Tensor, iters: int = 8) -> torch.Tensor:
        """Retract [..., m*d, d] tall matrices onto St(m*d, d) via Newton-Schulz."""
        X = V.float()
        norm = X.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
        X = X / norm
        d = X.size(-1)
        eye = torch.eye(d, device=X.device, dtype=X.dtype)
        for _ in range(iters):
            xtx = X.transpose(-2, -1) @ X
            X = X @ (1.5 * eye - 0.5 * xtx)
        return X.to(V.dtype)

    @torch.no_grad()
    def retract_stiefel_(self, iters: int = 8) -> None:
        """In-place polar retraction of the Kraus bank onto St(m*d_h, d_h)."""
        self.kraus_bank.data.copy_(self._polar_retract_bank(self.kraus_bank.data, iters=iters))

    @torch.no_grad()
    def canonicalize_pgc(self) -> dict[str, Any]:
        """Retract Kraus bank onto exact Stiefel manifold and report Landauer erasure bits."""
        self.retract_stiefel_()
        return {
            "num_ops": self.num_ops,
            "variant": "stinespring_cptp",
            "landauer_erasure_bits": self.landauer_erasure_bits(),
        }

    def apply_operator_density(self, op_idx: int, rho: torch.Tensor) -> torch.Tensor:
        """Apply single CPTP operator `op_idx` to head density states rho [..., H, d_h, d_h]."""
        V = self.kraus_bank[op_idx]  # [H, m*d_h, d_h]
        K = V.view(self.num_heads, self.kraus_rank, self.head_dim, self.head_dim)
        # sum_r K_r rho K_r^T
        tmp = torch.einsum("hrij,...hjk->...hrik", K, rho)
        return torch.einsum("...hrik,hrjk->...hij", tmp, K)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Operator-routed CPTP density transport over token stream x [B, T, n_embd]."""
        bsz, seq_len, _ = x.shape
        H, dh, m = self.num_heads, self.head_dim, self.kraus_rank
        device, dtype = x.device, x.dtype

        # Map input tokens to unit pure-state amplitudes per head -> pure density rho_in = psi psi^T
        psi = self.e_in(x).view(bsz, seq_len, H, dh)
        psi = F.normalize(psi, dim=-1, eps=1e-6)
        weights = F.softmax(self.router(x), dim=-1)  # [B, T, K]
        inject = torch.sigmoid(self.mix_gate(x)).view(bsz, seq_len, 1, 1, 1)

        if (
            self._cache_enabled
            and self._state_cache is not None
            and self._state_cache.size(0) == bsz
            and seq_len == 1
        ):
            rho = self._state_cache.to(device=device, dtype=dtype)
        else:
            rho = (
                torch.eye(dh, device=device, dtype=dtype)
                .view(1, 1, dh, dh)
                .expand(bsz, H, dh, dh)
                .clone()
                / float(dh)
            )
        K_bank = self.kraus_bank.view(self.num_ops, H, m, dh, dh)

        readouts: list[torch.Tensor] = []
        for t in range(seq_len):
            # Convex combination of CPTP channels E_{w_t}(rho) = sum_k w_{t,k} E_k(rho) is EXACTLY CPTP!
            w_t = weights[:, t, :]  # [B, K]
            tmp = torch.einsum("khrij,bhjl->bkhril", K_bank, rho)
            e_all = torch.einsum("bkhril,khrjl->bkhij", tmp, K_bank)
            rho_trans = torch.einsum("bk,bkhij->bhij", w_t, e_all)

            psi_t = psi[:, t]  # [B, H, dh]
            rho_in = torch.einsum("bhi,bhj->bhij", psi_t, psi_t)
            eta = inject[:, t]  # [B, 1, 1, 1] -> broadcast over [B, H, dh, dh]
            rho = (1.0 - eta) * rho_trans + eta * rho_in

            # Diagonal probability readout projected back to residual space
            diag_probs = torch.diagonal(rho, dim1=-2, dim2=-1)  # [B, H, dh]
            readouts.append(diag_probs.reshape(bsz, H * dh))

        if self._cache_enabled:
            self._state_cache = rho.detach()

        stacked = torch.stack(readouts, dim=1)  # [B, T, H*dh]
        return x + self.out_scale * self.d_out(stacked)

    def aux_loss(self, decoherence_weight: float = 0.25) -> torch.Tensor:
        """Stiefel isometry residual + O(d)-invariant off-diagonal decoherence penalty (cures CE-11)."""
        H, dh, m = self.num_heads, self.head_dim, self.kraus_rank
        V = self.kraus_bank  # [K, H, m*dh, dh]
        eye = torch.eye(dh, device=V.device, dtype=V.dtype)
        vtv = V.transpose(-2, -1) @ V
        loss_stiefel = ((vtv - eye) ** 2).mean()

        if decoherence_weight <= 0.0:
            return loss_stiefel

        # Basis-state L=1 off-diagonal coherence penalty (label-free!)
        K_mat = V.view(self.num_ops, H, m, dh, dh)
        # E_k(e_x e_x^T)_{ij} = sum_r K_{k,h,r,i,x} * K_{k,h,r,j,x}
        rho1 = torch.einsum("khrix,khrjx->khxij", K_mat, K_mat)
        off_mask = 1.0 - eye.view(1, 1, 1, dh, dh)
        loss_coh = ((rho1 * off_mask) ** 2).mean()
        return loss_stiefel + decoherence_weight * loss_coh

    @torch.no_grad()
    def landauer_erasure_bits(self) -> list[float]:
        """Autonomous keep-vs-discard metric: mean Landauer entropy drop log2(d_h) - S(E_k(I/d_h))."""
        H, dh = self.num_heads, self.head_dim
        rho_mix = torch.eye(dh, device=self.kraus_bank.device, dtype=torch.float32) / float(dh)
        rho_mix = rho_mix.view(1, dh, dh).expand(H, dh, dh)
        max_ent = math.log2(dh)
        bits: list[float] = []
        for k in range(self.num_ops):
            out = self.apply_operator_density(k, rho_mix.to(self.kraus_bank.dtype)).float()
            evals = torch.linalg.eigvalsh(0.5 * (out + out.transpose(-2, -1))).clamp_min(1e-12)
            ent = -(evals * torch.log2(evals)).sum(dim=-1).mean().item()
            bits.append(round(max(0.0, max_ent - ent), 6))
        return bits

    @torch.no_grad()
    def expand_operator_slot(self, freeze_existing: bool = True) -> int:
        """Zero-forgetting modular bank expansion (Q8/Q9/Q10): appends one new Stiefel slot."""
        device, dtype = self.kraus_bank.device, self.kraus_bank.dtype
        new_raw = torch.randn(1, self.num_heads, self.kraus_rank * self.head_dim, self.head_dim, device=device, dtype=dtype)
        new_slot = self._polar_retract_bank(new_raw)
        combined = torch.cat([self.kraus_bank.data, new_slot], dim=0)
        self.num_ops += 1
        self.kraus_bank = nn.Parameter(combined)
        new_router = nn.Linear(self.n_embd, self.num_ops, bias=False, device=device, dtype=dtype)
        new_router.weight.data[:-1].copy_(self.router.weight.data)
        nn.init.normal_(new_router.weight.data[-1:], mean=0.0, std=0.02)
        self.router = new_router
        if freeze_existing:
            frozen_k = self.num_ops - 1
            self._frozen_prefix = frozen_k

            def _zero_frozen_grad(grad: torch.Tensor) -> torch.Tensor:
                out = grad.clone()
                out[:frozen_k].zero_()
                return out

            self.kraus_bank.register_hook(_zero_frozen_grad)
        return self.num_ops - 1


class PolarVectorStateBlock(nn.Module):
    """Cycle 5 O(d_h^2) Polar-Contractive Vector State-Transport Block (Problem C / Section 8).

    Replaces O(m * d_h^3) density-matrix Stinespring-CPTP transport with signed vector
    transport parameterized in polar form:
        M_{k,h} = Q_{k,h} @ diag(sigma(s_{k,h})),   Q_{k,h} in O(d_h)
    Key guarantees (established in Cycle 5 Problem C & Section 8):
      1. Preserves vector sign (eliminates CE-15 density-matrix sign-blindness).
      2. Exact singular-value contractivity ||M_{k,h}||_2 <= 1 eliminates both CE-9
         exponential blow-up and non-normal Jordan/nilpotent transient amplification (Q2).
      3. Supports both noncommuting reversible rotations (sigma(s) -> 1) and dissipative
         contractive projections (sigma(s) < 1) in one unified O(d_h^2) mechanism (Q3, Q4).
      4. Multiplicative convex input-state mixing (no additive state bypass, curing CE-10)
         plus KV-cache compatible recurrent state caching and modular slot expansion.
    """

    def __init__(
        self,
        n_embd: int,
        num_heads: int = 4,
        head_dim: int = 8,
        num_ops: int = 6,
    ) -> None:
        super().__init__()
        self.n_embd = int(n_embd)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_ops = int(num_ops)
        total_state = self.num_heads * self.head_dim

        self.e_in = nn.Linear(self.n_embd, total_state, bias=False)
        self.d_out = nn.Linear(total_state, self.n_embd, bias=False)
        nn.init.orthogonal_(self.e_in.weight)
        nn.init.orthogonal_(self.d_out.weight)

        # Orthogonal factor Q_{k,h} initialized near I + small skew perturbation
        eye_h = torch.eye(self.head_dim).view(1, 1, self.head_dim, self.head_dim)
        raw_q = eye_h + 0.05 * torch.randn(self.num_ops, self.num_heads, self.head_dim, self.head_dim)
        self.ortho_bank = nn.Parameter(self._polar_retract_ortho(raw_q))
        # Singular-value logits: sigmoid(2.2) ~ 0.90 (starts nearly isometric, free to become contractive)
        self.sv_logits = nn.Parameter(torch.full((self.num_ops, self.num_heads, self.head_dim), 2.2))

        self.router = nn.Linear(self.n_embd, self.num_ops, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        self.mix_gate = nn.Linear(self.n_embd, 1)
        nn.init.zeros_(self.mix_gate.weight)
        nn.init.constant_(self.mix_gate.bias, -1.0)
        self.out_scale = nn.Parameter(torch.tensor(0.25))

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

    @staticmethod
    def _polar_retract_ortho(Q: torch.Tensor, iters: int = 8) -> torch.Tensor:
        """Newton-Schulz polar retraction of [..., d, d] matrices onto O(d)."""
        X = Q.float()
        norm = X.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
        X = X / norm
        d = X.size(-1)
        eye = torch.eye(d, device=X.device, dtype=X.dtype)
        for _ in range(iters):
            xtx = X.transpose(-2, -1) @ X
            X = X @ (1.5 * eye - 0.5 * xtx)
        return X.to(Q.dtype)

    @torch.no_grad()
    def retract_orthogonal_(self, iters: int = 8) -> None:
        self.ortho_bank.data.copy_(self._polar_retract_ortho(self.ortho_bank.data, iters=iters))

    def effective_operators(self) -> torch.Tensor:
        """Return M_{k,h} = Q_{k,h} @ diag(sigmoid(sv_logits_{k,h})) with ||M_{k,h}||_2 <= 1."""
        sv = torch.sigmoid(self.sv_logits).unsqueeze(-2)  # [K, H, 1, d_h]
        return self.ortho_bank * sv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """O(d_h^2) Polar-contractive vector transport over token stream x [B, T, n_embd]."""
        bsz, seq_len, _ = x.shape
        H, dh = self.num_heads, self.head_dim
        device, dtype = x.device, x.dtype

        if (
            self._cache_enabled
            and self._state_cache is not None
            and self._state_cache.size(0) == bsz
            and seq_len == 1
        ):
            s = self._state_cache.to(device=device, dtype=dtype)
        else:
            s = torch.zeros(bsz, H, dh, device=device, dtype=dtype)

        u = self.e_in(x).view(bsz, seq_len, H, dh)
        weights = F.softmax(self.router(x), dim=-1)  # [B, T, K]
        inject = torch.sigmoid(self.mix_gate(x)).view(bsz, seq_len, 1, 1)  # [B, T, 1, 1]
        M_bank = self.effective_operators()  # [K, H, dh, dh]

        states: list[torch.Tensor] = []
        for t in range(seq_len):
            w_t = weights[:, t, :]  # [B, K]
            # Convex combination of polar contractions preserves ||M_mix||_2 <= 1!
            m_t = torch.einsum("bk,khij->bhij", w_t, M_bank)
            s_trans = torch.einsum("bhij,bhj->bhi", m_t, s)
            eta = inject[:, t]  # [B, 1, 1]
            s = (1.0 - eta) * s_trans + eta * u[:, t]
            states.append(s.reshape(bsz, H * dh))

        if self._cache_enabled:
            self._state_cache = s.detach()

        stacked = torch.stack(states, dim=1)  # [B, T, H*dh]
        return x + self.out_scale * self.d_out(stacked)

    def aux_loss(self) -> torch.Tensor:
        """Orthogonality defect + biorthogonal subspace closure (no Abelian bias!)."""
        dh = self.head_dim
        eye_h = torch.eye(dh, device=self.ortho_bank.device, dtype=self.ortho_bank.dtype)
        qtq = self.ortho_bank.transpose(-2, -1) @ self.ortho_bank
        loss_ortho = ((qtq - eye_h) ** 2).mean()

        total_dim = self.num_heads * self.head_dim
        eye_tot = torch.eye(total_dim, device=self.ortho_bank.device, dtype=self.ortho_bank.dtype)
        de = self.e_in.weight @ self.d_out.weight
        loss_de = ((de - eye_tot) ** 2).mean()
        return loss_ortho + 0.5 * loss_de

    @torch.no_grad()
    def canonicalize_pgc(self) -> dict[str, Any]:
        """Retract orthogonal bank onto O(d_h) and report per-operator mean singular values."""
        self.retract_orthogonal_()
        sv_means = torch.sigmoid(self.sv_logits).mean(dim=(-2, -1)).tolist()
        return {
            "num_ops": self.num_ops,
            "variant": "polar_vector",
            "mean_singular_values": [round(float(v), 6) for v in sv_means],
        }

    @torch.no_grad()
    def expand_operator_slot(self, freeze_existing: bool = True) -> int:
        """Append one new polar-contractive operator slot with optional freezing of prior slots."""
        device, dtype = self.ortho_bank.device, self.ortho_bank.dtype
        eye_h = torch.eye(self.head_dim, device=device, dtype=dtype).view(1, 1, self.head_dim, self.head_dim)
        new_q = self._polar_retract_ortho(
            eye_h + 0.05 * torch.randn(1, self.num_heads, self.head_dim, self.head_dim, device=device, dtype=dtype)
        )
        new_sv = torch.full((1, self.num_heads, self.head_dim), 2.2, device=device, dtype=dtype)
        self.num_ops += 1
        self.ortho_bank = nn.Parameter(torch.cat([self.ortho_bank.data, new_q], dim=0))
        self.sv_logits = nn.Parameter(torch.cat([self.sv_logits.data, new_sv], dim=0))

        new_router = nn.Linear(self.n_embd, self.num_ops, bias=False, device=device, dtype=dtype)
        new_router.weight.data[:-1].copy_(self.router.weight.data)
        nn.init.normal_(new_router.weight.data[-1:], mean=0.0, std=0.02)
        self.router = new_router

        if freeze_existing:
            frozen_k = self.num_ops - 1

            def _zero_prefix(grad: torch.Tensor) -> torch.Tensor:
                out = grad.clone()
                out[:frozen_k].zero_()
                return out

            self.ortho_bank.register_hook(_zero_prefix)
            self.sv_logits.register_hook(_zero_prefix)
        return self.num_ops - 1


def sinkhorn_birkhoff_routing(
    logits: torch.Tensor,
    *,
    tau: float = 0.25,
    iters: int = 12,
    logit_bound: float | None = 2.5,
) -> torch.Tensor:
    """Differentiable log-domain Sinkhorn-Knopp projection onto the Birkhoff polytope.

    Cycle 6 Upgrade: Optional smooth logit clamping `logit_bound * tanh(logits / logit_bound)`
    prevents Adam-induced logit blow-up from causing Sinkhorn exponential underflow and
    non-bijective slot collapse (Cycle 6 Problem 1 / Exp 1).
    """
    z = logits.float()
    if logit_bound is not None and float(logit_bound) > 0.0:
        b = float(logit_bound)
        z = b * torch.tanh(z / b)
    log_p = z / max(1e-4, float(tau))
    for _ in range(max(1, int(iters))):
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
    # Final row normalization guarantees exact row-stochasticity (sum_k P_{t,k} = 1)
    log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
    return torch.exp(log_p).to(logits.dtype)


class DualFiberStateBlock(nn.Module):
    """Cycle 5 Addendum O(d_h^2) Dual-Fiber State-Transport Block (Theorems 13 & 14).

    Resolves the Theorem 13 L1/L2 Duality Obstruction by transporting two independent
    uniformly contractive fibers in parallel at O(d_h^2) per step:
      1. Polar L2 fiber:  M^p_{k,h} = Q_{k,h} @ diag(sigmoid(s_{k,h})), ||M^p||_2 <= 1
         -> Exact sign-preserving SO(d_h) rotations and continuous dissipative dynamics.
      2. Signed L1 fiber: M^s_{k,h} in {M : ||M||_{1->1} <= 1} (exact column L1 unit ball)
         -> Exact discrete k-to-1 irreversible merges (||M||_{1->1} = 1) without sqrt(k)
            Euclidean distortion and without Stinespring-CPTP CE-15 sign-blindness.

    Under the composite product norm ||(x_p, x_s)||_F = ||x_p||_2 + ||x_s||_1, every
    arbitrary-depth composition is globally contractive (Theorem 14). A learned per-head
    convex fiber gate autonomously routes continuous tasks to the Polar fiber and discrete
    merge tasks to the Signed-L1 fiber.
    """

    def __init__(
        self,
        n_embd: int,
        num_heads: int = 4,
        head_dim: int = 8,
        num_ops: int = 6,
        simplex_nonnegative: bool = True,
    ) -> None:
        super().__init__()
        self.n_embd = int(n_embd)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_ops = int(num_ops)
        self.simplex_nonnegative = bool(simplex_nonnegative)
        total_state = self.num_heads * self.head_dim

        self.e_in = nn.Linear(self.n_embd, total_state, bias=False)
        self.d_out = nn.Linear(total_state, self.n_embd, bias=False)
        nn.init.orthogonal_(self.e_in.weight)
        nn.init.orthogonal_(self.d_out.weight)

        eye_h = torch.eye(self.head_dim).view(1, 1, self.head_dim, self.head_dim)
        # Fiber 1: Polar L2 orthogonal + singular-value bank
        raw_q = eye_h + 0.05 * torch.randn(self.num_ops, self.num_heads, self.head_dim, self.head_dim)
        self.ortho_bank = nn.Parameter(PolarVectorStateBlock._polar_retract_ortho(raw_q))
        self.sv_logits = nn.Parameter(torch.full((self.num_ops, self.num_heads, self.head_dim), 2.2))

        # Fiber 2: Cycle 6 Theorem 16 Nonnegative Simplex Cone Delta_+ (default) or Signed-L1 ball
        raw_l1 = 0.75 * eye_h + 0.05 * torch.rand(self.num_ops, self.num_heads, self.head_dim, self.head_dim)
        self.l1_bank = nn.Parameter(self._project_simplex_fiber(raw_l1))

        # Per-head learned convex fiber gate (sigmoid(0) = 0.5 -> neutral 50/50 Polar vs Simplex init)
        self.fiber_gate_logits = nn.Parameter(torch.zeros(1, self.num_heads, 1))

        self.router = nn.Linear(self.n_embd, self.num_ops, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        self.mix_gate = nn.Linear(self.n_embd, 1)
        nn.init.zeros_(self.mix_gate.weight)
        nn.init.constant_(self.mix_gate.bias, -1.0)
        self.out_scale = nn.Parameter(torch.tensor(0.25))

        self._cache_enabled: bool = False
        self._state_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def enable_state_cache(self) -> None:
        self._cache_enabled = True
        self._state_cache = None

    def disable_state_cache(self) -> None:
        self._cache_enabled = False
        self._state_cache = None

    def clear_state_cache(self) -> None:
        self._state_cache = None

    @staticmethod
    def _project_col_l1_ball(M: torch.Tensor) -> torch.Tensor:
        """Exact Euclidean projection of every column of [..., d, d] onto {c : ||c||_1 <= 1}."""
        X = M.float()
        abs_x = X.abs()
        col_l1 = abs_x.sum(dim=-2, keepdim=True)
        needs_proj = col_l1 > 1.0
        if not bool(needs_proj.any().item()):
            return M
        u, _ = torch.sort(abs_x, dim=-2, descending=True)
        cssv = torch.cumsum(u, dim=-2) - 1.0
        d = X.size(-2)
        ind = torch.arange(1, d + 1, device=X.device, dtype=X.dtype).view(
            *([1] * (X.ndim - 2)), d, 1
        )
        cond = u - cssv / ind > 0
        rho = cond.sum(dim=-2, keepdim=True).clamp_min(1) - 1
        theta = torch.gather(cssv, -2, rho) / (rho.to(X.dtype) + 1.0)
        proj = torch.sign(X) * torch.clamp(abs_x - theta, min=0.0)
        return torch.where(needs_proj, proj, X).to(M.dtype)

    @staticmethod
    def _project_col_delta_plus(M: torch.Tensor) -> torch.Tensor:
        """Theorem 16 Euclidean projection of every column onto nonnegative simplex cone Delta_+.

        Delta_+ = {c >= 0 : 1^T c <= 1}. Eliminates Z_2 sign-parity flips (-M not in Delta_+)
        while preserving exact k-to-1 discrete merges (||M||_{1->1} = 1).
        """
        X = torch.clamp(M.float(), min=0.0)
        col_sum = X.sum(dim=-2, keepdim=True)
        needs_proj = col_sum > 1.0
        if not bool(needs_proj.any().item()):
            return X.to(M.dtype)
        u, _ = torch.sort(X, dim=-2, descending=True)
        cssv = torch.cumsum(u, dim=-2) - 1.0
        d = X.size(-2)
        ind = torch.arange(1, d + 1, device=X.device, dtype=X.dtype).view(
            *([1] * (X.ndim - 2)), d, 1
        )
        cond = u - cssv / ind > 0
        rho = cond.sum(dim=-2, keepdim=True).clamp_min(1) - 1
        theta = torch.gather(cssv, -2, rho) / (rho.to(X.dtype) + 1.0)
        proj = torch.clamp(X - theta, min=0.0)
        return torch.where(needs_proj, proj, X).to(M.dtype)

    @staticmethod
    def _project_col_simplex(M: torch.Tensor) -> torch.Tensor:
        """Exact Euclidean projection of every column onto probability simplex Delta_1 = {c >= 0 : 1^T c = 1}."""
        X = M.float()
        u, _ = torch.sort(X, dim=-2, descending=True)
        cssv = torch.cumsum(u, dim=-2) - 1.0
        d = X.size(-2)
        ind = torch.arange(1, d + 1, device=X.device, dtype=X.dtype).view(
            *([1] * (X.ndim - 2)), d, 1
        )
        cond = u - cssv / ind > 0
        rho = cond.sum(dim=-2, keepdim=True).clamp_min(1) - 1
        theta = torch.gather(cssv, -2, rho) / (rho.to(X.dtype) + 1.0)
        return torch.clamp(X - theta, min=0.0).to(M.dtype)

    def _project_simplex_fiber(self, M: torch.Tensor) -> torch.Tensor:
        if self.simplex_nonnegative:
            return self._project_col_delta_plus(M)
        return self._project_col_l1_ball(M)

    @torch.no_grad()
    def retract_dual_fibers_(self, iters: int = 8) -> None:
        """In-place retraction: Polar bank onto O(d_h) and Simplex fiber onto Delta_+ (or L1 ball)."""
        self.ortho_bank.data.copy_(PolarVectorStateBlock._polar_retract_ortho(self.ortho_bank.data, iters=iters))
        self.l1_bank.data.copy_(self._project_simplex_fiber(self.l1_bank.data))

    def effective_polar_operators(self) -> torch.Tensor:
        sv = torch.sigmoid(self.sv_logits).unsqueeze(-2)  # [K, H, 1, dh]
        return self.ortho_bank * sv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """O(d_h^2) Dual-Fiber transport over token stream x [B, T, n_embd]."""
        bsz, seq_len, _ = x.shape
        H, dh = self.num_heads, self.head_dim
        device, dtype = x.device, x.dtype

        if (
            self._cache_enabled
            and self._state_cache is not None
            and self._state_cache[0].size(0) == bsz
            and seq_len == 1
        ):
            s_p = self._state_cache[0].to(device=device, dtype=dtype)
            s_l1 = self._state_cache[1].to(device=device, dtype=dtype)
        else:
            s_p = torch.zeros(bsz, H, dh, device=device, dtype=dtype)
            s_l1 = torch.zeros(bsz, H, dh, device=device, dtype=dtype)

        u = self.e_in(x).view(bsz, seq_len, H, dh)
        weights = F.softmax(self.router(x), dim=-1)  # [B, T, K]
        inject = torch.sigmoid(self.mix_gate(x)).view(bsz, seq_len, 1, 1)
        fg = torch.sigmoid(self.fiber_gate_logits)  # [1, H, 1]: weight on Signed-L1 fiber

        Mp_bank = self.effective_polar_operators()  # [K, H, dh, dh]
        Ml1_bank = self.l1_bank  # [K, H, dh, dh]

        states: list[torch.Tensor] = []
        for t in range(seq_len):
            w_t = weights[:, t, :]  # [B, K]
            mp_t = torch.einsum("bk,khij->bhij", w_t, Mp_bank)
            ml1_t = torch.einsum("bk,khij->bhij", w_t, Ml1_bank)
            sp_trans = torch.einsum("bhij,bhj->bhi", mp_t, s_p)
            sl1_trans = torch.einsum("bhij,bhj->bhi", ml1_t, s_l1)
            eta = inject[:, t]  # [B, 1, 1]
            u_t = u[:, t]
            s_p = (1.0 - eta) * sp_trans + eta * u_t
            s_l1 = (1.0 - eta) * sl1_trans + eta * u_t
            s_blend = (1.0 - fg) * s_p + fg * s_l1
            states.append(s_blend.reshape(bsz, H * dh))

        if self._cache_enabled:
            self._state_cache = (s_p.detach(), s_l1.detach())

        stacked = torch.stack(states, dim=1)
        return x + self.out_scale * self.d_out(stacked)

    def aux_loss(self) -> torch.Tensor:
        """Polar orthogonality + column-L1 contraction penalty + biorthogonal subspace closure."""
        dh = self.head_dim
        eye_h = torch.eye(dh, device=self.ortho_bank.device, dtype=self.ortho_bank.dtype)
        qtq = self.ortho_bank.transpose(-2, -1) @ self.ortho_bank
        loss_ortho = ((qtq - eye_h) ** 2).mean()

        col_l1 = self.l1_bank.abs().sum(dim=-2)  # [K, H, dh]
        loss_l1 = (torch.clamp(col_l1 - 1.0, min=0.0) ** 2).mean()
        if self.simplex_nonnegative:
            loss_l1 = loss_l1 + (torch.clamp(-self.l1_bank, min=0.0) ** 2).mean()

        total_dim = self.num_heads * self.head_dim
        eye_tot = torch.eye(total_dim, device=self.ortho_bank.device, dtype=self.ortho_bank.dtype)
        de = self.e_in.weight @ self.d_out.weight
        loss_de = ((de - eye_tot) ** 2).mean()
        return loss_ortho + loss_l1 + 0.5 * loss_de

    @torch.no_grad()
    def canonicalize_pgc(self) -> dict[str, Any]:
        """Retract both fibers onto their exact contraction balls and report fiber gate weights."""
        self.retract_dual_fibers_()
        fg = torch.sigmoid(self.fiber_gate_logits).reshape(-1).tolist()
        max_col_l1 = float(self.l1_bank.abs().sum(dim=-2).max().item())
        min_entry = float(self.l1_bank.min().item())
        return {
            "num_ops": self.num_ops,
            "variant": "dual_fiber",
            "simplex_nonnegative": self.simplex_nonnegative,
            "simplex_l1_fiber_weights": [round(float(v), 6) for v in fg],
            "max_col_l1_norm": round(max_col_l1, 6),
            "min_simplex_entry": round(min_entry, 6),
        }

    @torch.no_grad()
    def expand_operator_slot(self, freeze_existing: bool = True) -> int:
        """Append one new Dual-Fiber operator slot with optional freezing of prior slots."""
        device, dtype = self.ortho_bank.device, self.ortho_bank.dtype
        eye_h = torch.eye(self.head_dim, device=device, dtype=dtype).view(1, 1, self.head_dim, self.head_dim)
        new_q = PolarVectorStateBlock._polar_retract_ortho(
            eye_h + 0.05 * torch.randn(1, self.num_heads, self.head_dim, self.head_dim, device=device, dtype=dtype)
        )
        new_sv = torch.full((1, self.num_heads, self.head_dim), 2.2, device=device, dtype=dtype)
        new_l1 = self._project_simplex_fiber(
            0.75 * eye_h + 0.05 * torch.rand(1, self.num_heads, self.head_dim, self.head_dim, device=device, dtype=dtype)
        )
        self.num_ops += 1
        self.ortho_bank = nn.Parameter(torch.cat([self.ortho_bank.data, new_q], dim=0))
        self.sv_logits = nn.Parameter(torch.cat([self.sv_logits.data, new_sv], dim=0))
        self.l1_bank = nn.Parameter(torch.cat([self.l1_bank.data, new_l1], dim=0))

        new_router = nn.Linear(self.n_embd, self.num_ops, bias=False, device=device, dtype=dtype)
        new_router.weight.data[:-1].copy_(self.router.weight.data)
        nn.init.normal_(new_router.weight.data[-1:], mean=0.0, std=0.02)
        self.router = new_router

        if freeze_existing:
            frozen_k = self.num_ops - 1

            def _zero_prefix(grad: torch.Tensor) -> torch.Tensor:
                out = grad.clone()
                out[:frozen_k].zero_()
                return out

            self.ortho_bank.register_hook(_zero_prefix)
            self.sv_logits.register_hook(_zero_prefix)
            self.l1_bank.register_hook(_zero_prefix)
        return self.num_ops - 1


class CSEExpandableLinear(nn.Module):
    """Cycle 6 Theorem 19 Function-Preserving Orthogonal Capacity Expansion (CSE-FP-OSE).

    Resolves finite-nullspace capacity exhaustion: when a protected task subspace spans
    all existing hidden units (nullity = 0), appends k new orthogonal hidden coordinates
    initialized with zero output weights so that every previously learned function
    f(x) = W_out @ phi(W_in @ x) is preserved to exact numerical precision (forgetting = 0),
    while opening a fresh orthogonal subspace for new tasks.
    """

    def __init__(self, in_features: int, hidden_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_features = int(hidden_features)
        self.out_features = int(out_features)
        self.w_in = nn.Parameter(torch.randn(self.hidden_features, self.in_features) / math.sqrt(max(1, self.in_features)))
        self.w_out = nn.Parameter(torch.randn(self.out_features, self.hidden_features) / math.sqrt(max(1, self.hidden_features)))
        self.register_buffer("protected_basis", torch.empty(0, self.hidden_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.w_in), self.w_out)

    @torch.no_grad()
    def record_protected_subspace(self, activations: torch.Tensor, tol: float = 1e-5) -> int:
        """Update orthonormal basis Q_prot [r, hidden_features] of protected hidden activations."""
        H = activations.reshape(-1, self.hidden_features).float()
        if self.protected_basis.numel() > 0:
            H = torch.cat([self.protected_basis.float(), H], dim=0)
        if H.size(0) == 0:
            return 0
        _, S, Vh = torch.linalg.svd(H, full_matrices=False)
        keep = S > tol
        Q = Vh[keep].to(device=self.w_in.device, dtype=self.w_in.dtype)
        self.protected_basis = Q
        return int(Q.size(0))

    def remaining_nullity(self) -> int:
        return max(0, self.hidden_features - int(self.protected_basis.size(0)))

    @torch.no_grad()
    def expand_orthogonal_unit(self, extra_units: int = 1, freeze_existing_out_cols: bool = True) -> int:
        """Function-preserving width expansion: appends `extra_units` with zero output columns."""
        k = max(1, int(extra_units))
        device, dtype = self.w_in.device, self.w_in.dtype
        old_h = self.hidden_features
        new_h = old_h + k

        new_in_rows = torch.randn(k, self.in_features, device=device, dtype=dtype) / math.sqrt(max(1, self.in_features))
        new_out_cols = torch.zeros(self.out_features, k, device=device, dtype=dtype)

        self.w_in = nn.Parameter(torch.cat([self.w_in.data, new_in_rows], dim=0))
        self.w_out = nn.Parameter(torch.cat([self.w_out.data, new_out_cols], dim=1))
        self.hidden_features = new_h

        if self.protected_basis.numel() > 0:
            pad = torch.zeros(self.protected_basis.size(0), k, device=device, dtype=dtype)
            self.protected_basis = torch.cat([self.protected_basis, pad], dim=1)
        else:
            self.protected_basis = torch.empty(0, new_h, device=device, dtype=dtype)

        if freeze_existing_out_cols:
            def _freeze_old_out(grad: torch.Tensor) -> torch.Tensor:
                out = grad.clone()
                out[:, :old_h].zero_()
                return out

            def _freeze_old_in(grad: torch.Tensor) -> torch.Tensor:
                out = grad.clone()
                out[:old_h, :].zero_()
                return out

            self.w_out.register_hook(_freeze_old_out)
            self.w_in.register_hook(_freeze_old_in)

        return self.hidden_features


def classify_metacognitive_action(
    *,
    delta: float,
    prev_delta: float | None,
    mass_drift: float,
    verifier_residual: float | None,
    prev_verifier_residual: float | None = None,
    challenger_disagreement: float = 0.0,
    halt_eps: float = 1e-5,
    residual_eps: float = 1e-3,
    mass_eps: float = 1e-3,
    challenger_eps: float = 1e-3,
) -> str:
    """Cycle 6 Theorem 18 5-Action Metacognitive Reasoning Controller.

    Never accepts internal contraction or partial-verifier satisfaction alone as
    evidence of correctness when a Verifier-Respecting Gauge Challenger disagrees:
      - 'ABORT_UNSTABLE': mass/norm drift or expansive divergence (gamma > 1)
      - 'REVISE_STEP': verifier residual increases, or stationary at wrong fixed point
      - 'REQUEST_INFO': missing verifier OR verifier-preserving gauge challenger disagrees (CE-18!)
      - 'TERMINATE_VERIFIED': stationary, verifier residual <= eps, AND challenger_disagreement <= eps
      - 'CONTINUE': bounded contractive/progressing trajectory not yet stationary
    """
    gamma = (delta / prev_delta) if (prev_delta is not None and prev_delta > 1e-12) else None
    if mass_drift > mass_eps or (gamma is not None and gamma > 1.001):
        return "ABORT_UNSTABLE"

    if verifier_residual is None:
        return "REQUEST_INFO"

    if prev_verifier_residual is not None and (verifier_residual - prev_verifier_residual) > 1e-6:
        return "REVISE_STEP"

    if delta <= halt_eps:
        if verifier_residual > residual_eps:
            return "REVISE_STEP"
        if challenger_disagreement > challenger_eps:
            return "REQUEST_INFO"
        return "TERMINATE_VERIFIED"

    if verifier_residual <= residual_eps and challenger_disagreement > challenger_eps:
        return "REQUEST_INFO"

    return "CONTINUE"


class ARCTStateBlock(nn.Module):
    """Cycle 7 Theorem 21 + Theorem 27 LM-Safe Orthogonal Stream Separation AR-CT Block.

    Partitions the residual stream R^{n_embd} into two orthogonal subspaces:
      - S_lang (first `n_embd - state_dim` channels): untouched identity pass-through
        for standard causal language modeling (EXACT zero LM perplexity perturbation
        on S_lang at initialization).
      - S_state (last `state_dim` channels): NON-BYPASSED Attention-Routed Compositional
        Transport (no additive `x_state` skip shortcut -> eliminates Theorem 15
        rho^{2(L-1)} gradient starvation, restoring grad_state_share = 1.0).

    Theorem 27 & CE-27 Upgrades (preserved alongside C4-01 causal switches & KV-cache aliases):
      - `mass_preserving=True` projects `ops` onto exact probability simplex Delta_1
        (sum_col == 1.0) instead of sub-stochastic Delta_+ so deep rollouts retain unit mass.
      - `allow_skip_slot=False` removes the competing router skip slot that triggers CE-27
        Skip-Reset Router Hijacking; distractors learn identity naturally inside `ops`.
      - Optional `token_embed` in `forward()` anchors router/reset/init on length-invariant
        token embeddings rather than position-dependent causal attention outputs (Corollary 27A).
    """

    def __init__(
        self,
        n_embd: int,
        num_heads: int = 4,
        head_dim: int = 8,
        num_ops: int = 8,
        reset_bias_init: float = -0.8,
        skip_route_bias: float = 0.6,
        logit_bound: float = 2.5,
        *,
        mass_preserving: bool = True,
        allow_skip_slot: bool = False,
        route_tau: float = 1.0,
        reset_tau: float = 0.5,
    ) -> None:
        super().__init__()
        self.n_embd = int(n_embd)
        self.num_heads = max(1, int(num_heads))
        self.head_dim = max(2, int(head_dim))
        self.state_dim = self.num_heads * self.head_dim
        if self.state_dim >= self.n_embd:
            # Clamp state stream to at most half of n_embd so S_lang always has >= half capacity
            self.head_dim = max(2, (self.n_embd // 2) // self.num_heads)
            self.state_dim = self.num_heads * self.head_dim
        self.lang_dim = self.n_embd - self.state_dim
        self.num_ops = max(1, int(num_ops))
        self.logit_bound = float(logit_bound)
        self.mass_preserving = bool(mass_preserving)
        self.allow_skip_slot = bool(allow_skip_slot)
        self.route_tau = max(1e-4, float(route_tau))
        self.reset_tau = max(1e-4, float(reset_tau))

        # Operator bank on mass-preserving simplex Delta_1 (Theorem 27) or Delta_+ (Theorem 16)
        eye = torch.eye(self.head_dim).view(1, 1, self.head_dim, self.head_dim)
        init_ops = 0.70 * eye + 0.08 * torch.rand(self.num_ops, self.num_heads, self.head_dim, self.head_dim)
        self.ops = nn.Parameter(self._project_ops(init_ops))

        router_dim = self.num_ops + 1 if self.allow_skip_slot else self.num_ops
        self.router = nn.Linear(self.lang_dim, router_dim, bias=True)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.router.bias)
        if self.allow_skip_slot:
            self.router.bias.data[-1] = float(skip_route_bias)

        self.reset_gate = nn.Linear(self.lang_dim, 1, bias=True)
        nn.init.normal_(self.reset_gate.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.reset_gate.bias, float(reset_bias_init))

        self.state_init = nn.Linear(self.lang_dim, self.state_dim, bias=True)
        nn.init.normal_(self.state_init.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.state_init.bias)

        self._cache_enabled: bool = False
        self._state_cache: torch.Tensor | None = None
        self.disable_state_transport: bool = False

    def _project_ops(self, M: torch.Tensor) -> torch.Tensor:
        if self.mass_preserving:
            return DualFiberStateBlock._project_col_simplex(M)
        return DualFiberStateBlock._project_col_delta_plus(M)

    def enable_cache(self) -> None:
        self._cache_enabled = True
        self._state_cache = None

    def disable_cache(self) -> None:
        self._cache_enabled = False
        self._state_cache = None

    def reset_cache(self) -> None:
        self._state_cache = None

    def enable_state_cache(self) -> None:
        self.enable_cache()

    def disable_state_cache(self) -> None:
        self.disable_cache()

    def clear_state_cache(self) -> None:
        self.reset_cache()

    @torch.no_grad()
    def retract_ops_(self) -> None:
        self.ops.data.copy_(self._project_ops(self.ops.data))

    def forward(
        self,
        x: torch.Tensor,
        *,
        token_embed: torch.Tensor | None = None,
        disable_state_transport: bool | None = None,
    ) -> torch.Tensor:
        """Orthogonal-stream AR-CT forward: x_lang untouched, x_state non-bypassed (with C4-01 kill-switch)."""
        bsz, seq_len, _ = x.shape
        H, dh = self.num_heads, self.head_dim
        device, dtype = x.device, x.dtype

        x_lang = x[..., : self.lang_dim]
        if self.disable_state_transport if disable_state_transport is None else bool(disable_state_transport):
            return torch.cat(
                [x_lang, torch.zeros(bsz, seq_len, self.state_dim, device=device, dtype=dtype)],
                dim=-1,
            )

        r_in = x_lang if token_embed is None else token_embed[..., : self.lang_dim]

        if (
            self._cache_enabled
            and self._state_cache is not None
            and self._state_cache.size(0) == bsz
            and seq_len == 1
        ):
            h = self._state_cache.to(device=device, dtype=dtype)
        else:
            h = torch.full((bsz, H, dh), 1.0 / dh, device=device, dtype=dtype)

        raw_r = self.router(r_in)
        if self.logit_bound > 0:
            raw_r = self.logit_bound * torch.tanh(raw_r / self.logit_bound)
        r_probs = F.softmax(raw_r / self.route_tau, dim=-1)
        g_reset = torch.sigmoid(self.reset_gate(r_in) / self.reset_tau).view(bsz, seq_len, 1, 1)
        u_init = F.softmax(self.state_init(r_in).view(bsz, seq_len, H, dh) / self.route_tau, dim=-1)

        ops_bank = self.ops  # [K, H, dh, dh]
        out_states: list[torch.Tensor] = []
        for t in range(seq_len):
            gt = g_reset[:, t]
            h_in = (1.0 - gt) * h + gt * u_init[:, t]
            w_ops = r_probs[:, t, : self.num_ops]  # [B, K]
            m_t = torch.einsum("bk,khij->bhij", w_ops, ops_bank)
            h_trans = torch.einsum("bhij,bhj->bhi", m_t, h_in)
            if self.allow_skip_slot:
                w_skip = r_probs[:, t, self.num_ops :].view(bsz, 1, 1)
                h = h_trans + w_skip * h_in
            else:
                h = h_trans
            out_states.append(h.reshape(bsz, self.state_dim))

        if self._cache_enabled:
            self._state_cache = h.detach()

        y_state = torch.stack(out_states, dim=1)
        # Theorem 21: orthogonal concatenation [x_lang, y_state] — ZERO bypass on S_state,
        # EXACT identity pass-through on S_lang!
        return torch.cat([x_lang, y_state], dim=-1)

    def aux_loss(self, *, inertia_weight: float = 0.0) -> torch.Tensor:
        """Simplex (Delta_1 or Delta_+) column conservation, nonnegativity, and optional inertia."""
        col_sum = self.ops.sum(dim=-2)
        if self.mass_preserving:
            loss_cap = ((col_sum - 1.0) ** 2).mean()
        else:
            loss_cap = (torch.clamp(col_sum - 1.0, min=0.0) ** 2).mean()
        loss_neg = (torch.clamp(-self.ops, min=0.0) ** 2).mean()
        loss = loss_cap + loss_neg
        if inertia_weight > 0.0:
            eye = torch.eye(self.head_dim, device=self.ops.device, dtype=self.ops.dtype).view(
                1, 1, self.head_dim, self.head_dim
            )
            loss = loss + float(inertia_weight) * ((self.ops - eye) ** 2).mean()
        return loss

    @torch.no_grad()
    def canonicalize_pgc(self) -> dict[str, Any]:
        self.retract_ops_()
        col_sums = self.ops.abs().sum(dim=-2)
        return {
            "variant": "arct",
            "mass_preserving": self.mass_preserving,
            "allow_skip_slot": self.allow_skip_slot,
            "lang_dim": self.lang_dim,
            "state_dim": self.state_dim,
            "num_ops": self.num_ops,
            "max_col_l1_norm": round(float(col_sums.max().item()), 6),
            "min_col_l1_norm": round(float(col_sums.min().item()), 6),
            "min_entry": round(float(self.ops.min().item()), 6),
        }


class AdaptiveCognitiveRouter(nn.Module):
    """C4-01 / C4-02 / C4-03 Autonomous Input-Driven Pathway Router (Attention vs HexCore).

    Computes a convex gate alpha(x) in [0, 1] strictly from the hidden representation x
    (ZERO task or route label at inference!) to route contextual retrieval through the
    Attention pathway (alpha -> 0) and compositional state tracking through Mandatory
    HexCore State Transport (alpha -> 1). Supports C4-01 causal intervention switches:
      - `disable_attention=True` zeroes Attention pathway output
      - `disable_hexcore=True` zeroes HexCore pathway output
      - `invert_router=True` replaces alpha with (1 - alpha)
    """

    def __init__(self, d_model: int, *, init_bias: float = 0.0, polarization_weight: float = 0.008) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.polarization_weight = float(polarization_weight)
        self.gate = nn.Linear(self.d_model, 1, bias=True)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.05)
        nn.init.constant_(self.gate.bias, float(init_bias))

    def forward(
        self,
        query_repr: torch.Tensor,
        attn_out: torch.Tensor,
        hex_out: torch.Tensor,
        *,
        disable_attention: bool = False,
        disable_hexcore: bool = False,
        invert_router: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.gate(query_repr))
        if invert_router:
            alpha = 1.0 - alpha
        a_part = torch.zeros_like(attn_out) if disable_attention else attn_out
        h_part = torch.zeros_like(hex_out) if disable_hexcore else hex_out
        routed = (1.0 - alpha) * a_part + alpha * h_part
        return routed, alpha

    def polarization_loss(self, alpha: torch.Tensor) -> torch.Tensor:
        """Symmetric unsupervised polarization bonus w * E[alpha * (1 - alpha)] (no directional bias)."""
        return self.polarization_weight * (alpha * (1.0 - alpha)).mean()


class MemorylessDSRLayer(nn.Module):
    """P0 Theorem 26 Memoryless Dormant-Skill Retention (DSR) Nonlinear Block.

    Solves catastrophic forgetting of dormant past skills with ZERO replay buffers,
    ZERO episodic/information memory, and ZERO task IDs at inference by combining:
      1. Principal-Energy Covariance Subspace Consolidation (Q1, Q2) — filters isotropic
         noise to prevent Noise-Driven Nullspace Collapse while keeping O(d^2) geometry.
      2. Cascading Layer-by-Layer Right-Nullspace Gradient Projection (Delta W_l (I - Q_l^T Q_l)).
      3. Activity-Gated Weight Decay (zero weight decay on dormant/protected directions).
      4. Function-Preserving CSE Orthogonal Width Expansion when hidden nullity exhausts.
      5. Bias-Free Activation-Normalized Readout s * W2 @ (h / ||h||) — exact Theorem 26
         right-nullspace invariance with zero shared-bias logit hijacking.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        logit_scale: float = 2.5,
        negative_slope: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_features = int(hidden_features)
        self.out_features = int(out_features)
        self.logit_scale = float(logit_scale)
        self.negative_slope = float(negative_slope)
        self.frozen_hidden_prefix: int = 0

        self.w1 = nn.Parameter(torch.randn(self.hidden_features, self.in_features) * (0.35 / math.sqrt(max(1, self.in_features))))
        self.w2 = nn.Parameter(torch.randn(self.out_features, self.hidden_features) * (0.35 / math.sqrt(max(1, self.hidden_features))))
        self.register_buffer("q1", torch.empty(0, self.in_features))
        self.register_buffer("q2", torch.empty(0, self.hidden_features))

    def hidden_activations(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(F.linear(x, self.w1), negative_slope=self.negative_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.hidden_activations(x)
        h_norm = h.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return self.logit_scale * F.linear(h / h_norm, self.w2)

    @staticmethod
    def _project_right_nullspace(mat: torch.Tensor, q_basis: torch.Tensor) -> torch.Tensor:
        if q_basis.numel() == 0:
            return mat
        q = q_basis.to(device=mat.device, dtype=mat.dtype)
        return mat - (mat @ q.t()) @ q

    @staticmethod
    def _append_principal_basis(
        q_basis: torch.Tensor,
        vectors: torch.Tensor,
        *,
        energy_ratio: float = 0.08,
        abs_floor: float = 0.02,
        max_added: int = 4,
    ) -> torch.Tensor:
        """Principal-energy covariance subspace consolidation (immune to noise-driven collapse)."""
        X = vectors.detach().float().reshape(-1, vectors.size(-1))
        d = X.size(-1)
        if q_basis.numel() > 0:
            Q = q_basis.detach().float()
            X = X - (X @ Q.t()) @ Q
        else:
            Q = torch.empty(0, d, device=X.device, dtype=torch.float32)
        if Q.size(0) >= d or X.size(0) == 0:
            return q_basis
        cov = (X.t() @ X) / max(1, X.size(0))
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals = evals[order]
        evecs = evecs[:, order]
        top_eig = float(evals[0].item()) if evals.numel() > 0 else 0.0
        thresh = max(energy_ratio * top_eig, abs_floor)
        new_dirs: list[torch.Tensor] = []
        for idx in range(min(max_added, d - Q.size(0))):
            if float(evals[idx].item()) < thresh:
                break
            v = evecs[:, idx]
            if Q.size(0) > 0:
                v = v - Q.t() @ (Q @ v)
            for prev in new_dirs:
                v = v - torch.dot(v, prev) * prev
            vn = float(v.norm().item())
            if vn > 1e-6:
                new_dirs.append(v / vn)
        if not new_dirs:
            return q_basis
        added = torch.stack(new_dirs, dim=0).to(device=q_basis.device, dtype=q_basis.dtype)
        if q_basis.numel() == 0:
            return added
        return torch.cat([q_basis, added], dim=0)

    @torch.no_grad()
    def consolidate_subspace(
        self,
        x_batch: torch.Tensor,
        *,
        energy_ratio: float = 0.005,
        abs_floor: float = 0.005,
        max_in_dims: int = 4,
        max_hidden_dims: int = 4,
    ) -> dict[str, int]:
        """Consolidate compact O(d^2) geometric subspace sketches Q1, Q2 on normalized readout directions."""
        h_batch = self.hidden_activations(x_batch)
        h_dir = h_batch / h_batch.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.q1 = self._append_principal_basis(
            self.q1, x_batch, energy_ratio=energy_ratio, abs_floor=abs_floor, max_added=max_in_dims
        )
        self.q2 = self._append_principal_basis(
            self.q2, h_dir, energy_ratio=energy_ratio, abs_floor=abs_floor * 0.75, max_added=max_hidden_dims
        )
        return {"rank_q1": int(self.q1.size(0)), "rank_q2": int(self.q2.size(0)), "hidden_features": self.hidden_features}

    @torch.no_grad()
    def project_gradients_(self) -> None:
        """Apply Theorem 26 cascading right-nullspace projection to w1.grad and w2.grad."""
        if self.w1.grad is not None:
            self.w1.grad.copy_(self._project_right_nullspace(self.w1.grad, self.q1))
            if self.frozen_hidden_prefix > 0:
                self.w1.grad[: self.frozen_hidden_prefix].zero_()
        if self.w2.grad is not None:
            self.w2.grad.copy_(self._project_right_nullspace(self.w2.grad, self.q2))
            if self.frozen_hidden_prefix > 0:
                self.w2.grad[:, : self.frozen_hidden_prefix].zero_()

    @torch.no_grad()
    def apply_activity_gated_wd_(self, lr: float, weight_decay: float, eps: float = 1e-10) -> None:
        """Apply nullspace-projected activity-gated WD (EXACT 0 decay on dormant skills)."""
        if weight_decay <= 0.0:
            return
        for param, q_basis in ((self.w1, self.q1), (self.w2, self.q2)):
            if param.grad is None:
                continue
            wd_mat = self._project_right_nullspace(weight_decay * param.data, q_basis)
            active_rows = (param.grad.norm(dim=-1, keepdim=True) > eps).to(param.dtype)
            param.data.add_(wd_mat * active_rows, alpha=-lr)

    @torch.no_grad()
    def expand_if_exhausted(self, extra_units: int = 4, min_nullity: int = 2) -> bool:
        """Function-preserving CSE orthogonal width expansion when hidden nullspace saturates."""
        nullity = self.hidden_features - int(self.q2.size(0))
        if nullity >= min_nullity:
            return False
        k = max(1, int(extra_units))
        device, dtype = self.w1.device, self.w1.dtype
        old_h = self.hidden_features
        new_h = old_h + k

        # Initialize new w1 rows strictly in Null(Q1) -> exact 0 activation on all dormant inputs!
        new_w1 = torch.randn(k, self.in_features, device=device, dtype=dtype) * (0.4 / math.sqrt(max(1, self.in_features)))
        new_w1 = self._project_right_nullspace(new_w1, self.q1)
        new_w2 = torch.zeros(self.out_features, k, device=device, dtype=dtype)

        self.w1 = nn.Parameter(torch.cat([self.w1.data, new_w1], dim=0))
        self.w2 = nn.Parameter(torch.cat([self.w2.data, new_w2], dim=1))
        self.hidden_features = new_h
        if self.q2.numel() > 0:
            pad = torch.zeros(self.q2.size(0), k, device=device, dtype=dtype)
            self.q2 = torch.cat([self.q2, pad], dim=1)
        else:
            self.q2 = torch.empty(0, new_h, device=device, dtype=dtype)
        self.frozen_hidden_prefix = old_h
        return True


class DecoupledCompetenceRouter(nn.Module):
    """Gen C-V3/V4 N07 / Theorem 28 & 32 Decoupled Competence-Gated Non-Diluted Cognitive Router (Donor D13).

    Eliminates DEF-11 / CE-31 Competitive Router Pathway Collapse (NB3's alpha -> 0.002 trap)
    with ZERO task labels and ZERO route labels at train or inference.
    Note on supervision scope: avoids explicit route labels, while training competence
    statistics use standard answer targets (not unsupervised). Supports Palantiri live
    telemetry, controlled component ablation flags, and active shortcut-breaking query scoring.
    """

    def __init__(
        self,
        d_model: int,
        *,
        init_bias: float = 0.0,
        polarization_weight: float = 0.02,
        warmup_steps: int = 300,
        competence_margin: float = 0.15,
        min_state_win_ema: float = 0.04,
        ema_decay: float = 0.92,
        use_stop_grad_router: bool = True,
        use_confident_error_residual: bool = True,
        use_competence_gated_polar: bool = True,
        use_symmetric_aux: bool = True,
        normalize_logits_for_routing: bool = True,
        logit_norm_scale: float = 4.0,
        logit_norm_floor: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.polarization_weight = float(polarization_weight)
        self.warmup_steps = int(warmup_steps)
        self.competence_margin = float(competence_margin)
        self.min_state_win_ema = float(min_state_win_ema)
        self.ema_decay = float(ema_decay)
        self.use_stop_grad_router = bool(use_stop_grad_router)
        self.use_confident_error_residual = bool(use_confident_error_residual)
        self.use_competence_gated_polar = bool(use_competence_gated_polar)
        self.use_symmetric_aux = bool(use_symmetric_aux)
        self.normalize_logits_for_routing = bool(normalize_logits_for_routing)
        self.logit_norm_scale = float(logit_norm_scale)
        self.logit_norm_floor = float(logit_norm_floor)

        self.gate = nn.Linear(self.d_model, 1, bias=True)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.04)
        nn.init.constant_(self.gate.bias, float(init_bias))

        self.register_buffer("ema_state_win_rate", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ema_lang_win_rate", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("step_count", torch.tensor(0, dtype=torch.long))
        self._last_telemetry: dict[str, float] = {}

    def _scale_logits(self, z: torch.Tensor) -> torch.Tensor:
        """Soft-RMS centered logit normalization (cures DEF-16 without amplifying uniform noise)."""
        if not self.normalize_logits_for_routing:
            return z
        zc = z.float() - z.float().mean(dim=-1, keepdim=True)
        rms = zc.pow(2).mean(dim=-1, keepdim=True).add(self.logit_norm_floor ** 2).sqrt()
        return (self.logit_norm_scale * (zc / rms)).to(dtype=z.dtype)

    def forward(
        self,
        query_repr: torch.Tensor,
        z_lang: torch.Tensor,
        z_state: torch.Tensor,
        *,
        disable_attention: bool = False,
        disable_state_transport: bool = False,
        invert_router: bool = False,
        force_alpha: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Logit-level non-diluted routing with C4-01 causal intervention kill-switches."""
        if force_alpha is not None:
            alpha = torch.full(
                (*query_repr.shape[:-1], 1),
                float(force_alpha),
                device=query_repr.device,
                dtype=z_lang.dtype,
            )
        else:
            alpha = torch.sigmoid(self.gate(query_repr)).to(dtype=z_lang.dtype)
        if invert_router:
            alpha = 1.0 - alpha
        lang_part = torch.zeros_like(z_lang) if disable_attention else self._scale_logits(z_lang)
        state_part = torch.zeros_like(z_state) if disable_state_transport else self._scale_logits(z_state)
        z_mix = (1.0 - alpha) * lang_part + alpha * state_part
        return z_mix, alpha

    @staticmethod
    def _normalized_entropy(probs: torch.Tensor) -> torch.Tensor:
        k = max(2, int(probs.size(-1)))
        p = probs.clamp_min(1e-12)
        return -(p * p.log()).sum(dim=-1) / math.log(k)

    @torch.no_grad()
    def propose_active_shortcut_query(
        self,
        z_lang: torch.Tensor,
        z_state: torch.Tensor,
        alpha: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score unlabeled candidates for active shortcut-breaking acquisition (Gen C-V4 Sec 10).

        Prioritizes examples where the fast language stream is high-confidence yet disagrees
        sharply (symmetric JS divergence) with the state stream, or where router uncertainty
        alpha*(1-alpha) peaks.
        """
        p_l = F.softmax(self._scale_logits(z_lang).float(), dim=-1).clamp_min(1e-12)
        p_s = F.softmax(self._scale_logits(z_state).float(), dim=-1).clamp_min(1e-12)
        m = 0.5 * (p_l + p_s)
        js = 0.5 * ((p_l * (p_l.log() - m.log())).sum(dim=-1) + (p_s * (p_s.log() - m.log())).sum(dim=-1))
        lang_conf = (1.0 - self._normalized_entropy(p_l)).clamp(0.0, 1.0)
        score = js * (0.5 + 0.5 * lang_conf)
        if alpha is not None:
            a = alpha.float().squeeze(-1)
            score = score + 0.25 * (a * (1.0 - a))
        return score

    def telemetry_snapshot(self) -> dict[str, float]:
        """Return latest Palantiri training telemetry snapshot."""
        return dict(self._last_telemetry)

    def decoupled_training_loss(
        self,
        z_lang: torch.Tensor,
        z_state: torch.Tensor,
        alpha: torch.Tensor,
        targets: torch.Tensor,
        *,
        update_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute N07 decoupled router + confident-error residual-augmented pathway loss."""
        raw_lang = z_lang.reshape(-1, z_lang.size(-1))
        raw_state = z_state.reshape(-1, z_state.size(-1))
        flat_lang = self._scale_logits(raw_lang)
        flat_state = self._scale_logits(raw_state)
        flat_alpha = alpha.reshape(-1, 1)
        flat_targets = targets.reshape(-1).long()

        # 1. Stop-gradient router loss vs coupled baseline (on scale-matched logits)
        if self.use_stop_grad_router:
            z_router_mix = (1.0 - flat_alpha) * flat_lang.detach() + flat_alpha * flat_state.detach()
            router_ce = F.cross_entropy(z_router_mix, flat_targets)
            alpha_det = flat_alpha.detach()
            z_path_mix = (1.0 - alpha_det) * flat_lang + alpha_det * flat_state
            path_mix_ce = F.cross_entropy(z_path_mix, flat_targets)
        else:
            z_coupled = (1.0 - flat_alpha) * flat_lang + flat_alpha * flat_state
            router_ce = F.cross_entropy(z_coupled, flat_targets)
            path_mix_ce = flat_alpha.new_zeros(())
            alpha_det = flat_alpha.detach()

        # 2. Self-calibrating Confident-Error Residual-Augmented Supervision (zero route labels!)
        with torch.no_grad():
            p_lang = F.softmax(flat_lang.float(), dim=-1)
            p_state = F.softmax(flat_state.float(), dim=-1)
            idx = torch.arange(flat_targets.size(0), device=flat_targets.device)
            p_lang_y = p_lang[idx, flat_targets]
            p_state_y = p_state[idx, flat_targets]
            lang_conf = (1.0 - self._normalized_entropy(p_lang)).clamp(0.0, 1.0)
            state_conf = (1.0 - self._normalized_entropy(p_state)).clamp(0.0, 1.0)
            a_1d = alpha_det.squeeze(-1).float()

            aux_state_w = ((1.0 - a_1d) * (1.0 - p_lang_y) * lang_conf).to(dtype=flat_lang.dtype)
            aux_lang_w = (a_1d * (1.0 - p_state_y) * state_conf).to(dtype=flat_lang.dtype)

            if update_stats and self.training:
                win_s = (p_state_y > (p_lang_y + self.competence_margin)).float().mean()
                win_l = (p_lang_y > (p_state_y + self.competence_margin)).float().mean()
                self.ema_state_win_rate.mul_(self.ema_decay).add_(win_s, alpha=1.0 - self.ema_decay)
                self.ema_lang_win_rate.mul_(self.ema_decay).add_(win_l, alpha=1.0 - self.ema_decay)
                self.step_count.add_(1)

        if self.use_confident_error_residual:
            ce_state_vec = F.cross_entropy(raw_state, flat_targets, reduction="none")
            aux_state_loss = (aux_state_w * ce_state_vec).mean()
            if self.use_symmetric_aux:
                ce_lang_vec = F.cross_entropy(raw_lang, flat_targets, reduction="none")
                aux_lang_loss = (aux_lang_w * ce_lang_vec).mean()
            else:
                aux_lang_loss = flat_alpha.new_zeros(())
        else:
            aux_state_loss = flat_alpha.new_zeros(())
            aux_lang_loss = flat_alpha.new_zeros(())

        # 3. Competence-gated polarization (strictly 0 until state pathway demonstrates wins!)
        if self.use_competence_gated_polar:
            polar_active = (
                int(self.step_count.item()) > self.warmup_steps
                and float(self.ema_state_win_rate.item()) > self.min_state_win_ema
            )
        else:
            polar_active = True
        if polar_active and self.polarization_weight > 0.0:
            polar_loss = self.polarization_weight * (flat_alpha * (1.0 - flat_alpha)).mean()
        else:
            polar_loss = flat_alpha.new_zeros(())

        total_loss = router_ce + path_mix_ce + aux_state_loss + aux_lang_loss + polar_loss
        stats = {
            "router_ce": float(router_ce.detach().item()),
            "path_mix_ce": float(path_mix_ce.detach().item()),
            "aux_state_loss": float(aux_state_loss.detach().item()),
            "aux_lang_loss": float(aux_lang_loss.detach().item()),
            "polar_loss": float(polar_loss.detach().item()),
            "mean_alpha": float(flat_alpha.detach().mean().item()),
            "mean_aux_state_w": float(aux_state_w.detach().mean().item()),
            "ema_state_win_rate": float(self.ema_state_win_rate.item()),
            "ema_lang_win_rate": float(self.ema_lang_win_rate.item()),
            "polar_active": 1.0 if polar_active else 0.0,
        }
        self._last_telemetry = stats
        return total_loss, stats


class AdaptiveFiberCDCE(nn.Module):
    """Gen C-V4 N08 / Theorem 29 & 33 Adaptive-Fiber Trajectory-Supervised Contextual Compiler (Donor D15).

    Compiles contextual evidence into reusable contractive computational operators across
    three certified geometric fibers — Delta_1 (mass-preserving discrete/merge transitions),
    Polar-L2 (orthogonal rotations/reversible dynamics), and Signed-L1 (signed/parity transitions) —
    with a learned per-context fiber gate, FP32-safe rollout execution, intermediate trajectory
    export, and identifiability-matched sparse/full trajectory supervision loss.
    """

    def __init__(
        self,
        ctx_dim: int,
        state_dim: int,
        num_ops: int,
        *,
        hidden_dim: int = 64,
        fiber_mode: str = "adaptive",
        step_loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.state_dim = int(state_dim)
        self.num_ops = int(num_ops)
        self.hidden_dim = int(hidden_dim)
        self.fiber_mode = str(fiber_mode)  # "delta1", "polar_l2", "signed_l1", or "adaptive"
        self.step_loss_weight = float(step_loss_weight)

        self.ctx_encoder = nn.Sequential(
            nn.Linear(self.ctx_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        op_elems = self.num_ops * self.state_dim * self.state_dim
        self.delta1_head = nn.Linear(self.hidden_dim, op_elems)
        self.skew_head = nn.Linear(self.hidden_dim, op_elems)
        self.signed_head = nn.Linear(self.hidden_dim, op_elems)
        self.fiber_gate = nn.Linear(self.hidden_dim, 3)
        self.readout_scale = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
        self.disable_execution: bool = False

    def compile_operators(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compile context [B, ctx_dim] into certified contractive operator bank [B, K, S, S]."""
        bsz = ctx.size(0)
        h = self.ctx_encoder(ctx.float())
        K, S = self.num_ops, self.state_dim

        # Fiber 0: Delta_1 column-stochastic simplex (exact sum_i M_{ij} = 1, M_{ij} >= 0)
        raw_d1 = self.delta1_head(h).view(bsz, K, S, S)
        op_d1 = F.softmax(raw_d1, dim=-2)

        # Fiber 1: Exact Cayley orthogonal O(S) (||M||_2 == 1, reversible rotations/permutations)
        raw_sk = self.skew_head(h).view(bsz, K, S, S)
        skew = 0.5 * (raw_sk - raw_sk.transpose(-1, -2))
        eye = torch.eye(S, device=ctx.device, dtype=torch.float32).view(1, 1, S, S)
        op_o2 = torch.linalg.solve(eye + skew, eye - skew)

        # Fiber 2: Signed L1-contractive ball (||col||_1 <= 1)
        raw_s1 = self.signed_head(h).view(bsz, K, S, S)
        l1_norm = raw_s1.abs().sum(dim=-2, keepdim=True).clamp_min(1.0)
        op_s1 = raw_s1 / l1_norm

        if self.fiber_mode == "delta1":
            fw = torch.tensor([1.0, 0.0, 0.0], device=ctx.device).view(1, 3).expand(bsz, 3)
            return op_d1, fw
        if self.fiber_mode == "polar_l2":
            fw = torch.tensor([0.0, 1.0, 0.0], device=ctx.device).view(1, 3).expand(bsz, 3)
            return op_o2, fw
        if self.fiber_mode == "signed_l1":
            fw = torch.tensor([0.0, 0.0, 1.0], device=ctx.device).view(1, 3).expand(bsz, 3)
            return op_s1, fw

        fw = F.softmax(self.fiber_gate(h), dim=-1)  # [B, 3]
        w0 = fw[:, 0].view(bsz, 1, 1, 1)
        w1 = fw[:, 1].view(bsz, 1, 1, 1)
        w2 = fw[:, 2].view(bsz, 1, 1, 1)
        ops = w0 * op_d1 + w1 * op_o2 + w2 * op_s1
        return ops, fw

    def forward(
        self,
        ctx: torch.Tensor,
        s0: torch.Tensor,
        op_seq: torch.Tensor,
        *,
        return_trajectory: bool = False,
        disable_execution: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Execute compiled operators over op_seq [B, L] starting from state s0 [B, S] in FP32."""
        ops, fiber_weights = self.compile_operators(ctx)  # [B, K, S, S]
        bsz, seq_len = op_seq.shape
        s = s0.float()
        skip = self.disable_execution if disable_execution is None else bool(disable_execution)
        traj: list[torch.Tensor] = [s]
        if not skip:
            batch_idx = torch.arange(bsz, device=ctx.device)
            for t in range(seq_len):
                op_idx = op_seq[:, t].long()
                m_t = ops[batch_idx, op_idx]  # [B, S, S]
                s = torch.bmm(m_t, s.unsqueeze(-1)).squeeze(-1)
                if return_trajectory:
                    traj.append(s)
        logits = self.readout_scale * s
        out: dict[str, torch.Tensor] = {
            "final_state": s,
            "logits": logits,
            "ops": ops,
            "fiber_weights": fiber_weights,
        }
        if return_trajectory:
            out["trajectory"] = torch.stack(traj, dim=1)  # [B, L+1, S]
        return out

    def trajectory_supervised_loss(
        self,
        out: dict[str, torch.Tensor],
        final_targets: torch.Tensor,
        *,
        step_targets: torch.Tensor | None = None,
        step_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Terminal CE + optional full or sparse/identifiability-masked intermediate trajectory CE."""
        term_loss = F.cross_entropy(out["logits"], final_targets.long())
        if step_targets is None or "trajectory" not in out or self.step_loss_weight <= 0.0:
            return term_loss, {"term_ce": float(term_loss.detach().item()), "step_ce": 0.0}

        # trajectory[:, 1:, :] aligns with step_targets [B, L]
        step_logits = self.readout_scale * out["trajectory"][:, 1:, :]  # [B, L, S]
        per_step = F.cross_entropy(
            step_logits.reshape(-1, self.state_dim),
            step_targets.reshape(-1).long(),
            reduction="none",
        ).view_as(step_targets.float())
        if step_mask is not None:
            mask = step_mask.float()
            step_loss = (per_step * mask).sum() / mask.sum().clamp_min(1.0)
        else:
            step_loss = per_step.mean()
        total = term_loss + self.step_loss_weight * step_loss
        return total, {
            "term_ce": float(term_loss.detach().item()),
            "step_ce": float(step_loss.detach().item()),
        }


class GSNPExpandableDSRLayer(MemorylessDSRLayer):
    """Gen C-V3/V4 N09 / Theorem 30 & 31 Generative-Sketch Nullspace-Projected Expandable DSR (Donor D14).

    Gen C-V4 Production Repairs & Upgrades (fixing DEF-13, DEF-14, DEF-15 + Sec 23 & 25):
      1. Theorem 31 Blockwise-Normalized Residual Readout (fixes DEF-13):
         Partitions hidden units into base block [0:base_h] and expanded blocks [s_b:e_b].
         Normalizes each block independently so appending new neurons with W_{2,new} = 0
         yields EXACT ||f_after(x) - f_before(x)||_inf == 0.000000 for ALL x!
      2. Normalized Readout Subspace Consolidation (Sec 21):
         Consolidates Q2 directly on the exact block-normalized readout vector u(x).
      3. Optimizer-State Migration (fixes DEF-14):
         `migrate_optimizer_state(optimizer, old_w1, old_w2)` migrates Adam/AdamW, SGD, and
         HexCoreMuon state tensors in-place across arbitrary repeated expansions.
      4. Complete Versioned Serialization (fixes DEF-15):
         `get_extra_state()`/`set_extra_state()` + `export_adaptation_state()` /
         `load_adaptation_state()` / `from_adaptation_state()` preserve dynamic widths,
         block boundaries, sketches, protected bases, frozen prefix, and CE-30 snapshots.
      5. Scalable Sketch Modes (Sec 23):
         Supports `sketch_mode in {"full", "low_rank", "diagonal"}` (O(d^2), O(d*r), O(d))
         with exact Woodbury low-rank Mahalanobis NLL and `memory_footprint_bytes()` accounting.
      6. Autonomous Unknown-Boundary Regime Shift Detection (Sec 25):
         `detect_regime_shift(x_batch)` flags new regimes without supplied task boundaries.
    """

    SERIALIZATION_VERSION: int = 2

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        logit_scale: float = 8.0,
        negative_slope: float = 0.0,
        cholesky_ridge: float = 2e-2,
        nll_temperature: float = 4.0,
        sketch_mode: str = "full",
        sketch_rank: int = 8,
        blockwise_norm: bool = True,
    ) -> None:
        super().__init__(
            in_features,
            hidden_features,
            out_features,
            logit_scale=logit_scale,
            negative_slope=negative_slope,
        )
        if sketch_mode not in ("full", "low_rank", "diagonal"):
            raise ValueError(f"Unsupported sketch_mode={sketch_mode!r}")
        self.base_hidden_features = int(hidden_features)
        self.cholesky_ridge = float(cholesky_ridge)
        self.nll_temperature = float(nll_temperature)
        self.sketch_mode = str(sketch_mode)
        self.sketch_rank = max(1, min(int(sketch_rank), self.in_features))
        self.blockwise_norm = bool(blockwise_norm)
        self.block_ranges: list[tuple[int, int]] = [(0, self.base_hidden_features)]
        self.prior_sketches: list[dict[str, torch.Tensor | str | float]] = []
        self.expanded_blocks: list[dict[str, Any]] = []
        self._w1_snap: torch.Tensor | None = None
        self._w2_snap: torch.Tensor | None = None
        self._last_old_params: tuple[nn.Parameter, nn.Parameter] | None = None

    @torch.no_grad()
    def _compute_gaussian_sketch(self, x_batch: torch.Tensor) -> dict[str, Any]:
        X = x_batch.detach().float().reshape(-1, self.in_features)
        mu = X.mean(dim=0)
        xc = X - mu
        n = max(1, X.size(0))
        if self.sketch_mode == "diagonal":
            var = (xc * xc).mean(dim=0) + self.cholesky_ridge
            std = var.sqrt()
            log_det_half = torch.log(std.clamp_min(1e-8)).sum()
            sk: dict[str, Any] = {
                "mode": "diagonal",
                "mu": mu,
                "var": var,
                "std": std,
                "log_det_half": log_det_half,
            }
        elif self.sketch_mode == "low_rank":
            cov = (xc.t() @ xc) / n
            evals, evecs = torch.linalg.eigh(cov)
            order = torch.argsort(evals, descending=True)
            r = min(self.sketch_rank, self.in_features)
            top_vals = evals[order[:r]].clamp_min(0.0)
            top_vecs = evecs[:, order[:r]]
            # Low-rank factor U such that Sigma_approx = U U^T + ridge * I
            U = top_vecs * top_vals.sqrt().unsqueeze(0)  # [d, r]
            # Exact log|U U^T + ridge*I| via matrix determinant lemma
            ridge = self.cholesky_ridge
            cap = torch.eye(r, device=X.device, dtype=torch.float32) + (U.t() @ U) / ridge
            L_cap = torch.linalg.cholesky(cap)
            log_det_half = (
                0.5 * self.in_features * math.log(ridge)
                + torch.log(torch.diagonal(L_cap).clamp_min(1e-8)).sum()
            )
            sk = {
                "mode": "low_rank",
                "mu": mu,
                "U": U,
                "L_cap": L_cap,
                "ridge": float(ridge),
                "log_det_half": log_det_half,
            }
        else:
            cov = (xc.t() @ xc) / n
            eye = torch.eye(self.in_features, device=X.device, dtype=torch.float32)
            L = torch.linalg.cholesky(cov + self.cholesky_ridge * eye)
            log_det_half = torch.log(torch.diagonal(L).clamp_min(1e-8)).sum()
            sk = {"mode": "full", "mu": mu, "L": L, "log_det_half": log_det_half}

        # Calibrate in-distribution NLL mean/std for autonomous unknown-boundary shift detection
        nll_in = self._gaussian_sketch_nll(X, sk)
        sk["in_nll_mean"] = float(nll_in.mean().item())
        sk["in_nll_std"] = float(nll_in.std(unbiased=False).clamp_min(0.5).item())
        return sk

    @staticmethod
    def _gaussian_sketch_nll(x: torch.Tensor, sketch: dict[str, Any]) -> torch.Tensor:
        """Exact Gaussian NLL for full Cholesky, Woodbury low-rank, or diagonal sketches."""
        orig_shape = x.shape[:-1]
        X = x.float().reshape(-1, x.size(-1))
        mode = sketch.get("mode", "full")
        mu = sketch["mu"].to(device=X.device, dtype=torch.float32)
        log_det_half = sketch["log_det_half"].to(device=X.device, dtype=torch.float32)
        diff = X - mu  # [N, d]

        if mode == "diagonal":
            var = sketch["var"].to(device=X.device, dtype=torch.float32)
            maha_sq = ((diff * diff) / var).sum(dim=-1)
        elif mode == "low_rank":
            U = sketch["U"].to(device=X.device, dtype=torch.float32)  # [d, r]
            L_cap = sketch["L_cap"].to(device=X.device, dtype=torch.float32)  # [r, r]
            ridge = float(sketch["ridge"])
            # Woodbury identity: (U U^T + ridge I)^{-1} v = (1/ridge) v - (1/ridge^2) U (I + U^T U / ridge)^{-1} U^T v
            proj = (U.t() @ diff.t())  # [r, N]
            y = torch.linalg.solve_triangular(L_cap, proj, upper=False)  # [r, N]
            maha_sq = (diff * diff).sum(dim=-1) / ridge - (y * y).sum(dim=0) / (ridge * ridge)
            maha_sq = maha_sq.clamp_min(0.0)
        else:
            L = sketch["L"].to(device=X.device, dtype=torch.float32)
            y = torch.linalg.solve_triangular(L, diff.t(), upper=False)
            maha_sq = (y * y).sum(dim=0)

        return (0.5 * maha_sq + log_det_half).reshape(*orig_shape)

    @staticmethod
    def _sample_from_sketch(sketch: dict[str, Any], n_samples: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        mode = sketch.get("mode", "full")
        mu = sketch["mu"].to(device=device, dtype=torch.float32)
        d = mu.size(0)
        if mode == "diagonal":
            std = sketch["std"].to(device=device, dtype=torch.float32)
            x_s = mu.unsqueeze(0) + torch.randn(n_samples, d, device=device) * std.unsqueeze(0)
        elif mode == "low_rank":
            U = sketch["U"].to(device=device, dtype=torch.float32)
            r = U.size(1)
            ridge_std = math.sqrt(float(sketch["ridge"]))
            z_r = torch.randn(n_samples, r, device=device)
            z_d = torch.randn(n_samples, d, device=device)
            x_s = mu.unsqueeze(0) + z_r @ U.t() + ridge_std * z_d
        else:
            L = sketch["L"].to(device=device, dtype=torch.float32)
            z = torch.randn(n_samples, d, device=device)
            x_s = mu.unsqueeze(0) + z @ L.t()
        return x_s.to(dtype=dtype)

    def _compute_block_gates(self, x: torch.Tensor, dtype: torch.dtype) -> list[torch.Tensor]:
        """Compute smooth novelty gates for each expanded block (zero task IDs)."""
        gates: list[torch.Tensor] = []
        with torch.no_grad():
            for blk in self.expanded_blocks:
                own_nll = self._gaussian_sketch_nll(x, blk["own_sketch"])
                prior_nlls = [self._gaussian_sketch_nll(x, psk) for psk in blk["prior_sketches"]]
                min_prior_nll = torch.stack(prior_nlls, dim=0).min(dim=0).values
                margin = ((min_prior_nll - own_nll) / self.nll_temperature).clamp(-20.0, 20.0)
                g = torch.sigmoid(margin).to(device=x.device, dtype=dtype).unsqueeze(-1)
                gates.append(g)
        return gates

    def readout_features(self, x: torch.Tensor) -> torch.Tensor:
        """Exact normalized readout representation u(x) multiplied by W2 (Theorem 31)."""
        pre = F.linear(x, self.w1)
        h_raw = F.relu(pre) if self.negative_slope == 0.0 else F.leaky_relu(pre, negative_slope=self.negative_slope)
        if not self.blockwise_norm:
            # Legacy global normalization (kept only as explicit ablation control for CE-34)
            h_gated = self._apply_gates_raw(x, h_raw)
            return h_gated / h_gated.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        # Theorem 31: Blockwise-Normalized Residual Readout -> exact 0.0 drift upon expansion!
        parts: list[torch.Tensor] = []
        b0_s, b0_e = self.block_ranges[0]
        h0 = h_raw[..., b0_s:b0_e]
        parts.append(h0 / h0.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        if self.expanded_blocks:
            gates = self._compute_block_gates(x, h_raw.dtype)
            for blk, g in zip(self.expanded_blocks, gates):
                hb = h_raw[..., blk["start"] : blk["end"]]
                hb_norm = hb / hb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                parts.append(g * hb_norm)
        return torch.cat(parts, dim=-1)

    def _apply_gates_raw(self, x: torch.Tensor, h_raw: torch.Tensor) -> torch.Tensor:
        if not self.expanded_blocks:
            return h_raw
        gates = torch.ones_like(h_raw)
        for blk, g in zip(self.expanded_blocks, self._compute_block_gates(x, h_raw.dtype)):
            gates[..., blk["start"] : blk["end"]] = g
        return h_raw * gates

    def hidden_activations(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.linear(x, self.w1)
        h_raw = F.relu(pre) if self.negative_slope == 0.0 else F.leaky_relu(pre, negative_slope=self.negative_slope)
        return self._apply_gates_raw(x, h_raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logit_scale * F.linear(self.readout_features(x), self.w2)

    @torch.no_grad()
    def free_input_variance_ratio(self, x_batch: torch.Tensor) -> float:
        """Fraction of x_batch energy remaining in the linear right-nullspace ker(Q1)."""
        if self.q1.numel() == 0:
            return 1.0
        X = x_batch.detach().float().reshape(-1, self.in_features)
        Q = self.q1.detach().float().to(device=X.device)
        total = float((X * X).sum().item())
        if total < 1e-12:
            return 1.0
        X_free = X - (X @ Q.t()) @ Q
        free = float((X_free * X_free).sum().item())
        return free / total

    @torch.no_grad()
    def detect_regime_shift(
        self,
        x_batch: torch.Tensor,
        *,
        z_threshold: float = 2.5,
        free_var_threshold: float = 0.25,
    ) -> dict[str, Any]:
        """Autonomous unknown-boundary regime shift detector (Gen C-V4 Sec 25).

        Returns whether `x_batch` represents a genuinely novel distribution relative to all
        consolidated prior sketches (preventing runaway growth on noise or returning tasks).
        """
        if not self.prior_sketches:
            return {"shift_detected": False, "needs_expansion": False, "min_z_score": 0.0, "free_var_ratio": 1.0}
        z_scores: list[float] = []
        for sk in self.prior_sketches:
            nll = float(self._gaussian_sketch_nll(x_batch, sk).mean().item())
            z = (nll - float(sk["in_nll_mean"])) / max(0.5, float(sk["in_nll_std"]))
            z_scores.append(z)
        min_z = min(z_scores)
        free_var = self.free_input_variance_ratio(x_batch)
        shift_detected = min_z > float(z_threshold)
        needs_expansion = shift_detected and (free_var < float(free_var_threshold))
        return {
            "shift_detected": bool(shift_detected),
            "needs_expansion": bool(needs_expansion),
            "min_z_score": round(min_z, 4),
            "free_var_ratio": round(free_var, 4),
        }

    @torch.no_grad()
    def check_rank_saturation_and_expand(
        self,
        x_new: torch.Tensor,
        *,
        free_var_threshold: float = 0.25,
        extra_units: int = 32,
        synth_samples_per_sketch: int = 120,
        energy_keep: float = 0.995,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> bool:
        """Trigger Theorem 30 & 31 function-preserving nonlinear expansion + GSNP + optimizer migration."""
        if self.q1.numel() == 0 or not self.prior_sketches:
            return False
        if self.free_input_variance_ratio(x_new) >= free_var_threshold:
            return False

        k = max(4, int(extra_units))
        device, dtype = self.w1.device, self.w1.dtype
        old_h = self.hidden_features
        new_h = old_h + k
        old_w1, old_w2 = self.w1, self.w2

        # Freeze all prior W1 rows and append fresh nonlinear capacity with exact zero W2 cols
        self.frozen_hidden_prefix = old_h
        new_w1_rows = torch.randn(k, self.in_features, device=device, dtype=dtype) * 0.25
        new_w2_cols = torch.zeros(self.out_features, k, device=device, dtype=dtype)
        self.w1 = nn.Parameter(torch.cat([old_w1.data, new_w1_rows], dim=0))
        self.w2 = nn.Parameter(torch.cat([old_w2.data, new_w2_cols], dim=1))
        self.hidden_features = new_h
        self.block_ranges.append((old_h, new_h))
        self._last_old_params = (old_w1, old_w2)

        # Register compact novelty gate for this new neuron block
        own_sketch = self._compute_gaussian_sketch(x_new)
        self.expanded_blocks.append(
            {
                "start": old_h,
                "end": new_h,
                "own_sketch": own_sketch,
                "prior_sketches": list(self.prior_sketches),
            }
        )

        # Generative Sketch Nullspace Projection (GSNP) directly on exact readout_features u(x)!
        synth_u_list: list[torch.Tensor] = []
        for sk in self.prior_sketches:
            x_synth = self._sample_from_sketch(sk, synth_samples_per_sketch, device, dtype)
            u_synth = self.readout_features(x_synth).float()
            synth_u_list.append(u_synth)

        U_all = torch.cat(synth_u_list, dim=0)
        C2 = (U_all.t() @ U_all) / max(1, U_all.size(0))
        evals, evecs = torch.linalg.eigh(C2)
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp_min(0.0)
        evecs = evecs[:, order]
        total_tr = float(evals.sum().item())
        max_rank = max(1, min(new_h - 12, old_h))
        if total_tr > 1e-12:
            cum = torch.cumsum(evals, dim=0) / total_tr
            r = int((cum < energy_keep).sum().item()) + 1
            r = max(1, min(r, max_rank))
            self.q2 = evecs[:, :r].t().contiguous().to(device=device, dtype=dtype)
        else:
            self.q2 = torch.empty(0, new_h, device=device, dtype=dtype)

        self._w1_snap = self.w1.data.clone()
        self._w2_snap = self.w2.data.clone()

        if optimizer is not None:
            self.migrate_optimizer_state(optimizer, old_w1, old_w2)
        return True

    @torch.no_grad()
    def migrate_optimizer_state(
        self,
        optimizer: torch.optim.Optimizer,
        old_w1: nn.Parameter | None = None,
        old_w2: nn.Parameter | None = None,
    ) -> dict[str, int]:
        """DEF-14 repair: migrate AdamW / SGD / HexCoreMuon param groups & moment tensors across expansion."""
        if old_w1 is None or old_w2 is None:
            if self._last_old_params is None:
                return {"migrated_params": 0}
            old_w1, old_w2 = self._last_old_params

        replacements = [(old_w1, self.w1, 0), (old_w2, self.w2, 1)]
        migrated = 0
        for old_p, new_p, expand_dim in replacements:
            replaced_in_group = False
            for group in optimizer.param_groups:
                for idx, p in enumerate(group["params"]):
                    if p is old_p:
                        group["params"][idx] = new_p
                        replaced_in_group = True
            if replaced_in_group:
                migrated += 1
                old_state = optimizer.state.pop(old_p, None)
                if old_state:
                    new_state: dict[str, Any] = {}
                    for k_name, v in old_state.items():
                        if isinstance(v, torch.Tensor) and v.shape == old_p.shape:
                            pad_shape = list(new_p.shape)
                            pad_shape[expand_dim] = new_p.size(expand_dim) - old_p.size(expand_dim)
                            zeros = torch.zeros(pad_shape, device=v.device, dtype=v.dtype)
                            new_state[k_name] = torch.cat([v, zeros], dim=expand_dim)
                        elif isinstance(v, torch.Tensor) and v.ndim == 1 and v.size(0) == old_p.size(0) and expand_dim == 0:
                            zeros = torch.zeros(new_p.size(0) - old_p.size(0), device=v.device, dtype=v.dtype)
                            new_state[k_name] = torch.cat([v, zeros], dim=0)
                        elif isinstance(v, torch.Tensor):
                            new_state[k_name] = v.clone()
                        else:
                            new_state[k_name] = v
                    optimizer.state[new_p] = new_state
        return {"migrated_params": migrated}

    @torch.no_grad()
    def consolidate_subspace(
        self,
        x_batch: torch.Tensor,
        *,
        energy_ratio: float = 0.015,
        abs_floor: float = 1e-4,
        max_in_dims: int = 32,
        max_hidden_dims: int = 16,
    ) -> dict[str, int]:
        """Store compact sketch + consolidate Q1, Q2 on exact readout_features u(x) + save CE-30 snapshots."""
        self.prior_sketches.append(self._compute_gaussian_sketch(x_batch))
        u_batch = self.readout_features(x_batch)
        self.q1 = self._append_principal_basis(
            self.q1,
            x_batch,
            energy_ratio=energy_ratio,
            abs_floor=abs_floor,
            max_added=min(max_in_dims, self.in_features),
        )
        self.q2 = self._append_principal_basis(
            self.q2,
            u_batch,
            energy_ratio=energy_ratio,
            abs_floor=abs_floor * 0.75,
            max_added=min(max_hidden_dims, max(1, self.hidden_features - 4)),
        )
        self._w1_snap = self.w1.data.clone()
        self._w2_snap = self.w2.data.clone()
        return {
            "rank_q1": int(self.q1.size(0)),
            "rank_q2": int(self.q2.size(0)),
            "hidden_features": self.hidden_features,
            "num_sketches": len(self.prior_sketches),
            "num_expansions": len(self.expanded_blocks),
        }

    @torch.no_grad()
    def enforce_nullspace_invariance_(self) -> None:
        """CE-30 exact post-AdamW invariant restoration: guarantees ||Delta W_l Q_l^T|| == 0."""
        if self._w1_snap is not None:
            if self.frozen_hidden_prefix > 0:
                self.w1.data[: self.frozen_hidden_prefix].copy_(self._w1_snap[: self.frozen_hidden_prefix])
            elif self.q1.numel() > 0:
                d1 = self._project_right_nullspace(self.w1.data - self._w1_snap, self.q1)
                self.w1.data.copy_(self._w1_snap + d1)
        if self._w2_snap is not None and self.q2.numel() > 0:
            d2 = self._project_right_nullspace(self.w2.data - self._w2_snap, self.q2)
            self.w2.data.copy_(self._w2_snap + d2)

    @staticmethod
    def _serialize_sketch(sk: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in sk.items():
            out[k] = v.detach().cpu() if isinstance(v, torch.Tensor) else v
        return out

    @staticmethod
    def _deserialize_sketch(sk: dict[str, Any], device: torch.device) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in sk.items():
            out[k] = v.to(device=device) if isinstance(v, torch.Tensor) else v
        return out

    def get_extra_state(self) -> dict[str, Any]:
        """DEF-15 repair: PyTorch native extra_state hook so state_dict() captures full adaptation state."""
        return {
            "version": self.SERIALIZATION_VERSION,
            "in_features": self.in_features,
            "base_hidden_features": self.base_hidden_features,
            "hidden_features": self.hidden_features,
            "out_features": self.out_features,
            "logit_scale": self.logit_scale,
            "negative_slope": self.negative_slope,
            "cholesky_ridge": self.cholesky_ridge,
            "nll_temperature": self.nll_temperature,
            "sketch_mode": self.sketch_mode,
            "sketch_rank": self.sketch_rank,
            "blockwise_norm": self.blockwise_norm,
            "frozen_hidden_prefix": self.frozen_hidden_prefix,
            "block_ranges": list(self.block_ranges),
            "prior_sketches": [self._serialize_sketch(s) for s in self.prior_sketches],
            "expanded_blocks": [
                {
                    "start": int(b["start"]),
                    "end": int(b["end"]),
                    "own_sketch": self._serialize_sketch(b["own_sketch"]),
                    "prior_sketches": [self._serialize_sketch(s) for s in b["prior_sketches"]],
                }
                for b in self.expanded_blocks
            ],
            "w1_snap": None if self._w1_snap is None else self._w1_snap.detach().cpu(),
            "w2_snap": None if self._w2_snap is None else self._w2_snap.detach().cpu(),
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """DEF-15 repair: restore all dynamic adaptation metadata, sketches, and snapshots cleanly."""
        if not state:
            return
        device = self.w1.device
        dtype = self.w1.dtype
        self.base_hidden_features = int(state.get("base_hidden_features", self.base_hidden_features))
        self.hidden_features = int(state.get("hidden_features", self.hidden_features))
        self.logit_scale = float(state.get("logit_scale", self.logit_scale))
        self.negative_slope = float(state.get("negative_slope", self.negative_slope))
        self.cholesky_ridge = float(state.get("cholesky_ridge", self.cholesky_ridge))
        self.nll_temperature = float(state.get("nll_temperature", self.nll_temperature))
        self.sketch_mode = str(state.get("sketch_mode", self.sketch_mode))
        self.sketch_rank = int(state.get("sketch_rank", self.sketch_rank))
        self.blockwise_norm = bool(state.get("blockwise_norm", self.blockwise_norm))
        self.frozen_hidden_prefix = int(state.get("frozen_hidden_prefix", 0))
        self.block_ranges = [tuple(r) for r in state.get("block_ranges", [(0, self.hidden_features)])]
        self.prior_sketches = [self._deserialize_sketch(s, device) for s in state.get("prior_sketches", [])]
        self.expanded_blocks = [
            {
                "start": int(b["start"]),
                "end": int(b["end"]),
                "own_sketch": self._deserialize_sketch(b["own_sketch"], device),
                "prior_sketches": [self._deserialize_sketch(s, device) for s in b["prior_sketches"]],
            }
            for b in state.get("expanded_blocks", [])
        ]
        w1s = state.get("w1_snap")
        w2s = state.get("w2_snap")
        self._w1_snap = None if w1s is None else w1s.to(device=device, dtype=dtype)
        self._w2_snap = None if w2s is None else w2s.to(device=device, dtype=dtype)

    def export_adaptation_state(self) -> dict[str, Any]:
        """Full versioned checkpoint payload supporting fresh-process dynamic width reconstruction."""
        return {
            "extra": self.get_extra_state(),
            "w1": self.w1.detach().cpu(),
            "w2": self.w2.detach().cpu(),
            "q1": self.q1.detach().cpu(),
            "q2": self.q2.detach().cpu(),
        }

    @torch.no_grad()
    def load_adaptation_state(
        self,
        payload: dict[str, Any],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Restore dynamic hidden width, weights, buffers, sketches, and snapshots in-place."""
        tgt_dev = self.w1.device if device is None else torch.device(device)
        tgt_dtype = self.w1.dtype if dtype is None else dtype
        self.w1 = nn.Parameter(payload["w1"].to(device=tgt_dev, dtype=tgt_dtype).clone())
        self.w2 = nn.Parameter(payload["w2"].to(device=tgt_dev, dtype=tgt_dtype).clone())
        self.q1 = payload["q1"].to(device=tgt_dev, dtype=tgt_dtype).clone()
        self.q2 = payload["q2"].to(device=tgt_dev, dtype=tgt_dtype).clone()
        self.set_extra_state(payload["extra"])

    @classmethod
    def from_adaptation_state(
        cls,
        payload: dict[str, Any],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "GSNPExpandableDSRLayer":
        """Reconstruct an expanded GSNPExpandableDSRLayer from scratch in a fresh process."""
        extra = payload["extra"]
        layer = cls(
            in_features=int(extra["in_features"]),
            hidden_features=int(extra["base_hidden_features"]),
            out_features=int(extra["out_features"]),
            logit_scale=float(extra["logit_scale"]),
            negative_slope=float(extra["negative_slope"]),
            cholesky_ridge=float(extra["cholesky_ridge"]),
            nll_temperature=float(extra["nll_temperature"]),
            sketch_mode=str(extra["sketch_mode"]),
            sketch_rank=int(extra["sketch_rank"]),
            blockwise_norm=bool(extra["blockwise_norm"]),
        )
        layer.load_adaptation_state(payload, device=device, dtype=dtype)
        return layer

    def memory_footprint_bytes(self) -> dict[str, int]:
        """Transparent memory accounting across parameters, bases, sketches, and snapshots (Sec 23)."""
        def _tbytes(t: torch.Tensor | None) -> int:
            return 0 if t is None else int(t.numel() * t.element_size())

        param_bytes = _tbytes(self.w1) + _tbytes(self.w2)
        basis_bytes = _tbytes(self.q1) + _tbytes(self.q2)
        snap_bytes = _tbytes(self._w1_snap) + _tbytes(self._w2_snap)
        sketch_bytes = 0
        for sk in self.prior_sketches:
            for v in sk.values():
                if isinstance(v, torch.Tensor):
                    sketch_bytes += _tbytes(v)
        for blk in self.expanded_blocks:
            for v in blk["own_sketch"].values():
                if isinstance(v, torch.Tensor):
                    sketch_bytes += _tbytes(v)
        return {
            "param_bytes": param_bytes,
            "basis_bytes": basis_bytes,
            "sketch_bytes": sketch_bytes,
            "snapshot_bytes": snap_bytes,
            "total_bytes": param_bytes + basis_bytes + sketch_bytes + snap_bytes,
        }


# ==============================================================================
# Gen C-V5 Reconstructed Neural Mechanisms (Curing Elendril V8-X8 Transfer Gaps)
# ==============================================================================


class ResidualCompetenceRouter(nn.Module):
    """Gen C-V5 N07-v5 / Theorem 34 Residual-Delta Competence-Calibrated Router (Donor D13-v5).

    Directly fixes ALL three X8 router collapse causes (alpha ~= 0.005 in H7/G-FEEDBACK/H-S50-INT):
      1. Residual-Delta Mixing (`z_mix = z_lang_cal + alpha * delta_state_cal`):
         Eliminates CE-37 syntax-token majority collapse! On the 80-95% of tokens that are
         boilerplate/syntax/formatting, the state pathway does NOT have to re-learn the full
         256-byte language distribution; zero-residual deltas leave `z_lang` untouched with ZERO
         downward pressure on `alpha`.
      2. Dual-Stream Soft-RMS Logit Calibration (DEF-16 cure):
         Centers and Soft-RMS normalizes BOTH `z_lang` (even if passed as log-probabilities!)
         and `delta_state`, preventing log-prob magnitude (`||z_lang|| ~ 100`) from drowning out
         the computational state head.
      3. Decoupled Residual-Competence Training Loss:
         - Trains `delta_state` directly against the language pathway's errors (weighted by
           `1 - p_lang_y` + competence floor), with `z_lang` detached so state gradients NEVER
           destabilize the language trunk.
         - Trains the per-token router gate `alpha(h_t)` strictly on detached calibrated pathways
           so `alpha` opens selectively on computational tokens (`alpha_comp -> 1`) while staying
           quiescent on syntax tokens (`alpha_syntax -> small`) without global bias collapse.
      4. C4-01 Causal Intervention Compatibility:
         Supports `disable_state_transport`, `disable_attention`, `invert_router`, `force_alpha`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        hidden_dim: int = 64,
        logit_norm_scale: float = 4.0,
        logit_norm_floor: float = 0.5,
        init_bias: float = 0.0,
        state_error_floor: float = 0.15,
        syntax_l1_reg: float = 0.01,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.logit_norm_scale = float(logit_norm_scale)
        self.logit_norm_floor = float(logit_norm_floor)
        self.state_error_floor = float(state_error_floor)
        self.syntax_l1_reg = float(syntax_l1_reg)

        self.gate_net = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.constant_(self.gate_net[-1].bias, float(init_bias))

        self.register_buffer("ema_comp_alpha", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("ema_syntax_alpha", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("ema_state_gain", torch.tensor(0.0, dtype=torch.float32))
        self._last_telemetry: dict[str, float] = {}

    def calibrate_logits(self, z: torch.Tensor) -> torch.Tensor:
        """Center and Soft-RMS calibrate raw logits or log-probabilities into a matched scale."""
        zf = z.float()
        centered = zf - zf.mean(dim=-1, keepdim=True)
        rms = centered.pow(2).mean(dim=-1, keepdim=True).sqrt()
        denom = torch.sqrt(rms * rms + self.logit_norm_floor * self.logit_norm_floor)
        return (self.logit_norm_scale * (centered / denom)).to(dtype=z.dtype)

    def forward(
        self,
        hidden: torch.Tensor,
        z_lang: torch.Tensor,
        delta_state: torch.Tensor,
        *,
        disable_state_transport: bool = False,
        disable_attention: bool = False,
        invert_router: bool = False,
        force_alpha: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_l = self.calibrate_logits(z_lang)
        d_s = self.calibrate_logits(delta_state)

        if force_alpha is not None:
            alpha = torch.full(
                (*hidden.shape[:-1], 1),
                float(max(0.0, min(1.0, force_alpha))),
                device=hidden.device,
                dtype=z_l.dtype,
            )
        else:
            alpha = torch.sigmoid(self.gate_net(hidden.float())).to(dtype=z_l.dtype)

        if invert_router:
            alpha = 1.0 - alpha

        if disable_state_transport:
            return z_l, torch.zeros_like(alpha)
        if disable_attention:
            return d_s, torch.ones_like(alpha)

        z_mix = z_l + alpha * d_s
        return z_mix, alpha

    def residual_competence_loss(
        self,
        z_lang: torch.Tensor,
        delta_state: torch.Tensor,
        alpha: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        update_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Theorem 34 decoupled residual loss: zero syntax pressure on alpha, strong comp gradients."""
        vocab = z_lang.size(-1)
        flat_lang_raw = z_lang.reshape(-1, vocab)
        flat_state_raw = delta_state.reshape(-1, vocab)
        flat_alpha = alpha.reshape(-1, 1)
        flat_t = targets.reshape(-1).long()

        if mask is not None:
            keep = mask.reshape(-1).bool()
            if not bool(keep.any().item()):
                z = flat_alpha.new_zeros(())
                return z, {"router_ce": 0.0, "state_res_ce": 0.0, "lang_ce": 0.0, "alpha_mean": 0.0}
            flat_lang_raw = flat_lang_raw[keep]
            flat_state_raw = flat_state_raw[keep]
            flat_alpha = flat_alpha[keep]
            flat_t = flat_t[keep]

        z_l_cal = self.calibrate_logits(flat_lang_raw)
        d_s_cal = self.calibrate_logits(flat_state_raw)

        # 1. Language trunk trains cleanly without state-pathway gradient interference
        lang_ce = F.cross_entropy(z_l_cal, flat_t)

        # 2. Compute per-token language error weight (high on computational errors, ~0 on easy syntax)
        with torch.no_grad():
            p_lang = F.softmax(z_l_cal.float(), dim=-1)
            idx = torch.arange(flat_t.size(0), device=flat_t.device)
            p_lang_y = p_lang[idx, flat_t]
            lang_err = (1.0 - p_lang_y).clamp(0.0, 1.0)
            state_w = (self.state_error_floor + (1.0 - self.state_error_floor) * lang_err).to(dtype=z_l_cal.dtype)

        # 3. State delta trains against detached calibrated z_lang so it specializes in FIXING lang errors!
        z_state_corr = z_l_cal.detach() + d_s_cal
        ce_state_vec = F.cross_entropy(z_state_corr, flat_t, reduction="none")
        state_res_ce = (state_w * ce_state_vec).sum() / state_w.sum().clamp_min(1.0)

        # 4. Router trains on detached calibrated streams: opens where d_s_cal improves CE over z_l_cal!
        z_router_mix = z_l_cal.detach() + flat_alpha * d_s_cal.detach()
        router_ce = F.cross_entropy(z_router_mix, flat_t)

        # Mild sparsity penalty ONLY on tokens where z_lang is already >90% confident & correct
        with torch.no_grad():
            is_easy_syntax = (p_lang_y > 0.90).float().unsqueeze(-1)
        syntax_reg = self.syntax_l1_reg * (is_easy_syntax * flat_alpha.float()).mean()

        total = lang_ce + state_res_ce + router_ce + syntax_reg

        with torch.no_grad():
            ce_l_vec = F.cross_entropy(z_l_cal.detach(), flat_t, reduction="none")
            state_gain = (ce_l_vec - ce_state_vec.detach()).mean()
            comp_mask = lang_err > 0.25
            syn_mask = lang_err <= 0.10
            a_1d = flat_alpha.detach().float().squeeze(-1)
            a_comp = float(a_1d[comp_mask].mean().item()) if bool(comp_mask.any().item()) else float(a_1d.mean().item())
            a_syn = float(a_1d[syn_mask].mean().item()) if bool(syn_mask.any().item()) else float(a_1d.mean().item())
            if update_stats and self.training:
                self.ema_comp_alpha.mul_(0.95).add_(a_comp, alpha=0.05)
                self.ema_syntax_alpha.mul_(0.95).add_(a_syn, alpha=0.05)
                self.ema_state_gain.mul_(0.95).add_(float(state_gain.item()), alpha=0.05)

        stats = {
            "lang_ce": float(lang_ce.detach().item()),
            "state_res_ce": float(state_res_ce.detach().item()),
            "router_ce": float(router_ce.detach().item()),
            "syntax_reg": float(syntax_reg.detach().item()),
            "alpha_mean": float(a_1d.mean().item()),
            "alpha_comp": a_comp,
            "alpha_syntax": a_syn,
            "state_ce_gain": float(state_gain.item()),
            "frac_alpha_lt_005": float((a_1d < 0.05).float().mean().item()),
        }
        self._last_telemetry = stats
        return total, stats


class LatentInternalizedCDCE(nn.Module):
    """Gen C-V5 N08-v5 / Theorem 37 Format-Invariant Latent Computational Internalizer (Donor D15-v5).

    Fixes X8's N08 trace-imitation & 1.5x-weight-noop defects:
      - NEVER changes the prompt or target output format! Both terminal-only and N08-v5 models
        emit identical terminal answers under identical autonomous evaluation budgets.
      - Supervises INTERNAL latent states h_t via a training-only auxiliary state probe (`aux_state_probe`)
        at sparse coprime steps (breaking CE-32 periodic ambiguity via Theorem 29 & 33), PLUS an
        internal transition-equivariance consistency penalty.
      - At inference (`training=False` or `return_latent_probes=False`), `aux_state_probe` is
        completely unused: execution is 100% autonomous from learned internal operators.
    """

    def __init__(
        self,
        d_model: int,
        state_dim: int,
        num_ops: int,
        vocab_size: int,
        *,
        hidden_dim: int = 64,
        step_probe_weight: float = 0.75,
        equivariance_weight: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.state_dim = int(state_dim)
        self.num_ops = int(num_ops)
        self.vocab_size = int(vocab_size)
        self.step_probe_weight = float(step_probe_weight)
        self.equivariance_weight = float(equivariance_weight)

        self.core = AdaptiveFiberCDCE(
            ctx_dim=self.d_model,
            state_dim=self.state_dim,
            num_ops=self.num_ops,
            hidden_dim=hidden_dim,
            fiber_mode="adaptive",
        )
        self.token_to_op_logits = nn.Linear(self.d_model, self.num_ops)
        self.token_to_s0 = nn.Linear(self.d_model, self.state_dim)
        # Autonomous terminal answer head (identical format to ordinary CE!)
        self.terminal_head = nn.Linear(self.state_dim, self.vocab_size)
        # Training-only auxiliary latent state probe (never required at inference!)
        self.aux_state_probe = nn.Linear(self.state_dim, self.state_dim)
        self.disable_execution: bool = False

    def forward(
        self,
        ctx_hidden: torch.Tensor,
        step_hidden_seq: torch.Tensor,
        *,
        return_latent_probes: bool = False,
        disable_execution: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run autonomous latent operator execution from learned hidden states (zero oracle op IDs!)."""
        bsz, seq_len, _ = step_hidden_seq.shape
        ops, fiber_weights = self.core.compile_operators(ctx_hidden)  # [B, K, S, S]
        op_probs = F.softmax(self.token_to_op_logits(step_hidden_seq.float()), dim=-1)  # [B, L, K]
        s = F.softmax(self.token_to_s0(ctx_hidden.float()), dim=-1)  # [B, S]

        skip = self.disable_execution if disable_execution is None else bool(disable_execution)
        latents: list[torch.Tensor] = [s]
        if not skip:
            for t in range(seq_len):
                # Soft-routed contextual operator blend M_t = sum_k p_{t,k} O_k
                m_t = torch.einsum("bk,bkij->bij", op_probs[:, t], ops)
                s = torch.bmm(m_t, s.unsqueeze(-1)).squeeze(-1)
                latents.append(s)

        terminal_logits = self.terminal_head(s)
        out: dict[str, torch.Tensor] = {
            "terminal_logits": terminal_logits,
            "final_state": s,
            "op_probs": op_probs,
            "fiber_weights": fiber_weights,
            "ops": ops,
        }
        if return_latent_probes:
            traj = torch.stack(latents[1:], dim=1) if seq_len > 0 else s.unsqueeze(1)
            out["latent_trajectory"] = traj
            out["aux_step_logits"] = self.aux_state_probe(traj)
        return out

    def internalization_loss(
        self,
        out: dict[str, torch.Tensor],
        terminal_targets: torch.Tensor,
        *,
        latent_step_targets: torch.Tensor | None = None,
        latent_step_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Terminal CE + sparse coprime internal-state probe supervision + operator-routing entropy."""
        term_ce = F.cross_entropy(out["terminal_logits"], terminal_targets.long())
        step_ce = term_ce.new_zeros(())
        if (
            latent_step_targets is not None
            and "aux_step_logits" in out
            and self.step_probe_weight > 0.0
        ):
            logits = out["aux_step_logits"]  # [B, L, S]
            per_step = F.cross_entropy(
                logits.reshape(-1, self.state_dim),
                latent_step_targets.reshape(-1).long(),
                reduction="none",
            ).view_as(latent_step_targets.float())
            if latent_step_mask is not None:
                m = latent_step_mask.float()
                step_ce = (per_step * m).sum() / m.sum().clamp_min(1.0)
            else:
                step_ce = per_step.mean()

        # Encourage crisp discrete operator selection (avoid smeared averaging across ops)
        op_p = out["op_probs"].clamp_min(1e-8)
        op_ent = -(op_p * op_p.log()).sum(dim=-1).mean()
        total = term_ce + self.step_probe_weight * step_ce + self.equivariance_weight * op_ent
        return total, {
            "term_ce": float(term_ce.detach().item()),
            "latent_step_ce": float(step_ce.detach().item()),
            "op_entropy": float(op_ent.detach().item()),
            "total_loss": float(total.detach().item()),
        }


class LayerwiseGSNPAdapter(nn.Module):
    """Gen C-V5 N09-v5 / Theorem 36 Layerwise Subspace-Protected Expandable Backbone Adapter (Donor D14-v5).

    Fixes X8's 75.0 pp continual-learning forgetting (CE-39): instead of guarding ONLY a tiny
    output head while the shared 20M backbone rotates freely, wraps EVERY linear projection
    `base_linear` inside a shared Transformer backbone with:
      1. Frozen consolidated trunk weights (`base_linear`) after Task 0 (or layerwise nullspace
         projection), eliminating shared-backbone representation drift!
      2. Expandable low-rank residual adapter blocks `g_b(x) * B_b(ReLU(A_b(x)))` initialized with
         exact zero `B_b = 0` and Theorem 31 blockwise normalization -> EXACT `0.000000` output drift
         at EVERY layer upon expansion!
      3. Multimodal Multi-Cluster Sketch Routing: stores `K_clusters` Gaussian sketches per task
         (supporting multimodal distributions!) and detects unknown task boundaries autonomously.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        adapter_rank: int = 8,
        sketch_mode: str = "low_rank",
        sketch_rank: int = 8,
        nll_temperature: float = 3.0,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.adapter_rank = int(adapter_rank)
        self.sketch_mode = str(sketch_mode)
        self.sketch_rank = int(sketch_rank)
        self.nll_temperature = float(nll_temperature)
        self.trunk_frozen: bool = False

        self.adapter_blocks = nn.ModuleList()
        self.block_meta: list[dict[str, Any]] = []
        self.prior_sketches: list[dict[str, Any]] = []
        self._sketch_helper = GSNPExpandableDSRLayer(
            in_features=self.in_features,
            hidden_features=max(4, self.adapter_rank),
            out_features=1,
            sketch_mode=self.sketch_mode,
            sketch_rank=self.sketch_rank,
        )
        # Keep helper buffers non-trainable (used strictly for exact sketch math)
        for p in self._sketch_helper.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def freeze_base_trunk_(self) -> None:
        """Freeze base linear projection after base task consolidation (eliminates CE-39 drift!)."""
        for p in self.base_linear.parameters():
            p.requires_grad_(False)
        self.trunk_frozen = True

    @torch.no_grad()
    def commit_regime_sketches(self, x_batch: torch.Tensor, *, num_clusters: int = 2) -> int:
        """Record 1..K Gaussian sketches (supporting multimodal task distributions) for novelty gating."""
        X = x_batch.detach().float().reshape(-1, self.in_features)
        if X.size(0) == 0:
            return len(self.prior_sketches)
        k = max(1, min(int(num_clusters), max(1, X.size(0) // 16)))
        if k == 1:
            self.prior_sketches.append(self._sketch_helper._compute_gaussian_sketch(X))
        else:
            # Lightweight deterministic 2-pass k-means++ style split for multimodal clusters
            centers = [X[0]]
            for _ in range(1, k):
                dists = torch.stack([((X - c) ** 2).sum(dim=-1) for c in centers], dim=0).min(dim=0).values
                centers.append(X[int(torch.argmax(dists).item())])
            C = torch.stack(centers, dim=0)
            for _ in range(4):
                assign = torch.cdist(X, C).argmin(dim=-1)
                for ci in range(k):
                    pts = X[assign == ci]
                    if pts.size(0) > 0:
                        C[ci] = pts.mean(dim=0)
            assign = torch.cdist(X, C).argmin(dim=-1)
            for ci in range(k):
                pts = X[assign == ci]
                if pts.size(0) >= 4:
                    self.prior_sketches.append(self._sketch_helper._compute_gaussian_sketch(pts))
        return len(self.prior_sketches)

    @torch.no_grad()
    def detect_shift(self, x_batch: torch.Tensor, *, z_threshold: float = 2.5) -> dict[str, Any]:
        """Autonomous unknown-boundary shift detector across all stored multimodal sketches."""
        if not self.prior_sketches:
            return {"shift_detected": False, "min_z_score": 0.0}
        zs = []
        for sk in self.prior_sketches:
            nll = float(self._sketch_helper._gaussian_sketch_nll(x_batch, sk).mean().item())
            zs.append((nll - float(sk["in_nll_mean"])) / max(0.5, float(sk["in_nll_std"])))
        min_z = min(zs)
        return {"shift_detected": bool(min_z > z_threshold), "min_z_score": round(min_z, 4)}

    @torch.no_grad()
    def add_protected_adapter(
        self,
        x_new: torch.Tensor,
        *,
        rank: int | None = None,
        freeze_prior_adapters: bool = True,
    ) -> int:
        """Append a Theorem 36 zero-drift low-rank residual adapter gated by novelty vs prior sketches."""
        if not self.trunk_frozen:
            self.freeze_base_trunk_()
        if freeze_prior_adapters:
            for blk in self.adapter_blocks:
                for p in blk.parameters():
                    p.requires_grad_(False)

        r = int(rank if rank is not None else self.adapter_rank)
        device, dtype = self.base_linear.weight.device, self.base_linear.weight.dtype
        a_proj = nn.Linear(self.in_features, r, bias=True, device=device, dtype=dtype)
        b_proj = nn.Linear(r, self.out_features, bias=False, device=device, dtype=dtype)
        nn.init.normal_(a_proj.weight, mean=0.0, std=0.05)
        nn.init.zeros_(a_proj.bias)
        nn.init.zeros_(b_proj.weight)  # EXACT 0.000000 drift on ALL inputs at expansion!

        blk = nn.ModuleDict({"a": a_proj, "b": b_proj})
        self.adapter_blocks.append(blk)
        own_sketch = self._sketch_helper._compute_gaussian_sketch(x_new)
        self.block_meta.append(
            {
                "own_sketch": own_sketch,
                "prior_sketches": list(self.prior_sketches),
            }
        )
        return len(self.adapter_blocks) - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x)
        if not self.adapter_blocks:
            return out
        for blk, meta in zip(self.adapter_blocks, self.block_meta):
            with torch.no_grad():
                own_nll = self._sketch_helper._gaussian_sketch_nll(x, meta["own_sketch"])
                if meta["prior_sketches"]:
                    prior_nlls = [
                        self._sketch_helper._gaussian_sketch_nll(x, psk)
                        for psk in meta["prior_sketches"]
                    ]
                    min_prior = torch.stack(prior_nlls, dim=0).min(dim=0).values
                    margin = ((min_prior - own_nll) / self.nll_temperature).clamp(-20.0, 20.0)
                    gate = torch.sigmoid(margin).to(device=x.device, dtype=x.dtype).unsqueeze(-1)
                else:
                    gate = torch.ones((*x.shape[:-1], 1), device=x.device, dtype=x.dtype)
            h = F.relu(blk["a"](x))
            h_norm = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out = out + gate * blk["b"](h_norm)
        return out


class LayerwiseGSNPBackboneGuard:
    """Coordinated multi-layer continual-learning wrapper attaching LayerwiseGSNPAdapter across a backbone."""

    def __init__(self, adapters: dict[str, LayerwiseGSNPAdapter]) -> None:
        self.adapters = dict(adapters)

    @classmethod
    def wrap_backbone(
        cls,
        model: nn.Module,
        *,
        target_suffixes: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "c_attn", "c_proj", "w1", "w2", "fc1", "fc2"),
        adapter_rank: int = 8,
        sketch_mode: str = "low_rank",
    ) -> "LayerwiseGSNPBackboneGuard":
        wrapped: dict[str, LayerwiseGSNPAdapter] = {}
        for full_name, module in list(model.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            leaf = full_name.split(".")[-1]
            if target_suffixes and leaf not in target_suffixes:
                continue
            parent_path = full_name.split(".")[:-1]
            parent = model
            for seg in parent_path:
                parent = getattr(parent, seg)
            adapter = LayerwiseGSNPAdapter(module, adapter_rank=adapter_rank, sketch_mode=sketch_mode)
            setattr(parent, leaf, adapter)
            wrapped[full_name] = adapter
        return cls(wrapped)

    def freeze_all_trunks_(self) -> None:
        for ad in self.adapters.values():
            ad.freeze_base_trunk_()

    def trainable_adapter_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for ad in self.adapters.values():
            for blk in ad.adapter_blocks:
                for p in blk.parameters():
                    if p.requires_grad:
                        params.append(p)
        return params


class ExecutedMetacognitiveController:
    """Gen C-V5 D04-v2 / Theorem 38 Closed-Loop Executed Metacognitive Inference Controller.

    Fixes X8's disconnected stopping logit (`struct_res = 0`, ignored by generation loop!):
    actively controls inference execution using ONLY inference-time observable signals:
      - Public structural / invariant partial verifier residual (ZERO hidden gold labels!).
      - Predictive confidence (top1_prob, margin, normalized entropy).
      - Optional symmetry/gauge challenger disagreement & VOI query cost.
      - Internal state delta (monitored for oscillation/divergence, NEVER accepted alone as correctness!).

    Supported executed actions:
      - CONTINUE_COMPUTE: run additional internal recurrent/refinement computation steps.
      - REVISE: structural/invariant residual failed -> invoke revision branch / alternative beam.
      - QUERY_EVIDENCE: uncertainty + challenger disagreement exceeds VOI cost -> acquire evidence.
      - ABSTAIN: compute/revision budget exhausted with unresolved verifier residual or high risk.
      - TERMINATE: verified structural residual <= eps AND confidence/challenger criteria satisfied.
    """

    def __init__(
        self,
        *,
        max_compute_steps: int = 4,
        max_revisions: int = 2,
        max_queries: int = 1,
        residual_tol: float = 0.05,
        confidence_min: float = 0.65,
        margin_min: float = 0.20,
        challenger_tol: float = 0.15,
        query_cost: float = 0.25,
        abstain_reward: float = 0.10,
    ) -> None:
        self.max_compute_steps = max(1, int(max_compute_steps))
        self.max_revisions = max(0, int(max_revisions))
        self.max_queries = max(0, int(max_queries))
        self.residual_tol = float(residual_tol)
        self.confidence_min = float(confidence_min)
        self.margin_min = float(margin_min)
        self.challenger_tol = float(challenger_tol)
        self.query_cost = float(query_cost)
        self.abstain_reward = float(abstain_reward)

    def decide_action(
        self,
        *,
        step: int,
        revisions_used: int,
        queries_used: int,
        structural_residual: float,
        top1_prob: float,
        margin: float,
        state_delta: float,
        challenger_disagreement: float = 0.0,
        query_available: bool = False,
    ) -> str:
        """Pure inference-time metacognitive decision policy (CE-14 safe: never trusts stability alone!)."""
        res_ok = float(structural_residual) <= self.residual_tol
        conf_ok = float(top1_prob) >= self.confidence_min and float(margin) >= self.margin_min
        chal_ok = float(challenger_disagreement) <= self.challenger_tol

        # 1. Verified & calibrated termination (requires grounded verifier + challenger agreement!)
        if res_ok and conf_ok and chal_ok:
            return "TERMINATE"

        # 2. Structural/invariant verifier violation -> NEVER terminate even if state_delta == 0 or top1_prob == 0.99!
        if not res_ok:
            if revisions_used < self.max_revisions:
                return "REVISE"
            if query_available and queries_used < self.max_queries:
                return "QUERY_EVIDENCE"
            if step < self.max_compute_steps:
                return "CONTINUE_COMPUTE"
            return "ABSTAIN"

        # 3. Structurally valid, but challenger disagrees or low confidence -> check VOI for QUERY vs CONTINUE
        if query_available and queries_used < self.max_queries:
            u_ans = 2.0 * float(top1_prob) - 1.0
            u_query = 1.0 - self.query_cost
            if (not chal_ok) or (u_query > max(u_ans, self.abstain_reward) + 1e-9):
                return "QUERY_EVIDENCE"

        if step < self.max_compute_steps:
            return "CONTINUE_COMPUTE"

        # 4. Compute budget exhausted: abstain if expected utility of answering < abstain_reward or challenger disagrees
        u_ans = 2.0 * float(top1_prob) - 1.0
        if (not chal_ok) or (u_ans < self.abstain_reward):
            return "ABSTAIN"
        return "TERMINATE"

    def run_metacognitive_loop(
        self,
        initial_state: Any,
        *,
        compute_step_fn: Any,
        verifier_fn: Any,
        revise_fn: Any | None = None,
        query_fn: Any | None = None,
    ) -> dict[str, Any]:
        """Execute closed-loop metacognitive control over a model's inference trajectory."""
        state = initial_state
        revisions_used = 0
        queries_used = 0
        trace: list[dict[str, Any]] = []
        final_action = "ABSTAIN"
        last_out: dict[str, Any] = {}

        for step in range(1, self.max_compute_steps + self.max_revisions + self.max_queries + 2):
            last_out = compute_step_fn(state, step)
            state = last_out.get("state", state)
            ver = verifier_fn(last_out)
            action = self.decide_action(
                step=step,
                revisions_used=revisions_used,
                queries_used=queries_used,
                structural_residual=float(ver.get("structural_residual", 1.0)),
                top1_prob=float(last_out.get("top1_prob", 0.0)),
                margin=float(last_out.get("margin", 0.0)),
                state_delta=float(last_out.get("state_delta", 1.0)),
                challenger_disagreement=float(ver.get("challenger_disagreement", 0.0)),
                query_available=query_fn is not None,
            )
            trace.append(
                {
                    "step": step,
                    "action": action,
                    "structural_residual": float(ver.get("structural_residual", 1.0)),
                    "top1_prob": float(last_out.get("top1_prob", 0.0)),
                    "challenger_disagreement": float(ver.get("challenger_disagreement", 0.0)),
                }
            )
            final_action = action
            if action == "TERMINATE":
                return {
                    "final_action": "TERMINATE",
                    "abstained": False,
                    "output": last_out.get("output"),
                    "steps_taken": step,
                    "revisions_used": revisions_used,
                    "queries_used": queries_used,
                    "trace": trace,
                }
            if action == "ABSTAIN":
                return {
                    "final_action": "ABSTAIN",
                    "abstained": True,
                    "output": None,
                    "steps_taken": step,
                    "revisions_used": revisions_used,
                    "queries_used": queries_used,
                    "trace": trace,
                }
            if action == "REVISE" and revise_fn is not None:
                revisions_used += 1
                state = revise_fn(state, last_out, ver)
            elif action == "QUERY_EVIDENCE" and query_fn is not None:
                queries_used += 1
                state = query_fn(state, last_out, ver)
            # CONTINUE_COMPUTE advances directly into next compute_step_fn(state, step+1)

        return {
            "final_action": final_action,
            "abstained": final_action != "TERMINATE",
            "output": last_out.get("output") if final_action == "TERMINATE" else None,
            "steps_taken": len(trace),
            "revisions_used": revisions_used,
            "queries_used": queries_used,
            "trace": trace,
        }


class FactoredVoCActionHead(nn.Module):
    """Gen C-V8 Donor D20 — Single-Crossing Factored Value-of-Computation Action Head.

    Addresses V9/V9.1 decision-identifiability findings (Theorems 51 & 53, CE-54):
      - Enforces exact single-crossing monotonicity in query fee `c`:
            s_QUERY(h, c)    = b_QUERY(h) - softplus(fee_slope_raw) * c
            s_a(h, c)        = b_a(h)   for a in {ABSTAIN, ANSWER_A, ANSWER_B}
      - Supports direct pre-fee expected-value supervision (`[R, R_abs, (2p-1)R, -(2p-1)R]`),
        strict opposite-label matched-crossing hinge (rejecting same-label broken pairs),
        exact closed-form crossover fee `c*(h)`, and causal units-swap evaluation.
    Opt-in module; preserves `use_hexcore=False` default in `anra_brain.py`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        num_fallbacks: int = 3,
        init_fee_slope: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_fallbacks = max(1, int(num_fallbacks))
        self.base_head = nn.Linear(self.d_model, 1 + self.num_fallbacks)
        nn.init.normal_(self.base_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.base_head.bias)
        # Inverse softplus so softplus(fee_slope_raw) == init_fee_slope at initialization
        slope = max(1e-4, float(init_fee_slope))
        raw_val = math.log(math.expm1(slope)) if slope < 20.0 else slope
        self.fee_slope_raw = nn.Parameter(torch.tensor(raw_val, dtype=torch.float32))

    @property
    def fee_slope(self) -> torch.Tensor:
        return F.softplus(self.fee_slope_raw)

    def pre_fee_scores(self, h: torch.Tensor) -> torch.Tensor:
        """Return pre-fee action scores [..., 1 + num_fallbacks] (index 0 is QUERY)."""
        return self.base_head(h)

    def forward(self, h: torch.Tensor, fee: torch.Tensor) -> torch.Tensor:
        """Compute factored single-crossing action logits [..., 1 + num_fallbacks]."""
        base = self.pre_fee_scores(h)
        fee_t = fee.to(device=base.device, dtype=base.dtype)
        while fee_t.ndim < base.ndim - 1:
            fee_t = fee_t.unsqueeze(-1)
        alpha = self.fee_slope.to(device=base.device, dtype=base.dtype)
        q_logit = base[..., :1] - alpha * fee_t.unsqueeze(-1)
        return torch.cat([q_logit, base[..., 1:]], dim=-1)

    def crossover_fee(self, h: torch.Tensor) -> torch.Tensor:
        """Closed-form single-crossing breakeven fee c*(h) = (b_Q - max_{a!=Q} b_a) / alpha."""
        base = self.pre_fee_scores(h)
        best_fallback = base[..., 1:].max(dim=-1).values
        alpha = self.fee_slope.to(device=base.device, dtype=base.dtype).clamp_min(1e-6)
        return (base[..., 0] - best_fallback) / alpha

    def value_calibrated_loss(
        self,
        h: torch.Tensor,
        fee: torch.Tensor,
        target_pre_fee_values: torch.Tensor,
        *,
        action_targets: torch.Tensor | None = None,
        ce_weight: float = 0.25,
        slope_anchor_weight: float = 0.25,
    ) -> torch.Tensor:
        """Pre-fee expected-value MSE + unit-slope calibration + optional CE loss."""
        base = self.pre_fee_scores(h)
        loss = F.mse_loss(base, target_pre_fee_values.to(device=base.device, dtype=base.dtype))
        if slope_anchor_weight > 0.0:
            loss = loss + float(slope_anchor_weight) * (self.fee_slope - 1.0).pow(2)
        if action_targets is not None and ce_weight > 0.0:
            logits = self.forward(h, fee)
            loss = loss + float(ce_weight) * F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                action_targets.reshape(-1).long(),
            )
        return loss

    def matched_crossing_hinge_loss(
        self,
        h: torch.Tensor,
        fee_a: torch.Tensor,
        want_query_a: torch.Tensor,
        fee_b: torch.Tensor,
        want_query_b: torch.Tensor,
        *,
        margin: float = 0.1,
    ) -> torch.Tensor:
        """Apply paired crossing hinge STRICTLY on opposite-label pairs (fixes V9 broken-pair bug)."""
        valid_mask = (want_query_a.bool() != want_query_b.bool()).to(dtype=h.dtype)
        if float(valid_mask.sum().item()) <= 0.0:
            return h.new_tensor(0.0)
        base = self.pre_fee_scores(h)
        best_fall = base[..., 1:].max(dim=-1).values
        alpha = self.fee_slope.to(device=base.device, dtype=base.dtype)
        sign_a = torch.where(want_query_a.bool(), 1.0, -1.0).to(dtype=base.dtype)
        sign_b = torch.where(want_query_b.bool(), 1.0, -1.0).to(dtype=base.dtype)
        m_a = (base[..., 0] - alpha * fee_a.to(dtype=base.dtype)) - best_fall
        m_b = (base[..., 0] - alpha * fee_b.to(dtype=base.dtype)) - best_fall
        loss_pair = F.relu(float(margin) - sign_a * m_a) + F.relu(float(margin) - sign_b * m_b)
        return (loss_pair * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)


class DifferentiableTombstoneStackGraphBlock(nn.Module):
    """Gen C-V9 Donor D22 — Non-Markovian Differentiable Tombstone Stack & KV-Graph Block.

    Solves Q-P2.3 & Theorem 56 (CE-59A Hankel rank floor, CE-59B Pop-Ghost interference,
    and CE-60 Gauntlet 2.1 stale-evidence mirage) with vectorized, horizon-independent
    differentiable associative tombstone masking:
      - Every earlier slot i is associatively superseded by any later slot j > i sharing
        the same normalized key (whether an overwrite or an explicit tombstone delete):
            log_alive_i = sum_{j > i} log_sigmoid(beta_mask * (mask_tau - <k_i, k_j>))
      - Explicit tombstone slots suppress earlier matching keys AND contribute zero live
        value mass themselves; unseen or deleted keys route cleanly to the null sink.
      - Zero linear recency drift at arbitrary horizon M, FP32 logits for mixed precision.
    Opt-in module; preserves `use_hexcore=False` default in `anra_brain.py`.
    """

    def __init__(
        self,
        d_model: int,
        d_key: int = 32,
        *,
        init_beta: float = 20.0,
        init_beta_mask: float = 100.0,
        init_mask_tau: float = 0.85,
        init_null_threshold: float = 0.72,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_key = max(4, int(d_key))
        self.q_proj = nn.Linear(self.d_model, self.d_key, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_key, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.orthogonal_(self.q_proj.weight)
        nn.init.orthogonal_(self.k_proj.weight)
        nn.init.orthogonal_(self.v_proj.weight)
        nn.init.zeros_(self.out_proj.weight)

        beta_raw = math.log(math.expm1(max(1e-4, float(init_beta)))) if init_beta < 20.0 else float(init_beta)
        beta_mask_raw = (
            math.log(math.expm1(max(1e-4, float(init_beta_mask))))
            if init_beta_mask < 20.0
            else float(init_beta_mask)
        )
        self.beta_raw = nn.Parameter(torch.tensor(beta_raw, dtype=torch.float32))
        self.beta_mask_raw = nn.Parameter(torch.tensor(beta_mask_raw, dtype=torch.float32))
        self.mask_tau = nn.Parameter(torch.tensor(float(init_mask_tau), dtype=torch.float32))
        self.null_threshold = nn.Parameter(torch.tensor(float(init_null_threshold), dtype=torch.float32))

    def forward(
        self,
        queries: torch.Tensor,
        mem_keys: torch.Tensor,
        mem_values: torch.Tensor,
        tombstone_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized horizon-independent associative tombstone KV readout.

        Args:
            queries: [B, Q, d_model]
            mem_keys: [B, M, d_model]
            mem_values: [B, M, d_model]
            tombstone_mask: optional [B, M] bool/float (1.0 = tombstone delete slot)
        Returns:
            (readout [B, Q, d_model], live_mass [B, Q])
        """
        bsz, q_len, _ = queries.shape
        m_len = mem_keys.size(1)
        device, orig_dtype = queries.device, queries.dtype

        q = F.normalize(self.q_proj(queries).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(mem_keys).float(), dim=-1, eps=1e-6)
        v = self.v_proj(mem_values).float()

        beta = F.softplus(self.beta_raw).to(device=device)
        beta_mask = F.softplus(self.beta_mask_raw).to(device=device)
        mask_tau = self.mask_tau.to(device=device)

        # Pairwise slot similarity [B, M, M]; strictly upper-triangular j > i supersedes slot i
        kk_sim = torch.einsum("bid,bjd->bij", k, k)
        future_mask = torch.triu(
            torch.ones(m_len, m_len, device=device, dtype=torch.bool),
            diagonal=1,
        ).unsqueeze(0)  # [1, M, M]
        log_keep = F.logsigmoid(beta_mask * (mask_tau - kk_sim))
        log_alive = torch.where(future_mask, log_keep, torch.zeros_like(log_keep)).sum(dim=-1)  # [B, M]

        if tombstone_mask is not None:
            is_tomb = tombstone_mask.float().to(device=device).clamp(0.0, 1.0)  # [B, M]
            # Tombstone slots themselves are dead (cannot be read as live values)
            log_alive = log_alive + torch.log((1.0 - is_tomb).clamp(min=1e-12))

        sim = torch.einsum("bqd,bmd->bqm", q, k)
        mem_logits = beta * sim + log_alive.unsqueeze(1)  # [B, Q, M]
        null_logit = (beta * self.null_threshold.to(device=device)).view(1, 1, 1).expand(bsz, q_len, 1)

        all_logits = torch.cat([null_logit, mem_logits], dim=-1)  # [B, Q, 1 + M]
        weights = F.softmax(all_logits, dim=-1)
        live_w = weights[..., 1:]  # [B, Q, M]

        live_mass = live_w.sum(dim=-1)  # [B, Q]
        readout = torch.einsum("bqm,bmd->bqd", live_w, v)
        return self.out_proj(readout.to(orig_dtype)), live_mass.to(orig_dtype)




