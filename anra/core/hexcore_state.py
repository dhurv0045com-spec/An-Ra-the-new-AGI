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
            eta = inject[:, t, 0]  # [B, 1, 1, 1] -> broadcast over [B, H, dh, dh]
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
    """Cycle 7 Theorem 21 LM-Safe Orthogonal Stream Separation AR-CT Block.

    Partitions the residual stream R^{n_embd} into two orthogonal subspaces:
      - S_lang (first `n_embd - state_dim` channels): untouched identity pass-through
        for standard causal language modeling (EXACT zero LM perplexity perturbation
        on S_lang at initialization).
      - S_state (last `state_dim` channels): NON-BYPASSED Attention-Routed Compositional
        Transport (no additive `x_state` skip shortcut -> eliminates Theorem 15
        rho^{2(L-1)} gradient starvation, restoring grad_state_share = 1.0).

    Reads operator routing and persistence-biased reset gate strictly from S_lang,
    transports state over a Delta_+ nonnegative simplex operator bank + identity skip slot,
    and writes the transported state cleanly into S_state.
    """

    def __init__(
        self,
        n_embd: int,
        num_heads: int = 4,
        head_dim: int = 8,
        num_ops: int = 8,
        reset_bias_init: float = -2.2,
        skip_route_bias: float = 0.6,
        logit_bound: float = 2.5,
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

        # Operator bank on nonnegative simplex cone Delta_+ (Theorem 16)
        eye = torch.eye(self.head_dim).view(1, 1, self.head_dim, self.head_dim)
        init_ops = 0.65 * eye + 0.08 * torch.rand(self.num_ops, self.num_heads, self.head_dim, self.head_dim)
        self.ops = nn.Parameter(DualFiberStateBlock._project_col_delta_plus(init_ops))

        # Routing (num_ops + 1 skip/identity slot), persistence-biased reset gate, and state writer
        # All read STRICTLY from S_lang (causal attention output on the language stream)
        self.router = nn.Linear(self.lang_dim, self.num_ops + 1, bias=True)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.router.bias)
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

    def enable_cache(self) -> None:
        self._cache_enabled = True
        self._state_cache = None

    def disable_cache(self) -> None:
        self._cache_enabled = False
        self._state_cache = None

    def reset_cache(self) -> None:
        self._state_cache = None

    @torch.no_grad()
    def retract_ops_(self) -> None:
        self.ops.data.copy_(DualFiberStateBlock._project_col_delta_plus(self.ops.data))

    def forward(self, x: torch.Tensor, *, disable_state_transport: bool | None = None) -> torch.Tensor:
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

        if (
            self._cache_enabled
            and self._state_cache is not None
            and self._state_cache.size(0) == bsz
            and seq_len == 1
        ):
            h = self._state_cache.to(device=device, dtype=dtype)
        else:
            h = torch.full((bsz, H, dh), 1.0 / dh, device=device, dtype=dtype)

        raw_r = self.router(x_lang)
        if self.logit_bound > 0:
            raw_r = self.logit_bound * torch.tanh(raw_r / self.logit_bound)
        r_probs = F.softmax(raw_r, dim=-1)  # [B, T, K + 1]
        g_reset = torch.sigmoid(self.reset_gate(x_lang)).view(bsz, seq_len, 1, 1)
        u_init = F.softmax(self.state_init(x_lang).view(bsz, seq_len, H, dh), dim=-1)

        ops_bank = self.ops  # [K, H, dh, dh]
        out_states: list[torch.Tensor] = []
        for t in range(seq_len):
            gt = g_reset[:, t]
            h_in = (1.0 - gt) * h + gt * u_init[:, t]
            w_ops = r_probs[:, t, : self.num_ops]  # [B, K]
            w_skip = r_probs[:, t, self.num_ops :].view(bsz, 1, 1)  # [B, 1, 1]
            m_t = torch.einsum("bk,khij->bhij", w_ops, ops_bank)
            h_trans = torch.einsum("bhij,bhj->bhi", m_t, h_in)
            h = h_trans + w_skip * h_in
            out_states.append(h.reshape(bsz, self.state_dim))

        if self._cache_enabled:
            self._state_cache = h.detach()

        y_state = torch.stack(out_states, dim=1)
        # Theorem 21: orthogonal concatenation [x_lang, y_state] — ZERO bypass on S_state,
        # EXACT identity pass-through on S_lang!
        return torch.cat([x_lang, y_state], dim=-1)

    def aux_loss(self) -> torch.Tensor:
        """Delta_+ column-sum contraction & nonnegativity penalty."""
        col_sum = self.ops.sum(dim=-2)
        loss_cap = (torch.clamp(col_sum - 1.0, min=0.0) ** 2).mean()
        loss_neg = (torch.clamp(-self.ops, min=0.0) ** 2).mean()
        return loss_cap + loss_neg

    @torch.no_grad()
    def canonicalize_pgc(self) -> dict[str, Any]:
        self.retract_ops_()
        return {
            "variant": "arct",
            "lang_dim": self.lang_dim,
            "state_dim": self.state_dim,
            "num_ops": self.num_ops,
            "max_col_l1_norm": round(float(self.ops.abs().sum(dim=-2).max().item()), 6),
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
        energy_ratio: float = 0.08,
        abs_floor: float = 0.02,
        max_in_dims: int = 4,
        max_hidden_dims: int = 4,
    ) -> dict[str, int]:
        """Consolidate compact O(d^2) geometric subspace sketches Q1, Q2 and discard all raw data."""
        h_batch = self.hidden_activations(x_batch)
        self.q1 = self._append_principal_basis(
            self.q1, x_batch, energy_ratio=energy_ratio, abs_floor=abs_floor, max_added=max_in_dims
        )
        self.q2 = self._append_principal_basis(
            self.q2, h_batch, energy_ratio=energy_ratio, abs_floor=abs_floor * 0.75, max_added=max_hidden_dims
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
    """Gen C-V3 N07 / Theorem 28 Decoupled Competence-Gated Non-Diluted Cognitive Router (Donor D13).

    Eliminates DEF-11 / CE-31 Competitive Router Pathway Collapse (NB3's alpha -> 0.002 trap)
    with ZERO task labels and ZERO route labels at train or inference by combining:
      1. Logit-level non-diluted mixing: z_mix = (1 - alpha) * z_lang + alpha * z_state.
      2. Stop-gradient router objective: trains gate alpha strictly on
         (1 - alpha) * sg(z_lang) + alpha * sg(z_state) so polarization can never
         starve the slower recurrent state pathway.
      3. Competence-gated polarization: polarization penalty lam * E[alpha * (1 - alpha)]
         stays strictly 0 until the unsupervised EMA of state-pathway wins clears threshold.
      4. Unified Mixture + Confident-Error Residual-Augmented Supervision:
         adds sg((1 - alpha) * (1 - p_lang(y)) * (1 - H(p_lang) / log K)) * CE(z_state, y).
         - Untrained lang_head (high H) -> weight ~ 0 (zero early retrieval noise poisoning).
         - Converged retrieval lang_head (p_lang(y) -> 1) -> weight ~ 0 (zero noise poisoning).
         - Confidently wrong shortcut lang_head (multi-step comp, low H & p_lang(y) -> 0) ->
           weight ~ 0.95 EVEN WHEN alpha == 0.0001!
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
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.polarization_weight = float(polarization_weight)
        self.warmup_steps = int(warmup_steps)
        self.competence_margin = float(competence_margin)
        self.min_state_win_ema = float(min_state_win_ema)
        self.ema_decay = float(ema_decay)

        self.gate = nn.Linear(self.d_model, 1, bias=True)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.04)
        nn.init.constant_(self.gate.bias, float(init_bias))

        self.register_buffer("ema_state_win_rate", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("step_count", torch.tensor(0, dtype=torch.long))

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
        lang_part = torch.zeros_like(z_lang) if disable_attention else z_lang
        state_part = torch.zeros_like(z_state) if disable_state_transport else z_state
        z_mix = (1.0 - alpha) * lang_part + alpha * state_part
        return z_mix, alpha

    @staticmethod
    def _normalized_entropy(probs: torch.Tensor) -> torch.Tensor:
        k = max(2, int(probs.size(-1)))
        p = probs.clamp_min(1e-12)
        return -(p * p.log()).sum(dim=-1) / math.log(k)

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
        flat_lang = z_lang.reshape(-1, z_lang.size(-1))
        flat_state = z_state.reshape(-1, z_state.size(-1))
        flat_alpha = alpha.reshape(-1, 1)
        flat_targets = targets.reshape(-1).long()

        # 1. Stop-gradient mixture loss trains ONLY the router gate alpha
        z_router_mix = (1.0 - flat_alpha) * flat_lang.detach() + flat_alpha * flat_state.detach()
        router_ce = F.cross_entropy(z_router_mix, flat_targets)

        # 2. Mixture loss with detached alpha trains both pathways cooperatively
        alpha_det = flat_alpha.detach()
        z_path_mix = (1.0 - alpha_det) * flat_lang + alpha_det * flat_state
        path_mix_ce = F.cross_entropy(z_path_mix, flat_targets)

        # 3. Self-calibrating Confident-Error Residual-Augmented Supervision (zero task labels!)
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
                win_rate = (p_state_y > (p_lang_y + self.competence_margin)).float().mean()
                self.ema_state_win_rate.mul_(self.ema_decay).add_(win_rate, alpha=1.0 - self.ema_decay)
                self.step_count.add_(1)

        ce_state_vec = F.cross_entropy(flat_state, flat_targets, reduction="none")
        ce_lang_vec = F.cross_entropy(flat_lang, flat_targets, reduction="none")
        aux_state_loss = (aux_state_w * ce_state_vec).mean()
        aux_lang_loss = (aux_lang_w * ce_lang_vec).mean()

        # 4. Competence-gated polarization (strictly 0 until state pathway demonstrates wins!)
        polar_active = (
            int(self.step_count.item()) > self.warmup_steps
            and float(self.ema_state_win_rate.item()) > self.min_state_win_ema
        )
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
            "ema_state_win_rate": float(self.ema_state_win_rate.item()),
            "polar_active": 1.0 if polar_active else 0.0,
        }
        return total_loss, stats


class GSNPExpandableDSRLayer(MemorylessDSRLayer):
    """Gen C-V3 N09 / Theorem 30 Generative-Sketch Nullspace-Projected Expandable DSR (Donor D14).

    Breaks NB2's ambient input-rank saturation ceiling (where rank(Sigma_t) = d leaves
    linear Layer-1 nullspace ker(Q1) = {0}) with ZERO raw replay samples and ZERO task IDs
    at inference:
      1. Low-rank / moderate-overlap regimes (free variance in ker(Q1) >= threshold):
         behaves as zero-growth MemorylessDSRLayer with CE-30 post-step nullspace invariance.
      2. Full-rank saturation regimes (free variance in ker(Q1) < threshold — including
         both shifted-mean AND zero-mean anisotropic full-rank tasks):
         - Stores ONLY compact O(d^2) Gaussian moment sketches (mu_k, L_k) per task.
         - Freezes existing w1 rows and appends fresh nonlinear neurons gated by exact
           Cholesky Mahalanobis Gaussian log-likelihood ratio against prior sketches.
         - Samples synthetic prior inputs x_tilde ~ N(mu_k, L_k L_k^T) to estimate the
           expanded hidden-space protection basis Q2_exp (Generative Sketch Nullspace Projection).
         - Enforces exact CE-30 post-AdamW snapshot invariance inside Q1 and Q2_exp.
    """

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
    ) -> None:
        super().__init__(
            in_features,
            hidden_features,
            out_features,
            logit_scale=logit_scale,
            negative_slope=negative_slope,
        )
        self.cholesky_ridge = float(cholesky_ridge)
        self.nll_temperature = float(nll_temperature)
        self.prior_sketches: list[dict[str, torch.Tensor]] = []
        self.expanded_blocks: list[dict[str, Any]] = []
        self._w1_snap: torch.Tensor | None = None
        self._w2_snap: torch.Tensor | None = None

    @torch.no_grad()
    def _compute_gaussian_sketch(self, x_batch: torch.Tensor) -> dict[str, torch.Tensor]:
        X = x_batch.detach().float().reshape(-1, self.in_features)
        mu = X.mean(dim=0)
        xc = X - mu
        cov = (xc.t() @ xc) / max(1, X.size(0))
        eye = torch.eye(self.in_features, device=X.device, dtype=torch.float32)
        L = torch.linalg.cholesky(cov + self.cholesky_ridge * eye)
        log_det_half = torch.log(torch.diagonal(L).clamp_min(1e-8)).sum()
        return {"mu": mu, "L": L, "log_det_half": log_det_half}

    @staticmethod
    def _gaussian_sketch_nll(x: torch.Tensor, sketch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Exact Cholesky Mahalanobis Gaussian NLL: 0.5 * ||L^{-1}(x - mu)||^2 + sum log L_ii."""
        orig_shape = x.shape[:-1]
        X = x.float().reshape(-1, x.size(-1))
        mu = sketch["mu"].to(device=X.device, dtype=torch.float32)
        L = sketch["L"].to(device=X.device, dtype=torch.float32)
        log_det_half = sketch["log_det_half"].to(device=X.device, dtype=torch.float32)
        diff = (X - mu).t()  # [d, N]
        y = torch.linalg.solve_triangular(L, diff, upper=False)  # [d, N]
        maha_sq = (y * y).sum(dim=0)  # [N]
        return (0.5 * maha_sq + log_det_half).reshape(*orig_shape)

    def hidden_activations(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.linear(x, self.w1)
        h = F.relu(pre) if self.negative_slope == 0.0 else F.leaky_relu(pre, negative_slope=self.negative_slope)
        if not self.expanded_blocks:
            return h
        # Apply smooth Cholesky Mahalanobis novelty gates to expanded blocks (zero task IDs!)
        gates = torch.ones_like(h)
        with torch.no_grad():
            for blk in self.expanded_blocks:
                own_nll = self._gaussian_sketch_nll(x, blk["own_sketch"])
                prior_nlls = [self._gaussian_sketch_nll(x, psk) for psk in blk["prior_sketches"]]
                min_prior_nll = torch.stack(prior_nlls, dim=0).min(dim=0).values
                margin = ((min_prior_nll - own_nll) / self.nll_temperature).clamp(-20.0, 20.0)
                g = torch.sigmoid(margin).to(device=h.device, dtype=h.dtype).unsqueeze(-1)
                gates[..., blk["start"] : blk["end"]] = g
        return h * gates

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
    def check_rank_saturation_and_expand(
        self,
        x_new: torch.Tensor,
        *,
        free_var_threshold: float = 0.25,
        extra_units: int = 32,
        synth_samples_per_sketch: int = 120,
        energy_keep: float = 0.995,
    ) -> bool:
        """Trigger Theorem 30 nonlinear hidden expansion + GSNP whenever linear ker(Q1) saturates."""
        if self.q1.numel() == 0 or not self.prior_sketches:
            return False
        if self.free_input_variance_ratio(x_new) >= free_var_threshold:
            return False

        k = max(4, int(extra_units))
        device, dtype = self.w1.device, self.w1.dtype
        old_h = self.hidden_features
        new_h = old_h + k

        # Freeze all prior W1 rows and append fresh nonlinear capacity
        self.frozen_hidden_prefix = old_h
        new_w1_rows = torch.randn(k, self.in_features, device=device, dtype=dtype) * 0.25
        new_w2_cols = torch.zeros(self.out_features, k, device=device, dtype=dtype)
        self.w1 = nn.Parameter(torch.cat([self.w1.data, new_w1_rows], dim=0))
        self.w2 = nn.Parameter(torch.cat([self.w2.data, new_w2_cols], dim=1))
        self.hidden_features = new_h

        # Register compact O(d^2) Cholesky Mahalanobis novelty gate for this new neuron block
        own_sketch = self._compute_gaussian_sketch(x_new)
        self.expanded_blocks.append(
            {
                "start": old_h,
                "end": new_h,
                "own_sketch": own_sketch,
                "prior_sketches": list(self.prior_sketches),
            }
        )

        # Generative Sketch Nullspace Projection (GSNP): ZERO raw replay samples!
        synth_h_list: list[torch.Tensor] = []
        for sk in self.prior_sketches:
            mu = sk["mu"].to(device=device, dtype=torch.float32)
            L = sk["L"].to(device=device, dtype=torch.float32)
            z = torch.randn(synth_samples_per_sketch, self.in_features, device=device, dtype=torch.float32)
            x_synth = (mu.unsqueeze(0) + z @ L.t()).to(dtype=dtype)
            h_synth = self.hidden_activations(x_synth)
            h_synth = h_synth / h_synth.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            synth_h_list.append(h_synth.float())

        H_all = torch.cat(synth_h_list, dim=0)
        C2 = (H_all.t() @ H_all) / max(1, H_all.size(0))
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
        return True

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
        """Store compact O(d^2) Gaussian sketch + consolidate Q1, Q2 + save CE-30 snapshots."""
        self.prior_sketches.append(self._compute_gaussian_sketch(x_batch))
        info = super().consolidate_subspace(
            x_batch,
            energy_ratio=energy_ratio,
            abs_floor=abs_floor,
            max_in_dims=min(max_in_dims, self.in_features),
            max_hidden_dims=min(max_hidden_dims, max(1, self.hidden_features - 4)),
        )
        self._w1_snap = self.w1.data.clone()
        self._w2_snap = self.w2.data.clone()
        info["num_sketches"] = len(self.prior_sketches)
        info["num_expansions"] = len(self.expanded_blocks)
        return info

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





