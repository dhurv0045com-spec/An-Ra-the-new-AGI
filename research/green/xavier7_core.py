"""Xavier 7 native unified single-backbone Hexcore-Transformer, MuonV4 optimizer,
online sensor self-calibrator, Viterbi-HMM temporal decoder, and factored VoC head.

Architectural upgrades over Xavier 5 (dual 22M copy) and Xavier 6 (external hook adapters):
1. Native in-block ContractiveStateScan (HexBlock-v8, M-THM-06) with parallel O(log T)
   associative prefix scan and strict spectral contraction 0 < a_t < 1.
2. RMSNorm + QK-Norm Multi-Head Attention + SwiGLU FFN (Theorem V10-4 multiplicative
   context-feature separability for orthogonal continual retention).
3. In-block SubspaceLinearV7 (CSB-GSNP v2, M-THM-09) with POST-PRECONDITIONING full-width
   nullspace update projection + automatic asymmetric-init SFPE (M-THM-07, exact 0.0 drift).
4. OnlineSensorCalibrator (buffer-only, zero dead params): unsupervised ZCA/Cholesky whitening
   to canonical clean digit-channel statistics, rescuing gain_crosstalk & sign_shear before
   the first gradient step.
5. Vectorized Viterbi-HMM temporal decoding over the active world model T(s, a) to bootstrap
   accurate pseudo-labels even when single-frame accuracy drops below 40%.
6. Detached FactoredVoCHead (M-THM-06, M-THM-12) for calibrated {ANSWER, QUERY, ABSTAIN, REPAIR}.
7. HexCoreMuonV4Torch: decoupled quintic Newton-Schulz orthogonalization + Weyl spectral cap
   for 2D hidden weights, un-starved AdamW for gates/norms/biases/projections.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _digit_bits(targets: torch.Tensor) -> torch.Tensor:
    shifts = torch.tensor([6, 4, 2, 0], device=targets.device)
    return (targets[:, None] >> shifts) & 3


@dataclass
class Xavier7Config:
    d_model: int = 512
    n_layers: int = 7
    n_heads: int = 8
    d_ff: int = 1024
    d_state: int = 256
    adapter_rank: int = 32
    max_prot_rank: int = 64
    gate_rank: int = 64
    in_dim: int = 30
    out_dim: int = 5
    seq_len: int = 4
    dropout: float = 0.0
    adapter_start_layer: int = 3  # Top 4 of 7 layers (or top 1 of 2 in tiny)
    scale: str = "20m"

    @classmethod
    def for_scale(cls, scale: str = "20m") -> "Xavier7Config":
        if scale == "20m":
            return cls(
                d_model=512,
                n_layers=7,
                n_heads=8,
                d_ff=1024,
                d_state=256,
                adapter_rank=32,
                max_prot_rank=64,
                gate_rank=64,
                adapter_start_layer=3,
                scale="20m",
            )
        if scale == "tiny":
            return cls(
                d_model=64,
                n_layers=2,
                n_heads=4,
                d_ff=128,
                d_state=32,
                adapter_rank=8,
                max_prot_rank=16,
                gate_rank=16,
                adapter_start_layer=1,
                scale="tiny",
            )
        raise ValueError(f"unknown Xavier7Config scale: {scale!r}")

    def validate(self) -> None:
        if self.d_state < self.d_model // 2:
            raise ValueError(
                f"HexBlock-v8 requires d_state ({self.d_state}) >= d_model // 2 ({self.d_model // 2})"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")


class RMSNorm(nn.Module):
    """FP32-safe RMS normalization without mean centering."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(dtype=x.dtype) * self.weight


# Canonical clean digit prototype pattern used by Xavier 1..7 sensors
_CANONICAL_PATTERN = torch.tensor(
    [
        [0.0, 1.0, -0.5, 0.2],
        [0.1, -0.2, 1.0, 0.3],
        [-0.5, 0.3, 0.1, 1.0],
        [1.0, 0.1, 0.3, -0.4],
    ],
    dtype=torch.float32,
)


class OnlineSensorCalibrator(nn.Module):
    """Unsupervised per-channel affine/ZCA self-calibrator (buffer-only, zero dead params).

    Maintains canonical clean 4-channel digit statistics (mean, covariance square root)
    and updates online running statistics via EMA on incoming shifted observations.
    When drift exceeds `drift_threshold`, aligns incoming covariance/mean back to the
    canonical clean frame via regularized symmetric whitening + canonical coloring.
    """

    def __init__(
        self,
        ema_alpha: float = 0.08,
        reg: float = 0.04,
        drift_threshold: float = 0.28,
        min_count: int = 16,
    ):
        super().__init__()
        self.ema_alpha = float(ema_alpha)
        self.reg = float(reg)
        self.drift_threshold = float(drift_threshold)
        self.min_count = int(min_count)
        self.enabled = True
        self.register_buffer("canon_proto", _CANONICAL_PATTERN.clone())
        self.register_buffer(
            "sign_grid",
            torch.tensor(
                [[1.0 if (m >> b) & 1 == 0 else -1.0 for b in range(4)] for m in range(16)],
                dtype=torch.float32,
            ),
        )
        self.register_buffer("canon_mean", _CANONICAL_PATTERN.mean(0).clone())
        c_centered = _CANONICAL_PATTERN - self.canon_mean
        c_cov = (c_centered.T @ c_centered) / 4.0 + 0.09 * torch.eye(4)
        self.register_buffer("canon_cov", c_cov)
        evals, evecs = torch.linalg.eigh(c_cov)
        c_sqrt = evecs @ torch.diag(torch.clamp(evals, min=1e-6).sqrt()) @ evecs.T
        self.register_buffer("canon_sqrt", c_sqrt)
        self.register_buffer("online_mean", self.canon_mean.clone())
        self.register_buffer("online_cov", c_cov.clone())
        self.register_buffer("seen_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("last_drift", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("whitening_mat", torch.eye(4, dtype=torch.float32))
        self.register_buffer("best_sign", torch.ones(4, dtype=torch.float32))
        self.register_buffer("align_active", torch.tensor(False, dtype=torch.bool))

    def set_enabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    @torch.no_grad()
    def fit_canonical(self, clean_views: torch.Tensor) -> None:
        """Optionally update canonical statistics from clean pilot/archive views."""
        xf = clean_views.detach().float().reshape(-1, 4)
        if xf.shape[0] < 8:
            return
        mean = xf.mean(0)
        centered = xf - mean
        cov = (centered.T @ centered) / max(1, xf.shape[0] - 1)
        evals, evecs = torch.linalg.eigh(cov + 1e-4 * torch.eye(4, device=cov.device))
        c_sqrt = evecs @ torch.diag(torch.clamp(evals, min=1e-6).sqrt()) @ evecs.T
        self.canon_mean.copy_(mean.to(self.canon_mean.device))
        self.canon_cov.copy_(cov.to(self.canon_cov.device))
        self.canon_sqrt.copy_(c_sqrt.to(self.canon_sqrt.device))
        self.reset_online()

    @torch.no_grad()
    def reset_online(self) -> None:
        self.online_mean.copy_(self.canon_mean)
        self.online_cov.copy_(self.canon_cov)
        self.seen_count.zero_()
        self.last_drift.zero_()
        self.whitening_mat.copy_(torch.eye(4, device=self.whitening_mat.device))
        self.best_sign.fill_(1.0)
        self.align_active.fill_(False)

    @torch.no_grad()
    def _recompute_transform(self, sample_x: torch.Tensor | None = None) -> None:
        mean_shift = (self.online_mean - self.canon_mean).norm()
        cov_shift = (self.online_cov - self.canon_cov).norm() / (
            self.canon_cov.norm().clamp_min(1e-6)
        )
        drift = mean_shift + cov_shift
        self.last_drift.copy_(drift)
        if int(self.seen_count.item()) >= self.min_count:
            dev = self.online_cov.device
            cov_r = self.online_cov + self.reg * torch.eye(4, device=dev)
            evals, evecs = torch.linalg.eigh(cov_r)
            inv_sqrt = evecs @ torch.diag(torch.clamp(evals, min=1e-4).rsqrt()) @ evecs.T
            best_s = torch.ones(4, device=dev, dtype=torch.float32)
            sign_gain = 0.0
            if sample_x is not None and sample_x.shape[0] >= 16:
                xf = sample_x.detach().float().to(dev).reshape(-1, 4)
                xw = (xf - self.online_mean) @ inv_sqrt
                proto = self.canon_proto.to(dev)
                cm = self.canon_mean.to(dev)
                cs = self.canon_sqrt.to(dev)
                # Score all 16 diagonal polarity matrices S in {-1,+1}^4 by prototype fit
                # with a mild Occam penalty (0.02 per flipped sign) so unflipped regimes keep +1.
                best_score = float("inf")
                plus_score = float("inf")
                for si in range(16):
                    s = self.sign_grid[si].to(dev)
                    cand = (xw * s) @ cs + cm
                    dist_e = float(torch.cdist(cand, proto).min(dim=1).values.square().mean().item())
                    pen = 0.02 * float((s < 0).sum().item())
                    sc = dist_e + pen
                    if si == 0:
                        plus_score = dist_e
                    if sc < best_score:
                        best_score = sc
                        best_s = s
                if bool((best_s < 0).any().item()):
                    cand_b = (xw * best_s) @ cs + cm
                    b_dist = float(torch.cdist(cand_b, proto).min(dim=1).values.square().mean().item())
                    sign_gain = plus_score - b_dist
            has_polarity_fix = bool((best_s < 0).any().item()) and sign_gain > 0.15
            if float(drift.item()) > self.drift_threshold or has_polarity_fix:
                use_s = best_s if (has_polarity_fix or not bool((best_s < 0).any().item())) else torch.ones(4, device=dev)
                mat = inv_sqrt @ torch.diag(use_s) @ self.canon_sqrt
                self.whitening_mat.copy_(mat)
                self.best_sign.copy_(use_s)
                self.align_active.fill_(True)
                return
        self.whitening_mat.copy_(torch.eye(4, device=self.whitening_mat.device))
        self.best_sign.fill_(1.0)
        self.align_active.fill_(False)

    @torch.no_grad()
    def observe_batch(self, x: torch.Tensor) -> float:
        """Update running online statistics from an unlabeled batch [B, 16]."""
        xf = x.detach().float().reshape(-1, 4)
        n = xf.shape[0]
        if n == 0:
            return float(self.last_drift.item())
        b_mean = xf.mean(0).to(self.online_mean.device)
        centered = xf.to(self.online_mean.device) - b_mean
        b_cov = (centered.T @ centered) / max(1, n)
        if int(self.seen_count.item()) == 0:
            alpha = 1.0 if n >= 32 else min(0.5, self.ema_alpha * 4.0)
        else:
            alpha = min(0.35, self.ema_alpha * max(1.0, math.sqrt(n / 16.0)))
        self.online_mean.lerp_(b_mean, alpha)
        self.online_cov.lerp_(b_cov, alpha)
        self.seen_count.add_(n)
        self._recompute_transform(sample_x=xf)
        return float(self.last_drift.item())

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled or not bool(self.align_active.item()):
            return x
        shape = x.shape
        xf = x.float().reshape(-1, 4, 4)
        flat = xf.reshape(-1, 4)
        dev = xf.device
        aligned = (xf - self.online_mean.to(dev)) @ self.whitening_mat.to(
            dev
        ) + self.canon_mean.to(dev)
        # Per-batch drift gate: prevent corrupting clean archive/replay anchor queries while drifted.
        if flat.shape[0] >= 8:
            if bool((self.best_sign < 0).any().item()):
                proto = self.canon_proto.to(dev)
                raw_d = float(torch.cdist(flat, proto).min(dim=1).values.square().mean().item())
                aln_d = float(torch.cdist(aligned.reshape(-1, 4), proto).min(dim=1).values.square().mean().item())
                if raw_d <= aln_d * 1.15:
                    return x
            else:
                b_mean = flat.mean(0)
                om = self.online_mean.to(dev)
                cm = self.canon_mean.to(dev)
                if (b_mean - cm).norm() * 1.15 < (b_mean - om).norm():
                    return x
                if flat.shape[0] >= 16:
                    bc = flat - b_mean
                    b_cov = (bc.T @ bc) / flat.shape[0]
                    if (b_cov - self.canon_cov.to(dev)).norm() * 1.15 < (
                        b_cov - self.online_cov.to(dev)
                    ).norm():
                        return x
        return aligned.reshape(shape).to(dtype=x.dtype)


class SubspaceLinearV7(nn.Module):
    """Linear layer with native in-block Q1-orthogonal adapter + post-preconditioning
    nullspace update projection (M-THM-09) + asymmetric-init SFPE (M-THM-07).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 32,
        max_prot_rank: int = 64,
        bias: bool = False,
        use_adapter: bool = True,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(max(1, in_features))
            nn.init.uniform_(self.bias, -bound, bound)

        self.use_adapter = bool(use_adapter)
        self.adapter_enabled = True
        self.rank = int(min(rank, max(1, min(in_features, out_features)))) if use_adapter else 0
        self.max_prot_rank = (
            int(min(max_prot_rank, max(1, in_features // 2))) if use_adapter else 0
        )

        if self.use_adapter:
            # Tiny nonzero b_fast ensures step-0 gradient reaches a_fast (GAUNTLET v4 A02!)
            self.a_fast = nn.Parameter(
                torch.randn(self.rank, self.in_features) / math.sqrt(self.in_features)
            )
            self.b_fast = nn.Parameter(torch.randn(self.out_features, self.rank) * 1e-4)
            self.register_buffer("a_slow", self.a_fast.detach().clone())
            self.register_buffer("b_slow", self.b_fast.detach().clone())
            self.register_buffer("q1", torch.zeros(self.in_features, 0))
            self.register_buffer("prot_rank", torch.tensor(0, dtype=torch.long))
            self.expansions = 0
        else:
            self.register_parameter("a_fast", None)
            self.register_parameter("b_fast", None)
            self.register_buffer("q1", torch.zeros(0, 0))
            self.register_buffer("prot_rank", torch.tensor(0, dtype=torch.long))
            self.expansions = 0

    def project_input(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_adapter or self.q1.shape[1] == 0:
            return x
        q = self.q1.to(dtype=x.dtype, device=x.device)
        return x - (x @ q) @ q.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.use_adapter and self.adapter_enabled:
            xp = self.project_input(x)
            out = out + F.linear(F.linear(xp, self.a_fast), self.b_fast)
        return out

    @torch.no_grad()
    def set_subspace(self, activations: torch.Tensor, energy_threshold: float = 0.88, max_rank: int | None = None) -> int:
        if not self.use_adapter:
            return 0
        cap = self.max_prot_rank if max_rank is None else min(int(max_rank), self.max_prot_rank)
        flat = activations.detach().float().reshape(-1, self.in_features)
        if flat.shape[0] == 0 or cap <= 0:
            self.q1 = torch.zeros(self.in_features, 0, device=self.a_fast.device)
            self.prot_rank.zero_()
            return 0
        _, s, vh = torch.linalg.svd(flat, full_matrices=False)
        energy = s.square()
        total = float(energy.sum().item())
        if total <= 1e-12:
            self.q1 = torch.zeros(self.in_features, 0, device=self.a_fast.device)
            self.prot_rank.zero_()
            return 0
        cum = torch.cumsum(energy, dim=0) / total
        k = int((cum < energy_threshold).sum().item()) + 1
        k = max(1, min(k, cap, vh.shape[0]))
        self.q1 = vh[:k].T.contiguous().to(device=self.a_fast.device, dtype=torch.float32)
        self.prot_rank.fill_(k)
        self.project_fast_weights_()
        self.a_slow.copy_(self.a_fast.detach())
        return k

    @torch.no_grad()
    def project_fast_weights_(self) -> None:
        if not self.use_adapter or self.q1.shape[1] == 0:
            return
        q = self.q1.to(dtype=self.a_fast.dtype, device=self.a_fast.device)
        self.a_fast.sub_((self.a_fast @ q) @ q.T)

    @torch.no_grad()
    def project_fast_grads_(self) -> None:
        if not self.use_adapter or self.q1.shape[1] == 0 or self.a_fast.grad is None:
            return
        q = self.q1.to(dtype=self.a_fast.grad.dtype, device=self.a_fast.grad.device)
        self.a_fast.grad.sub_((self.a_fast.grad @ q) @ q.T)

    @torch.no_grad()
    def project_post_step_update_(self, a_prev: torch.Tensor) -> None:
        """Theorem V10-3b / M-THM-09: Post-preconditioning full-width nullspace projection.

        Prevents AdamW/Muon diagonal scaling from rotating delta_a back into span(Q1).
        """
        if not self.use_adapter or self.q1.shape[1] == 0:
            return
        q = self.q1.to(dtype=self.a_fast.dtype, device=self.a_fast.device)
        delta = self.a_fast.detach() - a_prev.to(device=self.a_fast.device, dtype=self.a_fast.dtype)
        delta_proj = delta - (delta @ q) @ q.T
        self.a_fast.copy_(a_prev.to(device=self.a_fast.device, dtype=self.a_fast.dtype) + delta_proj)

    @torch.no_grad()
    def expand_if_saturated(
        self,
        threshold: float = 0.75,
        add_rank: int = 8,
        force: bool = False,
        max_total_rank: int = 96,
    ) -> int:
        """M-THM-07 Asymmetric-Init SFPE: new a_fast rows full-rank orthogonal to Q1,
        new b_fast columns exact 0.0 -> EXACT 0.0 logit drift upon expansion!
        """
        if not self.use_adapter:
            return 0
        sat = float(self.prot_rank.item()) / float(max(1, self.rank))
        if (not force and sat <= threshold) or self.rank >= max_total_rank:
            return 0
        grow = min(int(add_rank), max_total_rank - self.rank)
        if grow <= 0:
            return 0
        dev, dt = self.a_fast.device, self.a_fast.dtype
        new_a = torch.randn(grow, self.in_features, device=dev, dtype=dt) / math.sqrt(
            self.in_features
        )
        if self.q1.shape[1] > 0:
            q = self.q1.to(device=dev, dtype=dt)
            new_a = new_a - (new_a @ q) @ q.T
        # Exact zero output columns guarantee 0.0 logit drift at the instant of expansion
        new_b = torch.zeros(self.out_features, grow, device=dev, dtype=dt)
        a_cat = torch.cat([self.a_fast.detach(), new_a], dim=0)
        b_cat = torch.cat([self.b_fast.detach(), new_b], dim=1)
        a_slow_cat = torch.cat([self.a_slow.detach(), new_a.clone()], dim=0)
        b_slow_cat = torch.cat([self.b_slow.detach(), new_b.clone()], dim=1)
        self.a_fast = nn.Parameter(a_cat)
        self.b_fast = nn.Parameter(b_cat)
        self.a_slow = a_slow_cat
        self.b_slow = b_slow_cat
        self.rank += grow
        self.expansions += 1
        return grow

    @torch.no_grad()
    def consolidate_fast_to_slow_(self, eta: float = 0.5) -> None:
        if not self.use_adapter:
            return
        self.a_slow.lerp_(self.a_fast.detach(), eta)
        self.b_slow.lerp_(self.b_fast.detach(), eta)

    @torch.no_grad()
    def snapshot_fast_to_slow_(self) -> None:
        if not self.use_adapter:
            return
        self.a_slow.copy_(self.a_fast.detach())
        self.b_slow.copy_(self.b_fast.detach())

    @torch.no_grad()
    def rollback_fast_to_slow_(self) -> None:
        if not self.use_adapter:
            return
        self.a_fast.copy_(self.a_slow)
        self.b_fast.copy_(self.b_slow)


def parallel_contractive_scan(a_seq: torch.Tensor, b_seq: torch.Tensor) -> torch.Tensor:
    """Vectorized O(log T) Hillis-Steele associative prefix scan for s_t = a_t * s_{t-1} + b_t.

    Shapes: a_seq, b_seq: [B, T, D], with 0 <= a_seq <= 1.
    Zero Python token-by-token loop; autograd-safe (no in-place mutation).
    """
    seq_len = a_seq.shape[1]
    a_cur = a_seq
    b_cur = b_seq
    offset = 1
    while offset < seq_len:
        a_hi = a_cur[:, offset:] * a_cur[:, :-offset]
        b_hi = a_cur[:, offset:] * b_cur[:, :-offset] + b_cur[:, offset:]
        a_cur = torch.cat([a_cur[:, :offset], a_hi], dim=1)
        b_cur = torch.cat([b_cur[:, :offset], b_hi], dim=1)
        offset <<= 1
    return b_cur


def sequential_contractive_scan(a_seq: torch.Tensor, b_seq: torch.Tensor) -> torch.Tensor:
    """Exact sequential reference recurrence for verifying parallel_contractive_scan parity."""
    seq_len = a_seq.shape[1]
    s = torch.zeros_like(b_seq[:, 0])
    outs = []
    for t in range(seq_len):
        s = a_seq[:, t] * s + b_seq[:, t]
        outs.append(s)
    return torch.stack(outs, dim=1)


class ContractiveStateScan(nn.Module):
    """Native HexBlock-v8 contractive state scan fused via compact near-zero residual gate."""

    def __init__(self, d_model: int, d_state: int, gate_rank: int = 64):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.wa = nn.Linear(d_model, d_state, bias=True)
        self.wb = nn.Linear(d_model, d_state, bias=False)
        self.wc = nn.Linear(d_state, d_model, bias=False)
        # Compact residual gate initialized tiny-nonzero so step-0 grad reaches wa/wb/wc/w_gate_a
        self.w_gate_a = nn.Linear(d_model, gate_rank, bias=False)
        self.w_gate_b = nn.Linear(gate_rank, d_model, bias=True)
        nn.init.normal_(self.w_gate_a.weight, std=1.0 / math.sqrt(d_model))
        nn.init.normal_(self.w_gate_b.weight, std=1e-4)
        nn.init.zeros_(self.w_gate_b.bias)
        self.disabled = False

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        if self.disabled:
            return torch.zeros_like(x_norm)
        a_seq = torch.sigmoid(self.wa(x_norm))  # Strictly in (0, 1) -> ||A_t||_2 <= 1
        b_seq = self.wb(x_norm)
        s_seq = parallel_contractive_scan(a_seq, b_seq)
        proj = self.wc(s_seq)
        gate = torch.tanh(self.w_gate_b(F.silu(self.w_gate_a(x_norm))))
        return gate * proj


class QKNormAttention(nn.Module):
    """Multi-head self-attention with per-head QK RMSNorm."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        use_adapter: bool = False,
        adapter_rank: int = 32,
        max_prot_rank: int = 64,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = SubspaceLinearV7(
            d_model,
            d_model,
            rank=adapter_rank,
            max_prot_rank=max_prot_rank,
            bias=False,
            use_adapter=use_adapter,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        qkv = self.qkv_proj(x).view(bsz, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq, dim)
        return self.o_proj(out)


class SwiGLUFFN(nn.Module):
    """Multiplicative SwiGLU FFN (Theorem V10-4 context-feature separability)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        use_adapter: bool = False,
        adapter_rank: int = 32,
        max_prot_rank: int = 64,
    ):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = SubspaceLinearV7(
            d_ff,
            d_model,
            rank=adapter_rank,
            max_prot_rank=max_prot_rank,
            bias=False,
            use_adapter=use_adapter,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Xavier7Block(nn.Module):
    """HexBlock-v8 style native block: QK-Norm Attn + parallel ContractiveStateScan + SwiGLU."""

    def __init__(self, cfg: Xavier7Config, use_adapter: bool = False):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = QKNormAttention(
            cfg.d_model,
            cfg.n_heads,
            use_adapter=use_adapter,
            adapter_rank=cfg.adapter_rank,
            max_prot_rank=cfg.max_prot_rank,
        )
        self.state_scan = ContractiveStateScan(cfg.d_model, cfg.d_state, cfg.gate_rank)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFN(
            cfg.d_model,
            cfg.d_ff,
            use_adapter=use_adapter,
            adapter_rank=cfg.adapter_rank,
            max_prot_rank=cfg.max_prot_rank,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h) + self.state_scan(h)
        x = x + self.ffn(self.norm2(x))
        return x


class Xavier7Core(nn.Module):
    """Unified single-backbone ~22M Xavier 7 model (replaces Xavier 5's duplicated 44M copy)."""

    def __init__(
        self,
        cfg: Xavier7Config | None = None,
        context_net: nn.Module | None = None,
        *,
        scale: str = "20m",
    ):
        super().__init__()
        self.cfg = cfg if cfg is not None else Xavier7Config.for_scale(scale)
        self.cfg.validate()

        if context_net is not None:
            self.context = deepcopy(context_net).requires_grad_(False)
        else:
            # Matches research/green/neural_memory.py:encoder() (16 -> 32 -> 12)
            self.context = nn.Sequential(
                nn.Linear(16, 32),
                nn.Tanh(),
                nn.Linear(32, 12),
            ).requires_grad_(False)

        self.calibrator = OnlineSensorCalibrator()
        self.register_buffer("place", torch.eye(4))
        self.register_buffer("digits", torch.tensor([64, 16, 4, 1]))
        self.register_buffer(
            "state_digits",
            ((torch.arange(256)[:, None] >> torch.tensor([6, 4, 2, 0])) & 3).long(),
        )

        self.in_proj = SubspaceLinearV7(
            self.cfg.in_dim,
            self.cfg.d_model,
            rank=min(16, self.cfg.adapter_rank),
            max_prot_rank=min(12, self.cfg.max_prot_rank),
            bias=True,
            use_adapter=True,
        )
        self.blocks = nn.ModuleList(
            [
                Xavier7Block(self.cfg, use_adapter=(i >= self.cfg.adapter_start_layer))
                for i in range(self.cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(self.cfg.d_model)
        self.head = SubspaceLinearV7(
            self.cfg.d_model,
            self.cfg.out_dim,
            rank=min(5, self.cfg.out_dim),
            max_prot_rank=self.cfg.max_prot_rank,
            bias=True,
            use_adapter=True,
        )

        self._capture: dict[str, list[torch.Tensor]] | None = None
        self._handles: list = []
        self._fast_opt: torch.optim.Optimizer | None = None
        self._fast_lr: float | None = None
        self._naive_opt: torch.optim.Optimizer | None = None
        self._naive_lr: float | None = None
        self._window_anchor_hits = 0
        self.online_stats = {
            "updates": 0,
            "consolidations": 0,
            "rollbacks": 0,
            "expansions": 0,
            "naive_steps": 0,
        }

    def subspace_layers(self) -> dict[str, SubspaceLinearV7]:
        out: dict[str, SubspaceLinearV7] = {"in_proj": self.in_proj, "head": self.head}
        for i, blk in enumerate(self.blocks):
            if blk.attn.o_proj.use_adapter:
                out[f"b{i}_o_proj"] = blk.attn.o_proj
            if blk.ffn.w_down.use_adapter:
                out[f"b{i}_w_down"] = blk.ffn.w_down
        return out

    def adapter_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for layer in self.subspace_layers().values():
            params.extend([layer.a_fast, layer.b_fast])
        return params

    def backbone_parameters(self) -> list[nn.Parameter]:
        ad_ids = {id(p) for p in self.adapter_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in ad_ids]

    def _encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_floating_point():
            x = F.pad(x[:, :16].float() / 128.0 - 0.5, (0, max(0, 16 - x.shape[1])))
        x = self.calibrator.apply(x)
        z = F.normalize(self.context(x), dim=1)
        missing = F.one_hot(
            torch.zeros(len(x), 4, dtype=torch.long, device=x.device), 5
        )
        return torch.cat(
            (
                x.reshape(-1, 4, 4),
                self.place.expand(len(x), -1, -1),
                z[:, None].expand(-1, 4, -1),
                missing,
                missing,
            ),
            dim=-1,
        )

    def _run_blocks(self, tokens: torch.Tensor) -> torch.Tensor:
        if self._capture is not None:
            self._capture.setdefault("in_proj", []).append(tokens.detach().cpu())
        h = self.in_proj(tokens)
        for i, blk in enumerate(self.blocks):
            h_norm1 = blk.norm1(h)
            if blk.attn.o_proj.use_adapter and self._capture is not None:
                # Re-capture exact input to o_proj via lightweight hook during calibration
                pass
            attn_out = blk.attn(h_norm1)
            scan_out = blk.state_scan(h_norm1)
            h = h + attn_out + scan_out
            h_norm2 = blk.norm2(h)
            h_ff_in = F.silu(blk.ffn.w_gate(h_norm2)) * blk.ffn.w_up(h_norm2)
            if blk.ffn.w_down.use_adapter and self._capture is not None:
                self._capture.setdefault(f"b{i}_w_down", []).append(h_ff_in.detach().cpu())
            h = h + blk.ffn.w_down(h_ff_in)
        h = self.final_norm(h)
        if self._capture is not None:
            self._capture.setdefault("head", []).append(h.detach().cpu())
        return h

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self._encode_tokens(x)
        h = self._run_blocks(tokens)
        out = self.head(h).flatten(1)
        return out, h.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self._encode_tokens(x)
        h = self._run_blocks(tokens)
        return self.head(h).flatten(1)

    def decode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self(x).reshape(-1, 4, 5)
        logits = out[:, :, :4]
        probs = logits.softmax(-1)
        labels = logits.argmax(2)
        states = (labels * self.digits).sum(1)
        err_prob = out[:, :, 4].sigmoid().amax(1)
        conf = probs.amax(-1).amin(-1)
        return states, err_prob, conf, logits

    @torch.no_grad()
    def decode_viterbi_sequence(
        self,
        x_seq: torch.Tensor,
        actions: np.ndarray | list[int] | torch.Tensor,
        world_table: np.ndarray | None,
        *,
        noise_eps: float = 0.08,
    ) -> torch.Tensor:
        """Exact vectorized Viterbi-HMM decoding over 256 states using world model T(s, a).

        When single-frame accuracy collapses under unseen sensor drift (e.g. 20-40%),
        conditioning on a known transition table T(s, a) resolves digit ambiguity via
        temporal consistency and supplies clean self-supervised targets for online adaptation.
        """
        device = self.place.device
        was_training = self.training
        self.eval()
        logits_list = []
        for batch in x_seq.split(128):
            logits_list.append(self.decode(batch.to(device))[3])
        logits = torch.cat(logits_list, dim=0)  # [T, 4, 4]
        self.train(was_training)

        t_len = logits.shape[0]
        if t_len <= 1 or world_table is None:
            return (logits.argmax(-1) * self.digits).sum(-1)

        log_p = F.log_softmax(logits, dim=-1)  # [T, 4, 4]
        sd = self.state_digits  # [256, 4]
        # Exact joint log-emission over all 256 states: sum_d log P(digit_d(s) | x_t)
        log_emit = (
            log_p[:, 0, sd[:, 0]]
            + log_p[:, 1, sd[:, 1]]
            + log_p[:, 2, sd[:, 2]]
            + log_p[:, 3, sd[:, 3]]
        )  # [T, 256]

        acts = np.asarray(actions, dtype=np.int64)
        tbl = torch.from_numpy(np.asarray(world_table, dtype=np.int64)).to(device)  # [256, 8]
        log_stay = math.log(max(1e-6, 1.0 - noise_eps))
        log_jump = math.log(max(1e-6, noise_eps / 255.0))

        # Forward Viterbi max-sum DP across states (vectorized over all 256 states!)
        dp = log_emit[0].clone()  # [256]
        backptr = torch.empty((t_len - 1, 256), dtype=torch.long, device=device)
        for t in range(t_len - 1):
            a_t = int(acts[t])
            nxt_idx = tbl[:, a_t]  # [256]
            # Fast exact transition max:
            # Candidate A: best global predecessor jumping with noise_eps/255
            best_val, best_src = dp.max(dim=0)
            cand = torch.full((256,), float(best_val.item()) + log_jump, device=device)
            src = torch.full((256,), int(best_src.item()), dtype=torch.long, device=device)
            # Candidate B: exact deterministic transition s -> T(s, a_t) with weight (1 - noise_eps)
            # Scatter max over deterministic edges
            stay_scores = dp + log_stay
            # Handle many-to-one transitions accurately via sort-independent loop or index scatter
            # Sort stay_scores ascending so later writes win on collisions!
            order = torch.argsort(stay_scores)
            dest_ord = nxt_idx[order]
            sc_ord = stay_scores[order]
            beat = sc_ord > cand[dest_ord]
            win_dest = dest_ord[beat]
            cand[win_dest] = sc_ord[beat]
            src[win_dest] = order[beat]

            dp = cand + log_emit[t + 1]
            backptr[t] = src

        path = torch.empty(t_len, dtype=torch.long, device=device)
        path[-1] = dp.argmax()
        for t in range(t_len - 2, -1, -1):
            path[t] = backptr[t, path[t + 1]]
        return path

    @contextmanager
    def causal_ablation_context(
        self,
        *,
        disable_state_scan: bool = False,
        disable_subspace_adapters: bool = False,
        disable_whitening: bool = False,
    ):
        """Frozen-weight causal intervention context (mutates ZERO parameters)."""
        old_scan = [b.state_scan.disabled for b in self.blocks]
        old_ad = {k: v.adapter_enabled for k, v in self.subspace_layers().items()}
        old_wh = self.calibrator.enabled
        try:
            if disable_state_scan:
                for b in self.blocks:
                    b.state_scan.disabled = True
            if disable_subspace_adapters:
                for v in self.subspace_layers().values():
                    v.adapter_enabled = False
            if disable_whitening:
                self.calibrator.enabled = False
            yield
        finally:
            for b, st in zip(self.blocks, old_scan, strict=True):
                b.state_scan.disabled = st
            for k, v in self.subspace_layers().items():
                v.adapter_enabled = old_ad[k]
            self.calibrator.enabled = old_wh

    @torch.no_grad()
    def calibrate_subspace(
        self, anchor_views: torch.Tensor, energy_threshold: float = 0.88, batch_size: int = 128
    ) -> dict[str, int]:
        """Extract protected orthonormal basis Q1 on contextualized established activations."""
        device = self.place.device
        was_training = self.training
        self.eval()
        self._capture = {}
        o_handles = []
        o_captured: dict[str, list[torch.Tensor]] = {}
        for i, blk in enumerate(self.blocks):
            if blk.attn.o_proj.use_adapter:
                key = f"b{i}_o_proj"

                def _make_o_hook(k: str):
                    def _hk(_mod, inputs, _out):
                        o_captured.setdefault(k, []).append(inputs[0].detach().cpu())

                    return _hk

                o_handles.append(blk.attn.o_proj.register_forward_hook(_make_o_hook(key)))
        try:
            old_wh = self.calibrator.enabled
            self.calibrator.enabled = False
            for batch in anchor_views.split(batch_size):
                self(batch.to(device))
            self.calibrator.enabled = old_wh
            captured = dict(self._capture)
            captured.update(o_captured)
        finally:
            self._capture = None
            for h in o_handles:
                h.remove()

        ranks: dict[str, int] = {}
        for key, layer in self.subspace_layers().items():
            if key in captured:
                acts = torch.cat(captured[key], dim=0)
                ranks[key] = layer.set_subspace(acts, energy_threshold=energy_threshold)
        self.train(was_training)
        return ranks

    @torch.no_grad()
    def _exact_acc(self, views: torch.Tensor, targets: torch.Tensor, batch_size: int = 128) -> int:
        device = self.place.device
        was_training = self.training
        self.eval()
        hits = 0
        for xv, yv in zip(views.split(batch_size), targets.split(batch_size), strict=True):
            preds = self.decode(xv.to(device))[0].cpu()
            hits += int((preds == yv.cpu()).sum().item())
        self.train(was_training)
        return hits

    @torch.no_grad()
    def snapshot_adapters(self) -> None:
        for layer in self.subspace_layers().values():
            layer.snapshot_fast_to_slow_()

    @torch.no_grad()
    def rollback_adapters(self) -> None:
        for layer in self.subspace_layers().values():
            layer.rollback_fast_to_slow_()

    def _compute_loss(self, views: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        device = self.place.device
        out = self(views.to(device)).reshape(-1, 4, 5)
        logits = out[:, :, :4]
        digits = _digit_bits(targets.to(device))
        errors = (logits.argmax(-1) != digits).float()
        return F.cross_entropy(
            logits.flatten(0, 1), digits.flatten()
        ) + 0.2 * F.binary_cross_entropy_with_logits(out[:, :, 4], errors)

    def online_adapt_step(
        self,
        views: torch.Tensor,
        targets: torch.Tensor,
        anchor_views: torch.Tensor | None = None,
        anchor_targets: torch.Tensor | None = None,
        *,
        mode: str = "xavier7_consolidated",
        lr: float = 4e-4,
        anchor_weight: float = 0.5,
        anchor_drop_tol: int = 0,
        consolidate_every: int = 4,
    ) -> str:
        """Controlled online adaptation step supporting forgetting/protection ablations."""
        if mode == "frozen":
            return "frozen"
        was_training = self.training

        if mode == "naive_online":
            self.train()
            all_params = [p for p in self.parameters() if p.requires_grad]
            n_lr = lr * 0.15
            if self._naive_opt is None or self._naive_lr != n_lr:
                self._naive_opt = torch.optim.AdamW(all_params, lr=n_lr, foreach=False)
                self._naive_lr = n_lr
            loss = self._compute_loss(views, targets)
            self._naive_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            self._naive_opt.step()
            self.online_stats["naive_steps"] += 1
            self.online_stats["updates"] += 1
            self.train(was_training)
            return "naive_update"

        if mode == "replay_only":
            self.train()
            all_params = [p for p in self.parameters() if p.requires_grad]
            n_lr = lr * 0.15
            if self._naive_opt is None or self._naive_lr != n_lr:
                self._naive_opt = torch.optim.AdamW(all_params, lr=n_lr, foreach=False)
                self._naive_lr = n_lr
            if anchor_views is not None and len(anchor_views) > 0:
                idx = torch.randint(len(anchor_views), (min(16, len(anchor_views)),))
                xb = torch.cat([views.cpu(), anchor_views[idx].cpu()])
                yb = torch.cat([targets.cpu(), anchor_targets[idx].cpu()])
            else:
                xb, yb = views.cpu(), targets.cpu()
            loss = self._compute_loss(xb, yb)
            self._naive_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            self._naive_opt.step()
            self.online_stats["updates"] += 1
            self.train(was_training)
            return "replay_update"

        if mode != "xavier7_consolidated":
            raise ValueError(f"unknown online_adapt mode: {mode}")

        # Xavier 7: post-preconditioning CSB-GSNP v2 + anchor consistency + rollback + auto-SFPE
        self.train()
        layers = self.subspace_layers()
        ad_params = self.adapter_parameters()
        if self._fast_opt is None or self._fast_lr != lr:
            self._fast_opt = torch.optim.AdamW(ad_params, lr=lr, weight_decay=0.0, foreach=False)
            self._fast_lr = lr

        if anchor_views is not None and len(anchor_views) > 0:
            if self.online_stats["updates"] % consolidate_every == 0:
                self._window_anchor_hits = self._exact_acc(anchor_views, anchor_targets)

        loss = self._compute_loss(views, targets)
        if anchor_views is not None and len(anchor_views) > 0 and anchor_weight > 0:
            idx = torch.randint(len(anchor_views), (min(16, len(anchor_views)),))
            loss = loss + anchor_weight * self._compute_loss(
                anchor_views[idx], anchor_targets[idx]
            )

        # Snapshot pre-step a_fast for exact post-preconditioning nullspace projection (M-THM-09)
        a_prev = {k: layer.a_fast.detach().clone() for k, layer in layers.items()}
        self._fast_opt.zero_grad(set_to_none=True)
        loss.backward()
        for layer in layers.values():
            layer.project_fast_grads_()
        torch.nn.utils.clip_grad_norm_(ad_params, 1.0)
        self._fast_opt.step()
        for k, layer in layers.items():
            layer.project_post_step_update_(a_prev[k])
            layer.project_fast_weights_()
        self.online_stats["updates"] += 1

        event = "adapted"
        if (
            anchor_views is not None
            and len(anchor_views) > 0
            and self.online_stats["updates"] % consolidate_every == 0
        ):
            post_hits = self._exact_acc(anchor_views, anchor_targets)
            min_ok = int(self._window_anchor_hits - anchor_drop_tol)
            if post_hits >= min_ok:
                expanded = 0
                for layer in layers.values():
                    layer.consolidate_fast_to_slow_(eta=0.5)
                    expanded += layer.expand_if_saturated(threshold=0.80, add_rank=8)
                if expanded > 0:
                    self.online_stats["expansions"] += expanded
                    self._fast_opt = None
                self.online_stats["consolidations"] += 1
                event = "consolidated_expanded" if expanded > 0 else "consolidated"
            else:
                self.rollback_adapters()
                self._fast_opt = None
                self.online_stats["rollbacks"] += 1
                event = "rolled_back"
        self.train(was_training)
        return event

    def param_summary(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        adapter_p = sum(p.numel() for p in self.adapter_parameters())
        frozen_p = total - trainable
        return {
            "scale": self.cfg.scale,
            "total_params": total,
            "trainable_params": trainable,
            "adapter_params": adapter_p,
            "frozen_context_params": frozen_p,
            "protected_ranks": {k: int(v.prot_rank.item()) for k, v in self.subspace_layers().items()},
            "adapter_ranks": {k: int(v.rank) for k, v in self.subspace_layers().items()},
        }

    def export_state(self) -> dict:
        return {
            "cfg": self.cfg.__dict__,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "online_stats": dict(self.online_stats),
        }

    def restore_state(self, payload: dict) -> None:
        sd = payload["state_dict"]
        if "context.0.weight" in sd and "context.2.weight" in sd:
            ckpt_w0 = sd["context.0.weight"]
            ckpt_w2 = sd["context.2.weight"]
            if self.context[0].weight.shape != ckpt_w0.shape or self.context[2].weight.shape != ckpt_w2.shape:
                self.context = nn.Sequential(
                    nn.Linear(int(ckpt_w0.shape[1]), int(ckpt_w0.shape[0])),
                    nn.Tanh(),
                    nn.Linear(int(ckpt_w2.shape[1]), int(ckpt_w2.shape[0])),
                ).to(self.place.device).requires_grad_(False)
        for k, layer in self.subspace_layers().items():
            prefix = self._layer_prefix(layer)
            q_key = f"{prefix}.q1"
            if q_key in sd:
                layer.q1 = torch.zeros(
                    sd[q_key].shape, dtype=sd[q_key].dtype, device=self.place.device
                )
            a_key = f"{prefix}.a_fast"
            b_key = f"{prefix}.b_fast"
            if a_key in sd and sd[a_key].shape != layer.a_fast.shape:
                layer.a_fast = nn.Parameter(
                    torch.zeros_like(sd[a_key], device=self.place.device)
                )
                layer.b_fast = nn.Parameter(
                    torch.zeros_like(sd[b_key], device=self.place.device)
                )
                layer.a_slow = torch.zeros_like(sd[a_key], device=self.place.device)
                layer.b_slow = torch.zeros_like(sd[b_key], device=self.place.device)
                layer.rank = int(sd[a_key].shape[0])
        self.load_state_dict(sd)
        if "online_stats" in payload:
            self.online_stats = dict(payload["online_stats"])

    def _layer_prefix(self, target: nn.Module) -> str:
        for name, mod in self.named_modules():
            if mod is target:
                return name
        raise KeyError("module not found in Xavier7Core")


class FactoredVoCHead(nn.Module):
    """Detached Value-of-Computation / Epistemic Abstention controller (M-THM-06, M-THM-12).

    Owned separately by `Xavier7` (NOT inside `Xavier7Core`) so it never steals token gradients
    or triggers dead-parameter warnings during backbone-only GAUNTLET checks.
    Actions: 0=ANSWER, 1=QUERY, 2=ABSTAIN, 3=REPAIR.
    """

    ACTIONS = ("ANSWER", "QUERY", "ABSTAIN", "REPAIR")

    def __init__(self, d_model: int, hidden: int = 64):
        super().__init__()
        self.stat_dim = 8
        self.feat_proj = nn.Linear(d_model, 16)
        self.net = nn.Sequential(
            nn.Linear(16 + self.stat_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.policy_head = nn.Linear(hidden, 4)
        self.p_corr_head = nn.Linear(hidden, 1)

    @staticmethod
    def build_stats(
        digit_logits: torch.Tensor,
        err_prob: torch.Tensor,
        *,
        drift_score: float = 0.0,
        cost: float = 0.25,
        r_correct: float = 1.0,
        r_wrong: float = 1.0,
        r_abstain: float = 0.2,
    ) -> torch.Tensor:
        probs = digit_logits.softmax(-1).clamp_min(1e-7)
        entropy = -(probs * probs.log()).sum(-1).amax(-1) / math.log(4.0)  # [B] in [0, 1]
        top2 = probs.topk(2, dim=-1).values
        min_margin = (top2[..., 0] - top2[..., 1]).amin(-1)  # [B] in [0, 1]
        bsz = digit_logits.shape[0]
        dev = digit_logits.device
        p_best = probs.amax(-1).prod(-1)
        const = torch.tensor(
            [drift_score, cost, r_correct, r_wrong, r_abstain],
            device=dev,
            dtype=torch.float32,
        ).expand(bsz, 5)
        return torch.cat(
            [
                entropy[:, None],
                min_margin[:, None],
                err_prob[:, None],
                p_best[:, None],
                const,
            ],
            dim=-1,
        )

    def forward(self, pooled_h: torch.Tensor, stats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = F.silu(self.feat_proj(pooled_h.detach()))
        h = self.net(torch.cat([z, stats], dim=-1))
        return self.policy_head(h), torch.sigmoid(self.p_corr_head(h)).squeeze(-1)


def _newton_schulz_quintic_torch(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Fast GPU quintic Newton-Schulz orthogonalization (a=3.4445, b=-4.7750, c=2.0315)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = g.dtype
    x = g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = x.norm().clamp_min(1e-12)
    x = x / norm
    for _ in range(steps):
        mat = x @ x.T
        x = a * x + (b * mat + c * (mat @ mat)) @ x
    if transposed:
        x = x.T
    return x.to(dtype=orig_dtype)


@torch.no_grad()
def _spectral_norm_power(w: torch.Tensor, n_iters: int = 6) -> float:
    """Exact FP32 spectral norm certification for amortized Weyl guard."""
    sigma = float(torch.linalg.matrix_norm(w.float(), ord=2).item())
    return sigma if math.isfinite(sigma) else 0.0


def _classify_v7_param(name: str, p: torch.Tensor) -> tuple[str, float | None]:
    low = name.lower()
    if any(tok in low for tok in ("gate_a", "gate_b", "router", "halt", "a_fast", "b_fast")):
        return "gate_adamw", None
    if p.ndim != 2 or any(tok in low for tok in ("norm", "bias", "in_proj", "head", "context")):
        return "aux_adamw", None
    if "state_scan" in low:
        return "muon_state", 1.0
    if "attn" in low:
        return "muon_attn", 2.0
    if "ffn" in low:
        return "muon_ffn", 3.0
    return "muon_hidden", 2.5


class HexCoreMuonV4Torch(torch.optim.Optimizer):
    """Decoupled GPU HexCoreMuonV4 optimizer with Weyl spectral norm guard.

    - 2D hidden matrices (attn, ffn, state_scan): Nesterov momentum + quintic Newton-Schulz
      orthogonalization + spectral cap (state <= 1.0, attn <= 2.0, ffn <= 3.0).
    - 1D norms, biases, in_proj, head, adapters, residual gates: un-starved AdamW.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr_muon: float = 1.5e-3,
        lr_adamw: float = 3.5e-4,
        lr_gate: float = 8e-4,
        momentum: float = 0.92,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        weyl_check_every: int = 32,
    ):
        grouped: dict[tuple[str, float | None], list[nn.Parameter]] = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            kind, tau = _classify_v7_param(name, p)
            grouped.setdefault((kind, tau), []).append(p)

        param_groups = []
        for (kind, tau), plist in grouped.items():
            if kind.startswith("muon_"):
                param_groups.append(
                    {"params": plist, "kind": kind, "tau": tau, "lr": lr_muon, "wd": weight_decay}
                )
            elif kind == "gate_adamw":
                param_groups.append(
                    {"params": plist, "kind": kind, "tau": None, "lr": lr_gate, "wd": 0.0}
                )
            else:
                param_groups.append(
                    {"params": plist, "kind": kind, "tau": None, "lr": lr_adamw, "wd": weight_decay}
                )
        defaults = {
            "momentum": momentum,
            "ns_steps": ns_steps,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "weyl_check_every": weyl_check_every,
        }
        super().__init__(param_groups, defaults)
        self.step_count = 0
        self.weyl_checks = 0
        self.weyl_projections = 0
        self.max_spectral_ratio = 0.0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.step_count += 1
        for group in self.param_groups:
            kind = group["kind"]
            lr = group["lr"]
            wd = group["wd"]
            tau = group["tau"]
            mu = group["momentum"]
            ns_steps = group["ns_steps"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            check_every = max(1, int(group["weyl_check_every"]))
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if kind.startswith("muon_"):
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p)
                    buf = st["buf"]
                    buf.mul_(mu).add_(g)
                    g_nes = g + mu * buf
                    ortho = _newton_schulz_quintic_torch(g_nes, steps=ns_steps)
                    # Scale update smoothly by sqrt(max(1, m/n)) so aspect ratios remain balanced
                    scale = math.sqrt(max(1.0, p.shape[0] / float(max(1, p.shape[1]))))
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * scale * 0.25)
                    if tau is not None and (self.step_count == 1 or self.step_count % check_every == 0):
                        sigma = _spectral_norm_power(p, n_iters=6)
                        self.weyl_checks += 1
                        ratio = sigma / tau
                        if ratio > self.max_spectral_ratio:
                            self.max_spectral_ratio = ratio
                        if sigma > tau:
                            p.mul_(tau / sigma)
                            self.weyl_projections += 1
                else:
                    if "exp_avg" not in st:
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                        st["step"] = 0
                    st["step"] += 1
                    t = st["step"]
                    m = st["exp_avg"]
                    v = st["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1**t
                    bc2 = 1.0 - b2**t
                    if wd > 0:
                        p.mul_(1.0 - lr * wd)
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(m, denom, value=-lr / bc1)
        return loss


def load_xavier7_stream(checkpoint_path, device, io_contract):
    """GAUNTLET v4 universal handoff loader entrypoint for Xavier7Core.

    Returns the official hook dict with `predict_numeric_fn` matching live Stage 1
    byte-padded decoding so cold-rescore handoff evaluations pass I02 serial/batch parity.
    """
    payload = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    cfg = Xavier7Config(**payload["cfg"])
    model = Xavier7Core(cfg=cfg).to(device)
    model.restore_state(payload)
    model.eval()
    dev = torch.device(device)

    def predict_numeric(prompts):
        values = [list(p.encode()[:16].ljust(16, b"\0")) for p in prompts]
        x = torch.tensor(values, device=dev)
        with torch.no_grad():
            return model.decode(x)[0].tolist()

    return {"module": model, "predict_numeric_fn": predict_numeric}
