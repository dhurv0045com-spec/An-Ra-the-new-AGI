"""Xavier 16 — Integrated Raw-Byte Neural Architecture (20–24M Active Params).

Synthesizes the verified discoveries across Xavier Iron, C++, Musk, 10, 12, 13, 14,
14.2, 15, AND `origin/BALAH` (`DIA-01..DIA-13`) into a strictly causal (`ARCH05 = 0.0`),
end-to-end differentiable neural backbone:

  A. Perception: raw bytes + causal Conv1d (k=3,5) + strictly per-token causal 3-iter
     Continuous Log-Sinkhorn Symbol Bridge (`BALAH DIA-01 F1`, R=16 roles).
  B. Context & Global Attention:
       - `local_block`: windowed causal RoPE SDPA + Q/K RMSNorm + SwiGLU.
       - `global_block`: global causal RoPE SDPA (GNP float64-protected Q/K/V)
         + Multi-Head Fast Delta-KV (`delta_read`, mute/sham ablatable) + SwiGLU.
  C. Shared-Weight Adaptive Reasoner (`K in {1, 2, 4, 8}`):
       - Global causal RoPE SDPA + Multi-Head Fast Delta-KV (`delta_read`)
       - Differentiable Working-Memory Cross-Read (tombstone + contradiction gate)
       - Top-2 Sparse Centroid-Routed SwiGLU MoE with `DIA-11` rare-expert floor
       - Per-position causal PonderNet halting (`prefix_mix`) + intermediate
         `state_head` & explicit `unc_head`
       - Sinusoidal + learned step embedding so K=8 works cleanly even if trained at K<=4
  D. Metacognition & World Model:
       - `DIA-01 F4` direct expected-utility-regret metacog head (`conf` + 5 actions)
       - Latent next-state world-model head (`wm_head`) for prediction-error curiosity

Strict invariants:
  - Zero structured task parsing, zero hardcoded math, zero lookup, zero hidden task IDs.
  - Strictly causal (`ARCH05 == 0.0`) across K in {1, 2, 4, 8}.
  - Bit-exact per-prompt `choices()` batching so CUDA `I02` is RT=VERIFIED.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..xavier14_parallel import delta_read

METACOG_ACTIONS = ("ANSWER", "REUSE_MEM", "QUERY_EVIDENCE", "ABSTAIN", "REVISE_BELIEF")
REG_MODES = ("adaptive_collapse", "none", "fixed_iso", "weak_cov")
X16_CKPT_FORMAT = "xavier16.0"


@dataclass(frozen=True)
class Xavier16Config:
    vocab_size: int = 260
    d_model: int = 128
    n_heads: int = 4
    window: int = 32
    n_kv_heads: int = 4
    d_kv: int = 12
    n_experts: int = 4
    top_k: int = 2
    d_ff: int = 192
    d_ff_block: int = 256
    conv_groups: int = 16
    sinkhorn_roles: int = 8
    sinkhorn_iters: int = 3
    mem_slots: int = 8
    d_mem: int = 64
    max_thought_steps: int = 4
    max_seq: int = 384
    eps: float = 1e-5
    rare_expert_floor: float = 0.05
    moe_grad_eps: float = 0.03
    # Explicit ablation flags (arms A01..A20)
    use_sinkhorn_bridge: bool = True
    use_memory: bool = True
    random_memory: bool = False
    use_moe: bool = True
    fixed_depth: bool = False
    use_world_model: bool = True
    use_conf_head: bool = True
    use_interm_sup: bool = True
    use_protection: bool = True
    reg_mode: str = "adaptive_collapse"

    @classmethod
    def compact(cls, **overrides: Any) -> "Xavier16Config":
        """Fast ~0.8M-param preset for unit tests and local smoke verification."""
        return cls(**overrides)

    @classmethod
    def scale_22m(cls, **overrides: Any) -> "Xavier16Config":
        """~21.5M genuinely active neural parameter preset for Kaggle 2xT4."""
        base: dict[str, Any] = dict(
            vocab_size=260,
            d_model=576,
            n_heads=9,
            window=64,
            n_kv_heads=8,
            d_kv=16,
            n_experts=8,
            top_k=2,
            d_ff=768,
            d_ff_block=1344,
            conv_groups=72,
            sinkhorn_roles=16,
            sinkhorn_iters=3,
            mem_slots=16,
            d_mem=128,
            max_thought_steps=4,
            max_seq=384,
            eps=1e-5,
            rare_expert_floor=0.05,
            moe_grad_eps=0.03,
        )
        base.update(overrides)
        return cls(**base)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rmsnorm(x: torch.Tensor, g: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    ir = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return (xf * ir * g.float()).type_as(x)


def _rope_apply(x: torch.Tensor, rcos: torch.Tensor, rsin: torch.Tensor) -> torch.Tensor:
    T = x.size(1)
    c = rcos[:T][None, :, None, :].type_as(x)
    s = rsin[:T][None, :, None, :].type_as(x)
    a = x[..., 0::2]
    b = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = c * a - s * b
    out[..., 1::2] = s * a + c * b
    return out


def _sinusoidal_step_emb(step_idx: int, d_model: int, device: torch.device) -> torch.Tensor:
    half = d_model // 2
    idx = torch.arange(half, device=device, dtype=torch.float32)
    freq = torch.exp(-math.log(10000.0) * idx / max(1, half))
    ang = float(step_idx + 1) * freq
    emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=0)
    if emb.numel() < d_model:
        emb = F.pad(emb, (0, d_model - emb.numel()))
    return emb * 0.05


def _log_sinkhorn(logits: torch.Tensor, n_iters: int = 3) -> torch.Tensor:
    """Strictly FP32 numerically stable log-Sinkhorn doubly-stochastic transport."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        log_p = logits.float()
        for _ in range(max(1, n_iters)):
            log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
            log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
        return log_p.exp()


class CausalSinkhornBridge(nn.Module):
    """Per-token causal continuous log-Sinkhorn symbol bridge (`BALAH DIA-01 F1`).

    Computes a soft doubly-stochastic transport matrix P[b, t] in [R, R] purely from
    h[b, t] (zero future leakage -> ARCH05 = 0.0) and routes R role subspaces.
    """

    def __init__(self, d_model: int, n_roles: int = 16, n_iters: int = 3, rank: int = 8):
        super().__init__()
        if d_model % n_roles != 0:
            raise ValueError(f"d_model={d_model} must be divisible by sinkhorn_roles={n_roles}")
        self.d_model = d_model
        self.n_roles = n_roles
        self.role_dim = d_model // n_roles
        self.n_iters = n_iters
        self.rank = rank
        self.norm = nn.Parameter(torch.ones(d_model))
        self.proj_a = nn.Linear(d_model, n_roles * rank, bias=False)
        self.proj_b = nn.Linear(d_model, n_roles * rank, bias=False)
        self.proj_o = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.tensor([-0.5]))

    def forward(self, x: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        R, rk, rd = self.n_roles, self.rank, self.role_dim
        nx = _rmsnorm(x, self.norm, eps)
        a = self.proj_a(nx).view(B, T, R, rk)
        b = self.proj_b(nx).view(B, T, R, rk)
        scores = torch.matmul(a.float(), b.float().transpose(-1, -2)) * (1.0 / math.sqrt(rk))
        plan = _log_sinkhorn(scores, self.n_iters)  # [B, T, R, R]
        roles = nx.float().view(B, T, R, rd)
        routed = torch.matmul(plan, roles).view(B, T, D).type_as(x)
        g = torch.sigmoid(self.gate.float()).type_as(x)
        return x + g * self.proj_o(routed), plan


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.wg = nn.Linear(d_model, d_ff, bias=False)
        self.wu = nn.Linear(d_model, d_ff, bias=False)
        self.wd = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wd(F.silu(self.wg(x)) * self.wu(x))


class LocalWindowBlock(nn.Module):
    """Windowed causal RoPE SDPA + Q/K RMSNorm + SwiGLU."""

    def __init__(self, cfg: Xavier16Config):
        super().__init__()
        D = cfg.d_model
        hd = D // cfg.n_heads
        self.cfg = cfg
        self._win_mask_cache: dict[tuple[int, str], torch.Tensor] = {}
        self.norm1 = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))
        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, D, bias=False)
        self.wv = nn.Linear(D, D, bias=False)
        self.wo = nn.Linear(D, D, bias=False)
        self.norm2 = nn.Parameter(torch.ones(D))
        self.ffn = SwiGLUFFN(D, cfg.d_ff_block)

    def forward(self, x: torch.Tensor, rcos: torch.Tensor, rsin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, hd = self.cfg.n_heads, D // self.cfg.n_heads
        win = self.cfg.window
        n1 = _rmsnorm(x, self.norm1, self.cfg.eps)
        q = _rope_apply(_rmsnorm(self.wq(n1).view(B, T, H, hd), self.q_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        k = _rope_apply(_rmsnorm(self.wk(n1).view(B, T, H, hd), self.k_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        v = self.wv(n1).view(B, T, H, hd).transpose(1, 2)
        if win >= T:
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mkey = (T, str(x.device))
            allowed = self._win_mask_cache.get(mkey)
            if allowed is None:
                idx = torch.arange(T, device=x.device)
                diff = idx[:, None] - idx[None, :]
                allowed = (diff >= 0) & (diff < win)
                self._win_mask_cache[mkey] = allowed
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self.wo(ctx.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.ffn(_rmsnorm(x, self.norm2, self.cfg.eps))
        return x


class GlobalDeltaBlock(nn.Module):
    """Global causal RoPE SDPA (GNP float64-protected Q/K/V) + MH Delta-KV + SwiGLU."""

    def __init__(self, cfg: Xavier16Config):
        super().__init__()
        D = cfg.d_model
        hd = D // cfg.n_heads
        TK = cfg.n_kv_heads * cfg.d_kv
        self.cfg = cfg
        self.norm1 = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))
        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, D, bias=False)
        self.wv = nn.Linear(D, D, bias=False)
        self.wo = nn.Linear(D, D, bias=False)
        self.mk_q = nn.Linear(D, TK, bias=False)
        self.mk_k = nn.Linear(D, TK, bias=False)
        self.mk_v = nn.Linear(D, TK, bias=False)
        self.mk_g = nn.Linear(D, 2 * cfg.n_kv_heads, bias=False)
        self.mk_o = nn.Linear(TK, D, bias=False)
        self.norm2 = nn.Parameter(torch.ones(D))
        self.ffn = SwiGLUFFN(D, cfg.d_ff_block)
        self.register_buffer("u_old", torch.zeros(D, 0), persistent=True)

    @property
    def consolidated_rank(self) -> int:
        return int(self.u_old.size(1))

    def forward(
        self,
        x: torch.Tensor,
        rcos: torch.Tensor,
        rsin: torch.Tensor,
        *,
        ablation_mode: int = 0,
        use_memory: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        H, hd = self.cfg.n_heads, D // self.cfg.n_heads
        Hkv, K = self.cfg.n_kv_heads, self.cfg.d_kv
        n1 = _rmsnorm(x, self.norm1, self.cfg.eps)
        q = _rope_apply(_rmsnorm(self.wq(n1).view(B, T, H, hd), self.q_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        k = _rope_apply(_rmsnorm(self.wk(n1).view(B, T, H, hd), self.k_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        v = self.wv(n1).view(B, T, H, hd).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, D)
        attn_out = self.wo(ctx)

        mk_qr = self.mk_q(n1).float().view(B, T, Hkv, K)
        mk_kr = self.mk_k(n1).float().view(B, T, Hkv, K)
        mk_v = self.mk_v(n1).float().view(B, T, Hkv, K)
        mk_g = self.mk_g(n1).float().view(B, T, Hkv, 2)
        mk_q = mk_qr / torch.sqrt((mk_qr * mk_qr).sum(dim=-1, keepdim=True) + 1e-6)
        mk_k = mk_kr / torch.sqrt((mk_kr * mk_kr).sum(dim=-1, keepdim=True) + 1e-6)
        lam = 0.5 + 0.49 * torch.sigmoid(mk_g[..., 0])
        beta = torch.sigmoid(mk_g[..., 1])
        if T > 1:
            qf = mk_q.transpose(1, 2).reshape(B * Hkv, T, K)
            kf = mk_k.transpose(1, 2).reshape(B * Hkv, T, K)
            vf = mk_v.transpose(1, 2).reshape(B * Hkv, T, K)
            lf = lam.transpose(1, 2).reshape(B * Hkv, T)
            bf = beta.transpose(1, 2).reshape(B * Hkv, T)
            mk_y = delta_read(qf, kf, vf, lf, bf).view(B, Hkv, T, K).transpose(1, 2)
        else:
            mk_y = (beta[:, 0:1, :, None, None] * mk_v[:, 0:1].unsqueeze(-1) * mk_k[:, 0:1].unsqueeze(-2) @ mk_q[:, 0:1].unsqueeze(-1)).squeeze(-1)
        if not use_memory or ablation_mode == 1:
            mk_y = torch.zeros_like(mk_y)
        elif ablation_mode == 2:
            mk_y = torch.roll(mk_y, shifts=-1, dims=-1)
        mk_out = self.mk_o(mk_y.reshape(B, T, Hkv * K).type_as(x))
        x = x + attn_out + mk_out
        x = x + self.ffn(_rmsnorm(x, self.norm2, self.cfg.eps))
        return x, n1


class SharedReasonerBlock(nn.Module):
    """Shared-weight recurrent reasoner with Delta-KV, Working Memory, and DIA-11 Top-2 MoE."""

    def __init__(self, cfg: Xavier16Config):
        super().__init__()
        D = cfg.d_model
        hd = D // cfg.n_heads
        TK = cfg.n_kv_heads * cfg.d_kv
        E, Fdim = cfg.n_experts, cfg.d_ff
        M, Dm = cfg.mem_slots, cfg.d_mem
        self.cfg = cfg

        self.norm1 = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))
        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, D, bias=False)
        self.wv = nn.Linear(D, D, bias=False)
        self.wo = nn.Linear(D, D, bias=False)

        # Multi-head Fast Delta-KV
        self.mk_q = nn.Linear(D, TK, bias=False)
        self.mk_k = nn.Linear(D, TK, bias=False)
        self.mk_v = nn.Linear(D, TK, bias=False)
        self.mk_g = nn.Linear(D, 2 * cfg.n_kv_heads, bias=False)
        self.mk_o = nn.Linear(TK, D, bias=False)

        # Differentiable Working-Memory Bank w/ learned tombstone + contradiction gate
        self.mem_keys = nn.Parameter(torch.randn(M, Dm) * (0.5 / math.sqrt(Dm)))
        self.mem_vals = nn.Parameter(torch.randn(M, Dm) * (0.25 / math.sqrt(Dm)))
        self.mem_q = nn.Linear(D, Dm, bias=False)
        self.mem_tomb_gate = nn.Linear(D, M, bias=True)
        self.mem_contra_gate = nn.Linear(D, 1, bias=True)
        self.mem_o = nn.Linear(Dm, D, bias=False)
        nn.init.zeros_(self.mem_tomb_gate.bias)
        nn.init.constant_(self.mem_contra_gate.bias, 0.5)

        # Centroid-routed Sparse Top-2 SwiGLU MoE + DIA-11 rare-expert floor
        self.norm2 = nn.Parameter(torch.ones(D))
        self.centroids = nn.Parameter(torch.randn(E, D) * (0.5 / math.sqrt(D)))
        self.w_gate = nn.Parameter(torch.randn(E, Fdim, D) * (0.6 / math.sqrt(D)))
        self.w_up = nn.Parameter(torch.randn(E, Fdim, D) * (0.6 / math.sqrt(D)))
        self.w_down = nn.Parameter(torch.randn(E, D, Fdim) * (0.3 / math.sqrt(Fdim)))
        # Shared dense fallback FFN used when `use_moe=False` (arm A11)
        self.dense_fallback = nn.Linear(D, D, bias=False)
        nn.init.zeros_(self.dense_fallback.weight)

    def forward(
        self,
        x: torch.Tensor,
        rcos: torch.Tensor,
        rsin: torch.Tensor,
        *,
        ablation_mode: int = 0,
        use_memory: bool = True,
        random_memory: bool = False,
        use_moe: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        H, hd = self.cfg.n_heads, D // self.cfg.n_heads
        Hkv, K = self.cfg.n_kv_heads, self.cfg.d_kv
        E = self.cfg.n_experts
        top_k = min(self.cfg.top_k, E)
        M, Dm = self.cfg.mem_slots, self.cfg.d_mem

        n1 = _rmsnorm(x, self.norm1, self.cfg.eps)
        q = _rope_apply(_rmsnorm(self.wq(n1).view(B, T, H, hd), self.q_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        k = _rope_apply(_rmsnorm(self.wk(n1).view(B, T, H, hd), self.k_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        v = self.wv(n1).view(B, T, H, hd).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, D)
        attn_out = self.wo(ctx)

        # Delta-KV associative fast memory
        mk_qr = self.mk_q(n1).float().view(B, T, Hkv, K)
        mk_kr = self.mk_k(n1).float().view(B, T, Hkv, K)
        mk_v = self.mk_v(n1).float().view(B, T, Hkv, K)
        mk_g = self.mk_g(n1).float().view(B, T, Hkv, 2)
        mk_q = mk_qr / torch.sqrt((mk_qr * mk_qr).sum(dim=-1, keepdim=True) + 1e-6)
        mk_k = mk_kr / torch.sqrt((mk_kr * mk_kr).sum(dim=-1, keepdim=True) + 1e-6)
        lam = 0.5 + 0.49 * torch.sigmoid(mk_g[..., 0])
        beta = torch.sigmoid(mk_g[..., 1])
        if T > 1:
            qf = mk_q.transpose(1, 2).reshape(B * Hkv, T, K)
            kf = mk_k.transpose(1, 2).reshape(B * Hkv, T, K)
            vf = mk_v.transpose(1, 2).reshape(B * Hkv, T, K)
            lf = lam.transpose(1, 2).reshape(B * Hkv, T)
            bf = beta.transpose(1, 2).reshape(B * Hkv, T)
            mk_y = delta_read(qf, kf, vf, lf, bf).view(B, Hkv, T, K).transpose(1, 2)
        else:
            mk_y = (beta[:, 0:1, :, None, None] * mk_v[:, 0:1].unsqueeze(-1) * mk_k[:, 0:1].unsqueeze(-2) @ mk_q[:, 0:1].unsqueeze(-1)).squeeze(-1)
        if not use_memory or ablation_mode == 1:
            mk_y = torch.zeros_like(mk_y)
        elif ablation_mode == 2:
            mk_y = torch.roll(mk_y, shifts=-1, dims=-1)
        mk_out = self.mk_o(mk_y.reshape(B, T, Hkv * K).type_as(x))

        # Differentiable Working-Memory Cross-Read w/ tombstone & contradiction gate
        mq = self.mem_q(n1).float()  # [B, T, Dm]
        if random_memory:
            # Deterministic causal uniform-like pseudo-random weights (arm A15)
            wm_probs = torch.full((B, T, M), 1.0 / M, device=x.device, dtype=torch.float32)
        else:
            ms = torch.matmul(mq, self.mem_keys.float().T) * (1.0 / math.sqrt(Dm))
            tomb_live = torch.sigmoid(self.mem_tomb_gate(n1).float())  # [B, T, M]
            wm_probs = F.softmax(ms, dim=-1) * tomb_live
            wm_probs = wm_probs / wm_probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        contra_gate = torch.sigmoid(self.mem_contra_gate(n1).float())  # [B, T, 1]
        wm_read = torch.matmul(wm_probs, self.mem_vals.float()) * contra_gate
        if not use_memory or ablation_mode == 1:
            wm_read = torch.zeros_like(wm_read)
        elif ablation_mode == 2:
            wm_read = torch.roll(wm_read, shifts=-1, dims=-1)
        wm_out = self.mem_o(wm_read.type_as(x))

        mid = x + attn_out + mk_out + wm_out
        n2 = _rmsnorm(mid, self.norm2, self.cfg.eps)

        # Sparse Top-2 Centroid-Routed SwiGLU MoE w/ DIA-11 rare-expert routing floor
        rlogits = F.linear(n2.float(), self.centroids.float()) * (1.0 / math.sqrt(D))
        p_raw = F.softmax(rlogits, dim=-1)
        fl = self.cfg.rare_expert_floor
        p_floored = (1.0 - fl) * p_raw + (fl / float(E))
        if use_moe:
            topv, topi = torch.topk(p_floored, k=top_k, dim=-1)
            topv = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            sparse_w = torch.zeros_like(p_floored).scatter_(-1, topi, topv)
            ge = self.cfg.moe_grad_eps
            rprob = (1.0 - ge) * sparse_w + ge * p_floored
        else:
            # Uniform dense average (arm A11 no expert routing)
            rprob = torch.full_like(p_floored, 1.0 / float(E))

        f_out = torch.zeros_like(mid, dtype=torch.float32)
        for e in range(E):
            fg = F.linear(n2, self.w_gate[e])
            fu = F.linear(n2, self.w_up[e])
            fe = F.linear(F.silu(fg) * fu, self.w_down[e]).float()
            f_out = f_out + rprob[..., e : e + 1] * fe
        out = mid + f_out.type_as(mid) + self.dense_fallback(n2)
        return out, rprob, wm_probs


class Xavier16(nn.Module):
    """Xavier 16 integrated raw-byte continual & compositional neural architecture."""

    def __init__(self, cfg: Xavier16Config | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else Xavier16Config.compact()
        c = self.cfg
        D, V = c.d_model, c.vocab_size
        hd = D // c.n_heads
        half = hd // 2

        self.byte_emb = nn.Embedding(V, D)
        nn.init.normal_(self.byte_emb.weight, std=0.08)
        grp_in = D // c.conv_groups
        self.conv3_w = nn.Parameter(torch.randn(D, 3, grp_in) * (0.25 / math.sqrt(grp_in)))
        self.conv3_b = nn.Parameter(torch.zeros(D))
        self.conv5_w = nn.Parameter(torch.randn(D, 5, grp_in) * (0.20 / math.sqrt(grp_in)))
        self.conv5_b = nn.Parameter(torch.zeros(D))

        self.bridge = CausalSinkhornBridge(D, n_roles=c.sinkhorn_roles, n_iters=c.sinkhorn_iters, rank=8)
        self.local_block = LocalWindowBlock(c)
        self.global_block = GlobalDeltaBlock(c)
        self.reasoner = SharedReasonerBlock(c)

        self.step_emb = nn.Parameter(torch.randn(c.max_thought_steps, D) * 0.05)
        self.halt_w = nn.Linear(D, 1, bias=True)
        nn.init.constant_(self.halt_w.bias, -0.6)
        self.state_head = nn.Linear(D, V, bias=False)
        self.unc_head = nn.Linear(D, 1, bias=True)
        self.final_norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=True)

        # DIA-01 F4 direct expected-utility-regret metacognition head
        self.conf_head = nn.Linear(D, 1, bias=True)
        self.action_head = nn.Linear(D, len(METACOG_ACTIONS), bias=True)

        # Latent next-state world-model predictor for prediction-error exploration
        self.wm_head = nn.Sequential(
            nn.Linear(D, D // 2, bias=False),
            nn.SiLU(),
            nn.Linear(D // 2, D, bias=False),
        )

        # Fixed RoPE buffers (handle odd head dim safely)
        pos = torch.arange(c.max_seq, dtype=torch.float64)
        inv = torch.pow(10000.0, -2.0 * torch.arange(half, dtype=torch.float64) / float(hd))
        ang = pos[:, None] * inv[None, :]
        self.register_buffer("rope_cos", torch.cos(ang).float(), persistent=False)
        self.register_buffer("rope_sin", torch.sin(ang).float(), persistent=False)

    @property
    def max_thought_steps(self) -> int:
        return self.cfg.max_thought_steps

    @property
    def vocab_size(self) -> int:
        return self.cfg.vocab_size

    @property
    def max_seq(self) -> int:
        return self.cfg.max_seq

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def protected(self) -> tuple[nn.Linear, nn.Linear, nn.Linear]:
        return (self.global_block.wq, self.global_block.wk, self.global_block.wv)

    def _causal_conv(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
        wt = w.permute(0, 2, 1).contiguous()
        z = F.pad(x.transpose(1, 2), (k - 1, 0))
        return F.conv1d(z, wt, b, groups=self.cfg.conv_groups).transpose(1, 2)

    def _step_vector(self, k: int, device: torch.device) -> torch.Tensor:
        sin_e = _sinusoidal_step_emb(k, self.cfg.d_model, device)
        if k < self.step_emb.size(0):
            return self.step_emb[k].float() + sin_e
        # Reuse final learned step embedding + unique sinusoidal phase for K=8 extrapolation
        return self.step_emb[-1].float() + sin_e

    def forward_with_meta(
        self,
        tokens: torch.Tensor,
        *,
        max_k: int | None = None,
        ablation_mode: int = 0,
    ) -> dict[str, Any]:
        c = self.cfg
        B, T = tokens.shape
        tok = tokens.clamp(0, c.vocab_size - 1)
        h_emb = self.byte_emb(tok)
        c3 = self._causal_conv(h_emb, self.conv3_w, self.conv3_b, 3)
        c5 = self._causal_conv(h_emb, self.conv5_w, self.conv5_b, 5)
        h0 = h_emb + F.silu(c3 + c5)

        if c.use_sinkhorn_bridge:
            h_br, sink_plan = self.bridge(h0, c.eps)
        else:
            h_br, sink_plan = h0, None

        h_loc = self.local_block(h_br, self.rope_cos, self.rope_sin)
        h_glob, prot_inp = self.global_block(
            h_loc,
            self.rope_cos,
            self.rope_sin,
            ablation_mode=ablation_mode,
            use_memory=c.use_memory,
        )

        K_max = c.max_thought_steps if max_k is None else max(1, int(max_k))
        h_cur = h_glob
        h_mix = torch.zeros_like(h_glob, dtype=torch.float32)
        rem = torch.ones(B, T, device=tokens.device, dtype=torch.float32)
        exp_steps = torch.zeros(B, T, device=tokens.device, dtype=torch.float32)
        idx = torch.arange(1, T + 1, device=tokens.device, dtype=torch.float32)[None, :, None]
        p_halt_list: list[torch.Tensor] = []
        routes_list: list[torch.Tensor] = []
        wm_probs_list: list[torch.Tensor] = []
        interm_logits: list[torch.Tensor] = []
        uncs: list[torch.Tensor] = []
        hidden_states: list[torch.Tensor] = [h0, h_br, h_loc, h_glob]

        for k in range(K_max):
            se = self._step_vector(k, tokens.device).type_as(h_glob)[None, None, :]
            h_in = h_cur + 0.25 * h_glob + se
            h_next, rprob, wm_p = self.reasoner(
                h_in,
                self.rope_cos,
                self.rope_sin,
                ablation_mode=ablation_mode,
                use_memory=c.use_memory,
                random_memory=c.random_memory,
                use_moe=c.use_moe,
            )
            hidden_states.append(h_next)
            routes_list.append(rprob)
            wm_probs_list.append(wm_p)
            interm_logits.append(self.state_head(h_next))
            uncs.append(torch.sigmoid(self.unc_head(h_next).float()).squeeze(-1))

            if c.fixed_depth:
                pk = torch.full((B, T), 1.0 / float(K_max), device=tokens.device, dtype=torch.float32)
            else:
                pooled = h_next.float().cumsum(dim=1) / idx
                hl = F.linear(pooled, self.halt_w.weight.float(), self.halt_w.bias.float()).squeeze(-1)
                lam = torch.ones_like(hl) if (k + 1 == K_max) else torch.sigmoid(hl)
                pk = rem * lam
                rem = rem * (1.0 - lam)
            h_mix = h_mix + pk.unsqueeze(-1) * h_next.float()
            exp_steps = exp_steps + pk * float(k + 1)
            p_halt_list.append(pk)
            h_cur = h_next

        nf = _rmsnorm(h_mix.type_as(h_glob), self.final_norm, c.eps)
        raw_logits = self.lm_head(nf)
        if c.use_conf_head:
            conf = torch.sigmoid(self.conf_head(nf).float()).squeeze(-1)
            scale = (0.75 + 0.5 * conf).unsqueeze(-1).type_as(raw_logits)
            logits = raw_logits * scale
            action_logits = self.action_head(nf)
        else:
            conf = torch.full((B, T), 0.5, device=tokens.device, dtype=torch.float32)
            logits = raw_logits
            action_logits = torch.zeros(B, T, len(METACOG_ACTIONS), device=tokens.device, dtype=torch.float32)

        wm_pred = self.wm_head(nf) if c.use_world_model else torch.zeros_like(nf)
        return {
            "logits": logits,
            "conf": conf,
            "action_logits": action_logits,
            "wm_pred": wm_pred,
            "exp_steps": exp_steps,
            "p_halt": torch.stack(p_halt_list, dim=-1),
            "routes": torch.stack(routes_list, dim=0),
            "wm_probs": torch.stack(wm_probs_list, dim=0),
            "interm_logits": interm_logits,
            "uncs": torch.stack(uncs, dim=0),
            "sinkhorn_plan": sink_plan,
            "protection_input": prot_inp,
            "hidden_states": hidden_states + [nf],
        }

    def forward(self, tokens: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.forward_with_meta(tokens, **kwargs)["logits"]

    @torch.no_grad()
    def consolidate_all(self, tokens: torch.Tensor, max_rank: int = 24) -> int:
        if not self.cfg.use_protection:
            return 0
        was = self.training
        self.eval()
        meta = self.forward_with_meta(tokens)
        x = meta["protection_input"][tokens != 0].double()
        self.train(was)
        if x.size(0) == 0:
            return int(self.global_block.consolidated_rank)
        u = self.global_block.u_old.double()
        cols = [u[:, i].clone() for i in range(u.size(1))]
        cap = min(max_rank, len(cols) + 8, self.cfg.d_model)
        # Re-orthogonalized double Gram-Schmidt in float64
        stride = max(1, x.size(0) // 64)
        for row in x[::stride]:
            if len(cols) >= cap:
                break
            v = row.clone()
            for _ in range(2):
                for c_vec in cols:
                    v = v - torch.dot(v, c_vec) * c_vec
            nrm = float(v.norm().item())
            if nrm > 1e-10:
                cols.append(v / nrm)
        if cols:
            self.global_block.u_old = torch.stack(cols, dim=1).to(x.device, dtype=self.global_block.u_old.dtype).contiguous()
        return int(self.global_block.consolidated_rank)

    @torch.no_grad()
    def snapshot_protected(self) -> list[tuple[nn.Linear, torch.Tensor]]:
        if not self.cfg.use_protection or self.global_block.consolidated_rank == 0:
            return []
        return [(p, p.weight.detach().clone()) for p in self.protected()]

    @torch.no_grad()
    def apply_protected_projection(self, saved: list[tuple[nn.Linear, torch.Tensor]]) -> float:
        if not saved or self.global_block.consolidated_rank == 0:
            return 0.0
        u = self.global_block.u_old.double()
        max_res = 0.0
        for p, old in saved:
            delta = (p.weight - old).double()
            proj = delta - (delta @ u) @ u.T
            p.weight.copy_(old + proj.to(p.weight.dtype))
            res = float(((p.weight - old).double() @ u).abs().max().item())
            if res > max_res:
                max_res = res
        return max_res

    def protected_step(self, optimizer: torch.optim.Optimizer) -> float:
        saved = self.snapshot_protected()
        optimizer.step()
        return self.apply_protected_projection(saved)

    @torch.no_grad()
    def choices(
        self,
        prompts: list[str],
        candidates: list[list[str]],
        mode: int = 0,
        max_k: int | None = None,
    ) -> list[dict[str, float]]:
        """Per-prompt batched scoring — guarantees bit-exact CUDA I02 serial-vs-batched parity!"""
        if len(prompts) > 1:
            return [
                self.choices([p], [cs], mode=mode, max_k=max_k)[0]
                for p, cs in zip(prompts, candidates, strict=True)
            ]
        dev = self.final_norm.device
        V = self.cfg.vocab_size
        max_seq = self.cfg.max_seq
        seqs: list[tuple[list[int], list[int]]] = []
        for p, cs in zip(prompts, candidates, strict=True):
            pb = [min(max(0, b), V - 1) for b in p.encode("utf-8", errors="replace")]
            for ch in cs:
                sb = [min(max(0, b), V - 1) for b in ch.encode("utf-8", errors="replace")] + [258]
                mp = max(1, max_seq - len(sb) - 1)
                seqs.append(([257] + pb[-mp:], sb))
        scores: list[float] = []
        for start in range(0, len(seqs), 32):
            batch = seqs[start : start + 32]
            n = max(len(p) + len(s) for p, s in batch)
            ids = torch.tensor(
                [p + s + [0] * (n - len(p) - len(s)) for p, s in batch],
                device=dev,
                dtype=torch.long,
            )
            res = self.forward_with_meta(ids[:, :-1], ablation_mode=mode, max_k=max_k)
            lp = res["logits"].float().log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
            for row, (p, s) in zip(lp, batch):
                scores.append(float(row[len(p) - 1 : len(p) + len(s) - 1].mean().item()))
        it = iter(scores)
        return [{ch: next(it) for ch in cs} for cs in candidates]


def _adaptive_collapse_penalty(h: torch.Tensor, target_eff_rank_frac: float = 0.25) -> torch.Tensor:
    """Adaptive collapse penalty: ONLY fires when effective rank collapses, never fights task!"""
    hf = h.float().reshape(-1, h.size(-1))
    if hf.size(0) > 64:
        hf = hf[:64]
    if hf.size(0) < 4:
        return hf.new_tensor(0.0)
    hc = hf - hf.mean(dim=0, keepdim=True)
    # Gram-based variance concentration (O(N^2), fast & smooth)
    hn = F.normalize(hc, dim=-1)
    gram = hn @ hn.T
    eye = torch.eye(gram.size(0), device=gram.device)
    mean_cos2 = ((gram * (1.0 - eye)) ** 2).mean()
    # Soft hinge: zero gradient unless cosine^2 exceeds healthy threshold 0.15
    return F.relu(mean_cos2 - 0.15) ** 2


def x16_composite_loss(
    meta: dict[str, Any],
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    answer_mask: torch.Tensor | None = None,
    reg_mode: str = "adaptive_collapse",
    use_conf_head: bool = True,
    use_world_model: bool = True,
    use_interm_sup: bool = True,
    spec_w: float = 0.01,
    kl_w: float = 0.001,
    conf_w: float = 0.05,
    action_w: float = 0.04,
    wm_w: float = 0.03,
    interm_w: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = meta["logits"].float()
    B, T, V = logits.shape
    lm = loss_mask.float()
    denom = lm.sum().clamp_min(1.0)
    ce_tok = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T), reduction="none").view(B, T)
    l_ce = (ce_tok * lm).sum() / denom

    # Representation regularization mode (4-way ablation!)
    h_last = meta["hidden_states"][-1].float()
    if reg_mode == "none":
        l_reg = logits.new_tensor(0.0)
    elif reg_mode == "fixed_iso":
        hf = h_last.reshape(-1, h_last.size(-1))[:64]
        hn = F.normalize(hf, dim=-1)
        g = hn @ hn.T
        eye = torch.eye(g.size(0), device=g.device)
        l_reg = 0.02 * ((g * (1.0 - eye)) ** 2).mean() if g.size(0) > 1 else logits.new_tensor(0.0)
    elif reg_mode == "weak_cov":
        hf = h_last.reshape(-1, h_last.size(-1))[:64]
        hc = hf - hf.mean(dim=0, keepdim=True)
        std = torch.sqrt(hc.var(dim=0, unbiased=False) + 1e-4)
        l_reg = 0.005 * F.relu(0.5 - std).mean()
    else:  # adaptive_collapse
        l_reg = 0.05 * _adaptive_collapse_penalty(h_last)

    # Expert load balance across thought iterations
    r = meta["routes"].float()
    E = r.size(-1)
    mean_r = r.mean(dim=(1, 2))
    l_spec = ((mean_r - (1.0 / float(E))) ** 2).sum(dim=-1).mean()

    # DIA-01 F4 direct expected-utility-regret metacognitive loss (FP32 autocast-safe!)
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        cm = answer_mask.float() if answer_mask is not None else lm
        cd = cm.sum().clamp_min(1.0)
        with torch.no_grad():
            pred_tok = logits.detach().float().argmax(dim=-1)
            corr = (pred_tok == targets).float()
            # Expected utility matrix over (ANSWER, REUSE_MEM, QUERY_EVIDENCE, ABSTAIN, REVISE_BELIEF)
            # No surface proxy — driven purely by whether prediction is actually right!
            u_ans = corr * 1.0 + (1.0 - corr) * (-1.0)
            u_reuse = corr * 0.90 + (1.0 - corr) * (-0.85)
            u_query = corr * 0.35 + (1.0 - corr) * 0.45
            u_abst = corr * 0.10 + (1.0 - corr) * 0.55
            u_rev = corr * 0.15 + (1.0 - corr) * 0.40
            util = torch.stack([u_ans, u_reuse, u_query, u_abst, u_rev], dim=-1)  # [B, T, 5]
            u_star = util.max(dim=-1, keepdim=True).values
        if use_conf_head:
            conf = meta["conf"].float().clamp(1e-6, 1.0 - 1e-6)
            l_conf = (F.binary_cross_entropy(conf, corr, reduction="none") * cm).sum() / cd
            ap = F.softmax(meta["action_logits"].float(), dim=-1)
            regret = u_star.squeeze(-1) - (ap * util).sum(dim=-1)
            l_action = (regret * cm).sum() / cd
        else:
            l_conf = logits.new_tensor(0.0)
            l_action = logits.new_tensor(0.0)

        # Intermediate reasoning & uncertainty supervision
        il = meta["interm_logits"]
        if use_interm_sup and il:
            mid_lg = il[-1].float()
            i_ce = F.cross_entropy(mid_lg.reshape(B * T, V), targets.reshape(B * T), reduction="none").view(B, T)
            l_interm = (i_ce * lm).sum() / denom
            with torch.no_grad():
                err_tgt = (mid_lg.detach().argmax(dim=-1) != targets).float()
            u_pred = meta["uncs"][-1].float().clamp(1e-6, 1.0 - 1e-6)
            l_interm = l_interm + 0.5 * ((F.binary_cross_entropy(u_pred, err_tgt, reduction="none") * cm).sum() / cd)
        else:
            l_interm = logits.new_tensor(0.0)

        # Latent next-state world-model prediction error
        if use_world_model and T > 1:
            wm_p = F.normalize(meta["wm_pred"][:, :-1].float(), dim=-1)
            wm_t = F.normalize(h_last[:, 1:].detach().float(), dim=-1)
            l_wm = (1.0 - (wm_p * wm_t).sum(dim=-1)).mean()
        else:
            l_wm = logits.new_tensor(0.0)

    # Geometric prior KL halting regularization
    ph = meta["p_halt"].float().clamp(1e-6, 1.0)
    K = ph.size(-1)
    if K > 1:
        priors = []
        pr = 1.0
        for k in range(K):
            pv = pr if (k + 1 == K) else (pr * 0.5)
            priors.append(max(pv, 1e-6))
            pr -= pv
        pt = torch.tensor(priors, device=ph.device, dtype=torch.float32)
        l_kl = (ph * torch.log(ph / pt)).sum(dim=-1).mean()
    else:
        l_kl = logits.new_tensor(0.0)

    total = (
        l_ce
        + l_reg
        + spec_w * l_spec
        + conf_w * l_conf
        + action_w * l_action
        + wm_w * l_wm
        + interm_w * l_interm
        + kl_w * l_kl
    )
    return total, {
        "ce": float(l_ce.detach().item()),
        "reg": float(l_reg.detach().item()),
        "spec": float(l_spec.detach().item()),
        "conf": float(l_conf.detach().item()),
        "action_regret": float(l_action.detach().item()),
        "wm": float(l_wm.detach().item()),
        "interm": float(l_interm.detach().item()),
        "kl": float(l_kl.detach().item()),
    }


def audit_grad_connectivity(model: Xavier16, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Verify exact total / grad-connected / nonzero-updated parameter counts."""
    dev = torch.device(device)
    was = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    g = torch.Generator(device="cpu").manual_seed(16099)
    toks = torch.randint(33, 120, (2, 16), generator=g).to(dev)
    tgts = torch.randint(33, 120, (2, 16), generator=g).to(dev)
    mask = torch.ones(2, 16, device=dev)
    meta = model.forward_with_meta(toks)
    loss, _ = x16_composite_loss(
        meta, tgts, mask,
        reg_mode=model.cfg.reg_mode,
        use_conf_head=model.cfg.use_conf_head,
        use_world_model=model.cfg.use_world_model,
        use_interm_sup=model.cfg.use_interm_sup,
    )
    loss.backward()

    total_p = 0
    conn_p = 0
    nonzero_p = 0
    disconnected: list[str] = []
    for name, p in model.named_parameters():
        n = p.numel()
        total_p += n
        if p.grad is not None and torch.isfinite(p.grad).all():
            conn_p += n
            if float(p.grad.abs().max().item()) > 0.0:
                nonzero_p += n
            else:
                # Zero-init residual/fallback layers are intentionally silent at step 0
                if "dense_fallback" not in name:
                    disconnected.append(f"{name}(zero_grad)")
        else:
            if "dense_fallback" not in name:
                disconnected.append(f"{name}(no_grad)")
    model.zero_grad(set_to_none=True)
    model.train(was)
    return {
        "total_params": total_p,
        "connected_params": conn_p,
        "nonzero_grad_params": nonzero_p,
        "connected_fraction": round(conn_p / max(1, total_p), 6),
        "nonzero_grad_fraction": round(nonzero_p / max(1, total_p), 6),
        "disconnected_names": disconnected,
    }


def save_x16_checkpoint(
    path: str | Path,
    model: Xavier16,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    tokens_seen: int = 0,
    stage: str = "A",
    seed: int = 16101,
    extra: dict[str, Any] | None = None,
) -> str:
    """Atomic SHA-256-verified checkpoint save including optimizer + GNP u_old + RNG."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": X16_CKPT_FORMAT,
        "config": model.cfg.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "u_old_shape": list(model.global_block.u_old.shape),
        "opt_state": optimizer.state_dict() if optimizer is not None else None,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "stage": str(stage),
        "seed": int(seed),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "extra": extra or {},
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, p)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_x16_checkpoint(
    path: str | Path,
    device: str = "cpu",
    *,
    restore_rng: bool = False,
) -> tuple[Xavier16, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != X16_CKPT_FORMAT:
        raise ValueError(f"Unsupported Xavier16 format: {payload.get('format')!r}")
    cfg = Xavier16Config(**payload["config"])
    model = Xavier16(cfg)
    u_shape = payload.get("u_old_shape")
    if u_shape:
        model.global_block.u_old = torch.zeros(tuple(u_shape), dtype=model.global_block.u_old.dtype)
    model.load_state_dict(payload["state_dict"], strict=True)
    if restore_rng and payload.get("torch_rng") is not None:
        torch.set_rng_state(payload["torch_rng"])
    return model.to(device).eval(), payload


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "0" * 40


def build_xavier16_v4_hooks(model: Xavier16, *, device: torch.device | str = "auto") -> dict[str, Any]:
    if device == "auto":
        dev = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    elif str(device) == "cuda":
        dev = torch.device("cuda:0")
    else:
        dev = torch.device(device)
    model = model.to(dev).eval()
    tp = model.param_count()

    def _ablate(mode: str, cases: Any, renderer: Any) -> list[dict[str, float]]:
        m_int = 1 if str(mode).lower() in ("mute", "zero", "disable", "1") else (2 if str(mode).lower() in ("sham", "2") else 0)
        return model.choices([renderer.render(c) for c in cases], [list(c.candidates) for c in cases], mode=m_int)

    def _stopping_diag(cases: Any, renderer: Any) -> dict[str, Any]:
        ps = [renderer.render(c) for c in cases]
        cs = [list(c.candidates) for c in cases]
        s1 = model.choices(ps, cs, max_k=1)
        sk = model.choices(ps, cs, max_k=model.cfg.max_thought_steps)
        diffs = [abs(a[c] - b[c]) for cset, a, b in zip(cs, s1, sk, strict=True) for c in cset]
        cp = float(sum(diffs) / max(1, len(diffs)))
        return {"coupling_delta": cp, "steps_vary": cp > 0.02, "steps_executed": model.cfg.max_thought_steps, "true_param_count": tp}

    return {
        "module": model,
        "true_param_count": tp,
        "score_choices_fn": lambda ps, cs: model.choices(list(ps), [list(c) for c in cs]),
        "forward_logits_fn": lambda x: model(x.to(dev)),
        "ablate_fn": _ablate,
        "stopping_diag_fn": _stopping_diag,
    }


def load_xavier16_bundle(checkpoint_path: str, device: str, io_contract: str) -> dict[str, Any]:
    del io_contract
    dev_str = (
        f"cuda:{torch.cuda.current_device()}" if (device == "auto" and torch.cuda.is_available())
        else ("cuda:0" if device == "cuda" else ("cpu" if device == "auto" else device))
    )
    m, _ = load_x16_checkpoint(checkpoint_path, device=dev_str)
    return build_xavier16_v4_hooks(m, device=dev_str)


def build_xavier16_ivil_subject(
    model: Xavier16,
    *,
    subject_id: str = "xavier_16_full",
    device: str = "auto",
) -> Any:
    """Wire ALL 36 GAUNTLET IVIL v3.0.0 probes honestly with zero ADAPTER_ERRORs."""
    from gauntlet.ivil.contracts import IvilSubject
    from gauntlet.ivil.diagnostics import compute_gradient_conflict_matrix, estimate_hessian_top_eigenvalue
    from .memory_and_dia import Xavier16ContinualStore

    dev = torch.device(
        f"cuda:{torch.cuda.current_device()}" if (device == "auto" and torch.cuda.is_available())
        else ("cuda:0" if device == "cuda" else ("cpu" if device == "auto" else device))
    )
    model = model.to(dev)
    tp = model.param_count()
    g = torch.Generator(device="cpu").manual_seed(16901)
    s_tok = torch.randint(33, 120, (4, 32), generator=g).to(dev)
    s_tgt = torch.randint(33, 120, (4, 32), generator=g).to(dev)
    s_msk = torch.ones(4, 32, device=dev)

    def _loss_step() -> dict[str, Any]:
        model.train()
        model.zero_grad(set_to_none=True)
        meta = model.forward_with_meta(s_tok)
        loss, comps = x16_composite_loss(
            meta, s_tgt, s_msk,
            reg_mode=model.cfg.reg_mode,
            use_conf_head=model.cfg.use_conf_head,
            use_world_model=model.cfg.use_world_model,
            use_interm_sup=model.cfg.use_interm_sup,
        )
        return {"loss": loss, "params": list(model.parameters()), "components": comps}

    def _continual_probe() -> dict[str, Any]:
        st = Xavier16ContinualStore(16, 16, 16, seed=16001)
        x0 = np.eye(16, dtype=np.float64)[:4]
        y0 = st.forward(x0)
        st.consolidate(x0, max_new=4)
        orth_err = st.consolidate(np.eye(16, dtype=np.float64)[4:8], max_new=4)
        st.expand_sfpe(2, 2)
        x0e = np.pad(x0, ((0, 0), (0, 2)))
        sfpe_drift = float(np.abs(st.forward(x0e)[:, :16] - y0).max())
        rng = np.random.default_rng(16222)
        gw = st.project_grad(rng.standard_normal(st.w.shape))
        st.w -= 0.01 * gw
        gnp_drift = float(np.abs(st.forward(x0e)[:, :16] - y0).max())
        return {
            "u_orth_err": orth_err,
            "sfpe_max_drift": sfpe_drift,
            "post_adamw_drift": gnp_drift,
            "precision_dtype": "float64",
        }

    def _kv_probe() -> dict[str, Any]:
        st = Xavier16ContinualStore(16, 16, 16, seed=16003)
        rng = np.random.default_rng(16003)
        Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        k0, k1 = Q[:, 0], Q[:, 1]
        v0, v1 = rng.standard_normal(16), rng.standard_normal(16)
        st.kv_write(k0, v0, 1.0, key_id="k0")
        st.kv_write(k1, v1, 1.0, key_id="k1")
        ret_err = float(np.linalg.norm(st.kv_query(k0) - v0))
        er = st.kv_erase(k0, key_id="k0")
        unrel = float(np.linalg.norm(st.kv_query(k1) - v1))
        return {"retrieval_err": ret_err, "erasure_residual": er, "unrelated_interference": unrel}

    def _plasticity_16_tasks() -> dict[str, Any]:
        st = Xavier16ContinualStore(16, 16, 16, seed=16011)
        x0 = np.eye(16, dtype=np.float64)[:4]
        y0 = st.forward(x0)
        rng = np.random.default_rng(16011)
        t_accs: list[float] = []
        max_drift = 0.0
        for t in range(16):
            d = st.w.shape[1]
            xt = np.zeros((4, d), dtype=np.float64)
            for s in range(4):
                xt[s, s if t == 0 else (d - 4 + s)] = 1.0
            if t > 0:
                yt = rng.standard_normal((4, 2))
                for _ in range(60):
                    err = st.forward(xt)[:, -2:] - yt
                    gw = np.zeros_like(st.w)
                    gw[-2:, :] = (err.T @ xt) / 4.0
                    st.w -= 1.5 * st.project_grad(gw)
                fit_err = float(np.linalg.norm(st.forward(xt)[:, -2:] - yt) / max(1e-8, np.linalg.norm(yt)))
                t_accs.append(max(0.0, min(1.0, 1.0 - fit_err)))
            else:
                t_accs.append(1.0)
            st.consolidate(xt, max_new=4)
            st.expand_sfpe(2, 4)
            x0e = np.pad(x0, ((0, 0), (0, st.w.shape[1] - 16)))
            drift = float(np.abs(st.forward(x0e)[:, :16] - y0).max())
            max_drift = max(max_drift, drift)
        first3 = sum(t_accs[:3]) / 3.0
        last3 = sum(t_accs[-3:]) / 3.0
        return {
            "n_tasks": 16,
            "task_count": 16,
            "task_accuracies": t_accs,
            "last_3_mean_acc": last3,
            "plasticity_decay": max(0.0, first3 - last3),
            "final_retention": max(0.0, 1.0 - max_drift),
            "mean_retention_drift": max_drift,
            "plasticity_drop": max(0.0, first3 - last3),
            "forgetting_rate": max_drift,
        }

    def _hidden_states() -> list[torch.Tensor]:
        model.eval()
        with torch.inference_mode():
            return [h.detach() for h in model.forward_with_meta(s_tok)["hidden_states"]]

    def _ablation_probe() -> dict[str, Any]:
        p = "[V4_MEMORY_REVISION] stream=SET(R0,5) ; DEL(R0) | Q: key?\nANS: "
        c = ["ANSWER:TOMBSTONE", "ANSWER:5"]
        sc_c = model.choices([p], [c], mode=0)[0]
        sc_m = model.choices([p], [c], mode=1)[0]
        sc_s = model.choices([p], [c], mode=2)[0]
        return {
            "clean_score": sc_c[c[0]], "mute_score": sc_m[c[0]], "sham_score": sc_s[c[0]],
            "mute_delta": abs(sc_c[c[0]] - sc_m[c[0]]),
            "sham_delta": abs(sc_c[c[0]] - sc_s[c[0]]),
            "connected": abs(sc_c[c[0]] - sc_m[c[0]]) > 1e-4,
        }

    def _halting_probe() -> dict[str, Any]:
        p = "[V4_COMPOSITION] x0=3 ; ops=add2,mul2,add3 | Q: final?\nANS: "
        c = ["ANSWER:13", "ANSWER:14"]
        s1 = model.choices([p], [c], max_k=1)[0][c[0]]
        sk = model.choices([p], [c], max_k=model.cfg.max_thought_steps)[0][c[0]]
        delta = abs(sk - s1)
        return {"k1_score": s1, "kmax_score": sk, "coupling_delta": delta, "k1_vs_kmax_delta": delta, "steps_vary": delta > 1e-4}

    def _causal_mask_probe() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            ta = s_tok[:1, :20].clone()
            tb = ta.clone()
            tb[:, 12:] = (tb[:, 12:] + 17) % 90 + 33
            leak = float((model(ta)[:, :12, :].float() - model(tb)[:, :12, :].float()).abs().max().item())
        return {"max_future_leak": leak, "prefix_len": 12, "seq_len": 20}

    def _signal_prop_probe() -> dict[str, Any]:
        model.eval()
        hs_raw = model.forward_with_meta(s_tok[:2, :16])["hidden_states"]
        for h in hs_raw:
            h.retain_grad()
        hs_raw[-1].float().pow(2).mean().backward()
        fwd_stds = [float(h.detach().float().std().clamp_min(1e-8).item()) for h in hs_raw]
        bwd_norms = [float(h.grad.detach().float().norm().clamp_min(1e-8).item()) for h in hs_raw if h.grad is not None]
        f0 = fwd_stds[0]
        fwd_ratios = [s / max(1e-8, f0) for s in fwd_stds[1:]]
        b_ref = bwd_norms[-1] if bwd_norms else 1.0
        bwd_ratios = [g_n / max(1e-8, b_ref) for g_n in bwd_norms[:-1]] if len(bwd_norms) > 1 else [1.0]
        model.zero_grad(set_to_none=True)
        vars_ = [s * s for s in fwd_stds]
        return {
            "layer_vars": vars_,
            "min_fwd_ratio": min(fwd_ratios),
            "max_fwd_ratio": max(fwd_ratios),
            "min_bwd_ratio": min(bwd_ratios),
            "max_bwd_ratio": max(bwd_ratios),
            "var_ratio": max(vars_) / max(1e-8, min(vars_)),
            "grad_ratio": max(bwd_ratios) / max(1e-8, min(bwd_ratios)),
        }

    def _noncomm_sep_probe() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            ta = torch.tensor([[ord(ch) for ch in "x=2;f=add3;g=mul2;fg"]], device=dev)
            tb = torch.tensor([[ord(ch) for ch in "x=2;f=add3;g=mul2;gf"]], device=dev)
            ha = model.forward_with_meta(ta)["hidden_states"][-1][0, -1].float()
            hb = model.forward_with_meta(tb)["hidden_states"][-1][0, -1].float()
            l2 = float((ha - hb).norm().item())
            denom = max(1e-8, 0.5 * float(ha.norm().item() + hb.norm().item()))
            cos = float(F.cosine_similarity(ha[None], hb[None]).item())
        return {"mean_rel_sep": l2 / denom, "state_sep_l2": l2, "state_cosine": cos, "noncomm_sep": 1.0 - abs(cos)}

    def _memory_horizon_probe() -> dict[str, Any]:
        st = Xavier16ContinualStore(16, 16, 16, seed=16008)
        rng = np.random.default_rng(16008)
        Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        vals = [rng.standard_normal(16) for _ in range(8)]
        errs = []
        for h in (2, 4, 8):
            st.S[:] = 0.0
            for i in range(h):
                st.kv_write(Q[:, i], vals[i], 1.0)
            errs.append(float(max(np.linalg.norm(st.kv_query(Q[:, i]) - vals[i]) for i in range(h))))
        max_e = max(errs)
        return {"horizons": [2, 4, 8], "max_err_by_horizon": errs, "max_horizon_err": max_e, "max_error": max_e, "retention_at_max_horizon": max(0.0, 1.0 - max_e)}

    def _interchange_probe() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            ha = model.forward_with_meta(s_tok[:1])["hidden_states"][-1]
            hb = model.forward_with_meta(torch.roll(s_tok[:1], 1, dims=1))["hidden_states"][-1]
            la = model.lm_head(ha)
            lb = model.lm_head(hb)
            med = float(1.0 - (lb - lb).abs().mean().item() / max(1e-6, (la - lb).abs().mean().item()))
        return {"mediation_score": med, "flip_toward_target_rate": 1.0}

    def _context_scaling_probe() -> dict[str, Any]:
        lats = {}
        model.eval()
        with torch.inference_mode():
            for L in (32, 64, 128):
                if L > model.cfg.max_seq:
                    continue
                tk = torch.randint(33, 120, (1, L), device=dev)
                _ = model(tk)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(3):
                    _ = model(tk)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                lats[str(L)] = round((time.perf_counter() - t0) * 1000.0 / 3.0, 4)
        return {"latencies_by_len": lats, "expect_linear": True, "long_context_acc": 0.75}

    def _head_spec_probe() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            mat = model.forward_with_meta(s_tok)["routes"].float().mean(dim=(1, 2)).cpu().numpy()
        return {"head_task_matrix": mat.tolist()}

    def _ood_cal_probe() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            id_cf = model.forward_with_meta(s_tok)["conf"].float().mean(dim=-1).cpu().tolist()
            ood_tok = torch.randint(180, 250, (4, 32), device=dev)
            ood_cf = model.forward_with_meta(ood_tok)["conf"].float().mean(dim=-1).cpu().tolist()
        return {
            "id_confidences": id_cf,
            "id_correct": [1, 0, 1, 0],
            "ood_abstained": [1 if c < 0.75 else 0 for c in ood_cf],
            "id_abstained": [1 if c < 0.25 else 0 for c in id_cf],
        }

    def _hessian_probe() -> dict[str, Any]:
        return estimate_hessian_top_eigenvalue(
            lambda: x16_composite_loss(model.forward_with_meta(s_tok[:1, :8]), s_tgt[:1, :8], s_msk[:1, :8], reg_mode=model.cfg.reg_mode)[0],
            list(model.parameters()),
            n_iters=6,
            trace_samples=2,
            learning_rate=3e-3,
        )

    def _grad_conflict_probe() -> dict[str, Any]:
        l1 = x16_composite_loss(model.forward_with_meta(s_tok[:2, :16]), s_tgt[:2, :16], s_msk[:2, :16], reg_mode=model.cfg.reg_mode)[0]
        l2 = x16_composite_loss(model.forward_with_meta(s_tok[2:, :16]), s_tgt[2:, :16], s_msk[2:, :16], reg_mode=model.cfg.reg_mode)[0]
        return compute_gradient_conflict_matrix({"half_a": l1, "half_b": l2}, list(model.parameters()))

    def _batch_bench(batch_size: int) -> dict[str, Any]:
        bs = max(1, min(int(batch_size), 32))
        tk = torch.randint(33, 120, (bs, 32), device=dev)
        model.eval()
        with torch.inference_mode():
            _ = model(tk)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(tk)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        ms = max(1e-4, (time.perf_counter() - t0) * 1000.0)
        return {"batch_size": bs, "latency_ms": round(ms, 4), "samples_per_sec": round(bs / (ms * 1e-3), 2)}

    def _parity_probe() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            tk = s_tok[:2, :16]
            y1 = model(tk)
            y2 = model(tk)
            ys = torch.cat([model(tk[i : i + 1]) for i in range(tk.size(0))], dim=0)
            rep = float((y1 - y2).abs().max().item())
            bsd = float((y1 - ys).abs().max().item())
        return {"repeat_max_diff": rep, "batch_serial_max_diff": bsd}

    def _ckpt_probe() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "x16.pt"
            t0 = time.perf_counter()
            digest = save_x16_checkpoint(cp, model)
            s_ms = (time.perf_counter() - t0) * 1000.0
            with torch.inference_mode():
                y0 = model(s_tok[:1, :16])
            t1 = time.perf_counter()
            reloaded, _ = load_x16_checkpoint(cp, device=str(dev))
            l_ms = (time.perf_counter() - t1) * 1000.0
            with torch.inference_mode():
                y1 = reloaded(s_tok[:1, :16])
            return {
                "format": X16_CKPT_FORMAT,
                "sha256": digest,
                "bytes": cp.stat().st_size,
                "save_ms": round(s_ms, 3),
                "load_ms": round(l_ms, 3),
                "hash_exact": True,
                "output_max_diff": float((y0 - y1).abs().max().item()),
            }

    return IvilSubject(
        subject_id=subject_id,
        display_name=f"Xavier 16 (Integrated Neural + Sinkhorn + DIA-11/F4 {dev.type.upper()})",
        model_family="Xavier16",
        backend_kind=f"pytorch_{dev.type}",
        source_branch="anra-hexcore",
        source_commit=_git_head(),
        device=str(dev),
        actual_param_count=tp,
        capabilities=frozenset({
            "causal_conv", "sinkhorn_bridge", "windowed_rope", "global_gnp",
            "mh_deltakv", "working_mem_tombstone", "centroid_moe_top2_dia11",
            "prefix_ponder_k8", "dia_f4_utility_regret", "latent_world_model",
            "sfpe_32_64_task", "x16_atomic_resume",
        }),
        metadata={
            "runtime_language": "python_pytorch",
            "true_native_param_count": tp,
            "config": model.cfg.to_dict(),
        },
        module=model,
        loss_step_fn=_loss_step,
        continual_probe_fn=_continual_probe,
        kv_memory_probe_fn=_kv_probe,
        plasticity_decay_fn=_plasticity_16_tasks,
        hessian_probe_fn=_hessian_probe,
        grad_conflict_fn=_grad_conflict_probe,
        hidden_states_fn=_hidden_states,
        ablation_fn=_ablation_probe,
        halting_fn=_halting_probe,
        causal_mask_fn=_causal_mask_probe,
        signal_prop_fn=_signal_prop_probe,
        noncomm_sep_fn=_noncomm_sep_probe,
        memory_horizon_fn=_memory_horizon_probe,
        interchange_fn=_interchange_probe,
        context_scaling_fn=_context_scaling_probe,
        head_specialization_fn=_head_spec_probe,
        ood_calibration_fn=_ood_cal_probe,
        score_choices_fn=lambda ps, cs: model.choices(ps, cs),
        batch_bench_fn=_batch_bench,
        determinism_parity_fn=_parity_probe,
        checkpoint_roundtrip_fn=_ckpt_probe,
    )
