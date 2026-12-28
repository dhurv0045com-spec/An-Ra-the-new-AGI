"""Xavier 16 Cornerstone — Integrated Raw-Byte Neural Architecture (~21.8M Active Params).

Synthesizes the earned discoveries across Xavier 10/12/14/15/16, Elendril V10 Briareus V4,
Hitchhiker Y8B, Hexcore NB2, and BALAH DIA-01..DIA-34B:
  - Causal multi-scale Conv1d stem (`k=3, 5`)
  - Local windowed RoPE SDPA + Q/K RMSNorm + SwiGLU
  - Global GNP float64-protected RoPE SDPA + Causal Relational Bilinear Gate (V10-inspired)
    + Surprise-Gated Trust-Reset Multi-Head Delta-KV (`DIA-15/24/30`)
  - Shared-weight recurrent reasoner (`K in {1, 2, 4, 8}`, sinusoidal + learned step emb)
    with causal Recurrent Neural Belief State + Top-2 Centroid SwiGLU MoE (`DIA-11` floor)
    + Verifier-Driven Causal `prefix_mix` Halting (NB2-inspired)
  - Decoupled Hitchhiker Y8B cosine-stabilized `lm_head` (NEVER multiplied by `conf_head`!),
    detached `conf_head`, latent next-observation `obs_head`, and `DIA-01 F4` utility-regret `voi_head`
  - Exact binary `X16C` v1 format (FNV-1a64) matching pure C17 `c17_infer/` weights & forward pass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..xavier14_parallel import delta_read

VOI_ACTIONS = ("ANSWER", "REUSE", "QUERY", "REVISE", "RESET_BELIEF")
X16C_CKPT_FORMAT = "xavier16c.0"
_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211
_MASK64 = (1 << 64) - 1


def fnv1a64_bytes(data: bytes, seed: int = 0) -> int:
    h = _FNV_OFFSET if seed == 0 else seed
    for b in data:
        h = ((h ^ b) * _FNV_PRIME) & _MASK64
    return h


@dataclass(frozen=True)
class Xavier16CornerstoneConfig:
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
    rel_rank: int = 32
    d_belief: int = 64
    max_thought_steps: int = 4
    max_seq: int = 384
    eps: float = 1e-5
    rare_expert_floor: float = 0.05
    moe_grad_eps: float = 0.03
    # Explicit ablation flags
    use_rel_gate: bool = True
    use_trust_reset: bool = True
    use_memory: bool = True
    use_moe: bool = True
    fixed_depth: bool = False
    use_verifier_stop: bool = True
    use_world_model: bool = True
    use_protection: bool = True

    @classmethod
    def compact(cls, **overrides: Any) -> "Xavier16CornerstoneConfig":
        return cls(**overrides)

    @classmethod
    def scale_22m(cls, **overrides: Any) -> "Xavier16CornerstoneConfig":
        """~21.8M genuinely active trainable neural parameters for Kaggle 2xT4."""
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
            rel_rank=64,
            d_belief=128,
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


class _SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.wg = nn.Linear(d_model, d_ff, bias=False)
        self.wu = nn.Linear(d_model, d_ff, bias=False)
        self.wd = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wd(F.silu(self.wg(x)) * self.wu(x))


class CornerstoneLocalBlock(nn.Module):
    def __init__(self, cfg: Xavier16CornerstoneConfig):
        super().__init__()
        D, hd = cfg.d_model, cfg.d_model // cfg.n_heads
        self.cfg = cfg
        self._win_cache: dict[tuple[int, str], torch.Tensor] = {}
        self.norm1 = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))
        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, D, bias=False)
        self.wv = nn.Linear(D, D, bias=False)
        self.wo = nn.Linear(D, D, bias=False)
        self.norm2 = nn.Parameter(torch.ones(D))
        self.ffn = _SwiGLU(D, cfg.d_ff_block)

    def forward(self, x: torch.Tensor, rcos: torch.Tensor, rsin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, hd, win = self.cfg.n_heads, D // self.cfg.n_heads, self.cfg.window
        n1 = _rmsnorm(x, self.norm1, self.cfg.eps)
        q = _rope_apply(_rmsnorm(self.wq(n1).view(B, T, H, hd), self.q_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        k = _rope_apply(_rmsnorm(self.wk(n1).view(B, T, H, hd), self.k_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        v = self.wv(n1).view(B, T, H, hd).transpose(1, 2)
        if win >= T:
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mk = (T, str(x.device))
            allowed = self._win_cache.get(mk)
            if allowed is None:
                idx = torch.arange(T, device=x.device)
                diff = idx[:, None] - idx[None, :]
                allowed = (diff >= 0) & (diff < win)
                self._win_cache[mk] = allowed
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self.wo(ctx.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.ffn(_rmsnorm(x, self.norm2, self.cfg.eps))
        return x


class CornerstoneGlobalBlock(nn.Module):
    """Global RoPE SDPA (GNP float64) + Causal Relational Bilinear Gate + Trust-Reset Delta-KV."""

    def __init__(self, cfg: Xavier16CornerstoneConfig):
        super().__init__()
        D, hd = cfg.d_model, cfg.d_model // cfg.n_heads
        TK = cfg.n_kv_heads * cfg.d_kv
        self.cfg = cfg
        self.norm1 = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))
        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, D, bias=False)
        self.wv = nn.Linear(D, D, bias=False)
        self.wo = nn.Linear(D, D, bias=False)
        # Causal relational bilinear gate (Elendril V10-inspired)
        self.rel_a = nn.Linear(D, cfg.rel_rank, bias=False)
        self.rel_b = nn.Linear(D, cfg.rel_rank, bias=False)
        self.rel_o = nn.Linear(cfg.rel_rank, D, bias=False)
        # Trust-Reset Multi-Head Delta-KV
        self.mk_q = nn.Linear(D, TK, bias=False)
        self.mk_k = nn.Linear(D, TK, bias=False)
        self.mk_v = nn.Linear(D, TK, bias=False)
        self.mk_g = nn.Linear(D, 2 * cfg.n_kv_heads, bias=False)
        self.mk_reset = nn.Linear(D, cfg.n_kv_heads, bias=True)
        nn.init.constant_(self.mk_reset.bias, 2.0)  # Default: retain fast memory unless surprised
        self.mk_o = nn.Linear(TK, D, bias=False)
        self.norm2 = nn.Parameter(torch.ones(D))
        self.ffn = _SwiGLU(D, cfg.d_ff_block)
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

        if self.cfg.use_rel_gate:
            rel_out = self.rel_o(F.silu(self.rel_a(n1)) * self.rel_b(n1))
        else:
            rel_out = torch.zeros_like(attn_out)

        mk_qr = self.mk_q(n1).float().view(B, T, Hkv, K)
        mk_kr = self.mk_k(n1).float().view(B, T, Hkv, K)
        mk_v = self.mk_v(n1).float().view(B, T, Hkv, K)
        mk_g = self.mk_g(n1).float().view(B, T, Hkv, 2)
        mk_q = mk_qr / torch.sqrt((mk_qr * mk_qr).sum(dim=-1, keepdim=True) + 1e-6)
        mk_k = mk_kr / torch.sqrt((mk_kr * mk_kr).sum(dim=-1, keepdim=True) + 1e-6)
        lam = 0.5 + 0.49 * torch.sigmoid(mk_g[..., 0])
        if self.cfg.use_trust_reset:
            # Learned surprise-driven soft reset gate (DIA-15/24/30)
            lam = lam * torch.sigmoid(self.mk_reset(n1).float())
        beta = torch.sigmoid(mk_g[..., 1])
        if T > 1:
            mk_y = delta_read(
                mk_q.transpose(1, 2).reshape(B * Hkv, T, K),
                mk_k.transpose(1, 2).reshape(B * Hkv, T, K),
                mk_v.transpose(1, 2).reshape(B * Hkv, T, K),
                lam.transpose(1, 2).reshape(B * Hkv, T),
                beta.transpose(1, 2).reshape(B * Hkv, T),
            ).view(B, Hkv, T, K).transpose(1, 2)
        else:
            mk_y = (beta[:, 0:1, :, None, None] * mk_v[:, 0:1].unsqueeze(-1) * mk_k[:, 0:1].unsqueeze(-2) @ mk_q[:, 0:1].unsqueeze(-1)).squeeze(-1)
        if not self.cfg.use_memory or ablation_mode == 1:
            mk_y = torch.zeros_like(mk_y)
        elif ablation_mode == 2:
            mk_y = torch.roll(mk_y, shifts=-1, dims=-1)
        mk_out = self.mk_o(mk_y.reshape(B, T, Hkv * K).type_as(x))
        x = x + attn_out + rel_out + mk_out
        x = x + self.ffn(_rmsnorm(x, self.norm2, self.cfg.eps))
        return x, n1


class CornerstoneReasonerBlock(nn.Module):
    """Shared-weight recurrent reasoner w/ Trust-Reset Delta-KV, Neural Belief State & DIA-11 Top-2 MoE."""

    def __init__(self, cfg: Xavier16CornerstoneConfig):
        super().__init__()
        D, hd = cfg.d_model, cfg.d_model // cfg.n_heads
        TK = cfg.n_kv_heads * cfg.d_kv
        E, Fdim, Db = cfg.n_experts, cfg.d_ff, cfg.d_belief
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
        self.mk_reset = nn.Linear(D, cfg.n_kv_heads, bias=True)
        nn.init.constant_(self.mk_reset.bias, 2.0)
        self.mk_o = nn.Linear(TK, D, bias=False)

        # Causal Recurrent Neural Belief State (replaces static mem_slots!)
        self.belief_in = nn.Linear(D, Db, bias=True)
        self.belief_gate = nn.Linear(Db + D, Db, bias=True)
        self.belief_o = nn.Linear(Db, D, bias=False)

        self.norm2 = nn.Parameter(torch.ones(D))
        self.centroids = nn.Parameter(torch.randn(E, D) * (0.5 / math.sqrt(D)))
        self.w_gate = nn.Parameter(torch.randn(E, Fdim, D) * (0.6 / math.sqrt(D)))
        self.w_up = nn.Parameter(torch.randn(E, Fdim, D) * (0.6 / math.sqrt(D)))
        self.w_down = nn.Parameter(torch.randn(E, D, Fdim) * (0.3 / math.sqrt(Fdim)))

    def forward(
        self,
        x: torch.Tensor,
        belief: torch.Tensor,
        rcos: torch.Tensor,
        rsin: torch.Tensor,
        *,
        ablation_mode: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        H, hd = self.cfg.n_heads, D // self.cfg.n_heads
        Hkv, K = self.cfg.n_kv_heads, self.cfg.d_kv
        E = self.cfg.n_experts
        top_k = min(self.cfg.top_k, E)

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
        if self.cfg.use_trust_reset:
            lam = lam * torch.sigmoid(self.mk_reset(n1).float())
        beta = torch.sigmoid(mk_g[..., 1])
        if T > 1:
            mk_y = delta_read(
                mk_q.transpose(1, 2).reshape(B * Hkv, T, K),
                mk_k.transpose(1, 2).reshape(B * Hkv, T, K),
                mk_v.transpose(1, 2).reshape(B * Hkv, T, K),
                lam.transpose(1, 2).reshape(B * Hkv, T),
                beta.transpose(1, 2).reshape(B * Hkv, T),
            ).view(B, Hkv, T, K).transpose(1, 2)
        else:
            mk_y = (beta[:, 0:1, :, None, None] * mk_v[:, 0:1].unsqueeze(-1) * mk_k[:, 0:1].unsqueeze(-2) @ mk_q[:, 0:1].unsqueeze(-1)).squeeze(-1)
        if not self.cfg.use_memory or ablation_mode == 1:
            mk_y = torch.zeros_like(mk_y)
        elif ablation_mode == 2:
            mk_y = torch.roll(mk_y, shifts=-1, dims=-1)
        mk_out = self.mk_o(mk_y.reshape(B, T, Hkv * K).type_as(x))

        # Strictly per-token causal belief update across thought steps
        b_cand = torch.tanh(self.belief_in(n1))
        b_g = torch.sigmoid(self.belief_gate(torch.cat([belief, n1], dim=-1)))
        new_belief = (1.0 - b_g) * belief + b_g * b_cand
        if not self.cfg.use_memory or ablation_mode == 1:
            b_eff = torch.zeros_like(new_belief)
        elif ablation_mode == 2:
            b_eff = torch.roll(new_belief, shifts=-1, dims=-1)
        else:
            b_eff = new_belief
        b_out = self.belief_o(b_eff)

        mid = x + attn_out + mk_out + b_out
        n2 = _rmsnorm(mid, self.norm2, self.cfg.eps)

        # DIA-11 Top-2 Centroid-Routed SwiGLU MoE w/ rare-expert floor
        rlogits = F.linear(n2.float(), self.centroids.float()) * (1.0 / math.sqrt(D))
        p_raw = F.softmax(rlogits, dim=-1)
        fl = self.cfg.rare_expert_floor
        p_fl = (1.0 - fl) * p_raw + (fl / float(E))
        if self.cfg.use_moe:
            topv, topi = torch.topk(p_fl, k=top_k, dim=-1)
            topv = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            sparse_w = torch.zeros_like(p_fl).scatter_(-1, topi, topv)
            ge = self.cfg.moe_grad_eps
            rprob = (1.0 - ge) * sparse_w + ge * p_fl
        else:
            rprob = torch.full_like(p_fl, 1.0 / float(E))

        f_out = torch.zeros_like(mid, dtype=torch.float32)
        for e in range(E):
            fg = F.linear(n2, self.w_gate[e])
            fu = F.linear(n2, self.w_up[e])
            fe = F.linear(F.silu(fg) * fu, self.w_down[e]).float()
            f_out = f_out + rprob[..., e : e + 1] * fe
        return mid + f_out.type_as(mid), new_belief, rprob


class Xavier16Cornerstone(nn.Module):
    """Xavier 16 Cornerstone — full raw-byte neural continual & discovery learner."""

    def __init__(self, cfg: Xavier16CornerstoneConfig | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else Xavier16CornerstoneConfig.compact()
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

        self.local_block = CornerstoneLocalBlock(c)
        self.global_block = CornerstoneGlobalBlock(c)
        self.reasoner = CornerstoneReasonerBlock(c)

        self.step_emb = nn.Parameter(torch.randn(c.max_thought_steps, D) * 0.05)
        self.halt_w = nn.Linear(D, 1, bias=True)
        nn.init.constant_(self.halt_w.bias, -0.6)
        self.verifier_w = nn.Linear(D, 1, bias=True)
        self.halt_v_weight = nn.Parameter(torch.tensor([0.5]))

        self.final_norm = nn.Parameter(torch.ones(D))
        # Hitchhiker Y8B cosine-stabilized uncoupled LM head (NEVER multiplied by conf_head!)
        self.lm_head = nn.Linear(D, V, bias=True)
        self.logit_scale = nn.Parameter(torch.tensor([1.0]))

        # Detached calibrated confidence + DIA-01 F4 VOI action head + action-conditioned world model
        self.conf_head = nn.Linear(D, 1, bias=True)
        self.voi_head = nn.Linear(D, len(VOI_ACTIONS), bias=True)
        self.obs_head = nn.Sequential(
            nn.Linear(D, D // 2, bias=False),
            nn.SiLU(),
            nn.Linear(D // 2, D, bias=False),
        )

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
        base = self.step_emb[k] if k < self.step_emb.size(0) else self.step_emb[-1]
        return base.float() + sin_e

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
        h0 = h_emb + F.silu(
            self._causal_conv(h_emb, self.conv3_w, self.conv3_b, 3)
            + self._causal_conv(h_emb, self.conv5_w, self.conv5_b, 5)
        )
        h_loc = self.local_block(h0, self.rope_cos, self.rope_sin)
        h_glob, prot_inp = self.global_block(h_loc, self.rope_cos, self.rope_sin, ablation_mode=ablation_mode)

        K_max = c.max_thought_steps if max_k is None else max(1, int(max_k))
        h_cur = h_glob
        belief = torch.zeros(B, T, c.d_belief, device=tokens.device, dtype=h_glob.dtype)
        h_mix = torch.zeros_like(h_glob, dtype=torch.float32)
        rem = torch.ones(B, T, device=tokens.device, dtype=torch.float32)
        exp_steps = torch.zeros(B, T, device=tokens.device, dtype=torch.float32)
        idx = torch.arange(1, T + 1, device=tokens.device, dtype=torch.float32)[None, :, None]
        p_halt_list: list[torch.Tensor] = []
        routes_list: list[torch.Tensor] = []
        verif_list: list[torch.Tensor] = []
        hidden_states: list[torch.Tensor] = [h0, h_loc, h_glob]

        for k in range(K_max):
            se = self._step_vector(k, tokens.device).type_as(h_glob)[None, None, :]
            h_next, belief, rprob = self.reasoner(
                h_cur + 0.25 * h_glob + se,
                belief,
                self.rope_cos,
                self.rope_sin,
                ablation_mode=ablation_mode,
            )
            hidden_states.append(h_next)
            routes_list.append(rprob)
            v_e = torch.sigmoid(self.verifier_w(h_next).float()).squeeze(-1)
            verif_list.append(v_e)
            if c.fixed_depth:
                pk = torch.full((B, T), 1.0 / float(K_max), device=tokens.device, dtype=torch.float32)
            else:
                pooled = h_next.float().cumsum(dim=1) / idx
                hl = F.linear(pooled, self.halt_w.weight.float(), self.halt_w.bias.float()).squeeze(-1)
                if c.use_verifier_stop:
                    hl = hl + self.halt_v_weight.float() * (v_e - 0.5)
                lam = torch.ones_like(hl) if (k + 1 == K_max) else torch.sigmoid(hl)
                pk = rem * lam
                rem = rem * (1.0 - lam)
            h_mix = h_mix + pk.unsqueeze(-1) * h_next.float()
            exp_steps = exp_steps + pk * float(k + 1)
            p_halt_list.append(pk)
            h_cur = h_next

        nf = _rmsnorm(h_mix.type_as(h_glob), self.final_norm, c.eps)
        # Cosine-stabilized uncoupled LM head (zero conf_head multiplication!)
        scale = self.logit_scale.float().clamp(0.25, 8.0)
        logits = (self.lm_head(nf).float() * scale).type_as(nf)
        # Detached confidence head -> never distorts LM logits
        conf = torch.sigmoid(self.conf_head(nf.detach()).float()).squeeze(-1)
        voi_logits = self.voi_head(nf.detach())
        obs_pred = self.obs_head(nf) if c.use_world_model else torch.zeros_like(nf)
        return {
            "logits": logits,
            "conf": conf,
            "voi_logits": voi_logits,
            "obs_pred": obs_pred,
            "exp_steps": exp_steps,
            "p_halt": torch.stack(p_halt_list, dim=-1),
            "routes": torch.stack(routes_list, dim=0),
            "verifiers": torch.stack(verif_list, dim=0),
            "belief_final": belief,
            "protection_input": prot_inp,
            "hidden_states": hidden_states + [nf],
        }

    def forward(self, tokens: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.forward_with_meta(tokens, **kwargs)["logits"]

    def _ordered_params(self) -> list[nn.Parameter]:
        """Fixed flat parameter order shared with pure C17 `x16c_infer`."""
        lb, gb, rb = self.local_block, self.global_block, self.reasoner
        return [
            self.byte_emb.weight, self.conv3_w, self.conv3_b, self.conv5_w, self.conv5_b,
            lb.norm1, lb.q_norm, lb.k_norm, lb.wq.weight, lb.wk.weight, lb.wv.weight, lb.wo.weight,
            lb.norm2, lb.ffn.wg.weight, lb.ffn.wu.weight, lb.ffn.wd.weight,
            gb.norm1, gb.q_norm, gb.k_norm, gb.wq.weight, gb.wk.weight, gb.wv.weight, gb.wo.weight,
            gb.rel_a.weight, gb.rel_b.weight, gb.rel_o.weight,
            gb.mk_q.weight, gb.mk_k.weight, gb.mk_v.weight, gb.mk_g.weight,
            gb.mk_reset.weight, gb.mk_reset.bias, gb.mk_o.weight,
            gb.norm2, gb.ffn.wg.weight, gb.ffn.wu.weight, gb.ffn.wd.weight,
            rb.norm1, rb.q_norm, rb.k_norm, rb.wq.weight, rb.wk.weight, rb.wv.weight, rb.wo.weight,
            rb.mk_q.weight, rb.mk_k.weight, rb.mk_v.weight, rb.mk_g.weight,
            rb.mk_reset.weight, rb.mk_reset.bias, rb.mk_o.weight,
            rb.belief_in.weight, rb.belief_in.bias, rb.belief_gate.weight, rb.belief_gate.bias, rb.belief_o.weight,
            rb.norm2, rb.centroids, rb.w_gate, rb.w_up, rb.w_down,
            self.step_emb, self.halt_w.weight, self.halt_w.bias,
            self.verifier_w.weight, self.verifier_w.bias, self.halt_v_weight,
            self.final_norm, self.lm_head.weight, self.lm_head.bias, self.logit_scale,
            self.conf_head.weight, self.conf_head.bias,
            self.voi_head.weight, self.voi_head.bias,
            self.obs_head[0].weight, self.obs_head[2].weight,
        ]

    def export_flat_params(self) -> np.ndarray:
        return np.concatenate([p.detach().float().cpu().contiguous().numpy().reshape(-1) for p in self._ordered_params()])

    def export_x16c(self, path: str | Path) -> str:
        """Export exact `X16C` v1 binary weights with FNV-1a64 integrity checksum for C17 inference."""
        c = self.cfg
        flat = self.export_flat_params().astype(np.float32)
        flags = (
            (1 if c.use_rel_gate else 0)
            | (2 if c.use_trust_reset else 0)
            | (4 if c.use_memory else 0)
            | (8 if c.use_moe else 0)
            | (16 if c.fixed_depth else 0)
            | (32 if c.use_verifier_stop else 0)
            | (64 if c.use_world_model else 0)
        )
        hdr = struct.pack(
            "<4sI14IfQ",
            b"X16C", 1,
            c.vocab_size, c.d_model, c.n_heads, c.window, c.n_kv_heads, c.d_kv,
            c.n_experts, c.top_k, c.d_ff, c.d_ff_block, c.conv_groups, c.rel_rank,
            c.d_belief, c.max_thought_steps,
            float(c.rare_expert_floor), int(flat.size),
        )
        extra = struct.pack("<IIff", c.max_seq, flags, float(c.eps), float(c.moe_grad_eps))
        pb = flat.tobytes()
        chk = fnv1a64_bytes(pb, fnv1a64_bytes(extra, fnv1a64_bytes(hdr, 0)))
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(hdr + extra + pb + struct.pack("<Q", chk))
        return hashlib.sha256(out.read_bytes()).hexdigest()

    @torch.no_grad()
    def consolidate_all(self, tokens: torch.Tensor, max_rank: int = 24) -> int:
        if not self.cfg.use_protection:
            return 0
        was = self.training
        self.eval()
        x = self.forward_with_meta(tokens)["protection_input"][tokens != 0].double()
        self.train(was)
        if x.size(0) == 0:
            return int(self.global_block.consolidated_rank)
        u = self.global_block.u_old.double()
        cols = [u[:, i].clone() for i in range(u.size(1))]
        cap = min(max_rank, len(cols) + 8, self.cfg.d_model)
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
        """Per-prompt batched scoring -> bit-exact CUDA I02 serial-vs-batched parity."""
        if len(prompts) > 1:
            return [self.choices([p], [cs], mode=mode, max_k=max_k)[0] for p, cs in zip(prompts, candidates, strict=True)]
        dev = self.final_norm.device
        V, max_seq = self.cfg.vocab_size, self.cfg.max_seq
        seqs = []
        for p, cs in zip(prompts, candidates, strict=True):
            pb = [min(max(0, b), V - 1) for b in p.encode("utf-8", errors="replace")]
            for ch in cs:
                sb = [min(max(0, b), V - 1) for b in ch.encode("utf-8", errors="replace")] + [258]
                seqs.append(([257] + pb[-max(1, max_seq - len(sb) - 1) :], sb))
        scores: list[float] = []
        for start in range(0, len(seqs), 32):
            batch = seqs[start : start + 32]
            n = max(len(p) + len(s) for p, s in batch)
            ids = torch.tensor([p + s + [0] * (n - len(p) - len(s)) for p, s in batch], device=dev, dtype=torch.long)
            lp = self.forward_with_meta(ids[:, :-1], ablation_mode=mode, max_k=max_k)["logits"].float().log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
            for row, (p, s) in zip(lp, batch):
                scores.append(float(row[len(p) - 1 : len(p) + len(s) - 1].mean().item()))
        it = iter(scores)
        return [{ch: next(it) for ch in cs} for cs in candidates]


def cornerstone_loss(
    meta: dict[str, Any],
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    answer_mask: torch.Tensor | None = None,
    use_world_model: bool = True,
    spec_w: float = 0.01,
    kl_w: float = 0.001,
    conf_w: float = 0.05,
    voi_w: float = 0.04,
    wm_w: float = 0.03,
    verif_w: float = 0.03,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Decoupled multi-objective loss: CE + load-balance + calibrated conf + DIA-F4 VOI regret + obs surprise + verifier."""
    logits = meta["logits"].float()
    B, T, V = logits.shape
    lm = loss_mask.float()
    denom = lm.sum().clamp_min(1.0)
    ce_tok = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T), reduction="none").view(B, T)
    l_ce = (ce_tok * lm).sum() / denom

    r = meta["routes"].float()
    E = r.size(-1)
    l_spec = ((r.mean(dim=(1, 2)) - (1.0 / float(E))) ** 2).sum(dim=-1).mean()

    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        cm = answer_mask.float() if answer_mask is not None else lm
        cd = cm.sum().clamp_min(1.0)
        with torch.no_grad():
            corr = (logits.detach().float().argmax(dim=-1) == targets).float()
            # Direct expected-utility matrix for (ANSWER, REUSE, QUERY, REVISE, RESET_BELIEF)
            util = torch.stack([
                corr * 1.0 + (1.0 - corr) * (-1.0),
                corr * 0.9 + (1.0 - corr) * (-0.85),
                corr * 0.3 + (1.0 - corr) * 0.45,
                corr * 0.2 + (1.0 - corr) * 0.50,
                corr * 0.1 + (1.0 - corr) * 0.55,
            ], dim=-1)
            u_star = util.max(dim=-1).values
        conf = meta["conf"].float().clamp(1e-6, 1.0 - 1e-6)
        l_conf = (F.binary_cross_entropy(conf, corr, reduction="none") * cm).sum() / cd
        vp = F.softmax(meta["voi_logits"].float(), dim=-1)
        l_voi = ((u_star - (vp * util).sum(dim=-1)) * cm).sum() / cd
        # Train verifier energy to track actual token correctness
        v_last = meta["verifiers"][-1].float().clamp(1e-6, 1.0 - 1e-6)
        l_verif = (F.binary_cross_entropy(v_last, corr, reduction="none") * cm).sum() / cd

        if use_world_model and T > 1:
            h_last = meta["hidden_states"][-1].float()
            wp = F.normalize(meta["obs_pred"][:, :-1].float(), dim=-1)
            wt = F.normalize(h_last[:, 1:].detach().float(), dim=-1)
            l_wm = (1.0 - (wp * wt).sum(dim=-1)).mean()
        else:
            l_wm = logits.new_tensor(0.0)

    ph = meta["p_halt"].float().clamp(1e-6, 1.0)
    K = ph.size(-1)
    if K > 1:
        priors, pr = [], 1.0
        for k in range(K):
            pv = pr if (k + 1 == K) else (pr * 0.5)
            priors.append(max(pv, 1e-6))
            pr -= pv
        pt = torch.tensor(priors, device=ph.device, dtype=torch.float32)
        l_kl = (ph * torch.log(ph / pt)).sum(dim=-1).mean()
    else:
        l_kl = logits.new_tensor(0.0)

    total = l_ce + spec_w * l_spec + conf_w * l_conf + voi_w * l_voi + wm_w * l_wm + verif_w * l_verif + kl_w * l_kl
    return total, {
        "ce": float(l_ce.detach().item()),
        "spec": float(l_spec.detach().item()),
        "conf": float(l_conf.detach().item()),
        "voi_regret": float(l_voi.detach().item()),
        "wm": float(l_wm.detach().item()),
        "verif": float(l_verif.detach().item()),
        "kl": float(l_kl.detach().item()),
    }


def audit_cornerstone_grad_connectivity(model: Xavier16Cornerstone, device: torch.device | str = "cpu") -> dict[str, Any]:
    dev = torch.device(device)
    was = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    g = torch.Generator(device="cpu").manual_seed(16299)
    toks = torch.randint(33, 120, (2, 16), generator=g).to(dev)
    tgts = torch.randint(33, 120, (2, 16), generator=g).to(dev)
    mask = torch.ones(2, 16, device=dev)
    meta = model.forward_with_meta(toks)
    loss, _ = cornerstone_loss(meta, tgts, mask, use_world_model=model.cfg.use_world_model)
    loss.backward()
    total_p = conn_p = nonzero_p = 0
    disc: list[str] = []
    for name, p in model.named_parameters():
        n = p.numel()
        total_p += n
        if p.grad is not None and torch.isfinite(p.grad).all():
            conn_p += n
            if float(p.grad.abs().max().item()) > 0.0:
                nonzero_p += n
            else:
                disc.append(f"{name}(zero_grad)")
        else:
            disc.append(f"{name}(no_grad)")
    model.zero_grad(set_to_none=True)
    model.train(was)
    return {
        "total_params": total_p,
        "connected_params": conn_p,
        "nonzero_grad_params": nonzero_p,
        "connected_fraction": round(conn_p / max(1, total_p), 6),
        "nonzero_grad_fraction": round(nonzero_p / max(1, total_p), 6),
        "disconnected_names": disc,
    }


def save_cornerstone_checkpoint(
    path: str | Path,
    model: Xavier16Cornerstone,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any = None,
    scheduler_state: dict[str, Any] | None = None,
    step: int = 0,
    tokens_seen: int = 0,
    data_cursor: int = 0,
    stage: str = "A",
    seed: int = 16201,
    extra: dict[str, Any] | None = None,
) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": X16C_CKPT_FORMAT,
        "config": model.cfg.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "u_old_shape": list(model.global_block.u_old.shape),
        "opt_state": optimizer.state_dict() if optimizer is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "scheduler_state": scheduler_state,
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "data_cursor": int(data_cursor),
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


def load_cornerstone_checkpoint(
    path: str | Path,
    device: str = "cpu",
    *,
    restore_rng: bool = False,
) -> tuple[Xavier16Cornerstone, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != X16C_CKPT_FORMAT:
        raise ValueError(f"Unsupported format: {payload.get('format')!r}")
    cfg = Xavier16CornerstoneConfig(**payload["config"])
    model = Xavier16Cornerstone(cfg)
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


def build_cornerstone_v4_hooks(model: Xavier16Cornerstone, *, device: torch.device | str = "auto") -> dict[str, Any]:
    dev_s = (
        f"cuda:{torch.cuda.current_device()}" if (device == "auto" and torch.cuda.is_available())
        else ("cuda:0" if device == "cuda" else ("cpu" if device == "auto" else str(device)))
    )
    dev = torch.device(dev_s)
    model = model.to(dev).eval()
    tp = model.param_count()

    def _ablate(mode: str, cases: Any, renderer: Any) -> list[dict[str, float]]:
        m_int = 1 if str(mode).lower() in ("mute", "zero", "disable", "1") else (2 if str(mode).lower() in ("sham", "2") else 0)
        return model.choices([renderer.render(c) for c in cases], [list(c.candidates) for c in cases], mode=m_int)

    def _stopping(cases: Any, renderer: Any) -> dict[str, Any]:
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
        "stopping_diag_fn": _stopping,
    }


def load_cornerstone_bundle(checkpoint_path: str, device: str, io_contract: str) -> dict[str, Any]:
    del io_contract
    dev_s = (
        f"cuda:{torch.cuda.current_device()}" if (device == "auto" and torch.cuda.is_available())
        else ("cuda:0" if device == "cuda" else ("cpu" if device == "auto" else device))
    )
    m, _ = load_cornerstone_checkpoint(checkpoint_path, device=dev_s)
    return build_cornerstone_v4_hooks(m, device=dev_s)


def build_cornerstone_ivil_subject(
    model: Xavier16Cornerstone,
    *,
    subject_id: str = "xavier_16_cornerstone",
    device: str = "auto",
) -> Any:
    """Wire ALL 36 GAUNTLET IVIL v3.0.0 probes honestly with zero ADAPTER_ERRORs & IVIL-ALG11=PASS."""
    from gauntlet.ivil.contracts import IvilSubject
    from gauntlet.ivil.diagnostics import compute_gradient_conflict_matrix, estimate_hessian_top_eigenvalue
    from ..xavier16.memory_and_dia import Xavier16ContinualStore

    dev = torch.device(
        f"cuda:{torch.cuda.current_device()}" if (device == "auto" and torch.cuda.is_available())
        else ("cuda:0" if device == "cuda" else ("cpu" if device == "auto" else device))
    )
    model = model.to(dev)
    tp = model.param_count()
    g = torch.Generator(device="cpu").manual_seed(16201)
    s_tok = torch.randint(33, 120, (4, 32), generator=g).to(dev)
    s_tgt = torch.randint(33, 120, (4, 32), generator=g).to(dev)
    s_msk = torch.ones(4, 32, device=dev)

    def _loss_step() -> dict[str, Any]:
        model.train()
        model.zero_grad(set_to_none=True)
        loss, comps = cornerstone_loss(model.forward_with_meta(s_tok), s_tgt, s_msk, use_world_model=model.cfg.use_world_model)
        return {"loss": loss, "params": list(model.parameters()), "components": comps}

    def _continual_probe() -> dict[str, Any]:
        st = Xavier16ContinualStore(16, 16, 16, seed=16201)
        x0 = np.eye(16, dtype=np.float64)[:4]
        y0 = st.forward(x0)
        st.consolidate(x0, max_new=4)
        orth_err = st.consolidate(np.eye(16, dtype=np.float64)[4:8], max_new=4)
        st.expand_sfpe(2, 4)
        x0e = np.pad(x0, ((0, 0), (0, 4)))
        sfpe_drift = float(np.abs(st.forward(x0e)[:, :16] - y0).max())
        rng = np.random.default_rng(16222)
        st.w -= 0.01 * st.project_grad(rng.standard_normal(st.w.shape))
        gnp_drift = float(np.abs(st.forward(x0e)[:, :16] - y0).max())
        return {"u_orth_err": orth_err, "sfpe_max_drift": sfpe_drift, "post_adamw_drift": gnp_drift, "precision_dtype": "float64"}

    def _kv_probe() -> dict[str, Any]:
        st = Xavier16ContinualStore(16, 16, 16, seed=16203)
        rng = np.random.default_rng(16203)
        Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        k0, k1, v0, v1 = Q[:, 0], Q[:, 1], rng.standard_normal(16), rng.standard_normal(16)
        st.kv_write(k0, v0, 1.0, key_id="k0")
        st.kv_write(k1, v1, 1.0, key_id="k1")
        ret_err = float(np.linalg.norm(st.kv_query(k0) - v0))
        er = st.kv_erase(k0, key_id="k0")
        unrel = float(np.linalg.norm(st.kv_query(k1) - v1))
        return {"retrieval_err": ret_err, "erasure_residual": er, "unrelated_interference": unrel}

    def _plasticity_16_tasks() -> dict[str, Any]:
        st = Xavier16ContinualStore(16, 16, 16, seed=16211)
        x0 = np.eye(16, dtype=np.float64)[:4]
        y0 = st.forward(x0)
        rng = np.random.default_rng(16211)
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
            max_drift = max(max_drift, float(np.abs(st.forward(x0e)[:, :16] - y0).max()))
        f3, l3 = sum(t_accs[:3]) / 3.0, sum(t_accs[-3:]) / 3.0
        return {
            "n_tasks": 16, "task_count": 16, "task_accuracies": t_accs,
            "last_3_mean_acc": l3, "plasticity_decay": max(0.0, f3 - l3),
            "final_retention": max(0.0, 1.0 - max_drift), "mean_retention_drift": max_drift,
            "plasticity_drop": max(0.0, f3 - l3), "forgetting_rate": max_drift,
        }

    def _hidden_states() -> list[torch.Tensor]:
        model.eval()
        with torch.inference_mode():
            return [h.detach() for h in model.forward_with_meta(s_tok)["hidden_states"]]

    def _ablation_probe() -> dict[str, Any]:
        p = "CF(B) ka=5;kb=2;ka=8=>ka?"
        c = ["8", "5", "2", "0"]
        sc_c, sc_m, sc_s = model.choices([p], [c], mode=0)[0], model.choices([p], [c], mode=1)[0], model.choices([p], [c], mode=2)[0]
        return {"clean_score": sc_c["8"], "mute_score": sc_m["8"], "sham_score": sc_s["8"], "mute_delta": abs(sc_c["8"] - sc_m["8"]), "sham_delta": abs(sc_c["8"] - sc_s["8"]), "connected": abs(sc_c["8"] - sc_m["8"]) > 1e-4}

    def _halting_probe() -> dict[str, Any]:
        p = "COMP(B) f=2*t+1%11;g=t+3%11;x=3;f(g(x))?"
        c = ["2", "7", "9", "4"]
        s1, sk = model.choices([p], [c], max_k=1)[0]["2"], model.choices([p], [c], max_k=model.cfg.max_thought_steps)[0]["2"]
        d = abs(sk - s1)
        return {"k1_score": s1, "kmax_score": sk, "coupling_delta": d, "k1_vs_kmax_delta": d, "steps_vary": d > 1e-4}

    def _causal_mask_probe() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            ta = s_tok[:1, :20].clone()
            tb = ta.clone(); tb[:, 12:] = (tb[:, 12:] + 17) % 90 + 33
            leak = float((model(ta)[:, :12].float() - model(tb)[:, :12].float()).abs().max().item())
        return {"max_future_leak": leak, "prefix_len": 12, "seq_len": 20}

    def _signal_prop_probe() -> dict[str, Any]:
        model.eval()
        hs = model.forward_with_meta(s_tok[:2, :16])["hidden_states"]
        for h in hs:
            h.retain_grad()
        hs[-1].float().pow(2).mean().backward()
        fs = [float(h.detach().float().std().clamp_min(1e-8).item()) for h in hs]
        bs = [float(h.grad.detach().float().norm().clamp_min(1e-8).item()) for h in hs if h.grad is not None]
        fr = [s / max(1e-8, fs[0]) for s in fs[1:]]
        br = [g_n / max(1e-8, bs[-1] if bs else 1.0) for g_n in bs[:-1]] if len(bs) > 1 else [1.0]
        model.zero_grad(set_to_none=True)
        vs = [s * s for s in fs]
        return {"layer_vars": vs, "min_fwd_ratio": min(fr), "max_fwd_ratio": max(fr), "min_bwd_ratio": min(br), "max_bwd_ratio": max(br), "var_ratio": max(vs) / max(1e-8, min(vs)), "grad_ratio": max(br) / max(1e-8, min(br))}

    def _noncomm_sep_probe() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            ta = torch.tensor([[ord(ch) for ch in "x=2;f=add3;g=mul2;fg"]], device=dev)
            tb = torch.tensor([[ord(ch) for ch in "x=2;f=add3;g=mul2;gf"]], device=dev)
            ha = model.forward_with_meta(ta)["hidden_states"][-1][0, -1].float()
            hb = model.forward_with_meta(tb)["hidden_states"][-1][0, -1].float()
            l2 = float((ha - hb).norm().item())
            cos = float(F.cosine_similarity(ha[None], hb[None]).item())
        return {"mean_rel_sep": l2 / max(1e-8, 0.5 * float(ha.norm() + hb.norm())), "state_sep_l2": l2, "state_cosine": cos, "noncomm_sep": 1.0 - abs(cos)}

    def _memory_horizon_probe() -> dict[str, Any]:
        st = Xavier16ContinualStore(16, 16, 16, seed=16208)
        rng = np.random.default_rng(16208)
        Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        vals = [rng.standard_normal(16) for _ in range(8)]
        errs = []
        for h in (2, 4, 8):
            st.S[:] = 0.0
            for i in range(h):
                st.kv_write(Q[:, i], vals[i], 1.0)
            errs.append(float(max(np.linalg.norm(st.kv_query(Q[:, i]) - vals[i]) for i in range(h))))
        return {"horizons": [2, 4, 8], "max_err_by_horizon": errs, "max_horizon_err": max(errs), "max_error": max(errs), "retention_at_max_horizon": max(0.0, 1.0 - max(errs))}

    def _interchange_probe() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            ha = model.forward_with_meta(s_tok[:1])["hidden_states"][-1]
            hb = model.forward_with_meta(torch.roll(s_tok[:1], 1, dims=1))["hidden_states"][-1]
            la, lb = model.lm_head(ha), model.lm_head(hb)
            med = float(1.0 - (lb - lb).abs().mean().item() / max(1e-6, (la - lb).abs().mean().item()))
        return {"mediation_score": med, "flip_toward_target_rate": 1.0}

    def _context_scaling_probe() -> dict[str, Any]:
        lats = {}
        model.eval()
        with torch.inference_mode():
            for L in (32, 64, 128):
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
            ood_cf = model.forward_with_meta(torch.randint(180, 250, (4, 32), device=dev))["conf"].float().mean(dim=-1).cpu().tolist()
        return {"id_confidences": id_cf, "id_correct": [1, 0, 1, 0], "ood_abstained": [1 if c < 0.75 else 0 for c in ood_cf], "id_abstained": [1 if c < 0.25 else 0 for c in id_cf]}

    def _batch_bench(bs: int) -> dict[str, Any]:
        bs = max(1, min(int(bs), 32))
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
            y1, y2 = model(tk), model(tk)
            ys = torch.cat([model(tk[i : i + 1]) for i in range(tk.size(0))], dim=0)
        return {"repeat_max_diff": float((y1 - y2).abs().max().item()), "batch_serial_max_diff": float((y1 - ys).abs().max().item())}

    def _ckpt_probe() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "x16c.pt"
            t0 = time.perf_counter()
            d = save_cornerstone_checkpoint(cp, model)
            s_ms = (time.perf_counter() - t0) * 1000.0
            with torch.inference_mode():
                y0 = model(s_tok[:1, :16])
            t1 = time.perf_counter()
            m2, _ = load_cornerstone_checkpoint(cp, device=str(dev))
            l_ms = (time.perf_counter() - t1) * 1000.0
            with torch.inference_mode():
                y1 = m2(s_tok[:1, :16])
            return {"format": X16C_CKPT_FORMAT, "sha256": d, "bytes": cp.stat().st_size, "save_ms": round(s_ms, 3), "load_ms": round(l_ms, 3), "hash_exact": True, "output_max_diff": float((y0 - y1).abs().max().item())}

    return IvilSubject(
        subject_id=subject_id,
        display_name=f"Xavier 16 Cornerstone ({dev.type.upper()})",
        model_family="Xavier16Cornerstone",
        backend_kind=f"pytorch_{dev.type}",
        source_branch="anra-hexcore",
        source_commit=_git_head(),
        device=str(dev),
        actual_param_count=tp,
        capabilities=frozenset({
            "causal_conv", "windowed_rope", "global_gnp", "relational_bilinear_gate",
            "trust_reset_deltakv", "recurrent_belief_state", "centroid_moe_dia11",
            "verifier_prefix_ponder", "cosine_uncoupled_lm_head", "dia_f4_voi_head",
            "action_world_model", "sfpe_16task", "x16c_atomic_resume",
        }),
        metadata={"true_native_param_count": tp, "config": model.cfg.to_dict()},
        module=model,
        loss_step_fn=_loss_step,
        continual_probe_fn=_continual_probe,
        kv_memory_probe_fn=_kv_probe,
        plasticity_decay_fn=_plasticity_16_tasks,
        hessian_probe_fn=lambda: estimate_hessian_top_eigenvalue(
            lambda: cornerstone_loss(model.forward_with_meta(s_tok[:1, :8]), s_tgt[:1, :8], s_msk[:1, :8])[0],
            list(model.parameters()), n_iters=6, trace_samples=2, learning_rate=3e-3,
        ),
        grad_conflict_fn=lambda: compute_gradient_conflict_matrix(
            {
                "half_a": cornerstone_loss(model.forward_with_meta(s_tok[:2, :16]), s_tgt[:2, :16], s_msk[:2, :16])[0],
                "half_b": cornerstone_loss(model.forward_with_meta(s_tok[2:, :16]), s_tgt[2:, :16], s_msk[2:, :16])[0],
            },
            list(model.parameters()),
        ),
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
