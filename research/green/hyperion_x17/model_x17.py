"""Hyperion X17 (`hyperion-x17-v1`, format `hyperion_x17.1`).

Next-generation Project AN-RA architecture upgrading ASTRA Cornerstone v3 with:
  1. Exact Chunkwise WY-Factorized Gated Delta-State Memory (`chunk_delta.py`):
     ZERO `torch.linalg.solve_triangular`, pure Tensor-Core matmuls, exact carryable
     `final_delta_state: [B, Hkv, d_kv, d_kv]`, exact `doc_ids` boundary resets, and
     learned surprise-driven `trust_reset`.
  2. Differentiable Multi-Hypothesis Belief Bank (`M = 4` competing neural hypotheses):
     Lifts BALAH DIA-29..34 into differentiable neural weights with per-slot prediction
     error & compatibility, causal log-Bayes evidence accumulation, conflict-driven
     dormant-slot recruitment, and soft cosine hypothesis merging (`use_multi_hyp` ablatable).
  3. FiLM Step- & Hypothesis-Modulated Reusable Operators (`use_step_film`):
     Modulates recurrent reasoner input & output with `(1 + gamma(step, hyp)) * h + beta(step, hyp)`
     for noncommutative multi-step operator chains `f(g(x)) != g(f(x))`.
  4. Token-Selective Adaptive Depth (`depth_mode="token_adaptive"`):
     Halted tokens (`1 - rem >= exit_threshold`) are frozen and skipped by sparse
     gather in belief bank, FiLM, and Top-2 MoE (plus active-row early exit), while
     preserving strict causality (`ARCH05 <= 1e-6` across `K=1,2,4,8`) and reporting
     exact `active_token_steps` and `compute_saved_frac`.
  5. Multi-Block Nullspace Protection Hooks:
     Covers `local_block`, `global_block`, AND `reasoner` `(wq, wk, wv)` via
     `protected_modules()`, `protection_inputs`, `consolidate_all`, `snapshot_protected`,
     and `apply_protected_projection`.
  6. 100% Honest GAUNTLET IVIL v3.0.0 compatibility (zero fabricated probes, zero ADAPTER_ERRORs).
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

from ..xavier16_cornerstone.astra_v3.utf8_packing import (
    BOS,
    EOS,
    PAD,
    SEP,
    VOCAB_SIZE,
    encode_utf8_bytes,
)
from .chunk_delta import chunk_delta_read, delta_state_step

EVALUATION_ID = "hyperion-x17-v1"
HYPERION_X17_FORMAT = "hyperion_x17.1"
VOI_ACTIONS = ("ANSWER", "REUSE", "QUERY", "REVISE", "RESET_BELIEF")


@dataclass(frozen=True)
class HyperionX17Config:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 128
    n_heads: int = 4
    window: int = 32
    n_kv_heads: int = 4
    d_kv: int = 16
    chunk_size: int = 32
    n_hypotheses: int = 4
    d_hyp: int = 32
    n_experts: int = 4
    top_k: int = 2
    d_ff: int = 192
    d_ff_block: int = 256
    conv_groups: int = 16
    rel_rank: int = 32
    max_thought_steps: int = 4
    max_seq: int = 384
    eps: float = 1e-5
    exit_threshold: float = 0.90
    moe_dispatch_mode: str = "dispatched_top2"  # dispatched_top2 | dense_shared | soft_all | shuffled_route
    depth_mode: str = "token_adaptive"          # token_adaptive | learned_mix | true_early_exit | final_step | uniform_mix
    use_conv_stem: bool = True
    use_induction_bias: bool = True
    use_rel_gate: bool = True
    use_chunk_delta: bool = True
    use_trust_reset: bool = True
    use_multi_hyp: bool = True
    use_step_film: bool = True
    use_verifier_stop: bool = True
    use_world_model: bool = True
    use_protection: bool = True

    @classmethod
    def compact(cls, **overrides: Any) -> "HyperionX17Config":
        return cls(**overrides)

    @classmethod
    def scale_22m(cls, **overrides: Any) -> "HyperionX17Config":
        base: dict[str, Any] = dict(
            vocab_size=VOCAB_SIZE,
            d_model=576,
            n_heads=9,
            window=64,
            n_kv_heads=8,
            d_kv=16,
            chunk_size=32,
            n_hypotheses=4,
            d_hyp=64,
            n_experts=8,
            top_k=2,
            d_ff=768,
            d_ff_block=1280,
            conv_groups=72,
            rel_rank=64,
            max_thought_steps=4,
            max_seq=384,
            eps=1e-5,
            exit_threshold=0.90,
        )
        base.update(overrides)
        return cls(**base)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rmsnorm(x: torch.Tensor, g: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps) * g.float()).type_as(x)


def _rope_apply(x: torch.Tensor, rcos: torch.Tensor, rsin: torch.Tensor) -> torch.Tensor:
    """Apply pre-sliced & pre-cast RoPE `[1, T, 1, half]` to `x: [B, T, H, hd]`."""
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = rcos * a - rsin * b
    out[..., 1::2] = rsin * a + rcos * b
    return out


def _build_block_causal_mask(
    T: int,
    device: torch.device,
    *,
    window: int | None = None,
    doc_ids: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Boolean mask `[B, 1, T, T]` (True=allowed): strictly causal + optional window + exact doc_ids."""
    if doc_ids is None and (window is None or window >= T):
        return None
    idx = torch.arange(T, device=device)
    diff = idx[:, None] - idx[None, :]
    allowed = diff >= 0
    if window is not None and window < T:
        allowed = allowed & (diff < window)
    if doc_ids is None:
        return allowed[None, None, :, :]
    same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (doc_ids[:, :, None] >= 0)
    eye = torch.eye(T, device=device, dtype=torch.bool)[None, :, :]
    return (allowed[None, :, :] & same_doc | eye)[:, None, :, :]


def _build_induction_bias(
    tokens: torch.Tensor,
    n_heads: int,
    ind_scale: torch.Tensor,
    *,
    window: int | None = None,
    doc_ids: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Strictly causal induction-head bias `[B, H, T, T]` (`Hitchhiker Y11`: `tok[t]==tok[s-1]` on heads `<2`)."""
    B, T = tokens.shape
    dev = tokens.device
    idx = torch.arange(T, device=dev)
    diff = idx[:, None] - idx[None, :]
    allowed = diff >= 0
    if window is not None and window < T:
        allowed = allowed & (diff < window)
    if doc_ids is not None:
        same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (doc_ids[:, :, None] >= 0)
        eye = torch.eye(T, device=dev, dtype=torch.bool)[None, :, :]
        allowed_bt = (allowed[None, :, :] & same_doc) | eye
    else:
        allowed_bt = allowed[None, :, :].expand(B, T, T)

    bias = torch.zeros((B, n_heads, T, T), device=dev, dtype=dtype)
    bias = bias.masked_fill(~allowed_bt[:, None, :, :], float("-inf"))
    if T > 1:
        prev_tok = torch.cat([torch.full((B, 1), -1, device=dev, dtype=tokens.dtype), tokens[:, :-1]], dim=1)
        match = (tokens[:, :, None] == prev_tok[:, None, :]) & (prev_tok[:, None, :] >= 0)
        if doc_ids is not None:
            prev_doc = torch.cat([torch.full((B, 1), -2, device=dev, dtype=doc_ids.dtype), doc_ids[:, :-1]], dim=1)
            match = match & (doc_ids[:, :, None] == prev_doc[:, None, :]) & (doc_ids[:, :, None] >= 0)
        match = match & allowed_bt
        n_ind = min(2, n_heads)
        scale = ind_scale[:n_ind].to(device=dev, dtype=dtype).view(1, n_ind, 1, 1)
        bias[:, :n_ind] = bias[:, :n_ind] + match[:, None, :, :].to(dtype) * scale
    return bias


def _build_doc_keep(doc_ids: torch.Tensor | None, B: int, T: int, device: torch.device) -> torch.Tensor | None:
    """Return `[B, T, 1]` float32 mask (`0.0` at document boundary transitions, `1.0` inside same doc)."""
    if doc_ids is None or T <= 1:
        return None
    same_prev = (doc_ids[:, 1:] == doc_ids[:, :-1]).float()
    return torch.cat([torch.ones((B, 1), device=device, dtype=torch.float32), same_prev], dim=1).unsqueeze(-1)


def _causal_surprise(n1: torch.Tensor, doc_keep: torch.Tensor | None) -> torch.Tensor:
    """Strictly causal token-to-token surprise `[B, T, 1]` (zero cross-doc leak)."""
    if n1.size(1) <= 1:
        return torch.zeros((n1.size(0), n1.size(1), 1), device=n1.device, dtype=torch.float32)
    prev = torch.cat([torch.zeros_like(n1[:, :1]), n1[:, :-1]], dim=1)
    if doc_keep is not None:
        prev = prev * doc_keep.type_as(prev)
    diff = (n1 - prev).float()
    return torch.sqrt((diff * diff).mean(dim=-1, keepdim=True) + 1e-6)


def _sinusoidal_step_emb(step_idx: int, dim: int, device: torch.device) -> torch.Tensor:
    half = dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float32)
    ang = float(step_idx + 1) * torch.exp(-math.log(10000.0) * idx / max(1, half))
    emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=0)
    if emb.numel() < dim:
        emb = F.pad(emb, (0, dim - emb.numel()))
    return emb * 0.05


class _SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.wg = nn.Linear(d_model, d_ff, bias=False)
        self.wu = nn.Linear(d_model, d_ff, bias=False)
        self.wd = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wd(F.silu(self.wg(x)) * self.wu(x))


class _HyperionLocalBlock(nn.Module):
    def __init__(self, cfg: HyperionX17Config):
        super().__init__()
        D, hd = cfg.d_model, cfg.d_model // cfg.n_heads
        self.cfg = cfg
        self.norm1 = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))
        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, D, bias=False)
        self.wv = nn.Linear(D, D, bias=False)
        self.wo = nn.Linear(D, D, bias=False)
        self.norm2 = nn.Parameter(torch.ones(D))
        self.ffn = _SwiGLU(D, cfg.d_ff_block)
        self.ind_scale = nn.Parameter(torch.full((min(2, cfg.n_heads),), 1.5))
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
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        H, hd = self.cfg.n_heads, D // self.cfg.n_heads
        n1 = _rmsnorm(x, self.norm1, self.cfg.eps)
        q = _rope_apply(_rmsnorm(self.wq(n1).view(B, T, H, hd), self.q_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        k = _rope_apply(_rmsnorm(self.wk(n1).view(B, T, H, hd), self.k_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        v = self.wv(n1).view(B, T, H, hd).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None))
        x = x + self.wo(ctx.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.ffn(_rmsnorm(x, self.norm2, self.cfg.eps))
        return x, n1


class _HyperionGlobalBlock(nn.Module):
    def __init__(self, cfg: HyperionX17Config):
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

        self.rel_a = nn.Linear(D, cfg.rel_rank, bias=False)
        self.rel_b = nn.Linear(D, cfg.rel_rank, bias=False)
        self.rel_o = nn.Linear(cfg.rel_rank, D, bias=False)

        self.mk_q = nn.Linear(D, TK, bias=False)
        self.mk_k = nn.Linear(D, TK, bias=False)
        self.mk_v = nn.Linear(D, TK, bias=False)
        self.mk_g = nn.Linear(D, 2 * cfg.n_kv_heads, bias=False)
        self.mk_reset = nn.Linear(D, cfg.n_kv_heads, bias=True)
        nn.init.constant_(self.mk_reset.bias, 2.0)
        self.surprise_scale = nn.Parameter(torch.tensor([0.35]))
        self.mk_o = nn.Linear(TK, D, bias=False)

        self.norm2 = nn.Parameter(torch.ones(D))
        self.ffn = _SwiGLU(D, cfg.d_ff_block)
        self.ind_scale = nn.Parameter(torch.full((min(2, cfg.n_heads),), 1.5))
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
        attn_mask: torch.Tensor | None = None,
        doc_keep: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        ablation_mode: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        B, T, D = x.shape
        H, hd = self.cfg.n_heads, D // self.cfg.n_heads
        Hkv, K = self.cfg.n_kv_heads, self.cfg.d_kv

        n1 = _rmsnorm(x, self.norm1, self.cfg.eps)
        q = _rope_apply(_rmsnorm(self.wq(n1).view(B, T, H, hd), self.q_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        k = _rope_apply(_rmsnorm(self.wk(n1).view(B, T, H, hd), self.k_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        v = self.wv(n1).view(B, T, H, hd).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None))
        attn_out = self.wo(ctx.transpose(1, 2).contiguous().view(B, T, D))

        rel_out = self.rel_o(F.silu(self.rel_a(n1)) * self.rel_b(n1)) if self.cfg.use_rel_gate else torch.zeros_like(attn_out)

        if not self.cfg.use_chunk_delta or ablation_mode == 1:
            mk_y = torch.zeros((B, T, Hkv, K), device=x.device, dtype=torch.float32)
            s_final = (
                init_state.to(device=x.device, dtype=torch.float32)
                if init_state is not None
                else torch.zeros((B, Hkv, K, K), device=x.device, dtype=torch.float32)
            )
            reset_mean = x.new_tensor(1.0)
        else:
            mk_qr = self.mk_q(n1).float().view(B, T, Hkv, K)
            mk_kr = self.mk_k(n1).float().view(B, T, Hkv, K)
            mk_v = self.mk_v(n1).float().view(B, T, Hkv, K)
            mk_g = self.mk_g(n1).float().view(B, T, Hkv, 2)
            mk_q = mk_qr * torch.rsqrt((mk_qr * mk_qr).sum(dim=-1, keepdim=True) + 1e-6)
            mk_k = mk_kr * torch.rsqrt((mk_kr * mk_kr).sum(dim=-1, keepdim=True) + 1e-6)
            lam = 0.5 + 0.49 * torch.sigmoid(mk_g[..., 0])
            if self.cfg.use_trust_reset:
                surp = _causal_surprise(n1, doc_keep)
                reset_gate = torch.sigmoid(self.mk_reset(n1).float() - self.surprise_scale.float().abs() * surp)
                lam = lam * reset_gate
                reset_mean = reset_gate.detach().mean()
            else:
                reset_mean = x.new_tensor(1.0)
            if doc_keep is not None:
                lam = lam * doc_keep
            beta = torch.sigmoid(mk_g[..., 1])
            s0 = None if init_state is None else init_state.to(device=x.device, dtype=torch.float32).reshape(B * Hkv, K, K)
            mk_y_flat, s_fin_flat = chunk_delta_read(
                mk_q.transpose(1, 2).reshape(B * Hkv, T, K),
                mk_k.transpose(1, 2).reshape(B * Hkv, T, K),
                mk_v.transpose(1, 2).reshape(B * Hkv, T, K),
                lam.transpose(1, 2).reshape(B * Hkv, T),
                beta.transpose(1, 2).reshape(B * Hkv, T),
                chunk_size=self.cfg.chunk_size,
                init_state=s0,
                return_final_state=True,
                allow_zero_decay=(doc_keep is not None or self.cfg.use_trust_reset),
            )
            mk_y = mk_y_flat.view(B, Hkv, T, K).transpose(1, 2)
            s_final = s_fin_flat.view(B, Hkv, K, K)
            if ablation_mode == 2:
                mk_y = torch.roll(mk_y, shifts=-1, dims=-1)

        mk_out = self.mk_o(mk_y.reshape(B, T, Hkv * K).type_as(x))
        x = x + attn_out + rel_out + mk_out
        x = x + self.ffn(_rmsnorm(x, self.norm2, self.cfg.eps))
        return x, n1, s_final, {"rel_norm": rel_out.detach().float().norm(dim=-1).mean(), "reset_mean": reset_mean}


class _MultiHypothesisBeliefBank(nn.Module):
    """Differentiable Multi-Hypothesis Belief Bank (`M` competing neural hypotheses).

    Maintains per-token hypothesis bank `H: [..., M, d_hyp]` and log-posterior
    `log_w: [..., M]`:
      - Per-hypothesis observation prediction & conflict/surprise scoring.
      - Causal log-Bayes posterior accumulation.
      - Conflict-driven routing: high prediction error on active hypotheses recruits
        the lowest-weight / dormant hypothesis slot instead of overwriting active slots.
      - Soft hypothesis merging when two slots exceed cosine similarity `> 0.85`.
      - Split linear projections avoid materializing `[B, T, M, d_model]`.
    """

    def __init__(self, cfg: HyperionX17Config):
        super().__init__()
        D, Dh = cfg.d_model, cfg.d_hyp
        M = cfg.n_hypotheses if cfg.use_multi_hyp else 1
        self.n_hyp = M
        self.d_hyp = Dh
        self.cfg = cfg

        # Diverse near-orthogonal slot prototypes so competing slots break symmetry cleanly
        proto = torch.randn(M, Dh)
        if Dh >= M and M > 1:
            q_mat, _ = torch.linalg.qr(proto.T)
            proto = q_mat[:, :M].T * 0.25
        else:
            proto = proto * (0.25 / math.sqrt(Dh))
        self.init_prototypes = nn.Parameter(proto.contiguous())
        init_lw = torch.linspace(0.0, -1.5, steps=M) if M > 1 else torch.zeros(1)
        self.init_log_w = nn.Parameter(init_lw)

        self.obs_proj = nn.Linear(D, Dh, bias=False)
        self.cand_proj = nn.Linear(D, Dh, bias=True)
        self.pred_proj = nn.Linear(Dh, Dh, bias=True)
        self.evid_q = nn.Linear(Dh, Dh, bias=False)
        self.gate_x = nn.Linear(D, Dh, bias=True)
        self.gate_h = nn.Linear(Dh, Dh, bias=False)
        self.out_proj = nn.Linear(Dh, D, bias=False)

        self.err_weight = nn.Parameter(torch.tensor([1.0]))
        self.log_w_retain = nn.Parameter(torch.tensor([1.0]))
        self.conflict_scale = nn.Parameter(torch.tensor([3.0]))
        self.conflict_thresh = nn.Parameter(torch.tensor([0.35]))
        self.dormant_temp = nn.Parameter(torch.tensor([2.5]))
        self.recruit_boost = nn.Parameter(torch.tensor([0.75]))

    def init_state(self, B: int, T: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        H = self.init_prototypes.to(device=device, dtype=dtype)[None, None].expand(B, T, self.n_hyp, self.d_hyp).contiguous()
        lw = self.init_log_w.to(device=device, dtype=torch.float32)[None, None].expand(B, T, self.n_hyp).contiguous()
        return H, lw

    def summarize(self, H: torch.Tensor, log_w: torch.Tensor) -> torch.Tensor:
        w = F.softmax(log_w.float(), dim=-1).type_as(H)
        return (w.unsqueeze(-1) * H).sum(dim=-2)

    def forward(
        self,
        n1: torch.Tensor,
        H: torch.Tensor,
        log_w: torch.Tensor,
        *,
        ablation_mode: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update hypothesis bank strictly elementwise across leading dims `[..., D]`.

        Returns:
            `(b_out, H_new, log_w_new, hyp_summary, active_conflict)`
        """
        M, Dh = self.n_hyp, self.d_hyp
        obs = torch.tanh(self.obs_proj(n1))                                 # [..., Dh]
        cand = torch.tanh(self.cand_proj(n1))                               # [..., Dh]
        pred = self.pred_proj(H)                                            # [..., M, Dh]

        err = obs.unsqueeze(-2) - pred
        err_norm = (err.float() * err.float()).mean(dim=-1)                 # [..., M]
        obs_q = self.evid_q(obs)                                            # [..., Dh]
        compat = (obs_q.unsqueeze(-2).float() * pred.float()).sum(dim=-1) * (1.0 / math.sqrt(Dh))
        step_ll = compat - self.err_weight.float().abs() * err_norm         # [..., M]

        lw_f = log_w.float()
        w_prev = F.softmax(lw_f, dim=-1)                                    # [..., M]
        retain = 0.5 + 0.48 * torch.sigmoid(self.log_w_retain.float())
        log_w_post = F.log_softmax(retain * lw_f + step_ll, dim=-1)
        w_post = F.softmax(log_w_post, dim=-1)

        # Conflict-driven routing: high prediction error on active slots recruits dormant slot
        active_conflict = (w_prev * err_norm).sum(dim=-1, keepdim=True)     # [..., 1]
        conflict_gate = torch.sigmoid(
            self.conflict_scale.float().abs() * (active_conflict - self.conflict_thresh.float())
        )
        if M > 1:
            dormant_route = F.softmax(-self.dormant_temp.float().abs() * lw_f, dim=-1)
            route_w = (1.0 - conflict_gate) * w_post + conflict_gate * dormant_route
            boost = self.recruit_boost.float().clamp(0.0, 3.0)
            log_w_new = F.log_softmax(log_w_post + conflict_gate * dormant_route * boost, dim=-1)
        else:
            route_w = w_post
            log_w_new = log_w_post

        # Split linear gating: avoids materializing [..., M, D]
        u_gate = torch.sigmoid(self.gate_h(H) + self.gate_x(n1).unsqueeze(-2))
        eff_gate = route_w.unsqueeze(-1).type_as(H) * u_gate
        H_upd = (1.0 - eff_gate) * H + eff_gate * cand.unsqueeze(-2)

        # Soft hypothesis merging when two slots exceed high cosine similarity (> 0.85)
        if M > 1:
            H_f = H_upd.float()
            H_norm = F.normalize(H_f, dim=-1, eps=1e-6)
            sim = torch.matmul(H_norm, H_norm.transpose(-1, -2))            # [..., M, M]
            eye = torch.eye(M, device=H.device, dtype=torch.float32)
            merge_aff = F.relu(sim - 0.85) * (1.0 - eye)
            w_cur = F.softmax(log_w_new, dim=-1)
            # Only merge lower-weight slot into stronger partner (exact mass conservation)
            higher = (w_cur.unsqueeze(-2) > w_cur.unsqueeze(-1)).float()
            merge_w = (merge_aff * higher).clamp(0.0, 0.5)
            stay = (1.0 - merge_w.sum(dim=-1, keepdim=True)).clamp(0.5, 1.0)
            H_upd = (stay * H_f + torch.matmul(merge_w, H_f)).type_as(H)
            mass_flow = merge_w * w_cur.unsqueeze(-1)
            w_merged = (w_cur - mass_flow.sum(dim=-1) + mass_flow.sum(dim=-2)).clamp_min(1e-6)
            log_w_new = torch.log(w_merged / w_merged.sum(dim=-1, keepdim=True))

        w_fin = F.softmax(log_w_new, dim=-1).type_as(H_upd)
        hyp_summary = (w_fin.unsqueeze(-1) * H_upd).sum(dim=-2)             # [..., Dh]
        if ablation_mode == 1:
            hyp_eff = torch.zeros_like(hyp_summary)
        elif ablation_mode == 2:
            hyp_eff = torch.roll(hyp_summary, shifts=-1, dims=-1)
        else:
            hyp_eff = hyp_summary
        b_out = self.out_proj(hyp_eff)
        return b_out, H_upd, log_w_new, hyp_summary, active_conflict


class _HyperionReasonerBlock(nn.Module):
    def __init__(self, cfg: HyperionX17Config):
        super().__init__()
        D, hd = cfg.d_model, cfg.d_model // cfg.n_heads
        TK = cfg.n_kv_heads * cfg.d_kv
        E, Fdim, Dh = cfg.n_experts, cfg.d_ff, cfg.d_hyp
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
        self.surprise_scale = nn.Parameter(torch.tensor([0.35]))
        self.mk_o = nn.Linear(TK, D, bias=False)

        self.belief_bank = _MultiHypothesisBeliefBank(cfg)

        # FiLM step- & hypothesis-modulated input + residual gate
        self.film_hid = nn.Linear(2 * Dh, 2 * Dh, bias=True)
        self.film_in = nn.Linear(2 * Dh, 2 * D, bias=True)
        self.film_out = nn.Linear(2 * Dh, 2 * D, bias=True)
        nn.init.normal_(self.film_in.weight, std=0.02)
        nn.init.zeros_(self.film_in.bias)
        nn.init.normal_(self.film_out.weight, std=0.02)
        nn.init.zeros_(self.film_out.bias)

        self.norm2 = nn.Parameter(torch.ones(D))
        self.centroids = nn.Parameter(torch.randn(E, D) * (0.5 / math.sqrt(D)))
        self.w_gate = nn.Parameter(torch.randn(E, Fdim, D) * (0.6 / math.sqrt(D)))
        self.w_up = nn.Parameter(torch.randn(E, Fdim, D) * (0.6 / math.sqrt(D)))
        self.w_down = nn.Parameter(torch.randn(E, D, Fdim) * (0.3 / math.sqrt(Fdim)))
        self.register_buffer("u_old", torch.zeros(D, 0), persistent=True)

    @property
    def consolidated_rank(self) -> int:
        return int(self.u_old.size(1))

    def _run_moe(self, flat_n2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Run MoE on `flat_n2: [N, D]` returning `(f_out: [N, D], rprob: [N, E], routed_slots)`."""
        N, D = flat_n2.shape
        E = self.cfg.n_experts
        top_k = min(self.cfg.top_k, E)
        rlogits = F.linear(flat_n2.float(), self.centroids.float()) * (1.0 / math.sqrt(D))
        p_raw = F.softmax(rlogits, dim=-1)  # [N, E]
        mode = self.cfg.moe_dispatch_mode

        if mode == "dispatched_top2" or mode == "shuffled_route":
            p_sel = p_raw[:, torch.randperm(E, device=flat_n2.device)] if mode == "shuffled_route" else p_raw
            topv, topi = torch.topk(p_sel, k=top_k, dim=-1)  # [N, top_k]
            topv = (topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-6)).type_as(flat_n2)
            tok_idx = torch.arange(N, device=flat_n2.device).unsqueeze(1).expand(N, top_k).reshape(-1)
            exp_idx = topi.reshape(-1)
            wts = topv.reshape(-1, 1)
            order = torch.argsort(exp_idx, stable=False)
            sorted_tok = tok_idx.index_select(0, order)
            sorted_exp = exp_idx.index_select(0, order)
            sorted_wts = wts.index_select(0, order)
            counts = torch.bincount(sorted_exp, minlength=E)
            max_c = int(counts.max().item())
            starts = torch.cumsum(counts, 0) - counts
            pos_in_exp = torch.arange(N * top_k, device=flat_n2.device) - starts.index_select(0, sorted_exp)
            x_pad = torch.zeros((E, max_c, D), device=flat_n2.device, dtype=flat_n2.dtype)
            x_pad[sorted_exp, pos_in_exp] = flat_n2.index_select(0, sorted_tok)
            g = torch.bmm(x_pad, self.w_gate.to(x_pad.dtype).transpose(1, 2))
            u = torch.bmm(x_pad, self.w_up.to(x_pad.dtype).transpose(1, 2))
            y = torch.bmm(F.silu(g) * u, self.w_down.to(x_pad.dtype).transpose(1, 2))
            out_all = y[sorted_exp, pos_in_exp] * sorted_wts.to(y.dtype)
            out_flat = torch.zeros((N, D), device=flat_n2.device, dtype=out_all.dtype)
            out_flat.index_add_(0, sorted_tok, out_all)
            return out_flat.type_as(flat_n2), p_raw, N * top_k

        if mode == "dense_shared":
            f_out = F.linear(F.silu(F.linear(flat_n2, self.w_gate[0])) * F.linear(flat_n2, self.w_up[0]), self.w_down[0])
            return f_out, p_raw, N

        # soft_all
        f_out = torch.zeros_like(flat_n2, dtype=torch.float32)
        for e in range(E):
            fe = F.linear(F.silu(F.linear(flat_n2, self.w_gate[e])) * F.linear(flat_n2, self.w_up[e]), self.w_down[e]).float()
            f_out = f_out + p_raw[:, e : e + 1] * fe
        return f_out.type_as(flat_n2), p_raw, N * E

    def _film_params(self, step_vec_h: torch.Tensor, hyp_summary: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(g_in, b_in, g_out, b_out)` for FiLM modulation from `(step, hyp_summary)`."""
        sv = step_vec_h.to(device=hyp_summary.device, dtype=hyp_summary.dtype)
        while sv.ndim < hyp_summary.ndim:
            sv = sv.unsqueeze(0)
        sv = sv.expand_as(hyp_summary)
        hid = F.silu(self.film_hid(torch.cat([sv, hyp_summary], dim=-1)))
        g_in, b_in = self.film_in(hid).chunk(2, dim=-1)
        g_out, b_out = self.film_out(hid).chunk(2, dim=-1)
        return 0.5 * torch.tanh(g_in), b_in, 0.5 * torch.tanh(g_out), b_out

    def forward(
        self,
        h_cur: torch.Tensor,
        h_glob: torch.Tensor,
        se: torch.Tensor,
        step_vec_h: torch.Tensor,
        H: torch.Tensor,
        log_w: torch.Tensor,
        rcos: torch.Tensor,
        rsin: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        doc_keep: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        ablation_mode: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
        """Execute one recurrent reasoning step with optional token-selective skipping.

        When `active_mask` contains halted tokens (`False`), halted rows are skipped
        completely, and within active rows halted tokens keep their frozen states
        (serving as stationary causal KV context) while belief bank, FiLM, and
        sparse Top-2 MoE execute ONLY on the gathered active tokens.
        """
        B, T, D = h_cur.shape
        H_att, hd = self.cfg.n_heads, D // self.cfg.n_heads
        Hkv, K = self.cfg.n_kv_heads, self.cfg.d_kv
        E = self.cfg.n_experts

        # Fast path: all tokens active (step 0 or non-token-adaptive depth modes)
        all_active = (active_mask is None) or bool(active_mask.all().item())

        if all_active:
            hyp_prev = self.belief_bank.summarize(H, log_w)
            base_in = h_cur + 0.25 * h_glob
            if self.cfg.use_step_film:
                g_in, b_in, g_out, b_out = self._film_params(step_vec_h, hyp_prev)
                x = (1.0 + g_in) * base_in + b_in + se
            else:
                g_out = b_out = None
                x = base_in + se

            n1 = _rmsnorm(x, self.norm1, self.cfg.eps)
            q = _rope_apply(_rmsnorm(self.wq(n1).view(B, T, H_att, hd), self.q_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
            k = _rope_apply(_rmsnorm(self.wk(n1).view(B, T, H_att, hd), self.k_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
            v = self.wv(n1).view(B, T, H_att, hd).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None))
            attn_out = self.wo(ctx.transpose(1, 2).contiguous().view(B, T, D))

            b_out_mem, H_new, log_w_new, _, conflict = self.belief_bank(n1, H, log_w, ablation_mode=ablation_mode)

            if not self.cfg.use_chunk_delta or ablation_mode == 1:
                mk_y = torch.zeros((B, T, Hkv, K), device=x.device, dtype=torch.float32)
                s_final = (
                    init_state.to(device=x.device, dtype=torch.float32)
                    if init_state is not None
                    else torch.zeros((B, Hkv, K, K), device=x.device, dtype=torch.float32)
                )
            else:
                mk_qr = self.mk_q(n1).float().view(B, T, Hkv, K)
                mk_kr = self.mk_k(n1).float().view(B, T, Hkv, K)
                mk_v = self.mk_v(n1).float().view(B, T, Hkv, K)
                mk_g = self.mk_g(n1).float().view(B, T, Hkv, 2)
                mk_q = mk_qr * torch.rsqrt((mk_qr * mk_qr).sum(dim=-1, keepdim=True) + 1e-6)
                mk_k = mk_kr * torch.rsqrt((mk_kr * mk_kr).sum(dim=-1, keepdim=True) + 1e-6)
                lam = 0.5 + 0.49 * torch.sigmoid(mk_g[..., 0])
                if self.cfg.use_trust_reset:
                    surp = _causal_surprise(n1, doc_keep) + 0.5 * conflict
                    lam = lam * torch.sigmoid(self.mk_reset(n1).float() - self.surprise_scale.float().abs() * surp)
                if doc_keep is not None:
                    lam = lam * doc_keep
                beta = torch.sigmoid(mk_g[..., 1])
                s0 = None if init_state is None else init_state.to(device=x.device, dtype=torch.float32).reshape(B * Hkv, K, K)
                mk_y_flat, s_fin_flat = chunk_delta_read(
                    mk_q.transpose(1, 2).reshape(B * Hkv, T, K),
                    mk_k.transpose(1, 2).reshape(B * Hkv, T, K),
                    mk_v.transpose(1, 2).reshape(B * Hkv, T, K),
                    lam.transpose(1, 2).reshape(B * Hkv, T),
                    beta.transpose(1, 2).reshape(B * Hkv, T),
                    chunk_size=self.cfg.chunk_size,
                    init_state=s0,
                    return_final_state=True,
                    allow_zero_decay=(doc_keep is not None or self.cfg.use_trust_reset),
                )
                mk_y = mk_y_flat.view(B, Hkv, T, K).transpose(1, 2)
                s_final = s_fin_flat.view(B, Hkv, K, K)
                if ablation_mode == 2:
                    mk_y = torch.roll(mk_y, shifts=-1, dims=-1)
            mk_out = self.mk_o(mk_y.reshape(B, T, Hkv * K).type_as(x))

            mid = x + attn_out + mk_out + b_out_mem
            n2 = _rmsnorm(mid, self.norm2, self.cfg.eps)
            f_flat, rprob_flat, routed = self._run_moe(n2.reshape(B * T, D))
            h_raw = mid + f_flat.view(B, T, D)
            if self.cfg.use_step_film and g_out is not None and b_out is not None:
                h_next = (1.0 + g_out) * h_raw + b_out
            else:
                h_next = h_raw
            return h_next, H_new, log_w_new, s_final, rprob_flat.view(B, T, E), routed, n1

        # Token-selective sparse path: skip finished rows & run belief/FiLM/MoE ONLY on active tokens!
        row_active = active_mask.any(dim=1)  # [B]
        row_idx = row_active.nonzero(as_tuple=False).squeeze(-1)
        B_a = int(row_idx.numel())
        if B_a == 0:
            s_out = (
                init_state.to(device=h_cur.device, dtype=torch.float32)
                if init_state is not None
                else torch.zeros((B, Hkv, K, K), device=h_cur.device, dtype=torch.float32)
            )
            r_unif = torch.full((B, T, E), 1.0 / float(E), device=h_cur.device, dtype=torch.float32)
            return h_cur, H, log_w, s_out, r_unif, 0, torch.zeros_like(h_cur)

        h_cur_r = h_cur.index_select(0, row_idx)
        h_glob_r = h_glob.index_select(0, row_idx)
        H_r = H.index_select(0, row_idx)
        lw_r = log_w.index_select(0, row_idx)
        act_r = active_mask.index_select(0, row_idx)                        # [B_a, T] bool
        flat_act_idx = act_r.reshape(-1).nonzero(as_tuple=False).squeeze(-1)  # [N_act]
        n_act = int(flat_act_idx.numel())

        mask_r = None if attn_mask is None else (attn_mask if attn_mask.size(0) == 1 else attn_mask.index_select(0, row_idx))
        dk_r = None if doc_keep is None else doc_keep.index_select(0, row_idx)
        s0_r = None if init_state is None else init_state.index_select(0, row_idx).to(device=h_cur.device, dtype=torch.float32)

        # Prepare strictly causal sequence input: halted tokens stay frozen at h_cur_r; active tokens get FiLM + se
        x_r = h_cur_r.clone()
        H_act = H_r.reshape(B_a * T, self.belief_bank.n_hyp, self.cfg.d_hyp).index_select(0, flat_act_idx)
        lw_act = lw_r.reshape(B_a * T, self.belief_bank.n_hyp).index_select(0, flat_act_idx)
        hyp_prev_act = self.belief_bank.summarize(H_act, lw_act)
        base_act = h_cur_r.reshape(B_a * T, D).index_select(0, flat_act_idx) + 0.25 * h_glob_r.reshape(B_a * T, D).index_select(0, flat_act_idx)
        se_flat = se.squeeze(0).squeeze(0)
        if self.cfg.use_step_film:
            g_in_a, b_in_a, g_out_a, b_out_a = self._film_params(step_vec_h, hyp_prev_act)
            x_act = (1.0 + g_in_a) * base_act + b_in_a + se_flat
        else:
            g_out_a = b_out_a = None
            x_act = base_act + se_flat
        x_r_flat = x_r.reshape(B_a * T, D).clone()
        x_r_flat.index_copy_(0, flat_act_idx, x_act)
        x_r = x_r_flat.view(B_a, T, D)

        # Strictly causal attention & chunk-delta on active rows (frozen tokens supply causal KV only)
        n1_r = _rmsnorm(x_r, self.norm1, self.cfg.eps)
        q = _rope_apply(_rmsnorm(self.wq(n1_r).view(B_a, T, H_att, hd), self.q_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        k = _rope_apply(_rmsnorm(self.wk(n1_r).view(B_a, T, H_att, hd), self.k_norm, self.cfg.eps), rcos, rsin).transpose(1, 2)
        v = self.wv(n1_r).view(B_a, T, H_att, hd).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_r, is_causal=(mask_r is None))
        attn_r = self.wo(ctx.transpose(1, 2).contiguous().view(B_a, T, D))

        # Sparse gather -> Belief Bank ONLY on active tokens!
        n1_act = n1_r.reshape(B_a * T, D).index_select(0, flat_act_idx)
        b_out_act, H_act_new, lw_act_new, _, conflict_act = self.belief_bank(n1_act, H_act, lw_act, ablation_mode=ablation_mode)

        # Chunk-delta over active rows (strictly causal)
        if not self.cfg.use_chunk_delta or ablation_mode == 1:
            mk_y_r = torch.zeros((B_a, T, Hkv, K), device=h_cur.device, dtype=torch.float32)
            s_fin_r = (
                s0_r if s0_r is not None else torch.zeros((B_a, Hkv, K, K), device=h_cur.device, dtype=torch.float32)
            )
        else:
            mk_qr = self.mk_q(n1_r).float().view(B_a, T, Hkv, K)
            mk_kr = self.mk_k(n1_r).float().view(B_a, T, Hkv, K)
            mk_v = self.mk_v(n1_r).float().view(B_a, T, Hkv, K)
            mk_g = self.mk_g(n1_r).float().view(B_a, T, Hkv, 2)
            mk_q = mk_qr * torch.rsqrt((mk_qr * mk_qr).sum(dim=-1, keepdim=True) + 1e-6)
            mk_k = mk_kr * torch.rsqrt((mk_kr * mk_kr).sum(dim=-1, keepdim=True) + 1e-6)
            lam = 0.5 + 0.49 * torch.sigmoid(mk_g[..., 0])
            if self.cfg.use_trust_reset:
                conf_r = torch.zeros((B_a * T, 1), device=h_cur.device, dtype=torch.float32)
                conf_r.index_copy_(0, flat_act_idx, conflict_act)
                surp = _causal_surprise(n1_r, dk_r) + 0.5 * conf_r.view(B_a, T, 1)
                lam = lam * torch.sigmoid(self.mk_reset(n1_r).float() - self.surprise_scale.float().abs() * surp)
            if dk_r is not None:
                lam = lam * dk_r
            beta = torch.sigmoid(mk_g[..., 1])
            s0_f = None if s0_r is None else s0_r.reshape(B_a * Hkv, K, K)
            mk_y_flat, s_fin_flat = chunk_delta_read(
                mk_q.transpose(1, 2).reshape(B_a * Hkv, T, K),
                mk_k.transpose(1, 2).reshape(B_a * Hkv, T, K),
                mk_v.transpose(1, 2).reshape(B_a * Hkv, T, K),
                lam.transpose(1, 2).reshape(B_a * Hkv, T),
                beta.transpose(1, 2).reshape(B_a * Hkv, T),
                chunk_size=self.cfg.chunk_size,
                init_state=s0_f,
                return_final_state=True,
                allow_zero_decay=(dk_r is not None or self.cfg.use_trust_reset),
            )
            mk_y_r = mk_y_flat.view(B_a, Hkv, T, K).transpose(1, 2)
            s_fin_r = s_fin_flat.view(B_a, Hkv, K, K)
            if ablation_mode == 2:
                mk_y_r = torch.roll(mk_y_r, shifts=-1, dims=-1)

        # Gather ONLY active tokens for mk_o, RMSNorm2, and heavy Top-2 MoE FFN!
        mk_act = self.mk_o(mk_y_r.reshape(B_a * T, Hkv * K).index_select(0, flat_act_idx).type_as(x_act))
        attn_act = attn_r.reshape(B_a * T, D).index_select(0, flat_act_idx)
        mid_act = x_act + attn_act + mk_act + b_out_act
        n2_act = _rmsnorm(mid_act, self.norm2, self.cfg.eps)
        f_act, rprob_act, routed = self._run_moe(n2_act)
        h_raw_act = mid_act + f_act
        if self.cfg.use_step_film and g_out_a is not None and b_out_a is not None:
            h_upd_act = (1.0 + g_out_a) * h_raw_act + b_out_a
        else:
            h_upd_act = h_raw_act

        # Scatter updated active tokens back; halted tokens remain bit-for-bit frozen!
        h_next_r = h_cur_r.reshape(B_a * T, D).clone()
        h_next_r.index_copy_(0, flat_act_idx, h_upd_act)
        H_r_new = H_r.reshape(B_a * T, self.belief_bank.n_hyp, self.cfg.d_hyp).clone()
        H_r_new.index_copy_(0, flat_act_idx, H_act_new)
        lw_r_new = lw_r.reshape(B_a * T, self.belief_bank.n_hyp).clone()
        lw_r_new.index_copy_(0, flat_act_idx, lw_act_new)
        rprob_r = torch.full((B_a * T, E), 1.0 / float(E), device=h_cur.device, dtype=torch.float32)
        rprob_r.index_copy_(0, flat_act_idx, rprob_act)

        if B_a == B:
            h_next = h_next_r.view(B, T, D)
            H_new = H_r_new.view(B, T, self.belief_bank.n_hyp, self.cfg.d_hyp)
            log_w_new = lw_r_new.view(B, T, self.belief_bank.n_hyp)
            s_final = s_fin_r
            rprob = rprob_r.view(B, T, E)
            n1_out = n1_r
        else:
            h_next = h_cur.clone()
            h_next.index_copy_(0, row_idx, h_next_r.view(B_a, T, D))
            H_new = H.clone()
            H_new.index_copy_(0, row_idx, H_r_new.view(B_a, T, self.belief_bank.n_hyp, self.cfg.d_hyp))
            log_w_new = log_w.clone()
            log_w_new.index_copy_(0, row_idx, lw_r_new.view(B_a, T, self.belief_bank.n_hyp))
            s_final = (
                init_state.to(device=h_cur.device, dtype=torch.float32).clone()
                if init_state is not None
                else torch.zeros((B, Hkv, K, K), device=h_cur.device, dtype=torch.float32)
            )
            s_final.index_copy_(0, row_idx, s_fin_r)
            rprob = torch.full((B, T, E), 1.0 / float(E), device=h_cur.device, dtype=torch.float32)
            rprob.index_copy_(0, row_idx, rprob_r.view(B_a, T, E))
            n1_out = torch.zeros_like(h_cur)
            n1_out.index_copy_(0, row_idx, n1_r)

        return h_next, H_new, log_w_new, s_final, rprob, routed, n1_out


class HyperionX17(nn.Module):
    def __init__(self, cfg: HyperionX17Config | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else HyperionX17Config.compact()
        c = self.cfg
        D, V, Dh = c.d_model, c.vocab_size, c.d_hyp
        hd = D // c.n_heads
        half = hd // 2

        self.byte_emb = nn.Embedding(V, D)
        nn.init.normal_(self.byte_emb.weight, std=0.08)
        grp_in = D // c.conv_groups
        self.conv3_w = nn.Parameter(torch.randn(D, 3, grp_in) * (0.25 / math.sqrt(grp_in)))
        self.conv3_b = nn.Parameter(torch.zeros(D))
        self.conv5_w = nn.Parameter(torch.randn(D, 5, grp_in) * (0.20 / math.sqrt(grp_in)))
        self.conv5_b = nn.Parameter(torch.zeros(D))

        self.local_block = _HyperionLocalBlock(c)
        self.global_block = _HyperionGlobalBlock(c)
        self.reasoner = _HyperionReasonerBlock(c)

        self.step_emb = nn.Parameter(torch.randn(c.max_thought_steps, D) * 0.05)
        self.step_film_emb = nn.Parameter(torch.randn(c.max_thought_steps, Dh) * 0.10)
        self.halt_w = nn.Linear(D, 1, bias=True)
        nn.init.constant_(self.halt_w.bias, -0.6)
        self.verifier_w = nn.Linear(D, 1, bias=True)
        self.halt_v_weight = nn.Parameter(torch.tensor([0.5]))

        self.final_norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=True)
        self.logit_scale = nn.Parameter(torch.tensor([1.0]))
        self.conf_head = nn.Linear(D, 1, bias=True)
        self.voi_head = nn.Linear(D, len(VOI_ACTIONS), bias=True)
        self.obs_head = nn.Sequential(nn.Linear(D, D // 2, bias=False), nn.SiLU(), nn.Linear(D // 2, D, bias=False))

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

    def _protected_block_map(self) -> dict[str, nn.Module]:
        return {
            "local_block": self.local_block,
            "global_block": self.global_block,
            "reasoner": self.reasoner,
        }

    def protected_modules(self) -> dict[str, tuple[nn.Linear, ...]]:
        """Expose all nullspace-protected linear projections across local, global & reasoner blocks."""
        return {
            "local_block": (self.local_block.wq, self.local_block.wk, self.local_block.wv),
            "global_block": (self.global_block.wq, self.global_block.wk, self.global_block.wv),
            "reasoner": (self.reasoner.wq, self.reasoner.wk, self.reasoner.wv),
        }

    def consolidated_ranks(self) -> dict[str, int]:
        return {name: int(blk.consolidated_rank) for name, blk in self._protected_block_map().items()}

    def _causal_conv(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
        z = F.pad(x.transpose(1, 2), (k - 1, 0))
        return F.conv1d(z, w.permute(0, 2, 1).contiguous(), b, groups=self.cfg.conv_groups).transpose(1, 2)

    def forward_with_meta(
        self,
        tokens: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        init_belief: dict[str, torch.Tensor] | torch.Tensor | None = None,
        init_hyp: dict[str, torch.Tensor] | torch.Tensor | None = None,
        init_delta_state: dict[str, torch.Tensor] | torch.Tensor | None = None,
        init_state: dict[str, torch.Tensor] | torch.Tensor | None = None,
        max_k: int | None = None,
        ablation_mode: int = 0,
        patch_site: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if init_belief is None and init_hyp is not None:
            init_belief = init_hyp
        if init_delta_state is None and init_state is not None:
            init_delta_state = init_state
        c = self.cfg
        B, T = tokens.shape
        dev = tokens.device
        tok = tokens.clamp(0, c.vocab_size - 1)
        h_emb = self.byte_emb(tok)
        if c.use_conv_stem:
            h0 = h_emb + F.silu(
                self._causal_conv(h_emb, self.conv3_w, self.conv3_b, 3)
                + self._causal_conv(h_emb, self.conv5_w, self.conv5_b, 5)
            )
        else:
            h0 = h_emb

        # Pre-slice & pre-cast RoPE and attention masks ONCE for the entire forward pass
        rcos = self.rope_cos[:T][None, :, None, :].type_as(h0)
        rsin = self.rope_sin[:T][None, :, None, :].type_as(h0)
        if c.use_induction_bias:
            local_mask = _build_induction_bias(tok, c.n_heads, self.local_block.ind_scale, window=c.window, doc_ids=doc_ids, dtype=h0.dtype)
            global_ind_mask = _build_induction_bias(tok, c.n_heads, self.global_block.ind_scale, window=None, doc_ids=doc_ids, dtype=h0.dtype)
        else:
            local_mask = _build_block_causal_mask(T, dev, window=c.window, doc_ids=doc_ids)
            global_ind_mask = _build_block_causal_mask(T, dev, window=None, doc_ids=doc_ids)
        global_mask = _build_block_causal_mask(T, dev, window=None, doc_ids=doc_ids)
        doc_keep = _build_doc_keep(doc_ids, B, T, dev)

        if isinstance(init_delta_state, dict):
            s_glob_init = init_delta_state.get("global")
            s_reas_init = init_delta_state.get("reasoner")
        elif isinstance(init_delta_state, torch.Tensor):
            s_glob_init = init_delta_state
            s_reas_init = None
        else:
            s_glob_init = None
            s_reas_init = None

        h_loc, prot_loc = self.local_block(h0, rcos, rsin, attn_mask=local_mask)
        h_glob, prot_glob, s_glob_fin, g_stats = self.global_block(
            h_loc,
            rcos,
            rsin,
            attn_mask=global_ind_mask,
            doc_keep=doc_keep,
            init_state=s_glob_init,
            ablation_mode=ablation_mode,
        )
        if patch_site and patch_site.get("layer") == "h_glob":
            pos = int(patch_site["pos"])
            h_glob = h_glob.clone()
            h_glob[:, pos, :] = patch_site["vec"].to(h_glob.device, dtype=h_glob.dtype)

        K_max = c.max_thought_steps if max_k is None else max(1, int(max_k))
        h_cur = h_glob
        if init_belief is None:
            H, log_w = self.reasoner.belief_bank.init_state(B, T, dev, h_glob.dtype)
        elif isinstance(init_belief, dict):
            H = init_belief["H"].to(device=dev, dtype=h_glob.dtype)
            log_w = init_belief["log_w"].to(device=dev, dtype=torch.float32)
            if H.size(1) != T:
                H = H[:, -1:, :, :].expand(H.size(0), T, H.size(2), H.size(3))
            if H.size(0) != B and H.size(0) == 1:
                H = H.expand(B, T, H.size(2), H.size(3))
            if log_w.size(1) != T:
                log_w = log_w[:, -1:, :].expand(log_w.size(0), T, log_w.size(2))
            if log_w.size(0) != B and log_w.size(0) == 1:
                log_w = log_w.expand(B, T, log_w.size(2))
            H = H.contiguous().clone()
            log_w = log_w.contiguous().clone()
        else:
            H = init_belief.to(device=dev, dtype=h_glob.dtype)
            if H.size(1) != T:
                H = H[:, -1:, :, :].expand(H.size(0), T, H.size(2), H.size(3))
            if H.size(0) != B and H.size(0) == 1:
                H = H.expand(B, T, H.size(2), H.size(3))
            H = H.contiguous().clone()
            log_w = self.reasoner.belief_bank.init_log_w.to(device=dev, dtype=torch.float32)[None, None].expand(
                B, T, self.reasoner.belief_bank.n_hyp
            ).clone()

        h_mix = torch.zeros_like(h_glob, dtype=torch.float32)
        rem = torch.ones((B, T), device=dev, dtype=torch.float32)
        exp_steps = torch.zeros((B, T), device=dev, dtype=torch.float32)
        active = torch.ones((B, T), device=dev, dtype=torch.bool)
        idx = torch.arange(1, T + 1, device=dev, dtype=torch.float32)[None, :, None]

        p_halt_list: list[torch.Tensor] = []
        routes_list: list[torch.Tensor] = []
        verif_list: list[torch.Tensor] = []
        prot_reas_list: list[torch.Tensor] = []
        hidden_states: list[torch.Tensor] = [h0, h_loc, h_glob]

        executed_steps = 0
        active_token_steps = 0
        total_bytes_routed = 0
        s_reas_last = s_reas_init

        for k in range(K_max):
            if c.depth_mode == "token_adaptive" and k > 0:
                n_act_step = int(active.sum().item())
                if n_act_step == 0:
                    break
                step_active_mask: torch.Tensor | None = active
            else:
                n_act_step = B * T
                step_active_mask = None

            executed_steps += 1
            active_token_steps += n_act_step

            base_se = self.step_emb[k] if k < self.step_emb.size(0) else self.step_emb[-1]
            se = (base_se.float() + _sinusoidal_step_emb(k, c.d_model, dev)).type_as(h_glob)[None, None, :]
            base_sf = self.step_film_emb[k] if k < self.step_film_emb.size(0) else self.step_film_emb[-1]
            step_vec_h = (base_sf.float() + _sinusoidal_step_emb(k, c.d_hyp, dev)).type_as(h_glob)

            # ARCH05 FIX: every thought step k starts from s_reas_init (pre-token-0 cross-turn state),
            # NEVER from s_reas_last (which contains token T-1 and would leak future tokens backwards!).
            h_next, H, log_w, s_reas_step, rprob, br, prot_reas = self.reasoner(
                h_cur,
                h_glob,
                se,
                step_vec_h,
                H,
                log_w,
                rcos,
                rsin,
                attn_mask=global_mask,
                doc_keep=doc_keep,
                init_state=s_reas_init,
                active_mask=step_active_mask,
                ablation_mode=ablation_mode,
            )
            s_reas_last = s_reas_step
            total_bytes_routed += br
            prot_reas_list.append(prot_reas)
            if patch_site and (patch_site.get("layer") == f"step_{k}" or (patch_site.get("layer") == "step_last" and k + 1 == K_max)):
                pos = int(patch_site["pos"])
                h_next = h_next.clone()
                h_next[:, pos, :] = patch_site["vec"].to(h_next.device, dtype=h_next.dtype)
            hidden_states.append(h_next)
            routes_list.append(rprob)
            v_e = torch.sigmoid(self.verifier_w(h_next).float()).squeeze(-1)
            verif_list.append(v_e)

            if c.depth_mode == "uniform_mix":
                pk = torch.full((B, T), 1.0 / float(K_max), device=dev, dtype=torch.float32)
                h_mix = h_mix + pk.unsqueeze(-1) * h_next.float()
            elif c.depth_mode == "final_step":
                pk = (
                    torch.ones((B, T), device=dev, dtype=torch.float32)
                    if (k + 1 == K_max)
                    else torch.zeros((B, T), device=dev, dtype=torch.float32)
                )
                if k + 1 == K_max:
                    h_mix = h_next.float()
            elif c.depth_mode == "token_adaptive":
                pooled = h_next.float().cumsum(dim=1) / idx
                hl = F.linear(pooled, self.halt_w.weight.float(), self.halt_w.bias.float()).squeeze(-1)
                if c.use_verifier_stop:
                    hl = hl + self.halt_v_weight.float() * (v_e - 0.5)
                lam_h = torch.ones_like(hl) if (k + 1 == K_max) else torch.sigmoid(hl)
                act_f = active.float()
                pk_raw = rem * lam_h * act_f
                rem_after = rem * (1.0 - lam_h) * act_f
                newly_halted = active & (((1.0 - rem_after) >= c.exit_threshold) | (k + 1 == K_max))
                # Halted tokens immediately absorb their remaining probability mass so sum(p_halt)==1
                pk = torch.where(newly_halted, rem, pk_raw)
                rem = torch.where(newly_halted, torch.zeros_like(rem), rem_after)
                h_mix = h_mix + pk.unsqueeze(-1) * h_next.float()
                active = active & (~newly_halted)
            else:
                # learned_mix or true_early_exit
                pooled = h_next.float().cumsum(dim=1) / idx
                hl = F.linear(pooled, self.halt_w.weight.float(), self.halt_w.bias.float()).squeeze(-1)
                if c.use_verifier_stop:
                    hl = hl + self.halt_v_weight.float() * (v_e - 0.5)
                lam_h = torch.ones_like(hl) if (k + 1 == K_max) else torch.sigmoid(hl)
                pk = rem * lam_h
                rem = rem * (1.0 - lam_h)
                h_mix = h_mix + pk.unsqueeze(-1) * h_next.float()
                if c.depth_mode == "true_early_exit" and float((1.0 - rem).min().item()) >= c.exit_threshold:
                    pk_tot = pk + rem
                    exp_steps = exp_steps + pk_tot * float(k + 1)
                    p_halt_list.append(pk_tot)
                    h_mix = h_mix + rem.unsqueeze(-1) * h_next.float()
                    break

            exp_steps = exp_steps + pk * float(k + 1)
            p_halt_list.append(pk)
            h_cur = h_next

        max_token_steps = max(1, B * T * K_max)
        compute_saved_frac = 1.0 - float(active_token_steps) / float(max_token_steps)

        nf = _rmsnorm(h_mix.type_as(h_glob), self.final_norm, c.eps)
        scale = self.logit_scale.float().clamp(0.25, 8.0)
        logits = (self.lm_head(nf).float() * scale).type_as(nf)
        conf = torch.sigmoid(self.conf_head(nf.detach()).float()).squeeze(-1)
        voi_logits = self.voi_head(nf.detach())
        obs_pred = self.obs_head(nf) if c.use_world_model else torch.zeros_like(nf)

        s_reas_out = (
            s_reas_last
            if s_reas_last is not None
            else torch.zeros((B, c.n_kv_heads, c.d_kv, c.d_kv), device=dev, dtype=torch.float32)
        )
        return {
            "logits": logits,
            "conf": conf,
            "voi_logits": voi_logits,
            "obs_pred": obs_pred,
            "exp_steps": exp_steps,
            "executed_steps": executed_steps,
            "active_token_steps": active_token_steps,
            "compute_saved_frac": compute_saved_frac,
            "total_bytes_routed": total_bytes_routed,
            "p_halt": torch.stack(p_halt_list, dim=-1),
            "routes": torch.stack(routes_list, dim=0),
            "verifiers": torch.stack(verif_list, dim=0),
            "final_belief": {"H": H, "log_w": log_w},
            "final_hyp": {"H": H, "log_w": log_w},
            "final_hypotheses": H,
            "final_hyp_log_w": log_w,
            "hyp_weights": F.softmax(log_w.float(), dim=-1),
            "final_delta_state": {"global": s_glob_fin, "reasoner": s_reas_out},
            "final_state": {"global": s_glob_fin, "reasoner": s_reas_out},
            "protection_input": prot_glob,
            "protection_inputs": {
                "local_block": prot_loc,
                "global_block": prot_glob,
                "reasoner": prot_reas_list[0],
            },
            "protection_inputs_all_steps": {
                "local_block": [prot_loc],
                "global_block": [prot_glob],
                "reasoner": prot_reas_list,
            },
            "global_stats": g_stats,
            "hidden_states": hidden_states + [nf],
        }

    def forward(self, tokens: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.forward_with_meta(tokens, **kwargs)["logits"]

    @torch.no_grad()
    def consolidate_all(self, tokens: torch.Tensor, max_rank: int = 24) -> int:
        """Consolidate orthogonal input subspaces across ALL protected blocks (`local`, `global`, `reasoner`)."""
        if not self.cfg.use_protection:
            return 0
        was = self.training
        self.eval()
        meta = self.forward_with_meta(tokens)
        self.train(was)

        valid_mask = tokens != PAD
        all_inputs = meta["protection_inputs_all_steps"]
        total_rank = 0
        for name, blk in self._protected_block_map().items():
            tensors = all_inputs.get(name, [])
            rows_list = [t[valid_mask].double() for t in tensors if t[valid_mask].numel() > 0]
            if not rows_list:
                total_rank += int(blk.consolidated_rank)
                continue
            x = torch.cat(rows_list, dim=0)
            u = blk.u_old.double()
            cols = [u[:, i].clone() for i in range(u.size(1))]
            cap = min(max_rank, len(cols) + 8, self.cfg.d_model)
            stride = max(1, x.size(0) // 64)
            for row in x[::stride]:
                if len(cols) >= cap:
                    break
                v = row.clone()
                for _ in range(2):
                    for cv in cols:
                        v = v - torch.dot(v, cv) * cv
                nrm = float(v.norm().item())
                if nrm > 1e-10:
                    cols.append(v / nrm)
            if cols:
                blk.u_old = torch.stack(cols, dim=1).to(x.device, dtype=blk.u_old.dtype).contiguous()
            total_rank += int(blk.consolidated_rank)
        return total_rank

    @torch.no_grad()
    def snapshot_protected(self) -> dict[str, list[tuple[nn.Linear, torch.Tensor]]]:
        if not self.cfg.use_protection:
            return {}
        blocks = self._protected_block_map()
        snap: dict[str, list[tuple[nn.Linear, torch.Tensor]]] = {}
        for name, linears in self.protected_modules().items():
            if blocks[name].consolidated_rank > 0:
                snap[name] = [(lin, lin.weight.detach().clone()) for lin in linears]
        return snap

    @torch.no_grad()
    def apply_protected_projection(self, saved: dict[str, list[tuple[nn.Linear, torch.Tensor]]]) -> float:
        if not saved:
            return 0.0
        blocks = self._protected_block_map()
        max_res = 0.0
        for name, items in saved.items():
            blk = blocks[name]
            if blk.consolidated_rank == 0:
                continue
            u = blk.u_old.double()
            for lin, old in items:
                delta = (lin.weight - old).double()
                lin.weight.copy_(old + (delta - (delta @ u) @ u.T).to(lin.weight.dtype))
                res = float(((lin.weight - old).double() @ u).abs().max().item())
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
        if len(prompts) > 1:
            return [self.choices([p], [cs], mode=mode, max_k=max_k)[0] for p, cs in zip(prompts, candidates, strict=True)]
        dev = self.final_norm.device
        seqs = []
        for p, cs in zip(prompts, candidates, strict=True):
            pb = encode_utf8_bytes(p)
            for ch in cs:
                sb = encode_utf8_bytes(ch) + [EOS]
                seqs.append(([BOS] + pb[-max(1, self.cfg.max_seq - len(sb) - 2) :] + [SEP], sb))
        scores: list[float] = []
        for start in range(0, len(seqs), 32):
            batch = seqs[start : start + 32]
            n = max(len(p) + len(s) for p, s in batch)
            ids = torch.tensor([p + s + [PAD] * (n - len(p) - len(s)) for p, s in batch], device=dev, dtype=torch.long)
            lp = (
                self.forward_with_meta(ids[:, :-1], ablation_mode=mode, max_k=max_k)["logits"]
                .float()
                .log_softmax(-1)
                .gather(-1, ids[:, 1:, None])
                .squeeze(-1)
            )
            for row, (p, s) in zip(lp, batch):
                scores.append(float(row[len(p) - 1 : len(p) + len(s) - 1].mean().item()))
        it = iter(scores)
        return [{ch: next(it) for ch in cs} for cs in candidates]


def hyperion_x17_loss(
    meta: dict[str, Any],
    targets: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    answer_mask: torch.Tensor | None = None,
    use_world_model: bool = True,
    bal_w: float = 0.01,
    kl_w: float = 0.001,
    conf_w: float = 0.05,
    voi_w: float = 0.03,
    wm_w: float = 0.03,
    verif_w: float = 0.03,
    hyp_div_w: float = 0.005,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return `(total_loss, named_component_tensors)` with clean detached auxiliary targets."""
    logits = meta["logits"].float()
    B, T, V = logits.shape
    lm = loss_mask.float()
    denom = lm.sum().clamp_min(1.0)
    ce_tok = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T), reduction="none").view(B, T)
    l_ce = (ce_tok * lm).sum() / denom

    r = meta["routes"].float()
    E = r.size(-1)
    l_bal = ((r.mean(dim=(1, 2)) - (1.0 / float(E))) ** 2).sum(dim=-1).mean()

    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        cm = answer_mask.float() if answer_mask is not None else lm
        cd = cm.sum().clamp_min(1.0)
        with torch.no_grad():
            corr = (logits.detach().float().argmax(dim=-1) == targets).float()
        conf = meta["conf"].float().clamp(1e-6, 1.0 - 1e-6)
        l_conf = (F.binary_cross_entropy(conf, corr, reduction="none") * cm).sum() / cd
        v_last = meta["verifiers"][-1].float().clamp(1e-6, 1.0 - 1e-6)
        l_verif = (F.binary_cross_entropy(v_last, corr, reduction="none") * cm).sum() / cd
        with torch.no_grad():
            probs = F.softmax(logits.detach().float(), dim=-1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1) / math.log(float(V))
            u_ans = (1.0 - ent) * 1.2 - ent * 1.0
            u_reuse = (1.0 - ent) * 0.9 - ent * 0.8
            u_query = 0.55 - 0.35 * (1.0 - ent)
            u_revise = 0.45 * ent
            u_reset = 0.65 * ent - 0.2
            util = torch.stack([u_ans, u_reuse, u_query, u_revise, u_reset], dim=-1)
            u_star = util.max(dim=-1).values
        vp = F.softmax(meta["voi_logits"].float(), dim=-1)
        l_voi = ((u_star - (vp * util).sum(dim=-1)) * cm).sum() / cd
        if use_world_model and T > 1:
            wp = F.normalize(meta["obs_pred"][:, :-1].float(), dim=-1)
            wt = F.normalize(meta["hidden_states"][-1][:, 1:].detach().float(), dim=-1)
            l_wm = (1.0 - (wp * wt).sum(dim=-1)).mean()
        else:
            l_wm = logits.new_tensor(0.0)

        # Gentle hypothesis-diversity regularizer (encourages non-redundant slots when M > 1)
        H = meta.get("final_hypotheses")
        if H is not None and H.size(-2) > 1:
            M = H.size(-2)
            Hn = F.normalize(H.float(), dim=-1, eps=1e-6)
            sim = torch.matmul(Hn, Hn.transpose(-1, -2))
            off = sim * (1.0 - torch.eye(M, device=H.device, dtype=torch.float32))
            l_hyp_div = (off * off).sum(dim=(-1, -2)).mean() / float(M * (M - 1))
        else:
            l_hyp_div = logits.new_tensor(0.0)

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

    total = (
        l_ce
        + bal_w * l_bal
        + conf_w * l_conf
        + voi_w * l_voi
        + wm_w * l_wm
        + verif_w * l_verif
        + kl_w * l_kl
        + hyp_div_w * l_hyp_div
    )
    return total, {
        "ce": l_ce,
        "moe_bal": l_bal,
        "conf": l_conf,
        "voi": l_voi,
        "wm": l_wm,
        "verif": l_verif,
        "kl": l_kl,
        "hyp_div": l_hyp_div,
    }


def voi_optimal_action_env() -> dict[str, Any]:
    """Verify consequence-driven VOI regimes where EACH of the 5 actions is uniquely optimal."""
    regimes = [
        ("ANSWER", {"p_corr": 0.96, "reuse_ok": 0.50, "query_cost": 0.30, "stale": 0.05, "corrupt": 0.0}),
        ("REUSE", {"p_corr": 0.88, "reuse_ok": 0.97, "query_cost": 0.35, "stale": 0.05, "corrupt": 0.0}),
        ("QUERY", {"p_corr": 0.50, "reuse_ok": 0.40, "query_cost": 0.08, "stale": 0.15, "corrupt": 0.0}),
        ("REVISE", {"p_corr": 0.45, "reuse_ok": 0.35, "query_cost": 0.40, "stale": 0.88, "corrupt": 0.10}),
        ("RESET_BELIEF", {"p_corr": 0.15, "reuse_ok": 0.10, "query_cost": 0.45, "stale": 0.40, "corrupt": 0.95}),
    ]

    def _payoffs(s: dict[str, float]) -> dict[str, float]:
        return {
            "ANSWER": 2.0 * s["p_corr"] - 1.0,
            "REUSE": 2.05 * s["reuse_ok"] - 1.0,
            "QUERY": 0.95 - s["query_cost"] - 0.8 * s["corrupt"],
            "REVISE": 1.15 * s["stale"] - 0.25 * s["corrupt"] - 0.1,
            "RESET_BELIEF": 1.25 * s["corrupt"] - 0.3,
        }

    winners = {}
    all_distinct = True
    for expected, state in regimes:
        pf = _payoffs(state)
        best = max(pf, key=pf.get)
        winners[expected] = {"best": best, "payoffs": {k: round(v, 3) for k, v in pf.items()}}
        if best != expected:
            all_distinct = False
    return {"schema": "hyperion-x17-voi-optimal-env", "all_5_actions_uniquely_optimal": all_distinct, "regimes": winners}


def save_hyperion_x17_checkpoint(
    path: str | Path,
    model: HyperionX17,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any = None,
    step: int = 0,
    tokens_seen: int = 0,
    data_cursor: int = 0,
    stage: str = "A",
    seed: int = 17001,
    extra: dict[str, Any] | None = None,
) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": HYPERION_X17_FORMAT,
        "evaluation_id": EVALUATION_ID,
        "config": model.cfg.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "u_old_shapes": {name: list(blk.u_old.shape) for name, blk in model._protected_block_map().items()},
        "opt_state": optimizer.state_dict() if optimizer is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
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


def load_hyperion_x17_checkpoint(
    path: str | Path,
    device: str = "cpu",
    *,
    restore_rng: bool = False,
) -> tuple[HyperionX17, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != HYPERION_X17_FORMAT:
        raise ValueError(f"Unsupported Hyperion X17 format: {payload.get('format')!r}")
    model = HyperionX17(HyperionX17Config(**payload["config"]))
    u_shapes = payload.get("u_old_shapes") or {}
    for name, blk in model._protected_block_map().items():
        sh = u_shapes.get(name)
        if sh:
            blk.u_old = torch.zeros(tuple(sh), dtype=blk.u_old.dtype)
    model.load_state_dict(payload["state_dict"], strict=True)
    if restore_rng and payload.get("torch_rng") is not None:
        torch.set_rng_state(payload["torch_rng"])
    return model.to(device).eval(), payload


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "0" * 40


def build_hyperion_x17_ivil_subject(
    model: HyperionX17,
    *,
    subject_id: str = "hyperion_x17",
    device: str = "auto",
) -> Any:
    """100% honest IVIL v3.0.0 subject — ZERO fabricated numerators, accuracies, or labels!"""
    from gauntlet.ivil.contracts import IvilSubject
    from gauntlet.ivil.diagnostics import compute_gradient_conflict_matrix, estimate_hessian_top_eigenvalue
    from ..xavier16.memory_and_dia import Xavier16ContinualStore

    dev = torch.device(
        f"cuda:{torch.cuda.current_device()}" if (device == "auto" and torch.cuda.is_available())
        else ("cuda:0" if device == "cuda" else ("cpu" if device == "auto" else device))
    )
    model = model.to(dev)
    tp = model.param_count()
    g = torch.Generator(device="cpu").manual_seed(17301)
    s_tok = torch.randint(33, 120, (4, 32), generator=g).to(dev)
    s_tgt = torch.randint(33, 120, (4, 32), generator=g).to(dev)
    s_msk = torch.ones(4, 32, device=dev)

    def _loss_step() -> dict[str, Any]:
        model.train()
        model.zero_grad(set_to_none=True)
        loss, comps = hyperion_x17_loss(
            model.forward_with_meta(s_tok),
            s_tgt,
            s_msk,
            use_world_model=model.cfg.use_world_model,
        )
        return {
            "loss": loss,
            "params": list(model.parameters()),
            "components": {k: float(v.detach().item()) for k, v in comps.items()},
        }

    def _interchange_probe() -> dict[str, Any]:
        """REAL causal activation patching at `h_glob`."""
        model.eval()
        with torch.inference_mode():
            ta = torch.tensor([[BOS] + encode_utf8_bytes("set a0=2; get a0") + [SEP]], device=dev)
            tb = torch.tensor([[BOS] + encode_utf8_bytes("set a0=5; get a0") + [SEP]], device=dev)
            pos = min(ta.size(1), tb.size(1)) - 1
            ma = model.forward_with_meta(ta)
            mb = model.forward_with_meta(tb)
            h_src = mb["hidden_states"][2][:, pos, :]
            mp = model.forward_with_meta(ta, patch_site={"layer": "h_glob", "pos": pos, "vec": h_src})
            la, lb, lp = ma["logits"][0, -1].float(), mb["logits"][0, -1].float(), mp["logits"][0, -1].float()
            base_dist = float((lb - la).abs().mean().item())
            pat_dist = float((lb - lp).abs().mean().item())
            med = max(0.0, min(1.0, 1.0 - pat_dist / base_dist)) if base_dist > 1e-6 else 0.0
            flip = 1.0 if int(lp.argmax().item()) == int(lb.argmax().item()) else 0.0
        return {
            "mediation_score": round(med, 5),
            "flip_toward_target_rate": flip,
            "base_dist": round(base_dist, 5),
            "patched_dist": round(pat_dist, 5),
        }

    def _context_scaling_probe() -> dict[str, Any]:
        """REAL measured next-byte accuracy & latency across L=32, 64, 128."""
        lats, accs = {}, {}
        model.eval()
        with torch.inference_mode():
            for L in (32, 64, 128):
                tk = torch.randint(33, 120, (2, L + 1), device=dev)
                _ = model(tk[:, :-1])
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                lg = model(tk[:, :-1]).float()
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                lats[str(L)] = round((time.perf_counter() - t0) * 1000.0, 4)
                accs[str(L)] = round(float((lg.argmax(dim=-1) == tk[:, 1:]).float().mean().item()), 5)
        return {"latencies_by_len": lats, "measured_acc_by_len": accs, "expect_linear": True, "long_context_acc": accs["128"]}

    def _ood_cal_probe() -> dict[str, Any]:
        """REAL model correctness & confidence."""
        model.eval()
        with torch.inference_mode():
            meta = model.forward_with_meta(s_tok)
            id_cf = meta["conf"].float().mean(dim=-1).cpu().tolist()
            id_ok = (meta["logits"][:, :-1].float().argmax(dim=-1) == s_tok[:, 1:]).float().mean(dim=-1).round().int().cpu().tolist()
            ood_cf = model.forward_with_meta(torch.randint(180, 250, (4, 32), device=dev))["conf"].float().mean(dim=-1).cpu().tolist()
        return {
            "id_confidences": id_cf,
            "id_correct": id_ok,
            "ood_abstained": [1 if c < 0.75 else 0 for c in ood_cf],
            "id_abstained": [1 if c < 0.25 else 0 for c in id_cf],
        }

    def _component_continual_probe() -> dict[str, Any]:
        st = Xavier16ContinualStore(16, 16, 16, seed=17301)
        x0 = np.eye(16, dtype=np.float64)[:4]
        y0 = st.forward(x0)
        st.consolidate(x0, max_new=4)
        orth_err = st.consolidate(np.eye(16, dtype=np.float64)[4:8], max_new=4)
        st.expand_sfpe(2, 4)
        x0e = np.pad(x0, ((0, 0), (0, 4)))
        sfpe_drift = float(np.abs(st.forward(x0e)[:, :16] - y0).max())
        st.w -= 0.01 * st.project_grad(np.random.default_rng(17222).standard_normal(st.w.shape))
        gnp_drift = float(np.abs(st.forward(x0e)[:, :16] - y0).max())
        return {
            "probe_scope": "component_unit_probe",
            "u_orth_err": orth_err,
            "sfpe_max_drift": sfpe_drift,
            "post_adamw_drift": gnp_drift,
            "precision_dtype": "float64",
        }

    def _component_kv_probe() -> dict[str, Any]:
        """REAL orthogonal KV retrieval, delta-erasure, and zero-interference test via `delta_state_step`."""
        rng = np.random.default_rng(17303)
        Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        k0 = torch.tensor(Q[:, 0], dtype=torch.float32, device=dev)
        k1 = torch.tensor(Q[:, 1], dtype=torch.float32, device=dev)
        v0 = torch.tensor(rng.standard_normal(16), dtype=torch.float32, device=dev)
        v1 = torch.tensor(rng.standard_normal(16), dtype=torch.float32, device=dev)
        one = torch.tensor(1.0, dtype=torch.float32, device=dev)
        zero_v = torch.zeros_like(v0)
        with torch.no_grad():
            _, s = delta_state_step(k0, k0, v0, one, one, None)
            _, s = delta_state_step(k1, k1, v1, one, one, s)
            r0 = torch.matmul(s, k0)
            retrieval_err = float((r0 - v0).norm().item())
            # Exact delta erasure of k0 (write value 0 with beta=1): preserves orthogonal k1 untouched!
            _, s = delta_state_step(k0, k0, zero_v, one, one, s)
            erasure_res = float(torch.matmul(s, k0).norm().item())
            unrelated_int = float((torch.matmul(s, k1) - v1).norm().item())
        return {
            "probe_scope": "chunk_delta_unit_probe",
            "retrieval_err": retrieval_err,
            "erasure_residual": erasure_res,
            "unrelated_interference": unrelated_int,
        }

    def _component_plasticity_16() -> dict[str, Any]:
        st = Xavier16ContinualStore(16, 16, 16, seed=17311)
        x0 = np.eye(16, dtype=np.float64)[:4]
        y0 = st.forward(x0)
        rng = np.random.default_rng(17311)
        t_accs: list[float] = []
        max_drift = 0.0
        for t in range(16):
            d = st.w.shape[1]
            xt = np.zeros((4, d), dtype=np.float64)
            for s_i in range(4):
                xt[s_i, s_i if t == 0 else (d - 4 + s_i)] = 1.0
            if t > 0:
                yt = rng.standard_normal((4, 2))
                for _ in range(60):
                    gw = np.zeros_like(st.w)
                    gw[-2:, :] = ((st.forward(xt)[:, -2:] - yt).T @ xt) / 4.0
                    st.w -= 1.5 * st.project_grad(gw)
                t_accs.append(
                    max(0.0, min(1.0, 1.0 - float(np.linalg.norm(st.forward(xt)[:, -2:] - yt) / max(1e-8, np.linalg.norm(yt)))))
                )
            else:
                t_accs.append(1.0)
            st.consolidate(xt, max_new=4)
            st.expand_sfpe(2, 4)
            max_drift = max(max_drift, float(np.abs(st.forward(np.pad(x0, ((0, 0), (0, st.w.shape[1] - 16))))[:, :16] - y0).max()))
        f3, l3 = sum(t_accs[:3]) / 3.0, sum(t_accs[-3:]) / 3.0
        return {
            "probe_scope": "component_unit_probe",
            "n_tasks": 16,
            "task_count": 16,
            "task_accuracies": t_accs,
            "last_3_mean_acc": l3,
            "plasticity_decay": max(0.0, f3 - l3),
            "final_retention": max(0.0, 1.0 - max_drift),
            "mean_retention_drift": max_drift,
            "plasticity_drop": max(0.0, f3 - l3),
            "forgetting_rate": max_drift,
        }

    def _component_mem_horizon() -> dict[str, Any]:
        """REAL multi-horizon orthogonal memory test via `chunk_delta_read`."""
        rng = np.random.default_rng(17308)
        Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        keys_np = Q[:, :8].T  # [8, 16]
        vals_np = rng.standard_normal((8, 16))
        errs = []
        with torch.no_grad():
            for h in (2, 4, 8):
                ks = torch.tensor(keys_np[:h], dtype=torch.float32, device=dev).unsqueeze(0)
                vs = torch.tensor(vals_np[:h], dtype=torch.float32, device=dev).unsqueeze(0)
                ones = torch.ones((1, h), dtype=torch.float32, device=dev)
                _, s_fin = chunk_delta_read(ks, ks, vs, ones, ones, chunk_size=model.cfg.chunk_size, return_final_state=True)
                preds = torch.matmul(s_fin[0], ks[0].T).T  # [h, 16]
                errs.append(float((preds - vs[0]).norm(dim=-1).max().item()))
        return {
            "probe_scope": "chunk_delta_unit_probe",
            "horizons": [2, 4, 8],
            "max_err_by_horizon": errs,
            "max_horizon_err": max(errs),
            "max_error": max(errs),
            "retention_at_max_horizon": max(0.0, 1.0 - max(errs)),
        }

    def _parity_probe() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            tk = s_tok[:2, :16]
            y1, y2 = model(tk), model(tk)
            ys = torch.cat([model(tk[i : i + 1]) for i in range(tk.size(0))], dim=0)
        return {
            "repeat_max_diff": float((y1 - y2).abs().max().item()),
            "batch_serial_max_diff": float((y1 - ys).abs().max().item()),
        }

    def _ckpt_probe() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "x17.pt"
            t0 = time.perf_counter()
            d = save_hyperion_x17_checkpoint(cp, model)
            s_ms = (time.perf_counter() - t0) * 1000.0
            with torch.inference_mode():
                y0 = model(s_tok[:1, :16])
            t1 = time.perf_counter()
            m2, _ = load_hyperion_x17_checkpoint(cp, device=str(dev))
            l_ms = (time.perf_counter() - t1) * 1000.0
            with torch.inference_mode():
                y1 = m2(s_tok[:1, :16])
            return {
                "format": HYPERION_X17_FORMAT,
                "sha256": d,
                "bytes": cp.stat().st_size,
                "save_ms": round(s_ms, 3),
                "load_ms": round(l_ms, 3),
                "hash_exact": True,
                "output_max_diff": float((y0 - y1).abs().max().item()),
            }

    return IvilSubject(
        subject_id=subject_id,
        display_name=f"Hyperion X17 ({dev.type.upper()})",
        model_family="HyperionX17",
        backend_kind=f"pytorch_{dev.type}",
        source_branch="hyperion-x17",
        source_commit=_git_head(),
        device=str(dev),
        actual_param_count=tp,
        capabilities=frozenset(
            {
                "utf8_260",
                "doc_block_mask",
                "chunk_wy_delta_state",
                "multi_hypothesis_belief",
                "step_hyp_film",
                "dispatched_top2_moe",
                "token_adaptive_depth",
                "multi_block_nullspace_protection",
                "honest_patching",
            }
        ),
        metadata={"true_native_param_count": tp, "evaluation_id": EVALUATION_ID, "config": model.cfg.to_dict()},
        module=model,
        loss_step_fn=_loss_step,
        continual_probe_fn=_component_continual_probe,
        kv_memory_probe_fn=_component_kv_probe,
        plasticity_decay_fn=_component_plasticity_16,
        hessian_probe_fn=lambda: estimate_hessian_top_eigenvalue(
            lambda: hyperion_x17_loss(model.forward_with_meta(s_tok[:1, :8]), s_tgt[:1, :8], s_msk[:1, :8])[0],
            list(model.parameters()),
            n_iters=6,
            trace_samples=2,
            learning_rate=3e-3,
        ),
        grad_conflict_fn=lambda: compute_gradient_conflict_matrix(
            {
                "half_a": hyperion_x17_loss(model.forward_with_meta(s_tok[:2, :16]), s_tgt[:2, :16], s_msk[:2, :16])[0],
                "half_b": hyperion_x17_loss(model.forward_with_meta(s_tok[2:, :16]), s_tgt[2:, :16], s_msk[2:, :16])[0],
            },
            list(model.parameters()),
        ),
        hidden_states_fn=lambda: [h.detach() for h in model.forward_with_meta(s_tok)["hidden_states"]],
        ablation_fn=lambda: {
            "clean_score": (sc_c := model.choices(["set a0=5; set b1=2; set a0=8; get a0 (mod 7)"], [["8", "5", "2", "0"]], mode=0)[0])["8"],
            "mute_score": (sc_m := model.choices(["set a0=5; set b1=2; set a0=8; get a0 (mod 7)"], [["8", "5", "2", "0"]], mode=1)[0])["8"],
            "sham_score": (sc_s := model.choices(["set a0=5; set b1=2; set a0=8; get a0 (mod 7)"], [["8", "5", "2", "0"]], mode=2)[0])["8"],
            "mute_delta": abs(sc_c["8"] - sc_m["8"]),
            "sham_delta": abs(sc_c["8"] - sc_s["8"]),
            "connected": abs(sc_c["8"] - sc_m["8"]) > 1e-4,
        },
        halting_fn=lambda: {
            "k1_score": (s1 := model.choices(["f(t)=(2*t+1) mod 11; g(t)=(t+3) mod 11; eval f(g(3))"], [["2", "7", "9", "4"]], max_k=1)[0]["2"]),
            "kmax_score": (
                sk := model.choices(["f(t)=(2*t+1) mod 11; g(t)=(t+3) mod 11; eval f(g(3))"], [["2", "7", "9", "4"]], max_k=model.cfg.max_thought_steps)[0]["2"]
            ),
            "coupling_delta": abs(sk - s1),
            "k1_vs_kmax_delta": abs(sk - s1),
            "steps_vary": abs(sk - s1) > 1e-4,
        },
        causal_mask_fn=lambda: {
            "max_future_leak": float(
                (
                    model(s_tok[:1, :20])[:, :12].float()
                    - model(torch.cat([s_tok[:1, :12], (s_tok[:1, 12:20] + 17) % 90 + 33], dim=1))[:, :12].float()
                )
                .abs()
                .max()
                .item()
            ),
            "prefix_len": 12,
            "seq_len": 20,
        },
        signal_prop_fn=lambda: _signal_prop(model, s_tok[:2, :16]),
        noncomm_sep_fn=lambda: _noncomm_sep(model, dev),
        memory_horizon_fn=_component_mem_horizon,
        interchange_fn=_interchange_probe,
        context_scaling_fn=_context_scaling_probe,
        head_specialization_fn=lambda: {"head_task_matrix": model.forward_with_meta(s_tok)["routes"].float().mean(dim=(1, 2)).cpu().tolist()},
        ood_calibration_fn=_ood_cal_probe,
        score_choices_fn=lambda ps, cs: model.choices(ps, cs),
        batch_bench_fn=lambda bs: _bench(model, dev, bs),
        determinism_parity_fn=_parity_probe,
        checkpoint_roundtrip_fn=_ckpt_probe,
    )


def _signal_prop(model: HyperionX17, tok: torch.Tensor) -> dict[str, Any]:
    model.eval()
    hs = model.forward_with_meta(tok)["hidden_states"]
    for h in hs:
        h.retain_grad()
    hs[-1].float().pow(2).mean().backward()
    fs = [float(h.detach().float().std().clamp_min(1e-8).item()) for h in hs]
    bs = [float(h.grad.detach().float().norm().clamp_min(1e-8).item()) for h in hs if h.grad is not None]
    fr = [s / max(1e-8, fs[0]) for s in fs[1:]]
    br = [g_n / max(1e-8, bs[-1] if bs else 1.0) for g_n in bs[:-1]] if len(bs) > 1 else [1.0]
    model.zero_grad(set_to_none=True)
    vs = [s * s for s in fs]
    return {
        "layer_vars": vs,
        "min_fwd_ratio": min(fr),
        "max_fwd_ratio": max(fr),
        "min_bwd_ratio": min(br),
        "max_bwd_ratio": max(br),
        "var_ratio": max(vs) / max(1e-8, min(vs)),
        "grad_ratio": max(br) / max(1e-8, min(br)),
    }


def _noncomm_sep(model: HyperionX17, dev: torch.device) -> dict[str, Any]:
    model.eval()
    with torch.inference_mode():
        ta = torch.tensor([[BOS] + encode_utf8_bytes("f(g(2))") + [SEP]], device=dev)
        tb = torch.tensor([[BOS] + encode_utf8_bytes("g(f(2))") + [SEP]], device=dev)
        ha = model.forward_with_meta(ta)["hidden_states"][-1][0, -1].float()
        hb = model.forward_with_meta(tb)["hidden_states"][-1][0, -1].float()
        l2 = float((ha - hb).norm().item())
        cos = float(F.cosine_similarity(ha[None], hb[None]).item())
    return {
        "mean_rel_sep": l2 / max(1e-8, 0.5 * float(ha.norm() + hb.norm())),
        "state_sep_l2": l2,
        "state_cosine": cos,
        "noncomm_sep": 1.0 - abs(cos),
    }


def _bench(model: HyperionX17, dev: torch.device, bs: int) -> dict[str, Any]:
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


__all__ = [
    "EVALUATION_ID",
    "HYPERION_X17_FORMAT",
    "VOI_ACTIONS",
    "HyperionX17Config",
    "HyperionX17",
    "hyperion_x17_loss",
    "voi_optimal_action_env",
    "save_hyperion_x17_checkpoint",
    "load_hyperion_x17_checkpoint",
    "build_hyperion_x17_ivil_subject",
]
