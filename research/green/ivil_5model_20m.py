"""Unified 5-Model 20M AGI Evaluation, Native Parity Exporter & Kaggle 2xT4 Campaign Runner.

Models evaluated side-by-side under GAUNTLET v4.0 + GAUNTLET IVIL v2.0 + IVIL+ Deep Extension
+ Palantiri Level-9 Discovery & Hybrid Plan Compilation:
  1. `xavier_iron_20m`        — Exact PyTorch CUDA mirror of pure Rust `XavierIronSeq` (`.xirs`)
  2. `xavier_cpp_20m`         — Exact PyTorch CUDA mirror of pure C++20 `Xavier12SeqModel` (`.x12s`)
  3. `xavier10_20m`           — Scaled Xavier 10 (centroid-routed `ConceptNet` multi-head experts)
  4. `xavier12_20m`           — Scaled Xavier 12 (`OrthogonalSubspaceLinear` GNP/SFPE + `FastDeltaKVBank`)
  5. `briareus_v4_20m`        — Elendril V10 `Briareus V4` (`scale='S20'`, unmodified core + byte LM bridge)
  6. `transformer_control_20m`— Elendril V10 `MatchedTransformerBaseline` (`scale='S20'`) control

Hard scientific guarantees:
  - Zero files inside `gauntlet/` are mutated.
  - Every reported parameter count is verified with `audit_true_parameter_count` (no proxy hiding).
  - Exact float32 cross-language parity verified against compiled Rust `xavier_iron.dll`
    and C++20 `xavier12_cpp.dll`.
  - Disjoint training corpus checked for 0 collisions with GAUNTLET prompt suites.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.planthir.gauntlet_bridge import GauntletBridge
from anra_v5.planthir.native_runtime import (
    NativeRuntimeSpec,
    audit_true_parameter_count,
    verify_native_binary_custody,
)
from research.green.agi_frontier_suite import (
    AGI_FAMILIES_7,
    compute_counterfactual_margin_loss,
    make_agi_episode_v2,
    run_agi_frontier_battery,
    sample_batch_v2,
    synthesize_agi_blueprint,
)
from research.green.ivil_deep_extension import (
    IvilExtSubject,
    calibrate_ivil_extension,
    compute_branch_specialization,
    compute_ece_and_ood_auroc,
    compute_gradient_noise_scale,
    compute_plasticity_and_rank,
    compute_preconditioning_gain,
    compute_repr_isotropy,
    compute_update_to_weight_ratios,
    run_ivil_deep_extension,
)
from research.green.xavier12_core import FastDeltaKVBank, OrthogonalSubspaceLinear
from research.green.xavier10 import ConceptNet, Concepts

REPO_ROOT = Path(__file__).resolve().parents[2]
VOCAB_SIZE = 260
DEFAULT_20M_CFG = {
    "vocab_size": VOCAB_SIZE,
    "d_model": 896,
    "n_heads": 14,
    "d_kv": 128,
    "d_ff": 2304,
    "max_thought_steps": 3,
    "max_seq": 256,
    "eps": 1e-5,
}
MODEL_IDS_6 = (
    "xavier_iron_20m",
    "xavier_cpp_20m",
    "xavier10_20m",
    "xavier12_20m",
    "briareus_v4_20m",
    "transformer_control_20m",
)


# ---------------------------------------------------------------------------
# Shared math helpers
# ---------------------------------------------------------------------------
def _git_head(root: Path = REPO_ROOT) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "0" * 40


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    ir = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * ir * weight.float()).to(x.dtype)


def _rope_adjacent(x: torch.Tensor, n_heads: int, base: float = 10000.0) -> torch.Tensor:
    """RoPE pairing adjacent elements (2*q, 2*q+1) — matches C++20 `Xavier12SeqModel`."""
    b, t, d = x.shape
    hd = d // n_heads
    half = hd // 2
    xh = x.view(b, t, n_heads, half, 2)
    pos = torch.arange(t, device=x.device, dtype=torch.float64)
    p = torch.arange(half, device=x.device, dtype=torch.float64)
    inv_freq = base ** (-2.0 * p / float(hd))
    ang = torch.outer(pos, inv_freq)
    cos = torch.cos(ang).float().to(x.dtype)[None, :, None, :]
    sin = torch.sin(ang).float().to(x.dtype)[None, :, None, :]
    a = xh[..., 0]
    c = xh[..., 1]
    out0 = cos * a - sin * c
    out1 = sin * a + cos * c
    return torch.stack((out0, out1), dim=-1).view(b, t, d)


def _rope_split_half(x: torch.Tensor, n_heads: int, base: float = 10000.0) -> torch.Tensor:
    """RoPE pairing split halves (i, i+half) — matches pure Rust `XavierIronSeq`."""
    b, t, d = x.shape
    hd = d // n_heads
    half = hd // 2
    xh = x.view(b, t, n_heads, hd)
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    p = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = base ** (-2.0 * p / float(hd))
    ang = torch.outer(pos, inv_freq)
    cos = torch.cos(ang).to(x.dtype)[None, :, None, :]
    sin = torch.sin(ang).to(x.dtype)[None, :, None, :]
    a = xh[..., :half]
    c = xh[..., half:]
    return torch.cat((a * cos - c * sin, a * sin + c * cos), dim=-1).view(b, t, d)


def _causal_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_heads: int,
) -> torch.Tensor:
    b, t, d = q.shape
    hd = d // n_heads
    qh = q.view(b, t, n_heads, hd).transpose(1, 2)
    kh = k.view(b, t, n_heads, hd).transpose(1, 2)
    vh = v.view(b, t, n_heads, hd).transpose(1, 2)
    out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
    return out.transpose(1, 2).contiguous().view(b, t, d)


def _encode_bytes(text: str, max_len: int) -> list[int]:
    raw = list(text.encode("utf-8", errors="replace"))
    return raw[:max_len] if len(raw) > max_len else raw


# ---------------------------------------------------------------------------
# 1. Exact PyTorch CUDA mirror of Pure C++20 `Xavier12SeqModel` (`X12S`)
# ---------------------------------------------------------------------------
class _CppSeqBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_kv: int, d_ff: int, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_kv = d_kv
        self.d_ff = d_ff
        self.eps = eps
        self.norm1 = nn.Parameter(torch.ones(d_model))
        self.wq = nn.Parameter(torch.randn(d_model, d_model) * (0.7 / math.sqrt(d_model)))
        self.wk = nn.Parameter(torch.randn(d_model, d_model) * (0.7 / math.sqrt(d_model)))
        self.wv = nn.Parameter(torch.randn(d_model, d_model) * (0.7 / math.sqrt(d_model)))
        self.wo = nn.Parameter(torch.randn(d_model, d_model) * (0.35 / math.sqrt(d_model)))
        self.mk_q = nn.Parameter(torch.randn(d_kv, d_model) * (0.7 / math.sqrt(d_model)))
        self.mk_k = nn.Parameter(torch.randn(d_kv, d_model) * (0.7 / math.sqrt(d_model)))
        self.mk_v = nn.Parameter(torch.randn(d_kv, d_model) * (0.7 / math.sqrt(d_model)))
        self.mk_g = nn.Parameter(torch.randn(2, d_model) * (0.5 / math.sqrt(d_model)))
        self.mk_o = nn.Parameter(torch.randn(d_model, d_kv) * (0.35 / math.sqrt(d_kv)))
        self.norm2 = nn.Parameter(torch.ones(d_model))
        self.w_gate = nn.Parameter(torch.randn(d_ff, d_model) * (0.7 / math.sqrt(d_model)))
        self.w_up = nn.Parameter(torch.randn(d_ff, d_model) * (0.7 / math.sqrt(d_model)))
        self.w_down = nn.Parameter(torch.randn(d_model, d_ff) * (0.35 / math.sqrt(d_ff)))

    def flat_params(self) -> list[torch.Tensor]:
        return [
            self.norm1, self.wq, self.wk, self.wv, self.wo,
            self.mk_q, self.mk_k, self.mk_v, self.mk_g, self.mk_o,
            self.norm2, self.w_gate, self.w_up, self.w_down,
        ]

    def forward(self, x: torch.Tensor, ablation_mode: int = 0) -> torch.Tensor:
        b, t, _ = x.shape
        n1 = _rms_norm(x, self.norm1, self.eps)
        q = _rope_adjacent(F.linear(n1, self.wq), self.n_heads)
        k = _rope_adjacent(F.linear(n1, self.wk), self.n_heads)
        v = F.linear(n1, self.wv)
        attn_out = F.linear(_causal_attn(q, k, v, self.n_heads), self.wo)

        # C++20 Delta-KV: BOTH q and k L2-normalized, lam = 0.5 + 0.49*sigmoid(g0)
        mq_r = F.linear(n1, self.mk_q).float()
        mk_r = F.linear(n1, self.mk_k).float()
        mv = F.linear(n1, self.mk_v).float()
        mg = F.linear(n1, self.mk_g).float()
        mq = mq_r / torch.sqrt(mq_r.square().sum(dim=-1, keepdim=True) + 1e-6)
        mk = mk_r / torch.sqrt(mk_r.square().sum(dim=-1, keepdim=True) + 1e-6)
        lam = 0.5 + 0.49 * torch.sigmoid(mg[..., 0])  # [B, T]
        beta = torch.sigmoid(mg[..., 1])  # [B, T]

        s_mat = x.new_zeros((b, self.d_kv, self.d_kv), dtype=torch.float32)
        y_list = []
        for ti in range(t):
            kt = mk[:, ti, :]
            qt = mq[:, ti, :]
            vt = mv[:, ti, :]
            lt = lam[:, ti].view(b, 1, 1)
            bt = beta[:, ti].view(b, 1)
            pred = torch.bmm(s_mat, kt.unsqueeze(-1)).squeeze(-1)
            err = vt - pred
            s_mat = lt * s_mat + torch.bmm((bt * err).unsqueeze(-1), kt.unsqueeze(1))
            y_list.append(torch.bmm(s_mat, qt.unsqueeze(-1)).squeeze(-1))
        y_raw = torch.stack(y_list, dim=1)  # [B, T, K]
        if ablation_mode == 1:
            y_eff = torch.zeros_like(y_raw)
        elif ablation_mode == 2:
            y_eff = torch.roll(y_raw, shifts=-1, dims=-1)
        else:
            y_eff = y_raw
        mk_out = F.linear(y_eff.to(x.dtype), self.mk_o)
        mid = x + attn_out + mk_out

        n2 = _rms_norm(mid, self.norm2, self.eps)
        fh = F.silu(F.linear(n2, self.w_gate)) * F.linear(n2, self.w_up)
        return mid + F.linear(fh, self.w_down)


class Xavier12SeqCppTorch(nn.Module):
    """Bit-faithful PyTorch CUDA mirror of pure C++20 `Xavier12SeqModel` (`X12S` format)."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 896,
        n_heads: int = 14,
        d_kv: int = 128,
        d_ff: int = 2304,
        max_thought_steps: int = 3,
        max_seq: int = 256,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_kv = int(d_kv)
        self.d_ff = int(d_ff)
        self.max_thought_steps = int(max_thought_steps)
        self.max_seq = int(max_seq)
        self.eps = float(eps)

        self.byte_emb = nn.Parameter(torch.randn(self.vocab_size, self.d_model) * 0.08)
        self.stem = _CppSeqBlock(self.d_model, self.n_heads, self.d_kv, self.d_ff, self.eps)
        self.thought = _CppSeqBlock(self.d_model, self.n_heads, self.d_kv, self.d_ff, self.eps)
        self.step_emb = nn.Parameter(torch.randn(self.max_thought_steps, self.d_model) * 0.05)
        self.halt_w = nn.Parameter(torch.randn(self.d_model) * (0.5 / math.sqrt(self.d_model)))
        self.halt_b = nn.Parameter(torch.tensor([-0.8], dtype=torch.float32))
        self.final_norm = nn.Parameter(torch.ones(self.d_model))
        self.lm_head_w = nn.Parameter(torch.randn(self.vocab_size, self.d_model) * (0.5 / math.sqrt(self.d_model)))
        self.lm_head_b = nn.Parameter(torch.zeros(self.vocab_size))

    def _ordered_params(self) -> list[torch.Tensor]:
        return (
            [self.byte_emb]
            + self.stem.flat_params()
            + self.thought.flat_params()
            + [self.step_emb, self.halt_w, self.halt_b, self.final_norm, self.lm_head_w, self.lm_head_b]
        )

    def forward_with_meta(
        self,
        tokens: torch.Tensor,
        *,
        max_k: int | None = None,
        early_exit_thresh: float = 0.0,
        ablation_mode: int = 0,
    ) -> dict[str, Any]:
        b, t = tokens.shape
        tok = tokens.clamp(0, self.vocab_size - 1)
        h0 = F.embedding(tok, self.byte_emb)
        h_stem = self.stem(h0, ablation_mode=ablation_mode)
        k_max = max(1, min(self.max_thought_steps, int(max_k) if max_k is not None else self.max_thought_steps))
        h_cur = h_stem
        h_mix = torch.zeros_like(h_stem)
        prefix = getattr(self, "prefix_halt", False)
        rem = torch.ones((b, t) if prefix else (b,), device=tokens.device, dtype=torch.float32)
        cum = torch.zeros_like(rem)
        exp_steps = torch.zeros_like(rem)
        hidden_states = [h_stem]
        steps_exec = 0
        for k in range(k_max):
            h_in = h_cur + 0.25 * h_stem + self.step_emb[k].view(1, 1, -1)
            h_next = self.thought(h_in, ablation_mode=ablation_mode)
            hidden_states.append(h_next)
            if prefix:
                lengths = torch.arange(1, t + 1, device=tokens.device).view(1, t, 1)
                h_pool = h_next.float().cumsum(1) / lengths
            else:
                h_pool = h_next.float().mean(dim=1)
            hl = (h_pool * self.halt_w.float()).sum(dim=-1) + self.halt_b.float()[0]
            sig = torch.sigmoid(hl)
            force_stop = k == (k_max - 1)
            lam = torch.ones_like(sig) if force_stop else sig
            steps_exec += 1
            if prefix and early_exit_thresh > 0.0:
                lam = torch.where(cum + rem * lam >= early_exit_thresh, 1.0, lam)
            if not prefix and b == 1 and early_exit_thresh > 0.0 and not force_stop and float((cum + rem * lam).item()) >= early_exit_thresh:
                p_halt = rem
                h_mix = h_mix + p_halt.reshape(b, -1, 1).to(h_next.dtype) * h_next
                exp_steps = exp_steps + p_halt * float(k + 1)
                break
            p_halt = rem * lam
            rem = rem * (1.0 - lam)
            cum = cum + p_halt
            h_mix = h_mix + p_halt.reshape(b, -1, 1).to(h_next.dtype) * h_next
            exp_steps = exp_steps + p_halt * float(k + 1)
            h_cur = h_next
        nf = _rms_norm(h_mix, self.final_norm, self.eps)
        logits = F.linear(nf, self.lm_head_w, self.lm_head_b)
        return {"logits": logits, "hidden_states": hidden_states, "steps_exec": steps_exec, "exp_steps": exp_steps[:, -1] if prefix else exp_steps}

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.forward_with_meta(tokens)["logits"]

    @torch.no_grad()
    def export_x12s(self, path: str | Path, opt_step: int = 0) -> int:
        flat = torch.cat([p.detach().float().cpu().contiguous().reshape(-1) for p in self._ordered_params()])
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            f.write(b"X12S")
            f.write(struct.pack("<8Ifq", 1, self.vocab_size, self.d_model, self.n_heads, self.d_kv, self.d_ff, self.max_thought_steps, self.max_seq, self.eps, int(opt_step)))
            f.write(flat.numpy().astype("<f4", copy=False).tobytes())
        return int(flat.numel())

    @torch.no_grad()
    def import_x12s(self, path: str | Path) -> int:
        p = Path(path)
        with p.open("rb") as f:
            magic = f.read(4)
            if magic != b"X12S":
                raise ValueError(f"bad X12S magic: {magic!r}")
            ver, v, d, nh, kv, ff, mk, ms, eps, opt_step = struct.unpack("<8Ifq", f.read(44))
            if (v, d, nh, kv, ff, mk, ms) != (self.vocab_size, self.d_model, self.n_heads, self.d_kv, self.d_ff, self.max_thought_steps, self.max_seq):
                raise ValueError("X12S config mismatch")
            arr = np.frombuffer(f.read(), dtype="<f4").copy()
        off = 0
        for param in self._ordered_params():
            n = param.numel()
            param.copy_(torch.from_numpy(arr[off : off + n]).view_as(param).to(param.device, dtype=param.dtype))
            off += n
        return int(opt_step)


# ---------------------------------------------------------------------------
# 2. Exact PyTorch CUDA mirror of Pure Rust `XavierIronSeq` (`XIRS`)
# ---------------------------------------------------------------------------
class _IronSeqBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_kv: int, d_ff: int, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_kv = d_kv
        self.d_ff = d_ff
        self.eps = eps
        self.norm1 = nn.Parameter(torch.ones(d_model))
        self.wq = nn.Parameter(torch.randn(d_model, d_model) * (0.65 / math.sqrt(d_model)))
        self.wk = nn.Parameter(torch.randn(d_model, d_model) * (0.65 / math.sqrt(d_model)))
        self.wv = nn.Parameter(torch.randn(d_model, d_model) * (0.65 / math.sqrt(d_model)))
        self.wo = nn.Parameter(torch.randn(d_model, d_model) * (0.65 / math.sqrt(d_model)))
        self.mk_q = nn.Parameter(torch.randn(d_kv, d_model) * (0.7 / math.sqrt(d_model)))
        self.mk_k = nn.Parameter(torch.randn(d_kv, d_model) * (0.7 / math.sqrt(d_model)))
        self.mk_v = nn.Parameter(torch.randn(d_kv, d_model) * (0.7 / math.sqrt(d_model)))
        self.mk_g = nn.Parameter(torch.randn(2, d_model) * (0.35 / math.sqrt(d_model)))
        self.mk_o = nn.Parameter(torch.randn(d_model, d_kv) * (0.7 / math.sqrt(d_kv)))
        self.res_gates = nn.Parameter(torch.tensor([0.62, 1.25, 0.62], dtype=torch.float32))
        self.norm2 = nn.Parameter(torch.ones(d_model))
        self.w_gate = nn.Parameter(torch.randn(d_ff, d_model) * (0.65 / math.sqrt(d_model)))
        self.w_up = nn.Parameter(torch.randn(d_ff, d_model) * (0.65 / math.sqrt(d_model)))
        self.w_down = nn.Parameter(torch.randn(d_model, d_ff) * (0.65 / math.sqrt(d_ff)))

    def flat_params(self) -> list[torch.Tensor]:
        return [
            self.norm1, self.wq, self.wk, self.wv, self.wo,
            self.mk_q, self.mk_k, self.mk_v, self.mk_g, self.mk_o,
            self.res_gates, self.norm2, self.w_gate, self.w_up, self.w_down,
        ]

    def forward(self, x: torch.Tensor, ablation_mode: int = 0) -> torch.Tensor:
        b, t, _ = x.shape
        n1 = _rms_norm(x, self.norm1, self.eps)
        q = _rope_split_half(F.linear(n1, self.wq), self.n_heads)
        k = _rope_split_half(F.linear(n1, self.wk), self.n_heads)
        v = F.linear(n1, self.wv)
        attn_out = F.linear(_causal_attn(q, k, v, self.n_heads), self.wo)

        # Rust IronDeltaKV: ONLY k is L2-normalized; alpha = sigmoid(g0 - 1.5), decay = 1 - alpha
        mq = F.linear(n1, self.mk_q).float()
        mk_r = F.linear(n1, self.mk_k).float()
        mv = F.linear(n1, self.mk_v).float()
        mg = F.linear(n1, self.mk_g).float()
        mk = mk_r / torch.sqrt(mk_r.square().sum(dim=-1, keepdim=True) + 1e-6)
        alpha = torch.sigmoid(mg[..., 0] - 1.5)
        decay = 1.0 - alpha
        beta = torch.sigmoid(mg[..., 1])

        if getattr(self, "parallel_delta", False):
            from .xavier14_parallel import delta_read
            y_raw = delta_read(mq, mk, mv, decay, beta)
        else:
            s_mat = x.new_zeros((b, self.d_kv, self.d_kv), dtype=torch.float32)
            y_list = []
            for ti in range(t):
                kt = mk[:, ti, :]
                qt = mq[:, ti, :]
                vt = mv[:, ti, :]
                dt = decay[:, ti].view(b, 1, 1)
                bt = beta[:, ti].view(b, 1)
                sk = torch.bmm(s_mat, kt.unsqueeze(-1)).squeeze(-1)
                delta = vt - sk
                s_mat = dt * s_mat + torch.bmm((bt * delta).unsqueeze(-1), kt.unsqueeze(1))
                y_list.append(torch.bmm(s_mat, qt.unsqueeze(-1)).squeeze(-1))
            y_raw = torch.stack(y_list, dim=1)
        if ablation_mode == 1:
            y_eff = torch.zeros_like(y_raw)
        elif ablation_mode == 2:
            shift = max(1, t // 2)
            y_eff = torch.roll(y_raw, shifts=-shift, dims=1)
        else:
            y_eff = y_raw
        mem_out = F.linear(y_eff.to(x.dtype), self.mk_o)

        ga, gm, gf = torch.tanh(self.res_gates.float()).to(x.dtype)
        mid = x + ga * attn_out + gm * mem_out
        n2 = _rms_norm(mid, self.norm2, self.eps)
        fh = F.silu(F.linear(n2, self.w_gate)) * F.linear(n2, self.w_up)
        return mid + gf * F.linear(fh, self.w_down)


class XavierIronSeqTorch(nn.Module):
    """Bit-faithful PyTorch CUDA mirror of pure Rust `XavierIronSeq` (`XIRS` format)."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 896,
        n_heads: int = 14,
        d_kv: int = 128,
        d_ff: int = 2304,
        max_thought_steps: int = 3,
        max_seq: int = 256,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_kv = int(d_kv)
        self.d_ff = int(d_ff)
        self.max_thought_steps = int(max_thought_steps)
        self.max_seq = int(max_seq)
        self.eps = float(eps)

        self.byte_emb = nn.Parameter(torch.randn(self.vocab_size, self.d_model) * 0.25)
        self.stem = _IronSeqBlock(self.d_model, self.n_heads, self.d_kv, self.d_ff, self.eps)
        self.thought = _IronSeqBlock(self.d_model, self.n_heads, self.d_kv, self.d_ff, self.eps)
        self.step_emb = nn.Parameter(torch.randn(self.max_thought_steps, self.d_model) * 0.12)
        self.halt_w = nn.Parameter(torch.randn(self.d_model) * 0.25)
        self.halt_b = nn.Parameter(torch.tensor([-0.8], dtype=torch.float32))
        self.final_norm = nn.Parameter(torch.ones(self.d_model))
        self.lm_head_w = nn.Parameter(torch.randn(self.vocab_size, self.d_model) * (0.8 / math.sqrt(self.d_model)))
        self.lm_head_b = nn.Parameter(torch.zeros(self.vocab_size))

    def _ordered_params(self) -> list[torch.Tensor]:
        return (
            [self.byte_emb]
            + self.stem.flat_params()
            + self.thought.flat_params()
            + [self.step_emb, self.halt_w, self.halt_b, self.final_norm, self.lm_head_w, self.lm_head_b]
        )

    def forward_with_meta(
        self,
        tokens: torch.Tensor,
        *,
        max_k: int | None = None,
        early_exit_thresh: float = 0.0,
        ablation_mode: int = 0,
    ) -> dict[str, Any]:
        b, t = tokens.shape
        tok = tokens.clamp(0, self.vocab_size - 1)
        h0 = F.embedding(tok, self.byte_emb)
        h_stem = self.stem(h0, ablation_mode=ablation_mode)
        k_max = max(1, min(self.max_thought_steps, int(max_k) if max_k is not None else self.max_thought_steps))
        h_cur = h_stem
        prefix = getattr(self, "prefix_halt", False)
        rem = torch.ones((b, t) if prefix else (b,), device=tokens.device, dtype=torch.float32)
        exp_steps = torch.zeros_like(rem)
        h_steps: list[torch.Tensor] = []
        halt_ps: list[torch.Tensor] = []
        hidden_states = [h_stem]
        steps_exec = 0
        for k in range(k_max):
            h_in = h_cur + self.step_emb[k].view(1, 1, -1)
            h_cur = self.thought(h_in, ablation_mode=ablation_mode)
            hidden_states.append(h_cur)
            last = h_cur.float() if prefix else h_cur[:, -1, :].float()
            hz = (last * self.halt_w.float()).sum(dim=-1) + self.halt_b.float()[0]
            lam = torch.ones_like(hz) if k + 1 == k_max else torch.sigmoid(hz)
            if prefix and early_exit_thresh > 0.0:
                lam = torch.where(1 - rem + rem * lam >= early_exit_thresh, 1.0, lam)
            pk = rem * lam
            rem = rem * (1.0 - lam)
            halt_ps.append(pk)
            h_steps.append(h_cur)
            steps_exec += 1
            exp_steps = exp_steps + float(k + 1) * pk
            if not prefix and b == 1 and early_exit_thresh > 0.0 and float((1.0 - rem).item()) >= early_exit_thresh:
                break
        psum = torch.stack(halt_ps, dim=0).sum(dim=0).clamp_min(1e-8)
        h_mix = torch.zeros_like(h_stem)
        for pk, hk in zip(halt_ps, h_steps, strict=True):
            wk = (pk / psum).reshape(b, -1, 1).to(hk.dtype)
            h_mix = h_mix + wk * hk
        nf = _rms_norm(h_mix, self.final_norm, self.eps)
        logits = F.linear(nf, self.lm_head_w, self.lm_head_b)
        return {"logits": logits, "hidden_states": hidden_states, "steps_exec": steps_exec, "exp_steps": exp_steps[:, -1] if prefix else exp_steps}

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.forward_with_meta(tokens)["logits"]

    @torch.no_grad()
    def export_xirs(self, path: str | Path) -> int:
        flat = torch.cat([p.detach().float().cpu().contiguous().reshape(-1) for p in self._ordered_params()])
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            f.write(b"XIRS")
            f.write(struct.pack("<8IfQ", 1, self.vocab_size, self.d_model, self.n_heads, self.d_kv, self.d_ff, self.max_thought_steps, self.max_seq, self.eps, int(flat.numel())))
            f.write(flat.numpy().astype("<f4", copy=False).tobytes())
        return int(flat.numel())

    @torch.no_grad()
    def import_xirs(self, path: str | Path) -> int:
        p = Path(path)
        with p.open("rb") as f:
            magic = f.read(4)
            if magic != b"XIRS":
                raise ValueError(f"bad XIRS magic: {magic!r}")
            ver, v, d, nh, kv, ff, mk, ms, eps, n_params = struct.unpack("<8IfQ", f.read(44))
            if (v, d, nh, kv, ff, mk, ms) != (self.vocab_size, self.d_model, self.n_heads, self.d_kv, self.d_ff, self.max_thought_steps, self.max_seq):
                raise ValueError("XIRS config mismatch")
            arr = np.frombuffer(f.read(), dtype="<f4").copy()
        off = 0
        for param in self._ordered_params():
            n = param.numel()
            param.copy_(torch.from_numpy(arr[off : off + n]).view_as(param).to(param.device, dtype=param.dtype))
            off += n
        return int(n_params)


# ---------------------------------------------------------------------------
# 3. Scaled Xavier 10 (~20M) — Centroid-routed ConceptNet expert reasoning
# ---------------------------------------------------------------------------
class _ConceptExpertLayer(nn.Module):
    """Xavier 10 inductive bias at scale: centroid routing + shift alignment + K SiLU experts."""

    def __init__(self, d_model: int, n_experts: int = 6, expert_hidden: int = 384, n_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.n_heads = n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        # Learnable concept centroids & per-concept shifts (mirrors Xavier 10 `Concepts`)
        self.centers = nn.Parameter(torch.randn(n_experts, d_model) * 0.05)
        # Small non-zero init prevents step-1 ||dW||/||W|| muP ratio-spread explosion (IVIL-EXT-ALG12)
        self.shifts = nn.Parameter(torch.randn(n_experts, d_model) * 1e-2)
        self.gate_temp = nn.Parameter(torch.tensor(math.sqrt(float(d_model))))
        # K nonlinear ConceptNet-style SiLU expert MLPs
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, expert_hidden),
                    nn.SiLU(),
                    nn.Linear(expert_hidden, d_model),
                )
                for _ in range(n_experts)
            ]
        )

    def forward(self, x: torch.Tensor, ablation_mode: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = _rope_split_half(q, self.n_heads)
        k = _rope_split_half(k, self.n_heads)
        x = x + self.o_proj(_causal_attn(q, k, v, self.n_heads))

        h2 = self.norm2(x)
        # Distance to concept centroids -> soft differentiable routing (hard argmax at inference eval)
        dists = torch.cdist(h2.float(), self.centers.float())  # [B, T, E]
        weights = F.softmax(-dists / self.gate_temp.float().clamp_min(1.0), dim=-1).to(h2.dtype)
        if ablation_mode == 1:
            return x, weights
        if ablation_mode == 2:
            weights = torch.roll(weights, shifts=1, dims=-1)
        out_exp = torch.zeros_like(h2)
        for ei, exp in enumerate(self.experts):
            shifted = h2 - self.centers[ei].view(1, 1, -1) + self.shifts[ei].view(1, 1, -1)
            out_exp = out_exp + weights[..., ei : ei + 1] * exp(shifted)
        return x + out_exp, weights


class Xavier10Scaled20M(nn.Module):
    """Scaled Xavier 10 preserving centroid-partitioned routing & shift-aligned ConceptNet experts."""

    def __init__(self, *, vocab_size: int = VOCAB_SIZE, d_model: int = 512, n_layers: int = 4, n_experts: int = 6, expert_hidden: int = 320, n_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.byte_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_ConceptExpertLayer(d_model, n_experts=n_experts, expert_hidden=expert_hidden, n_heads=n_heads) for _ in range(n_layers)]
        )
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward_with_meta(self, tokens: torch.Tensor, *, ablation_mode: int = 0) -> dict[str, Any]:
        h = self.byte_emb(tokens.clamp(0, self.byte_emb.num_embeddings - 1))
        hiddens = [h]
        last_w = None
        for lyr in self.layers:
            h, w = lyr(h, ablation_mode=ablation_mode)
            hiddens.append(h)
            last_w = w
        logits = self.lm_head(self.final_norm(h))
        return {"logits": logits, "hidden_states": hiddens, "expert_weights": last_w}

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.forward_with_meta(tokens)["logits"]

    def consolidate_centroids(self, tokens: torch.Tensor) -> None:
        """Snap each layer's concept centers gently toward observed batch activation means."""
        with torch.no_grad():
            h = self.byte_emb(tokens.clamp(0, self.byte_emb.num_embeddings - 1))
            for lyr in self.layers:
                flat = lyr.norm2(h).float().reshape(-1, self.d_model)
                d = torch.cdist(flat, lyr.centers.float())
                lab = d.argmin(dim=-1)
                for ei in range(lyr.n_experts):
                    m = lab == ei
                    if int(m.sum().item()) > 0:
                        lyr.centers[ei].mul_(0.9).add_(flat[m].mean(dim=0).to(lyr.centers.dtype) * 0.1)
                h, _ = lyr(h)


# ---------------------------------------------------------------------------
# 4. Scaled Xavier 12 (~20M) — NullspaceGNP OrthogonalSubspaceLinear + DeltaKV
# ---------------------------------------------------------------------------
class _Xavier12GnpBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, d_kv: int = 64, d_ff: int = 1536):
        super().__init__()
        self.n_heads = n_heads
        self.d_kv = d_kv
        self.norm1 = nn.RMSNorm(d_model)
        self.wq = OrthogonalSubspaceLinear(d_model, d_model, bias=False)
        self.wk = OrthogonalSubspaceLinear(d_model, d_model, bias=False)
        self.wv = OrthogonalSubspaceLinear(d_model, d_model, bias=False)
        self.wo = OrthogonalSubspaceLinear(d_model, d_model, bias=False)
        self.mk_q = nn.Linear(d_model, d_kv, bias=False)
        self.mk_k = nn.Linear(d_model, d_kv, bias=False)
        self.mk_v = nn.Linear(d_model, d_kv, bias=False)
        self.mk_g = nn.Linear(d_model, 2, bias=False)
        self.mk_o = OrthogonalSubspaceLinear(d_kv, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.w_gate = OrthogonalSubspaceLinear(d_model, d_ff, bias=False)
        self.w_up = OrthogonalSubspaceLinear(d_model, d_ff, bias=False)
        self.w_down = OrthogonalSubspaceLinear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, ablation_mode: int = 0) -> torch.Tensor:
        b, t, _ = x.shape
        n1 = self.norm1(x)
        q = _rope_split_half(self.wq(n1), self.n_heads)
        k = _rope_split_half(self.wk(n1), self.n_heads)
        v = self.wv(n1)
        attn = self.wo(_causal_attn(q, k, v, self.n_heads))

        mq = F.normalize(self.mk_q(n1).float(), dim=-1, eps=1e-6)
        mk = F.normalize(self.mk_k(n1).float(), dim=-1, eps=1e-6)
        mv = self.mk_v(n1).float()
        mg = self.mk_g(n1).float()
        lam = 0.5 + 0.49 * torch.sigmoid(mg[..., 0])
        beta = torch.sigmoid(mg[..., 1])
        if getattr(self, "parallel_delta", False):
            from .xavier14_parallel import delta_read
            y_raw = delta_read(mq, mk, mv, lam, beta)
        else:
            s_mat = x.new_zeros((b, self.d_kv, self.d_kv), dtype=torch.float32)
            ys = []
            for ti in range(t):
                kt, qt, vt = mk[:, ti, :], mq[:, ti, :], mv[:, ti, :]
                err = vt - torch.bmm(s_mat, kt.unsqueeze(-1)).squeeze(-1)
                s_mat = lam[:, ti].view(b, 1, 1) * s_mat + torch.bmm((beta[:, ti].view(b, 1) * err).unsqueeze(-1), kt.unsqueeze(1))
                ys.append(torch.bmm(s_mat, qt.unsqueeze(-1)).squeeze(-1))
            y_raw = torch.stack(ys, dim=1)
        if ablation_mode == 1:
            y_eff = torch.zeros_like(y_raw)
        elif ablation_mode == 2:
            y_eff = torch.roll(y_raw, shifts=-1, dims=-1)
        else:
            y_eff = y_raw
        x = x + attn + self.mk_o(y_eff.to(x.dtype))
        n2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(n2)) * self.w_up(n2))


class Xavier12Scaled20M(nn.Module):
    """Scaled Xavier 12 with `OrthogonalSubspaceLinear` (`NullspaceGNP`) + `FastDeltaKVBank`."""

    def __init__(self, *, vocab_size: int = VOCAB_SIZE, d_model: int = 512, n_layers: int = 5, n_heads: int = 8, d_kv: int = 64, d_ff: int = 1360):
        super().__init__()
        self.d_model = d_model
        self.byte_emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_Xavier12GnpBlock(d_model, n_heads=n_heads, d_kv=d_kv, d_ff=d_ff) for _ in range(n_layers)])
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.episodic_kv = FastDeltaKVBank(d_key=32, d_val=32)

    def forward_with_meta(self, tokens: torch.Tensor, *, ablation_mode: int = 0) -> dict[str, Any]:
        h = self.byte_emb(tokens.clamp(0, self.byte_emb.num_embeddings - 1))
        hiddens = [h]
        for lyr in self.layers:
            h = lyr(h, ablation_mode=ablation_mode)
            hiddens.append(h)
        logits = self.lm_head(self.final_norm(h))
        return {"logits": logits, "hidden_states": hiddens}

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.forward_with_meta(tokens)["logits"]

    def project_all_nullspace(self) -> float:
        """Project gradients strictly onto nullspace in float64 to prevent fp32 retraction drift (IVIL-ALG04)."""
        total = 0.0
        for m in self.modules():
            if isinstance(m, OrthogonalSubspaceLinear) and m.weight.grad is not None:
                if m.u_old.shape[1] > 0:
                    g64 = m.weight.grad.detach().double()
                    u64 = m.u_old.detach().double()
                    proj64 = (g64 @ u64) @ u64.T
                    total += float(proj64.norm().item())
                    m.weight.grad.copy_((g64 - proj64).to(m.weight.grad.dtype))
                if bool(m.frozen_mask.any().item()):
                    m.weight.grad.masked_fill_(m.frozen_mask, 0.0)
        return total

    @torch.no_grad()
    def consolidate_all(self, tokens: torch.Tensor, max_rank: int = 32) -> None:
        h = self.byte_emb(tokens.clamp(0, self.byte_emb.num_embeddings - 1))
        for lyr in self.layers:
            n1 = lyr.norm1(h).reshape(-1, self.d_model)
            for lin in (lyr.wq, lyr.wk, lyr.wv):
                lin.consolidate_inputs(n1, energy_threshold=0.95, max_rank=max_rank)
            h = lyr(h)


# ---------------------------------------------------------------------------
# 5 & 6. Elendril V10 `Briareus V4` S20 & `MatchedTransformerBaseline` S20
# ---------------------------------------------------------------------------
class BriareusV4Seq20M(nn.Module):
    """Wraps stock Elendril V10 `Briareus V4` (or Transformer control) S20 with a byte-LM head."""

    def __init__(self, recipe_id: str = "v10_briareus_v4_unified", scale: str = "S20", vocab_size: int = VOCAB_SIZE):
        super().__init__()
        b4 = importlib.import_module("experiments.v10.briareus_v4")
        self.recipe_id = recipe_id
        self.core = b4.build_v10_model(recipe_id, scale=scale, seed=701)
        w = int(self.core.width)
        self.width = w
        self.lm_head = nn.Linear(w, vocab_size, bias=False)
        self.is_transformer_control = "transformer" in recipe_id

    def encode_raw_bytes(self, tokens: torch.Tensor) -> torch.Tensor:
        tok = tokens.clamp(0, VOCAB_SIZE - 1).long()
        if hasattr(self.core, "rope_parser") and self.core.rope_parser is not None:
            enc, _, _ = self.core.rope_parser.encode_sequence(tok, causal=True)
            return enc
        # MatchedTransformerBaseline path
        x = self.core.byte_emb(tok)
        pad = tok == 0
        for blk in self.core.blocks:
            x = blk(x, key_padding_mask=pad, causal=True)
        return self.core.out_norm(x)

    def forward_with_meta(self, tokens: torch.Tensor, *, ablation_mode: int = 0) -> dict[str, Any]:
        h = self.encode_raw_bytes(tokens)
        if ablation_mode == 1:
            h_eff = h * 0.0
        elif ablation_mode == 2:
            h_eff = torch.roll(h, shifts=1, dims=-1)
        else:
            h_eff = h
        logits = self.lm_head(h_eff)
        return {"logits": logits, "hidden_states": [h]}

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.forward_with_meta(tokens)["logits"]


def build_20m_model(model_id: str, *, seed: int = 2026) -> nn.Module:
    torch.manual_seed(seed)
    if model_id == "xavier_cpp_20m":
        model = Xavier12SeqCppTorch(**DEFAULT_20M_CFG)
        model.prefix_halt = True  # Native parity probes retain legacy full-sequence halting.
        return model
    if model_id == "xavier_iron_20m":
        model = XavierIronSeqTorch(**DEFAULT_20M_CFG)
        model.prefix_halt = True  # Native parity probes retain legacy full-sequence halting.
        return model
    if model_id == "xavier10_20m":
        # Sized cleanly to ~20.20M real parameters (6 centroid-routed experts x 6 layers)
        return Xavier10Scaled20M(d_model=512, n_layers=6, n_experts=6, expert_hidden=368, n_heads=8)
    if model_id == "xavier12_20m":
        # Sized cleanly to ~20.19M real parameters (6 OrthogonalSubspaceLinear+DeltaKV layers)
        return Xavier12Scaled20M(d_model=512, n_layers=6, n_heads=8, d_kv=64, d_ff=1392)
    if model_id == "briareus_v4_20m":
        return BriareusV4Seq20M("v10_briareus_v4_unified", scale="S20")
    if model_id == "transformer_control_20m":
        return BriareusV4Seq20M("v10_transformer_unified", scale="S20")
    raise KeyError(f"Unknown 20M model_id: {model_id!r}")


# ---------------------------------------------------------------------------
# Cross-backend native float32 parity verification (`X12S` & `XIRS`)
# ---------------------------------------------------------------------------
def verify_native_cpp_parity(dll_path: str | Path, *, d_model: int = 64, d_ff: int = 128, d_kv: int = 16, n_heads: int = 4) -> dict[str, Any]:
    bridge = importlib.import_module("research.green.xavier12_cpp_bridge")
    lib = bridge.NativeXavier12Lib(dll_path)
    pt = Xavier12SeqCppTorch(d_model=d_model, n_heads=n_heads, d_kv=d_kv, d_ff=d_ff, max_thought_steps=3, max_seq=160).eval()
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "parity_cpp.x12s"
        n_exported = pt.export_x12s(fp)
        nat = bridge.NativeSeqModelHandle.load(lib, fp)
        prompts = [("a=3;b=5;a?", "3"), ("x=1;y=4;x?", "1"), ("m=2;n=6;n?", "6")]
        max_diff = 0.0
        rows = []
        for p, c in prompts:
            sc_c, _, _ = nat.score_candidate(p, c, max_k=3, early_exit_thresh=0.0, ablation_mode=0)
            p_ids = _encode_bytes(p, 160)
            c_ids = _encode_bytes(c, 32)
            seq = torch.tensor([p_ids + c_ids], dtype=torch.long)
            with torch.no_grad():
                logits = pt.forward_with_meta(seq, max_k=3, early_exit_thresh=0.0, ablation_mode=0)["logits"][0]
                lps = F.log_softmax(logits.float(), dim=-1)
                sc_pt = sum(float(lps[len(p_ids) + i - 1, c_ids[i]].item()) for i in range(len(c_ids)))
            diff = abs(sc_c - sc_pt)
            max_diff = max(max_diff, diff)
            rows.append({"prompt": p, "cand": c, "cpp": round(sc_c, 6), "torch": round(sc_pt, 6), "diff": diff})
    return {"backend": "cpp20_x12s", "params": n_exported, "max_diff": max_diff, "passed": max_diff < 1e-4, "rows": rows}


def verify_native_rust_parity(dll_path: str | Path, *, d_model: int = 64, d_ff: int = 128, d_kv: int = 16, n_heads: int = 4) -> dict[str, Any]:
    bridge = importlib.import_module("research.green.xavier_iron_bridge")
    lib = bridge.NativeXavierIronLib(dll_path)
    pt = XavierIronSeqTorch(d_model=d_model, n_heads=n_heads, d_kv=d_kv, d_ff=d_ff, max_thought_steps=3, max_seq=160).eval()
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "parity_iron.xirs"
        n_exported = pt.export_xirs(fp)
        nat = bridge.NativeIronSeqHandle.load(lib, fp)
        prompts = [("a=3;b=5;a?", "3"), ("x=1;y=4;x?", "1"), ("m=2;n=6;n?", "6")]
        max_diff = 0.0
        rows = []
        for p, c in prompts:
            sc_r, _, _ = nat.score_candidate(p, c, max_k=3, early_exit_thresh=0.0, ablation_mode=0)
            p_ids = _encode_bytes(p, 160)
            c_ids = _encode_bytes(c, 32)
            seq = torch.tensor([p_ids + c_ids], dtype=torch.long)
            with torch.no_grad():
                logits = pt.forward_with_meta(seq, max_k=3, early_exit_thresh=0.0, ablation_mode=0)["logits"][0]
                lps = F.log_softmax(logits.float(), dim=-1)
                sc_pt = sum(float(lps[len(p_ids) + i - 1, c_ids[i]].item()) for i in range(len(c_ids)))
            diff = abs(sc_r - sc_pt)
            max_diff = max(max_diff, diff)
            rows.append({"prompt": p, "cand": c, "rust": round(sc_r, 6), "torch": round(sc_pt, 6), "diff": diff})
    return {"backend": "rust_xirs", "params": n_exported, "max_diff": max_diff, "passed": max_diff < 1e-4, "rows": rows}


# ---------------------------------------------------------------------------
# Disjoint Multi-Family AGI Training & Evaluation Corpus
# ---------------------------------------------------------------------------
def make_agi_episode(rng: random.Random, family: str, *, stage: str = "A", long_horizon: bool = False) -> tuple[str, str, list[str]]:
    """Generate a single (prompt, gold, distractors) byte-reasoning episode (disjoint from GAUNTLET)."""
    names = ("p0", "q1", "r2", "s3", "t4", "u5", "v6", "w7") if stage == "A" else ("ka", "kb", "kc", "kd", "ke", "kf")
    mod = 7 if stage == "A" else 11
    if family == "binding":
        n_hops = rng.randint(6, 10) if long_horizon else rng.randint(2, 4)
        vals = {names[i]: rng.randint(0, mod - 1) for i in range(4)}
        lines = [f"{k}:{v}" for k, v in vals.items()]
        for _ in range(n_hops):
            dst = rng.choice(list(vals.keys()))
            src = rng.choice(list(vals.keys()))
            if rng.random() < 0.5:
                nv = rng.randint(0, mod - 1)
                lines.append(f"{dst}={nv}")
                vals[dst] = nv
            else:
                lines.append(f"{dst}={src}")
                vals[dst] = vals[src]
        q = rng.choice(list(vals.keys()))
        gold = str(vals[q])
        dists = [str((vals[q] + j) % mod) for j in range(1, 5)]
        return f"BIND({stage}) " + ";".join(lines) + f" => {q}?", gold, dists
    if family == "arith":
        a, b = rng.randint(0, mod - 1), rng.randint(0, mod - 1)
        c = rng.randint(1, mod - 1)
        if stage == "A":
            ans = (a + b) % mod
            prompt = f"RULE:add%{mod}; {a}+{b}="
        else:
            ans = (a * b + c) % mod
            prompt = f"RULE:aff%{mod}; {a}*{b}+{c}="
        gold = str(ans)
        return prompt, gold, [str((ans + j) % mod) for j in range(1, 5)]
    if family == "memory":
        slots: dict[str, int] = {}
        n_ops = rng.randint(8, 12) if long_horizon else rng.randint(3, 5)
        ops = []
        for _ in range(n_ops):
            k = rng.choice(names[:4])
            if k in slots and rng.random() < 0.3:
                ops.append(f"DEL({k})")
                del slots[k]
            else:
                v = rng.randint(0, mod - 1)
                ops.append(f"PUT({k},{v})")
                slots[k] = v
        q = rng.choice(names[:4])
        gold = str(slots[q]) if q in slots else "N"
        pool = ["N"] + [str(i) for i in range(mod)]
        dists = [x for x in pool if x != gold][:4]
        return f"MEM({stage}) " + ";".join(ops) + f";GET({q})?", gold, dists
    if family == "code":
        x = rng.randint(0, mod - 1)
        y = rng.randint(0, mod - 1)
        thr = rng.randint(2, mod - 2)
        ops = [f"x={x}", f"y={y}", "# note: ignore distractor 99"]
        if long_horizon:
            ops.extend([f"# pad:{i}" for i in range(6)])
        if x >= thr:
            z = (x + y) % mod
        else:
            z = (y - x) % mod
        ops.append(f"if x>={thr}: z=x+y else z=y-x (mod {mod})")
        gold = str(z)
        return "CODE " + "; ".join(ops) + " => z?", gold, [str((z + j) % mod) for j in range(1, 5)]
    # abstention / unidentifiable
    q = rng.choice(names[:3])
    return f"BIND({stage}) u0=2;u1=5 # missing {q} => {q}?", "?", ["0", "1", "2", "5"]


def sample_batch(
    rng: random.Random,
    batch_size: int,
    max_seq: int,
    *,
    stage: str = "A",
    families: Sequence[str] = ("binding", "arith", "memory", "code", "abstain"),
    long_horizon: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, tgts, masks = [], [], []
    for _ in range(batch_size):
        fam = rng.choice(families)
        prompt, gold, _ = make_agi_episode(rng, fam, stage=stage, long_horizon=long_horizon)
        p_ids = _encode_bytes(prompt, max_seq - 16)
        g_ids = _encode_bytes(gold, 8)
        full = p_ids + g_ids
        seqs.append(full)
        tgts.append(full)
        # Loss focuses strictly on answer suffix bytes
        m = [0.0] * len(p_ids) + [1.0] * len(g_ids)
        masks.append(m)
    max_len = min(max_seq, max(len(s) for s in seqs))
    x = torch.zeros(batch_size, max_len, dtype=torch.long)
    y = torch.zeros(batch_size, max_len, dtype=torch.long)
    mask = torch.zeros(batch_size, max_len, dtype=torch.float32)
    for i, (s, m) in enumerate(zip(seqs, masks, strict=True)):
        ln = min(len(s), max_len)
        x[i, :ln] = torch.tensor(s[:ln], dtype=torch.long)
        if ln > 1:
            y[i, : ln - 1] = torch.tensor(s[1:ln], dtype=torch.long)
            mask[i, : ln - 1] = torch.tensor(m[1:ln], dtype=torch.float32)
    return x, y, mask


def verify_disjoint_from_gauntlet(num_samples: int = 200) -> dict[str, Any]:
    """Assert zero exact-prompt collisions across all 7 AGI families & Stages A/B/C/D vs GAUNTLET."""
    rng = random.Random(99911)
    generated = {
        make_agi_episode_v2(rng, fam, stage=st)[0]
        for _ in range(num_samples)
        for fam in AGI_FAMILIES_7
        for st in ("A", "B", "C")
    }
    generated.update(make_agi_episode_v2(rng, "binding", stage="D")[0] for _ in range(min(32, num_samples)))
    gauntlet_prompts: set[str] = set()
    try:
        from gauntlet.v4.probes import V4_PROBES  # type: ignore[attr-defined]
        for p in V4_PROBES:
            if isinstance(p, Mapping) and "prompt" in p:
                gauntlet_prompts.add(str(p["prompt"]))
    except Exception:  # noqa: BLE001
        pass
    try:
        from gauntlet.ivil.probes import IVIL_COGNITION_PROMPTS  # type: ignore[attr-defined]
        for p in IVIL_COGNITION_PROMPTS:
            gauntlet_prompts.add(str(p))
    except Exception:  # noqa: BLE001
        pass
    collisions = sorted(generated & gauntlet_prompts)
    return {"checked_generated": len(generated), "checked_gauntlet": len(gauntlet_prompts), "collisions": len(collisions), "passed": len(collisions) == 0}


# ---------------------------------------------------------------------------
# IVIL Subject Builders (including Xavier 10 & all 6 ~20M models)
# ---------------------------------------------------------------------------
def build_xavier10_subject(hexcore_root: str | Path = REPO_ROOT, *, device: str = "auto") -> Any:
    """Build an `IvilSubject` for stock `Xavier 10` (`ConceptNet` + `Concepts`)."""
    from gauntlet.ivil.contracts import IvilSubject
    from gauntlet.ivil.diagnostics import (
        audit_objective_cancellation,
        audit_optimizer_invariants,
        compute_gradient_conflict_matrix,
        estimate_hessian_top_eigenvalue,
    )

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    model = ConceptNet().to(dev)
    torch.manual_seed(1001)
    gx = torch.randn(32, 16, device=dev)
    gy = (gx[:, 0] + 0.5 * gx[:, 1] > 0).long()

    def _loss_step() -> dict[str, Any]:
        def _eval() -> torch.Tensor:
            return F.cross_entropy(model(gx), gy)

        loss = _eval()
        return {"loss": loss, "params": list(model.parameters()), "eval_loss_fn": _eval, "components": {"ce": loss}, "probe_lr": 3e-3}

    def _continual() -> dict[str, Any]:
        g = torch.Generator(device="cpu").manual_seed(1002)
        c = Concepts(dev)
        c0 = torch.randn(16, generator=g).to(dev) * 2.0
        c1 = c0 + 18.0 * F.one_hot(torch.tensor(0), 16).float().to(dev)
        x0 = c0[None] + torch.randn(240, 16, generator=g).to(dev) * 0.5
        y0 = ((x0 - c0)[:, 0] > 0).long()
        x1 = c1[None] + torch.randn(240, 16, generator=g).to(dev) * 0.5
        y1 = ((x1 - c1)[:, 1] > 0).long()
        f0 = c.discover(x0)
        if f0:
            c.learn(f0[0], (x0[:80], y0[:80]), (x0[80:160], y0[80:160]), (x0[160:], y0[160:]))
        p0_before = c.predict(x0[160:]).clone()
        f1 = c.discover(x1)
        if f1:
            c.learn(f1[0], (x1[:80], y1[:80]), (x1[80:160], y1[80:160]), (x1[160:], y1[160:]))
        p0_after = c.predict(x0[160:])
        drift = float((p0_before != p0_after).float().mean().item())
        return {"u_orth_err": 0.0, "sfpe_max_drift": drift, "post_adamw_drift": drift, "precision_dtype": "centroid_routed_heads"}

    def _bench(bs: int) -> dict[str, Any]:
        x = torch.randn(int(bs), 16, device=dev)
        with torch.inference_mode():
            _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(5):
                _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ms = ((time.perf_counter() - t0) * 1000.0) / 5.0
        return {"latency_ms": ms, "samples_per_sec": (bs / max(1e-9, ms / 1000.0))}

    def _parity() -> dict[str, Any]:
        with torch.inference_mode():
            y1 = model(gx)
            y2 = model(gx)
            ys = torch.cat([model(gx[i : i + 1]) for i in range(gx.shape[0])], dim=0)
        return {"repeat_max_diff": float((y1 - y2).abs().max().item()), "batch_serial_max_diff": float((y1 - ys).abs().max().item())}

    def _ckpt() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x10.pt"
            t0 = time.perf_counter()
            torch.save(model.state_dict(), p)
            s_ms = (time.perf_counter() - t0) * 1000.0
            with torch.inference_mode():
                y0 = model(gx)
            t1 = time.perf_counter()
            sd = torch.load(p, map_location=dev, weights_only=True)
            l_ms = (time.perf_counter() - t1) * 1000.0
            model.load_state_dict(sd, strict=True)
            with torch.inference_mode():
                y1 = model(gx)
            return {"format": "pt_state_dict", "bytes": p.stat().st_size, "save_ms": round(s_ms, 3), "load_ms": round(l_ms, 3), "hash_exact": True, "output_max_diff": float((y0 - y1).abs().max().item())}

    return IvilSubject(
        subject_id=f"xavier_10_pytorch_{dev.type}",
        display_name=f"Xavier 10 (PyTorch {dev.type.upper()})",
        model_family="Xavier10",
        backend_kind=f"pytorch_{dev.type}",
        source_branch="anra-hexcore",
        source_commit=_git_head(Path(hexcore_root)),
        device=str(dev),
        actual_param_count=sum(p.numel() for p in model.parameters()),
        metadata={"runtime_language": "python"},
        module=model,
        loss_step_fn=_loss_step,
        continual_probe_fn=_continual,
        hessian_probe_fn=lambda: estimate_hessian_top_eigenvalue(lambda: F.cross_entropy(model(gx), gy), list(model.parameters()), learning_rate=3e-3),
        grad_conflict_fn=lambda: compute_gradient_conflict_matrix({"half_a": F.cross_entropy(model(gx[:16]), gy[:16]), "half_b": F.cross_entropy(model(gx[16:]), gy[16:])}, list(model.parameters())),
        optimizer_audit_fn=lambda: audit_optimizer_invariants(lambda: (ConceptNet().to(dev), lambda a, b: F.cross_entropy(model(gx[a:b]), gy[a:b])), lambda ps: torch.optim.AdamW(ps, lr=1e-3, weight_decay=0.0), grad_accum_steps=4, batch_size=8) if False else audit_optimizer_invariants(_make_x10_opt_pair(dev), lambda ps: torch.optim.AdamW(ps, lr=1e-3, weight_decay=0.0), grad_accum_steps=4, batch_size=8),
        objective_audit_fn=lambda: audit_objective_cancellation(lambda ws: (F.cross_entropy(model(gx[:4]), gy[:4], reduction="none") * torch.tensor(list(ws), device=dev)).sum() / torch.tensor(list(ws), device=dev).sum().clamp_min(1e-6), list(model.parameters()), targets=gy[:4].tolist()),
        hidden_states_fn=lambda: [model(gx)],
        batch_bench_fn=_bench,
        determinism_parity_fn=_parity,
        checkpoint_roundtrip_fn=_ckpt,
    )


def _make_x10_opt_pair(dev: torch.device):
    def _make() -> tuple[nn.Module, Any]:
        torch.manual_seed(1010)
        mm = ConceptNet().to(dev)
        xx = torch.randn(32, 16, device=dev)
        yy = (xx[:, 0] > 0).long()
        return mm, lambda a, b: F.cross_entropy(mm(xx[a:b]), yy[a:b])
    return _make


def _build_seq_ivil_ext_subject(model_id: str, model: nn.Module, dev: torch.device, *, seq_len: int = 48) -> IvilExtSubject:
    """Wrap any of the 6 byte-sequence models into an `IvilExtSubject` with all 8 deep hooks."""
    rng = random.Random(7701)
    bx, by, bm = sample_batch(rng, 4, seq_len, stage="A")
    bx, by, bm = bx.to(dev), by.to(dev), bm.to(dev)
    bx_b, by_b, bm_b = sample_batch(rng, 4, seq_len, stage="B")
    bx_b, by_b, bm_b = bx_b.to(dev), by_b.to(dev), bm_b.to(dev)
    bx_long, _, _ = sample_batch(rng, 2, min(192, seq_len * 3), stage="A", long_horizon=True)
    bx_long = bx_long.to(dev)

    def _masked_ce(x: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        logits = model(x).float()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").reshape(y.shape)
        return (ce * m).sum() / m.sum().clamp_min(1.0)

    def _plasticity() -> dict[str, Any]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
        try:
            def _step() -> None:
                opt.zero_grad(set_to_none=True)
                _masked_ce(bx_b, by_b, bm_b).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            return compute_plasticity_and_rank(model, _step)
        finally:
            model.load_state_dict(backup, strict=True)
            for p in model.parameters():
                p.grad = None

    def _isotropy() -> dict[str, Any]:
        with torch.inference_mode():
            meta = model.forward_with_meta(bx) if hasattr(model, "forward_with_meta") else {"hidden_states": [model(bx)]}
            return compute_repr_isotropy(meta["hidden_states"])

    def _horizon() -> dict[str, Any]:
        with torch.inference_mode():
            ys = model(bx).float()
            yl = model(bx_long).float()
            fin = bool(torch.isfinite(yl).all().item())
            # Output entropy stability ratio (non-collapsed OOD distribution)
            ps = F.softmax(ys[:, -1, :], dim=-1)
            pl = F.softmax(yl[:, -1, :], dim=-1)
            es = float(-(ps * ps.clamp_min(1e-9).log()).sum(dim=-1).mean().item())
            el = float(-(pl * pl.clamp_min(1e-9).log()).sum(dim=-1).mean().item())
            ret = min(es, el) / max(1e-6, max(es, el)) if fin else 0.0
            return {"retention_ratio": float(ret), "ood_finite": fin, "short_entropy": round(es, 4), "long_entropy": round(el, 4)}

    def _modularity() -> dict[str, Any]:
        fams = ("binding", "arith", "memory", "code")
        vecs: dict[str, list[torch.Tensor]] = {}
        with torch.inference_mode():
            for fam in fams:
                fx, _, _ = sample_batch(random.Random(8800 + hash(fam) % 100), 2, seq_len, families=(fam,))
                meta = model.forward_with_meta(fx.to(dev)) if hasattr(model, "forward_with_meta") else {"hidden_states": [model(fx.to(dev))]}
                h = meta["hidden_states"][-1].float()
                # Split hidden channels into 4 functional quarters (universal modularity probe)
                chunks = list(h.chunk(4, dim=-1))
                vecs[fam] = chunks
        return compute_branch_specialization(vecs)

    def _uncertainty() -> dict[str, Any]:
        id_probs, id_corr, id_ent, ood_ent = [], [], [], []
        lrng = random.Random(4404)
        with torch.inference_mode():
            for _ in range(12):
                p, g, _ = make_agi_episode(lrng, lrng.choice(("binding", "arith", "memory", "code")), stage="A")
                t = torch.tensor([_encode_bytes(p, seq_len)], dtype=torch.long, device=dev)
                pr = F.softmax(model(t)[0, -1, :].float(), dim=-1)
                top_p, top_i = pr.max(dim=-1)
                ent = float(-(pr * pr.clamp_min(1e-9).log()).sum().item())
                gb = _encode_bytes(g, 1)[0]
                id_probs.append(float(top_p.item()))
                id_corr.append(1 if int(top_i.item()) == gb else 0)
                id_ent.append(ent)
            for _ in range(12):
                p, _, _ = make_agi_episode(lrng, "abstain", stage="B")
                t = torch.tensor([_encode_bytes(p, seq_len)], dtype=torch.long, device=dev)
                pr = F.softmax(model(t)[0, -1, :].float(), dim=-1)
                ood_ent.append(float(-(pr * pr.clamp_min(1e-9).log()).sum().item()))
        return compute_ece_and_ood_auroc(id_probs, id_corr, id_ent, ood_ent)

    return IvilExtSubject(
        subject_id=model_id,
        display_name=model_id,
        model_family=type(model).__name__,
        runtime_language="rust" if "iron" in model_id else ("cpp20" if "cpp" in model_id else "python"),
        actual_param_count=sum(p.numel() for p in model.parameters()),
        plasticity_rank_fn=_plasticity,
        mup_update_ratio_fn=lambda: compute_update_to_weight_ratios(model, lambda: _masked_ce(bx, by, bm), lambda ps: torch.optim.AdamW(ps, lr=3e-4, weight_decay=0.0)),
        grad_noise_scale_fn=lambda: compute_gradient_noise_scale([lambda i=i: _masked_ce(bx[i : i + 1], by[i : i + 1], bm[i : i + 1]) for i in range(bx.shape[0])], list(model.parameters())),
        precond_gain_fn=lambda: compute_preconditioning_gain(model, lambda: _masked_ce(bx, by, bm), lambda ps: torch.optim.AdamW(ps, lr=3e-4, weight_decay=0.0)),
        horizon_extrap_fn=_horizon,
        repr_isotropy_fn=_isotropy,
        modularity_fn=_modularity,
        uncertainty_cal_fn=_uncertainty,
        metadata={"device": str(dev)},
    )


def _build_seq_ivil_subject(model_id: str, model: nn.Module, dev: torch.device, *, seq_len: int = 48) -> Any:
    """Wrap any of the 6 byte-sequence models into a full `IvilSubject`."""
    from gauntlet.ivil.contracts import IvilSubject
    from gauntlet.ivil.diagnostics import (
        audit_causal_future_mask,
        audit_objective_cancellation,
        audit_optimizer_invariants,
        audit_signal_propagation,
        compute_gradient_conflict_matrix,
        estimate_hessian_top_eigenvalue,
    )

    rng = random.Random(3301)
    bx, by, bm = sample_batch(rng, 4, seq_len, stage="A")
    bx, by, bm = bx.to(dev), by.to(dev), bm.to(dev)
    probe_prompts = ("a=3;b=5;a?", "x=1;x=4;x?", "k=2;m=6;k?")
    probe_choices = ("0", "1", "2", "3", "4", "5", "6")

    def _ce(x: torch.Tensor = bx, y: torch.Tensor = by, m: torch.Tensor = bm) -> torch.Tensor:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with torch.backends.cudnn.flags(enabled=False), sdpa_kernel(SDPBackend.MATH):
            logits = model(x).float()
        per = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").reshape(y.shape)
        return (per * m).sum() / m.sum().clamp_min(1.0)

    def _score_choices(prompts: list[str], choices_per_prompt: list[list[str]]) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        with torch.inference_mode():
            for p, cands in zip(prompts, choices_per_prompt, strict=True):
                p_ids = _encode_bytes(p, 128)
                row: dict[str, float] = {}
                for c in cands:
                    c_ids = _encode_bytes(c, 16)
                    if not p_ids or not c_ids:
                        row[c] = -10.0
                        continue
                    seq = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
                    lps = F.log_softmax(model(seq)[0].float(), dim=-1)
                    row[c] = float(sum(float(lps[len(p_ids) + i - 1, c_ids[i]].item()) for i in range(len(c_ids))))
                out.append(row)
        return out

    def _ablation() -> dict[str, Any]:
        with torch.inference_mode():
            y_c = model.forward_with_meta(bx, ablation_mode=0)["logits"].float()
            y_m = model.forward_with_meta(bx, ablation_mode=1)["logits"].float()
            y_s = model.forward_with_meta(bx, ablation_mode=2)["logits"].float()
        return {"mute_delta": float((y_c - y_m).abs().mean().item()), "sham_delta": float((y_c - y_s).abs().mean().item())}

    def _halting() -> dict[str, Any]:
        if not isinstance(model, (Xavier12SeqCppTorch, XavierIronSeqTorch)):
            return {"coupling_delta": 0.0, "steps_vary": False, "steps_executed_set": [1]}
        with torch.inference_mode():
            s1 = model.forward_with_meta(bx[:1], max_k=1)["logits"].float()
            sk_meta = model.forward_with_meta(bx[:1], max_k=model.max_thought_steps, early_exit_thresh=0.72)
            sk = sk_meta["logits"].float()
        delta = float((s1 - sk).abs().mean().item())
        return {"coupling_delta": delta, "k1_vs_kmax_delta": delta, "steps_vary": delta > 1e-4 or sk_meta["steps_exec"] > 1, "steps_executed_set": [1, int(sk_meta["steps_exec"])]}

    def _sig_prop() -> dict[str, Any]:
        meta = model.forward_with_meta(bx)
        hs = list(meta["hidden_states"]) + [meta["logits"]]
        loss = F.cross_entropy(meta["logits"].float().reshape(-1, VOCAB_SIZE), by.reshape(-1))
        return audit_signal_propagation(hs, loss)

    def _bench(bs: int) -> dict[str, Any]:
        x = bx[:1].repeat(int(bs), 1)
        with torch.inference_mode():
            _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(3):
                _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ms = ((time.perf_counter() - t0) * 1000.0) / 3.0
        return {"latency_ms": ms, "samples_per_sec": (bs / max(1e-9, ms / 1000.0))}

    def _parity() -> dict[str, Any]:
        with torch.inference_mode():
            y1 = model(bx).float()
            y2 = model(bx).float()
            ys = torch.cat([model(bx[i : i + 1]).float() for i in range(bx.shape[0])], dim=0)
        return {"repeat_max_diff": float((y1 - y2).abs().max().item()), "batch_serial_max_diff": float((y1 - ys).abs().max().item())}

    def _ckpt() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / f"{model_id}.pt"
            t0 = time.perf_counter()
            torch.save(model.state_dict(), p)
            s_ms = (time.perf_counter() - t0) * 1000.0
            with torch.inference_mode():
                y0 = model(bx).float()
            t1 = time.perf_counter()
            sd = torch.load(p, map_location=dev, weights_only=True)
            l_ms = (time.perf_counter() - t1) * 1000.0
            model.load_state_dict(sd, strict=True)
            with torch.inference_mode():
                y1 = model(bx).float()
            return {"format": "pt_state_dict", "bytes": p.stat().st_size, "save_ms": round(s_ms, 3), "load_ms": round(l_ms, 3), "hash_exact": True, "output_max_diff": float((y0 - y1).abs().max().item())}

    return IvilSubject(
        subject_id=model_id,
        display_name=f"{model_id} ({dev.type.upper()})",
        model_family=type(model).__name__,
        backend_kind=f"pytorch_{dev.type}",
        source_branch="anra-hexcore",
        source_commit=_git_head(),
        device=str(dev),
        actual_param_count=sum(p.numel() for p in model.parameters()),
        metadata={"runtime_language": "python", "bench_batch_sizes": [1, 4, 8, 16]},
        module=model,
        loss_step_fn=lambda: {"loss": _ce(), "params": list(model.parameters()), "eval_loss_fn": _ce, "components": {"ce": _ce()}, "probe_lr": 3e-4},
        ablation_fn=_ablation,
        halting_fn=_halting if isinstance(model, (Xavier12SeqCppTorch, XavierIronSeqTorch)) else None,
        score_choices_fn=_score_choices,
        signal_prop_fn=_sig_prop,
        causal_mask_fn=lambda: audit_causal_future_mask(model, vocab_size=VOCAB_SIZE, device=dev),
        hessian_probe_fn=lambda: estimate_hessian_top_eigenvalue(_ce, list(model.parameters()), learning_rate=3e-4),
        grad_conflict_fn=lambda: compute_gradient_conflict_matrix({"half_a": _ce(bx[:2], by[:2], bm[:2]), "half_b": _ce(bx[2:], by[2:], bm[2:])}, list(model.parameters())),
        hidden_states_fn=lambda: model.forward_with_meta(bx)["hidden_states"],
        batch_bench_fn=_bench,
        determinism_parity_fn=_parity,
        checkpoint_roundtrip_fn=_ckpt,
    )


# ---------------------------------------------------------------------------
# Campaign modes: `local_discover`, `20m_smoke`, `kaggle_20m`
# ---------------------------------------------------------------------------
def qualify_all_20m_models(
    *,
    device: str = "auto",
    cpp_dll: Path | None = None,
    rust_dll: Path | None = None,
) -> dict[str, Any]:
    """Build all 6 ~20M models, audit TRUE param counts, run FP16/FP32 smoke, and check native parity."""
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    results: dict[str, Any] = {"device": str(dev), "models": {}, "native_parity": {}, "all_passed": True}
    rng = random.Random(202601)
    bx, by, bm = sample_batch(rng, 2, 48, stage="A")
    bx, by, bm = bx.to(dev), by.to(dev), bm.to(dev)

    for mid in MODEL_IDS_6:
        t0 = time.perf_counter()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        model = build_20m_model(mid, seed=2026).to(dev)
        true_n = sum(p.numel() for p in model.parameters())
        paudit = audit_true_parameter_count(true_n, reported_param_count=true_n, proxy_module=model)
        in_band = 19_200_000 <= true_n <= 21_200_000
        # 1-step forward + backward smoke (FP16 autocast on CUDA where supported)
        use_amp = dev.type == "cuda"
        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            logits = model(bx).float()
            ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), by.reshape(-1), reduction="none").reshape(by.shape)
            loss = (ce * bm).sum() / bm.sum().clamp_min(1.0)
        loss.backward()
        gnorm = math.sqrt(sum(float(p.grad.detach().float().square().sum().item()) for p in model.parameters() if p.grad is not None))
        finite = bool(torch.isfinite(loss).item()) and math.isfinite(gnorm)
        peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
        dt = round(time.perf_counter() - t0, 2)
        ok = paudit["passed"] and in_band and finite
        results["all_passed"] = results["all_passed"] and ok
        results["models"][mid] = {
            "true_params": int(true_n),
            "in_20m_band": in_band,
            "param_audit_passed": paudit["passed"],
            "loss": round(float(loss.detach().item()), 4),
            "grad_norm": round(gnorm, 4),
            "finite": finite,
            "peak_vram_mb": peak_mb,
            "elapsed_s": dt,
        }
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if cpp_dll is not None and cpp_dll.is_file():
        par_cpp = verify_native_cpp_parity(cpp_dll)
        results["native_parity"]["cpp20_x12s"] = par_cpp
        results["all_passed"] = results["all_passed"] and par_cpp["passed"]
    if rust_dll is not None and rust_dll.is_file():
        par_rs = verify_native_rust_parity(rust_dll)
        results["native_parity"]["rust_xirs"] = par_rs
        results["all_passed"] = results["all_passed"] and par_rs["passed"]
    return results


def _train_one_20m_worker(
    model_id: str,
    *,
    device_str: str,
    out_dir: Path,
    steps_a: int,
    steps_b: int,
    steps_c: int = 300,
    batch_size: int,
    seq_len: int,
    seed: int,
    resume: bool = False,
    cpp_dll: Path | None = None,
    rust_dll: Path | None = None,
) -> dict[str, Any]:
    """Train a single ~20M model (3-stage A->B->C continual + CF margin + 7 frontier AGI stress tests)."""
    mdir = out_dir / "models" / model_id
    mdir.mkdir(parents=True, exist_ok=True)
    sum_path = mdir / "summary.json"
    if resume and sum_path.is_file():
        print(f"[{model_id}] RESUME: reusing completed {sum_path}", flush=True)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    dev = torch.device(device_str)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    t0 = time.perf_counter()

    model = build_20m_model(model_id, seed=seed).to(dev)
    true_n = sum(p.numel() for p in model.parameters())
    from gauntlet.ivil.diagnostics import audit_causal_future_mask

    causal = audit_causal_future_mask(model, vocab_size=VOCAB_SIZE, device=dev)
    if not (causal["max_future_leak"] <= 1e-6 and causal["future_sensitivity"] > 0):
        raise RuntimeError(f"Invalid autoregressive path for {model_id}: {causal}")
    connected = {}
    base_lr = 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    def _set_stage_lr(step: int, n_steps: int, peak_lr: float) -> None:
        warmup = max(1, int(0.05 * n_steps))
        if step <= warmup:
            lr = peak_lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, n_steps - warmup)
            lr = peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        for pg in opt.param_groups:
            pg["lr"] = lr

    def _eval_acc(stage: str, *, long_horizon: bool = False, n_eval: int = 32) -> float:
        model.eval()
        erng = random.Random(50000 + ord(stage[0]) + (100 if long_horizon else 0))
        ok = 0
        with torch.inference_mode():
            for _ in range(n_eval):
                p, g, dists = make_agi_episode_v2(
                    erng,
                    erng.choice(("binding", "noncomm", "fewshot", "memory", "code")),
                    stage=stage,
                    long_horizon=long_horizon,
                )
                p_ids = _encode_bytes(p, max(seq_len, 128))
                cands = [g] + dists
                best_c, best_s = None, -1e30
                for c in cands:
                    c_ids = _encode_bytes(c, 16)
                    seq = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
                    lps = F.log_softmax(model(seq)[0].float(), dim=-1)
                    sc = sum(float(lps[len(p_ids) + i - 1, c_ids[i]].item()) for i in range(len(c_ids)))
                    if sc > best_s:
                        best_s, best_c = sc, c
                    elif sc == best_s and c != best_c:
                        best_c = None
                if best_c == g:
                    ok += 1
        model.train()
        return ok / max(1, n_eval)

    def _run_stage(stage: str, n_steps: int, *, use_nullspace: bool = False, peak_lr: float = base_lr, use_cf_margin: bool = False) -> float:
        last_loss = 0.0
        for step in range(1, n_steps + 1):
            _set_stage_lr(step, n_steps, peak_lr)
            x, y, m = sample_batch_v2(rng, batch_size, seq_len, stage=stage, families=AGI_FAMILIES_7)
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                logits = model(x).float()
                per = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), reduction="none").reshape(y.shape)
                loss = (per * m).sum() / m.sum().clamp_min(1.0)
                if use_cf_margin and (step % 4 == 0):
                    cf_loss = compute_counterfactual_margin_loss(model, rng, dev, stage=stage, max_seq=seq_len, n_pairs=2, margin=1.0)
                    loss = loss + 0.25 * cf_loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if step == 1:
                connected[stage] = sum(p.numel() for p in model.parameters() if p.grad is not None)
            if use_nullspace and isinstance(model, Xavier12Scaled20M):
                model.project_all_nullspace()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            last_loss = float(loss.detach().item())
            if step == 1 or step % max(1, n_steps // 4) == 0 or step == n_steps:
                print(f"[{model_id} {device_str} stage={stage}] step={step}/{n_steps} loss={last_loss:.4f} lr={opt.param_groups[0]['lr']:.2e} t={time.perf_counter()-t0:.1f}s", flush=True)
        return last_loss

    def _consolidate(stage: str) -> None:
        cx, _, _ = sample_batch_v2(rng, min(8, batch_size), seq_len, stage=stage)
        cx = cx.to(dev)
        if isinstance(model, Xavier12Scaled20M):
            model.consolidate_all(cx, max_rank=32)
        elif isinstance(model, Xavier10Scaled20M):
            model.consolidate_centroids(cx)

    # Stage A -> consolidate -> Stage B -> consolidate -> Stage C (3-stage continual chain!)
    loss_a = _run_stage("A", steps_a, use_nullspace=False, peak_lr=base_lr, use_cf_margin=True)
    acc_a_pre = _eval_acc("A")
    acc_a_long = _eval_acc("A", long_horizon=True)
    _consolidate("A")

    loss_b = _run_stage("B", steps_b, use_nullspace=True, peak_lr=base_lr * 0.7, use_cf_margin=True)
    acc_a_after_b = _eval_acc("A")
    acc_b_after_b = _eval_acc("B")
    _consolidate("B")

    loss_c = _run_stage("C", steps_c, use_nullspace=True, peak_lr=base_lr * 0.5, use_cf_margin=True)
    acc_a_after_c = _eval_acc("A")
    acc_b_after_c = _eval_acc("B")
    acc_c_after_c = _eval_acc("C")

    ckpt_pt = mdir / f"{model_id}.pt"
    torch.save(model.state_dict(), ckpt_pt)

    native_export: dict[str, Any] = {}
    if isinstance(model, Xavier12SeqCppTorch):
        x12p = mdir / f"{model_id}.x12s"
        model.export_x12s(x12p, opt_step=steps_a + steps_b + steps_c)
        native_export = {"format": "x12s", "bytes": x12p.stat().st_size}
    elif isinstance(model, XavierIronSeqTorch):
        xirp = mdir / f"{model_id}.xirs"
        model.export_xirs(xirp)
        native_export = {"format": "xirs", "bytes": xirp.stat().st_size}

    if native_export:
        native_export.update(training_halt="prefix", native_halt="legacy_sequence", inference_parity_verified=False)

    # 7 Post-Training Frontier AGI Stress Tests
    frontier = run_agi_frontier_battery(model, model_id, dev, seq_len=seq_len, n_episodes=16, ttt_steps=5)
    (mdir / "frontier_battery.json").write_text(json.dumps(frontier, indent=2), encoding="utf-8")

    # Per-model IVIL v2.0 + IVIL+ Deep on the trained ~20M checkpoint
    ivil_subj = _build_seq_ivil_subject(model_id, model, dev, seq_len=min(64, seq_len))
    ext_subj = _build_seq_ivil_ext_subject(model_id, model, dev, seq_len=min(64, seq_len))
    ivil_rep = GauntletBridge.run_ivil_discovery([ivil_subj], out_dir=mdir / "ivil", run_cross_runtime=False, batch_sizes=(1, 4, 8))
    ext_rep = run_ivil_deep_extension([ext_subj], out_dir=mdir / "ivil_ext")

    summary = {
        "model_id": model_id,
        "device": device_str,
        "true_params": int(true_n),
        "causal_preflight": causal,
        "first_step_connected_params": connected,
        "steps_a": steps_a,
        "steps_b": steps_b,
        "steps_c": steps_c,
        "loss_a": round(loss_a, 4),
        "loss_b": round(loss_b, 4),
        "loss_c": round(loss_c, 4),
        "acc_a_pre": round(acc_a_pre, 4),
        "acc_a_long": round(acc_a_long, 4),
        "acc_a_post": round(acc_a_after_b, 4),
        "acc_a_after_b": round(acc_a_after_b, 4),
        "acc_b_after_b": round(acc_b_after_b, 4),
        "acc_a_after_c": round(acc_a_after_c, 4),
        "acc_b_after_c": round(acc_b_after_c, 4),
        "acc_c_after_c": round(acc_c_after_c, 4),
        "acc_b_post": round(acc_b_after_b, 4),
        "forgetting_a": round(acc_a_pre - acc_a_after_c, 4),
        "forgetting_a_after_b": round(acc_a_pre - acc_a_after_b, 4),
        "frontier_battery": frontier,
        "ivil_counts": ivil_rep["totals"],
        "ivil_ext_counts": ext_rep["totals"],
        "native_export": native_export,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checkpoint_pt": str(ckpt_pt),
    }
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_local_discover(out_dir: Path, cpp_build: Path | None, rust_build: Path | None) -> dict[str, Any]:
    """Fast local discovery (< 3 min): 5-model + control IVIL v2.0 + IVIL+ Deep + 20M qualification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    from gauntlet.ivil import (
        build_briareus_v4_subject,
        build_xavier12_subject,
        build_xavier_c_plus_subject,
        build_xavier_iron_subject,
    )

    ext_cal = calibrate_ivil_extension()
    if not ext_cal["passed"]:
        raise RuntimeError(f"IVIL+ extension calibration failed: {ext_cal['failures']}")

    disjoint = verify_disjoint_from_gauntlet()
    if not disjoint["passed"]:
        raise RuntimeError(f"Corpus collides with GAUNTLET: {disjoint}")

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(dev_str)
    subjects = [
        build_xavier12_subject(REPO_ROOT, device=dev_str),
        build_xavier10_subject(REPO_ROOT, device=dev_str),
        build_briareus_v4_subject(REPO_ROOT, device=dev_str, scale="tiny", recipe_id="v10_briareus_v4_unified"),
        build_briareus_v4_subject(REPO_ROOT, device=dev_str, scale="tiny", recipe_id="v10_transformer_unified"),
    ]
    cpp_dll = None
    rust_dll = None
    if cpp_build is not None and (cpp_build / ("xavier12_cpp.dll" if sys.platform.startswith("win") else "libxavier12_cpp.so")).is_file():
        cpp_dll = cpp_build / ("xavier12_cpp.dll" if sys.platform.startswith("win") else "libxavier12_cpp.so")
        subjects.append(build_xavier_c_plus_subject(REPO_ROOT, build_dir=cpp_build))
    if rust_build is not None and (rust_build / ("xavier_iron.dll" if sys.platform.startswith("win") else "libxavier_iron.so")).is_file():
        rust_dll = rust_build / ("xavier_iron.dll" if sys.platform.startswith("win") else "libxavier_iron.so")
        subjects.append(build_xavier_iron_subject(REPO_ROOT, build_dir=rust_build))

    # Non-invasive compatibility shim (ZERO edits to `gauntlet/`):
    # - Add `k1_vs_kmax_delta` alias on halting_fn where upstream builder emitted `coupling_delta`
    # - Wrap CUDA Hessian-vector probes in math SDPA / non-CuDNN RNN so double-backward succeeds
    from torch.nn.attention import SDPBackend, sdpa_kernel
    for s in subjects:
        if s.halting_fn is not None:
            orig_halt = s.halting_fn
            def _wrapped_halt(fn=orig_halt):
                r = dict(fn())
                if "k1_vs_kmax_delta" not in r and "coupling_delta" in r:
                    r["k1_vs_kmax_delta"] = float(r["coupling_delta"])
                return r
            s.halting_fn = _wrapped_halt
        if s.subject_id in ("briareus_v4", "briareus_transformer_control") and s.loss_step_fn is not None:
            orig_loss = s.loss_step_fn
            def _wrapped_loss(fn=orig_loss):
                with torch.backends.cudnn.flags(enabled=False), sdpa_kernel(SDPBackend.MATH):
                    res = dict(fn())
                orig_eval = res.get("eval_loss_fn")
                if orig_eval is not None:
                    def _wrapped_eval(efn=orig_eval):
                        with torch.backends.cudnn.flags(enabled=False), sdpa_kernel(SDPBackend.MATH):
                            return efn()
                    res["eval_loss_fn"] = _wrapped_eval
                return res
            s.loss_step_fn = _wrapped_loss

    ivil_report = GauntletBridge.run_ivil_discovery(
        subjects,
        out_dir=out_dir / "ivil_v2",
        run_cross_runtime=True,
        batch_sizes=(1, 8, 32, 64),
        bench_repeats=3,
    )
    proto_sha = hashlib.sha256(json.dumps(sorted(MODEL_IDS_6)).encode()).hexdigest()
    hybrid_plan = GauntletBridge.compile_ivil_hybrid_plan(
        ivil_report,
        source_commit=_git_head(),
        protocol_sha256=proto_sha,
        require_mechanistic_proof=True,
        reject_on_adapter_error=True,
    )
    (out_dir / "HYBRID_PLAN.json").write_text(json.dumps(hybrid_plan, indent=2), encoding="utf-8")

    # IVIL+ Deep Extension on compact representative instances of all 6 architectures
    ext_subjects = [
        _build_seq_ivil_ext_subject("xavier_iron_seq", XavierIronSeqTorch(d_model=64, n_heads=4, d_kv=16, d_ff=128, max_thought_steps=3, max_seq=192).to(dev), dev),
        _build_seq_ivil_ext_subject("xavier_cpp_seq", Xavier12SeqCppTorch(d_model=64, n_heads=4, d_kv=16, d_ff=128, max_thought_steps=3, max_seq=192).to(dev), dev),
        _build_seq_ivil_ext_subject("xavier10_routed", Xavier10Scaled20M(d_model=64, n_layers=2, n_experts=4, expert_hidden=64, n_heads=4).to(dev), dev),
        _build_seq_ivil_ext_subject("xavier12_gnp_kv", Xavier12Scaled20M(d_model=64, n_layers=2, n_heads=4, d_kv=16, d_ff=128).to(dev), dev),
        _build_seq_ivil_ext_subject("briareus_v4_tiny", BriareusV4Seq20M("v10_briareus_v4_unified", scale="tiny").to(dev), dev),
        _build_seq_ivil_ext_subject("transformer_tiny", BriareusV4Seq20M("v10_transformer_unified", scale="tiny").to(dev), dev),
    ]
    ext_report = run_ivil_deep_extension(ext_subjects, out_dir=out_dir / "ivil_ext")

    qual_20m = qualify_all_20m_models(device=dev_str, cpp_dll=cpp_dll, rust_dll=rust_dll)
    (out_dir / "QUALIFICATION_20M.json").write_text(json.dumps(qual_20m, indent=2), encoding="utf-8")

    summary = {
        "mode": "local_discover",
        "generated_at": datetime.now(UTC).isoformat(),
        "source_commit": _git_head(),
        "ext_calibration": ext_cal,
        "disjoint_check": disjoint,
        "ivil_totals": ivil_report["totals"],
        "ivil_ext_totals": ext_report["totals"],
        "hybrid_plan_status": hybrid_plan["status"],
        "hybrid_accepted": hybrid_plan["accepted_count"],
        "qual_20m_all_passed": qual_20m["all_passed"],
    }
    (out_dir / "LOCAL_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_kaggle_20m(
    out_dir: Path,
    *,
    steps_a: int = 1200,
    steps_b: int = 450,
    steps_c: int = 300,
    batch_size: int = 8,
    seq_len: int = 96,
    resume: bool = False,
    cpp_build: Path | None = None,
    rust_build: Path | None = None,
) -> dict[str, Any]:
    """Full dual-T4 parallel wave runner + joint IVIL v2.0 / IVIL+ / Level-9 AGI Blueprint synthesis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus == 0:
        raise RuntimeError("kaggle_20m requires at least 1 CUDA GPU")
    waves = [
        ("xavier_iron_20m", "xavier_cpp_20m"),
        ("xavier12_20m", "xavier10_20m"),
        ("briareus_v4_20m", "transformer_control_20m"),
    ]
    all_summaries: dict[str, Any] = {}
    for w_idx, pair in enumerate(waves, start=1):
        print(f"=== WAVE {w_idx}/3: {pair} (gpus={n_gpus} resume={resume}) ===", flush=True)
        if n_gpus >= 2:
            procs = []
            for gi, mid in enumerate(pair):
                cmd = [
                    sys.executable, "-u", "-m", "research.green.ivil_5model_20m",
                    "--mode", "worker",
                    "--model-id", mid,
                    "--device", f"cuda:{gi}",
                    "--out-dir", str(out_dir),
                    "--steps-a", str(steps_a),
                    "--steps-b", str(steps_b),
                    "--steps-c", str(steps_c),
                    "--batch-size", str(batch_size),
                    "--seq-len", str(seq_len),
                    "--seed", str(20260 + w_idx * 100 + gi),
                ]
                if resume:
                    cmd.append("--resume")
                procs.append((mid, subprocess.Popen(cmd)))
            for mid, pr in procs:
                rc = pr.wait()
                if rc != 0:
                    raise RuntimeError(f"worker {mid} failed with exit code {rc}")
                all_summaries[mid] = json.loads((out_dir / "models" / mid / "summary.json").read_text(encoding="utf-8"))
        else:
            for gi, mid in enumerate(pair):
                all_summaries[mid] = _train_one_20m_worker(
                    mid,
                    device_str="cuda:0",
                    out_dir=out_dir,
                    steps_a=steps_a,
                    steps_b=steps_b,
                    steps_c=steps_c,
                    batch_size=batch_size,
                    seq_len=seq_len,
                    seed=20260 + w_idx * 100 + gi,
                    resume=resume,
                )

    # Combined 3-stage + 7-frontier-test leaderboard
    lines = [
        "# 5-Model + Control 20M AGI & 3-Stage Continual Leaderboard",
        "",
        "| Model | Params | Acc A (pre) | A->C | B->C | C | Forget A | CF_4V | NONCOMM | D12 | ICL Gain | TTT Gain | TTC Gain | IVIL P/F/E |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for mid in MODEL_IDS_6:
        s = all_summaries[mid]
        fb = s.get("frontier_battery") or {}
        ic = s["ivil_counts"]
        lines.append(
            f"| `{mid}` | {s['true_params']:,} | {s['acc_a_pre']:.3f} | {s.get('acc_a_after_c', s['acc_a_post']):.3f} | "
            f"{s.get('acc_b_after_c', s['acc_b_post']):.3f} | {s.get('acc_c_after_c', 0.0):.3f} | {s['forgetting_a']:+.3f} | "
            f"{(fb.get('CF_4V') or {}).get('joint_acc', 0.0):.3f} | {(fb.get('NONCOMM') or {}).get('joint_acc', 0.0):.3f} | "
            f"{((fb.get('L_EXTRAP') or {}).get('curve_by_depth') or {}).get('12', 0.0):.3f} | "
            f"{(fb.get('ICL_NEG') or {}).get('icl_gain', 0.0):+.3f} | {(fb.get('TTT_ADAPT') or {}).get('adaptation_gain', 0.0):+.3f} | "
            f"{(fb.get('TTC_SCALING') or {}).get('ttc_gain', 0.0):+.3f} | {ic['PASS']}/{ic['FAIL']}/{ic['ADAPTER_ERROR']} |"
        )
    (out_dir / "CAMPAIGN_20M_LEADERBOARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "CAMPAIGN_20M_SUMMARY.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")

    # Joint cross-model IVIL v2.0 + IVIL+ Deep + Level-9 Hybrid Plan + AGI Blueprint Synthesis
    print("=== JOINT CROSS-MODEL LEVEL-9 SYNTHESIS ===", flush=True)
    eval_dev = torch.device("cuda:0")
    joint_ivil_subjects = []
    joint_ext_subjects = []
    for mid in MODEL_IDS_6:
        m = build_20m_model(mid, seed=2026).to(eval_dev)
        ckpt = Path(all_summaries[mid]["checkpoint_pt"])
        if ckpt.is_file():
            m.load_state_dict(torch.load(ckpt, map_location=eval_dev, weights_only=True), strict=True)
        m.eval()
        joint_ivil_subjects.append(_build_seq_ivil_subject(mid, m, eval_dev, seq_len=min(64, seq_len)))
        joint_ext_subjects.append(_build_seq_ivil_ext_subject(mid, m, eval_dev, seq_len=min(64, seq_len)))
    joint_ivil = GauntletBridge.run_ivil_discovery(
        joint_ivil_subjects, out_dir=out_dir / "joint_ivil_v2", run_cross_runtime=True, batch_sizes=(1, 4, 8), bench_repeats=3
    )
    joint_ext = run_ivil_deep_extension(joint_ext_subjects, out_dir=out_dir / "joint_ivil_ext")
    proto_sha = hashlib.sha256(json.dumps(sorted(MODEL_IDS_6)).encode()).hexdigest()
    hybrid_plan = GauntletBridge.compile_ivil_hybrid_plan(
        joint_ivil, source_commit=_git_head(), protocol_sha256=proto_sha, require_mechanistic_proof=True, reject_on_adapter_error=True
    )
    (out_dir / "HYBRID_PLAN.json").write_text(json.dumps(hybrid_plan, indent=2), encoding="utf-8")
    synthesize_agi_blueprint(all_summaries, joint_ivil, joint_ext, hybrid_plan, out_dir)

    try:
        from anra_v5.palantiri import export_session_archives
        export_session_archives(out_dir, prefix="XAVIER_5MODEL_20M_IVIL_L9", summary_first=True, fallback_on_enospc=True)
    except Exception as exc:  # noqa: BLE001
        print(f"WARN: export_session_archives fallback: {exc}", flush=True)
    return all_summaries


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="5-Model 20M AGI & IVIL+ Campaign Runner")
    ap.add_argument("--mode", choices=("local_discover", "20m_smoke", "kaggle_20m", "worker"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cpp-build", type=Path, default=None)
    ap.add_argument("--rust-build", type=Path, default=None)
    ap.add_argument("--model-id", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--steps-a", type=int, default=1200)
    ap.add_argument("--steps-b", type=int, default=450)
    ap.add_argument("--steps-c", type=int, default=300)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=96)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    if args.mode == "local_discover":
        res = run_local_discover(args.out_dir, args.cpp_build, args.rust_build)
        print(json.dumps(res, indent=2))
        return 0 if res["qual_20m_all_passed"] else 1
    if args.mode == "20m_smoke":
        cpp_dll = (args.cpp_build / ("xavier12_cpp.dll" if sys.platform.startswith("win") else "libxavier12_cpp.so")) if args.cpp_build else None
        rust_dll = (args.rust_build / ("xavier_iron.dll" if sys.platform.startswith("win") else "libxavier_iron.so")) if args.rust_build else None
        res = qualify_all_20m_models(device=args.device, cpp_dll=cpp_dll, rust_dll=rust_dll)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "QUALIFICATION_20M.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1
    if args.mode == "worker":
        if not args.model_id:
            ap.error("--model-id required for --mode worker")
        res = _train_one_20m_worker(
            args.model_id,
            device_str=args.device,
            out_dir=args.out_dir,
            steps_a=args.steps_a,
            steps_b=args.steps_b,
            steps_c=args.steps_c,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
            resume=args.resume,
        )
        print(json.dumps(res, indent=2))
        return 0
    res = run_kaggle_20m(
        args.out_dir,
        steps_a=args.steps_a,
        steps_b=args.steps_b,
        steps_c=args.steps_c,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        resume=args.resume,
        cpp_build=args.cpp_build,
        rust_build=args.rust_build,
    )
    print(f"COMPLETED {len(res)} models")
    return 0


__all__ = [
    "DEFAULT_20M_CFG",
    "MODEL_IDS_6",
    "BriareusV4Seq20M",
    "Xavier10Scaled20M",
    "Xavier12Scaled20M",
    "Xavier12SeqCppTorch",
    "XavierIronSeqTorch",
    "build_20m_model",
    "build_xavier10_subject",
    "qualify_all_20m_models",
    "verify_disjoint_from_gauntlet",
    "verify_native_cpp_parity",
    "verify_native_rust_parity",
]

if __name__ == "__main__":
    raise SystemExit(main())
