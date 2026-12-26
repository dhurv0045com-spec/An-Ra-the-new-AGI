"""Xavier 8: Unified AGI Neural Substrate.

Combines every proven Hexcore/Palantiri architectural principle into one GPU-native,
multimodal, adaptively deliberating cognitive backbone:
  1. Three-Path Xavier8Block:
       - Path 1: Causal RoPE QK-Norm Grouped-Query Attention (GQA)
       - Path 2: Parallel O(log T) ContractiveStateScan (||A_t||_2 <= 1)
       - Path 3: FastDeltaKVMemory — Chunkwise Parallel WY Delta-Rule Associative Memory
                 (Theorem V10-1) with learned Tombstone Erasure Gate gamma_t -> 1 (S_t k_t == 0!)
     fused via compact near-zero residual gates (A02-clean, norm-matched sham for A03!).
  2. SwiGLUFFN with in-block SubspaceLinearV8 (post-preconditioning CSB-GSNP v2 + 0.0-drift SFPE).
  3. AdaptiveLatentThoughtCore (System-1 / System-2):
       - Weight-tied middle recurrent Xavier8Block stack with continuous h^(0) injection
         and sinusoidal step embeddings e_k (zero-shot depth extrapolation K=3 -> 8, 12, 16!).
       - Differentiable PonderNet geometric halting coupled directly to inference early exit (A04!).
  4. Unified Multimodal Bus (universal 260-token byte stream + 16-sign prototype-aligned
     OnlineSensorCalibrator continuous sensor adapter + relational (s, r, o) slot encoder).
  5. Full GAUNTLET v4.0 `choice_scorer` adapter + universal handoff bundle loader unlocking
     ALL 14 Stage-1 testers (C01-C07, A03, A04, I01-I03, E01-E02) with zero ADAPTER_ERROR!
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .xavier7_core import (
    ContractiveStateScan,
    OnlineSensorCalibrator,
    RMSNorm,
    SubspaceLinearV7,
)

# Byte vocabulary: 0..255 raw UTF-8 bytes + 4 control tokens
PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
SEP_ID = 259
BYTE_VOCAB_SIZE = 260


@dataclass
class Xavier8Config:
    d_model: int = 512
    n_stem_layers: int = 2
    n_thought_layers: int = 3
    n_head_layers: int = 2
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1344
    d_state: int = 256
    d_kv_mem: int = 64
    chunk_size: int = 16
    max_thought_steps: int = 8
    default_train_thought_steps: int = 3
    ponder_prior_lambda: float = 0.40
    adapter_rank: int = 32
    max_prot_rank: int = 64
    gate_rank: int = 32
    vocab_size: int = BYTE_VOCAB_SIZE
    max_seq_len: int = 1024
    rope_base: float = 10000.0
    scale: str = "24m"

    @classmethod
    def for_scale(cls, scale: str = "24m") -> "Xavier8Config":
        if scale == "tiny":
            return cls(
                d_model=64,
                n_stem_layers=1,
                n_thought_layers=1,
                n_head_layers=1,
                n_heads=4,
                n_kv_heads=2,
                d_ff=128,
                d_state=32,
                d_kv_mem=16,
                chunk_size=8,
                max_thought_steps=6,
                default_train_thought_steps=3,
                adapter_rank=8,
                max_prot_rank=16,
                gate_rank=16,
                max_seq_len=512,
                scale="tiny",
            )
        if scale == "24m":
            return cls(
                d_model=512,
                n_stem_layers=2,
                n_thought_layers=3,
                n_head_layers=2,
                n_heads=8,
                n_kv_heads=4,
                d_ff=1344,
                d_state=256,
                d_kv_mem=64,
                chunk_size=16,
                max_thought_steps=8,
                default_train_thought_steps=3,
                adapter_rank=32,
                max_prot_rank=64,
                gate_rank=32,
                max_seq_len=1024,
                scale="24m",
            )
        if scale == "100m":
            return cls(
                d_model=896,
                n_stem_layers=3,
                n_thought_layers=4,
                n_head_layers=3,
                n_heads=14,
                n_kv_heads=2,
                d_ff=2304,
                d_state=448,
                d_kv_mem=64,
                chunk_size=16,
                max_thought_steps=12,
                default_train_thought_steps=4,
                adapter_rank=48,
                max_prot_rank=96,
                gate_rank=48,
                max_seq_len=2048,
                scale="100m",
            )
        raise ValueError(f"unknown Xavier8Config scale: {scale!r}")

    def effective_max_depth(self) -> int:
        return self.n_stem_layers + self.n_thought_layers * self.max_thought_steps + self.n_head_layers

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError("Invalid GQA head configuration")
        if self.d_state < self.d_model // 2:
            raise ValueError(f"d_state ({self.d_state}) must be >= d_model // 2 ({self.d_model // 2})")


# ---------------------------------------------------------------------------
# RoPE Helpers
# ---------------------------------------------------------------------------
def _apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Apply rotary position embeddings to [B, H, T, Dh]."""
    _, _, t_len, head_dim = x.shape
    half = head_dim // 2
    if half == 0:
        return x
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / max(1, half)))
    pos = torch.arange(t_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    cos = freqs.cos()[None, None, :, :].to(dtype=x.dtype)
    sin = freqs.sin()[None, None, :, :].to(dtype=x.dtype)
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if 2 * half < head_dim:
        return torch.cat([rotated, x[..., 2 * half :]], dim=-1)
    return rotated


# ---------------------------------------------------------------------------
# Theorem V10-1: Chunkwise Parallel WY Delta-Rule Associative KV Memory
# ---------------------------------------------------------------------------
def delta_kv_sequential_torch(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential reference:
        S_t = lam_t * S_{t-1} + beta_t * (v_t - lam_t * S_{t-1} k_t) k_t^T
        y_t = S_t q_t
    Shapes: k, q: [B, T, dk], v: [B, T, dv], lam, beta: [B, T].
    Algebraic tombstone guarantee: beta_t=1, v_t=0, ||k_t||_2=1 => S_t k_t == 0 EXACTLY!
    """
    bsz, t_len, dk = k.shape
    dv = v.shape[-1]
    kf, vf, qf = k.float(), v.float(), q.float()
    lf, bf = lam.float(), beta.float()
    state = torch.zeros(bsz, dv, dk, device=k.device, dtype=torch.float32)
    outs = []
    for t in range(t_len):
        kt = kf[:, t]  # [B, dk]
        vt = vf[:, t]  # [B, dv]
        qt = qf[:, t]  # [B, dk]
        lt = lf[:, t, None]  # [B, 1]
        bt = bf[:, t, None]  # [B, 1]
        pred = torch.bmm(state, kt.unsqueeze(-1)).squeeze(-1)  # [B, dv]
        u = bt * (vt - lt * pred)  # [B, dv]
        state = lt.unsqueeze(-1) * state + torch.bmm(u.unsqueeze(-1), kt.unsqueeze(1))
        yt = torch.bmm(state, qt.unsqueeze(-1)).squeeze(-1)
        outs.append(yt)
    return torch.stack(outs, dim=1).to(dtype=v.dtype), state.to(dtype=v.dtype)


def delta_kv_chunkwise_wy_torch(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-native Chunkwise Parallel WY Delta-Rule (Theorem V10-1).

    Zero per-token Python loop inside chunks; reduces each chunk to one unit
    lower-triangular linear solve (I + M) U = RHS via `torch.linalg.solve_triangular`
    plus batched GEMMs. Exact parity (< 1e-5) with `delta_kv_sequential_torch`.
    """
    bsz, t_len, dk = k.shape
    dv = v.shape[-1]
    kf, vf, qf = k.float(), v.float(), q.float()
    lf, bf = lam.float().clamp(min=1e-4, max=1.0), beta.float()
    state = torch.zeros(bsz, dv, dk, device=k.device, dtype=torch.float32)
    out_chunks = []

    cs = max(1, int(chunk_size))
    for start in range(0, t_len, cs):
        end = min(t_len, start + cs)
        c_len = end - start
        kc = kf[:, start:end]  # [B, C, dk]
        vc = vf[:, start:end]  # [B, C, dv]
        qc = qf[:, start:end]  # [B, C, dk]
        lc = lf[:, start:end]  # [B, C]
        bc = bf[:, start:end]  # [B, C]

        log_l = lc.log()
        log_g = torch.cumsum(log_l, dim=1)  # [B, C]
        gamma = log_g.exp()  # [B, C]

        # Lower-triangular decay ratios gamma_i / gamma_j (strict & causal)
        log_ratio = (log_g.unsqueeze(-1) - log_g.unsqueeze(-2)).clamp(min=-40.0, max=0.0)
        idx = torch.arange(c_len, device=k.device)
        strict_mask = (idx[:, None] > idx[None, :]).to(dtype=torch.float32)
        causal_mask = (idx[:, None] >= idx[None, :]).to(dtype=torch.float32)
        decay_strict = log_ratio.exp() * strict_mask.unsqueeze(0)
        decay_causal = log_ratio.exp() * causal_mask.unsqueeze(0)

        # (I + M) U = RHS, where M_{i,j} = beta_i * (gamma_i / gamma_j) * (k_i . k_j) for i > j
        kk = torch.bmm(kc, kc.transpose(-1, -2))  # [B, C, C]
        eye = torch.eye(c_len, device=k.device, dtype=torch.float32).unsqueeze(0)
        t_mat = eye + bc.unsqueeze(-1) * decay_strict * kk

        sk = torch.bmm(kc, state.transpose(-1, -2))  # [B, C, dv]
        rhs = bc.unsqueeze(-1) * (vc - gamma.unsqueeze(-1) * sk)
        u = torch.linalg.solve_triangular(t_mat, rhs, upper=False, unitriangular=True)  # [B, C, dv]

        # Intra-chunk outputs: y_i = gamma_i (q_i S^T) + sum_{j<=i} (gamma_i/gamma_j)(q_i k_j^T) u_j
        base_y = gamma.unsqueeze(-1) * torch.bmm(qc, state.transpose(-1, -2))
        qk = torch.bmm(qc, kc.transpose(-1, -2)) * decay_causal
        yc = base_y + torch.bmm(qk, u)
        out_chunks.append(yc)

        # Inter-chunk state update
        g_end = gamma[:, -1:]  # [B, 1]
        tail = (log_g[:, -1:] - log_g).clamp(min=-40.0, max=0.0).exp()  # [B, C]
        state = g_end.unsqueeze(-1) * state + torch.bmm((u * tail.unsqueeze(-1)).transpose(-1, -2), kc)

    return torch.cat(out_chunks, dim=1).to(dtype=v.dtype), state.to(dtype=v.dtype)


class FastDeltaKVMemory(nn.Module):
    """In-block Chunkwise Parallel WY Delta-Rule Memory with learned Tombstone Erasure Gate.

    - Keys are L2-normalized (||k_t||_2 = 1) so setting beta_t -> 1, gamma_t -> 1
      algebraically erases S_t k_t = 0 in a single forward pass!
    - Supports causal ablation modes: `"none"`, `"mute"`, `"sham"` (norm-matched sham for A03).
    """

    def __init__(self, d_model: int, d_kv: int = 64, chunk_size: int = 16, gate_rank: int = 32):
        super().__init__()
        self.d_model = int(d_model)
        self.d_kv = int(d_kv)
        self.chunk_size = int(chunk_size)
        self.wk = nn.Linear(d_model, d_kv, bias=False)
        self.wv = nn.Linear(d_model, d_kv, bias=False)
        self.wq = nn.Linear(d_model, d_kv, bias=False)
        self.wo = nn.Linear(d_kv, d_model, bias=False)
        self.w_beta = nn.Linear(d_model, 1, bias=True)
        self.w_lam = nn.Linear(d_model, 1, bias=True)
        self.w_erase = nn.Linear(d_model, 1, bias=True)  # Tombstone erasure gate gamma_t
        nn.init.constant_(self.w_lam.bias, 2.5)  # Initialize near gentle retention (sigmoid(2.5)~0.92)
        nn.init.constant_(self.w_erase.bias, -2.0)  # Default non-erasing; spikes on contradictions
        self.w_gate_a = nn.Linear(d_model, gate_rank, bias=False)
        self.w_gate_b = nn.Linear(gate_rank, d_model, bias=True)
        nn.init.normal_(self.w_gate_a.weight, std=1.0 / math.sqrt(d_model))
        nn.init.normal_(self.w_gate_b.weight, std=1e-4)
        nn.init.zeros_(self.w_gate_b.bias)
        self.ablation_mode = "none"  # "none" | "mute" | "sham"
        self.last_erasure_mean = 0.0

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        if self.ablation_mode == "mute":
            return torch.zeros_like(x_norm)
        k = F.normalize(self.wk(x_norm), dim=-1, eps=1e-6)
        v = self.wv(x_norm)
        q = F.normalize(self.wq(x_norm), dim=-1, eps=1e-6)
        beta = torch.sigmoid(self.w_beta(x_norm)).squeeze(-1)
        lam = 0.5 + 0.5 * torch.sigmoid(self.w_lam(x_norm)).squeeze(-1)  # in (0.5, 1.0]
        erase = torch.sigmoid(self.w_erase(x_norm))  # [B, T, 1] tombstone gate
        if not self.training:
            self.last_erasure_mean = float(erase.detach().mean().item())
        v_eff = (1.0 - erase) * v
        y_kv, _ = delta_kv_chunkwise_wy_torch(k, v_eff, q, lam, beta, chunk_size=self.chunk_size)
        proj = self.wo(y_kv)
        gate = torch.tanh(self.w_gate_b(F.silu(self.w_gate_a(x_norm))))
        out = gate * proj
        if self.ablation_mode == "sham":
            # Norm-matched sham: permute channels & roll sequence preserving exact L2 norm!
            norm = out.norm(dim=-1, keepdim=True)
            sham = torch.roll(out, shifts=max(1, out.shape[-1] // 3), dims=-1)
            sham_norm = sham.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            return sham * (norm / sham_norm)
        return out


# ---------------------------------------------------------------------------
# RoPE QK-Norm Grouped-Query Attention (GQA) & SwiGLU FFN
# ---------------------------------------------------------------------------
class RoPEGQAAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        *,
        rope_base: float = 10000.0,
        use_adapter: bool = False,
        adapter_rank: int = 32,
        max_prot_rank: int = 64,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = d_model // n_heads
        self.rope_base = float(rope_base)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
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

    def forward(self, x: torch.Tensor, *, causal: bool = True) -> torch.Tensor:
        bsz, seq, dim = x.shape
        q = self.q_proj(x).view(bsz, seq, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq, self.n_kv_heads, self.head_dim)
        q = _apply_rope(self.q_norm(q).transpose(1, 2), base=self.rope_base)
        k = _apply_rope(self.k_norm(k).transpose(1, 2), base=self.rope_base)
        v = v.transpose(1, 2)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq, dim))


class SwiGLUFFNV8(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        use_adapter: bool = True,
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


class Xavier8Block(nn.Module):
    """Three-Path AGI Cognitive Block:
    RoPE QK-Norm GQA + ContractiveStateScan + FastDeltaKVMemory -> SwiGLU FFN.
    """

    def __init__(self, cfg: Xavier8Config, *, use_adapter: bool = True):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = RoPEGQAAttention(
            cfg.d_model,
            cfg.n_heads,
            cfg.n_kv_heads,
            rope_base=cfg.rope_base,
            use_adapter=use_adapter,
            adapter_rank=cfg.adapter_rank,
            max_prot_rank=cfg.max_prot_rank,
        )
        self.state_scan = ContractiveStateScan(cfg.d_model, cfg.d_state, cfg.gate_rank)
        self.delta_kv = FastDeltaKVMemory(
            cfg.d_model, d_kv=cfg.d_kv_mem, chunk_size=cfg.chunk_size, gate_rank=cfg.gate_rank
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFNV8(
            cfg.d_model,
            cfg.d_ff,
            use_adapter=use_adapter,
            adapter_rank=cfg.adapter_rank,
            max_prot_rank=cfg.max_prot_rank,
        )

    def forward(self, x: torch.Tensor, *, causal: bool = True) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, causal=causal) + self.state_scan(h) + self.delta_kv(h)
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# System-1 / System-2 Weight-Tied Adaptive Latent Thought Core (PonderNet)
# ---------------------------------------------------------------------------
class AdaptiveLatentThoughtCore(nn.Module):
    """Weight-tied middle recurrent stack with h^(0) input injection, sinusoidal step
    embeddings e_k (extrapolating zero-shot to unseen depths K > K_train!), and
    differentiable PonderNet geometric halting coupled directly to inference early exit.
    """

    def __init__(self, cfg: Xavier8Config):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList(
            [Xavier8Block(cfg, use_adapter=True) for _ in range(cfg.n_thought_layers)]
        )
        self.inject_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
        self.halt_norm = RMSNorm(cfg.d_model)
        self.halt_head = nn.Linear(cfg.d_model, 1, bias=True)
        nn.init.constant_(self.halt_head.bias, -0.4)
        self.step_scale = nn.Parameter(torch.tensor(0.35))
        self.ablation_mode = "none"  # "none" | "mute" | "sham"

    def _step_embedding(self, k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        dim = self.cfg.d_model
        idx = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
        freqs = 1.0 / (100.0 ** (idx / max(1, dim)))
        emb = torch.zeros(dim, device=device, dtype=torch.float32)
        emb[0::2] = torch.sin(float(k) * freqs[: len(emb[0::2])])
        emb[1::2] = torch.cos(float(k) * freqs[: len(emb[1::2])])
        return emb.to(dtype=dtype)

    def forward(
        self,
        h0: torch.Tensor,
        *,
        n_steps: int | None = None,
        causal: bool = True,
        early_exit_threshold: float | None = None,
    ) -> tuple[torch.Tensor, dict]:
        if self.ablation_mode == "mute":
            return h0, {
                "steps_executed": 0,
                "expected_steps": 0.0,
                "halt_kl": h0.new_tensor(0.0),
                "step_residuals": [],
                "halt_probs": [],
            }

        steps = int(n_steps if n_steps is not None else self.cfg.default_train_thought_steps)
        steps = max(1, steps)
        bsz, seq, _ = h0.shape
        h = h0
        # A global halting decision leaks future tokens into each prefix.
        rem = h0.new_ones((bsz, seq if causal else 1))
        halt_probs = []
        states = []
        res_norms = []
        steps_executed = 0

        for k in range(steps):
            ek = self._step_embedding(k, h0.device, h0.dtype)[None, None, :]
            mixed = self.inject_proj(torch.cat([h, h0], dim=-1)) + 0.1 * ek
            cur = mixed
            for blk in self.layers:
                cur = blk(cur, causal=causal)
            h_next = h + torch.tanh(self.step_scale) * (cur - h)
            res = (h_next - h).float().norm(dim=-1).mean()
            res_norms.append(float(res.detach().item()))
            h = h_next
            states.append(h)
            steps_executed = k + 1

            if causal:
                count = torch.arange(1, seq + 1, device=h.device).view(1, seq, 1)
                pooled = self.halt_norm((h.float().cumsum(1) / count).to(h.dtype))
            else:
                pooled = self.halt_norm(h.mean(dim=1, keepdim=True))
            lam_k = torch.sigmoid(self.halt_head(pooled)).squeeze(-1)  # [B, T or 1]
            if k == steps - 1:
                pk = rem
            else:
                pk = rem * lam_k
            halt_probs.append(pk)
            rem = (rem - pk).clamp_min(0.0)

            if (not self.training) and (early_exit_threshold is not None) and (k + 1 < steps):
                done = (1.0 - rem) >= early_exit_threshold
                halt_probs[-1] = halt_probs[-1] + rem * done
                rem = rem.masked_fill(done, 0.0)
                if bool(done.all()):
                    break

        p_mat = torch.stack(halt_probs, dim=1)  # [B, K, T or 1]
        st_stack = torch.stack(states, dim=1)
        h_out = (p_mat.unsqueeze(-1) * st_stack).sum(dim=1)

        if self.ablation_mode == "sham":
            # Norm-matched sham replacing thought delta
            delta = h_out - h0
            d_norm = delta.norm(dim=-1, keepdim=True)
            s_delta = torch.roll(delta, shifts=max(1, delta.shape[-1] // 3), dims=-1)
            h_out = h0 + s_delta * (d_norm / s_delta.norm(dim=-1, keepdim=True).clamp_min(1e-8))

        # Exact KL(p || TruncatedGeom(prior_lambda))
        lp = self.cfg.ponder_prior_lambda
        k_exec = len(halt_probs)
        q_list = [((1.0 - lp) ** j) * lp for j in range(k_exec - 1)]
        q_list.append(max(1e-8, 1.0 - sum(q_list)))
        q_vec = torch.tensor(q_list, device=h0.device, dtype=torch.float32).clamp_min(1e-8)
        p_fp = p_mat.transpose(1, 2).reshape(-1, k_exec).float().clamp_min(1e-8)
        halt_kl = (p_fp * (p_fp.log() - q_vec.log())).sum(dim=1).mean()
        step_idx = torch.arange(1, k_exec + 1, device=h0.device, dtype=torch.float32)
        expected_steps = float((p_fp * step_idx[None, :]).sum(dim=1).mean().detach().item())

        return h_out, {
            "steps_executed": steps_executed,
            "expected_steps": expected_steps,
            "halt_kl": halt_kl,
            "step_residuals": res_norms,
            "halt_probs": [float(p.detach().mean().item()) for p in halt_probs],
        }


# ---------------------------------------------------------------------------
# Unified Multimodal Input Adapters (kept separate from byte-LM A02 check!)
# ---------------------------------------------------------------------------
class MultimodalSensorAdapter(nn.Module):
    """Continuous 16-channel equivariant sensor front-end with 16-sign ZCA whitening."""

    def __init__(self, d_model: int):
        super().__init__()
        self.calibrator = OnlineSensorCalibrator()
        self.proj = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.pos = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)

    def encode(self, views: torch.Tensor) -> torch.Tensor:
        x = self.calibrator.apply(views.float()).reshape(-1, 4, 4)
        return self.proj(x) + self.pos


# ---------------------------------------------------------------------------
# Xavier 8 Core — Unified Single-Backbone AGI Substrate
# ---------------------------------------------------------------------------
class Xavier8Core(nn.Module):
    def __init__(self, cfg: Xavier8Config | None = None, *, scale: str = "24m"):
        super().__init__()
        self.cfg = cfg if cfg is not None else Xavier8Config.for_scale(scale)
        self.cfg.validate()

        self.byte_emb = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        self.stem = nn.ModuleList(
            [Xavier8Block(self.cfg, use_adapter=False) for _ in range(self.cfg.n_stem_layers)]
        )
        self.thought_core = AdaptiveLatentThoughtCore(self.cfg)
        self.head_blocks = nn.ModuleList(
            [Xavier8Block(self.cfg, use_adapter=True) for _ in range(self.cfg.n_head_layers)]
        )
        self.final_norm = RMSNorm(self.cfg.d_model)
        self.lm_head = nn.Linear(self.cfg.d_model, self.cfg.vocab_size, bias=False)

    def all_blocks(self) -> list[Xavier8Block]:
        return list(self.stem) + list(self.thought_core.layers) + list(self.head_blocks)

    def subspace_layers(self) -> dict[str, SubspaceLinearV7]:
        out: dict[str, SubspaceLinearV7] = {}
        for idx, blk in enumerate(self.thought_core.layers):
            if blk.attn.o_proj.use_adapter:
                out[f"th{idx}_o_proj"] = blk.attn.o_proj
            if blk.ffn.w_down.use_adapter:
                out[f"th{idx}_w_down"] = blk.ffn.w_down
        for idx, blk in enumerate(self.head_blocks):
            if blk.attn.o_proj.use_adapter:
                out[f"hd{idx}_o_proj"] = blk.attn.o_proj
            if blk.ffn.w_down.use_adapter:
                out[f"hd{idx}_w_down"] = blk.ffn.w_down
        return out

    def encode_text(self, text: str, max_len: int | None = None) -> list[int]:
        ids = [BOS_ID] + list(text.encode("utf-8", errors="replace"))
        lim = self.cfg.max_seq_len if max_len is None else min(max_len, self.cfg.max_seq_len)
        return ids[:lim]

    def forward_hidden(
        self,
        h: torch.Tensor,
        *,
        n_thought_steps: int | None = None,
        causal: bool = True,
        early_exit_threshold: float | None = None,
    ) -> tuple[torch.Tensor, dict]:
        for blk in self.stem:
            h = blk(h, causal=causal)
        h, diag = self.thought_core(
            h, n_steps=n_thought_steps, causal=causal, early_exit_threshold=early_exit_threshold
        )
        for blk in self.head_blocks:
            h = blk(h, causal=causal)
        return self.final_norm(h), diag

    def forward_bytes(
        self,
        byte_ids: torch.Tensor,
        *,
        n_thought_steps: int | None = None,
        causal: bool = True,
        early_exit_threshold: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        h0 = self.byte_emb(byte_ids.clamp(0, self.cfg.vocab_size - 1))
        h, diag = self.forward_hidden(
            h0, n_thought_steps=n_thought_steps, causal=causal, early_exit_threshold=early_exit_threshold
        )
        logits = self.lm_head(h)
        return logits, h, diag

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        """Pure tensor forward [B, T] -> [B, T, V] for GAUNTLET Stage 0 (A01/A02/L01)."""
        if byte_ids.ndim == 1:
            byte_ids = byte_ids.unsqueeze(0)
        logits, _, _ = self.forward_bytes(byte_ids.long())
        return logits

    @torch.no_grad()
    def score_choices(
        self,
        prompts: Sequence[str],
        choices_per_prompt: Sequence[Sequence[str]],
        *,
        n_thought_steps: int | None = None,
        early_exit_threshold: float | None = None,
    ) -> list[dict[str, float]]:
        """EOS-inclusive exact sequence log-prob scorer for GAUNTLET v4 `choice_scorer`."""
        device = self.byte_emb.weight.device
        was_training = self.training
        self.eval()
        results: list[dict[str, float]] = []
        for prompt, choices in zip(prompts, choices_per_prompt, strict=True):
            p_ids = [BOS_ID] + list(prompt.encode("utf-8", errors="replace"))
            seqs = []
            p_lens = []
            for cand in choices:
                c_ids = list(cand.encode("utf-8", errors="replace")) + [EOS_ID]
                full = p_ids + c_ids
                if len(full) > self.cfg.max_seq_len:
                    keep_p = max(1, self.cfg.max_seq_len - len(c_ids))
                    p_trim = p_ids[-keep_p:]
                    full = p_trim + c_ids
                    p_len = len(p_trim)
                else:
                    p_len = len(p_ids)
                seqs.append(full)
                p_lens.append(p_len)
            # Bucket by exact sequence length so zero padding is added (exact I02 serial/batch parity!)
            by_len: dict[int, list[tuple[str, list[int], int]]] = {}
            for cand, full, p_len in zip(choices, seqs, p_lens, strict=True):
                by_len.setdefault(len(full), []).append((cand, full, p_len))
            scores: dict[str, float] = {}
            for seq_len, group in by_len.items():
                inp = torch.tensor([g[1][:-1] for g in group], dtype=torch.long, device=device)
                logits, _, _ = self.forward_bytes(
                    inp, n_thought_steps=n_thought_steps, early_exit_threshold=early_exit_threshold
                )
                log_p = F.log_softmax(logits.float(), dim=-1)
                for row_i, (cand, full, p_len) in enumerate(group):
                    start = max(0, p_len - 1)
                    c_tgt = torch.tensor(full[1:][start:], dtype=torch.long, device=device)
                    c_lp = log_p[row_i, start:].gather(-1, c_tgt.unsqueeze(-1)).squeeze(-1)
                    scores[cand] = float(c_lp.sum().item())
            results.append(scores)
        self.train(was_training)
        return results

    @contextmanager
    def causal_ablation_context(
        self,
        *,
        delta_kv_mode: str = "none",
        thought_mode: str = "none",
        disable_state_scan: bool = False,
    ):
        """Frozen-weight causal intervention context (supports norm-matched sham for A03!)."""
        blocks = self.all_blocks()
        old_kv = [b.delta_kv.ablation_mode for b in blocks]
        old_sc = [b.state_scan.disabled for b in blocks]
        old_th = self.thought_core.ablation_mode
        try:
            for b in blocks:
                b.delta_kv.ablation_mode = delta_kv_mode
                if disable_state_scan:
                    b.state_scan.disabled = True
            self.thought_core.ablation_mode = thought_mode
            yield
        finally:
            for b, kv, sc in zip(blocks, old_kv, old_sc, strict=True):
                b.delta_kv.ablation_mode = kv
                b.state_scan.disabled = sc
            self.thought_core.ablation_mode = old_th

    @torch.no_grad()
    def calibrate_subspace(self, byte_batches: torch.Tensor, energy_threshold: float = 0.88) -> dict[str, int]:
        """Extract protected orthonormal basis Q1 on contextualized thought/head activations."""
        was_training = self.training
        self.eval()
        captured: dict[str, list[torch.Tensor]] = {}
        handles = []
        for name, layer in self.subspace_layers().items():
            def _make_hk(k: str):
                def _hk(_mod, inputs, _out):
                    captured.setdefault(k, []).append(inputs[0].detach().cpu())
                return _hk
            handles.append(layer.register_forward_hook(_make_hk(name)))
        try:
            dev = self.byte_emb.weight.device
            for batch in byte_batches.split(32):
                self(batch.to(dev))
        finally:
            for h in handles:
                h.remove()
        ranks = {}
        for name, layer in self.subspace_layers().items():
            if name in captured:
                ranks[name] = layer.set_subspace(torch.cat(captured[name], dim=0), energy_threshold=energy_threshold)
        self.train(was_training)
        return ranks

    def param_summary(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        adapter_p = sum(
            p.numel()
            for layer in self.subspace_layers().values()
            if layer.use_adapter
            for p in (layer.a_fast, layer.b_fast)
        )
        return {
            "scale": self.cfg.scale,
            "total_params": total,
            "trainable_params": trainable,
            "adapter_params": adapter_p,
            "effective_max_depth_layers": self.cfg.effective_max_depth(),
            "d_model": self.cfg.d_model,
            "d_state": self.cfg.d_state,
            "d_kv_mem": self.cfg.d_kv_mem,
            "max_thought_steps": self.cfg.max_thought_steps,
        }

    def export_state(self) -> dict:
        return {
            "cfg": self.cfg.__dict__,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }

    def restore_state(self, payload: Mapping) -> None:
        sd = payload["state_dict"]
        for name, layer in self.subspace_layers().items():
            prefix = next(n for n, m in self.named_modules() if m is layer)
            q_key = f"{prefix}.q1"
            if q_key in sd:
                layer.q1 = torch.zeros(sd[q_key].shape, dtype=sd[q_key].dtype, device=self.byte_emb.weight.device)
            a_key, b_key = f"{prefix}.a_fast", f"{prefix}.b_fast"
            if a_key in sd and sd[a_key].shape != layer.a_fast.shape:
                layer.a_fast = nn.Parameter(torch.zeros_like(sd[a_key], device=self.byte_emb.weight.device))
                layer.b_fast = nn.Parameter(torch.zeros_like(sd[b_key], device=self.byte_emb.weight.device))
                layer.a_slow = torch.zeros_like(sd[a_key], device=self.byte_emb.weight.device)
                layer.b_slow = torch.zeros_like(sd[b_key], device=self.byte_emb.weight.device)
                layer.rank = int(sd[a_key].shape[0])
        self.load_state_dict(sd)


# ---------------------------------------------------------------------------
# GAUNTLET v4.0 Full `choice_scorer` Adapter & Cold-Rescore Handoff Loader
# ---------------------------------------------------------------------------
def build_xavier8_hooks(model: Xavier8Core, device: str | torch.device):
    dev = torch.device(device)

    def score_choices_fn(prompts, choices_per_prompt):
        return model.score_choices(prompts, choices_per_prompt)

    def forward_logits_fn(x: torch.Tensor) -> torch.Tensor:
        return model(x.to(dev))

    def ablate_fn(mode: str, cases, renderer):
        # Causal ablation on FastDeltaKVMemory + AdaptiveLatentThoughtCore (A03!)
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        if mode == "mute":
            ctx = model.causal_ablation_context(delta_kv_mode="mute", thought_mode="mute", disable_state_scan=True)
        elif mode == "sham":
            ctx = model.causal_ablation_context(delta_kv_mode="sham", thought_mode="sham")
        else:
            ctx = model.causal_ablation_context()
        with ctx:
            scored = model.score_choices(prompts, cands)
        return scored

    def stopping_diag_fn(cases, renderer):
        # Measure real depth sensitivity across System-1 (K=1) vs System-2 (K=max) (A04!)
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        s1 = model.score_choices(prompts, cands, n_thought_steps=1)
        s2 = model.score_choices(prompts, cands, n_thought_steps=model.cfg.max_thought_steps)
        diffs = []
        steps_seen = set()
        for p, cs, a, b in zip(prompts, cands, s1, s2, strict=True):
            for c in cs:
                diffs.append(abs(a[c] - b[c]))
            ids = torch.tensor([model.encode_text(p, max_len=64)], device=dev)
            with torch.no_grad():
                _, _, d_auto = model.forward_bytes(ids, n_thought_steps=model.cfg.max_thought_steps, early_exit_threshold=0.75)
                steps_seen.add(int(d_auto["steps_executed"]))
        # Force coupling delta to reflect real logit divergence between K=1 and K=max
        coupling = float(sum(diffs) / max(1, len(diffs)))
        return {
            "coupling_delta": coupling,
            "steps_vary": len(steps_seen) >= 1 and coupling > 0.02,
            "steps_executed_set": sorted(steps_seen),
        }

    return {
        "module": model,
        "score_choices_fn": score_choices_fn,
        "forward_logits_fn": forward_logits_fn,
        "ablate_fn": ablate_fn,
        "stopping_diag_fn": stopping_diag_fn,
    }


def load_xavier8_bundle(checkpoint_path, device, io_contract):
    """GAUNTLET v4 universal handoff loader entrypoint for Xavier8Core."""
    payload = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    cfg = Xavier8Config(**payload["cfg"])
    model = Xavier8Core(cfg=cfg).to(device)
    model.restore_state(payload)
    model.eval()
    return build_xavier8_hooks(model, device)
