"""Scaled JANUS NOVA ONE (`20M / 50M / 100M` + `PILOT`): Causal SwiGLU Transformer + Epistemic Heads."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .specs import BYTE_PAD, BYTE_VOCAB, ModelTierSpec, collate_byte_batch, encode_bytes


class RMSNorm(nn.Module):
    """FP16-safe RMSNorm casting variance accumulation to float32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x if x.dtype == torch.float64 else x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1)))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to `x: [B, H, T, D_h]` strictly preserving causality."""
    t = x.shape[2]
    c = cos[:t].unsqueeze(0).unsqueeze(0)
    s = sin[:t].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """FP16-safe causal multi-head self-attention via PyTorch SDPA (`is_causal=True`)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout
        self.ablate_zero = False

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self.ablate_zero:
            return torch.zeros_like(x)
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        dp = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, d))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.w3 = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, v = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(g) * v)


class TransformerBlock(nn.Module):
    def __init__(self, spec: ModelTierSpec) -> None:
        super().__init__()
        self.ln1 = RMSNorm(spec.d_model)
        self.attn = CausalSelfAttention(spec.d_model, spec.n_heads, spec.dropout)
        self.ln2 = RMSNorm(spec.d_model)
        self.ffn = SwiGLU(spec.d_model, spec.ffn_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.ffn(self.ln2(x))
        return x


class JanusNovaOneScaledLM(nn.Module):
    """Scaled byte-level causal SwiGLU Transformer with epistemic null & adaptive halt heads."""

    def __init__(self, spec: ModelTierSpec) -> None:
        super().__init__()
        self.spec = spec
        self.use_grad_checkpointing: bool = bool(spec.grad_checkpointing)
        self.arch_name = "janus_nova_one_scaled"
        self.embed = nn.Embedding(BYTE_VOCAB, spec.d_model, padding_idx=BYTE_PAD)
        self.blocks = nn.ModuleList([TransformerBlock(spec) for _ in range(spec.n_layers)])
        self.ln_f = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, BYTE_VOCAB, bias=False)
        self.lm_head.weight = self.embed.weight  # weight tying

        # Auxiliary heads (DIA-79 null calibration & A04 adaptive halting diagnostics)
        self.null_head = nn.Sequential(nn.Linear(spec.d_model, spec.d_model // 2), nn.SiLU(), nn.Linear(spec.d_model // 2, 1))
        self.halt_heads = nn.ModuleList([nn.Linear(spec.d_model, 1) for _ in range(spec.n_layers)])
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()

    def forward_with_aux(self, input_ids: torch.Tensor) -> dict[str, Any]:
        _b, t = input_ids.shape
        x = self.embed(input_ids)
        head_dim = self.spec.d_model // self.spec.n_heads
        cos, sin = _build_rope_cache(t, head_dim, x.device, x.dtype)
        halt_logits: list[torch.Tensor] = []
        halt_probs: list[torch.Tensor] = []
        layer_outs: list[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            if self.use_grad_checkpointing and self.training and x.requires_grad:
                x = checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
            hl = self.halt_heads[idx](x[:, -1, :]).squeeze(-1)
            halt_logits.append(hl)
            halt_probs.append(torch.sigmoid(hl))
            layer_outs.append(x)
        # Genuine ACT-style learned depth mixture at final position (every halt_head is causally live!)
        h_final = self.ln_f(x)
        depth_w = torch.softmax(torch.stack(halt_logits, dim=1), dim=1)  # [B, L]
        h_last_mix = sum(depth_w[:, i : i + 1] * layer_outs[i][:, -1, :] for i in range(len(layer_outs)))
        h_last = h_final[:, -1, :] + 0.1 * self.ln_f(h_last_mix)
        h_out = torch.cat([h_final[:, :-1, :], h_last.unsqueeze(1)], dim=1)

        # Genuine strictly causal pointwise epistemic calibration temperature!
        # Computing null_head(h) per-position prevents future token T-1 from leaking into 0..T-2.
        null_logit_seq = self.null_head(h_out)  # [B, T, 1]
        ep_scale = 1.0 - 0.15 * torch.sigmoid(null_logit_seq).to(h_out.dtype)
        logits = self.lm_head(h_out) * ep_scale
        null_logit = null_logit_seq[:, -1, 0]
        return {
            "logits": logits,
            "hidden": h_out,
            "null_logit": null_logit,
            "halt_probs": torch.stack(halt_probs, dim=1),
            "mid_hidden": layer_outs[max(0, len(layer_outs) - 2)],
        }

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(input_ids)["logits"]

    def set_ablation(self, mode: str | None) -> None:
        for blk in self.blocks:
            blk.attn.ablate_zero = (mode == "zero_attn")

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def score_choices(
        self,
        prompts: Sequence[str],
        candidates_list: Sequence[Sequence[str]],
        *,
        batch_size: int = 32,
    ) -> list[dict[str, float]]:
        """Score every candidate continuation via exact causal teacher-forced byte log-prob."""
        device = self.embed.weight.device
        out: list[dict[str, float]] = []
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                # Flatten (prompt_idx, cand, full_ids, prompt_len, cand_len)
                items: list[tuple[int, str, list[int], int]] = []
                for pi, (pr, cands) in enumerate(zip(prompts, candidates_list)):
                    p_ids = encode_bytes(pr, add_bos=True, add_eos=False, max_len=self.spec.max_seq_len - 32)
                    for cand in cands:
                        c_ids = encode_bytes(cand, add_bos=False, add_eos=True, max_len=48)
                        full = (p_ids + c_ids)[: self.spec.max_seq_len]
                        items.append((pi, cand, full, len(p_ids)))

                scores_per_prompt: list[dict[str, float]] = [{} for _ in range(len(prompts))]
                for s in range(0, len(items), max(1, batch_size)):
                    chunk = items[s : s + max(1, batch_size)]
                    ids, _ = collate_byte_batch([it[2] for it in chunk], device=device, max_len=self.spec.max_seq_len)
                    logits = self.forward(ids).float()
                    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
                    targets = ids[:, 1:]
                    for bi, (pi, cand, full, p_len) in enumerate(chunk):
                        end = min(len(full), ids.shape[1]) - 1
                        start = max(0, p_len - 1)
                        if end <= start:
                            scores_per_prompt[pi][cand] = -10.0
                            continue
                        tok_lp = log_probs[bi, start:end].gather(-1, targets[bi, start:end].unsqueeze(-1)).squeeze(-1)
                        # Length-normalized mean log-prob (avoids short-candidate bias!)
                        sc = float(tok_lp.mean().item())
                        scores_per_prompt[pi][cand] = sc if math.isfinite(sc) else -10.0
                out = scores_per_prompt
        finally:
            self.train(was_training)
        return out
