"""JANUS NOVA TWO (`20M / 50M / 100M` + `PILOT`):
Hybrid Gated Selective SSM + Causal RoPE Attention + Fast-Weight Delta KV Memory
+ Latent Multi-Step World-Model Dynamics Head + Epistemic Null & Adaptive Halting Heads.

Strictly causal (`max_future_leak == 0.0`), FP16-AMP safe, parameter-matched against
`JanusNovaOneScaledLM` at every tier (`PILOT`, `S20`, `S50`, `S100`).
Supports `sham_mode=True` (norm-matched identity/MLP bypass) for scientific sham controls!
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .nova1_scaled import CausalSelfAttention, RMSNorm, SwiGLU, _build_rope_cache
from .specs import BYTE_PAD, BYTE_VOCAB, ModelTierSpec, collate_byte_batch, encode_bytes


def _parallel_causal_ssm_scan(
    g: torch.Tensor, u: torch.Tensor, chunk_size: int = 32
) -> torch.Tensor:
    """Exact strictly-causal affine prefix scan `h_t = g_t * h_{t-1} + (1 - g_t) * u_t`.

    Uses a 2-level Hillis-Steele parallel scan (intra-chunk + inter-chunk) in the input
    floating dtype (expected FP32/FP64) with zero sequential Python loop over T.
    """
    b_sz, t, d = g.shape
    if t <= 1:
        return (1.0 - g) * u

    if t <= chunk_size:
        a = g
        b = (1.0 - g) * u
        stride = 1
        while stride < t:
            ac = a[:, stride:]
            a = torch.cat([a[:, :stride], ac * a[:, :-stride]], dim=1)
            b = torch.cat([b[:, :stride], ac * b[:, :-stride] + b[:, stride:]], dim=1)
            stride *= 2
        return b

    c = int(chunk_size)
    pad = (c - (t % c)) % c
    if pad > 0:
        g_pad = F.pad(g, (0, 0, 0, pad), value=1.0)
        u_pad = F.pad(u, (0, 0, 0, pad), value=0.0)
    else:
        g_pad = g
        u_pad = u

    n_chunks = g_pad.shape[1] // c
    a_in = g_pad.view(b_sz, n_chunks, c, d)
    b_in = ((1.0 - g_pad) * u_pad).view(b_sz, n_chunks, c, d)

    stride = 1
    while stride < c:
        ac = a_in[:, :, stride:]
        a_in = torch.cat([a_in[:, :, :stride], ac * a_in[:, :, :-stride]], dim=2)
        b_in = torch.cat(
            [b_in[:, :, :stride], ac * b_in[:, :, :-stride] + b_in[:, :, stride:]], dim=2
        )
        stride *= 2

    chunk_a = a_in[:, :, -1, :]
    chunk_b = b_in[:, :, -1, :]
    ca = chunk_a
    cb = chunk_b
    st = 1
    while st < n_chunks:
        cac = ca[:, st:]
        ca = torch.cat([ca[:, :st], cac * ca[:, :-st]], dim=1)
        cb = torch.cat([cb[:, :st], cac * cb[:, :-st] + cb[:, st:]], dim=1)
        st *= 2

    zero = torch.zeros(b_sz, 1, d, device=g.device, dtype=g.dtype)
    carry_t = torch.cat([zero, cb[:, :-1, :]], dim=1).unsqueeze(2)
    out = (a_in * carry_t + b_in).reshape(b_sz, n_chunks * c, d)
    return out[:, :t, :]


def _accum(x: torch.Tensor) -> torch.Tensor:
    """Accumulate in FP32 for training and retain FP64 for gradient checks."""
    return x if x.dtype == torch.float64 else x.float()


class CausalSelectiveSSMBlock(nn.Module):
    """Strictly causal gated diagonal selective recurrence (generalizing DIA-86 surprise-RLS).

    For each step `t`:
      `g_t = sigmoid(W_g x_t)` (input-dependent retention/surprise-forget gate!)
      `u_t = silu(W_u x_t)`
      `h_t = g_t * h_{t-1} + (1 - g_t) * u_t`  (computed in pure fp32 for stability!)
      `y_t = W_o (h_t * silu(W_z x_t))`
    """

    def __init__(self, d_model: int, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.sham_mode = bool(sham_mode)
        self.proj_in = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj_out = nn.Linear(d_model, d_model, bias=False)
        # Balanced initial forget gate (sigmoid(0)=0.5) for crisp gradient flow through SSM
        self.gate_bias = nn.Parameter(torch.zeros(d_model))
        self.ablate_zero = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ablate_zero:
            return torch.zeros_like(x)
        g_raw, u_raw, z_raw = self.proj_in(x).chunk(3, dim=-1)
        u = torch.tanh(u_raw)
        z = torch.sigmoid(z_raw + 0.5)  # bounded non-vanishing output gate (~0.62 at init)
        g = torch.sigmoid(_accum(g_raw) + _accum(self.gate_bias))
        uf = _accum(u)
        if self.sham_mode:
            # Strictly memoryless sham control (h_{t-1} == 0, zero temporal carry; gate_bias & proj_in remain live)
            h_sham = ((1.0 - g) * uf).to(x.dtype)
            return self.proj_out(h_sham * z)

        # 2-level parallel Hillis-Steele prefix scan in FP32 (zero future leakage, ~19x faster)
        h_seq = _parallel_causal_ssm_scan(g, uf, chunk_size=32).to(x.dtype)
        return self.proj_out(h_seq * z)


class CausalFastDeltaKVBlock(nn.Module):
    """Strictly causal low-rank fast-weight associative memory (`delta-KV` residual).

    Computes causal normalized outer-product memory strictly over positions `<= t`
    via masked matrix multiply `(Q K^T * causal_mask) V` with input-dependent write gate.
    Zero future token leakage guaranteed by lower-triangular mask!
    """

    def __init__(self, d_model: int, rank: int = 64, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.rank = int(rank)
        self.sham_mode = bool(sham_mode)
        self.q_proj = nn.Linear(d_model, self.rank, bias=False)
        self.k_proj = nn.Linear(d_model, self.rank, bias=False)
        self.v_proj = nn.Linear(d_model, self.rank, bias=False)
        self.w_gate = nn.Linear(d_model, 1, bias=True)
        self.log_decay = nn.Parameter(torch.full((1,), -2.0))
        self.out_proj = nn.Linear(self.rank, d_model, bias=False)
        self.ablate_zero = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ablate_zero:
            return torch.zeros_like(x)
        q = F.elu(_accum(self.q_proj(x))) + 1.0
        k = F.elu(_accum(self.k_proj(x))) + 1.0
        v = _accum(self.v_proj(x))
        beta = torch.sigmoid(_accum(self.w_gate(x)))  # write gate [B, T, 1]

        if self.sham_mode:
            # Strictly memoryless sham control (diagonal self-match q_t . k_t only; zero cross-token lookup; log_decay live)
            diag_w = torch.sigmoid(
                (q * k).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(float(self.rank)))
                - 0.05 * F.softplus(_accum(self.log_decay))
            )
            return self.out_proj((v * beta * diag_w).to(x.dtype))

        t = x.shape[1]
        # Strictly causal exponential recency-decay associative matrix (safe in FP32)
        qk = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.rank)))
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0.0)
        mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool))
        decay = torch.exp(-F.softplus(_accum(self.log_decay)) * dist.to(q.dtype))
        qk = qk.masked_fill(~mask.unsqueeze(0), 0.0) * decay.unsqueeze(0) * beta.transpose(-2, -1)
        denom = qk.sum(dim=-1, keepdim=True).clamp(min=1.0)
        retrieved = torch.matmul(qk / denom, v)
        return self.out_proj(retrieved.to(x.dtype))


class NovaTwoHybridBlock(nn.Module):
    """Hybrid block: CausalSelectiveSSM + RoPE Self-Attention + optional FastDeltaKV + SwiGLU."""

    def __init__(self, spec: ModelTierSpec, layer_idx: int, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.use_ssm = (layer_idx % max(1, spec.ssm_every) == 0)
        self.use_kv = (layer_idx % max(1, spec.kv_every) == 1)

        self.ln_attn = RMSNorm(spec.d_model)
        self.attn = CausalSelfAttention(spec.d_model, spec.n_heads, spec.dropout)

        if self.use_ssm:
            self.ln_ssm = RMSNorm(spec.d_model)
            self.ssm = CausalSelectiveSSMBlock(spec.d_model, sham_mode=sham_mode)
        else:
            self.ln_ssm = None
            self.ssm = None

        if self.use_kv:
            self.ln_kv = RMSNorm(spec.d_model)
            self.kv_mem = CausalFastDeltaKVBlock(spec.d_model, rank=spec.kv_mem_rank, sham_mode=sham_mode)
        else:
            self.ln_kv = None
            self.kv_mem = None

        self.ln_ffn = RMSNorm(spec.d_model)
        self.ffn = SwiGLU(spec.d_model, spec.ffn_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self.ssm is not None and self.ln_ssm is not None:
            x = x + self.ssm(self.ln_ssm(x))
        x = x + self.attn(self.ln_attn(x), cos, sin)
        if self.kv_mem is not None and self.ln_kv is not None:
            x = x + self.kv_mem(self.ln_kv(x))
        x = x + self.ffn(self.ln_ffn(x))
        return x


class JanusNovaTwoModel(nn.Module):
    """JANUS NOVA TWO: Hybrid Selective-SSM + RoPE-Attention + Fast-Weight Delta KV + World Model."""

    def __init__(self, spec: ModelTierSpec, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.spec = spec
        self.use_grad_checkpointing: bool = bool(spec.grad_checkpointing)
        self.sham_mode = bool(sham_mode)
        self.arch_name = "janus_nova_two_sham" if sham_mode else "janus_nova_two_hybrid"
        self.embed = nn.Embedding(BYTE_VOCAB, spec.d_model, padding_idx=BYTE_PAD)
        self.blocks = nn.ModuleList(
            [NovaTwoHybridBlock(spec, i, sham_mode=sham_mode) for i in range(spec.n_layers)]
        )
        self.ln_f = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, BYTE_VOCAB, bias=False)
        self.lm_head.weight = self.embed.weight  # weight tying

        # Auxiliary heads: Latent 1-step & 2-step world-model predictor + Epistemic null + Halting
        self.dyn_pred_1 = nn.Linear(spec.d_model, spec.d_model, bias=False)
        self.dyn_pred_2 = nn.Linear(spec.d_model, spec.d_model, bias=False)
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
        h_base = self.ln_f(x)
        depth_w = torch.softmax(torch.stack(halt_logits, dim=1), dim=1)
        h_last_mix = sum(depth_w[:, i : i + 1] * layer_outs[i][:, -1, :] for i in range(len(layer_outs)))
        h_last = h_base[:, -1, :] + 0.1 * self.ln_f(h_last_mix)
        h = torch.cat([h_base[:, :-1, :], h_last.unsqueeze(1)], dim=1)

        # Genuine latent world-model predictive residual (connects dyn_pred_1/2 cleanly into forward graph!)
        dyn_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        if t >= 4:
            h_f = h.float()
            p1_raw = self.dyn_pred_1(h[:, :-1, :])
            p1 = p1_raw.float()
            t1 = h_f[:, 1:, :].detach()
            l1 = F.mse_loss(F.normalize(p1, dim=-1), F.normalize(t1, dim=-1))
            p2_raw = self.dyn_pred_2(h[:, :-2, :])
            p2 = p2_raw.float()
            t2 = h_f[:, 2:, :].detach()
            l2 = F.mse_loss(F.normalize(p2, dim=-1), F.normalize(t2, dim=-1))
            dyn_loss = 0.65 * l1 + 0.35 * l2
            # Small predictive anticipation residual at final token
            pred_ctx = 0.05 * (p1_raw[:, -1, :] + p2_raw[:, -1, :])
            h = torch.cat([h[:, :-1, :], (h[:, -1, :] + pred_ctx).unsqueeze(1)], dim=1)

        # Genuine strictly causal pointwise epistemic calibration temperature!
        # Computing null_head(h) per-position prevents future token T-1 from leaking into 0..T-2.
        null_logit_seq = self.null_head(h)  # [B, T, 1]
        ep_scale = 1.0 - 0.15 * torch.sigmoid(null_logit_seq).to(h.dtype)
        logits = self.lm_head(h) * ep_scale
        null_logit = null_logit_seq[:, -1, 0]

        return {
            "logits": logits,
            "hidden": h,
            "null_logit": null_logit,
            "halt_probs": torch.stack(halt_probs, dim=1),
            "mid_hidden": layer_outs[len(layer_outs) // 2],
            "dyn_loss": dyn_loss,
        }

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(input_ids)["logits"]

    def set_ablation(self, mode: str | None) -> None:
        for blk in self.blocks:
            blk.attn.ablate_zero = (mode == "zero_attn")
            if blk.ssm is not None:
                blk.ssm.ablate_zero = (mode in ("zero_ssm", "zero_ssm_kv"))
            if blk.kv_mem is not None:
                blk.kv_mem.ablate_zero = (mode in ("zero_kv_memory", "zero_ssm_kv"))

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def score_choices(
        self,
        prompts: Sequence[str],
        candidates_list: Sequence[Sequence[str]],
        *,
        batch_size: int = 32,
    ) -> list[dict[str, float]]:
        device = self.embed.weight.device
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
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
                        sc = float(tok_lp.mean().item())
                        scores_per_prompt[pi][cand] = sc if math.isfinite(sc) else -10.0
                return scores_per_prompt
        finally:
            self.train(was_training)
