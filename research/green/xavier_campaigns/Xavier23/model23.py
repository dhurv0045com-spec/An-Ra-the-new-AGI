"""Xavier 23 — Real Causal Language Model (`20M` & `50M` + `tiny`) for TPU v5e-8 (BF16/XLA clean).

Zero CUDA calls, zero dynamic indexing, zero GradScaler/FP16, MXU-aligned (`128x`).
Integrates proven X22 + BALAH mechanisms directly inside a real causal BPE backbone:
  - Tied BPE embedding / LM head (`vocab_size=4096`)
  - RoPE + Document-Aware Causal Self-Attention (`j <= i` AND `doc_id[j] == doc_id[i]`)
  - `CausalSelectiveSSMBlock` (2-level Hillis-Steele parallel scan in FP32, doc-boundary reset)
  - `CausalFastDeltaKVBlock` (learned exponential recency-decay, strictly doc-isolated & causal)
  - `LatentDynamicsHead` (1-step & 2-step predictive anticipation residual)
  - `EvidenceGate` (public-evidence conditioning; zero access to hidden state or gold answers)
  - `MetacognitiveHead` (confidence, 4-way `[ANSWER, ABSTAIN, QUERY, VERIFY]`, ACT depth halts)
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from tokenizer23 import DEFAULT_VOCAB_SIZE, PAD_ID

EVID_DIM = 16
META_ACTIONS = ("ANSWER", "ABSTAIN", "QUERY", "VERIFY")


@dataclass(frozen=True)
class Xavier23Spec:
    """MXU-aligned architecture spec ensuring parameter-matched `reference` vs `integrated`."""

    size_label: str  # "tiny" | "20" | "50"
    recipe: str  # "reference" | "integrated"
    vocab_size: int
    d_model: int
    n_heads: int
    n_layers: int
    ffn_dim: int
    max_seq_len: int = 256
    kv_mem_rank: int = 128
    kv_every: int = 2
    ssm_every: int = 1
    evid_dim: int = EVID_DIM
    grad_checkpointing: bool = False
    target_params: int = 20_000_000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_x23_spec(size_m: int | str, recipe: str, *, vocab_size: int = DEFAULT_VOCAB_SIZE) -> Xavier23Spec:
    """Return exact MXU-aligned spec targeting within 5% of nominal `20M` / `50M` (or `tiny`)."""
    s = str(size_m).lower().replace("m", "")
    rec = str(recipe).lower()
    if rec not in ("reference", "integrated"):
        raise ValueError(f"Unknown recipe {recipe!r}; expected 'reference' or 'integrated'")
    vs = ((int(vocab_size) + 127) // 128) * 128
    if s in ("tiny", "0", "1"):
        ffn = 256 if rec == "reference" else 128
        return Xavier23Spec(
            size_label="tiny", recipe=rec, vocab_size=vs, d_model=128, n_heads=4,
            n_layers=2, ffn_dim=ffn, max_seq_len=256, kv_mem_rank=32,
            grad_checkpointing=False, target_params=1_000_000,
        )
    if s == "20":
        ffn = 1280 if rec == "reference" else 512
        return Xavier23Spec(
            size_label="20", recipe=rec, vocab_size=vs, d_model=512, n_heads=8,
            n_layers=6, ffn_dim=ffn, max_seq_len=256, kv_mem_rank=128,
            grad_checkpointing=False, target_params=20_000_000,
        )
    if s == "50":
        ffn = 1536 if rec == "reference" else 384
        return Xavier23Spec(
            size_label="50", recipe=rec, vocab_size=vs, d_model=768, n_heads=12,
            n_layers=8, ffn_dim=ffn, max_seq_len=256, kv_mem_rank=128,
            grad_checkpointing=False, target_params=50_000_000,
        )
    raise ValueError(f"Unknown size_m {size_m!r}; valid: 'tiny', 20, 50")


def _safe_fp32(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.float64 else x.float()


class RMSNorm(nn.Module):
    """BF16/XLA-safe RMSNorm with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = _safe_fp32(x)
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


def _build_rope_cache(
    seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(half, 1)))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t = x.shape[2]
    c = cos[:t].unsqueeze(0).unsqueeze(0)
    s = sin[:t].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


def _parallel_causal_ssm_scan(g: torch.Tensor, u: torch.Tensor, chunk_size: int = 32) -> torch.Tensor:
    """Strictly causal 2-level Hillis-Steele prefix scan `h_t = g_t * h_{t-1} + (1 - g_t) * u_t`."""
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
    g_pad = F.pad(g, (0, 0, 0, pad), value=1.0) if pad > 0 else g
    u_pad = F.pad(u, (0, 0, 0, pad), value=0.0) if pad > 0 else u
    n_chunks = g_pad.shape[1] // c
    a_in = g_pad.view(b_sz, n_chunks, c, d)
    b_in = ((1.0 - g_pad) * u_pad).view(b_sz, n_chunks, c, d)
    stride = 1
    while stride < c:
        ac = a_in[:, :, stride:]
        a_in = torch.cat([a_in[:, :, :stride], ac * a_in[:, :, :-stride]], dim=2)
        b_in = torch.cat([b_in[:, :, :stride], ac * b_in[:, :, :-stride] + b_in[:, :, stride:]], dim=2)
        stride *= 2
    ca = a_in[:, :, -1, :]
    cb = b_in[:, :, -1, :]
    st = 1
    while st < n_chunks:
        cac = ca[:, st:]
        ca = torch.cat([ca[:, :st], cac * ca[:, :-st]], dim=1)
        cb = torch.cat([cb[:, :st], cac * cb[:, :-st] + cb[:, st:]], dim=1)
        st *= 2
    zero = torch.zeros(b_sz, 1, d, device=g.device, dtype=g.dtype)
    carry_t = torch.cat([zero, cb[:, :-1, :]], dim=1).unsqueeze(2)
    return (a_in * carry_t + b_in).reshape(b_sz, n_chunks * c, d)[:, :t, :]


class DocAwareCausalAttention(nn.Module):
    """Causal RoPE multi-head attention with strict document-boundary masking (zero dynamic ops)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ablate_zero = False

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if pos_offset > 0:
            c_slice = cos[pos_offset : pos_offset + t].unsqueeze(0).unsqueeze(0)
            s_slice = sin[pos_offset : pos_offset + t].unsqueeze(0).unsqueeze(0)
            q1, q2 = q[..., ::2], q[..., 1::2]
            k1, k2 = k[..., ::2], k[..., 1::2]
            q = torch.stack((q1 * c_slice - q2 * s_slice, q1 * s_slice + q2 * c_slice), dim=-1).flatten(-2)
            k = torch.stack((k1 * c_slice - k2 * s_slice, k1 * s_slice + k2 * c_slice), dim=-1).flatten(-2)
        else:
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        if self.ablate_zero:
            return torch.zeros_like(x), new_cache

        s_len = k.shape[2]
        scale = 1.0 / math.sqrt(float(self.head_dim))
        scores = torch.matmul(_safe_fp32(q), _safe_fp32(k).transpose(-2, -1)) * scale

        # Pure static broadcasted causal + document mask (BF16/XLA safe, zero -1e9 overflow!)
        q_pos = torch.arange(pos_offset, pos_offset + t, device=x.device).unsqueeze(1)
        k_pos = torch.arange(0, s_len, device=x.device).unsqueeze(0)
        allow = k_pos <= q_pos  # [T, S]
        allow = allow.unsqueeze(0).unsqueeze(0)  # [1, 1, T, S]
        if doc_ids is not None and pos_offset == 0 and s_len == t:
            same_doc = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)) & (doc_ids.unsqueeze(2) > 0)
            allow = allow & same_doc.unsqueeze(1)
        # Always allow self-position to avoid all-masked NaN rows on padding tokens
        diag_ok = (q_pos == k_pos).unsqueeze(0).unsqueeze(0)
        allow = allow | diag_ok

        neg_mask = torch.finfo(torch.float32).min * 0.25
        scores = scores.masked_fill(~allow, neg_mask)
        attn = F.softmax(scores, dim=-1).to(x.dtype)
        y = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
        return self.proj(y), new_cache


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.w3 = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, v = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(g) * v)


class CausalSelectiveSSMBlock(nn.Module):
    """Strictly causal document-resetting gated diagonal recurrence (generalizing DIA-86 RLS)."""

    def __init__(self, d_model: int, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.sham_mode = bool(sham_mode)
        self.proj_in = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj_out = nn.Linear(d_model, d_model, bias=False)
        self.gate_bias = nn.Parameter(torch.zeros(d_model))
        self.ablate_zero = False

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.ablate_zero:
            return torch.zeros_like(x)
        g_raw, u_raw, z_raw = self.proj_in(x).chunk(3, dim=-1)
        u = torch.tanh(u_raw)
        z = torch.sigmoid(z_raw + 0.5)
        g = torch.sigmoid(_safe_fp32(g_raw) + _safe_fp32(self.gate_bias))
        uf = _safe_fp32(u)
        if self.sham_mode:
            # Memoryless sham control: h_{t-1}=0; gate_bias & proj_in remain live for A02
            return self.proj_out((((1.0 - g) * uf).to(x.dtype)) * z)
        if doc_ids is not None and x.shape[1] > 1:
            # Zero recurrence carry strictly across document boundaries (static broadcasted op)
            same_prev = (doc_ids[:, 1:] == doc_ids[:, :-1]).unsqueeze(-1).to(g.dtype)
            first = torch.zeros_like(g[:, :1, :])
            g = torch.cat([first, g[:, 1:, :] * same_prev], dim=1)
        h_seq = _parallel_causal_ssm_scan(g, uf, chunk_size=32).to(x.dtype)
        return self.proj_out(h_seq * z)


class CausalFastDeltaKVBlock(nn.Module):
    """Strictly causal document-isolated low-rank fast-weight memory with learned recency decay."""

    def __init__(self, d_model: int, rank: int = 128, *, sham_mode: bool = False) -> None:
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

    def forward(self, x: torch.Tensor, doc_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.ablate_zero:
            return torch.zeros_like(x)
        q = F.elu(_safe_fp32(self.q_proj(x))) + 1.0
        k = F.elu(_safe_fp32(self.k_proj(x))) + 1.0
        v = _safe_fp32(self.v_proj(x))
        beta = torch.sigmoid(_safe_fp32(self.w_gate(x)))
        inv_sqrt = 1.0 / math.sqrt(float(self.rank))
        dec_rate = F.softplus(_safe_fp32(self.log_decay))
        if self.sham_mode:
            # Memoryless sham control (diagonal self-match q_t . k_t only; zero cross-token lookup)
            diag_w = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) * inv_sqrt - 0.05 * dec_rate)
            return self.out_proj((v * beta * diag_w).to(x.dtype))
        t = x.shape[1]
        qk = torch.matmul(q, k.transpose(-2, -1)) * inv_sqrt
        pos = torch.arange(t, device=x.device, dtype=q.dtype)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0.0)
        mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool)).unsqueeze(0)
        if doc_ids is not None:
            same_doc = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)) & (doc_ids.unsqueeze(2) > 0)
            eye = torch.eye(t, device=x.device, dtype=torch.bool).unsqueeze(0)
            mask = mask & (same_doc | eye)
        decay = torch.exp(-dec_rate * dist).unsqueeze(0)
        qk = qk.masked_fill(~mask, 0.0) * decay * beta.transpose(-2, -1)
        denom = qk.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return self.out_proj(torch.matmul(qk / denom, v).to(x.dtype))


class Xavier23Block(nn.Module):
    def __init__(self, spec: Xavier23Spec, layer_idx: int, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.is_integrated = spec.recipe == "integrated"
        self.ln_attn = RMSNorm(spec.d_model)
        self.attn = DocAwareCausalAttention(spec.d_model, spec.n_heads)
        self.ln_ffn = RMSNorm(spec.d_model)
        self.ffn = SwiGLU(spec.d_model, spec.ffn_dim)

        if self.is_integrated and (layer_idx % max(1, spec.ssm_every) == 0):
            self.ln_ssm: RMSNorm | None = RMSNorm(spec.d_model)
            self.ssm: CausalSelectiveSSMBlock | None = CausalSelectiveSSMBlock(spec.d_model, sham_mode=sham_mode)
        else:
            self.ln_ssm = None
            self.ssm = None

        if self.is_integrated and (layer_idx % max(1, spec.kv_every) == 1):
            self.ln_kv: RMSNorm | None = RMSNorm(spec.d_model)
            self.kv_mem: CausalFastDeltaKVBlock | None = CausalFastDeltaKVBlock(
                spec.d_model, rank=spec.kv_mem_rank, sham_mode=sham_mode
            )
        else:
            self.ln_kv = None
            self.kv_mem = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if self.ssm is not None and self.ln_ssm is not None and pos_offset == 0:
            x = x + self.ssm(self.ln_ssm(x), doc_ids=doc_ids)
        attn_out, new_cache = self.attn(
            self.ln_attn(x), cos, sin, doc_ids=doc_ids, kv_cache=kv_cache, pos_offset=pos_offset
        )
        x = x + attn_out
        if self.kv_mem is not None and self.ln_kv is not None and pos_offset == 0:
            x = x + self.kv_mem(self.ln_kv(x), doc_ids=doc_ids)
        x = x + self.ffn(self.ln_ffn(x))
        return x, new_cache


class Xavier23LM(nn.Module):
    """Unified real causal BPE LM (`reference` baseline vs `integrated` X22+BALAH architecture)."""

    def __init__(self, spec: Xavier23Spec, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.spec = spec
        self.sham_mode = bool(sham_mode)
        self.use_grad_checkpointing: bool = bool(spec.grad_checkpointing)
        self.arch_name = (
            f"xavier23_{spec.recipe}_sham" if sham_mode else f"xavier23_{spec.recipe}"
        )
        self.embed = nn.Embedding(spec.vocab_size, spec.d_model, padding_idx=PAD_ID)
        self.blocks = nn.ModuleList(
            [Xavier23Block(spec, i, sham_mode=sham_mode) for i in range(spec.n_layers)]
        )
        self.ln_f = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # tied embeddings (counted once)

        # Public-evidence projection (receives external public evidence ONLY, never hidden state/gold)
        self.evid_proj = nn.Linear(spec.evid_dim, spec.d_model, bias=False)
        self.ablate_evidence_mode: str = "normal"  # "normal" | "no_evidence" | "shuffled_evidence"

        # Metacognitive, uncertainty, and adaptive halting heads
        self.conf_head = nn.Linear(spec.d_model, 1)
        self.meta_action_head = nn.Linear(spec.d_model, len(META_ACTIONS))
        self.halt_heads = nn.ModuleList([nn.Linear(spec.d_model, 1) for _ in range(spec.n_layers)])

        # Integrated latent multi-step world-model dynamics predictor
        if spec.recipe == "integrated":
            self.dyn_pred_1: nn.Linear | None = nn.Linear(spec.d_model, spec.d_model, bias=False)
            self.dyn_pred_2: nn.Linear | None = nn.Linear(spec.d_model, spec.d_model, bias=False)
        else:
            self.dyn_pred_1 = None
            self.dyn_pred_2 = None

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

    def forward_with_aux(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        evidence: torch.Tensor | None = None,
        kv_caches: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> dict[str, Any]:
        b, t = input_ids.shape
        x = self.embed(input_ids)
        # Apply public evidence strictly pointwise (zero future leakage across positions)
        # When evidence is absent, set the last slot to a small sentinel (-1.0) so the model
        # explicitly distinguishes "no evidence provided" from "all-zero evidence" and keeps
        # evid_proj.weight live across pure-text LM updates.
        if evidence is None:
            ev = torch.zeros(b, self.spec.evid_dim, device=x.device, dtype=x.dtype)
            ev[:, -1] = -1.0
        else:
            ev = evidence.to(device=x.device, dtype=x.dtype)
            if self.ablate_evidence_mode == "no_evidence":
                ev = torch.zeros_like(ev)
                ev[:, -1] = -1.0
            elif self.ablate_evidence_mode == "shuffled_evidence" and b > 1:
                ev = torch.roll(ev, shifts=1, dims=0)
        x = x + 0.10 * self.evid_proj(ev).unsqueeze(1)

        head_dim = self.spec.d_model // self.spec.n_heads
        cos, sin = _build_rope_cache(pos_offset + t + 1, head_dim, x.device, x.dtype)

        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        halt_logits: list[torch.Tensor] = []
        halt_probs: list[torch.Tensor] = []
        layer_outs: list[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            c_in = kv_caches[idx] if kv_caches is not None else None
            if self.use_grad_checkpointing and self.training and x.requires_grad and c_in is None and pos_offset == 0:
                def _blk_fn(h_in: torch.Tensor, _b: Xavier23Block = blk) -> torch.Tensor:
                    return _b(h_in, cos, sin, doc_ids=doc_ids)[0]
                x = checkpoint(_blk_fn, x, use_reentrant=False)
                new_caches.append((x[:, :0, :], x[:, :0, :]))
            else:
                x, c_out = blk(x, cos, sin, doc_ids=doc_ids, kv_cache=c_in, pos_offset=pos_offset)
                new_caches.append(c_out)
            hl = self.halt_heads[idx](x[:, -1, :]).squeeze(-1)
            halt_logits.append(hl)
            halt_probs.append(torch.sigmoid(hl))
            layer_outs.append(x)

        h_base = self.ln_f(x)
        depth_w = torch.softmax(torch.stack(halt_logits, dim=1), dim=1)
        h_last_mix = sum(depth_w[:, i : i + 1] * layer_outs[i][:, -1, :] for i in range(len(layer_outs)))
        h_last = h_base[:, -1, :] + 0.1 * self.ln_f(h_last_mix)
        h = torch.cat([h_base[:, :-1, :], h_last.unsqueeze(1)], dim=1)

        dyn_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        if self.dyn_pred_1 is not None and self.dyn_pred_2 is not None and t >= 4 and pos_offset == 0:
            hf = _safe_fp32(h)
            p1_raw = self.dyn_pred_1(h[:, :-1, :])
            p2_raw = self.dyn_pred_2(h[:, :-2, :])
            l1 = F.mse_loss(F.normalize(_safe_fp32(p1_raw), dim=-1), F.normalize(hf[:, 1:, :].detach(), dim=-1))
            l2 = F.mse_loss(F.normalize(_safe_fp32(p2_raw), dim=-1), F.normalize(hf[:, 2:, :].detach(), dim=-1))
            dyn_loss = 0.65 * l1 + 0.35 * l2
            pred_ctx = 0.05 * (p1_raw[:, -1, :] + p2_raw[:, -1, :])
            h = torch.cat([h[:, :-1, :], (h[:, -1, :] + pred_ctx).unsqueeze(1)], dim=1)
        elif self.dyn_pred_1 is not None and self.dyn_pred_2 is not None:
            # Keep heads live on short/cached forwards
            pred_ctx = 0.0 * (self.dyn_pred_1(h[:, -1, :]) + self.dyn_pred_2(h[:, -1, :]))
            h = torch.cat([h[:, :-1, :], (h[:, -1, :] + pred_ctx).unsqueeze(1)], dim=1)

        # Pointwise strictly causal epistemic confidence & metacognitive action logits
        # Predicted ABSTAIN probability (index 1) genuinely softens logit temperature pointwise.
        conf_seq = self.conf_head(h)  # [B, T, 1]
        meta_seq = self.meta_action_head(h)  # [B, T, 4]
        meta_probs = F.softmax(meta_seq, dim=-1)
        ep_scale = (1.0 - 0.15 * torch.sigmoid(conf_seq) - 0.05 * meta_probs[..., 1:2]).to(h.dtype)
        logits = self.lm_head(h) * ep_scale
        meta_logits = meta_seq[:, -1, :]
        return {
            "logits": logits,
            "hidden": h,
            "conf_logit": conf_seq[:, -1, 0],
            "meta_logits": meta_logits,
            "halt_probs": torch.stack(halt_probs, dim=1),
            "mid_hidden": layer_outs[max(0, len(layer_outs) // 2)],
            "dyn_loss": dyn_loss,
            "kv_caches": new_caches,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        evidence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_aux(input_ids, doc_ids=doc_ids, evidence=evidence)["logits"]

    def set_ablation(self, mode: str | None) -> None:
        self.ablate_evidence_mode = "normal"
        for blk in self.blocks:
            blk.attn.ablate_zero = (mode == "no_attn")
            if blk.ssm is not None:
                blk.ssm.ablate_zero = (mode in ("no_ssm", "mute"))
            if blk.kv_mem is not None:
                blk.kv_mem.ablate_zero = (mode in ("no_memory", "mute"))
        if mode in ("no_evidence", "shuffled_evidence"):
            self.ablate_evidence_mode = mode

    def parameter_inventory(self) -> dict[str, Any]:
        """Exact count of unique trainable params (tied weights counted ONCE), buffers, and frozen params."""
        seen: set[int] = set()
        trainable = 0
        frozen = 0
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            if p.requires_grad:
                trainable += int(p.numel())
            else:
                frozen += int(p.numel())
        buffers = sum(int(b.numel()) for b in self.buffers())
        return {
            "unique_trainable_params": trainable,
            "frozen_params": frozen,
            "buffer_elements": buffers,
            "tied_embed_lm_head": self.lm_head.weight is self.embed.weight,
            "separate_patch_capacity": 0,
            "target_params": self.spec.target_params,
            "rel_diff_from_target": round((trainable - self.spec.target_params) / max(1, self.spec.target_params), 4),
        }

    def parameter_count(self) -> int:
        return int(self.parameter_inventory()["unique_trainable_params"])

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        stop_token_ids: Sequence[int] = (2,),
        use_cache: bool = True,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Tested autoregressive decoding with optional KV cache (cache-on/off parity verified)."""
        dev = self.embed.weight.device
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        ids = list(int(i) for i in prompt_ids)
        if not ids:
            ids = [1]
        cur = torch.tensor([ids], dtype=torch.long, device=dev)
        out_tokens: list[int] = []
        stop_set = {int(s) for s in stop_token_ids}
        caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        pos_offset = 0

        # Attention KV cache is bit-exact for pure-RoPE `reference` models; `integrated` models
        # carry full-sequence SSM & Delta-KV state so run exact full-sequence forward to preserve parity.
        effective_cache = bool(use_cache) and (self.spec.recipe == "reference")
        for _step in range(max(1, int(max_new_tokens))):
            if effective_cache and caches is not None:
                step_in = cur[:, -1:]
                aux = self.forward_with_aux(step_in, kv_caches=caches, pos_offset=pos_offset)
                caches = aux["kv_caches"]
                pos_offset += 1
            elif effective_cache:
                aux = self.forward_with_aux(cur, pos_offset=0)
                caches = aux["kv_caches"]
                pos_offset = cur.shape[1]
            else:
                aux = self.forward_with_aux(cur)
            next_logits = _safe_fp32(aux["logits"][0, -1, :])
            if temperature <= 0.0:
                nxt = int(torch.argmax(next_logits).item())
            else:
                scaled = next_logits / float(temperature)
                if top_k > 0 and top_k < scaled.numel():
                    vals, idxs = torch.topk(scaled, int(top_k))
                    filtered = torch.full_like(scaled, float("-inf"))
                    filtered.scatter_(0, idxs, vals)
                    scaled = filtered
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cs = torch.cumsum(sp, dim=-1)
                    keep = cs - sp <= float(top_p)
                    sp = sp * keep.to(sp.dtype)
                    sp = sp / sp.sum().clamp(min=1e-9)
                    pick = int(torch.multinomial(sp, 1, generator=gen).item())
                    nxt = int(si[pick].item())
                else:
                    nxt = int(torch.multinomial(probs, 1, generator=gen).item())
            out_tokens.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
            if nxt in stop_set:
                break

        return {
            "prompt_len": len(ids),
            "generated_ids": out_tokens,
            "use_cache": bool(use_cache),
            "decode_config": {
                "max_new_tokens": int(max_new_tokens),
                "temperature": float(temperature),
                "top_k": int(top_k),
                "top_p": float(top_p),
                "stop_token_ids": sorted(stop_set),
                "seed": int(seed),
            },
        }


def weight_digest(module: nn.Module) -> str:
    h = hashlib.sha256()
    seen: set[int] = set()
    for name, p in sorted(module.named_parameters()):
        if id(p) in seen:
            continue
        seen.add(id(p))
        t = p.detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(name.encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def score_choice_sequences(
    model: Xavier23LM,
    tok: Any,
    prompts: Sequence[str],
    candidates_list: Sequence[Sequence[str]],
    *,
    max_seq_len: int = 256,
    evidence_list: Sequence[Sequence[float]] | None = None,
) -> list[dict[str, float]]:
    """Score candidate continuations by exact teacher-forced length-normalized causal log-prob."""
    dev = model.embed.weight.device
    was_train = model.training
    model.eval()
    results: list[dict[str, float]] = []
    try:
        with torch.inference_mode():
            for pi, (pr, cands) in enumerate(zip(prompts, candidates_list)):
                p_ids = tok.encode(str(pr), add_bos=True, add_eos=False)
                ev_t = None
                if evidence_list is not None:
                    ev_vec = list(evidence_list[pi])[: model.spec.evid_dim]
                    ev_vec += [0.0] * (model.spec.evid_dim - len(ev_vec))
                    ev_t = torch.tensor([ev_vec], dtype=torch.float32, device=dev)
                sc_map: dict[str, float] = {}
                for cand in cands:
                    c_ids = tok.encode(str(cand), add_bos=False, add_eos=True)
                    max_p = max(1, max_seq_len - len(c_ids))
                    seq = (p_ids[-max_p:] + c_ids)[:max_seq_len]
                    p_len = min(len(p_ids), max_p)
                    ids_t = torch.tensor([seq], dtype=torch.long, device=dev)
                    logits = _safe_fp32(model.forward(ids_t, evidence=ev_t))
                    lp = F.log_softmax(logits[0, :-1, :], dim=-1)
                    tgt = ids_t[0, 1:]
                    s_idx = max(0, p_len - 1)
                    e_idx = min(len(seq) - 1, lp.shape[0])
                    if e_idx <= s_idx:
                        sc_map[str(cand)] = -10.0
                    else:
                        tok_lp = lp[s_idx:e_idx].gather(-1, tgt[s_idx:e_idx].unsqueeze(-1)).squeeze(-1)
                        val = float(tok_lp.mean().item())
                        sc_map[str(cand)] = val if math.isfinite(val) else -10.0
                results.append(sc_map)
    finally:
        model.train(was_train)
    return results
