"""Five Complete Intelligence Architectures (micro, S3, S9, S20) + Exact Parameter Receipts.

1. Arch A: BaselineRoPEModel & PointerRoPEModel (Elendril-style causal GQA + prefix pointer mixture).
2. Arch B: QIOSv2Model (Repaired Hexcore Dual-Stream DualFiber scan + NonDilutedCognitiveRouter).
3. Arch C: NeonCDCEModel (Pointer reader + ContextualDualConeExecutor + NonDilutedCognitiveRouter).
4. Arch D: ElendrilHexcoreGraftWrapper (X7 / Pointer parent + AR-CT / CDCE / Dense / Sham controls).
5. Arch E: HitchhikerHexcoreDecomposedModel (RelationReader -> Cosine/Dot GraphExecutor -> StoppingController).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.contextual_compiler import (
    CDCEByteAdapter,
    ContextualDualConeExecutor,
    NonDilutedCognitiveRouter,
)
from ..core.geometries import ContractiveOperatorBank
from ..core.parallel_scan import multiplicative_reset_scan

SCALE_SPECS: Dict[str, Dict[str, int]] = {
    "micro": {"width": 96, "layers": 2, "heads": 4, "kv_heads": 2, "ffn": 256, "state_dim": 32, "vocab": 260},
    "S3": {"width": 256, "layers": 4, "heads": 8, "kv_heads": 4, "ffn": 768, "state_dim": 80, "vocab": 260},
    "S9": {"width": 384, "layers": 6, "heads": 8, "kv_heads": 4, "ffn": 1152, "state_dim": 96, "vocab": 260},
    "S20": {"width": 512, "layers": 6, "heads": 8, "kv_heads": 4, "ffn": 1536, "state_dim": 128, "vocab": 260},
}


def _fp32_dev(t: torch.Tensor) -> str:
    return "cuda" if t.device.type == "cuda" and torch.cuda.is_available() else "cpu"


def parameter_receipt(model: nn.Module) -> Dict[str, Any]:
    """Report exact total, trainable, buffer bytes, and FP32 AdamW state memory."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buf_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    adamw_mb = (trainable * 12) / (1024 * 1024)  # param fp32 + m + v
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "param_mb": round(param_bytes / (1024 * 1024), 3),
        "aux_buffer_kb": round(buf_bytes / 1024, 3),
        "estimated_adamw_state_mb": round(adamw_mb, 3),
    }


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack([out1, out2], dim=-1).flatten(-2)


def _rope_cache(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(1, half)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=_fp32_dev(x), enabled=False):
            xf = x.float()
            rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
            out = xf * rms * self.weight.float()
        return out.to(x.dtype)


class GQACausalBlock(nn.Module):
    """Pre-norm RMSNorm + GQA + FP32 RoPE + QK-Norm + SwiGLU causal block with disable_attention switch."""

    def __init__(self, width: int, heads: int, kv_heads: int, ffn: int) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.norm1 = RMSNorm(width)
        self.q_proj = nn.Linear(width, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.q_scale = nn.Parameter(torch.ones(1, heads, 1, self.head_dim))
        self.k_scale = nn.Parameter(torch.ones(1, kv_heads, 1, self.head_dim))

        self.norm2 = RMSNorm(width)
        self.w_gate = nn.Linear(width, ffn, bias=False)
        self.w_up = nn.Linear(width, ffn, bias=False)
        self.w_down = nn.Linear(ffn, width, bias=False)
        self.disable_attention: bool = False
        self._last_attn: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        if not self.disable_attention:
            h = self.norm1(x)
            with torch.amp.autocast(device_type=_fp32_dev(h), enabled=False):
                hf = h.float()
                q = self.q_proj(hf).view(B, T, self.heads, self.head_dim).transpose(1, 2)
                k = self.k_proj(hf).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
                v = self.v_proj(hf).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

                q = F.normalize(q, dim=-1, eps=1e-6) * self.q_scale.float()
                k = F.normalize(k, dim=-1, eps=1e-6) * self.k_scale.float()
                cos, sin = _rope_cache(T, self.head_dim, hf.device)
                q = _apply_rope(q, cos, sin)
                k = _apply_rope(k, cos, sin)

                if self.heads != self.kv_heads:
                    rep = self.heads // self.kv_heads
                    k = k.repeat_interleave(rep, dim=1)
                    v = v.repeat_interleave(rep, dim=1)

                scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
                causal = torch.triu(torch.ones(T, T, device=hf.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal[None, None, :, :], float("-inf"))
                if padding_mask is not None:
                    key_pad = (~padding_mask.bool()).view(B, 1, 1, T).expand(B, 1, T, T).clone()
                    diag = torch.eye(T, device=hf.device, dtype=torch.bool).view(1, 1, T, T)
                    scores = scores.masked_fill(key_pad & (~diag), float("-inf"))
                attn = F.softmax(scores, dim=-1)
                self._last_attn = attn.detach()
                ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, C)
                x = x + self.o_proj(ctx).to(x.dtype)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


def _init_healthy_transformer_(module: nn.Module, width: int) -> None:
    """Apply std = min(0.02, 1/sqrt(width)) init — permanently fixes Gen-B's loss=233..332 tied-embed bug."""
    std = min(0.02, 1.0 / math.sqrt(float(width)))
    for name, p in module.named_parameters():
        if p.dim() >= 2 and "weight" in name and "norm" not in name and "ops" not in name and "bank" not in name:
            nn.init.normal_(p, mean=0.0, std=std)


def _gather_last(seq: torch.Tensor, lengths: Optional[torch.Tensor]) -> torch.Tensor:
    B = seq.shape[0]
    if lengths is None:
        return seq[:, -1]
    idx = (lengths - 1).clamp(min=0, max=seq.shape[1] - 1)
    return seq[torch.arange(B, device=seq.device), idx]


class BaselineRoPEModel(nn.Module):
    """Arch A0: Clean dense GQA/RoPE/QK-Norm Transformer with healthy embedding initialization."""

    def __init__(self, scale: str = "micro") -> None:
        super().__init__()
        cfg = SCALE_SPECS[scale]
        self.cfg = cfg
        w = cfg["width"]
        self.token_embed = nn.Embedding(cfg["vocab"], w, padding_idx=0)
        self.blocks = nn.ModuleList(
            [GQACausalBlock(w, cfg["heads"], cfg["kv_heads"], cfg["ffn"]) for _ in range(cfg["layers"])]
        )
        self.norm_f = RMSNorm(w)
        self.lm_head = nn.Linear(w, cfg["vocab"], bias=False)
        self.lm_head.weight = self.token_embed.weight
        self.answer_head = nn.Linear(w, cfg["vocab"])
        _init_healthy_transformer_(self, w)
        nn.init.normal_(self.token_embed.weight, std=min(0.02, 1.0 / math.sqrt(float(w))))
        self.token_embed.weight.data[0].zero_()

    def set_disable_attention(self, flag: bool) -> None:
        for b in self.blocks:
            b.disable_attention = flag

    def forward_features(self, tokens: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pad_mask = tokens != 0
        x = self.token_embed(tokens)
        for blk in self.blocks:
            x = blk(x, padding_mask=pad_mask)
        h = self.norm_f(x)
        pooled = _gather_last(h, lengths)
        return h, pooled, pad_mask

    def forward(self, tokens: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        h, pooled, _ = self.forward_features(tokens, lengths=lengths)
        logits = self.answer_head(pooled)
        lm_logits = self.lm_head(h)
        return {"logits": logits, "lm_logits": lm_logits, "aux_loss": torch.tensor(0.0, device=tokens.device), "diagnostics": {}}


class PointerRoPEModel(BaselineRoPEModel):
    """Arch A1: Elendril-inspired strictly causal prefix Pointer-Copy Mixture over visible prompt bytes."""

    def __init__(self, scale: str = "micro") -> None:
        super().__init__(scale=scale)
        w = self.cfg["width"]
        self.ptr_q = nn.Linear(w, w // 2, bias=False)
        self.ptr_k = nn.Linear(w, w // 2, bias=False)
        self.copy_gate = nn.Linear(w, 1)
        _init_healthy_transformer_(self, w)
        self.token_embed.weight.data[0].zero_()
        self.disable_pointer: bool = False

    def forward(self, tokens: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        h, pooled, pad_mask = self.forward_features(tokens, lengths=lengths)
        B, T, _ = h.shape
        gen_logits = self.answer_head(pooled)
        with torch.amp.autocast(device_type=_fp32_dev(h), enabled=False):
            p_gen = F.softmax(gen_logits.float(), dim=-1)
            if self.disable_pointer:
                return {"logits": p_gen.clamp(min=1e-8).log(), "lm_logits": self.lm_head(h), "aux_loss": torch.tensor(0.0, device=tokens.device), "diagnostics": {"copy_gate": 0.0}}
            q = self.ptr_q(pooled.float()).unsqueeze(1)  # [B, 1, d]
            k = self.ptr_k(h.float())                     # [B, T, d]
            ptr_scores = torch.matmul(q, k.transpose(-2, -1)).squeeze(1) / math.sqrt(float(q.shape[-1]))
            ptr_scores = ptr_scores.masked_fill(~pad_mask, float("-inf"))
            ptr_attn = F.softmax(ptr_scores, dim=-1)
            p_copy = torch.zeros_like(p_gen)
            p_copy.scatter_add_(1, tokens.clamp(0, self.cfg["vocab"] - 1), ptr_attn)
            g = torch.sigmoid(self.copy_gate(pooled.float()))
            p_unified = (1.0 - g) * p_gen + g * p_copy
            logits = p_unified.clamp(min=1e-8).log()
        return {
            "logits": logits,
            "lm_logits": self.lm_head(h),
            "aux_loss": torch.tensor(0.0, device=tokens.device),
            "diagnostics": {"copy_gate": float(g.mean().item())},
        }


class QIOSv2Model(nn.Module):
    """Arch B: Repaired Hexcore Dual-Stream DualFiber Static-Op Core + NonDilutedCognitiveRouter."""

    def __init__(self, scale: str = "micro", num_ops: int = 8) -> None:
        super().__init__()
        cfg = SCALE_SPECS[scale]
        self.cfg = cfg
        w = cfg["width"]
        self.num_heads = 4
        self.head_dim = max(4, cfg["state_dim"] // self.num_heads)
        self.state_dim = self.num_heads * self.head_dim

        self.token_embed = nn.Embedding(cfg["vocab"], w, padding_idx=0)
        self.blocks = nn.ModuleList(
            [GQACausalBlock(w, cfg["heads"], cfg["kv_heads"], cfg["ffn"]) for _ in range(cfg["layers"])]
        )
        self.norm_f = RMSNorm(w)
        self.lm_head = nn.Linear(w, cfg["vocab"], bias=False)
        self.lm_head.weight = self.token_embed.weight

        # Token-anchored static DualFiber bank + vectorized parallel scan + persistent reset=-4.0
        self.bank = ContractiveOperatorBank(num_ops, self.num_heads, self.head_dim, geometry="dual_fiber")
        self.op_router = nn.Linear(w, self.num_heads * num_ops)
        self.reset_gate = nn.Linear(w, self.num_heads)
        nn.init.constant_(self.reset_gate.bias, -4.0)
        self.state_init = nn.Linear(w, self.state_dim)
        self.router = NonDilutedCognitiveRouter(w, self.state_dim, cfg["vocab"])

        _init_healthy_transformer_(self, w)
        nn.init.constant_(self.reset_gate.bias, -4.0)
        self.token_embed.weight.data[0].zero_()
        self.disable_state_transport: bool = False

    def set_disable_attention(self, flag: bool) -> None:
        for b in self.blocks:
            b.disable_attention = flag

    def forward(self, tokens: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        B, T = tokens.shape
        pad_mask = tokens != 0
        tok_emb = self.token_embed(tokens)
        x = tok_emb
        for blk in self.blocks:
            x = blk(x, padding_mask=pad_mask)
        h_lang = self.norm_f(x)
        pooled_lang = _gather_last(h_lang, lengths)

        if self.disable_state_transport:
            pooled_state = torch.zeros(B, self.state_dim, device=tokens.device, dtype=h_lang.dtype)
        else:
            with torch.amp.autocast(device_type=_fp32_dev(tok_emb), enabled=False):
                # Token-anchored routing + contextual initial state projection
                r_logits = self.op_router(tok_emb.float()).view(B, T, self.num_heads, -1)
                r_weights = F.softmax(r_logits, dim=-1).permute(0, 2, 1, 3)  # [B, H, T, K]
                ops = self.bank.effective_operators()  # [K, H, dh, dh]
                M_seq = torch.einsum("bhtk,khij->bhtij", r_weights, ops)
                g = torch.sigmoid(self.reset_gate(tok_emb.float())).permute(0, 2, 1).unsqueeze(-1)
                g = torch.cat([torch.ones(B, self.num_heads, 1, 1, device=tokens.device), g[:, :, 1:, :]], dim=2)
                u = self.state_init(tok_emb.float()).view(B, T, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
                h_state_seq = multiplicative_reset_scan(M_seq, g, u, use_parallel=True)
                h_state = h_state_seq.permute(0, 2, 1, 3).reshape(B, T, self.state_dim)
            pooled_state = _gather_last(h_state, lengths).to(h_lang.dtype)

        logits, alpha = self.router(pooled_lang, pooled_state)
        lm_logits = self.lm_head(h_lang)
        return {
            "logits": logits,
            "lm_logits": lm_logits,
            "aux_loss": 0.05 * self.router.polarization_loss(alpha),
            "diagnostics": {"alpha_mean": float(alpha.mean().item())},
        }


class NeonCDCEModel(nn.Module):
    """Arch C: Original Neon Architecture — Pointer Reader + Contextual Dual-Cone Compiler-Executor + NonDiluted Router."""

    def __init__(self, scale: str = "micro") -> None:
        super().__init__()
        cfg = SCALE_SPECS[scale]
        self.cfg = cfg
        w = cfg["width"]
        self.token_embed = nn.Embedding(cfg["vocab"], w, padding_idx=0)
        self.blocks = nn.ModuleList(
            [GQACausalBlock(w, cfg["heads"], cfg["kv_heads"], cfg["ffn"]) for _ in range(cfg["layers"])]
        )
        self.norm_f = RMSNorm(w)
        self.lm_head = nn.Linear(w, cfg["vocab"], bias=False)
        self.lm_head.weight = self.token_embed.weight

        disc_dim = max(8, min(16, cfg["state_dim"] // 8))
        polar_dim = 4
        self.cdce = ContextualDualConeExecutor(
            d_model=w,
            num_heads=4,
            disc_dim=disc_dim,
            polar_dim=polar_dim,
            d_rule=max(32, w // 4),
            use_cosine=True,
            reset_bias_init=-4.0,
        )
        self.router = NonDilutedCognitiveRouter(w, self.cdce.state_dim, cfg["vocab"])
        _init_healthy_transformer_(self, w)
        nn.init.constant_(self.cdce.reset_gate.bias, -4.0)
        self.token_embed.weight.data[0].zero_()

    def set_disable_attention(self, flag: bool) -> None:
        for b in self.blocks:
            b.disable_attention = flag

    def forward(self, tokens: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        pad_mask = tokens != 0
        x = self.token_embed(tokens)
        for blk in self.blocks:
            x = blk(x, padding_mask=pad_mask)
        h_lang = self.norm_f(x)
        cdce_out = self.cdce(h_lang, padding_mask=pad_mask)

        pooled_lang = _gather_last(h_lang, lengths)
        pooled_state = _gather_last(cdce_out["state"], lengths)
        logits, alpha = self.router(pooled_lang, pooled_state)
        lm_logits = self.lm_head(h_lang)
        return {
            "logits": logits,
            "lm_logits": lm_logits,
            "aux_loss": 0.05 * self.router.polarization_loss(alpha),
            "diagnostics": {
                "alpha_mean": float(alpha.mean().item()),
                "state_l2": float(pooled_state.detach().float().norm(dim=-1).mean().item()),
            },
        }


class ElendrilHexcoreGraftWrapper(nn.Module):
    """Arch D: Clean Elendril Graft & Matched Controls (parent, graft_cdce, dense_ctrl, sham_ctrl)."""

    def __init__(self, variant: str = "graft_cdce", scale: str = "micro") -> None:
        super().__init__()
        if variant not in ("parent", "graft_cdce", "dense_ctrl", "sham_ctrl"):
            raise ValueError(f"Unknown graft variant: {variant}")
        self.variant = variant
        self.parent = PointerRoPEModel(scale=scale)
        w = self.parent.cfg["width"]
        vocab = self.parent.cfg["vocab"]

        if variant in ("graft_cdce", "sham_ctrl"):
            self.donor = CDCEByteAdapter(w, vocab_size=vocab, num_heads=4, disc_dim=8, polar_dim=4, d_rule=max(32, w // 4))
        elif variant == "dense_ctrl":
            self.dense_mlp = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, vocab, bias=False))
            self.dense_scale = nn.Parameter(torch.tensor(0.25))
        self.disable_donor: bool = False

    def forward(self, tokens: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        h, pooled, pad_mask = self.parent.forward_features(tokens, lengths=lengths)
        parent_out = self.parent(tokens, lengths=lengths)
        log_p_base = F.log_softmax(parent_out["logits"].float(), dim=-1)

        if self.variant == "parent" or self.disable_donor:
            return {"logits": log_p_base, "lm_logits": parent_out["lm_logits"], "aux_loss": parent_out["aux_loss"], "diagnostics": {"variant": self.variant, "donor_active": False}}

        if self.variant == "dense_ctrl":
            delta = self.dense_scale.float() * self.dense_mlp(_gather_last(h, lengths).float())
            logits = F.log_softmax(log_p_base + delta, dim=-1)
            return {"logits": logits, "lm_logits": parent_out["lm_logits"], "aux_loss": parent_out["aux_loss"], "diagnostics": {"variant": self.variant, "donor_absmax": float(delta.detach().abs().max().item())}}

        # graft_cdce or sham_ctrl (zeros hidden input so sham receives content-blind sequence shape only)
        donor_in = torch.zeros_like(h) if self.variant == "sham_ctrl" else h
        combined_seq, d_diag = self.donor(log_p_base.unsqueeze(1).expand(-1, h.shape[1], -1), donor_in)
        logits = _gather_last(combined_seq, lengths)
        return {
            "logits": logits,
            "lm_logits": parent_out["lm_logits"],
            "aux_loss": parent_out["aux_loss"],
            "diagnostics": {"variant": self.variant, "donor_absmax": float(d_diag["donor_delta_absmax"].item())},
        }


class HitchhikerHexcoreDecomposedModel(nn.Module):
    """Arch E: Hitchhiker Cognitive Decomposition + Cosine-Normalized Dual-Cone Graph Executor (Y8 scaling rescue)."""

    def __init__(self, scale: str = "micro", use_cosine: bool = True, num_states: int = 16) -> None:
        super().__init__()
        cfg = SCALE_SPECS[scale]
        self.cfg = cfg
        w = cfg["width"]
        self.num_states = num_states
        self.use_cosine = use_cosine

        self.token_embed = nn.Embedding(cfg["vocab"], w, padding_idx=0)
        self.reader = nn.GRU(w, w // 2, batch_first=True, bidirectional=True)
        # Cosine-vs-dot bilinear edge addressing directly mirroring Hitchhiker Y8 localized probe
        self.edge_q = nn.Linear(w, w // 2, bias=False)
        self.edge_k = nn.Linear(w, w // 2, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(12.0)))
        self.cdce = ContextualDualConeExecutor(
            d_model=w,
            num_heads=4,
            disc_dim=num_states,
            polar_dim=0,
            d_rule=max(32, w // 4),
            use_cosine=use_cosine,
            reset_bias_init=-4.0,
        )
        self.state_readout = nn.Linear(self.cdce.state_dim, cfg["vocab"])
        self.halt_head = nn.Linear(self.cdce.state_dim + w, 4)
        self.lm_head = nn.Linear(w, cfg["vocab"], bias=False)
        self.lm_head.weight = self.token_embed.weight
        _init_healthy_transformer_(self, w)
        nn.init.constant_(self.cdce.reset_gate.bias, -4.0)
        self.token_embed.weight.data[0].zero_()

    def set_cosine_mode(self, flag: bool) -> None:
        self.use_cosine = bool(flag)
        self.cdce.use_cosine_addressing = bool(flag)

    def forward(self, tokens: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        pad_mask = tokens != 0
        emb = self.token_embed(tokens)
        h_read, _ = self.reader(emb)
        with torch.amp.autocast(device_type=_fp32_dev(h_read), enabled=False):
            hf = h_read.float()
            q = self.edge_q(hf)
            k = self.edge_k(hf)
            if self.use_cosine:
                q = F.normalize(q, dim=-1, eps=1e-6)
                k = F.normalize(k, dim=-1, eps=1e-6)
                scale = torch.exp(self.log_scale.float().clamp(0.0, math.log(25.0)))
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            else:
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(q.shape[-1]))
            T = tokens.shape[1]
            causal = torch.triu(torch.ones(T, T, device=hf.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
            self._last_edge_scores = scores.detach()
            attn = F.softmax(scores, dim=-1)
            h_bound = torch.matmul(attn, hf)

        cdce_out = self.cdce(h_bound.to(emb.dtype), padding_mask=pad_mask)
        pooled_state = _gather_last(cdce_out["state"], lengths)
        pooled_read = _gather_last(h_read, lengths)
        logits = self.state_readout(pooled_state)
        halt_logits = self.halt_head(torch.cat([pooled_state, pooled_read], dim=-1))
        return {
            "logits": logits,
            "halt_logits": halt_logits,
            "lm_logits": self.lm_head(h_read),
            "aux_loss": torch.tensor(0.0, device=tokens.device),
            "diagnostics": {"use_cosine": self.use_cosine},
        }


def build_architecture(name: str, scale: str = "micro", **kwargs: Any) -> nn.Module:
    """Factory across all 5 distinct Generation C architectures."""
    if name == "baseline_rope":
        return BaselineRoPEModel(scale=scale)
    if name == "pointer_rope":
        return PointerRoPEModel(scale=scale)
    if name == "qios_v2":
        return QIOSv2Model(scale=scale, **kwargs)
    if name == "neon_cdce":
        return NeonCDCEModel(scale=scale)
    if name.startswith("graft_"):
        variant_map = {
            "graft_parent": "parent",
            "graft_cdce": "graft_cdce",
            "graft_dense": "dense_ctrl",
            "graft_sham": "sham_ctrl",
        }
        return ElendrilHexcoreGraftWrapper(variant=variant_map[name], scale=scale)
    if name == "hitchhiker_hexcore":
        return HitchhikerHexcoreDecomposedModel(scale=scale, **kwargs)
    raise ValueError(f"Unknown architecture: {name}")
