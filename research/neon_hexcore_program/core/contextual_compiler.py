"""New Invention N01: Contextual Dual-Cone Compiler-Executor (CDCE) & NonDilutedCognitiveRouter."""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .parallel_scan import multiplicative_reset_scan


def _fp32_dev(t: torch.Tensor) -> str:
    return "cuda" if t.device.type == "cuda" and torch.cuda.is_available() else "cpu"


class CosineNormalizedRuleExtractor(nn.Module):
    """L2-normalized Q/K bilinear addressing with bounded FP32 temperature (fixes Y8 width collapse)."""

    def __init__(self, d_model: int, d_rule: int, use_cosine: bool = True, max_scale: float = 20.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_rule = d_rule
        self.use_cosine = use_cosine
        self.max_scale = max_scale
        self.q_proj = nn.Linear(d_model, d_rule, bias=False)
        self.k_proj = nn.Linear(d_model, d_rule, bias=False)
        self.v_proj = nn.Linear(d_model, d_rule, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(8.0)))

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal normalized retrieval producing contextual rule summaries [B, T, d_rule] and attn weights."""
        with torch.amp.autocast(device_type=_fp32_dev(h), enabled=False):
            hf = h.float()
            B, T, _ = hf.shape
            q = self.q_proj(hf)
            k = self.k_proj(hf)
            v = self.v_proj(hf)
            if self.use_cosine:
                q = F.normalize(q, dim=-1, eps=1e-6)
                k = F.normalize(k, dim=-1, eps=1e-6)
                scale = torch.exp(self.log_scale.float().clamp(0.0, math.log(self.max_scale)))
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            else:
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.d_rule))

            causal = torch.triu(torch.ones(T, T, device=hf.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
            if mask is not None:
                # Avoid masking out the query position itself
                key_mask = (~mask.bool()).unsqueeze(1).expand(B, T, T).clone()
                diag = torch.eye(T, device=hf.device, dtype=torch.bool).unsqueeze(0)
                key_mask = key_mask & (~diag)
                scores = scores.masked_fill(key_mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v)
        return ctx.to(h.dtype), attn


class ContextualDualConeExecutor(nn.Module):
    """Per-episode dynamic Dual-Cone (Delta_1 (+) Polar L2) operator compiler + O(log T) scan.

    Eliminates CE-29 (static ops cannot model fresh in-context permutations), Y8 key-magnitude
    regression (via CosineNormalizedRuleExtractor), and Gen-B reset erasure (reset_bias=-4.0).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        disc_dim: int = 16,
        polar_dim: int = 4,
        d_rule: int = 64,
        use_cosine: bool = True,
        reset_bias_init: float = -4.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.disc_dim = disc_dim
        self.polar_dim = polar_dim
        self.state_dim = num_heads * (disc_dim + polar_dim)

        self.rule_extractor = CosineNormalizedRuleExtractor(d_model, d_rule, use_cosine=use_cosine)
        # Map rule context + local embedding into per-token discrete Delta_1 operator logits
        in_dim = d_model + d_rule
        self.disc_op_proj = nn.Linear(in_dim, num_heads * disc_dim * disc_dim)
        if polar_dim > 0:
            # Skew-symmetric Cayley generator S = (A - A^T)/2 + bounded contraction s
            self.polar_skew_proj = nn.Linear(in_dim, num_heads * polar_dim * polar_dim)
            self.polar_sv_proj = nn.Linear(in_dim, num_heads * polar_dim)
        else:
            self.register_parameter("polar_skew_proj", None)
            self.register_parameter("polar_sv_proj", None)

        self.reset_gate = nn.Linear(d_model, num_heads)
        nn.init.constant_(self.reset_gate.bias, reset_bias_init)
        nn.init.normal_(self.reset_gate.weight, std=0.02)

        self.disc_init_proj = nn.Linear(in_dim, num_heads * disc_dim)
        self.polar_init_proj = nn.Linear(in_dim, num_heads * polar_dim) if polar_dim > 0 else None

        # Causal investigation toggles
        self.disable_state_transport: bool = False
        self.disable_discrete_fiber: bool = False
        self.disable_polar_fiber: bool = False
        self.state_override: Optional[torch.Tensor] = None

    @property
    def use_cosine_addressing(self) -> bool:
        return self.rule_extractor.use_cosine

    @use_cosine_addressing.setter
    def use_cosine_addressing(self, value: bool) -> None:
        self.rule_extractor.use_cosine = bool(value)

    def _compile_discrete_ops(self, feat: torch.Tensor) -> torch.Tensor:
        B, T, _ = feat.shape
        raw = self.disc_op_proj(feat).view(B, T, self.num_heads, self.disc_dim, self.disc_dim)
        # Center around identity so initial routing preserves state unless rule overrides
        eye = torch.eye(self.disc_dim, device=feat.device, dtype=torch.float32).view(1, 1, 1, self.disc_dim, self.disc_dim)
        logits = raw.float() + 2.5 * eye
        ops = F.softmax(logits, dim=-2).permute(0, 2, 1, 3, 4)  # [B, H, T, d_s, d_s]
        return ops

    def _compile_polar_ops(self, feat: torch.Tensor) -> torch.Tensor:
        B, T, _ = feat.shape
        raw = self.polar_skew_proj(feat).float().view(B, T, self.num_heads, self.polar_dim, self.polar_dim)
        S = 0.5 * (raw - raw.transpose(-2, -1))
        I = torch.eye(self.polar_dim, device=feat.device, dtype=torch.float32).view(1, 1, 1, self.polar_dim, self.polar_dim)
        # Cayley transform Q = (I + S)^{-1} (I - S) in small head dim (e.g., 4x4) is smooth & exactly orthogonal
        Q = torch.linalg.solve(I + S, I - S)
        sv = torch.sigmoid(self.polar_sv_proj(feat).float() + 2.0).view(B, T, self.num_heads, 1, self.polar_dim)
        return (Q * sv).permute(0, 2, 1, 3, 4)  # [B, H, T, d_p, d_p]

    def forward(self, h_ctx: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        B, T, _ = h_ctx.shape
        if self.disable_state_transport:
            zeros = torch.zeros(B, T, self.state_dim, dtype=h_ctx.dtype, device=h_ctx.device)
            return {
                "state": zeros,
                "disc_state": zeros[..., : self.num_heads * self.disc_dim],
                "polar_state": zeros[..., self.num_heads * self.disc_dim :],
                "reset_gates": torch.zeros(B, self.num_heads, T, 1, dtype=torch.float32, device=h_ctx.device),
            }

        with torch.amp.autocast(device_type=_fp32_dev(h_ctx), enabled=False):
            hf = h_ctx.float()
            rule_ctx, attn = self.rule_extractor(hf, mask=padding_mask)
            feat = torch.cat([hf, rule_ctx], dim=-1)

            g = torch.sigmoid(self.reset_gate(hf)).permute(0, 2, 1).unsqueeze(-1)  # [B, H, T, 1]
            # Force t=0 to inject initial state cleanly
            g0 = torch.ones(B, self.num_heads, 1, 1, dtype=torch.float32, device=hf.device)
            g = torch.cat([g0, g[:, :, 1:, :]], dim=2)

            M_disc = self._compile_discrete_ops(feat)
            u_disc = F.softmax(self.disc_init_proj(feat).view(B, T, self.num_heads, self.disc_dim), dim=-1).permute(0, 2, 1, 3)

            if self.disable_discrete_fiber:
                disc_seq = torch.zeros_like(u_disc)
            else:
                disc_seq = multiplicative_reset_scan(M_disc, g, u_disc, use_parallel=True)

            if self.polar_dim > 0 and not self.disable_polar_fiber:
                M_polar = self._compile_polar_ops(feat)
                u_polar = torch.tanh(self.polar_init_proj(feat).view(B, T, self.num_heads, self.polar_dim)).permute(0, 2, 1, 3)
                polar_seq = multiplicative_reset_scan(M_polar, g, u_polar, use_parallel=True)
            else:
                polar_seq = torch.zeros(
                    B, self.num_heads, T, self.polar_dim, dtype=torch.float32, device=hf.device
                )

            if self.state_override is not None:
                # Substitute supplied oracle discrete state across sequence (e.g., at a test checkpoint)
                ov = self.state_override.float().view(B, self.num_heads, T, self.disc_dim)
                disc_seq = ov

            disc_flat = disc_seq.permute(0, 2, 1, 3).reshape(B, T, self.num_heads * self.disc_dim)
            polar_flat = polar_seq.permute(0, 2, 1, 3).reshape(B, T, self.num_heads * self.polar_dim)
            state = torch.cat([disc_flat, polar_flat], dim=-1)

        return {
            "state": state.to(h_ctx.dtype),
            "disc_state": disc_flat.to(h_ctx.dtype),
            "polar_state": polar_flat.to(h_ctx.dtype),
            "reset_gates": g,
            "rule_attn": attn,
        }


class NonDilutedCognitiveRouter(nn.Module):
    """Convex logit-level Cognitive Switch between separated S_lang and S_state readout heads.

    Fixes Gen-B's 87.5% x_lang concatenation dilution so disabling state transport genuinely
    zeroes the compositional pathway whenever alpha -> 1.
    """

    def __init__(self, lang_dim: int, state_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lang_head = nn.Linear(lang_dim, out_dim)
        self.state_head = nn.Linear(state_dim, out_dim)
        self.alpha_gate = nn.Linear(lang_dim, 1)
        nn.init.normal_(self.alpha_gate.weight, std=0.02)
        nn.init.constant_(self.alpha_gate.bias, 0.0)

        self.disable_lang: bool = False
        self.disable_state: bool = False
        self.invert_router: bool = False

    def forward(self, h_lang: torch.Tensor, h_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.alpha_gate(h_lang))
        if self.invert_router:
            alpha = 1.0 - alpha

        lang_logits = torch.zeros(h_lang.shape[:-1] + (self.lang_head.out_features,), dtype=h_lang.dtype, device=h_lang.device) if self.disable_lang else self.lang_head(h_lang)
        state_logits = torch.zeros(h_state.shape[:-1] + (self.state_head.out_features,), dtype=h_state.dtype, device=h_state.device) if self.disable_state else self.state_head(h_state)
        logits = (1.0 - alpha) * lang_logits + alpha * state_logits
        return logits, alpha

    def polarization_loss(self, alpha: torch.Tensor) -> torch.Tensor:
        return (alpha * (1.0 - alpha)).mean()


class CDCEByteAdapter(nn.Module):
    """Injects ContextualDualConeExecutor state cleanly into Elendril's FP32 log_p_unified."""

    def __init__(self, d_model: int, vocab_size: int = 260, **cdce_kwargs: int | bool | float) -> None:
        super().__init__()
        self.cdce = ContextualDualConeExecutor(d_model, **cdce_kwargs)
        self.state_norm = nn.LayerNorm(self.cdce.state_dim)
        self.byte_proj = nn.Linear(self.cdce.state_dim, vocab_size, bias=False)
        nn.init.normal_(self.byte_proj.weight, std=0.02)
        self.scale = nn.Parameter(torch.tensor(0.25))
        self.disable_donor: bool = False

    def forward(self, log_p_unified: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.disable_donor:
            return log_p_unified, {"donor_delta_absmax": torch.tensor(0.0, device=log_p_unified.device)}
        with torch.amp.autocast(device_type=_fp32_dev(log_p_unified), enabled=False):
            out = self.cdce(hidden.float())
            state_normed = self.state_norm(out["state"].float())
            delta = self.scale.float().clamp(-2.0, 2.0) * self.byte_proj(state_normed)
            combined = F.log_softmax(log_p_unified.float() + delta, dim=-1)
        out["donor_delta_absmax"] = delta.detach().abs().max()
        return combined.to(log_p_unified.dtype), out

    def activity_certificate(self) -> Dict[str, float]:
        """Verify donor path carries nonzero trainable parameters and gradient norms."""
        grad_norm = 0.0
        param_norm = 0.0
        for p in self.parameters():
            param_norm += float(p.detach().float().pow(2).sum().item())
            if p.grad is not None:
                grad_norm += float(p.grad.detach().float().pow(2).sum().item())
        return {
            "donor_param_norm": math.sqrt(param_norm),
            "donor_grad_norm": math.sqrt(grad_norm),
            "donor_scale": float(self.scale.detach().item()),
        }
