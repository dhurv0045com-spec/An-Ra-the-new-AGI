"""Small causal language/state models for the Hexcore validation suite.

Public API: ``build_model(arm, scale)`` and ``build_optimizer(model, kind, ...)``.
The answer head predicts from the observed sequence only; no target/role labels
are accepted by ``forward``.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


SCALES = {
    "tiny": (32, 1, 4, 8),
    "S3": (256, 4, 4, 32),
    "S9": (304, 8, 4, 64),
    "S20": (408, 10, 6, 96),
}
VOCAB_SIZE = 256

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from anra.core.hexcore_state import ARCTStateBlock, AdaptiveCognitiveRouter, MemorylessDSRLayer
from training.hexcore_muon import HexCoreMuon


class RotaryAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads, self.dim = heads, width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, self.dim).unbind(2)
        q, k, v = (a.transpose(1, 2) for a in (q, k, v))
        # Rotate even/odd pairs in each head. All configured head dimensions are even.
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        inv = torch.exp(torch.arange(0, self.dim, 2, device=x.device).float() * (-math.log(10000.0) / self.dim))
        angle = pos[:, None] * inv[None, :]
        cos, sin = angle.cos()[None, None], angle.sin()[None, None]
        def rotate(z):
            a, d = z[..., 0::2], z[..., 1::2]
            c, s = cos.to(z.dtype), sin.to(z.dtype)
            return torch.stack((a * c - d * s, a * s + d * c), dim=-1).flatten(-2)
        q, k = rotate(q), rotate(k)
        causal = torch.ones((t, t), device=x.device, dtype=torch.bool).tril()
        mask = causal[None, None] & valid[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(b, t, c)) * valid.unsqueeze(-1)


class TransformerBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.n1, self.attn = nn.LayerNorm(width), RotaryAttention(width, heads)
        self.n2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, valid):
        x = (x + self.attn(self.n1(x), valid)) * valid.unsqueeze(-1)
        return (x + self.ff(self.n2(x))) * valid.unsqueeze(-1)


def _matched_hidden(width: int, kind: str) -> int:
    """Choose a recurrent width minimizing block parameter-count error vs RoPE block."""
    target = 12 * width * width + 10 * width
    def count(h):
        if kind == "gru":
            return 5 * width * h + 4 * h * h + 9 * h + width
        return 4 * width * h + 3 * h * h + 6 * h + 3 * width
    return min(range(max(1, width // 2), 3 * width + 1), key=lambda h: abs(count(h) - target))


class GRUBlock(nn.Module):
    def __init__(self, width, hidden=None):
        super().__init__()
        hidden = hidden or max(width, round(width * 1.22))
        self.cell = nn.GRUCell(width, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.gate = nn.Linear(width + hidden, hidden)
        self.project = nn.Linear(hidden, width)

    def forward(self, x, valid):
        h = x.new_zeros((x.shape[0], self.cell.hidden_size))
        ys = []
        for i in range(x.shape[1]):
            proposal = self.cell(x[:, i], h)
            h = torch.where(valid[:, i, None], proposal, h)
            g = torch.sigmoid(self.gate(torch.cat((x[:, i], h), -1)))
            ys.append((x[:, i] + self.project(g * self.norm(h))) * valid[:, i, None])
        return torch.stack(ys, 1)


class ARCTBlock(nn.Module):
    """Causal gated associative operator recurrence with an exact simplex mixture."""
    def __init__(self, width, state_size, gated=True, causal=True, full=False):
        super().__init__()
        self.width, self.state_size, self.gated, self.causal = width, state_size, gated, causal
        self.ops = nn.Parameter(torch.empty(state_size, width, width))
        nn.init.orthogonal_(self.ops.reshape(state_size * width, width))
        self.router = nn.Linear(width, state_size)
        self.gate = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)
        self.full = full

    def forward(self, x, valid):
        if not self.causal:
            raise ValueError("ARCT requires causal=True; noncausal routing is unsupported")
        h = x.new_zeros((x.shape[0], x.shape[-1]))
        ys = []
        for i in range(x.shape[1]):
            weights = self.router(x[:, i]).softmax(-1)
            op = torch.einsum("bs,sij->bij", weights, self.ops)
            candidate = torch.bmm(op, h.unsqueeze(-1)).squeeze(-1) + x[:, i]
            if self.gated:
                g = torch.sigmoid(self.gate(torch.cat((x[:, i], h), -1)))
                candidate = g * candidate + (1 - g) * h
            h = self.norm(candidate)
            h = torch.where(valid[:, i, None], h, h)
            ys.append(h * valid[:, i, None])
        return torch.stack(ys, 1)


class ScratchpadBlock(nn.Module):
    """Explicit token-space recurrent scratchpad, no latent-answer supervision."""
    def __init__(self, width, hidden=None):
        super().__init__()
        hidden = hidden or max(width, round(width * 1.33))
        self.cell = nn.GRUCell(width, hidden)
        self.proj = nn.Linear(hidden, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, valid):
        h = x.new_zeros((x.shape[0], self.cell.hidden_size))
        out = []
        for i in range(x.shape[1]):
            h = self.cell(x[:, i], h)
            z = (x[:, i] + self.proj(h)) * valid[:, i, None]
            out.append(self.norm(z) * valid[:, i, None])
        return torch.stack(out, 1)


class HexcoreModel(nn.Module):
    def __init__(self, arm: str, scale: str):
        super().__init__()
        width, layers, heads, state = SCALES[scale]
        self.arm, self.scale = arm, scale
        self.token_embed = nn.Embedding(VOCAB_SIZE, width, padding_idx=0)
        if arm in {"rope", "transformer", "baseline"}:
            self.blocks = nn.ModuleList(TransformerBlock(width, heads) for _ in range(layers))
        elif arm in {"gru", "gated_gru"}:
            self.blocks = nn.ModuleList(GRUBlock(width, _matched_hidden(width, "gru")) for _ in range(layers))
        elif arm in {"scratchpad", "cot"}:
            self.blocks = nn.ModuleList(ScratchpadBlock(width, _matched_hidden(width, "scratchpad")) for _ in range(layers))
        elif arm in {"arct", "gated_arct", "qios", "qios_full", "full", "residual", "residual_hexcore"}:
            self.blocks = nn.ModuleList(TransformerBlock(width, heads) for _ in range(layers))
            self.arct = ARCTStateBlock(width, num_heads=4, head_dim=max(2, state // 4), num_ops=8,
                                       mass_preserving=True, allow_skip_slot=False)
            self.cognitive_router = AdaptiveCognitiveRouter(width)
            self.retention = MemorylessDSRLayer(width, width, VOCAB_SIZE)
            self.disable_state_transport = False
            self.disable_attention = False
            self.disable_hexcore = False
            self.invert_router = False
        else:
            raise ValueError(f"unsupported arm {arm!r}; supported: rope, gru, scratchpad, arct, gated_arct, qios, qios_full, residual")
        self.final_norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, VOCAB_SIZE, bias=False)
        self.answer_head = nn.Identity() if hasattr(self, "retention") else nn.Linear(width, VOCAB_SIZE)
        self.lm_head.weight = self.token_embed.weight
        self.register_buffer("answer_temperature", torch.ones(()), persistent=False)

    def _encode(self, tokens: torch.Tensor):
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [B,T]")
        if tokens.dtype not in (torch.int32, torch.int64):
            raise TypeError("tokens must be integer token IDs")
        if tokens.numel() and (tokens.min() < 0 or tokens.max() >= VOCAB_SIZE):
            raise ValueError(f"token IDs must be in [0,{VOCAB_SIZE - 1}]")
        valid = tokens.ne(0)
        x = self.token_embed(tokens) * valid.unsqueeze(-1)
        token_embed = x
        for block in self.blocks:
            x = block(x, valid)
        h = self.final_norm(x) * valid.unsqueeze(-1)
        lm_logits = self.lm_head(h)
        # Last observed token; all-padding rows get the learned null embedding.
        lengths = valid.sum(1).clamp_min(1) - 1
        pooled = h[torch.arange(tokens.shape[0], device=tokens.device), lengths]
        if hasattr(self, "arct"):
            state_stream = self.arct(h, token_embed=token_embed,
                                     disable_state_transport=self.disable_state_transport)
            if self.arm == "arct":
                routed = torch.zeros_like(h) if self.disable_hexcore else state_stream
            elif self.arm in {"residual", "residual_hexcore"}:
                routed = h + (torch.zeros_like(state_stream) if self.disable_hexcore else state_stream)
            else:
                # Routing sees only public token-derived contextual features.
                routed, _alpha = self.cognitive_router(
                    h, h, state_stream,
                    disable_attention=self.disable_attention,
                    disable_hexcore=self.disable_hexcore,
                    invert_router=self.invert_router,
                )
            pooled = routed[torch.arange(tokens.shape[0], device=tokens.device), lengths]
        empty = ~valid.any(1)
        pooled = torch.where(empty[:, None], self.final_norm(self.token_embed.weight[0])[None], pooled)
        answer_logits = self.retention(pooled) if hasattr(self, "retention") else self.answer_head(pooled)
        return lm_logits, answer_logits / self.answer_temperature

    def forward(self, tokens: torch.Tensor):
        lm_logits, answer_logits = self._encode(tokens)
        if self.arm not in {"scratchpad", "cot"}:
            return lm_logits, answer_logits
        # Training and evaluation both consume two discrete, model-generated public
        # tokens for the answer head. LM logits remain aligned to the supplied input.
        with torch.no_grad():
            seq = tokens
            for _ in range(2):
                generated_lm, _ = self._encode(seq)
                next_token = generated_lm[:, -1].argmax(-1, keepdim=True).clamp_min(1)
                seq = torch.cat((seq, next_token), dim=1)
        _, generated_answer = self._encode(seq)
        return lm_logits, generated_answer

    @torch.no_grad()
    def acquire_public_grounding(self, tokens: torch.Tensor, candidates: list[torch.Tensor]):
        """Select a public grounding candidate by answer-distribution entropy; no labels."""
        if self.arm != "qios_full":
            raise RuntimeError("public grounding acquisition is available only on the full arm")
        if not candidates:
            raise ValueError("at least one public candidate is required")
        scores = []
        for candidate in candidates:
            if candidate.ndim != 2 or candidate.shape[0] != tokens.shape[0]:
                raise ValueError("each candidate must be a [B,T] public token tensor")
            candidate = candidate.to(tokens.device)
            rows = [torch.cat((tokens[i][tokens[i].ne(0)], candidate[i][candidate[i].ne(0)]))
                    for i in range(tokens.shape[0])]
            combined = tokens.new_zeros((len(rows), max(1, max(map(len, rows)))))
            for i, row in enumerate(rows): combined[i, :len(row)] = row
            _, logits = self(combined)
            probs = logits.softmax(-1)
            scores.append(-(probs * probs.clamp_min(1e-12).log()).sum(-1).mean())
        values = torch.stack(scores)
        return int(values.argmax().item()), values

    @torch.no_grad()
    def generate_scratchpad(self, tokens: torch.Tensor, steps: int = 4) -> torch.Tensor:
        """Emit greedy public token IDs and feed them back as explicit scratchpad."""
        if self.arm not in {"scratchpad", "cot"}:
            raise RuntimeError("discrete scratchpad generation is available only for the scratchpad arm")
        if steps < 0: raise ValueError("steps must be nonnegative")
        seq = tokens
        for _ in range(steps):
            logits, _ = self._encode(seq)
            next_token = logits[:, -1].argmax(-1, keepdim=True)
            # Token zero is reserved for right padding; generated positions are always public IDs.
            next_token = next_token.clamp_min(1)
            seq = torch.cat((seq, next_token), dim=1)
        return seq


def build_model(arm: str, scale: str = "tiny") -> nn.Module:
    if scale not in SCALES:
        raise ValueError(f"unsupported scale {scale!r}; choose one of {tuple(SCALES)}")
    arm = arm.lower()
    if arm == "full": arm = "qios_full"
    return HexcoreModel(arm, scale)


class _MuonAdamW(torch.optim.Optimizer):
    """Muon for matrix parameters, AdamW for vectors/scalars; certified norm cap."""
    def __init__(self, params, lr=1e-3, weight_decay=0.0, momentum=0.9, ns_steps=5, max_spectral_norm=1.0, activity_gated_wd=False):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps, max_spectral_norm=max_spectral_norm, activity_gated_wd=activity_gated_wd))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                g = p.grad
                state = self.state[p]
                if p.ndim < 2:
                    state.setdefault("step", 0); state["step"] += 1
                    m = state.setdefault("exp_avg", torch.zeros_like(p)); v = state.setdefault("exp_avg_sq", torch.zeros_like(p))
                    m.mul_(0.9).add_(g, alpha=0.1); v.mul_(0.999).addcmul_(g, g, value=0.001)
                    p.addcdiv_(m / (1 - .9 ** state["step"]), (v / (1 - .999 ** state["step"])).sqrt().add_(1e-8), value=-group["lr"])
                    if group["weight_decay"] and (not group["activity_gated_wd"] or g.norm() > 1e-8): p.mul_(1 - group["lr"] * group["weight_decay"])
                    continue
                mom = state.setdefault("momentum_buffer", torch.zeros_like(g)); mom.mul_(group["momentum"]).add_(g)
                u = mom.reshape(mom.shape[0], -1) if mom.ndim > 2 else mom
                trans = u.shape[0] > u.shape[1]
                if trans: u = u.T
                u = u / (u.norm() + 1e-7)
                for _ in range(group["ns_steps"]):
                    a = u @ u.T
                    u = 3.4445 * u + (-4.7750 * a + 2.0315 * (a @ a)) @ u
                if trans: u = u.T
                u = u.reshape_as(p)
                # Deterministic Frobenius upper bound; rescale before applying update.
                cap = group["max_spectral_norm"]
                fro = torch.linalg.vector_norm(p)
                if cap > 0 and fro > cap: p.mul_(cap / fro)
                p.add_(u, alpha=-group["lr"])
                if group["weight_decay"] and (not group["activity_gated_wd"] or g.norm() > 1e-8): p.mul_(1 - group["lr"] * group["weight_decay"])
        return loss


def build_optimizer(model: nn.Module, kind: str, lr: float = 1e-3, weight_decay: float = 0.01):
    kind = kind.lower()
    if kind == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if kind in {"muon", "certified"}:
        matrix, side = [], []
        for name, p in model.named_parameters():
            (matrix if p.ndim >= 2 and "embedding" not in name and "lm_head" not in name else side).append(p)
        groups = []
        if matrix:
            if kind == "certified":
                discrete = [p for n, p in model.named_parameters() if n.endswith("arct.ops")]
                discrete_ids = {id(p) for p in discrete}
                capped = [p for p in matrix if id(p) not in discrete_ids]
                if capped: groups.append({"params": capped, "use_muon": True, "weight_decay": weight_decay, "max_spectral_norm": 1.5})
                if discrete: groups.append({"params": discrete, "use_muon": True, "weight_decay": weight_decay, "max_spectral_norm": None})
            else:
                groups.append({"params": matrix, "use_muon": True, "weight_decay": weight_decay})
        if side: groups.append({"params": side, "use_muon": False, "weight_decay": weight_decay})
        return HexCoreMuon(groups, lr=lr, weight_decay=weight_decay,
                           max_spectral_norm=None,
                           activity_gated_wd=(kind == "certified"))
    raise ValueError(f"unsupported optimizer {kind!r}; choose adamw, muon, certified")


@torch.no_grad()
def post_step(model: nn.Module):
    """Retract ARCT operator banks to bounded norm after an optimizer update."""
    for module in model.modules():
        if isinstance(module, ARCTStateBlock):
            module.retract_ops_()

