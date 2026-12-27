"""ELENDIL V10 · Briareus V4 Monster Architecture & Parameter-Matched Transformer Rival.

Key architectural upgrades over Briareus V3.2 (VX9.5):
  1. `RoPESpanParser`: Pre-Norm RoPE Transformer + recurrent monotonic cursor with learned
     relative stride bias (no fixed positional table -> extrapolates L4..L48/L64 and leaps
     over inert NOOP_OP=0 padding & distractor comment spans).
  2. `MultiHeadRelationalBlock`: RMSNorm + SwiGLU directed message passing supporting both
     explicit adjacency `adj` AND learned latent slot-attention graph fallback.
  3. `FactorizedBayesianBankV2`: FP32 low-rank + residual trainable hypothesis tables
     (`hyp_u @ hyp_v + hyp_res`, ZERO hardcoded formulas) with `bank_parameters()` helper so
     the optimizer gives it an unscaled high LR (`1.5e-2, wd=0.0`) at S9, S20, and S50.
  4. `SurgicalSubspaceProtectorV2`: Incremental multi-task SVD (`A -> B -> C`) scoped to
     `shared_core` (`shared_update`, `shared_proj`, `shared_write_gate`, `relational`) with
     strength 0.95 projection + differentiable `subspace_anchor_loss`.
  5. Unified `num_values = 16` state space (handles mod 7, mod 11, mod 16 seamlessly) and
     collision-free 5-col `[dst, src, a, b, op_mode]` execution for R3-in-R2 composition.
  6. `MatchedTransformerBaseline`: Parameter-matched Pre-Norm RoPE SwiGLU Transformer sharing
     the exact same forward/loss/eval/Gauntlet contract.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from experiments.v10.recipes import BriareusV4Recipe, V10_RECIPES

SCALE_PARAM_TARGETS = {
    "tiny": 8_000,
    "canary": 8_000,
    "local": 1_000_000,
    "S9": 9_000_000,
    "S20": 20_000_000,
    "S50": 50_000_000,
}
SCALE_WIDTHS = {"tiny": 16, "canary": 16}


def _js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = p.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q.clamp_min(eps)
    q = q / q.sum(dim=-1, keepdim=True)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
    kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm) / math.log(2.0)).clamp(0.0, 1.0)


def _cyclic_fourier(idx: torch.Tensor, modulus: int) -> torch.Tensor:
    m = max(1, int(modulus))
    ang = (2.0 * math.pi * idx.float()) / float(m)
    feats = []
    for k in (1.0, 2.0):
        feats.append(torch.cos(k * ang))
        feats.append(torch.sin(k * ang))
    return torch.stack(feats, dim=-1)


class RMSNorm(nn.Module):
    """Root-Mean-Square Layer Normalization (FP16-safe variance in FP32)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """Modern SwiGLU gated feed-forward block."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int | None = None) -> None:
        super().__init__()
        out_d = out_dim if out_dim is not None else in_dim
        self.gate_up = nn.Linear(in_dim, hidden_dim * 2, bias=False)
        self.down = nn.Linear(hidden_dim, out_d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact rotary position embeddings to [B, H, T, D] tensors (any sequence length T)."""
    _, _, t, d = q.shape
    half = d // 2
    if half == 0:
        return q, k
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(t, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    cos = freqs.cos().to(q.dtype)[None, None, :, :]
    sin = freqs.sin().to(q.dtype)[None, None, :, :]

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :half]
        x2 = x[..., half : 2 * half]
        rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        if 2 * half < d:
            return torch.cat((rotated, x[..., 2 * half :]), dim=-1)
        return rotated

    return _rot(q), _rot(k)


class RoPETransformerBlock(nn.Module):
    """Pre-Norm RoPE Transformer block with SwiGLU FFN and FP16-safe padding mask."""

    def __init__(self, width: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = max(1, min(n_heads, width))
        while width % self.n_heads != 0 and self.n_heads > 1:
            self.n_heads -= 1
        self.head_dim = width // self.n_heads
        self.norm1 = RMSNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.norm2 = RMSNorm(width)
        ff_dim = max(width, (int(width * 8 / 3) + 7) // 8 * 8)
        self.ffn = SwiGLU(width, ff_dim, width)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None, *, causal: bool = False) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope(q, k)

        attn_mask = None
        if key_padding_mask is not None:
            # Boolean mask: True means allowed in PyTorch scaled_dot_product_attention
            safe_pad = key_padding_mask
            all_pad = safe_pad.all(dim=1)
            if all_pad.any():
                safe_pad = safe_pad.clone()
                safe_pad[all_pad, 0] = False
            attn_mask = (~safe_pad)[:, None, None, :]  # [B, 1, 1, T]

        if causal:
            past = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()
            attn_mask = past if attn_mask is None else past & attn_mask
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(b, t, d)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class RoPESpanParser(nn.Module):
    """Extrapolating raw-token / UTF-8 mini-Python parser with Conv1d stem & forward-plateau cursor.

    Combines:
      1. Multi-scale local Conv1d byte stem (k=3, k=5) so multi-byte tokens (`r2=`, `>=3`, `# note:`)
         form crisp representations before RoPE self-attention.
      2. Learned `exec_scorer` suppressing headers, `# note:` comments, and distractor spans.
      3. Asymmetric forward-plateau cursor bias (strong backward penalty, zero penalty inside
         `[mu_prev+0.5, mu_prev+window]`, gentle forward decay) + 6 specialized field pointers.
    """

    def __init__(self, width: int, n_layers: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        self.width = width
        self.byte_emb = nn.Embedding(260, width, padding_idx=0)
        groups = max(1, width // 8)
        while width % groups != 0 and groups > 1:
            groups -= 1
        self.conv3 = nn.Conv1d(width, width, kernel_size=3, padding=1, groups=groups)
        self.conv5 = nn.Conv1d(width, width, kernel_size=5, padding=2, groups=groups)
        self.stem_proj = nn.Linear(width, width, bias=False)
        self.stem_norm = RMSNorm(width)

        self.blocks = nn.ModuleList([RoPETransformerBlock(width, n_heads) for _ in range(n_layers)])
        self.out_norm = RMSNorm(width)

        self.exec_scorer = nn.Linear(width, 1)
        self.cursor_gru = nn.GRUCell(width, width)
        self.cursor_k = nn.Linear(width, width, bias=False)
        self.field_q = nn.Linear(width, 6 * width, bias=False)
        self.use_cursor = True

        # Per-field refinement projections
        self.dst_head = nn.Linear(width, width)
        self.src_head = nn.Linear(width, width)
        self.op_a_head = nn.Linear(width, width)
        self.op_b_head = nn.Linear(width, width)
        self.cond_head = nn.Linear(width, width)
        self.mode_head = nn.Linear(width, 1)

    def encode_sequence(self, raw_tokens: torch.Tensor, *, causal: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tok_clamped = raw_tokens.clamp(0, self.byte_emb.num_embeddings - 1)
        pad_mask = tok_clamped == 0
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False
        valid_f = (~pad_mask).unsqueeze(-1)
        emb = self.byte_emb(tok_clamped) * valid_f.to(self.byte_emb.weight.dtype)

        # Multi-scale local Conv1d byte stem (masked before & after so padding never leaks)
        et = emb.transpose(1, 2)  # [B, D, T]
        if causal:
            def left(conv):
                padded = F.pad(et, (conv.kernel_size[0] - 1, 0))
                return F.conv1d(padded, conv.weight, conv.bias, groups=conv.groups)
            c_out = (left(self.conv3) + left(self.conv5)).transpose(1, 2)
        else:
            c_out = (self.conv3(et) + self.conv5(et)).transpose(1, 2)
        h = self.stem_norm(emb + self.stem_proj(F.silu(c_out))) * valid_f.to(emb.dtype)

        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask, causal=causal)
        h = self.out_norm(h)
        k = self.cursor_k(h)
        return h, k, pad_mask

    def step_cursor(
        self,
        enc_seq: torch.Tensor,
        enc_k: torch.Tensor,
        pad_mask: torch.Tensor,
        cursor_h: torch.Tensor,
        mu_prev: torch.Tensor,
        *,
        step_index: int = 0,
        base_stride: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, t, d = enc_seq.shape
        device = enc_seq.device
        pos = torch.arange(t, device=device, dtype=torch.float32).unsqueeze(0)  # [1, T]

        if base_stride is None:
            valid_len = (~pad_mask).float().sum(dim=-1).clamp_min(1.0)
            b_stride = (valid_len / float(max(1, step_index + 1))).clamp(4.0, 36.0)
        else:
            b_stride = base_stride.float().clamp(4.0, 36.0)

        q_fields = self.field_q(cursor_h).reshape(b, 6, d)  # [B, 6, D]
        content_logits = torch.einsum("btd,bfd->bft", enc_k.float(), q_fields.float()) / math.sqrt(max(1, d))
        exec_bias = self.exec_scorer(enc_seq).squeeze(-1).float()  # [B, T]
        logits = content_logits + exec_bias.unsqueeze(1)

        if self.use_cursor:
            # Asymmetric forward-plateau bias: ZERO penalty inside [mu_prev+0.5, mu_prev+window]
            window = (1.6 * b_stride).clamp(8.0, 48.0).unsqueeze(-1)
            mu_u = mu_prev.unsqueeze(-1)
            back_pen = 1.2 * F.relu(mu_u + 0.5 - pos)
            fwd_pen = 0.25 * F.relu(pos - (mu_u + window))
            logits = logits - back_pen.unsqueeze(1) - fwd_pen.unsqueeze(1)

        # FP16-safe mask value (-1e4 never overflows float16)
        logits = logits.masked_fill(pad_mask.unsqueeze(1), -1e4)
        attn_w = F.softmax(logits, dim=-1)  # [B, 6, T]
        mu_t = (attn_w[:, 0] * pos).sum(dim=-1)  # [B]

        fields = torch.einsum("bft,btd->bfd", attn_w.to(enc_seq.dtype), enc_seq)  # [B, 6, D]
        span_ctx = fields[:, 0]
        next_h = self.cursor_gru(span_ctx, cursor_h)
        return {
            "span_ctx": span_ctx,
            "span_dst_h": self.dst_head(fields[:, 1]),
            "span_src_h": self.src_head(fields[:, 2]),
            "span_op_a_h": self.op_a_head(fields[:, 3]),
            "span_op_b_h": self.op_b_head(fields[:, 4]),
            "span_cond_h": self.cond_head(fields[:, 5]),
            "span_mode_logit": self.mode_head(span_ctx).squeeze(-1),
            "cursor_h": next_h,
            "mu_t": mu_t,
            "attn_w": attn_w[:, 0],
        }


class MultiHeadRelationalBlock(nn.Module):
    """Upgraded R-Ref directed relational message passing with latent slot-attention fallback."""

    def __init__(self, width: int, n_heads: int = 4, mode: str = "post") -> None:
        super().__init__()
        if mode not in ("pre", "post", "none", "permuted", "dense"):
            raise ValueError(f"Unknown relational mode: {mode!r}")
        self.mode = mode
        self.norm = RMSNorm(width)
        self.n_heads = max(1, min(n_heads, width))
        while width % self.n_heads != 0 and self.n_heads > 1:
            self.n_heads -= 1
        self.head_dim = width // self.n_heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.msg_ffn = SwiGLU(width * 2, width, width)
        self.graph_mix = nn.Parameter(torch.tensor(0.0))  # sigmoid(0)=0.5 blend when adj present
        self.gate = nn.Parameter(torch.tensor(0.35))

    def forward(self, slots: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        if self.mode == "none":
            return slots
        b, s, d = slots.shape
        sn = self.norm(slots)
        if self.mode == "dense":
            return slots + self.gate * self.msg_ffn(torch.cat((sn, sn), dim=-1))

        # Latent multi-head slot attention graph (always available, even on raw tokens/Python)
        q = self.q_proj(sn).reshape(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(sn).reshape(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        attn_lat = (torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(max(1, self.head_dim))).softmax(dim=-1)
        adj_lat = attn_lat.mean(dim=1)  # [B, S, S]

        if adj is not None:
            adj_w = adj.to(dtype=slots.dtype, device=slots.device)
            if self.mode == "permuted" and s > 1:
                perm = torch.roll(torch.arange(s, device=slots.device), shifts=1)
                adj_w = adj_w[:, perm][:, :, perm]
            denom = adj_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
            adj_dir = adj_w / denom
            alpha = torch.sigmoid(self.graph_mix)
            eff_adj = alpha * adj_dir + (1.0 - alpha) * adj_lat
        else:
            eff_adj = adj_lat

        agg = torch.bmm(eff_adj, sn)
        delta = self.msg_ffn(torch.cat((sn, agg), dim=-1))
        return slots + self.gate * delta


class FactorizedContractiveBank(nn.Module):
    """Row-stochastic transition operator bank over unified num_values=16 space."""

    def __init__(self, width: int, num_values: int = 16, contractive: bool = False) -> None:
        super().__init__()
        self.num_values = num_values
        self.contractive = contractive
        hidden = max(32, min(width, 256))
        self.proj = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, num_values * num_values),
        )
        if contractive:
            self.mix = nn.Parameter(torch.tensor(2.0))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.proj(h).reshape(*h.shape[:-1], self.num_values, self.num_values)
        mat = logits.float().softmax(dim=-1)
        if self.contractive:
            eye = torch.eye(self.num_values, device=mat.device, dtype=torch.float32)
            alpha = torch.sigmoid(self.mix).float()
            mat = alpha * mat + (1.0 - alpha) * eye
        return mat


class FactorizedBayesianBankV2(nn.Module):
    """4-layer Pre-Norm Neural Operator Synthesizer (`[demos, q_0..q_{M-1}] -> [B, M, M]`).

    Replaces entropy-collapsing random matrix mixtures with direct joint self-attention over
    public demo tokens `(x_k, y_k)` and all `M=16` canonical input rows `0..M-1` (length `19`!).
    Uses multi-period cyclic Fourier harmonics `(7, 11, 16)` with ZERO hardcoded quadratic or
    modulus formulas, returning a calibrated FP32 transition matrix `[B, M, M]` and mean entropy.
    """

    def __init__(
        self,
        width: int,
        num_values: int = 16,
        num_hypotheses: int = 576,
        rank: int = 4,
        contractive: bool = True,
    ) -> None:
        super().__init__()
        self.num_values = num_values
        self.d_op = width if width < 32 else min(width, 128)
        d = self.d_op
        nhead = max(1, min(4, d // 4))
        while d % nhead != 0 and nhead > 1:
            nhead -= 1

        self.sym_x_emb = nn.Embedding(num_values, d)
        self.sym_y_emb = nn.Embedding(num_values, d)
        self.role_emb = nn.Embedding(2, d)
        self.demo_fourier = nn.Linear(36, d)  # 3 periods * 3 args (x, x^2, y) * 4 harmonics
        self.query_fourier = nn.Linear(24, d)  # 3 periods * 2 args (x, x^2) * 4 harmonics
        self.demo_dup_proj = nn.Linear(2, d)
        self.ctx_proj = nn.Linear(width, d)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=nhead,
            dim_feedforward=d * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.synth = nn.TransformerEncoder(enc_layer, num_layers=4, enable_nested_tensor=False)
        self.out_head = nn.Sequential(RMSNorm(d), nn.Linear(d, num_values))

    def bank_parameters(self) -> list[nn.Parameter]:
        return list(self.parameters())

    def forward(self, demo_h: torch.Tensor, demos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = demos.shape[0]
        m = self.num_values
        device = demos.device

        xs = demos[..., 0].clamp(0, m - 1).long()
        ys = demos[..., 1].clamp(0, m - 1).long()
        same_x = (xs.unsqueeze(2) == xs.unsqueeze(1)).float()
        n_distinct = (1.0 / same_x.sum(dim=-1).clamp_min(1.0)).sum(dim=-1, keepdim=True)
        dup_feat = torch.stack(
            (n_distinct.expand_as(xs).float() / 3.0, (n_distinct.expand_as(xs) < 2.5).float()),
            dim=-1,
        )

        df_parts = []
        for per in (7, 11, 16):
            df_parts.extend([
                _cyclic_fourier(xs, per),
                _cyclic_fourier((xs * xs) % per, per),
                _cyclic_fourier(ys, per),
            ])
        demo_toks = (
            self.sym_x_emb(xs)
            + self.sym_y_emb(ys)
            + self.role_emb.weight[0].view(1, 1, -1)
            + self.demo_fourier(torch.cat(df_parts, dim=-1).to(self.demo_fourier.weight.dtype))
            + self.demo_dup_proj(dup_feat.to(self.demo_dup_proj.weight.dtype))
            + 0.1 * self.ctx_proj(demo_h).unsqueeze(1)
        )

        qx = torch.arange(m, device=device, dtype=torch.long).unsqueeze(0).expand(b, m)
        qf_parts = []
        for per in (7, 11, 16):
            qf_parts.extend([
                _cyclic_fourier(qx, per),
                _cyclic_fourier((qx * qx) % per, per),
            ])
        q_toks = (
            self.sym_x_emb(qx)
            + self.role_emb.weight[1].view(1, 1, -1)
            + self.query_fourier(torch.cat(qf_parts, dim=-1).to(self.query_fourier.weight.dtype))
        )

        full = torch.cat((demo_toks, q_toks), dim=1)  # [B, K + M, d_op]
        out_seq = self.synth(full)
        q_out = out_seq[:, -m:]  # [B, M, d_op]

        with torch.amp.autocast(device_type=device.type, enabled=False):
            op_logits = self.out_head(q_out).float()  # [B, M, M]
            mat = F.softmax(op_logits, dim=-1)
            row_ent = -(mat * mat.clamp_min(1e-8).log()).sum(dim=-1) / math.log(max(2, m))
            post_ent = row_ent.mean(dim=-1).clamp(0.0, 1.0)
            return mat, post_ent


class SurgicalSubspaceProtectorV2:
    """Multi-task incremental SVD null-space projector + subspace-aligned elastic anchor.

    Scoped by default to `shared_core` (`shared_update`, `shared_proj`, `shared_write_gate`,
    `relational`), where VX9.5 Wave 5 causal swaps proved 100% of catastrophic forgetting lives.
    Supports A -> B -> C -> D chains without overwriting earlier task subspaces!
    """

    def __init__(self, mode: str, scope: str = "shared_core", max_rank: int = 48) -> None:
        if mode not in ("none", "dsr_n09", "csb_gsnp", "csb_gsnp_v2"):
            raise ValueError(f"Unknown protector mode: {mode!r}")
        self.mode = mode
        self.scope = scope
        self.max_rank = max_rank
        self._bases: dict[str, torch.Tensor] = {}
        self._anchors: dict[str, torch.Tensor] = {}
        self._step_bases: dict[str, list[torch.Tensor]] = {}
        self._task_count: int = 0
        self.consolidated = False

    def _in_scope(self, name: str) -> bool:
        if self.scope == "all":
            return True
        if self.scope == "shared_core":
            return any(k in name for k in ("shared_update", "shared_proj", "shared_write_gate", "relational"))
        if self.scope == "op_bank":
            return any(k in name for k in ("op_bank", "demo_bank", "local_ops"))
        if self.scope == "router":
            return any(k in name for k in ("router_", "rope_parser"))
        return False

    @torch.no_grad()
    def accumulate_grad(self, model: nn.Module, *, max_batches: int = 16, per_batch_rank: int = 8) -> int:
        if self.mode == "none":
            return 0
        captured = 0
        for name, param in model.named_parameters():
            if param.grad is None or not self._in_scope(name):
                continue
            g = param.grad
            if g.ndim < 2 or min(g.shape) < 2:
                continue
            g_f = g.detach().float().reshape(g.shape[0], -1)
            k = min(per_batch_rank, g_f.shape[0], g_f.shape[1])
            try:
                _, _, vh = torch.linalg.svd(g_f, full_matrices=False)
                row = vh[:k].detach().contiguous()
                buf = self._step_bases.setdefault(name, [])
                buf.append(row)
                if len(buf) > max_batches:
                    del buf[0]
                captured += 1
            except RuntimeError:
                continue
        return captured

    @torch.no_grad()
    def consolidate(self, model: nn.Module, grad_snapshot: dict[str, torch.Tensor]) -> int:
        """Incrementally merge newly accumulated task directions into persistent subspace basis."""
        if self.mode == "none":
            return 0
        count = 0
        for name, param in model.named_parameters():
            if not self._in_scope(name):
                continue
            # Save current boundary anchor for subspace-aligned elastic anchoring
            self._anchors[name] = param.detach().clone()

            g = grad_snapshot.get(name)
            prev_rows = self._step_bases.get(name) or []
            if (g is None or g.ndim < 2 or min(g.shape) < 2) and not prev_rows and name not in self._bases:
                continue
            blocks: list[torch.Tensor] = []
            # Keep existing protected task basis (critical for A -> B -> C multi-task chains!)
            if name in self._bases:
                blocks.append(self._bases[name].T.to(device=param.device, dtype=torch.float32))
            for r in prev_rows:
                blocks.append(r.to(device=param.device, dtype=torch.float32))
            if g is not None and g.ndim >= 2 and min(g.shape) >= 2:
                g_f = g.detach().float().reshape(g.shape[0], -1)
                k_snap = min(self.max_rank, g_f.shape[0], g_f.shape[1])
                try:
                    _, _, vh_snap = torch.linalg.svd(g_f, full_matrices=False)
                    blocks.append(vh_snap[:k_snap].contiguous())
                except RuntimeError:
                    pass
            if not blocks:
                continue
            stacked = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=0)
            col_dim = stacked.shape[1]
            # Scale rank up gently across task chain while staying well below full dimension
            r_cap = min(self.max_rank, max(2, col_dim // 4))
            if self.mode == "dsr_n09":
                r_cap = max(1, r_cap // 2)
            r = min(r_cap, stacked.shape[0], stacked.shape[1])
            try:
                _, _, vh = torch.linalg.svd(stacked, full_matrices=False)
                self._bases[name] = vh[:r].T.contiguous().to(param.device)
                count += 1
            except RuntimeError:
                continue
        self._step_bases.clear()
        self._task_count += 1
        self.consolidated = count > 0
        return count

    @torch.no_grad()
    def project_gradients(self, model: nn.Module) -> int:
        if not self.consolidated or self.mode == "none":
            return 0
        strength = 0.95 if self.mode == "csb_gsnp_v2" else (0.85 if self.mode == "csb_gsnp" else 0.50)
        projected = 0
        for name, param in model.named_parameters():
            if param.grad is None or not self._in_scope(name):
                continue
            basis = self._bases.get(name)
            if basis is None:
                continue
            g = param.grad.float().reshape(param.grad.shape[0], -1)
            b = basis.to(device=g.device, dtype=torch.float32)
            proj = (g @ b) @ b.T
            param.grad.copy_((g - strength * proj).reshape_as(param.grad).to(param.grad.dtype))
            projected += 1
        return projected

    def subspace_anchor_loss(self, model: nn.Module) -> torch.Tensor:
        """Differentiable elastic loss strictly inside protected Task-A/B gradient subspaces."""
        dev = next(model.parameters()).device
        if not self.consolidated or self.mode == "none" or not self._bases:
            return torch.zeros((), device=dev, dtype=torch.float32)
        total = torch.zeros((), device=dev, dtype=torch.float32)
        n_terms = 0
        for name, param in model.named_parameters():
            basis = self._bases.get(name)
            anchor = self._anchors.get(name)
            if basis is None or anchor is None:
                continue
            delta = (param.float() - anchor.float().to(param.device)).reshape(param.shape[0], -1)
            b = basis.to(device=param.device, dtype=torch.float32)
            proj = delta @ b
            total = total + (proj * proj).mean()
            n_terms += 1
        return total / max(1, n_terms)


class BriareusV4Model(nn.Module):
    """Unified ELENDIL V10 Briareus V4 monster architecture (`num_values=16`)."""

    def __init__(
        self,
        recipe: BriareusV4Recipe,
        scale: str = "tiny",
        num_values: int = 16,
        *,
        _override_width: int | None = None,
    ) -> None:
        super().__init__()
        self.recipe = recipe
        self.recipe_id = recipe.recipe_id
        self.family = recipe.family
        self.scale = scale
        self.num_values = int(num_values)
        self.modulus = self.num_values  # Unified 16-value domain for zero truncation
        self.width = (
            int(_override_width)
            if _override_width is not None
            else solve_width_for_scale(recipe, scale, self.num_values)
        )
        w = self.width
        m = self.num_values
        extra = recipe.extra or {}

        # Unified evidence & value embeddings
        self.value_emb = nn.Embedding(m, w)
        self.op_emb = nn.Embedding(16, w)
        self.evidence_copy_proj = nn.Linear(w, w, bias=False)
        self.evidence_gate = nn.Parameter(torch.tensor(0.5))

        # Slot encoder (for structured calls without raw_tokens)
        self.slot_encoder = nn.GRU(w, w, batch_first=True)

        # Pillar 3: Extrapolating RoPE Span Parser (for raw tokens & UTF-8 mini-Python)
        self.use_rope_parser = bool(extra.get("use_rope_parser", True))
        self.rope_parser = RoPESpanParser(w, n_layers=2, n_heads=4) if self.use_rope_parser else None

        # Decoupled routing & instruction encoders (supports 3/4/5-col programs!)
        self.router_dst = nn.Linear(w, 8)
        self.router_src = nn.Linear(w, 8)
        self.router_op = nn.Linear(w, 4)
        self.prog_dst_emb = nn.Embedding(8, w)
        self.prog_src_emb = nn.Embedding(8, w)
        self.prog_op_emb = nn.Embedding(max(16, m), w)
        self.prog_const_emb = nn.Embedding(max(16, m), w)
        self.prog_mode_emb = nn.Embedding(4, w)
        self.prog_mlp = SwiGLU(w * 5, w, w)
        self.prog_norm = RMSNorm(w)
        self.route_norm = RMSNorm(w)
        self.step_ctx_norm = RMSNorm(w)
        self.step_pos_emb = nn.Embedding(64, w)

        # Factorized composed local operator bank M_1(a) @ M_2(b) + 4-op base table
        self.local_ops = nn.Parameter(torch.randn(4, m, m) * 0.05)
        self.step_op_bank = FactorizedContractiveBank(w, m, contractive=False)
        self.step_op_bank_2 = FactorizedContractiveBank(w, m, contractive=False)
        self.step_op_mix = nn.Linear(w, 1)

        # State-aware conditional branch gate for `if r_k >= thresh:` execution in mini-Python
        self.router_cond_src = nn.Linear(w, 8)
        self.cond_gate_head = nn.Sequential(
            nn.Linear(w * 2 + m, max(16, w // 2)),
            nn.SiLU(),
            nn.Linear(max(16, w // 2), 1),
        )
        nn.init.constant_(self.cond_gate_head[-1].bias, 2.0)  # Default ~0.88 write probability

        # Upgraded shared neural register update (RMSNorm + SwiGLU + gated overwrite)
        self.shared_norm = RMSNorm(w * 3)
        self.shared_update = SwiGLU(w * 3, w, w)
        self.shared_write_gate = nn.Linear(w * 3, 1)
        nn.init.constant_(self.shared_write_gate.bias, 1.0)
        self.shared_proj = nn.Linear(w, m)

        # Upgraded Pillar 2/3 Relational Block
        rel_mode = str(extra.get("rel_mode", "post"))
        self.relational = MultiHeadRelationalBlock(w, n_heads=4, mode=rel_mode)
        self.rel_mode = rel_mode

        # Pillar 2: Unfrozen FP32 FactorizedBayesianBankV2
        self.use_demo_bank = bool(extra.get("use_demo_bank", False))
        if self.use_demo_bank:
            n_hyp = 64 if w < 32 else (256 if w <= 128 else 512)
            # Multi-period cyclic Fourier harmonics over periods (7, 11, 16): 3 * 4 = 12 per arg
            self.demo_sym_emb = nn.Embedding(m, w)
            self.demo_encoder = SwiGLU(w * 4, w, w)
            self.demo_fourier_proj = nn.Linear(48, w)
            self.query_fourier_proj = nn.Linear(24, w)
            self.demo_dup_proj = nn.Linear(2, w)
            self.query_tok_emb = nn.Parameter(torch.zeros(1, 1, w))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=w,
                nhead=max(1, min(4, w // 4)),
                dim_feedforward=w * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.demo_attn = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
            self.demo_ptr_attn = nn.MultiheadAttention(w, num_heads=max(1, min(4, w // 4)), batch_first=True)
            self.demo_ptr_proj = nn.Linear(w * 2, w)
            self.demo_to_slot = nn.Linear(w, w)
            self.demo_bank = FactorizedBayesianBankV2(w, num_values=m, num_hypotheses=n_hyp, rank=4, contractive=True)
            self.demo_abstain = nn.Linear(w * 2, 1)
            self.post_ent_abstain = nn.Linear(1, 1)
            self.r3_local_gate = nn.Parameter(torch.tensor(2.0))
        else:
            self.demo_sym_emb = None
            self.demo_encoder = None
            self.demo_fourier_proj = None
            self.query_fourier_proj = None
            self.demo_dup_proj = None
            self.query_tok_emb = None
            self.demo_attn = None
            self.demo_ptr_attn = None
            self.demo_ptr_proj = None
            self.demo_to_slot = None
            self.demo_bank = None
            self.demo_abstain = None
            self.post_ent_abstain = None
            self.r3_local_gate = None

        # Output fusion & decision heads
        self.local_shared_gate = nn.Parameter(torch.tensor(0.0))  # sigmoid(0)=0.5 balanced fusion
        self.abstain_head = nn.Linear(w, 1)
        self.decision_head = nn.Linear(w, 4)

        # Pillar 1: Surgical Continual Memory V2
        self.protector = SurgicalSubspaceProtectorV2(
            recipe.memory_policy,
            scope=recipe.memory_scope,
            max_rank=48,
        )

        # Reversible causal ablation flags
        self._ablate_relational = False
        self._ablate_evidence = False
        self._ablate_shared = False
        self._ablate_local = False
        self._ablate_parser_cursor = False
        self.last_call_counts: dict[str, int] = {}

    def bank_parameters(self) -> list[nn.Parameter]:
        """Return unscaled high-LR parameters belonging to FactorizedBayesianBankV2."""
        if self.demo_bank is None:
            return []
        return self.demo_bank.bank_parameters()

    @contextmanager
    def ablate_mechanism(self, mode: str):
        mapping = {
            "disable_relational": "_ablate_relational",
            "disable_evidence": "_ablate_evidence",
            "disable_shared": "_ablate_shared",
            "disable_local": "_ablate_local",
            "disable_parser_cursor": "_ablate_parser_cursor",
        }
        if mode not in mapping:
            raise ValueError(f"Unknown ablation mode: {mode!r}")
        attr = mapping[mode]
        prev = getattr(self, attr)
        setattr(self, attr, True)
        try:
            yield
        finally:
            setattr(self, attr, prev)

    def _apply_demo_ablation(self, demos: torch.Tensor) -> torch.Tensor:
        ablation = (self.recipe.extra or {}).get("demo_ablation", "clean")
        if ablation == "shuffled" and self.training:
            return demos.roll(1, dims=0)
        if ablation == "unpaired" and self.training:
            return torch.cat((demos[..., :1], demos[..., 1:].roll(1, dims=1)), dim=-1)
        if ablation == "reversed":
            return torch.flip(demos, dims=(1,))
        return demos

    def _encode_demos(self, demos: torch.Tensor, query_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert (
            self.demo_encoder is not None
            and self.demo_sym_emb is not None
            and self.demo_attn is not None
            and self.demo_fourier_proj is not None
            and self.query_fourier_proj is not None
            and self.demo_dup_proj is not None
            and self.query_tok_emb is not None
            and self.demo_ptr_attn is not None
            and self.demo_ptr_proj is not None
        )
        m = self.num_values
        xs = demos[..., 0].clamp(0, m - 1).long()
        ys = demos[..., 1].clamp(0, m - 1).long()
        qx = query_x[:, :1].clamp(0, m - 1).long()

        # Centering preserves (x_0, y_0) by concatenating (dx, dy, x, y)
        dx = (xs - xs[:, :1]) % 11
        dy = (ys - ys[:, :1]) % 11
        z = torch.cat((self.demo_sym_emb(dx), self.demo_sym_emb(dy), self.demo_sym_emb(xs), self.demo_sym_emb(ys)), dim=-1)

        # Padding-invariant distinct-x count (identifiability signal)
        same_x = (xs.unsqueeze(2) == xs.unsqueeze(1)).float()
        n_distinct = (1.0 / same_x.sum(dim=-1).clamp_min(1.0)).sum(dim=-1, keepdim=True)
        dup_feat = torch.stack((n_distinct.expand_as(xs).float() / 3.0, (n_distinct.expand_as(xs) < 2.5).float()), dim=-1)
        dup_emb = self.demo_dup_proj(dup_feat)

        # Multi-period cyclic Fourier harmonics over periods (7, 11, 16)
        f_parts = []
        qf_parts = []
        for per in (7, 11, 16):
            f_parts.extend([
                _cyclic_fourier(xs, per),
                _cyclic_fourier((xs * xs) % per, per),
                _cyclic_fourier(ys, per),
                _cyclic_fourier((qx - xs) % per, per),
            ])
            qf_parts.extend([
                _cyclic_fourier(qx, per),
                _cyclic_fourier((qx * qx) % per, per),
            ])
        demo_toks = self.demo_encoder(z) + self.demo_fourier_proj(torch.cat(f_parts, dim=-1).to(z.dtype)) + dup_emb
        q_tok = (
            self.demo_sym_emb(qx)
            + self.query_fourier_proj(torch.cat(qf_parts, dim=-1).to(z.dtype))
            + self.query_tok_emb
        )
        full_seq = self.demo_attn(torch.cat((demo_toks, q_tok), dim=1))
        demo_seq = full_seq[:, :-1]
        query_out = full_seq[:, -1]
        demo_h = demo_seq.mean(dim=1)
        attended, _ = self.demo_ptr_attn(query_out.unsqueeze(1), demo_seq, demo_seq, need_weights=False)
        query_out = query_out + self.demo_ptr_proj(torch.cat((query_out, attended.squeeze(1)), dim=-1))
        dup_summary = torch.cat((demo_h, dup_emb.mean(dim=1)), dim=-1)
        return demo_h, query_out, dup_summary

    def _encode_program_steps(self, program: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        m = self.num_values
        dst = program[..., 0].clamp(0, 7).long()
        src = program[..., 1].clamp(0, 7).long()
        op_or_a = program[..., 2].clamp(0, m - 1).long() if program.shape[-1] > 2 else torch.zeros_like(dst)
        b_val = program[..., 3].clamp(0, m - 1).long() if program.shape[-1] > 3 else torch.zeros_like(dst)
        mode_val = program[..., 4].clamp(0, 3).long() if program.shape[-1] > 4 else torch.zeros_like(dst)

        dst_e = self.prog_dst_emb(dst)
        src_e = self.prog_src_emb(src)
        a_e = self.prog_op_emb(op_or_a)
        b_e = self.prog_const_emb(b_val)
        mode_e = self.prog_mode_emb(mode_val)
        inst_seq = self.prog_norm(self.prog_mlp(torch.cat((dst_e, src_e, a_e, b_e, mode_e), dim=-1)))
        op_mode = program[..., 4].long() if program.shape[-1] > 4 else None
        return inst_seq, dst_e, src_e, a_e, b_e, op_mode

    def forward(
        self,
        initial: torch.Tensor,
        *,
        program: torch.Tensor | None = None,
        raw_tokens: torch.Tensor | None = None,
        adj: torch.Tensor | None = None,
        demos: torch.Tensor | None = None,
        steps: int | None = None,
        step_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        counts: dict[str, int] = {"forward": 1}
        b, s = initial.shape
        device = initial.device
        m = self.num_values

        slots = self.value_emb(initial.clamp(0, m - 1).long())
        if not self._ablate_evidence:
            slots = slots + self.evidence_gate * self.evidence_copy_proj(slots)
            counts["evidence_copy"] = 1

        if self.rel_mode in ("pre", "dense", "permuted") and not self._ablate_relational:
            slots = self.relational(slots, adj)
            counts["relational_pre"] = 1

        # Optional Pillar 2 demo induction (never overrides M1@M2 unless pure demo call OR op_mode==1)
        demo_h = None
        demo_query_out = None
        demo_dup_summary = None
        inferred_mat = None
        post_ent = None
        if demos is not None and self.demo_bank is not None:
            demos_view = self._apply_demo_ablation(demos)
            demo_h, demo_query_out, demo_dup_summary = self._encode_demos(demos_view, query_x=initial)
            if self.demo_to_slot is not None and program is None and raw_tokens is None:
                slots = slots + self.demo_to_slot(demo_query_out).unsqueeze(1)
            inferred_mat, post_ent = self.demo_bank(demo_h + demo_query_out, demos_view)
            counts["demo_bank"] = 1

        # Encode structured program OR raw-token / mini-Python sequence
        is_4col_prog = False
        inst_seq = prog_dst_e = prog_src_e = prog_a_e = prog_b_e = prog_op_mode = None
        if program is not None:
            inst_seq, prog_dst_e, prog_src_e, prog_a_e, prog_b_e, prog_op_mode = self._encode_program_steps(program)
            is_4col_prog = program.shape[-1] >= 4
            counts["program_encoder"] = 1

        n_steps = (
            steps
            if steps is not None
            else (
                program.shape[1]
                if program is not None
                else (1 if (demos is not None and raw_tokens is None) else 2)
            )
        )
        n_steps = max(1, min(n_steps, 64))

        enc_seq = enc_k = pad_mask = None
        cursor_h = mu_prev = base_stride = None
        cursor_centers: list[torch.Tensor] = []
        if raw_tokens is not None and self.rope_parser is not None:
            self.rope_parser.use_cursor = not self._ablate_parser_cursor
            enc_seq, enc_k, pad_mask = self.rope_parser.encode_sequence(raw_tokens)
            ctx = enc_seq.mean(dim=1)
            cursor_h = ctx.clone()
            valid_len = (~pad_mask).float().sum(dim=-1).clamp_min(1.0)
            base_stride = (valid_len / float(max(1, n_steps))).clamp(4.0, 36.0)
            mu_prev = torch.full((b,), -1.0, device=device, dtype=torch.float32)
            counts["rope_parser"] = 1
        else:
            _, enc_h = self.slot_encoder(slots)
            ctx = enc_h[-1]
            counts["slot_encoder"] = 1

        state_dist = F.one_hot(initial.clamp(0, m - 1).long(), m).float()
        local_logits = torch.zeros_like(state_dist)
        shared_logits = torch.zeros_like(state_dist)
        pure_demo_call = (demos is not None) and (program is None) and (raw_tokens is None) and (inferred_mat is not None)

        for t in range(n_steps):
            t_pos = self.step_pos_emb.weight[min(t, self.step_pos_emb.num_embeddings - 1)]
            base_ctx = ctx if t == 0 else (ctx + slots.mean(dim=1))
            span_out = None

            if inst_seq is not None and t < inst_seq.shape[1]:
                base_ctx = inst_seq[:, t] + 0.25 * base_ctx
            if raw_tokens is not None and self.rope_parser is not None and enc_seq is not None and enc_k is not None and pad_mask is not None and cursor_h is not None and mu_prev is not None:
                span_out = self.rope_parser.step_cursor(
                    enc_seq, enc_k, pad_mask, cursor_h, mu_prev, step_index=t, base_stride=base_stride
                )
                cursor_h = span_out["cursor_h"]
                mu_prev = span_out["mu_t"]
                cursor_centers.append(mu_prev)
                base_ctx = span_out["span_ctx"] + 0.20 * base_ctx + 0.05 * t_pos
                counts["rope_cursor_step"] = counts.get("rope_cursor_step", 0) + 1

            step_ctx = self.step_ctx_norm(base_ctx)

            # Decoupled routing context
            if prog_dst_e is not None and prog_src_e is not None and t < prog_dst_e.shape[1]:
                route_ctx = self.route_norm(prog_dst_e[:, t] + prog_src_e[:, t] + 0.15 * base_ctx)
            elif span_out is not None:
                route_ctx = self.route_norm(span_out["span_dst_h"] + span_out["span_src_h"] + 0.15 * base_ctx)
            else:
                route_ctx = step_ctx

            dst_w = self.router_dst(route_ctx)[:, :s].float().softmax(dim=-1)
            src_w = self.router_src(route_ctx)[:, :s].float().softmax(dim=-1)
            op_w = self.router_op(step_ctx).float().softmax(dim=-1)

            # Optional step_mask (masked primitive replay identity no-op)
            if step_mask is not None and t < step_mask.shape[1]:
                m_t = step_mask[:, t : t + 1].float().to(device)
                dst_w = dst_w * m_t

            # State-aware conditional branch gate for raw mini-Python `if r_k >= thresh:`
            if raw_tokens is not None and span_out is not None:
                cond_src_w = self.router_cond_src(span_out["span_cond_h"])[:, :s].float().softmax(dim=-1)
                cond_val = torch.einsum("bs,bsm->bm", cond_src_w, state_dist).to(slots.dtype)
                cond_slot = torch.einsum("bs,bsd->bd", cond_src_w.to(slots.dtype), slots)
                cg_in = torch.cat((span_out["span_cond_h"], cond_slot, cond_val), dim=-1)
                cg = torch.sigmoid(self.cond_gate_head(cg_in)).float()
                dst_w = dst_w * cg

            # Operator transition matrix (collision-free across pure R3, R3-in-R2, 4-col, 3-col, raw!)
            read_dist = torch.einsum("bs,bsm->bm", src_w, state_dist)
            if pure_demo_call and inferred_mat is not None:
                op_mat = inferred_mat
            else:
                if prog_a_e is not None and prog_b_e is not None and t < prog_a_e.shape[1]:
                    cond_mat = torch.bmm(self.step_op_bank(prog_a_e[:, t]), self.step_op_bank_2(prog_b_e[:, t]))
                elif span_out is not None:
                    cond_mat = torch.bmm(
                        self.step_op_bank(span_out["span_op_a_h"]),
                        self.step_op_bank_2(span_out["span_op_b_h"]),
                    )
                else:
                    cond_mat = torch.bmm(self.step_op_bank(step_ctx), self.step_op_bank_2(step_ctx))

                if is_4col_prog or raw_tokens is not None:
                    op_mat = cond_mat
                else:
                    base_mat = torch.einsum("bk,kmn->bmn", op_w, self.local_ops.float().softmax(dim=-1))
                    alpha_op = torch.sigmoid(self.step_op_mix(step_ctx)).float().unsqueeze(-1)
                    op_mat = (1.0 - alpha_op) * base_mat + alpha_op * cond_mat

                # Pillar 2 R3-in-R2 composition: op_mode == 1 swaps in demo-inferred operator f
                if prog_op_mode is not None and inferred_mat is not None and t < prog_op_mode.shape[1]:
                    is_ind = (prog_op_mode[:, t] == 1).float().view(b, 1, 1)
                    op_mat = is_ind * inferred_mat + (1.0 - is_ind) * op_mat
                    counts["r3_in_r2_step"] = counts.get("r3_in_r2_step", 0) + 1

            local_next = torch.einsum("bm,bmn->bn", read_dist, op_mat)
            local_upd = state_dist * (1.0 - dst_w.unsqueeze(-1)) + local_next.unsqueeze(1) * dst_w.unsqueeze(-1)
            local_logits = local_upd.clamp_min(1e-7).log()

            # Shared neural register update (RMSNorm + SwiGLU + gated overwrite)
            dst_w_t = dst_w.to(slots.dtype)
            src_w_t = src_w.to(slots.dtype)
            op_w_t = op_w.to(slots.dtype)
            src_h = torch.einsum("bs,bsd->bd", src_w_t, slots)
            dst_h = torch.einsum("bs,bsd->bd", dst_w_t, slots)
            op_h = op_w_t @ self.op_emb.weight[:4]
            upd_in = self.shared_norm(torch.cat((dst_h, src_h, op_h + step_ctx), dim=-1))
            delta = self.shared_update(upd_in)
            wg = torch.sigmoid(self.shared_write_gate(upd_in)).unsqueeze(1)
            eff_w = dst_w_t.unsqueeze(-1) * wg
            slots = slots * (1.0 - eff_w) + eff_w * delta.unsqueeze(1)

            if self.rel_mode == "post" and not self._ablate_relational:
                slots = self.relational(slots, adj)
                counts["relational_post"] = counts.get("relational_post", 0) + 1

            if not self._ablate_shared:
                shared_logits = self.shared_proj(slots).float()
                counts["shared_step"] = counts.get("shared_step", 0) + 1
            else:
                shared_logits = torch.zeros_like(local_logits)

            # Pure local Markov propagation (no 0.5^t dilution)
            state_dist = local_upd.clamp_min(1e-7)
            state_dist = state_dist / state_dist.sum(dim=-1, keepdim=True)

        shared_logp = F.log_softmax(shared_logits, dim=-1)
        if pure_demo_call and self.r3_local_gate is not None:
            rw_loc = torch.sigmoid(self.r3_local_gate).float()
            final_logits = rw_loc * local_logits + (1.0 - rw_loc) * shared_logp
            mix_local = rw_loc.expand(b)
        elif self._ablate_local:
            final_logits = shared_logp
            mix_local = torch.zeros(b, device=device)
        elif self._ablate_shared:
            final_logits = local_logits
            mix_local = torch.ones(b, device=device)
        else:
            rw_loc = torch.sigmoid(self.local_shared_gate).float()
            final_logits = rw_loc * local_logits + (1.0 - rw_loc) * shared_logp
            mix_local = rw_loc.expand(b)

        mean_shr_h = slots.mean(dim=1)
        abstain_logit = self.abstain_head(mean_shr_h).squeeze(-1).float()
        if pure_demo_call and self.demo_abstain is not None and demo_dup_summary is not None:
            abstain_logit = abstain_logit + self.demo_abstain(demo_dup_summary).squeeze(-1).float()
        if pure_demo_call and self.post_ent_abstain is not None and post_ent is not None:
            abstain_logit = abstain_logit + self.post_ent_abstain(post_ent.unsqueeze(-1)).squeeze(-1).float()

        disagreement = _js_divergence(local_logits.mean(dim=1).softmax(-1), shared_logp.mean(dim=1).softmax(-1))
        self.last_call_counts = counts
        result: dict[str, torch.Tensor] = {
            "final_logits": final_logits,
            "local_logits": local_logits,
            "shared_logits": shared_logp,
            "abstain_logit": abstain_logit,
            "decision_logits": self.decision_head(mean_shr_h).float(),
            "disagreement": disagreement,
            "mix_local": mix_local,
        }
        if inferred_mat is not None:
            result["inferred_mat"] = inferred_mat
        if post_ent is not None:
            result["post_ent"] = post_ent
        if cursor_centers:
            result["cursor_centers"] = torch.stack(cursor_centers, dim=1)  # [B, T]
        return result


class MatchedTransformerBaseline(nn.Module):
    """Fair parameter-matched Pre-Norm RoPE SwiGLU Transformer baseline."""

    def __init__(
        self,
        recipe: BriareusV4Recipe,
        scale: str = "tiny",
        num_values: int = 16,
        *,
        _override_width: int | None = None,
    ) -> None:
        super().__init__()
        self.recipe = recipe
        self.recipe_id = recipe.recipe_id
        self.family = recipe.family
        self.scale = scale
        self.num_values = int(num_values)
        self.modulus = self.num_values
        self.width = (
            int(_override_width)
            if _override_width is not None
            else solve_width_for_scale(recipe, scale, self.num_values)
        )
        w = self.width
        m = self.num_values
        n_layers = int((recipe.extra or {}).get("n_layers", 4))
        n_heads = int((recipe.extra or {}).get("n_heads", 4))

        self.value_emb = nn.Embedding(m, w)
        self.byte_emb = nn.Embedding(260, w, padding_idx=0)
        self.prog_emb = nn.Linear(5, w)
        self.demo_emb = nn.Linear(2, w)
        self.blocks = nn.ModuleList([RoPETransformerBlock(w, n_heads) for _ in range(n_layers)])
        self.out_norm = RMSNorm(w)
        self.head = nn.Linear(w, m)
        self.abstain_head = nn.Linear(w, 1)
        self.decision_head = nn.Linear(w, 4)
        self.protector = SurgicalSubspaceProtectorV2("none")
        self.last_call_counts: dict[str, int] = {}

    def bank_parameters(self) -> list[nn.Parameter]:
        return []

    def forward(
        self,
        initial: torch.Tensor,
        *,
        program: torch.Tensor | None = None,
        raw_tokens: torch.Tensor | None = None,
        adj: torch.Tensor | None = None,
        demos: torch.Tensor | None = None,
        steps: int | None = None,
        step_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, s = initial.shape
        device = initial.device
        slot_toks = self.value_emb(initial.clamp(0, self.num_values - 1).long())
        seq_parts = [slot_toks]
        mask_parts = [torch.zeros(b, s, dtype=torch.bool, device=device)]

        if demos is not None:
            d_toks = self.demo_emb(demos.float() / float(self.num_values))
            seq_parts.append(d_toks)
            mask_parts.append(torch.zeros(b, d_toks.shape[1], dtype=torch.bool, device=device))

        if program is not None:
            pf = program.float()
            if pf.shape[-1] < 5:
                pad_c = torch.zeros(*pf.shape[:-1], 5 - pf.shape[-1], device=device, dtype=pf.dtype)
                pf = torch.cat((pf, pad_c), dim=-1)
            p_toks = self.prog_emb(pf[..., :5] / float(self.num_values))
            seq_parts.append(p_toks)
            mask_parts.append(torch.zeros(b, p_toks.shape[1], dtype=torch.bool, device=device))

        if raw_tokens is not None:
            rt = raw_tokens.clamp(0, self.byte_emb.num_embeddings - 1).long()
            seq_parts.append(self.byte_emb(rt))
            mask_parts.append(rt == 0)

        x = torch.cat(seq_parts, dim=1)
        pad_mask = torch.cat(mask_parts, dim=1)
        for blk in self.blocks:
            x = blk(x, key_padding_mask=pad_mask)
        x = self.out_norm(x)
        slot_out = x[:, :s]
        logits = self.head(slot_out).float()
        pooled = x[:, :s].mean(dim=1)
        self.last_call_counts = {"forward": 1, "transformer_blocks": len(self.blocks)}
        return {
            "final_logits": logits,
            "abstain_logit": self.abstain_head(pooled).squeeze(-1).float(),
            "decision_logits": self.decision_head(pooled).float(),
            "disagreement": torch.zeros(b, device=device),
            "mix_local": torch.zeros(b, device=device),
        }


def _count_params_meta(recipe: BriareusV4Recipe, width: int, num_values: int = 16) -> int:
    cls = MatchedTransformerBaseline if recipe.arch == "transformer_baseline" else BriareusV4Model
    with torch.device("meta"):
        m = cls(recipe, scale="tiny", num_values=num_values, _override_width=width)
        return sum(p.numel() for p in m.parameters())


def solve_width_for_scale(recipe: BriareusV4Recipe, scale: str, num_values: int = 16) -> int:
    """Zero-RAM `meta`-device quadratic solver hitting S9=9M, S20=20M, S50=50M, local=1M."""
    if scale in SCALE_WIDTHS:
        return SCALE_WIDTHS[scale]
    target = SCALE_PARAM_TARGETS.get(scale)
    if target is None:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {tuple(SCALE_PARAM_TARGETS)}")
    w0, w1, w2 = 256, 320, 384
    c0 = _count_params_meta(recipe, w0, num_values)
    c1 = _count_params_meta(recipe, w1, num_values)
    c2 = _count_params_meta(recipe, w2, num_values)
    step = float(w1 - w0)
    a = (c2 - 2 * c1 + c0) / (2.0 * step * step)
    b = (c1 - c0) / step - a * (w0 + w1)
    c = c0 - a * w0 * w0 - b * w0
    if a <= 1e-9:
        w = max(16, int(round((target - c) / max(1.0, b))))
    else:
        disc = max(0.0, b * b + 4.0 * a * (target - c))
        w = int(round((-b + math.sqrt(disc)) / (2.0 * a)))
    return max(16, min(2048, ((w + 4) // 8) * 8))


def build_v10_model(
    recipe_id: str,
    scale: str = "tiny",
    seed: int = 7,
    num_values: int = 16,
    override_width: int | None = None,
) -> nn.Module:
    if recipe_id not in V10_RECIPES:
        raise KeyError(f"Unknown V10 recipe_id: {recipe_id!r}")
    recipe = V10_RECIPES[recipe_id]
    torch.manual_seed(seed)
    cls = MatchedTransformerBaseline if recipe.arch == "transformer_baseline" else BriareusV4Model
    return cls(recipe, scale=scale, num_values=num_values, _override_width=override_width)


def compute_v10_loss(
    model: nn.Module,
    batch: dict[str, Any],
    *,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    dev = device or next(model.parameters()).device
    initial = torch.tensor(batch["initial"], dtype=torch.long, device=dev)
    program = torch.tensor(batch["program"], dtype=torch.long, device=dev) if "program" in batch else None
    raw_tokens = torch.tensor(batch["raw_tokens"], dtype=torch.long, device=dev) if "raw_tokens" in batch else None
    adj = torch.tensor(batch["adj"], dtype=torch.float32, device=dev) if "adj" in batch else None
    demos = torch.tensor(batch["demos"], dtype=torch.long, device=dev) if "demos" in batch else None
    step_mask = torch.tensor(batch["step_mask"], dtype=torch.float32, device=dev) if "step_mask" in batch else None
    target = torch.tensor(batch["final"], dtype=torch.long, device=dev)
    steps_override = int(batch["n_steps"]) if "n_steps" in batch else None

    out = model(
        initial,
        program=program,
        raw_tokens=raw_tokens,
        adj=adj,
        demos=demos,
        steps=steps_override,
        step_mask=step_mask,
    )
    logits = out["final_logits"].float()
    lw = model.recipe.loss_weights

    # Identifiability-aware abstention loss + masked CE
    ab_t = None
    if "abstain_target" in batch:
        ab_t = torch.tensor(batch["abstain_target"], dtype=torch.float32, device=dev)
        pos_w = torch.tensor(3.0, dtype=torch.float32, device=dev)
        ab_loss = F.binary_cross_entropy_with_logits(out["abstain_logit"].float(), ab_t, pos_weight=pos_w)
        w_ab = float(lw.get("abstain", 0.6))
    else:
        ab_loss = logits.new_zeros(())
        w_ab = 0.0

    ce_per = F.cross_entropy(logits.transpose(1, 2), target.clamp(0, model.num_values - 1), reduction="none")
    if ab_t is not None:
        valid = (1.0 - ab_t).clamp_min(0.0).unsqueeze(1)
        if float(valid.sum().item()) > 0.0:
            ce = (ce_per * valid).sum() / valid.expand_as(ce_per).sum().clamp_min(1.0)
        else:
            ce = ce_per.mean()
    else:
        ce = ce_per.mean()

    # Self-supervised public demo-consistency loss
    demo_ce = ce.new_zeros(())
    w_demo = float(lw.get("demo_ce", 0.0))
    ablation = (model.recipe.extra or {}).get("demo_ablation", "clean")
    if demos is not None and "inferred_mat" in out and w_demo > 0.0 and ablation not in ("shuffled", "unpaired"):
        mat_logp = out["inferred_mat"].float().clamp_min(1e-7).log()
        m = mat_logp.shape[-1]
        dx = demos[..., 0].clamp(0, m - 1).long()
        dy = demos[..., 1].clamp(0, m - 1).long()
        gathered = mat_logp.gather(1, dx.unsqueeze(-1).expand(-1, -1, m))
        per_pair = F.nll_loss(gathered.reshape(-1, m), dy.reshape(-1), reduction="none").reshape(dx.shape).mean(dim=-1)
        if ab_t is not None:
            valid = (1.0 - ab_t).clamp_min(0.0)
            demo_ce = (per_pair * valid).sum() / valid.sum().clamp_min(1.0)
        else:
            demo_ce = per_pair.mean()

    # Pillar 1: Differentiable subspace-aligned elastic anchor loss
    anc_loss = ce.new_zeros(())
    w_anc = float(getattr(model.recipe, "anchor_weight", 0.0))
    if w_anc > 0.0 and hasattr(model, "protector") and model.protector.consolidated:
        anc_loss = model.protector.subspace_anchor_loss(model)

    # Pillar 3: Zero-oracle monotonic cursor progress regularizer
    mono_loss = ce.new_zeros(())
    w_mono = float(getattr(model.recipe, "monotonic_weight", 0.0))
    if w_mono > 0.0 and "cursor_centers" in out and out["cursor_centers"].shape[1] >= 2:
        mu = out["cursor_centers"].float()
        mono_loss = F.relu(mu[:, :-1] + 0.5 - mu[:, 1:]).mean()

    total = ce + w_ab * ab_loss + w_demo * demo_ce + w_anc * anc_loss + w_mono * mono_loss
    return total, {
        "ce": float(ce.detach().item()),
        "abstain": float(ab_loss.detach().item()),
        "demo_ce": float(demo_ce.detach().item()),
        "anchor": float(anc_loss.detach().item()),
        "monotonic": float(mono_loss.detach().item()),
        "total": float(total.detach().item()),
        "disagreement_mean": float(out["disagreement"].detach().mean().item()),
        "mix_local_mean": float(out["mix_local"].detach().mean().item()),
    }


__all__ = [
    "BriareusV4Model",
    "FactorizedBayesianBankV2",
    "FactorizedContractiveBank",
    "MatchedTransformerBaseline",
    "MultiHeadRelationalBlock",
    "RMSNorm",
    "RoPESpanParser",
    "RoPETransformerBlock",
    "SCALE_PARAM_TARGETS",
    "SurgicalSubspaceProtectorV2",
    "SwiGLU",
    "build_v10_model",
    "compute_v10_loss",
    "solve_width_for_scale",
]
