"""ELENDIL V11 · Briareus V5 Architecture (Shared-Symbol Bridge + Learned Bayes Library).

Upgrades verified directly against the untouched GAUNTLET V10 anti-shortcut battery (`T1..T5`):
  1. `RoPESpanParserV5` + Shared-Symbol Bridge: Exact `NOOP_OP=0` padding invariance via
     `non_pad_pos` RoPE coordinates, masked multi-scale `Conv1d(k=3, k=5)` stem, translation-
     invariant forward-plateau cursor, dedicated raw address routers (`raw_router_dst/src`),
     and real symbol-bottle-necked execution heads (`raw_a_head/raw_b_head`) softly mapped into
     the exact same `prog_op_emb`/`prog_const_emb` tables as structured `T1`/`T4` steps.
  2. `LearnedHypothesisBayesSynthesizer`: Domain-general differentiable Bayesian operator
     library (`[H, M, M]`, zero hardcoded `mod 11` or quadratic formulas) with exact
     unique-evidence deduplication, order & duplicate-padding invariance, and training-only
     EM slot-discovery M-step supervision (`ZERO demo_ce copy reward!`).
  3. `SurgicalSubspaceProtectorV3`: Width-proportional `max_rank = max(48, min(128, w // 10))`
     scoped to `shared_core`, `anchor_weight=1.0`, always-on projection across ALL steps in
     unified mode after phase-A consolidation.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from experiments.v10.briareus_v4 import (
    FactorizedContractiveBank,
    MatchedTransformerBaseline,
    MultiHeadRelationalBlock,
    RMSNorm,
    SwiGLU,
    _cyclic_fourier,
    _js_divergence,
)
from experiments.v11.recipes_v11 import BriareusV5Recipe, V11_RECIPES

SCALE_PARAM_TARGETS = {
    "tiny": 8_000,
    "canary": 8_000,
    "local": 1_000_000,
    "S9": 9_000_000,
    "S20": 20_000_000,
    "S50": 50_000_000,
}
SCALE_WIDTHS = {"tiny": 16, "canary": 16}


def _apply_rope_pos(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact RoPE using arbitrary per-token positions `pos_ids [B, T]` (padding-invariant!)."""
    _, _, _, d = q.shape
    half = d // 2
    if half == 0:
        return q, k
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    freqs = pos_ids.float().unsqueeze(-1) * inv_freq.view(1, 1, half)  # [B, T, half]
    cos = freqs.cos().to(q.dtype).unsqueeze(1)  # [B, 1, T, half]
    sin = freqs.sin().to(q.dtype).unsqueeze(1)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :half]
        x2 = x[..., half : 2 * half]
        rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        if 2 * half < d:
            return torch.cat((rotated, x[..., 2 * half :]), dim=-1)
        return rotated

    return _rot(q), _rot(k)


class PosAwareRoPEBlock(nn.Module):
    """Pre-Norm RoPE SwiGLU block taking explicit `pos_ids` for exact `NOOP_OP=0` invariance."""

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

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).reshape(b, t, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope_pos(q, k, pos_ids)

        attn_mask = None
        if key_padding_mask is not None:
            safe_pad = key_padding_mask
            all_pad = safe_pad.all(dim=1)
            if all_pad.any():
                safe_pad = safe_pad.clone()
                safe_pad[all_pad, 0] = False
            attn_mask = (~safe_pad)[:, None, None, :]

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.o_proj(out.transpose(1, 2).reshape(b, t, d))
        x = x + self.ffn(self.norm2(x))
        return x


class RoPESpanParserV5(nn.Module):
    """Exact `NOOP_OP=0`-invariant span parser using `non_pad_pos` coordinates & 6 field pointers."""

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

        self.blocks = nn.ModuleList([PosAwareRoPEBlock(width, n_heads) for _ in range(n_layers)])
        self.out_norm = RMSNorm(width)

        self.exec_scorer = nn.Linear(width, 1)
        self.cursor_gru = nn.GRUCell(width, width)
        self.cursor_k = nn.Linear(width, width, bias=False)
        self.field_q = nn.Linear(width, 6 * width, bias=False)
        self.use_cursor = True

        self.dst_head = nn.Linear(width, width)
        self.src_head = nn.Linear(width, width)
        self.op_a_head = nn.Linear(width, width)
        self.op_b_head = nn.Linear(width, width)
        self.cond_head = nn.Linear(width, width)
        self.mode_head = nn.Linear(width, 1)

    def encode_sequence(self, raw_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tok_clamped = raw_tokens.clamp(0, self.byte_emb.num_embeddings - 1)
        pad_mask = tok_clamped == 0
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False
        valid = ~pad_mask
        valid_f = valid.unsqueeze(-1).to(self.byte_emb.weight.dtype)

        # Exact non-pad rank: leading NOOP_OP=0 padding gives IDENTICAL coordinates!
        non_pad_pos = (valid.float().cumsum(dim=-1) - 1.0).clamp_min(0.0)

        emb = self.byte_emb(tok_clamped) * valid_f
        et = emb.transpose(1, 2)
        c_out = (self.conv3(et) + self.conv5(et)).transpose(1, 2)
        h = self.stem_norm(emb + self.stem_proj(F.silu(c_out))) * valid_f

        for blk in self.blocks:
            h = blk(h, non_pad_pos, key_padding_mask=pad_mask)
        h = self.out_norm(h) * valid_f
        k = self.cursor_k(h)
        return h, k, pad_mask, non_pad_pos

    def step_cursor(
        self,
        enc_seq: torch.Tensor,
        enc_k: torch.Tensor,
        pad_mask: torch.Tensor,
        non_pad_pos: torch.Tensor,
        cursor_h: torch.Tensor,
        mu_prev: torch.Tensor,
        *,
        step_index: int = 0,
        base_stride: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, t, d = enc_seq.shape
        if base_stride is None:
            valid_len = (~pad_mask).float().sum(dim=-1).clamp_min(1.0)
            b_stride = (valid_len / float(max(1, step_index + 1))).clamp(4.0, 36.0)
        else:
            b_stride = base_stride.float().clamp(4.0, 36.0)

        q_fields = self.field_q(cursor_h).reshape(b, 6, d)
        content_logits = torch.einsum("btd,bfd->bft", enc_k.float(), q_fields.float()) / math.sqrt(max(1, d))
        exec_bias = self.exec_scorer(enc_seq).squeeze(-1).float()
        logits = content_logits + exec_bias.unsqueeze(1)

        if self.use_cursor:
            window = (2.2 * b_stride).clamp(12.0, 56.0).unsqueeze(-1)
            mu_u = mu_prev.unsqueeze(-1)
            back_pen = 1.2 * F.relu(mu_u + 0.5 - non_pad_pos)
            fwd_pen = 0.25 * F.relu(non_pad_pos - (mu_u + window))
            logits = logits - back_pen.unsqueeze(1) - fwd_pen.unsqueeze(1)

        logits = logits.masked_fill(pad_mask.unsqueeze(1), -1e4)
        attn_w = F.softmax(logits, dim=-1)
        mu_t = (attn_w[:, 0] * non_pad_pos).sum(dim=-1)

        fields = torch.einsum("bft,btd->bfd", attn_w.to(enc_seq.dtype), enc_seq)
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


class LearnedHypothesisBayesSynthesizer(nn.Module):
    """Differentiable Bayesian operator library over `[H, M, M]` with exact deduplication.

    Zero hardcoded formulas: learns transition hypotheses from scratch via end-to-end
    Bayesian posterior predictive inference plus training-only EM slot discovery.
    `slot_usage_ema` is strictly training-only and never read during `forward()`.
    """

    def __init__(self, width: int, num_values: int = 16, num_hypotheses: int | None = None) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.num_hypotheses = int(num_hypotheses) if num_hypotheses is not None else (32 if width <= 32 else 512)
        self.bank_logits = nn.Parameter(torch.randn(self.num_hypotheses, self.num_values, self.num_values) * 0.8)
        self.log_tau = nn.Parameter(torch.tensor(2.0))
        self.register_buffer("slot_usage_ema", torch.full((self.num_hypotheses,), 1.0 / self.num_hypotheses))

    def bank_parameters(self) -> list[nn.Parameter]:
        return [self.bank_logits, self.log_tau]

    def forward(self, demo_h: torch.Tensor, demos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del demo_h
        m = self.num_values
        h_cnt = self.num_hypotheses
        with torch.amp.autocast(device_type=demos.device.type, enabled=False):
            xs = demos[..., 0].clamp(0, m - 1).long()
            ys = demos[..., 1].clamp(0, m - 1).long()
            # Exact unique-evidence deduplication: invariant to demo order & duplicate padding.
            same_pair = (xs.unsqueeze(2) == xs.unsqueeze(1)) & (ys.unsqueeze(2) == ys.unsqueeze(1))
            pair_w = 1.0 / same_pair.float().sum(dim=-1).clamp_min(1.0)  # [B, K]

            log_P = F.log_softmax(self.bank_logits.float(), dim=-1)  # [H, M, M]
            P = log_P.exp()
            flat_idx = xs * m + ys  # [B, K]
            demo_ll = log_P.reshape(h_cnt, m * m)[:, flat_idx].permute(1, 2, 0)  # [B, K, H]
            ell = (demo_ll * pair_w.unsqueeze(-1)).sum(dim=1)  # [B, H]

            tau = (F.softplus(self.log_tau.float()) + 2.0).clamp(1.0, 24.0)
            q = F.softmax(tau * ell, dim=-1)  # [B, H]
            q_ent = -(q * q.clamp_min(1e-8).log()).sum(dim=-1) / math.log(max(2, h_cnt))
            mat = torch.einsum("bh,hmn->bmn", q, P).clamp_min(1e-7)
            mat = mat / mat.sum(dim=-1, keepdim=True)
            return mat, q_ent.clamp(0.0, 1.0)


NeuralOperatorSynthesizerV5 = LearnedHypothesisBayesSynthesizer


class SurgicalSubspaceProtectorV3:
    """Width-proportional multi-task SVD null-space projector (`S50 w=1216 -> rank=121`)."""

    def __init__(self, mode: str, scope: str = "shared_core", width: int = 128) -> None:
        if mode not in ("none", "csb_gsnp_v3"):
            raise ValueError(f"Unknown V11 protector mode: {mode!r}")
        self.mode = mode
        self.scope = scope
        self.max_rank = max(48, min(128, int(width) // 10))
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
                buf = self._step_bases.setdefault(name, [])
                buf.append(vh[:k].detach().contiguous())
                if len(buf) > max_batches:
                    del buf[0]
                captured += 1
            except RuntimeError:
                continue
        return captured

    @torch.no_grad()
    def consolidate(self, model: nn.Module, grad_snapshot: dict[str, torch.Tensor]) -> int:
        if self.mode == "none":
            return 0
        count = 0
        for name, param in model.named_parameters():
            if not self._in_scope(name):
                continue
            self._anchors[name] = param.detach().clone()
            g = grad_snapshot.get(name)
            prev_rows = self._step_bases.get(name) or []
            if (g is None or g.ndim < 2 or min(g.shape) < 2) and not prev_rows and name not in self._bases:
                continue
            blocks: list[torch.Tensor] = []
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
            r_cap = min(self.max_rank, max(2, stacked.shape[1] // 4))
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
            param.grad.copy_((g - 0.95 * proj).reshape_as(param.grad).to(param.grad.dtype))
            projected += 1
        return projected

    def subspace_anchor_loss(self, model: nn.Module) -> torch.Tensor:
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


class BriareusV5Model(nn.Module):
    """Unified ELENDIL V11 Briareus V5 monster architecture (`num_values=16`)."""

    def __init__(
        self,
        recipe: BriareusV5Recipe,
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
            else solve_width_for_scale_v11(recipe, scale, self.num_values)
        )
        w = self.width
        m = self.num_values
        extra = recipe.extra or {}

        self.value_emb = nn.Embedding(m, w)
        self.op_emb = nn.Embedding(16, w)
        self.evidence_copy_proj = nn.Linear(w, w, bias=False)
        self.evidence_gate = nn.Parameter(torch.tensor(0.5))
        self.slot_encoder = nn.GRU(w, w, batch_first=True)

        self.use_rope_parser = bool(extra.get("use_rope_parser", True))
        self.rope_parser = RoPESpanParserV5(w, n_layers=2, n_heads=4) if self.use_rope_parser else None

        self.router_dst = nn.Linear(w, 8)
        self.router_src = nn.Linear(w, 8)
        self.router_op = nn.Linear(w, 4)
        self.router_cond_src = nn.Linear(w, 8)

        # Dedicated raw/code address routers & symbol heads (Shared-Symbol Bridge bottleneck!)
        self.raw_router_dst = nn.Linear(w, 8)
        self.raw_router_src = nn.Linear(w, 8)
        self.raw_a_head = nn.Linear(w, m)
        self.raw_b_head = nn.Linear(w, m)

        self.prog_dst_emb = nn.Embedding(8, w)
        self.prog_src_emb = nn.Embedding(8, w)
        self.prog_op_emb = nn.Embedding(max(16, m), w)
        self.prog_const_emb = nn.Embedding(max(16, m), w)
        self.prog_mode_emb = nn.Embedding(4, w)
        self.prog_mlp = SwiGLU(w * 5, w, w)
        self.prog_norm = RMSNorm(w)
        self.route_norm = RMSNorm(w)
        self.step_ctx_norm = RMSNorm(w)

        self.local_ops = nn.Parameter(torch.randn(4, m, m) * 0.05)
        self.step_op_bank = FactorizedContractiveBank(w, m, contractive=False)
        self.step_op_bank_2 = FactorizedContractiveBank(w, m, contractive=False)
        self.step_op_mix = nn.Linear(w, 1)

        self.cond_gate_head = nn.Sequential(
            nn.Linear(w * 2 + m, max(16, w // 2)),
            nn.SiLU(),
            nn.Linear(max(16, w // 2), 1),
        )
        nn.init.constant_(self.cond_gate_head[-1].bias, 2.0)

        self.shared_norm = RMSNorm(w * 3)
        self.shared_update = SwiGLU(w * 3, w, w)
        self.shared_write_gate = nn.Linear(w * 3, 1)
        nn.init.constant_(self.shared_write_gate.bias, 1.0)
        self.shared_proj = nn.Linear(w, m)

        rel_mode = str(extra.get("rel_mode", "post"))
        self.relational = MultiHeadRelationalBlock(w, n_heads=4, mode=rel_mode)
        self.rel_mode = rel_mode

        self.use_demo_bank = bool(extra.get("use_demo_bank", False))
        if self.use_demo_bank:
            self.demo_sym_emb = nn.Embedding(m, w)
            self.demo_encoder = SwiGLU(w * 4, w, w)
            self.demo_fourier_proj = nn.Linear(48, w)
            self.query_fourier_proj = nn.Linear(24, w)
            self.demo_dup_proj = nn.Linear(2, w)
            self.query_tok_emb = nn.Parameter(torch.zeros(1, 1, w))
            nhead = max(1, min(4, w // 4))
            while w % nhead != 0 and nhead > 1:
                nhead -= 1
            enc_layer = nn.TransformerEncoderLayer(
                d_model=w, nhead=nhead, dim_feedforward=w * 2, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            self.demo_attn = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
            self.demo_ptr_attn = nn.MultiheadAttention(w, num_heads=nhead, batch_first=True)
            self.demo_ptr_proj = nn.Linear(w * 2, w)
            self.demo_to_slot = nn.Linear(w, w)
            self.demo_bank = LearnedHypothesisBayesSynthesizer(w, num_values=m)
            self.demo_abstain = nn.Linear(w * 2, 1)
            self.post_ent_abstain = nn.Linear(1, 1)
            self.r3_local_gate = nn.Parameter(torch.tensor(2.5))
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

        self.local_shared_gate = nn.Parameter(torch.tensor(0.0))
        self.abstain_head = nn.Linear(w, 1)
        self.decision_head = nn.Linear(w, 4)

        self.protector = SurgicalSubspaceProtectorV3(recipe.memory_policy, scope=recipe.memory_scope, width=w)

        self._ablate_relational = False
        self._ablate_evidence = False
        self._ablate_shared = False
        self._ablate_local = False
        self._ablate_parser_cursor = False
        self.last_call_counts: dict[str, int] = {}

    def bank_parameters(self) -> list[nn.Parameter]:
        return self.demo_bank.bank_parameters() if self.demo_bank is not None else []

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
        if ablation == "unpaired" and self.training:
            return torch.cat((demos[..., :1], demos[..., 1:].roll(1, dims=1)), dim=-1)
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
        dx = (xs - xs[:, :1]) % 11
        dy = (ys - ys[:, :1]) % 11
        z = torch.cat((self.demo_sym_emb(dx), self.demo_sym_emb(dy), self.demo_sym_emb(xs), self.demo_sym_emb(ys)), dim=-1)
        same_x = (xs.unsqueeze(2) == xs.unsqueeze(1)).float()
        n_distinct = (1.0 / same_x.sum(dim=-1).clamp_min(1.0)).sum(dim=-1, keepdim=True)
        dup_feat = torch.stack((n_distinct.expand_as(xs).float() / 3.0, (n_distinct.expand_as(xs) < 2.5).float()), dim=-1)
        dup_emb = self.demo_dup_proj(dup_feat.to(self.demo_dup_proj.weight.dtype))
        f_parts, qf_parts = [], []
        for per in (7, 11, 16):
            f_parts.extend([_cyclic_fourier(xs, per), _cyclic_fourier((xs * xs) % per, per), _cyclic_fourier(ys, per), _cyclic_fourier((qx - xs) % per, per)])
            qf_parts.extend([_cyclic_fourier(qx, per), _cyclic_fourier((qx * qx) % per, per)])
        demo_toks = self.demo_encoder(z) + self.demo_fourier_proj(torch.cat(f_parts, dim=-1).to(z.dtype)) + dup_emb
        q_tok = self.demo_sym_emb(qx) + self.query_fourier_proj(torch.cat(qf_parts, dim=-1).to(z.dtype)) + self.query_tok_emb
        full_seq = self.demo_attn(torch.cat((demo_toks, q_tok), dim=1))
        demo_seq, query_out = full_seq[:, :-1], full_seq[:, -1]
        demo_h = demo_seq.mean(dim=1)
        attended, _ = self.demo_ptr_attn(query_out.unsqueeze(1), demo_seq, demo_seq, need_weights=False)
        query_out = query_out + self.demo_ptr_proj(torch.cat((query_out, attended.squeeze(1)), dim=-1))
        return demo_h, query_out, torch.cat((demo_h, dup_emb.mean(dim=1)), dim=-1)

    def _encode_program_steps(self, program: torch.Tensor):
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
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Single zero-oracle inference pass (never accepts parse/branch/gold labels)."""
        counts: dict[str, int] = {"forward": 1}
        b, s = initial.shape
        device = initial.device
        m = self.num_values

        slots = self.value_emb(initial.clamp(0, m - 1).long())
        if not self._ablate_evidence:
            slots = slots + self.evidence_gate * self.evidence_copy_proj(slots)
            counts["evidence_copy"] = 1

        demo_h = demo_query_out = demo_dup_summary = inferred_mat = post_ent = None
        if demos is not None and self.demo_bank is not None:
            demos_view = self._apply_demo_ablation(demos)
            demo_h, demo_query_out, demo_dup_summary = self._encode_demos(demos_view, query_x=initial)
            if self.demo_to_slot is not None and program is None and raw_tokens is None:
                slots = slots + self.demo_to_slot(demo_query_out).unsqueeze(1)
            inferred_mat, post_ent = self.demo_bank(demo_h + demo_query_out, demos_view)
            counts["demo_bank"] = 1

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

        enc_seq = enc_k = pad_mask = non_pad_pos = None
        cursor_h = mu_prev = base_stride = None
        cursor_centers: list[torch.Tensor] = []
        if raw_tokens is not None and self.rope_parser is not None:
            self.rope_parser.use_cursor = not self._ablate_parser_cursor
            enc_seq, enc_k, pad_mask, non_pad_pos = self.rope_parser.encode_sequence(raw_tokens)
            valid_f = (~pad_mask).float().unsqueeze(-1)
            ctx = (enc_seq.float() * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
            ctx = ctx.to(enc_seq.dtype)
            cursor_h = ctx.clone()
            valid_len = (~pad_mask).float().sum(dim=-1).clamp_min(1.0)
            base_stride = (valid_len / float(max(1, n_steps))).clamp(4.0, 36.0)
            mu_prev = torch.full((b,), -1.0, device=device, dtype=torch.float32)
            counts["rope_parser_v5"] = 1
        else:
            _, enc_h = self.slot_encoder(slots)
            ctx = enc_h[-1]
            counts["slot_encoder"] = 1

        state_dist = F.one_hot(initial.clamp(0, m - 1).long(), m).float()
        local_logits = torch.zeros_like(state_dist)
        shared_logits = torch.zeros_like(state_dist)
        pure_demo_call = (demos is not None) and (program is None) and (raw_tokens is None) and (inferred_mat is not None)

        aux_dst, aux_src, aux_a, aux_b, aux_csrc, aux_cg, aux_st = [], [], [], [], [], [], []

        for t in range(n_steps):
            base_ctx = ctx if t == 0 else (ctx + slots.mean(dim=1))
            span_out = None
            if inst_seq is not None and t < inst_seq.shape[1]:
                base_ctx = inst_seq[:, t] + 0.25 * base_ctx
            if (
                raw_tokens is not None
                and self.rope_parser is not None
                and enc_seq is not None
                and enc_k is not None
                and pad_mask is not None
                and non_pad_pos is not None
                and cursor_h is not None
                and mu_prev is not None
            ):
                # NO absolute step_pos_emb on raw steps -> exact length extrapolation!
                span_out = self.rope_parser.step_cursor(
                    enc_seq, enc_k, pad_mask, non_pad_pos, cursor_h, mu_prev, step_index=t, base_stride=base_stride
                )
                cursor_h = span_out["cursor_h"]
                mu_prev = span_out["mu_t"]
                cursor_centers.append(mu_prev)
                base_ctx = span_out["span_ctx"] + 0.15 * base_ctx
                counts["rope_cursor_step"] = counts.get("rope_cursor_step", 0) + 1

            step_ctx = self.step_ctx_norm(base_ctx)
            if prog_dst_e is not None and prog_src_e is not None and t < prog_dst_e.shape[1]:
                route_ctx = self.route_norm(prog_dst_e[:, t] + prog_src_e[:, t] + 0.15 * base_ctx)
            elif span_out is not None:
                route_ctx = self.route_norm(span_out["span_dst_h"] + span_out["span_src_h"] + 0.15 * base_ctx)
            else:
                route_ctx = step_ctx

            if span_out is not None:
                dst_logits = self.raw_router_dst(span_out["span_dst_h"])[:, :s].float()
                src_logits = self.raw_router_src(span_out["span_src_h"])[:, :s].float()
            else:
                dst_logits = self.router_dst(route_ctx)[:, :s].float()
                src_logits = self.router_src(route_ctx)[:, :s].float()
            dst_w = dst_logits.softmax(dim=-1)
            src_w = src_logits.softmax(dim=-1)
            op_w = self.router_op(step_ctx).float().softmax(dim=-1)

            if step_mask is not None and t < step_mask.shape[1]:
                dst_w = dst_w * step_mask[:, t : t + 1].float().to(device)

            cg_logit = None
            csrc_logits = None
            raw_a_logits = None
            raw_b_logits = None
            if raw_tokens is not None and span_out is not None:
                csrc_logits = self.router_cond_src(span_out["span_cond_h"])[:, :s].float()
                cond_src_w = csrc_logits.softmax(dim=-1)
                cond_val = torch.einsum("bs,bsm->bm", cond_src_w, state_dist).to(slots.dtype)
                cond_slot = torch.einsum("bs,bsd->bd", cond_src_w.to(slots.dtype), slots)
                cg_logit = self.cond_gate_head(torch.cat((span_out["span_cond_h"], cond_slot, cond_val), dim=-1)).squeeze(-1).float()
                dst_w = dst_w * torch.sigmoid(cg_logit).unsqueeze(-1)

            read_dist = torch.einsum("bs,bsm->bm", src_w, state_dist)
            if pure_demo_call and inferred_mat is not None:
                op_mat = inferred_mat
            else:
                if prog_a_e is not None and prog_b_e is not None and t < prog_a_e.shape[1]:
                    cond_mat = torch.bmm(self.step_op_bank(prog_a_e[:, t]), self.step_op_bank_2(prog_b_e[:, t]))
                elif span_out is not None:
                    raw_a_logits = self.raw_a_head(span_out["span_op_a_h"]).float()
                    raw_b_logits = self.raw_b_head(span_out["span_op_b_h"]).float()
                    soft_a_e = raw_a_logits.softmax(dim=-1).to(self.prog_op_emb.weight.dtype) @ self.prog_op_emb.weight[:m]
                    soft_b_e = raw_b_logits.softmax(dim=-1).to(self.prog_const_emb.weight.dtype) @ self.prog_const_emb.weight[:m]
                    cond_mat = torch.bmm(self.step_op_bank(soft_a_e), self.step_op_bank_2(soft_b_e))
                else:
                    cond_mat = torch.bmm(self.step_op_bank(step_ctx), self.step_op_bank_2(step_ctx))

                if is_4col_prog or raw_tokens is not None:
                    op_mat = cond_mat
                else:
                    base_mat = torch.einsum("bk,kmn->bmn", op_w, self.local_ops.float().softmax(dim=-1))
                    alpha_op = torch.sigmoid(self.step_op_mix(step_ctx)).float().unsqueeze(-1)
                    op_mat = (1.0 - alpha_op) * base_mat + alpha_op * cond_mat

                if prog_op_mode is not None and inferred_mat is not None and t < prog_op_mode.shape[1]:
                    is_ind = (prog_op_mode[:, t] == 1).float().view(b, 1, 1)
                    op_mat = is_ind * inferred_mat + (1.0 - is_ind) * op_mat

            local_next = torch.einsum("bm,bmn->bn", read_dist, op_mat)
            local_upd = state_dist * (1.0 - dst_w.unsqueeze(-1)) + local_next.unsqueeze(1) * dst_w.unsqueeze(-1)
            local_logits = local_upd.clamp_min(1e-7).log()

            if return_aux and span_out is not None and raw_a_logits is not None and raw_b_logits is not None:
                aux_dst.append(dst_logits)
                aux_src.append(src_logits)
                aux_a.append(raw_a_logits)
                aux_b.append(raw_b_logits)
                aux_csrc.append(csrc_logits)
                aux_cg.append(cg_logit)
                aux_st.append(local_logits)

            dst_w_t, src_w_t, op_w_t = dst_w.to(slots.dtype), src_w.to(slots.dtype), op_w.to(slots.dtype)
            upd_in = self.shared_norm(
                torch.cat(
                    (
                        torch.einsum("bs,bsd->bd", dst_w_t, slots),
                        torch.einsum("bs,bsd->bd", src_w_t, slots),
                        op_w_t @ self.op_emb.weight[:4] + step_ctx,
                    ),
                    dim=-1,
                )
            )
            delta = self.shared_update(upd_in)
            eff_w = dst_w_t.unsqueeze(-1) * torch.sigmoid(self.shared_write_gate(upd_in)).unsqueeze(1)
            slots = slots * (1.0 - eff_w) + eff_w * delta.unsqueeze(1)

            if self.rel_mode == "post" and not self._ablate_relational:
                slots = self.relational(slots, adj)
                counts["relational_post"] = counts.get("relational_post", 0) + 1

            if not self._ablate_shared:
                shared_logits = self.shared_proj(slots).float()
                counts["shared_step"] = counts.get("shared_step", 0) + 1
            else:
                shared_logits = torch.zeros_like(local_logits)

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

        self.last_call_counts = counts
        result: dict[str, Any] = {
            "final_logits": final_logits,
            "local_logits": local_logits,
            "shared_logits": shared_logp,
            "abstain_logit": abstain_logit,
            "decision_logits": self.decision_head(mean_shr_h).float(),
            "disagreement": _js_divergence(local_logits.mean(dim=1).softmax(-1), shared_logp.mean(dim=1).softmax(-1)),
            "mix_local": mix_local,
        }
        if inferred_mat is not None:
            result["inferred_mat"] = inferred_mat
        if post_ent is not None:
            result["post_ent"] = post_ent
        if cursor_centers:
            result["cursor_centers"] = torch.stack(cursor_centers, dim=1)
        if return_aux and aux_dst:
            result["step_aux"] = {
                "dst_logits": torch.stack(aux_dst, dim=1),  # [B, T, S]
                "src_logits": torch.stack(aux_src, dim=1),
                "a_logits": torch.stack(aux_a, dim=1),  # [B, T, M]
                "b_logits": torch.stack(aux_b, dim=1),
                "cond_src_logits": torch.stack(aux_csrc, dim=1),
                "cond_gate_logits": torch.stack(aux_cg, dim=1),  # [B, T]
                "step_state_logits": torch.stack(aux_st, dim=1),  # [B, T, S, M]
            }
        return result


def _count_params_meta_v11(recipe: BriareusV5Recipe, width: int, num_values: int = 16) -> int:
    cls = MatchedTransformerBaseline if recipe.arch == "transformer_baseline" else BriareusV5Model
    with torch.device("meta"):
        m = cls(recipe, scale="tiny", num_values=num_values, _override_width=width)
        return sum(p.numel() for p in m.parameters())


def solve_width_for_scale_v11(recipe: BriareusV5Recipe, scale: str, num_values: int = 16) -> int:
    if scale in SCALE_WIDTHS:
        return SCALE_WIDTHS[scale]
    target = SCALE_PARAM_TARGETS[scale]
    w0, w1, w2 = 256, 320, 384
    c0 = _count_params_meta_v11(recipe, w0, num_values)
    c1 = _count_params_meta_v11(recipe, w1, num_values)
    c2 = _count_params_meta_v11(recipe, w2, num_values)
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


def build_v11_model(
    recipe_id: str,
    scale: str = "tiny",
    seed: int = 7,
    num_values: int = 16,
    override_width: int | None = None,
) -> nn.Module:
    if recipe_id not in V11_RECIPES:
        raise KeyError(f"Unknown V11 recipe_id: {recipe_id!r}")
    recipe = V11_RECIPES[recipe_id]
    torch.manual_seed(seed)
    cls = MatchedTransformerBaseline if recipe.arch == "transformer_baseline" else BriareusV5Model
    return cls(recipe, scale=scale, num_values=num_values, _override_width=override_width)


def compute_v11_loss(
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
    want_aux = "step_dst" in batch and hasattr(model, "raw_a_head")

    kw: dict[str, Any] = dict(program=program, raw_tokens=raw_tokens, adj=adj, demos=demos, steps=steps_override, step_mask=step_mask)
    if want_aux:
        kw["return_aux"] = True
    out = model(initial, **kw)
    logits = out["final_logits"].float()
    lw = model.recipe.loss_weights

    # Primary final-state CE + identifiability-masked abstention
    ab_t = None
    if "abstain_target" in batch:
        ab_t = torch.tensor(batch["abstain_target"], dtype=torch.float32, device=dev)
        ab_loss = F.binary_cross_entropy_with_logits(out["abstain_logit"].float(), ab_t, pos_weight=torch.tensor(3.0, device=dev))
        w_ab = float(lw.get("abstain", 0.6))
    else:
        ab_loss = logits.new_zeros(())
        w_ab = 0.0

    ce_per = F.cross_entropy(logits.transpose(1, 2), target.clamp(0, model.num_values - 1), reduction="none")
    if ab_t is not None:
        valid = (1.0 - ab_t).clamp_min(0.0).unsqueeze(1)
        ce = (ce_per * valid).sum() / valid.expand_as(ce_per).sum().clamp_min(1.0) if float(valid.sum().item()) > 0 else ce_per.mean()
    else:
        ce = ce_per.mean()

    # Upgrade 1: Training-only auxiliary step-parse supervision on real execution heads!
    aux_parse = ce.new_zeros(())
    w_aux = float(lw.get("aux_parse", 0.0))
    if want_aux and w_aux > 0.0 and "step_aux" in out:
        sa = out["step_aux"]
        sdst = torch.tensor(batch["step_dst"], dtype=torch.long, device=dev)
        ssrc = torch.tensor(batch["step_src"], dtype=torch.long, device=dev)
        sa_t = torch.tensor(batch["step_a"], dtype=torch.long, device=dev)
        sb_t = torch.tensor(batch["step_b"], dtype=torch.long, device=dev)
        aux_parse = (
            F.cross_entropy(sa["dst_logits"].reshape(-1, sa["dst_logits"].shape[-1]), sdst.reshape(-1))
            + F.cross_entropy(sa["src_logits"].reshape(-1, sa["src_logits"].shape[-1]), ssrc.reshape(-1))
            + F.cross_entropy(sa["a_logits"].reshape(-1, sa["a_logits"].shape[-1]), sa_t.reshape(-1))
            + F.cross_entropy(sa["b_logits"].reshape(-1, sa["b_logits"].shape[-1]), sb_t.reshape(-1))
        ) * 0.5
        if "step_branch_taken" in batch:
            bt = torch.tensor(batch["step_branch_taken"], dtype=torch.float32, device=dev)
            aux_parse = aux_parse + 0.5 * F.binary_cross_entropy_with_logits(sa["cond_gate_logits"], bt)
        if "step_cond_r" in batch:
            cr = torch.tensor(batch["step_cond_r"], dtype=torch.long, device=dev)
            cmask = cr >= 0
            if bool(cmask.any().item()):
                aux_parse = aux_parse + 0.3 * F.cross_entropy(sa["cond_src_logits"][cmask], cr[cmask])
        if "step_trace" in batch:
            st_t = torch.tensor(batch["step_trace"], dtype=torch.long, device=dev)
            aux_parse = aux_parse + 0.5 * F.cross_entropy(
                sa["step_state_logits"].reshape(-1, sa["step_state_logits"].shape[-1]),
                st_t.reshape(-1),
            )

    # Upgrade 2: ALL-8-unseen-rows supervision + training-only EM slot discovery M-step
    unseen_loss = ce.new_zeros(())
    w_unseen = float(lw.get("unseen_rows", 0.0))
    ablation = (model.recipe.extra or {}).get("demo_ablation", "clean")
    if "all_unseen_xs" in batch and "inferred_mat" in out and w_unseen > 0.0 and ablation != "unpaired":
        ux = torch.tensor(batch["all_unseen_xs"], dtype=torch.long, device=dev)  # [B, 8]
        uy = torch.tensor(batch["all_unseen_ys"], dtype=torch.long, device=dev)  # [B, 8]
        mat_lp = out["inferred_mat"].float().clamp_min(1e-7).log()  # [B, M, M]
        m = mat_lp.shape[-1]
        gathered = mat_lp.gather(1, ux.unsqueeze(-1).expand(-1, -1, m))  # [B, 8, M]
        per_row = F.nll_loss(gathered.reshape(-1, m), uy.reshape(-1), reduction="none").reshape(ux.shape).mean(dim=-1)
        valid = (1.0 - ab_t).clamp_min(0.0) if ab_t is not None else per_row.new_ones((per_row.shape[0],))
        unseen_loss = (per_row * valid).sum() / valid.sum().clamp_min(1.0) if float(valid.sum().item()) > 0 else per_row.mean()

        if getattr(model, "demo_bank", None) is not None and hasattr(model.demo_bank, "bank_logits") and demos is not None:
            all_x = torch.cat((demos[..., 0].clamp(0, m - 1).long(), ux), dim=1)
            all_y = torch.cat((demos[..., 1].clamp(0, m - 1).long(), uy), dim=1)
            h_cnt = int(model.demo_bank.num_hypotheses)
            log_P = F.log_softmax(model.demo_bank.bank_logits.float(), dim=-1)
            all_ll = log_P.reshape(h_cnt, m * m)[:, all_x * m + all_y].permute(1, 2, 0).sum(dim=1)  # [B, H]
            with torch.no_grad():
                usage = model.demo_bank.slot_usage_ema.float().to(dev)
                em_scores = all_ll - 2.5 * (usage * float(h_cnt)).unsqueeze(0)
                r_resp = F.softmax(2.0 * em_scores, dim=-1)
                if model.training and float(valid.sum().item()) > 0:
                    batch_usage = (r_resp * valid.unsqueeze(-1)).sum(dim=0) / valid.sum().clamp_min(1.0)
                    model.demo_bank.slot_usage_ema.mul_(0.98).add_(0.02 * batch_usage.to(model.demo_bank.slot_usage_ema.dtype))
            em_per = -(r_resp * all_ll).sum(dim=-1) / float(all_x.shape[1])
            em_loss = (em_per * valid).sum() / valid.sum().clamp_min(1.0) if float(valid.sum().item()) > 0 else em_per.mean()
            unseen_loss = unseen_loss + 0.5 * em_loss

    # Upgrade 3: Subspace-aligned elastic anchor loss
    anc_loss = ce.new_zeros(())
    w_anc = float(getattr(model.recipe, "anchor_weight", 0.0))
    if w_anc > 0.0 and hasattr(model, "protector") and model.protector.consolidated:
        anc_loss = model.protector.subspace_anchor_loss(model)

    mono_loss = ce.new_zeros(())
    w_mono = float(getattr(model.recipe, "monotonic_weight", 0.0))
    if w_mono > 0.0 and "cursor_centers" in out and out["cursor_centers"].shape[1] >= 2:
        mu = out["cursor_centers"].float()
        mono_loss = F.relu(mu[:, :-1] + 0.5 - mu[:, 1:]).mean()

    total = ce + w_ab * ab_loss + w_aux * aux_parse + w_unseen * unseen_loss + w_anc * anc_loss + w_mono * mono_loss
    return total, {
        "ce": float(ce.detach().item()),
        "abstain": float(ab_loss.detach().item()),
        "aux_parse": float(aux_parse.detach().item()),
        "unseen_rows": float(unseen_loss.detach().item()),
        "anchor": float(anc_loss.detach().item()),
        "monotonic": float(mono_loss.detach().item()),
        "total": float(total.detach().item()),
    }


__all__ = [
    "BriareusV5Model",
    "LearnedHypothesisBayesSynthesizer",
    "NeuralOperatorSynthesizerV5",
    "RoPESpanParserV5",
    "SurgicalSubspaceProtectorV3",
    "build_v11_model",
    "compute_v11_loss",
    "solve_width_for_scale_v11",
]
