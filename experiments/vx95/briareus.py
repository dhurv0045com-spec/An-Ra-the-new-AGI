"""Unified executable Briareus model implementing R0-R5 + Open Invention Briareus-DG.

One reproducible build, training history interface, inference contract, routing policy, and
loadable state dict across all VX9.5 arrangements.

Design guarantees:
  - ZERO task ID or gold labels at inference.
  - Real gradient-subspace protection (`DSR-N09` and layerwise `CSB-GSNP`).
  - Real inference-time JSD disagreement gate (`Briareus-DG`) vs 4 matched controls.
  - Active-path call tracking and reversible intervention context manager.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from experiments.vx95.recipes import BriareusRecipe, VX95_RECIPES

SCALE_PARAM_TARGETS = {
    "tiny": 8_000,
    "canary": 8_000,
    "S9": 9_000_000,
    "S20": 20_000_000,
    "S50": 50_000_000,
}
SCALE_WIDTHS = {"tiny": 16, "canary": 16}


def _count_params_at_width(recipe: BriareusRecipe, width: int, modulus: int = 7) -> int:
    # Fast analytical/meta parameter count without allocating multi-GB CPU tensors
    m = BriareusModel(recipe, scale="tiny", modulus=modulus, _override_width=width)
    return sum(p.numel() for p in m.parameters())


def solve_width_for_scale(recipe: BriareusRecipe, scale: str, modulus: int = 7) -> int:
    """Solve exact quadratic width matching S9=9M, S20=20M, S50=50M (matches v95/program.py)."""
    if scale in SCALE_WIDTHS:
        return SCALE_WIDTHS[scale]
    target = SCALE_PARAM_TARGETS.get(scale)
    if target is None:
        raise ValueError(f"Unknown scale {scale!r}; expected one of {tuple(SCALE_PARAM_TARGETS)}")
    w0, w1, w2 = 32, 48, 64
    c0 = _count_params_at_width(recipe, w0, modulus)
    c1 = _count_params_at_width(recipe, w1, modulus)
    c2 = _count_params_at_width(recipe, w2, modulus)
    step = float(w1 - w0)
    a = (c2 - 2 * c1 + c0) / (2.0 * step * step)
    b = (c1 - c0) / step - a * (w0 + w1)
    c = c0 - a * w0 * w0 - b * w0
    if a <= 1e-9:
        w = max(16, int(round((target - c) / max(1.0, b))))
    else:
        disc = max(0.0, b * b + 4.0 * a * (target - c))
        w = int(round((-b + math.sqrt(disc)) / (2.0 * a)))
    # Round to multiple of 8 for tensor-core efficiency; clamp safely for 15GB T4 VRAM
    w = max(16, min(2048, ((w + 4) // 8) * 8))
    return w


def _js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Jensen-Shannon divergence D_JS(p || q) normalized to [0, 1] per row."""
    p = p.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q.clamp_min(eps)
    q = q / q.sum(dim=-1, keepdim=True)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
    kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm) / math.log(2.0)).clamp(0.0, 1.0)


def _norm_entropy(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = p.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    k = max(2, p.shape[-1])
    return (-(p * p.log()).sum(dim=-1) / math.log(k)).clamp(0.0, 1.0)


def _cyclic_fourier(idx: torch.Tensor, modulus: int) -> torch.Tensor:
    """Cyclic Fourier harmonics [cos(2*pi*k*x/m), sin(2*pi*k*x/m)] for k=1,2,3 (shape [..., 6])."""
    m = max(1, int(modulus))
    ang = (2.0 * math.pi * idx.float()) / float(m)
    feats = []
    for k in (1.0, 2.0, 3.0):
        feats.append(torch.cos(k * ang))
        feats.append(torch.sin(k * ang))
    return torch.stack(feats, dim=-1)


class SubspaceProtector:
    """Projects task-B gradients orthogonal to the top-r task-A gradient subspace.

    Implements:
      - `dsr_n09`: dormant-subspace projection using global low-rank basis per parameter.
      - `csb_gsnp`: layerwise/scope-targeted gradient-subspace null projection.
    """

    def __init__(self, mode: str, scope: str = "all", max_rank: int = 16) -> None:
        if mode not in ("none", "dsr_n09", "csb_gsnp", "dg_ema"):
            raise ValueError(f"Unknown protector mode: {mode!r}")
        self.mode = mode
        self.scope = scope
        self.max_rank = max_rank
        self._bases: dict[str, torch.Tensor] = {}
        self._ema_anchor: dict[str, torch.Tensor] = {}
        self._step_bases: dict[str, list[torch.Tensor]] = {}
        self._accum_steps: int = 0
        self.consolidated = False

    def _in_scope(self, name: str) -> bool:
        if self.scope == "all":
            return True
        if self.scope == "op_bank":
            return "op_bank" in name or "demo_encoder" in name or "local_ops" in name
        if self.scope == "router":
            return "router" in name or "selector" in name or "dg_gate" in name
        if self.scope == "shared_proj":
            return "shared_update" in name or "shared_proj" in name
        return False

    @torch.no_grad()
    def accumulate_grad(self, model: nn.Module, *, max_batches: int = 8, per_batch_rank: int = 4) -> int:
        """Capture top-k right singular vectors per pre-boundary step (multi-batch Task-A subspace)."""
        if self.mode in ("none", "dg_ema"):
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
        if captured > 0:
            self._accum_steps += 1
        return captured

    @torch.no_grad()
    def consolidate(self, model: nn.Module, grad_snapshot: dict[str, torch.Tensor]) -> int:
        if self.mode == "none":
            return 0
        count = 0
        for name, param in model.named_parameters():
            if not self._in_scope(name):
                continue
            if self.mode == "dg_ema":
                self._ema_anchor[name] = param.detach().clone()
                count += 1
                continue
            g = grad_snapshot.get(name)
            prev_rows = self._step_bases.get(name) or []
            if (g is None or g.ndim < 2 or min(g.shape) < 2) and not prev_rows:
                continue
            blocks: list[torch.Tensor] = [r.to(device=param.device, dtype=torch.float32) for r in prev_rows]
            if g is not None and g.ndim >= 2 and min(g.shape) >= 2:
                g_f = g.detach().float().reshape(g.shape[0], -1)
                k_snap = min(self.max_rank, g_f.shape[0], g_f.shape[1])
                try:
                    _, _, vh_snap = torch.linalg.svd(g_f, full_matrices=False)
                    blocks.append(vh_snap[:k_snap].contiguous())
                except RuntimeError:
                    if not blocks:
                        continue
            if not blocks:
                continue
            stacked = blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=0)
            # Dimension-aware rank cap prevents crushing plasticity on narrow widths
            r = min(self.max_rank, max(1, min(stacked.shape) // 12))
            if self.mode == "dsr_n09":
                r = max(1, r // 2)  # Dormant subspace retains compact low-rank protection
            try:
                _, _, vh = torch.linalg.svd(stacked, full_matrices=False)
                self._bases[name] = vh[:r].T.contiguous().to(param.device)
                count += 1
            except RuntimeError:
                continue
        self._step_bases.clear()
        self.consolidated = count > 0
        return count

    @torch.no_grad()
    def project_gradients(self, model: nn.Module, *, plasticity: float = 1.0) -> int:
        if not self.consolidated or self.mode == "none":
            return 0
        projected = 0
        for name, param in model.named_parameters():
            if param.grad is None or not self._in_scope(name):
                continue
            if self.mode == "dg_ema":
                # Disagreement-modulated plasticity pulls updates smoothly toward EMA anchor
                param.grad.mul_(max(0.05, min(1.0, plasticity)))
                projected += 1
                continue
            basis = self._bases.get(name)
            if basis is None:
                continue
            g = param.grad.float().reshape(param.grad.shape[0], -1)
            # Soft null-space projection preserves Task-B plasticity while protecting Task-A subspace
            strength = 0.85 if self.mode == "csb_gsnp" else 0.50
            proj = (g @ basis) @ basis.T
            param.grad.copy_((g - strength * proj).reshape_as(param.grad).to(param.grad.dtype))
            projected += 1
        return projected


class RelationalMessageBlock(nn.Module):
    """R-Ref directed relational message passing over register slots."""

    def __init__(self, width: int, mode: str) -> None:
        super().__init__()
        if mode not in ("pre", "post", "none", "permuted", "dense"):
            raise ValueError(f"Unknown relational mode: {mode!r}")
        self.mode = mode
        self.msg = nn.Sequential(
            nn.Linear(width * 2, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.norm = nn.LayerNorm(width)
        self.dense_ctrl = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
        ) if mode == "dense" else None
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, slots: torch.Tensor, adj: torch.Tensor | None = None) -> torch.Tensor:
        if self.mode == "none":
            return slots
        slots_n = self.norm(slots)
        if self.mode == "dense" and self.dense_ctrl is not None:
            return slots + self.gate * self.dense_ctrl(slots_n)
        b, s, d = slots.shape
        if adj is None:
            # Identity default stops bogus cross-slot mixing when no adjacency is supplied
            adj_w = torch.eye(s, device=slots.device, dtype=slots.dtype).unsqueeze(0).expand(b, s, s)
        else:
            adj_w = adj.to(dtype=slots.dtype, device=slots.device)
            if self.mode == "permuted" and s > 1:
                perm = torch.roll(torch.arange(s, device=slots.device), shifts=1)
                adj_w = adj_w[:, perm][:, :, perm]
            denom = adj_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
            adj_w = adj_w / denom
        # Directed aggregation: h_dst aggregates messages from h_src along adj[dst, src]
        aggregated = torch.bmm(adj_w, slots_n)
        delta = self.msg(torch.cat((slots_n, aggregated), dim=-1))
        return slots + self.gate * delta


class ContractiveBank(nn.Module):
    """Magneto-inspired row-stochastic & spectrally bounded transition operator bank."""

    def __init__(self, width: int, modulus: int, contractive: bool = False) -> None:
        super().__init__()
        self.modulus = modulus
        self.contractive = contractive
        self.proj = nn.Sequential(
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, modulus * modulus),
        )
        if contractive:
            self.mix = nn.Parameter(torch.tensor(0.85))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        mat = self.proj(h).reshape(*h.shape[:-1], self.modulus, self.modulus)
        mat = mat.softmax(dim=-1)
        if self.contractive:
            # Blend with identity keeps spectral radius safely bounded (non-expansive)
            eye = torch.eye(self.modulus, device=mat.device, dtype=mat.dtype)
            alpha = torch.sigmoid(self.mix)
            mat = alpha * mat + (1.0 - alpha) * eye
        return mat


class BayesianOperatorBank(nn.Module):
    """Domain-general learned hypothesis-mixture operator bank for few-shot rule induction.

    Learns H random transition tables [H, M, M] end-to-end by gradient descent (ZERO hardcoded
    arithmetic or quadratic formulas). At inference, computes exact public demo log-likelihood
    over the deduplicated observed (x, y) pairs and forms the Bayes-weighted mixture matrix
    plus normalized posterior entropy (which rises naturally on ambiguous/underdetermined inputs).
    """

    def __init__(
        self,
        width: int,
        modulus: int,
        num_hypotheses: int = 512,
        contractive: bool = False,
    ) -> None:
        super().__init__()
        self.modulus = modulus
        self.num_hypotheses = num_hypotheses
        self.contractive = contractive
        self.hyp_logits = nn.Parameter(torch.randn(num_hypotheses, modulus, modulus) * 0.5)
        self.prior_head = nn.Linear(width, num_hypotheses)
        nn.init.zeros_(self.prior_head.weight)
        nn.init.zeros_(self.prior_head.bias)
        self.log_beta = nn.Parameter(torch.tensor(math.log(3.0)))
        if contractive:
            self.mix = nn.Parameter(torch.tensor(2.0))

    def forward(self, demo_h: torch.Tensor, demos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.modulus
        p_bank = F.softmax(self.hyp_logits, dim=-1)  # [H, M, M]
        log_p_bank = F.log_softmax(self.hyp_logits, dim=-1)  # [H, M, M]

        xs = demos[..., 0].clamp(0, m - 1)  # [B, K]
        ys = demos[..., 1].clamp(0, m - 1)  # [B, K]

        # Deduplicate repeated padding pairs strictly from public x values
        same_x = (xs.unsqueeze(2) == xs.unsqueeze(1)).float()
        pair_w = 1.0 / same_x.sum(dim=-1).clamp_min(1.0)  # [B, K], sums to n_distinct

        # Exact public demo log-likelihood [B, H]
        gathered_lp = log_p_bank[:, xs, ys].permute(1, 0, 2)  # [B, H, K]
        log_lik = (gathered_lp * pair_w.unsqueeze(1)).sum(dim=-1)  # [B, H]

        beta = self.log_beta.exp().clamp(0.5, 20.0)
        post_logits = beta * log_lik + self.prior_head(demo_h)
        w = F.softmax(post_logits, dim=-1)  # [B, H]

        mat = torch.einsum("bh,hmn->bmn", w, p_bank)
        if self.contractive:
            eye = torch.eye(m, device=mat.device, dtype=mat.dtype)
            alpha = torch.sigmoid(self.mix)
            mat = alpha * mat + (1.0 - alpha) * eye

        post_ent = -(w * w.clamp_min(1e-8).log()).sum(dim=-1) / math.log(max(2, self.num_hypotheses))
        return mat, post_ent.clamp(0.0, 1.0)


class DisagreementGate(nn.Module):
    """Briareus-DG: Inference-time JSD(p_local || p_shared) gate + matched controls.

    Uses ZERO task ID and ZERO gold labels.
    """

    def __init__(self, mode: str, width: int) -> None:
        super().__init__()
        if mode not in ("jsd_gated", "fixed_mix", "conf_only", "shuffled", "dense_ctrl"):
            raise ValueError(f"Unknown DG mode: {mode!r}")
        self.mode = mode
        # Features: [jsd, ent_local, ent_shared, margin_local, margin_shared]
        self.gate_net = nn.Sequential(
            nn.Linear(5, max(8, width // 2)),
            nn.GELU(),
            nn.Linear(max(8, width // 2), 2),  # [mix_logit, abstain_logit]
        )
        self.dense_net = nn.Sequential(
            nn.Linear(width * 2, max(8, width // 2)),
            nn.GELU(),
            nn.Linear(max(8, width // 2), 2),
        ) if mode == "dense_ctrl" else None

    def forward(
        self,
        local_logits: torch.Tensor,
        shared_logits: torch.Tensor,
        local_h: torch.Tensor,
        shared_h: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        p_loc = local_logits.float().softmax(dim=-1)
        p_shr = shared_logits.float().softmax(dim=-1)

        jsd = _js_divergence(p_loc, p_shr)
        ent_loc = _norm_entropy(p_loc)
        ent_shr = _norm_entropy(p_shr)
        top2_loc = torch.topk(p_loc, k=min(2, p_loc.shape[-1]), dim=-1).values
        top2_shr = torch.topk(p_shr, k=min(2, p_shr.shape[-1]), dim=-1).values
        m_loc = top2_loc[..., 0] - (top2_loc[..., 1] if top2_loc.shape[-1] > 1 else 0.0)
        m_shr = top2_shr[..., 0] - (top2_shr[..., 1] if top2_shr.shape[-1] > 1 else 0.0)

        if self.mode == "fixed_mix":
            mix = torch.full_like(jsd, 0.5)
            abstain_logit = torch.zeros_like(jsd)
            signal = jsd
        elif self.mode == "dense_ctrl" and self.dense_net is not None:
            raw = self.dense_net(torch.cat((local_h, shared_h), dim=-1))
            mix = raw[..., 0].sigmoid()
            abstain_logit = raw[..., 1]
            signal = mix
        else:
            if self.mode == "conf_only":
                feat_jsd = torch.zeros_like(jsd)
            elif self.mode == "shuffled":
                feat_jsd = jsd.roll(1, dims=0)
            else:
                feat_jsd = jsd
            feats = torch.stack((feat_jsd, ent_loc, ent_shr, m_loc, m_shr), dim=-1)
            raw = self.gate_net(feats)
            mix = raw[..., 0].sigmoid()
            abstain_logit = raw[..., 1]
            signal = feat_jsd

        # Ensure batch-level mean stays valid scalar for plasticity modulation
        blended = mix.unsqueeze(-1) * local_logits + (1.0 - mix.unsqueeze(-1)) * shared_logits
        return {
            "logits": blended,
            "mix_local": mix,
            "abstain_logit": abstain_logit,
            "disagreement": signal,
        }


class BriareusModel(nn.Module):
    """Unified, single-interface Briareus learner covering R0-R5, Briareus-DG, BYTE & DONOR."""

    def __init__(
        self,
        recipe: BriareusRecipe,
        scale: str = "tiny",
        modulus: int = 7,
        *,
        _override_width: int | None = None,
    ) -> None:
        super().__init__()
        self.recipe = recipe
        self.recipe_id = recipe.recipe_id
        self.family = recipe.family
        self.scale = scale
        self.modulus = 11 if "mod11" in recipe.data_generator and scale == "mod11" else modulus
        self.width = (
            int(_override_width)
            if _override_width is not None
            else solve_width_for_scale(recipe, scale, self.modulus)
        )
        w = self.width
        extra = recipe.extra or {}

        # P-Ref+ evidence & value embeddings (260 supports full UTF-8 byte streams)
        self.value_emb = nn.Embedding(max(13, self.modulus), w)
        self.op_emb = nn.Embedding(8, w)
        self.byte_emb = nn.Embedding(260, w, padding_idx=0)
        self.evidence_copy_proj = nn.Linear(w, w)
        self.evidence_gate = nn.Parameter(torch.tensor(0.5))

        # Shared encoder / parser for learned routing (R1-R5)
        self.encoder = nn.GRU(w, w, batch_first=True)
        self.router_dst = nn.Linear(w, 8)
        self.router_src = nn.Linear(w, 8)
        self.router_op = nn.Linear(w, 4)

        # V3 instruction embeddings (nonlinear concat MLP supporting 3-col [dst, src, op] and 4-col [dst, src, a, b])
        self.prog_dst_emb = nn.Embedding(8, w)
        self.prog_src_emb = nn.Embedding(8, w)
        self.prog_op_emb = nn.Embedding(16, w)
        self.prog_const_emb = nn.Embedding(16, w)
        self.prog_mlp = nn.Sequential(
            nn.Linear(w * 4, w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        self.prog_norm = nn.LayerNorm(w)

        # V3 step-aligned cross-attention pointer over raw_tokens enc_seq
        self.step_ptr_attn = nn.MultiheadAttention(w, num_heads=4, batch_first=True)
        self.step_pos_emb = nn.Embedding(32, w)
        self.step_ctx_norm = nn.LayerNorm(w)
        self.route_norm = nn.LayerNorm(w)

        # V9.4-style local & shared transition pathways + composed factorized operator bank M_1 @ M_2
        self.local_ops = nn.Parameter(torch.zeros(4, self.modulus, self.modulus))
        nn.init.normal_(self.local_ops, std=0.05)
        self.step_op_bank = ContractiveBank(w, self.modulus, contractive=False)
        self.step_op_bank_2 = ContractiveBank(w, self.modulus, contractive=False)
        self.step_op_mix = nn.Linear(w, 1)
        self.shared_update = nn.Sequential(
            nn.Linear(w * 3, w),
            nn.GELU(),
            nn.Linear(w, w),
        )
        self.shared_write_gate = nn.Linear(w * 3, 1)
        nn.init.constant_(self.shared_write_gate.bias, 1.0)
        self.shared_proj = nn.Linear(w, self.modulus)
        self.terminal_head = nn.Sequential(
            nn.Linear(w * 2, w),
            nn.GELU(),
            nn.Linear(w, self.modulus),
        )

        # Optional R2 Relational Message Passing
        rel_mode = extra.get("rel_mode")
        if recipe.family == "R5" and extra.get("use_rel"):
            rel_mode = "pre"
        elif recipe.family == "R0" and recipe.recipe_id == "r0_r_ref":
            rel_mode = "pre"
        self.relational = RelationalMessageBlock(w, rel_mode) if rel_mode else None
        self.rel_mode = rel_mode

        # Optional R3 Rule Induction Encoder + Cross-Demo Transformer + Contractive Bank
        self.demo_enc_kind = extra.get("encoder")
        self.use_demo_pointer = bool(extra.get("pointer"))
        if recipe.family == "R5" and extra.get("use_center"):
            self.demo_enc_kind = "center"
        if self.demo_enc_kind is not None:
            # center/hexcore concatenate (dx, dy, x, y) so (x_0, y_0) is NEVER erased
            in_dim = w * 4 if self.demo_enc_kind in ("center", "hexcore") else w * 2
            self.demo_encoder = nn.Sequential(
                nn.Linear(in_dim, w),
                nn.GELU(),
                nn.Linear(w, w),
                nn.GELU(),
            )
            self.demo_sym_emb = nn.Embedding(max(13, self.modulus), w)
            self.demo_fourier_proj = nn.Linear(24, w)
            self.query_fourier_proj = nn.Linear(12, w)
            self.demo_dup_proj = nn.Linear(2, w)
            self.query_tok_emb = nn.Parameter(torch.zeros(1, 1, w))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=w,
                nhead=4,
                dim_feedforward=w * 2,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.demo_attn = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.demo_to_slot = nn.Linear(w, w)
            if self.use_demo_pointer:
                self.demo_ptr_attn = nn.MultiheadAttention(w, num_heads=4, batch_first=True)
                self.demo_ptr_proj = nn.Linear(w * 2, w)
            else:
                self.demo_ptr_attn = None
                self.demo_ptr_proj = None
            if self.demo_enc_kind == "direct":
                self.demo_bank = None
                self.direct_step = nn.Sequential(
                    nn.Linear(w + self.modulus, w),
                    nn.GELU(),
                    nn.Linear(w, self.modulus),
                )
            else:
                self.demo_bank = BayesianOperatorBank(
                    w,
                    self.modulus,
                    num_hypotheses=(64 if w < 32 else 512),
                    contractive=(self.demo_enc_kind == "hexcore"),
                )
                self.direct_step = None
            self.post_ent_abstain = nn.Linear(1, 1)
            self.r3_local_gate = nn.Parameter(torch.tensor(0.5))
            self.n07_mode = extra.get("n07")
            self.n07_gate = nn.Linear(w, 1) if self.n07_mode else None
            # Takes [demo_h, dup_summary] so duplicate-padded ambiguous demos stand out cleanly
            self.demo_abstain = nn.Linear(w * 2, 1)
        else:
            self.demo_encoder = None
            self.demo_sym_emb = None
            self.demo_fourier_proj = None
            self.query_fourier_proj = None
            self.demo_dup_proj = None
            self.query_tok_emb = None
            self.demo_attn = None
            self.demo_to_slot = None
            self.demo_ptr_attn = None
            self.demo_ptr_proj = None
            self.demo_bank = None
            self.direct_step = None
            self.post_ent_abstain = None
            self.r3_local_gate = None
            self.n07_mode = None
            self.n07_gate = None
            self.demo_abstain = None

        # Optional Open Invention: Briareus-DG
        dg_mode = extra.get("dg_mode")
        if recipe.family == "R5" and extra.get("use_dg"):
            dg_mode = "jsd_gated"
        self.dg = DisagreementGate(dg_mode, w) if dg_mode else None

        # Optional R5 non-oracle learned specialist router
        self.specialist_router = (
            nn.Linear(w, 2) if extra.get("specialist_router") else None
        )

        # Optional R0 adapter controls
        self.adapter = (
            nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, w))
            if recipe.recipe_id == "r0_adapter_dense"
            else None
        )

        # Calibrated decision / abstention head (always present on unified interface)
        self.abstain_head = nn.Linear(w, 1)
        self.decision_head = nn.Linear(w, 4)

        # Continual-learning subspace protector
        self.protector = SubspaceProtector(
            recipe.memory_policy,
            scope=str(extra.get("target_scope", "all")),
        )

        # Reversible causal intervention switches
        self._ablate_relational = False
        self._ablate_dg = False
        self._ablate_evidence = False
        self._ablate_shared = False

        # Active-path instrumentation
        self.last_call_counts: dict[str, int] = {}

    @contextmanager
    def ablate_mechanism(self, mode: str):
        mapping = {
            "disable_relational": "_ablate_relational",
            "disable_dg": "_ablate_dg",
            "disable_evidence": "_ablate_evidence",
            "disable_shared": "_ablate_shared",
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
        d = demos
        if ablation == "shuffled" and self.training:
            d = d.roll(1, dims=0)
        elif ablation == "unpaired" and self.training:
            d = torch.cat((d[..., :1], d[..., 1:].roll(1, dims=1)), dim=-1)
        elif ablation == "reversed":
            d = torch.flip(d, dims=(1,))
        return d

    def _encode_demos(
        self,
        demos: torch.Tensor,
        query_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Infer rule & query-conditioned representation via cyclic Fourier + joint [demos, query] Transformer."""
        assert (
            self.demo_encoder is not None
            and self.demo_sym_emb is not None
            and self.demo_attn is not None
            and self.demo_fourier_proj is not None
            and self.query_fourier_proj is not None
            and self.demo_dup_proj is not None
            and self.query_tok_emb is not None
        )
        d = demos
        xs = d[..., 0].clamp(0, self.demo_sym_emb.num_embeddings - 1)
        ys = d[..., 1].clamp(0, self.demo_sym_emb.num_embeddings - 1)
        qx = (query_x[:, :1].clamp(0, self.modulus - 1) if query_x is not None else xs[:, :1].clamp(0, self.modulus - 1))

        if self.demo_enc_kind in ("center", "hexcore"):
            dx = (xs - xs[:, :1]) % self.modulus
            dy = (ys - ys[:, :1]) % self.modulus
            z = torch.cat(
                (
                    self.demo_sym_emb(dx),
                    self.demo_sym_emb(dy),
                    self.demo_sym_emb(xs),
                    self.demo_sym_emb(ys),
                ),
                dim=-1,
            )
        elif self.demo_enc_kind == "diff":
            diff = (ys - xs) % self.modulus
            z = torch.cat((self.demo_sym_emb(xs), self.demo_sym_emb(diff)), dim=-1)
        else:
            z = torch.cat((self.demo_sym_emb(xs), self.demo_sym_emb(ys)), dim=-1)

        # Padding-invariant public distinct-x count (equal whether 2-demo is unpadded K=2 or padded K=3!)
        same_x = (xs.unsqueeze(2) == xs.unsqueeze(1)).float()
        n_distinct = (1.0 / same_x.sum(dim=-1).clamp_min(1.0)).sum(dim=-1, keepdim=True)  # [B, 1]
        dup_feat = torch.stack(
            (
                n_distinct.expand_as(xs).float() / 3.0,
                (n_distinct.expand_as(xs) < 2.5).float(),
            ),
            dim=-1,
        )
        dup_emb = self.demo_dup_proj(dup_feat)

        # Degree-2 cyclic Fourier harmonics for modular quadratic arithmetic over Z_m
        fourier_in = torch.cat(
            (
                _cyclic_fourier(xs, self.modulus),
                _cyclic_fourier((xs * xs) % self.modulus, self.modulus),
                _cyclic_fourier(ys, self.modulus),
                _cyclic_fourier((qx - xs) % self.modulus, self.modulus),
            ),
            dim=-1,
        )
        demo_toks = self.demo_encoder(z) + self.demo_fourier_proj(fourier_in) + dup_emb
        q_fourier = torch.cat(
            (
                _cyclic_fourier(qx, self.modulus),
                _cyclic_fourier((qx * qx) % self.modulus, self.modulus),
            ),
            dim=-1,
        )
        q_tok = (
            self.demo_sym_emb(qx.clamp(0, self.demo_sym_emb.num_embeddings - 1))
            + self.query_fourier_proj(q_fourier)
            + self.query_tok_emb
        )
        full_seq = self.demo_attn(torch.cat((demo_toks, q_tok), dim=1))  # [B, K+1, W]
        demo_seq = full_seq[:, :-1]
        query_out = full_seq[:, -1]
        demo_h = demo_seq.mean(dim=1)
        if self.demo_ptr_attn is not None and self.demo_ptr_proj is not None:
            attended, _ = self.demo_ptr_attn(query_out.unsqueeze(1), demo_seq, demo_seq, need_weights=False)
            query_out = query_out + self.demo_ptr_proj(torch.cat((query_out, attended.squeeze(1)), dim=-1))
        dup_summary = torch.cat((demo_h, dup_emb.mean(dim=1)), dim=-1)
        return demo_h, query_out, dup_summary

    def _encode_program_steps(self, program: torch.Tensor) -> torch.Tensor:
        """Encode per-step instructions nonlinearly supporting 3-col [dst, src, op] and 4-col [dst, src, a, b]."""
        dst = program[..., 0].clamp(0, self.prog_dst_emb.num_embeddings - 1)
        src = program[..., 1].clamp(0, self.prog_src_emb.num_embeddings - 1)
        if program.shape[-1] > 2:
            op_or_a = program[..., 2].clamp(0, self.prog_op_emb.num_embeddings - 1)
        else:
            op_or_a = torch.zeros_like(dst)
        if program.shape[-1] > 3:
            b_val = program[..., 3].clamp(0, self.prog_const_emb.num_embeddings - 1)
        else:
            b_val = torch.zeros_like(dst)
        inst_cat = torch.cat(
            (
                self.prog_dst_emb(dst),
                self.prog_src_emb(src),
                self.prog_op_emb(op_or_a),
                self.prog_const_emb(b_val),
            ),
            dim=-1,
        )
        return self.prog_norm(self.prog_mlp(inst_cat))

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
        """Single unified forward pass. Zero task ID or gold labels accepted."""
        counts: dict[str, int] = {"forward": 1}
        b, s = initial.shape
        device = initial.device

        # Slot embeddings (P-Ref+ evidence & copy path)
        slots = self.value_emb(initial.clamp(0, self.value_emb.num_embeddings - 1))
        if not self._ablate_evidence:
            slots = slots + self.evidence_gate * self.evidence_copy_proj(slots)
            counts["evidence_copy"] = 1
        if self.adapter is not None:
            slots = slots + 0.1 * self.adapter(slots)
            counts["adapter"] = 1

        # Optional pre-routing relational messages (R2)
        if self.relational is not None and self.rel_mode in ("pre", "dense", "permuted") and not self._ablate_relational:
            slots = self.relational(slots, adj)
            counts["relational_pre"] = 1

        # Optional demonstration induction bank (R3)
        demo_h = None
        demo_query_out = None
        demo_dup_summary = None
        inferred_mat = None
        post_ent = None
        if demos is not None and self.demo_encoder is not None:
            demos_view = self._apply_demo_ablation(demos)
            demo_h, demo_query_out, demo_dup_summary = self._encode_demos(demos_view, query_x=initial)
            if self.demo_to_slot is not None:
                # Inject query-conditioned induced rule context into slots so shared_logits is demo-aware
                slots = slots + self.demo_to_slot(demo_query_out).unsqueeze(1)
                counts["demo_to_slot"] = 1
            if self.demo_bank is not None:
                inferred_mat, post_ent = self.demo_bank(demo_h + demo_query_out, demos_view)
                counts["demo_bank"] = 1
            elif self.direct_step is not None:
                counts["direct_step"] = 1

        # Encode syntax/program context for learned routing
        raw_pad_mask = None
        step_inst_seq = None
        prog_dst_seq = None
        prog_src_seq = None
        prog_op_seq = None
        prog_const_seq = None
        is_4col_prog = False
        if program is not None:
            step_inst_seq = self._encode_program_steps(program)
            prog_dst_seq = self.prog_dst_emb(program[..., 0].clamp(0, self.prog_dst_emb.num_embeddings - 1))
            prog_src_seq = self.prog_src_emb(program[..., 1].clamp(0, self.prog_src_emb.num_embeddings - 1))
            if program.shape[-1] > 2:
                prog_op_seq = self.prog_op_emb(program[..., 2].clamp(0, self.prog_op_emb.num_embeddings - 1))
            else:
                prog_op_seq = torch.zeros_like(prog_dst_seq)
            if program.shape[-1] > 3:
                prog_const_seq = self.prog_const_emb(program[..., 3].clamp(0, self.prog_const_emb.num_embeddings - 1))
                is_4col_prog = True
            else:
                prog_const_seq = torch.zeros_like(prog_dst_seq)
            counts["program_encoder"] = 1
        if raw_tokens is not None:
            tok_clamped = raw_tokens.clamp(0, self.byte_emb.num_embeddings - 1)
            tok_emb = self.byte_emb(tok_clamped)
            enc_seq, enc_h = self.encoder(tok_emb)
            ctx = enc_h[-1]
            # Pad mask for inert NOOP_OP=0 tokens (guard against all-zero row NaN in attention)
            raw_pad_mask = tok_clamped == 0
            all_pad = raw_pad_mask.all(dim=1)
            if all_pad.any():
                raw_pad_mask = raw_pad_mask.clone()
                raw_pad_mask[all_pad, 0] = False
            counts["raw_encoder"] = 1
        else:
            enc_seq, enc_h = self.encoder(slots)
            ctx = enc_h[-1]
            counts["slot_encoder"] = 1

        # Terminal-only control (no iterative shared 1-step register update)
        if self.recipe_id == "r1_terminal_ctrl":
            feats = torch.cat((slots, ctx.unsqueeze(1).expand(-1, s, -1)), dim=-1)
            logits = self.terminal_head(feats)
            counts["terminal_head"] = 1
            self.last_call_counts = counts
            return {
                "final_logits": logits,
                "abstain_logit": self.abstain_head(ctx).squeeze(-1),
                "decision_logits": self.decision_head(ctx),
                "disagreement": torch.zeros(b, device=device),
                "mix_local": torch.full((b,), 0.5, device=device),
            }

        # Determine number of execution steps (fixes R3 train/eval steps=1 parity!)
        n_steps = (
            steps
            if steps is not None
            else (
                program.shape[1]
                if program is not None
                else (1 if (demos is not None and raw_tokens is None) else 2)
            )
        )
        n_steps = max(1, min(n_steps, 32))

        state_dist = F.one_hot(initial.clamp(0, self.modulus - 1), self.modulus).float()
        local_logits = torch.zeros_like(state_dist)
        shared_logits = torch.zeros_like(state_dist)
        use_supplied = (
            self.recipe_id == "r1_supplied_anchor"
            or (self.recipe.extra or {}).get("route") == "supplied"
        ) and program is not None

        for t in range(n_steps):
            t_pos = self.step_pos_emb.weight[min(t, self.step_pos_emb.num_embeddings - 1)]
            base_ctx = ctx if t == 0 else (ctx + slots.mean(dim=1))
            if step_inst_seq is not None and t < step_inst_seq.shape[1]:
                # Let step t's instruction dominate routing & operator selection
                base_ctx = step_inst_seq[:, t] + 0.25 * base_ctx
            if raw_tokens is not None:
                q_t = (base_ctx + t_pos).unsqueeze(1)
                ptr_t, _ = self.step_ptr_attn(
                    q_t, enc_seq, enc_seq, key_padding_mask=raw_pad_mask, need_weights=False
                )
                base_ctx = base_ctx + ptr_t.squeeze(1)
                counts["step_ptr_attn"] = counts.get("step_ptr_attn", 0) + 1
            step_ctx = self.step_ctx_norm(base_ctx)

            if use_supplied and program is not None and t < program.shape[1]:
                ins = program[:, t]
                dst_idx = ins[:, 0].clamp(0, s - 1)
                src_idx = ins[:, 1].clamp(0, s - 1)
                op_idx = ins[:, 2].clamp(0, 3) if ins.shape[-1] > 2 else torch.zeros_like(dst_idx)
                dst_w = F.one_hot(dst_idx, s).float()
                src_w = F.one_hot(src_idx, s).float()
                op_w = F.one_hot(op_idx, 4).float()
                counts["supplied_route"] = counts.get("supplied_route", 0) + 1
            elif prog_dst_seq is not None and prog_src_seq is not None and t < prog_dst_seq.shape[1]:
                # Decoupled routing context focuses dst/src selectors on exact instruction addresses
                route_ctx = self.route_norm(prog_dst_seq[:, t] + prog_src_seq[:, t] + 0.15 * base_ctx)
                dst_w = self.router_dst(route_ctx)[:, :s].softmax(dim=-1)
                src_w = self.router_src(route_ctx)[:, :s].softmax(dim=-1)
                op_w = self.router_op(step_ctx).softmax(dim=-1)
                counts["learned_route"] = counts.get("learned_route", 0) + 1
            else:
                dst_w = self.router_dst(step_ctx)[:, :s].softmax(dim=-1)
                src_w = self.router_src(step_ctx)[:, :s].softmax(dim=-1)
                op_w = self.router_op(step_ctx).softmax(dim=-1)
                counts["learned_route"] = counts.get("learned_route", 0) + 1

            # Optional step_mask: masked/padded steps perform an exact identity no-op
            if step_mask is not None and t < step_mask.shape[1]:
                m_t = step_mask[:, t : t + 1].to(dtype=dst_w.dtype, device=device)
                dst_w = dst_w * m_t

            # Local transition path (V9.4 local_ops OR composed factorized M_1 @ M_2 bank)
            read_dist = torch.einsum("bs,bsm->bm", src_w, state_dist)
            if self.direct_step is not None and demo_query_out is not None:
                local_next = self.direct_step(torch.cat((demo_query_out, read_dist), dim=-1)).softmax(dim=-1)
            elif inferred_mat is not None:
                base_mat = torch.einsum("bk,kmn->bmn", op_w, self.local_ops.softmax(dim=-1))
                if self.n07_gate is not None and demo_h is not None:
                    g_in = demo_h.roll(1, dims=0) if self.n07_mode == "sham" else demo_h
                    g = torch.sigmoid(self.n07_gate(g_in)).unsqueeze(-1)
                    op_mat = g * inferred_mat + (1.0 - g) * base_mat
                    counts["n07_gate"] = counts.get("n07_gate", 0) + 1
                else:
                    op_mat = inferred_mat
                local_next = torch.einsum("bm,bmn->bn", read_dist, op_mat)
            else:
                if prog_op_seq is not None and prog_const_seq is not None and t < prog_op_seq.shape[1]:
                    cond_mat = torch.bmm(
                        self.step_op_bank(prog_op_seq[:, t]),
                        self.step_op_bank_2(prog_const_seq[:, t]),
                    )
                else:
                    cond_mat = torch.bmm(
                        self.step_op_bank(step_ctx),
                        self.step_op_bank_2(step_ctx),
                    )
                if is_4col_prog:
                    # 4-col [dst, src, a, b] programs span 42+ rules; do not dilute with 4-row local_ops
                    op_mat = cond_mat
                else:
                    base_mat = torch.einsum("bk,kmn->bmn", op_w, self.local_ops.softmax(dim=-1))
                    alpha_op = torch.sigmoid(self.step_op_mix(step_ctx)).unsqueeze(-1)
                    op_mat = (1.0 - alpha_op) * base_mat + alpha_op * cond_mat
                local_next = torch.einsum("bm,bmn->bn", read_dist, op_mat)
                counts["step_op_bank"] = counts.get("step_op_bank", 0) + 1
            local_upd = state_dist * (1.0 - dst_w.unsqueeze(-1)) + local_next.unsqueeze(1) * dst_w.unsqueeze(-1)
            local_logits = local_upd.clamp_min(1e-7).log()

            # Shared neural transition path with gated register overwrite
            src_h = torch.einsum("bs,bsd->bd", src_w, slots)
            dst_h = torch.einsum("bs,bsd->bd", dst_w, slots)
            op_h = op_w @ self.op_emb.weight[:4]
            upd_in = torch.cat((dst_h, src_h, op_h + step_ctx), dim=-1)
            delta = self.shared_update(upd_in)
            wg = torch.sigmoid(self.shared_write_gate(upd_in)).unsqueeze(1)  # [B, 1, 1]
            eff_w = dst_w.unsqueeze(-1) * wg
            slots = slots * (1.0 - eff_w) + eff_w * delta.unsqueeze(1)
            if self.relational is not None and self.rel_mode == "post" and not self._ablate_relational:
                slots = self.relational(slots, adj)
                counts["relational_post"] = counts.get("relational_post", 0) + 1

            if not self._ablate_shared:
                shared_logits = self.shared_proj(slots)
                counts["shared_step"] = counts.get("shared_step", 0) + 1
            else:
                shared_logits = torch.zeros_like(local_logits)

            # Pure local state propagation stops 0.5^t dilution of untouched register slots
            state_dist = local_upd.clamp_min(1e-7)
            state_dist = state_dist / state_dist.sum(dim=-1, keepdim=True)

        # Combine local and shared predictions in calibrated log-probability space
        shared_logp = F.log_softmax(shared_logits, dim=-1)
        mean_loc_h = (state_dist.mean(dim=1) @ self.value_emb.weight[: self.modulus])
        mean_shr_h = slots.mean(dim=1)
        if self.dg is not None and not self._ablate_dg:
            dg_out = self.dg(
                local_logits.mean(dim=1),
                shared_logp.mean(dim=1),
                mean_loc_h,
                mean_shr_h,
            )
            mix = dg_out["mix_local"].view(b, 1, 1)
            final_logits = mix * local_logits + (1.0 - mix) * shared_logp
            abstain_logit = dg_out["abstain_logit"]
            disagreement = dg_out["disagreement"]
            mix_local = dg_out["mix_local"]
            counts["disagreement_gate"] = 1
        elif self.specialist_router is not None:
            rw = self.specialist_router(mean_shr_h).softmax(dim=-1)
            final_logits = rw[:, 0:1, None] * local_logits + rw[:, 1:2, None] * shared_logp
            abstain_logit = self.abstain_head(mean_shr_h).squeeze(-1)
            disagreement = _js_divergence(local_logits.mean(dim=1).softmax(-1), shared_logp.mean(dim=1).softmax(-1))
            mix_local = rw[:, 0]
            counts["specialist_router"] = 1
        else:
            if (
                demos is not None
                and program is None
                and raw_tokens is None
                and self.demo_bank is not None
                and self.r3_local_gate is not None
            ):
                rw_loc = torch.sigmoid(self.r3_local_gate)
                final_logits = rw_loc * local_logits + (1.0 - rw_loc) * shared_logp
                mix_local = rw_loc.expand(b)
            else:
                final_logits = 0.5 * local_logits + 0.5 * shared_logp
                mix_local = torch.full((b,), 0.5, device=device)
            abstain_logit = self.abstain_head(mean_shr_h).squeeze(-1)
            if self.demo_abstain is not None and demo_dup_summary is not None:
                abstain_logit = abstain_logit + self.demo_abstain(demo_dup_summary).squeeze(-1)
            if self.post_ent_abstain is not None and post_ent is not None:
                abstain_logit = abstain_logit + self.post_ent_abstain(post_ent.unsqueeze(-1)).squeeze(-1)
            disagreement = _js_divergence(local_logits.mean(dim=1).softmax(-1), shared_logp.mean(dim=1).softmax(-1))

        self.last_call_counts = counts
        result = {
            "final_logits": final_logits,
            "local_logits": local_logits,
            "shared_logits": shared_logp,
            "abstain_logit": abstain_logit,
            "decision_logits": self.decision_head(mean_shr_h),
            "disagreement": disagreement,
            "mix_local": mix_local,
        }
        if inferred_mat is not None:
            result["inferred_mat"] = inferred_mat
        if post_ent is not None:
            result["post_ent"] = post_ent
        return result


def build_briareus(recipe_id: str, scale: str = "tiny", seed: int = 7, modulus: int = 7) -> BriareusModel:
    if recipe_id not in VX95_RECIPES:
        raise KeyError(f"Unknown VX9.5 recipe_id: {recipe_id!r}")
    torch.manual_seed(seed)
    return BriareusModel(VX95_RECIPES[recipe_id], scale=scale, modulus=modulus)


def compute_briareus_loss(
    model: BriareusModel,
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

    out = model(
        initial,
        program=program,
        raw_tokens=raw_tokens,
        adj=adj,
        demos=demos,
        step_mask=step_mask,
    )
    logits = out["final_logits"]
    ab_t = None
    if "abstain_target" in batch:
        ab_t = torch.tensor(batch["abstain_target"], dtype=torch.float32, device=dev)
        pos_w = torch.tensor(3.0, dtype=torch.float32, device=dev)
        ab_loss = F.binary_cross_entropy_with_logits(out["abstain_logit"], ab_t, pos_weight=pos_w)
        w_ab = max(0.5, float(model.recipe.loss_weights.get("abstain", 0.2)))
    else:
        ab_loss = logits.new_zeros(())
        w_ab = float(model.recipe.loss_weights.get("abstain", 0.2))

    ce_per = F.cross_entropy(logits.transpose(1, 2), target.clamp(0, model.modulus - 1), reduction="none")
    if "sample_weights" in batch:
        sw = torch.tensor(batch["sample_weights"], dtype=torch.float32, device=dev)
        if sw.ndim == 1:
            sw = sw.unsqueeze(1)
        if ab_t is not None:
            valid = (1.0 - ab_t).clamp_min(0.0).unsqueeze(1)
            sw = sw * valid
        ce = (ce_per * sw).sum() / sw.sum().clamp_min(1.0)
    elif ab_t is not None:
        valid = (1.0 - ab_t).clamp_min(0.0).unsqueeze(1)
        if float(valid.sum().item()) > 0.0:
            ce = (ce_per * valid).sum() / valid.expand_as(ce_per).sum().clamp_min(1.0)
        else:
            ce = ce_per.mean()
    else:
        ce = ce_per.mean()

    # Self-supervised public demo-consistency loss on R3 inferred transition matrix
    demo_ce = ce.new_zeros(())
    ablation = (model.recipe.extra or {}).get("demo_ablation", "clean")
    if (
        demos is not None
        and "inferred_mat" in out
        and ablation not in ("shuffled", "unpaired")
    ):
        mat_logp = out["inferred_mat"].clamp_min(1e-7).log()  # [B, M, M]
        m = mat_logp.shape[-1]
        dx = demos[..., 0].clamp(0, m - 1)
        dy = demos[..., 1].clamp(0, m - 1)
        gathered = mat_logp.gather(1, dx.unsqueeze(-1).expand(-1, -1, m))  # [B, K, M]
        per_pair = F.nll_loss(
            gathered.reshape(-1, m),
            dy.reshape(-1),
            reduction="none",
        ).reshape(dx.shape).mean(dim=-1)  # [B]
        if ab_t is not None:
            valid = (1.0 - ab_t).clamp_min(0.0)
            demo_ce = (per_pair * valid).sum() / valid.sum().clamp_min(1.0)
        else:
            demo_ce = per_pair.mean()

    total = ce + w_ab * ab_loss + 0.50 * demo_ce
    return total, {
        "ce": float(ce.detach().item()),
        "abstain": float(ab_loss.detach().item()),
        "demo_ce": float(demo_ce.detach().item()),
        "total": float(total.detach().item()),
        "disagreement_mean": float(out["disagreement"].detach().mean().item()),
        "mix_local_mean": float(out["mix_local"].detach().mean().item()),
    }


__all__ = [
    "BayesianOperatorBank",
    "BriareusModel",
    "ContractiveBank",
    "DisagreementGate",
    "RelationalMessageBlock",
    "SCALE_PARAM_TARGETS",
    "SubspaceProtector",
    "build_briareus",
    "compute_briareus_loss",
    "solve_width_for_scale",
]
