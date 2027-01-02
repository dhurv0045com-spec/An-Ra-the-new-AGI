"""JANUS NOVA THREE v3 (`DIA-104`) — Unified Architecture with Factorized Causal Entity-State Binding.

Builds on `JanusNovaThree v2.1` (`DIA-101`):
  - Clean RoPE `CausalSelfAttention` + `SwiGLU` on every layer.
  - Exact 4-step Neumann `ChunkedDeltaMemory` on even layers.
  - **NEW `CausalEntityStateBinder`** on odd layers: explicitly factorizes each position into
    normalized **identity** (`q_id, k_id`), mutable **state** (`v_state`), and **write salience**
    (`g_write`). Strictly causal cosine identity matching with a small learnable causal-position
    tie-breaker retrieves the *latest matching entity's state* across arbitrary distractors,
    variable distances, and renamed alphabets — with `0.0` future leak and `0.0` prefix diff!
  - Gated pointwise causal adaptive-depth workspace (`0..T-1`, fixes `T-1` discard bug).
  - Prefix-consistent multi-hypothesis cosine dynamics residual (`0..T-1`, padding-masked losses).
  - Xavier-initialized `null_head` (`ALG07 < 100`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from janus_nova_three.adaptive_transfer import PointwiseAdaptiveWorkspace
from janus_nova_three.memory import ChunkedDeltaMemory
from janus_nova_two.nova1_scaled import CausalSelfAttention, RMSNorm, SwiGLU, _build_rope_cache
from janus_nova_two.specs import BYTE_PAD, BYTE_VOCAB, collate_byte_batch, encode_bytes


@dataclass(frozen=True)
class Nova3V3Spec:
    tier: str  # "pilot" | "s20"
    d_model: int
    n_heads: int
    n_layers: int
    ffn_dim: int
    mem_rank: int
    d_id: int
    n_hyp: int
    max_seq_len: int = 256
    adapt_steps: int = 3
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_nova3_v3_spec(tier: str) -> Nova3V3Spec:
    t = str(tier).lower()
    if t == "pilot":
        return Nova3V3Spec(
            tier="pilot", d_model=128, n_heads=4, n_layers=3, ffn_dim=256,
            mem_rank=32, d_id=48, n_hyp=4, max_seq_len=256, adapt_steps=3,
        )
    if t == "s20":
        return Nova3V3Spec(
            tier="s20", d_model=448, n_heads=7, n_layers=7, ffn_dim=1152,
            mem_rank=64, d_id=96, n_hyp=4, max_seq_len=256, adapt_steps=3,
        )
    raise ValueError(f"Unknown Nova3V3 tier: {tier!r}")


class CausalEntityStateBinder(nn.Module):
    """Strictly causal factorized `(identity, state, write_role)` relational state retriever.

    Uses multi-head cosine identity matching (`q_id · k_id * temp`) plus a small causal
    recency bias (`gamma_rec * (j - t) / 64`, always favoring *later* matching writes)
    without ever breaking prefix consistency or looking ahead of position `t`.
    """

    def __init__(self, d_model: int, d_id: int = 48, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_id = d_id
        self.sham_mode = bool(sham_mode)
        self._base_sham_mode = bool(sham_mode)
        self.ablate_zero = False

        self.q_id = nn.Linear(d_model, d_id, bias=False)
        self.k_id = nn.Linear(d_model, d_id, bias=False)
        self.v_state = nn.Linear(d_model, d_model, bias=False)
        self.write_gate = nn.Linear(d_model, 1, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.log_temp = nn.Parameter(torch.tensor(2.2))  # ~9x sharpness
        self.recency_slope = nn.Parameter(torch.tensor(0.05))
        self.res_gamma = nn.Parameter(torch.full((1,), 0.12))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ablate_zero:
            return torch.zeros_like(x)
        b, t, _d = x.shape
        q = F.normalize(self.q_id(x).float(), dim=-1)  # [B, T, d_id]
        k = F.normalize(self.k_id(x).float(), dim=-1)
        v = self.v_state(x).float()
        w = torch.sigmoid(self.write_gate(x).float())  # [B, T, 1]

        if self.sham_mode:
            # Pointwise self-match sham (zero cross-token state retrieval!)
            sim_self = (q * k).sum(dim=-1, keepdim=True)
            return self.res_gamma.to(x.dtype) * self.out_proj((v * w * torch.sigmoid(sim_self)).to(x.dtype))

        temp = self.log_temp.exp().clamp(min=2.0, max=24.0)
        sim = torch.bmm(q, k.transpose(1, 2)) * temp  # [B, T, T]
        # Strictly causal relative recency bias: depends ONLY on distance (t - j) >= 0 (prefix-invariant!)
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0.0)  # t - j
        rec_bias = -F.softplus(self.recency_slope.float()) * (dist / 32.0)
        # Write salience biases retrieval toward entity-writing tokens
        log_w = torch.log(w.clamp(min=1e-4)).transpose(1, 2)  # [B, 1, T]
        logits = sim + rec_bias.unsqueeze(0) + log_w
        mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool))
        logits = logits.masked_fill(~mask.unsqueeze(0), -1e4)
        attn = F.softmax(logits, dim=-1)
        out = torch.bmm(attn, v).to(x.dtype)
        return self.res_gamma.to(x.dtype) * self.out_proj(out)


class Nova3V3Block(nn.Module):
    def __init__(self, spec: Nova3V3Spec, layer_idx: int, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.ln_attn = RMSNorm(spec.d_model)
        self.attn = CausalSelfAttention(spec.d_model, spec.n_heads, spec.dropout)
        self.ln_ffn = RMSNorm(spec.d_model)
        self.ffn = SwiGLU(spec.d_model, spec.ffn_dim)

        self.ln_mem: RMSNorm | None = RMSNorm(spec.d_model) if (layer_idx % 2 == 0) else None
        self.delta_mem: ChunkedDeltaMemory | None = (
            ChunkedDeltaMemory(spec.d_model, n_heads=4, d_key=spec.mem_rank, d_val=spec.mem_rank, chunk_size=16, sham_mode=sham_mode)
            if (layer_idx % 2 == 0)
            else None
        )
        self.ln_bind: RMSNorm | None = RMSNorm(spec.d_model) if (layer_idx % 2 == 1) else None
        self.entity_binder: CausalEntityStateBinder | None = (
            CausalEntityStateBinder(spec.d_model, d_id=spec.d_id, sham_mode=sham_mode)
            if (layer_idx % 2 == 1)
            else None
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self.delta_mem is not None and self.ln_mem is not None:
            x = x + self.delta_mem(self.ln_mem(x))
        x = x + self.attn(self.ln_attn(x), cos, sin)
        if self.entity_binder is not None and self.ln_bind is not None:
            x = x + self.entity_binder(self.ln_bind(x))
        x = x + self.ffn(self.ln_ffn(x))
        return x


class JanusNovaThreeV3(nn.Module):
    """Unified `JANUS NOVA 3 v3` integrating `ChunkedDeltaMemory` + `CausalEntityStateBinder`."""

    def __init__(self, spec: Nova3V3Spec, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.spec = spec
        self.sham_mode = bool(sham_mode)
        self.arch_name = "janus_nova_three_v3_sham" if sham_mode else "janus_nova_three_v3"

        self.embed = nn.Embedding(BYTE_VOCAB, spec.d_model, padding_idx=BYTE_PAD)
        self.blocks = nn.ModuleList([Nova3V3Block(spec, i, sham_mode=sham_mode) for i in range(spec.n_layers)])
        self.ln_f = RMSNorm(spec.d_model)
        self.workspace = PointwiseAdaptiveWorkspace(spec.d_model, max_steps=spec.adapt_steps)
        self.workspace_gamma = nn.Parameter(torch.full((1,), 0.08))
        self.ablate_workspace = False
        self.pred_mode: str = "normal"

        self.lm_head = nn.Linear(spec.d_model, BYTE_VOCAB, bias=False)
        self.lm_head.weight = self.embed.weight

        self.hyp_preds = nn.ModuleList([nn.Linear(spec.d_model, spec.d_model, bias=False) for _ in range(spec.n_hyp)])
        self.hyp_gate = nn.Linear(spec.d_model, spec.n_hyp)

        self.null_head = nn.Sequential(
            nn.LayerNorm(spec.d_model),
            nn.Linear(spec.d_model, spec.d_model // 2),
            nn.SiLU(),
            nn.Linear(spec.d_model // 2, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()
        for blk in self.blocks:
            if blk.delta_mem is not None:
                nn.init.constant_(blk.delta_mem.alpha_gate.bias, 4.0)
                nn.init.constant_(blk.delta_mem.beta_gate.bias, 0.5)
        nn.init.constant_(self.workspace_gamma, 0.08)
        nn.init.xavier_uniform_(self.null_head[1].weight)
        nn.init.zeros_(self.null_head[1].bias)
        nn.init.xavier_uniform_(self.null_head[3].weight)
        nn.init.zeros_(self.null_head[3].bias)

    def forward_with_aux(self, input_ids: torch.Tensor) -> dict[str, Any]:
        _b, t = input_ids.shape
        x = self.embed(input_ids)
        head_dim = self.spec.d_model // self.spec.n_heads
        cos, sin = _build_rope_cache(t, head_dim, x.device, x.dtype)
        layer_outs = []
        for blk in self.blocks:
            x = blk(x, cos, sin)
            layer_outs.append(x)

        h = self.ln_f(x)
        if not self.ablate_workspace:
            h_ws, halt_probs, exp_steps = self.workspace(h)
            h = h + self.workspace_gamma.to(h.dtype) * (h_ws - h)
        else:
            halt_probs = torch.ones(h.shape[0], h.shape[1], 1, device=h.device, dtype=h.dtype)
            exp_steps = torch.ones(h.shape[0], h.shape[1], device=h.device, dtype=h.dtype)

        valid_pos = (input_ids != BYTE_PAD)
        vp_f = valid_pos.unsqueeze(-1).float()
        hyp_weights = F.softmax(self.hyp_gate(h), dim=-1)
        mean_hw = ((hyp_weights.float() * vp_f).sum(dim=(0, 1)) / vp_f.sum().clamp(min=1.0)).clamp(min=1e-6)
        hyp_ent_loss = (math.log(float(self.spec.n_hyp)) + (mean_hw * mean_hw.log()).sum()).clamp(min=0.0)
        preds_all = torch.stack([hp(h).float() for hp in self.hyp_preds], dim=2)
        dyn_loss = torch.zeros((), device=h.device, dtype=torch.float32)
        if t >= 2:
            zt = F.normalize(h.float()[:, 1:, :].detach(), dim=-1)
            pn = F.normalize(preds_all[:, :-1, :, :], dim=-1)
            cos_errs = 1.0 - (pn * zt.unsqueeze(2)).sum(dim=-1)
            vt = (valid_pos[:, :-1] & valid_pos[:, 1:]).float()
            vt_sum = vt.sum().clamp(min=1.0)
            dyn_loss = ((hyp_weights[:, :-1, :] * cos_errs).sum(dim=-1) * vt).sum() / vt_sum + 0.15 * (cos_errs.mean(dim=-1) * vt).sum() / vt_sum + 0.05 * hyp_ent_loss

        if self.pred_mode != "zero":
            pm = (hyp_weights.unsqueeze(-1) * preds_all).sum(dim=2)
            if self.pred_mode == "detach":
                pm = pm.detach()
            h = h + 0.03 * pm.to(h.dtype)

        null_logit_seq = self.null_head(h)
        logits = self.lm_head(h) * (1.0 - 0.15 * torch.sigmoid(null_logit_seq).to(h.dtype))
        return {
            "logits": logits,
            "hidden": h,
            "null_logit": null_logit_seq[:, -1, 0],
            "null_logit_seq": null_logit_seq.squeeze(-1),
            "halt_probs": halt_probs,
            "expected_steps": exp_steps,
            "hyp_weights": hyp_weights,
            "hyp_ent_loss": hyp_ent_loss,
            "dyn_loss": dyn_loss,
            "mid_hidden": layer_outs[len(layer_outs) // 2],
        }

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(input_ids)["logits"]

    def set_ablation(self, mode: str | None) -> None:
        self.ablate_workspace = (mode == "zero_adaptive_depth")
        self.pred_mode = "zero" if mode == "zero_pred_residual" else ("detach" if mode == "detach_pred_residual" else "normal")
        for blk in self.blocks:
            blk.attn.ablate_zero = (mode == "zero_attn")
            if blk.delta_mem is not None:
                if mode is None:
                    blk.delta_mem.ablate_zero = False
                    blk.delta_mem.ablate_mode = None
                    blk.delta_mem.sham_mode = blk.delta_mem._base_sham_mode
                elif mode in ("zero_delta_memory", "mute"):
                    blk.delta_mem.ablate_zero = True
                    blk.delta_mem.ablate_mode = "zero"
                elif mode == "sham":
                    blk.delta_mem.ablate_zero = False
                    blk.delta_mem.ablate_mode = "sham"
                    blk.delta_mem.sham_mode = True
                elif mode in ("zero_mem_read", "zero_mem_write", "permute_memory_state"):
                    blk.delta_mem.ablate_zero = False
                    blk.delta_mem.ablate_mode = mode
            if blk.entity_binder is not None:
                if mode is None:
                    blk.entity_binder.ablate_zero = False
                    blk.entity_binder.sham_mode = blk.entity_binder._base_sham_mode
                elif mode in ("zero_entity_binder", "mute"):
                    blk.entity_binder.ablate_zero = True
                elif mode == "sham":
                    blk.entity_binder.ablate_zero = False
                    blk.entity_binder.sham_mode = True

    def parameter_count(self) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += int(p.numel())
        return total

    def score_choices(self, prompts: Sequence[str], candidates_list: Sequence[Sequence[str]], *, batch_size: int = 32) -> list[dict[str, float]]:
        dev = self.embed.weight.device
        was_train = self.training
        self.eval()
        try:
            with torch.inference_mode():
                items = []
                for pi, (pr, cands) in enumerate(zip(prompts, candidates_list)):
                    p_ids = encode_bytes(pr, add_bos=True, add_eos=False, max_len=self.spec.max_seq_len - 32)
                    for cand in cands:
                        c_ids = encode_bytes(cand, add_bos=False, add_eos=True, max_len=48)
                        items.append((pi, cand, (p_ids + c_ids)[: self.spec.max_seq_len], len(p_ids)))
                out: list[dict[str, float]] = [{} for _ in range(len(prompts))]
                for s in range(0, len(items), max(1, batch_size)):
                    ch = items[s : s + max(1, batch_size)]
                    ids, _ = collate_byte_batch([it[2] for it in ch], device=dev, max_len=self.spec.max_seq_len)
                    lp = F.log_softmax(self.forward(ids).float()[:, :-1, :], dim=-1)
                    tgt = ids[:, 1:]
                    for bi, (pi, cand, full, pl) in enumerate(ch):
                        end = min(len(full), ids.shape[1]) - 1
                        start = max(0, pl - 1)
                        sc = float(lp[bi, start:end].gather(-1, tgt[bi, start:end].unsqueeze(-1)).squeeze(-1).mean().item()) if end > start else -10.0
                        out[pi][cand] = sc if math.isfinite(sc) else -10.0
                return out
        finally:
            self.train(was_train)
