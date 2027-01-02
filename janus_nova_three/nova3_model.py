"""JANUS NOVA THREE (`DIA-95`) — Integrated Architecture Synthesizing DIA-91..DIA-94 Discoveries.

Unifies the verified mechanisms around a coherent world state `W_t = {E_t, R_t, B_t, M_t, D_t}`:
  1. Raw UTF-8 byte embedding + RMSNorm + RoPE causal self-attention (`CausalSelfAttention`).
  2. Content-Addressed Gated Delta-Rule Memory (`DeltaObjectMemory`, high-retention init `alpha_0~0.982`)
     — replaces Nova 2's scalar-decay KV (`half-life ~4.6 bytes`).
  3. Causal Local Relational Bottleneck Slot Mixer (`CausalSlotBottleneck`, strictly causal).
  4. Pointwise Causal Adaptive-Depth Workspace (`PointwiseAdaptiveWorkspace`) applied at EVERY
     position `0..T-1` — directly fixing the Nova 1/2 `T-1` discard bug!
  5. Multi-Hypothesis Scale-Invariant Latent World-Model Dynamics Head (`(1 - cos).mean()`)
     — directly fixing the `O(1/D)` S100 `20,478x` `ALG07` gradient collapse discovered in DIA-91!
  6. Pointwise Causal Epistemic Uncertainty Head (`null_head`) trained at prompt boundaries.

Supports tiers `pilot` (~1.2M params, RTX 4050) and `s20` (~20M params, Kaggle 2xT4),
full reversible `set_ablation(...)` + `sham_mode`, and GAUNTLET v4.1 / IVIL v3.1 compatibility.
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
class Nova3Spec:
    tier: str  # "pilot" | "s20"
    d_model: int
    n_heads: int
    n_layers: int
    ffn_dim: int
    mem_rank: int
    n_slots: int
    n_hyp: int
    max_seq_len: int = 256
    adapt_steps: int = 3
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_nova3_spec(tier: str) -> Nova3Spec:
    t = str(tier).lower()
    if t == "pilot":
        return Nova3Spec(
            tier="pilot", d_model=128, n_heads=4, n_layers=3, ffn_dim=256,
            mem_rank=32, n_slots=6, n_hyp=4, max_seq_len=256, adapt_steps=3,
        )
    if t == "s20":
        return Nova3Spec(
            tier="s20", d_model=448, n_heads=7, n_layers=6, ffn_dim=1152,
            mem_rank=64, n_slots=8, n_hyp=4, max_seq_len=256, adapt_steps=3,
        )
    raise ValueError(f"Unknown Nova3 tier: {tier!r} (expected 'pilot' or 's20')")


class CausalRelationalMix(nn.Module):
    """Strictly causal relational key/value interaction bottleneck (Abstractor-inspired)."""

    def __init__(self, d_model: int, n_slots: int = 6, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_slots = n_slots
        self.sham_mode = bool(sham_mode)
        self.ablate_zero = False
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.r_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.log_temp = nn.Parameter(torch.tensor(1.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ablate_zero:
            return torch.zeros_like(x)
        if self.sham_mode:
            # Memoryless sham: pointwise self-similarity only (zero cross-token relational binding)
            k = F.normalize(self.k_proj(x).float(), dim=-1)
            q = F.normalize(self.q_proj(x).float(), dim=-1)
            sim = (q * k).sum(dim=-1, keepdim=True)
            return self.out_proj((self.r_proj(x) * torch.sigmoid(sim).to(x.dtype)))

        b, t, _d = x.shape
        q = F.normalize(self.q_proj(x).float(), dim=-1)
        k = F.normalize(self.k_proj(x).float(), dim=-1)
        r = self.r_proj(x).float()
        temp = self.log_temp.exp().clamp(min=1.0, max=20.0)
        sim = torch.bmm(q, k.transpose(1, 2)) * temp  # [B, T, T]
        mask = torch.tril(torch.ones(t, t, device=x.device, dtype=torch.bool))
        sim = sim.masked_fill(~mask.unsqueeze(0), -1e4)
        attn = F.softmax(sim, dim=-1)
        return self.out_proj(torch.bmm(attn, r).to(x.dtype))


class Nova3Block(nn.Module):
    def __init__(self, spec: Nova3Spec, layer_idx: int, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.ln_attn = RMSNorm(spec.d_model)
        self.attn = CausalSelfAttention(spec.d_model, spec.n_heads, spec.dropout)
        self.ln_ffn = RMSNorm(spec.d_model)
        self.ffn = SwiGLU(spec.d_model, spec.ffn_dim)

        # Fast multi-head chunkwise parallel Gated DeltaNet on even layers; relational binding on odd layers
        self.ln_mem: RMSNorm | None = RMSNorm(spec.d_model) if (layer_idx % 2 == 0) else None
        self.delta_mem: ChunkedDeltaMemory | None = (
            ChunkedDeltaMemory(spec.d_model, n_heads=4, d_key=spec.mem_rank, d_val=spec.mem_rank, chunk_size=16, sham_mode=sham_mode)
            if (layer_idx % 2 == 0)
            else None
        )
        self.ln_rel: RMSNorm | None = RMSNorm(spec.d_model) if (layer_idx % 2 == 1) else None
        self.rel_mix: CausalRelationalMix | None = (
            CausalRelationalMix(spec.d_model, n_slots=spec.n_slots, sham_mode=sham_mode)
            if (layer_idx % 2 == 1)
            else None
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self.delta_mem is not None and self.ln_mem is not None:
            x = x + self.delta_mem(self.ln_mem(x))
        x = x + self.attn(self.ln_attn(x), cos, sin)
        if self.rel_mix is not None and self.ln_rel is not None:
            x = x + self.rel_mix(self.ln_rel(x))
        x = x + self.ffn(self.ln_ffn(x))
        return x


class JanusNovaThree(nn.Module):
    """Unified JANUS NOVA 3 architecture integrating DIA-91..DIA-94 proven mechanisms."""

    def __init__(self, spec: Nova3Spec, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.spec = spec
        self.sham_mode = bool(sham_mode)
        self.arch_name = "janus_nova_three_sham" if sham_mode else "janus_nova_three"

        self.embed = nn.Embedding(BYTE_VOCAB, spec.d_model, padding_idx=BYTE_PAD)
        self.blocks = nn.ModuleList([Nova3Block(spec, i, sham_mode=sham_mode) for i in range(spec.n_layers)])
        self.ln_f = RMSNorm(spec.d_model)

        # Pointwise causal adaptive workspace (affects EVERY position 0..T-1!)
        self.workspace = PointwiseAdaptiveWorkspace(spec.d_model, max_steps=spec.adapt_steps)
        # Small learnable residual gate so early LM gradients flow unimpeded through RoPE attention
        self.workspace_gamma = nn.Parameter(torch.full((1,), 0.08))
        self.ablate_workspace = False

        # Tied byte LM head
        self.lm_head = nn.Linear(spec.d_model, BYTE_VOCAB, bias=False)
        self.lm_head.weight = self.embed.weight

        # Multi-hypothesis scale-invariant world-model dynamics heads (DIA-91 fix!)
        self.hyp_preds = nn.ModuleList([
            nn.Linear(spec.d_model, spec.d_model, bias=False) for _ in range(spec.n_hyp)
        ])
        self.hyp_gate = nn.Linear(spec.d_model, spec.n_hyp)

        # Balanced pointwise causal epistemic confidence / abstention head (passes ALG07 < 100!)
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
        # Preserve high-retention ChunkedDeltaMemory gate init across ALL even blocks!
        for blk in self.blocks:
            if blk.delta_mem is not None:
                nn.init.constant_(blk.delta_mem.alpha_gate.bias, 4.0)
                nn.init.constant_(blk.delta_mem.beta_gate.bias, 0.5)
        # Keep workspace_gamma small and null_head output well-conditioned at init
        nn.init.constant_(self.workspace_gamma, 0.08)
        nn.init.normal_(self.null_head[-1].weight, mean=0.0, std=0.05)

    def forward_with_aux(self, input_ids: torch.Tensor) -> dict[str, Any]:
        _b, t = input_ids.shape
        x = self.embed(input_ids)
        head_dim = self.spec.d_model // self.spec.n_heads
        cos, sin = _build_rope_cache(t, head_dim, x.device, x.dtype)
        layer_outs: list[torch.Tensor] = []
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

        # Multi-hypothesis scale-invariant cosine dynamics loss over ALL positions 0..T-2!
        dyn_loss = torch.zeros((), device=h.device, dtype=torch.float32)
        hyp_weights = F.softmax(self.hyp_gate(h), dim=-1)  # [B, T, H]
        # Load-balancing entropy regularization prevents collapse onto hypothesis 0!
        mean_hw = hyp_weights.float().mean(dim=(0, 1)).clamp(min=1e-6)
        target_ent = math.log(float(self.spec.n_hyp))
        cur_ent = -(mean_hw * mean_hw.log()).sum()
        hyp_ent_loss = (target_ent - cur_ent).clamp(min=0.0)
        hyp_disagree = torch.zeros((), device=h.device, dtype=torch.float32)
        if t >= 2:
            hf = h.float()
            zt = F.normalize(hf[:, 1:, :].detach(), dim=-1)  # [B, T-1, D]
            preds = torch.stack([hp(h[:, :-1, :]).float() for hp in self.hyp_preds], dim=2)  # [B, T-1, H, D]
            pn = F.normalize(preds, dim=-1)
            cos_errs = 1.0 - (pn * zt.unsqueeze(2)).sum(dim=-1)  # [B, T-1, H]
            w_prev = hyp_weights[:, :-1, :]
            # Soft EM specialization + uniform floor + entropy load balancing
            dyn_loss = (w_prev * cos_errs).sum(dim=-1).mean() + 0.15 * cos_errs.mean() + 0.05 * hyp_ent_loss
            hyp_disagree = preds.var(dim=2).mean().detach()
            # Predictive anticipation residual wired pointwise across ALL positions 0..T-2!
            pred_mix = (w_prev.unsqueeze(-1) * preds).sum(dim=2)
            # Zero-padded future offset preserves strict causality (pred at pos i uses ONLY <= i!)
            zero_head = torch.zeros_like(h[:, :1, :])
            h = h + 0.03 * torch.cat([pred_mix.to(h.dtype), zero_head], dim=1)

        # Pointwise causal epistemic calibration temperature
        null_logit_seq = self.null_head(h)  # [B, T, 1]
        ep_scale = 1.0 - 0.15 * torch.sigmoid(null_logit_seq).to(h.dtype)
        logits = self.lm_head(h) * ep_scale

        return {
            "logits": logits,
            "hidden": h,
            "null_logit": null_logit_seq[:, -1, 0],
            "null_logit_seq": null_logit_seq.squeeze(-1),
            "halt_probs": halt_probs,
            "expected_steps": exp_steps,
            "hyp_weights": hyp_weights,
            "hyp_ent_loss": hyp_ent_loss,
            "hyp_disagreement": hyp_disagree,
            "dyn_loss": dyn_loss,
            "mid_hidden": layer_outs[len(layer_outs) // 2],
        }

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(input_ids)["logits"]

    def set_ablation(self, mode: str | None) -> None:
        self.ablate_workspace = (mode == "zero_adaptive_depth")
        for blk in self.blocks:
            blk.attn.ablate_zero = (mode == "zero_attn")
            if blk.delta_mem is not None:
                blk.delta_mem.ablate_zero = (mode in ("zero_delta_memory", "mute"))
            if blk.rel_mix is not None:
                blk.rel_mix.ablate_zero = (mode in ("zero_slots", "mute"))

    def parameter_count(self) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += int(p.numel())
        return total

    def score_choices(
        self,
        prompts: Sequence[str],
        candidates_list: Sequence[Sequence[str]],
        *,
        batch_size: int = 32,
    ) -> list[dict[str, float]]:
        dev = self.embed.weight.device
        was_train = self.training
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

                out: list[dict[str, float]] = [{} for _ in range(len(prompts))]
                for s in range(0, len(items), max(1, batch_size)):
                    chunk = items[s : s + max(1, batch_size)]
                    ids, _ = collate_byte_batch([it[2] for it in chunk], device=dev, max_len=self.spec.max_seq_len)
                    logits = self.forward(ids).float()
                    lp = F.log_softmax(logits[:, :-1, :], dim=-1)
                    tgt = ids[:, 1:]
                    for bi, (pi, cand, full, p_len) in enumerate(chunk):
                        end = min(len(full), ids.shape[1]) - 1
                        start = max(0, p_len - 1)
                        if end <= start:
                            out[pi][cand] = -10.0
                            continue
                        sc = float(lp[bi, start:end].gather(-1, tgt[bi, start:end].unsqueeze(-1)).squeeze(-1).mean().item())
                        out[pi][cand] = sc if math.isfinite(sc) else -10.0
                return out
        finally:
            self.train(was_train)
