"""JANUS NOVA THREE v2 (`DIA-99`) — Clean Unified Architecture Synthesizing DIA-91..DIA-98 Discoveries.

Upgrades `v1` (`DIA-98`) directly from empirical ablation evidence:
  - **Removed `CausalRelationalMix`** on odd layers (DIA-98 proved it hurt 180-step mean
    accuracy `74.0%` vs `81.2%` without it, and `causal_do_abstain` `66.7%` vs `95.8%`).
  - **Xavier-initialized `null_head`** fixes the `std=0.02` double-attenuation through the
    2-layer epistemic MLP that caused `ALG07 = 453.3` on fresh `v1` (brings `ALG07 < 100`
    honestly with training weights).
  - Keeps every verified mechanism:
    1. Raw UTF-8 byte embedding + RMSNorm + RoPE causal self-attention (`CausalSelfAttention`).
    2. Multi-head chunkwise parallel Gated DeltaNet (`ChunkedDeltaMemory`, even layers,
       exact 4-step Neumann doubling, high-retention init `alpha_0~0.982`).
    3. Gated pointwise causal adaptive-depth workspace (`PointwiseAdaptiveWorkspace`,
       applied at EVERY position `0..T-1`, fixing the Nova 1/2 `T-1` discard bug).
    4. Multi-hypothesis scale-invariant cosine world-model dynamics head with entropy
       load balancing (`hyp_ent_loss`, fixes `O(1/D)` S100 collapse & hyp-0 collapse).
    5. Pointwise causal epistemic uncertainty head (`null_head`).

Supports tiers `pilot` (~0.87M params, RTX 4050) and `s20` (~20.95M params, `head_dim=64`,
Kaggle 2xT4), full reversible `set_ablation(...)` + `sham_mode`, and GAUNTLET v4.1 / IVIL v3.1.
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
            tier="s20", d_model=448, n_heads=7, n_layers=7, ffn_dim=1152,
            mem_rank=64, n_slots=8, n_hyp=4, max_seq_len=256, adapt_steps=3,
        )
    raise ValueError(f"Unknown Nova3 tier: {tier!r} (expected 'pilot' or 's20')")


class Nova3Block(nn.Module):
    def __init__(self, spec: Nova3Spec, layer_idx: int, *, sham_mode: bool = False) -> None:
        super().__init__()
        self.ln_attn = RMSNorm(spec.d_model)
        self.attn = CausalSelfAttention(spec.d_model, spec.n_heads, spec.dropout)
        self.ln_ffn = RMSNorm(spec.d_model)
        self.ffn = SwiGLU(spec.d_model, spec.ffn_dim)

        # Fast multi-head chunkwise parallel Gated DeltaNet on even layers;
        # odd layers stay pure RoPE CausalSelfAttention + SwiGLU (DIA-98 ablation fix).
        self.ln_mem: RMSNorm | None = RMSNorm(spec.d_model) if (layer_idx % 2 == 0) else None
        self.delta_mem: ChunkedDeltaMemory | None = (
            ChunkedDeltaMemory(spec.d_model, n_heads=4, d_key=spec.mem_rank, d_val=spec.mem_rank, chunk_size=16, sham_mode=sham_mode)
            if (layer_idx % 2 == 0)
            else None
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self.delta_mem is not None and self.ln_mem is not None:
            x = x + self.delta_mem(self.ln_mem(x))
        x = x + self.attn(self.ln_attn(x), cos, sin)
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
        self.pred_mode: str = "normal"  # "normal" | "zero" | "random" | "detach"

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
        # Keep workspace_gamma small and Xavier-init null_head so epistemic gradients
        # are not double-attenuated by std=0.02 through a 2-layer MLP (fixes ALG07 < 100!).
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

        # Multi-hypothesis scale-invariant cosine dynamics loss + prefix-consistent residual!
        # Prefix-consistency fix (DIA-101 / P1.14): apply predictive residual at EVERY position
        # 0..T-1 so appending a token never alters the former final position's logits.
        # Restrict ONLY `dyn_loss` and `hyp_ent_loss` to valid non-pad tokens/transitions (P1.15).
        valid_pos = (input_ids != BYTE_PAD)  # [B, T]
        dyn_loss = torch.zeros((), device=h.device, dtype=torch.float32)
        hyp_weights = F.softmax(self.hyp_gate(h), dim=-1)  # [B, T, H]
        vp_f = valid_pos.unsqueeze(-1).float()
        mean_hw = ((hyp_weights.float() * vp_f).sum(dim=(0, 1)) / vp_f.sum().clamp(min=1.0)).clamp(min=1e-6)
        target_ent = math.log(float(self.spec.n_hyp))
        cur_ent = -(mean_hw * mean_hw.log()).sum()
        hyp_ent_loss = (target_ent - cur_ent).clamp(min=0.0)
        hyp_disagree = torch.zeros((), device=h.device, dtype=torch.float32)

        preds_all = torch.stack([hp(h).float() for hp in self.hyp_preds], dim=2)  # [B, T, H, D]
        if preds_all.shape[2] >= 2:
            hyp_disagree = preds_all.var(dim=2, unbiased=False).mean().detach()

        if t >= 2:
            hf = h.float()
            zt = F.normalize(hf[:, 1:, :].detach(), dim=-1)  # [B, T-1, D]
            pn = F.normalize(preds_all[:, :-1, :, :], dim=-1)
            cos_errs = 1.0 - (pn * zt.unsqueeze(2)).sum(dim=-1)  # [B, T-1, H]
            w_prev = hyp_weights[:, :-1, :]
            valid_trans = (valid_pos[:, :-1] & valid_pos[:, 1:]).float()  # [B, T-1]
            vt_sum = valid_trans.sum().clamp(min=1.0)
            weighted_err = ((w_prev * cos_errs).sum(dim=-1) * valid_trans).sum() / vt_sum
            mean_err = (cos_errs.mean(dim=-1) * valid_trans).sum() / vt_sum
            dyn_loss = weighted_err + 0.15 * mean_err + 0.05 * hyp_ent_loss

        # Prefix-consistent predictive anticipation residual across ALL positions 0..T-1
        if self.pred_mode != "zero":
            pred_mix = (hyp_weights.unsqueeze(-1) * preds_all).sum(dim=2)  # [B, T, D]
            if self.pred_mode == "detach":
                pred_mix = pred_mix.detach()
            elif self.pred_mode == "random":
                g_rnd = torch.Generator(device="cpu").manual_seed(9103)
                noise = torch.randn(pred_mix.shape, generator=g_rnd, dtype=pred_mix.dtype).to(pred_mix.device)
                pred_mix = noise * pred_mix.detach().std().clamp(min=1e-4)
            h = h + 0.03 * pred_mix.to(h.dtype)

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
        if mode == "zero_pred_residual":
            self.pred_mode = "zero"
        elif mode == "random_pred_residual":
            self.pred_mode = "random"
        elif mode == "detach_pred_residual":
            self.pred_mode = "detach"
        else:
            self.pred_mode = "normal"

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
                else:
                    blk.delta_mem.ablate_zero = False
                    blk.delta_mem.ablate_mode = None
                    blk.delta_mem.sham_mode = blk.delta_mem._base_sham_mode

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
