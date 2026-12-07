"""X8 HEXCORE-enhanced Elendril architectures (tiny / S20 / S50) with C4-01 causal switches."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import UTF8
from experiments.x7.models import X7_ARCHITECTURES, build_x7_backbone_spec
from experiments.x7b.models import X7BCognitiveModel
from experiments.x8.hexcore import (
    DecoupledCompetenceRouter,
    GSNPExpandableDSRLayer,
    HexCoreStateExecutor,
    VerifierResidualStoppingController,
)

X8_ORIGINAL_ARCHITECTURES: tuple[str, ...] = (
    "Base",
    "P-Ref+",
    "C-READ+",
    "C-REL+",
    "C-DEPTH+",
    "C-OP+",
    "C-MEM+",
)

X8_HEXCORE_ARCHITECTURES: tuple[str, ...] = (
    "H-Ref+",
    "H-Ref+-Sham",
    "H-READ+",
    "H-REL+",
    "H-MEM+",
    "H-INT+",
)

X8_ALL_ARCHITECTURES: tuple[str, ...] = X8_ORIGINAL_ARCHITECTURES + X8_HEXCORE_ARCHITECTURES

_HEXCORE_BASE_MAP = {
    "H-Ref+": "P-Ref+",
    "H-Ref+-Sham": "P-Ref+",
    "H-READ+": "C-READ+",
    "H-REL+": "C-REL+",
    "H-MEM+": "C-MEM+",
    "H-INT+": "P-Ref+",
}


class X8HexCoreCognitiveModel(X7BCognitiveModel):
    """Elendril cognitive backbone deeply integrated with HEXCORE transport, N07 routing,
    N09 expandable DSR memory, and D04 grounded stopping — all flowing into log_p_unified.
    """

    def __init__(
        self,
        architecture: str,
        scale: str = "S20",
        *,
        seed: int = 7,
    ) -> None:
        if architecture not in X8_HEXCORE_ARCHITECTURES:
            raise ValueError(f"Unsupported X8 HEXCORE architecture: {architecture}")
        base_arch = _HEXCORE_BASE_MAP[architecture]
        super().__init__(base_arch, build_x7_backbone_spec(scale), seed=seed)

        self.x8_architecture = architecture
        self.x8_scale = str(scale)
        self.is_sham = architecture == "H-Ref+-Sham"

        # Compact state dimension scaled cleanly so overhead stays well-bounded at S20/S50
        state_dim = 8 if str(scale).lower() in ("tiny", "canary") else 16
        num_ops = 4 if str(scale).lower() in ("tiny", "canary") else 8

        self.hexcore_executor = HexCoreStateExecutor(
            self.d_model,
            self.vocab_size,
            state_dim=state_dim,
            num_ops=num_ops,
            sham=self.is_sham,
        )
        self.hexcore_router = DecoupledCompetenceRouter(self.d_model)
        self.stopping_controller = VerifierResidualStoppingController(hidden_dim=16)

        # Optional N09 GSNPExpandableDSRLayer for continual retention (H-MEM+ & H-INT+)
        self.use_dsr = architecture in ("H-MEM+", "H-INT+")
        if self.use_dsr:
            dsr_in = min(32, self.d_model)
            self.dsr_proj_in = nn.Linear(self.d_model, dsr_in, bias=False)
            self.dsr_layer = GSNPExpandableDSRLayer(
                in_features=dsr_in,
                hidden_features=max(16, dsr_in),
                out_features=self.vocab_size,
                expand_width=max(8, dsr_in // 2),
            )
        else:
            self.dsr_proj_in = None
            self.dsr_layer = None

        # Optional tied evidence read for H-INT+
        self.use_binding_read = architecture == "H-INT+"
        if self.use_binding_read:
            rank = max(8, self.d_model // 8)
            self.x8_bind_q = nn.Linear(self.d_model, rank, bias=False)
            self.x8_bind_k = nn.Linear(self.d_model, rank, bias=False)
            self.x8_bind_v = nn.Linear(self.d_model, rank, bias=False)
            self.x8_bind_out = nn.Linear(rank, self.d_model, bias=False)
        else:
            self.x8_bind_q = None
            self.x8_bind_k = None
            self.x8_bind_v = None
            self.x8_bind_out = None

        # C4-01 causal ablation switches
        self._ablate_state_transport = False
        self._ablate_attention = False
        self._invert_router = False
        self._disable_contractive = False
        self._disable_dsr = False
        self._disable_stopping = False
        self._force_alpha: float | None = None
        self._use_parallel_scan = True

    @contextmanager
    def ablate_mechanism(self, mode: str = "disable_state_transport"):
        """Zero-required-arg C4-01 causal ablation switch (Palantiri Gate 4 compatible)."""
        if mode == "disable_state_transport":
            prev = self._ablate_state_transport
            self._ablate_state_transport = True
            try:
                yield
            finally:
                self._ablate_state_transport = prev
            return
        if mode == "disable_attention":
            prev = self._ablate_attention
            self._ablate_attention = True
            try:
                yield
            finally:
                self._ablate_attention = prev
            return
        if mode == "invert_router":
            prev = self._invert_router
            self._invert_router = True
            try:
                yield
            finally:
                self._invert_router = prev
            return
        if mode == "disable_contractive":
            prev = self._disable_contractive
            self._disable_contractive = True
            try:
                yield
            finally:
                self._disable_contractive = prev
            return
        if mode == "disable_dsr":
            prev = self._disable_dsr
            self._disable_dsr = True
            try:
                yield
            finally:
                self._disable_dsr = prev
            return
        if mode == "disable_stopping":
            prev = self._disable_stopping
            self._disable_stopping = True
            try:
                yield
            finally:
                self._disable_stopping = prev
            return
        with super().ablate_mechanism(mode):
            yield

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        prompt_end_positions: torch.Tensor | None = None,
        action_positions: torch.Tensor | None = None,
        structural_residual: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        out = super().forward(
            token_ids,
            positions,
            attention_mask,
            prompt_end_positions=prompt_end_positions,
            action_positions=action_positions,
            **kwargs,
        )
        bsz, seq_len = token_ids.shape
        end = prompt_end_positions if prompt_end_positions is not None else action_positions
        if end is None:
            end = token_ids.ne(UTF8.pad_id).sum(dim=1).clamp_min(1) - 1

        dev_type = "cuda" if token_ids.device.type == "cuda" else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            emb = F.layer_norm(self.core.embedding(token_ids).float(), (self.d_model,))
            dec_h = out["decision_hidden"].float()
            # Combine token embeddings with broadcast decision state for contextual execution
            hidden_seq = emb + 0.25 * dec_h.unsqueeze(1)

            if self.use_binding_read and self.x8_bind_q is not None:
                idx = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
                visible = (idx <= end.unsqueeze(1)) & token_ids.ne(UTF8.pad_id)
                q = self.x8_bind_q(hidden_seq)
                k = self.x8_bind_k(emb)
                v = self.x8_bind_v(emb)
                attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(k.shape[-1])
                attn_scores = attn_scores.masked_fill(~visible.unsqueeze(1), -1e9)
                read = attn_scores.softmax(dim=-1) @ v
                hidden_seq = hidden_seq + 0.2 * torch.tanh(self.x8_bind_out(read))

            exec_out = self.hexcore_executor(
                hidden_seq,
                use_parallel_scan=self._use_parallel_scan,
                contractive=not self._disable_contractive,
            )
            z_lang = out["log_p_unified"].float()
            z_state = exec_out["z_state"].float()

            dsr_feats = None
            if self.use_dsr and self.dsr_layer is not None and self.dsr_proj_in is not None:
                dsr_feats = torch.tanh(self.dsr_proj_in(dec_h))
                if not self._disable_dsr:
                    dsr_delta = self.dsr_layer(dsr_feats).unsqueeze(1)
                    z_state = z_state + 0.25 * dsr_delta

            # Route through N07 DecoupledCompetenceRouter into unified output distribution
            z_mix, alpha = self.hexcore_router(
                hidden_seq,
                z_lang,
                z_state,
                disable_attention=self._ablate_attention,
                disable_state_transport=self._ablate_state_transport,
                invert_router=self._invert_router,
                force_alpha=self._force_alpha,
            )

            log_p = F.log_softmax(z_mix, dim=-1)
            p = log_p.exp().clamp_min(1e-12)
            p = p / p.sum(dim=-1, keepdim=True)
            log_p = torch.log(p)

            # Compute grounded stopping logit at prompt end (public features only)
            end_probs = p[torch.arange(bsz, device=token_ids.device), end]
            top2 = torch.topk(end_probs, k=min(2, end_probs.shape[-1]), dim=-1).values
            top1_p = top2[:, 0]
            margin = top2[:, 0] - (top2[:, 1] if top2.shape[-1] > 1 else 0.0)
            norm_ent = -(end_probs * end_probs.clamp_min(1e-12).log()).sum(dim=-1) / math.log(
                max(2, end_probs.shape[-1])
            )
            if structural_residual is None:
                # Default to neutral structural residual during teacher-forced forward pass
                struct_res = torch.zeros_like(top1_p)
            else:
                struct_res = structural_residual.float().to(top1_p.device)
            if self._disable_stopping:
                halt_logit = torch.zeros_like(top1_p)
            else:
                halt_logit = self.stopping_controller(struct_res, top1_p, margin, norm_ent)

        out["p_unified"] = p
        out["log_p_unified"] = log_p
        out["logits"] = log_p
        out["action_logits"] = F.log_softmax(
            log_p[torch.arange(bsz, device=token_ids.device), end][:, self._compat_byte_ids],
            dim=-1,
        )
        out["z_lang"] = z_lang
        out["z_state"] = z_state
        out["router_alpha"] = alpha
        out["closure_loss"] = exec_out["closure_loss"]
        out["halt_logit"] = halt_logit
        out["dsr_features"] = dsr_feats
        out["telemetry"]["x8_architecture"] = self.x8_architecture
        out["telemetry"]["x8_alpha_mean"] = float(alpha.detach().mean().item())
        out["telemetry"]["x8_frac_alpha_lt_005"] = float((alpha.detach() < 0.05).float().mean().item())
        return out


def build_x8_model(
    architecture: str,
    scale: str = "S20",
    *,
    seed: int = 7,
) -> nn.Module:
    """Factory constructing either original Elendril X7B models or HEXCORE-enhanced X8 models."""
    if architecture in X8_HEXCORE_ARCHITECTURES:
        return X8HexCoreCognitiveModel(architecture, scale=scale, seed=seed)
    if architecture in X7_ARCHITECTURES:
        return X7BCognitiveModel(architecture, build_x7_backbone_spec(scale), seed=seed)
    raise ValueError(f"Unknown X8 architecture: {architecture!r}")


def parameter_parity_report(scale: str = "tiny") -> dict[str, Any]:
    """Verify H-Ref+ vs H-Ref+-Sham parameter parity and backbone overhead."""
    base = build_x8_model("P-Ref+", scale=scale, seed=7)
    hex_ref = build_x8_model("H-Ref+", scale=scale, seed=7)
    hex_sham = build_x8_model("H-Ref+-Sham", scale=scale, seed=7)
    p_base = sum(p.numel() for p in base.parameters())
    p_hex = sum(p.numel() for p in hex_ref.parameters())
    p_sham = sum(p.numel() for p in hex_sham.parameters())
    sham_delta = abs(p_hex - p_sham) / max(1, p_hex)
    overhead = (p_hex - p_base) / max(1, p_base)
    return {
        "scale": scale,
        "p_ref_params": p_base,
        "h_ref_params": p_hex,
        "h_ref_sham_params": p_sham,
        "sham_parity_delta": sham_delta,
        "hexcore_overhead_ratio": overhead,
        "sham_parity_ok": sham_delta <= 0.02,
    }
