"""V8-X9 neural architectures (tiny / S9 / S20 / S50) integrating HEXCORE D01-D19 and X9-ELMOL."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import decode_generated_bytes
from experiments.x7.models import X7_ARCHITECTURES, build_x7_backbone_spec
from experiments.x7b.models import X7BCognitiveModel
from experiments.x9.donors import (
    ContractiveOperatorBank,
    ExecutedMetacognitiveController,
    HexCoreStateExecutor,
    LayerwiseCSBGSNPAdapter,
    ProjectiveDeltaTombstoneMemoryModule,
    RecencySinkMemoryModule,
    ResidualCompetenceRouter,
    SpectralFunctionPreservingExpander,
    compute_public_structural_residual,
    endomorphic_closure_loss,
)
from v5_contracts.model_spec import ModelSpec

X9_ORIGINAL_ARCHITECTURES: tuple[str, ...] = (
    "Base",
    "P-Ref+",
    "C-READ+",
    "C-REL+",
    "C-MEM+",
)

X9_NEW_ARCHITECTURES: tuple[str, ...] = (
    "X9-S9-Ref",
    "X9-N07v5",
    "X9-N07v5-Sham",
    "X9-N08v5",
    "X9-PDTAM",
    "X9-RecencySink",
    "X9-CSB-GSNP",
    "X9-SFPE",
    "X9-Metacog",
    "X9-AdaptiveDepth",
    "X9-ELMOL",
    "X9-ELMOL-Sham",
    "X9-Triplet",
)

X9_ALL_ARCHITECTURES: tuple[str, ...] = X9_ORIGINAL_ARCHITECTURES + X9_NEW_ARCHITECTURES

_X9_BASE_MAP = {
    "X9-S9-Ref": "P-Ref+",
    "X9-N07v5": "P-Ref+",
    "X9-N07v5-Sham": "P-Ref+",
    "X9-N08v5": "P-Ref+",
    "X9-PDTAM": "C-MEM+",
    "X9-RecencySink": "C-MEM+",
    "X9-CSB-GSNP": "C-MEM+",
    "X9-SFPE": "P-Ref+",
    "X9-Metacog": "P-Ref+",
    "X9-AdaptiveDepth": "C-DEPTH+",
    "X9-ELMOL": "P-Ref+",
    "X9-ELMOL-Sham": "P-Ref+",
    "X9-Triplet": "P-Ref+",
}


def build_x9_backbone_spec(scale: str = "S9") -> ModelSpec:
    """Build tiny, S9 (~9.1M exploratory), S20 (~20M), or S50 (~50M) Elendril specs."""
    key = str(scale).strip().lower()
    if key in ("tiny", "canary"):
        return build_x7_backbone_spec("tiny")
    if key == "s9":
        # 5 blocks x 384 width (6 heads / 3 kv_heads / 64 head_dim, 1152 gated FFN) -> ~9.1M params
        return replace(
            build_x7_backbone_spec("S20"),
            width=384,
            layers=5,
            query_heads=6,
            kv_heads=3,
            head_dimension=64,
            ffn_width=1152,
            context_length=640,
        )
    if key in ("s20", "s50"):
        return build_x7_backbone_spec(scale)
    raise ValueError(f"Unsupported X9 scale {scale!r}; expected tiny, S9, S20, or S50")


class _ModularOperatorLibrary(nn.Module):
    """Invented A18 component: cosine-key addressable modular operator library + adaptive refinement."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        *,
        num_ops: int = 12,
        op_dim: int = 16,
        max_refine_steps: int = 3,
        sham: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.num_ops = int(num_ops)
        self.op_dim = int(op_dim)
        self.max_refine_steps = int(max_refine_steps)
        self.sham = bool(sham)

        self.key_query = nn.Linear(self.d_model, self.op_dim, bias=False)
        self.op_keys = nn.Parameter(torch.randn(self.num_ops, self.op_dim) * 0.1)
        self.op_bank = ContractiveOperatorBank(self.num_ops, self.op_dim, geometry="polar_l2")
        self.state_in = nn.Linear(self.d_model, self.op_dim, bias=False)
        self.step_gate = nn.Linear(self.d_model + self.op_dim, 1)
        self.state_to_delta = nn.Linear(self.op_dim, self.vocab_size, bias=False)
        nn.init.normal_(self.state_to_delta.weight, mean=0.0, std=0.02)

    def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        dev_type = "cuda" if hidden.device.type == "cuda" else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            hf = hidden.float()
            q = F.normalize(self.key_query(hf), p=2, dim=-1, eps=1e-6)  # [B, T, D_op]
            k = F.normalize(self.op_keys.float(), p=2, dim=-1, eps=1e-6)  # [K, D_op]
            sim = (q @ k.T) * math.sqrt(self.op_dim)
            op_probs = F.softmax(sim, dim=-1)  # [B, T, K]

            if self.sham:
                # Parameter-matched sham: destroy modular composition & cosine key retrieval
                rolled = torch.roll(hf, shifts=1, dims=1)
                st = torch.tanh(self.state_in(rolled))
                delta = self.state_to_delta(st)
                return {
                    "delta_logits": delta,
                    "op_probs": op_probs,
                    "effective_depth": torch.ones_like(op_probs[..., 0]),
                }

            ops, bias = self.op_bank.operators(contractive=True)  # [K, D_op, D_op]
            A_tok = torch.einsum("btk,kij->btij", op_probs, ops)
            b_tok = torch.einsum("btk,ki->bti", op_probs, bias)
            st = torch.tanh(self.state_in(hf))

            halt_probs_acc = torch.zeros_like(op_probs[..., 0])
            depth_used = torch.ones_like(op_probs[..., 0])
            for step_i in range(self.max_refine_steps):
                st_next = torch.einsum("btij,btj->bti", A_tok, st) + 0.25 * b_tok
                g = torch.sigmoid(self.step_gate(torch.cat([hf, st_next], dim=-1))).squeeze(-1)
                if step_i > 0:
                    st = st + g.unsqueeze(-1) * (st_next - st)
                    depth_used = depth_used + (1.0 - halt_probs_acc.clamp(0.0, 1.0)) * g
                else:
                    st = st_next
                halt_probs_acc = halt_probs_acc + (1.0 - g)

            delta = self.state_to_delta(st)
            return {
                "delta_logits": delta,
                "op_probs": op_probs,
                "effective_depth": depth_used,
            }


class X9CognitiveModel(X7BCognitiveModel):
    """Unified X9 model integrating D01-D19 mechanisms & ELMOL into Elendril's log_p_unified."""

    def __init__(
        self,
        architecture: str,
        scale: str = "S9",
        *,
        seed: int = 7,
    ) -> None:
        if architecture not in X9_NEW_ARCHITECTURES:
            raise ValueError(f"Unsupported X9 new architecture: {architecture!r}")
        base_arch = _X9_BASE_MAP[architecture]
        super().__init__(base_arch, build_x9_backbone_spec(scale), seed=seed)

        self.x9_architecture = architecture
        self.x9_scale = str(scale)
        self.is_sham = architecture in ("X9-N07v5-Sham", "X9-ELMOL-Sham")

        s_low = str(scale).lower()
        state_dim = 8 if s_low in ("tiny", "canary") else (12 if s_low == "s9" else 16)
        mem_dim = 8 if s_low in ("tiny", "canary") else 16

        # Mechanism attachments selected cleanly per architecture family
        self.uses_router_v5 = architecture in (
            "X9-N07v5",
            "X9-N07v5-Sham",
            "X9-N08v5",
            "X9-ELMOL",
            "X9-ELMOL-Sham",
            "X9-Triplet",
            "X9-SFPE",
            "X9-Metacog",
            "X9-AdaptiveDepth",
        )
        self.uses_executor = architecture in (
            "X9-N07v5",
            "X9-N07v5-Sham",
            "X9-N08v5",
            "X9-SFPE",
            "X9-Metacog",
            "X9-AdaptiveDepth",
            "X9-Triplet",
        )
        self.uses_pdtam = architecture in ("X9-PDTAM", "X9-Triplet")
        self.uses_recency_sink = architecture == "X9-RecencySink"
        self.uses_layerwise_csb = architecture == "X9-CSB-GSNP"
        self.uses_sfpe = architecture == "X9-SFPE"
        self.uses_elmol = architecture in ("X9-ELMOL", "X9-ELMOL-Sham", "X9-Triplet")

        self.router_v5 = ResidualCompetenceRouter(self.d_model) if self.uses_router_v5 else None
        self.executor = (
            HexCoreStateExecutor(
                self.d_model,
                self.vocab_size,
                state_dim=state_dim,
                num_ops=8 if s_low not in ("tiny", "canary") else 4,
                sham=(architecture == "X9-N07v5-Sham"),
            )
            if self.uses_executor
            else None
        )
        self.pdtam = (
            ProjectiveDeltaTombstoneMemoryModule(self.d_model, mem_dim=mem_dim)
            if self.uses_pdtam
            else None
        )
        self.mem_to_logits = (
            nn.Linear(self.d_model, self.vocab_size, bias=False)
            if (self.uses_pdtam or self.uses_recency_sink or self.uses_layerwise_csb)
            else None
        )
        self.recency_sink = (
            RecencySinkMemoryModule(self.d_model, mem_dim=mem_dim)
            if self.uses_recency_sink
            else None
        )
        self.csb_adapters = (
            nn.ModuleList(
                [LayerwiseCSBGSNPAdapter(self.d_model, rank=6) for _ in range(len(self.core.blocks))]
            )
            if self.uses_layerwise_csb
            else None
        )
        self.sfpe = SpectralFunctionPreservingExpander(self.d_model, self.d_model) if self.uses_sfpe else None
        self.elmol = (
            _ModularOperatorLibrary(
                self.d_model,
                self.vocab_size,
                num_ops=12 if s_low not in ("tiny", "canary") else 6,
                op_dim=state_dim,
                max_refine_steps=3,
                sham=(architecture == "X9-ELMOL-Sham"),
            )
            if self.uses_elmol
            else None
        )
        self.metacog = ExecutedMetacognitiveController()

        # C4-01 Causal Intervention Switches
        self._ablate_state_transport = False
        self._ablate_attention = False
        self._invert_router = False
        self._ablate_memory = False
        self._ablate_elmol = False
        self._force_alpha: float | None = None

    @contextmanager
    def ablate_mechanism(self, mode: str = "disable_state_transport"):
        """Zero-required-arg C4-01 causal intervention switch."""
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
        if mode == "disable_memory":
            prev = self._ablate_memory
            self._ablate_memory = True
            try:
                yield
            finally:
                self._ablate_memory = prev
            return
        if mode == "disable_elmol":
            prev = self._ablate_elmol
            self._ablate_elmol = True
            try:
                yield
            finally:
                self._ablate_elmol = prev
            return
        with super().ablate_mechanism(mode):
            yield

    def get_mechanism_parameters(self) -> dict[str, list[nn.Parameter]]:
        groups: dict[str, list[nn.Parameter]] = {}
        if self.router_v5 is not None:
            groups["router_v5"] = list(self.router_v5.parameters())
        if self.executor is not None:
            groups["executor"] = list(self.executor.parameters())
        if self.pdtam is not None:
            groups["pdtam"] = list(self.pdtam.parameters())
        if self.csb_adapters is not None:
            groups["csb_adapters"] = list(self.csb_adapters.parameters())
        if self.elmol is not None:
            groups["elmol"] = list(self.elmol.parameters())
        return groups

    def get_stopping_controller(self) -> ExecutedMetacognitiveController:
        return self.metacog

    @torch.no_grad()
    def consolidate_continual_task_(self) -> int:
        if self.csb_adapters is None:
            return 0
        count = 0
        for ad in self.csb_adapters:
            count = ad.consolidate_task_()
        return count

    @torch.no_grad()
    def expand_capacity_preserving_(self) -> bool:
        if self.sfpe is None:
            return False
        return self.sfpe.expand_capacity_preserving_()

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        prompt_end_positions: torch.Tensor | None = None,
        action_positions: torch.Tensor | None = None,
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
            hidden_seq = emb + 0.25 * dec_h.unsqueeze(1)

            if self.sfpe is not None:
                hidden_seq = hidden_seq + 0.2 * self.sfpe(hidden_seq)

            if self.csb_adapters is not None:
                # Apply layerwise CSB-GSNP residual modulation anchored per block index
                layer_acc = hidden_seq
                for block_ad in self.csb_adapters:
                    layer_acc = layer_acc + block_ad(hidden_seq)
                hidden_seq = layer_acc

            z_lang = out["log_p_unified"].float()
            delta_state = z_lang.new_zeros(z_lang.shape)
            closure_loss = z_lang.new_zeros(())
            op_probs = None
            eff_depth = None

            if self.executor is not None and not self._ablate_state_transport:
                ex = self.executor(hidden_seq, use_parallel_scan=True, contractive=True)
                delta_state = delta_state + ex["z_state"].float()
                closure_loss = closure_loss + ex["closure_loss"]

            if self.elmol is not None and not self._ablate_elmol and not self._ablate_state_transport:
                eo = self.elmol(hidden_seq)
                delta_state = delta_state + eo["delta_logits"].float()
                op_probs = eo["op_probs"]
                eff_depth = eo["effective_depth"]

            if self.pdtam is not None and self.mem_to_logits is not None and not self._ablate_memory:
                m_out, _ = self.pdtam(hidden_seq)
                delta_state = delta_state + self.mem_to_logits(m_out)
            elif self.recency_sink is not None and self.mem_to_logits is not None and not self._ablate_memory:
                r_out, _ = self.recency_sink(hidden_seq)
                delta_state = delta_state + self.mem_to_logits(r_out)

            if self.csb_adapters is not None and self.mem_to_logits is not None:
                delta_state = delta_state + self.mem_to_logits(hidden_seq - emb)

            if self.router_v5 is not None:
                z_mix, alpha = self.router_v5(
                    hidden_seq,
                    z_lang,
                    delta_state,
                    disable_state_transport=self._ablate_state_transport,
                    disable_attention=self._ablate_attention,
                    invert_router=self._invert_router,
                    force_alpha=self._force_alpha,
                )
            else:
                z_mix = z_lang + (0.0 if self._ablate_state_transport else 0.5 * delta_state)
                alpha = z_lang.new_full((bsz, seq_len, 1), 0.5)

            log_p = F.log_softmax(z_mix, dim=-1)
            p = log_p.exp().clamp_min(1e-12)
            p = p / p.sum(dim=-1, keepdim=True)
            log_p = torch.log(p)

        out["p_unified"] = p
        out["log_p_unified"] = log_p
        out["logits"] = log_p
        out["action_logits"] = F.log_softmax(
            log_p[torch.arange(bsz, device=token_ids.device), end][:, self._compat_byte_ids],
            dim=-1,
        )
        out["z_lang"] = z_lang
        out["delta_state"] = delta_state
        out["router_alpha"] = alpha
        out["closure_loss"] = closure_loss
        out["op_probs"] = op_probs
        out["effective_depth"] = eff_depth
        out["telemetry"]["x9_architecture"] = self.x9_architecture
        out["telemetry"]["x9_alpha_mean"] = float(alpha.detach().mean().item())
        return out

    def generate_bytes_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_bytes_list: Sequence[int] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Lossy 0xB5-safe generation strictly returning list[str] (fixes X8 dict-string bug)."""
        raw = super().generate_bytes_batch(prompts, max_new_bytes_list=max_new_bytes_list, **kwargs)
        cleaned: list[str] = []
        for item in raw:
            if isinstance(item, (bytes, bytearray)):
                cleaned.append(str(decode_generated_bytes(list(item))["text"]))
            elif isinstance(item, Mapping):
                cleaned.append(str(item.get("text", item.get("raw_text", ""))))
            else:
                cleaned.append(str(item))
        return cleaned

    @torch.no_grad()
    def execute_metacognitive_inference(
        self,
        prompt: str,
        *,
        max_steps: int = 3,
        max_new_bytes: int = 24,
    ) -> dict[str, Any]:
        """Actually execute D04-v2 controller actions during inference (zero oracle labels)."""
        trace: list[str] = []
        cur_prompt = prompt
        prediction = ""
        for step_idx in range(max_steps):
            prediction = self.generate_bytes_batch([cur_prompt], max_new_bytes_list=[max_new_bytes])[0]
            struct_res = compute_public_structural_residual(prediction)
            # Compute token entropy / margin on current prompt cleanly without private_gold
            from experiments.x4.models import encode_prompt_and_target_pair
            from v5_model.core import packed_layout

            dev = next(self.parameters()).device
            enc_ids, _, enc_end = encode_prompt_and_target_pair(cur_prompt, "", max_length=self.max_ctx)
            ids = torch.tensor([enc_ids], dtype=torch.long, device=dev)
            pos, mask = packed_layout(torch.zeros_like(ids), torch_module=torch)
            ends = torch.tensor([enc_end], dtype=torch.long, device=dev)
            fwd = self(ids, pos, mask, prompt_end_positions=ends)
            end_p = fwd["p_unified"][0, ends[0]]
            top2 = torch.topk(end_p, k=2).values
            top1_p = float(top2[0].item())
            margin = float((top2[0] - top2[1]).item())
            ent = float((-(end_p * end_p.clamp_min(1e-12).log()).sum() / math.log(self.vocab_size)).item())

            action = self.metacog.decide_action(
                structural_residual=struct_res,
                top1_prob=top1_p,
                margin=margin,
                norm_entropy=ent,
                step_idx=step_idx,
                max_steps=max_steps,
            )
            trace.append(action)
            if action == "ANSWER":
                break
            if action == "ABSTAIN":
                prediction = "ABSTAIN"
                break
            if action == "QUERY":
                prediction = "QUERY"
                break
            if action == "REVISE":
                cur_prompt = f"{prompt} Verify format: output ANSWER:value."
            elif action == "COMPUTE_MORE":
                cur_prompt = f"{prompt} Think step by step cleanly."
        return {"prediction": prediction, "actions": trace, "steps_used": len(trace)}


class _NormalizedX7BModel(X7BCognitiveModel):
    """Wrap X7BCognitiveModel so generate_bytes_batch consistently returns clean list[str]."""

    def generate_bytes_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_bytes_list: Sequence[int] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        raw = super().generate_bytes_batch(prompts, max_new_bytes_list=max_new_bytes_list, **kwargs)
        cleaned: list[str] = []
        for item in raw:
            if isinstance(item, (bytes, bytearray)):
                cleaned.append(str(decode_generated_bytes(list(item))["text"]))
            elif isinstance(item, Mapping):
                cleaned.append(str(item.get("text", item.get("raw_text", ""))))
            else:
                cleaned.append(str(item))
        return cleaned


def build_x9_model(architecture: str, scale: str = "S9", *, seed: int = 7) -> nn.Module:
    if architecture in X9_NEW_ARCHITECTURES:
        return X9CognitiveModel(architecture, scale=scale, seed=seed)
    if architecture in X7_ARCHITECTURES:
        return _NormalizedX7BModel(architecture, build_x9_backbone_spec(scale), seed=seed)
    raise ValueError(f"Unknown X9 architecture: {architecture!r}")


def x9_parameter_parity_report(scale: str = "tiny") -> dict[str, Any]:
    pairs = [
        ("X9-N07v5", "X9-N07v5-Sham"),
        ("X9-ELMOL", "X9-ELMOL-Sham"),
        ("X9-PDTAM", "X9-RecencySink"),
    ]
    out: dict[str, Any] = {"scale": scale, "pairs": {}, "all_passed": True}
    for trt_name, ctrl_name in pairs:
        t = build_x9_model(trt_name, scale=scale, seed=7)
        c = build_x9_model(ctrl_name, scale=scale, seed=7)
        pt = sum(p.numel() for p in t.parameters())
        pc = sum(p.numel() for p in c.parameters())
        delta = abs(pt - pc) / max(1, pt)
        ok = delta <= 0.02
        out["pairs"][f"{trt_name}_vs_{ctrl_name}"] = {
            "treatment_params": pt,
            "control_params": pc,
            "parity_delta": delta,
            "passed": ok,
        }
        if not ok:
            out["all_passed"] = False
    return out
