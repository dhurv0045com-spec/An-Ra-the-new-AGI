"""X7 candidate architectures, byte generation, and scale profiles.

X7 keeps the established X4 byte/task interface while making every optional
mechanism enter the same normalized copy/generate distribution used for loss
and decoding. The architecture names describe candidate families; named
controls are separately constructible for matched comparisons.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import UTF8
from experiments.x4.models import X4CognitiveModel, build_x4_backbone_spec
from v5_contracts.model_spec import ModelSpec

X7_ARCHITECTURES: tuple[str, ...] = (
    "Base",
    "P-Ref+",
    "P-Ref+-Sham",
    "P-Ref+-DenseCtrl",
    "C-READ+",
    "C-READ+-Single",
    "C-READ+-Parallel",
    "C-READ+-Sequential",
    "C-REL+",
    "C-REL+-NoMessage",
    "C-REL+-DenseCtrl",
    "C-DEPTH+",
    "C-OP+",
    "C-OP+-DenseCtrl",
    "C-TRANSPORT+",
    "C-CE+",
    "C-CE+-Sham",
    "C-MEM+",
    "D-GRAFT+-Parent",
    "D-GRAFT+",
    "D-GRAFT+-Sham",
    "D-GRAFT+-DenseCtrl",
)
X7_TOP_THREE = ("P-Ref+", "C-READ+", "C-REL+")
X7_ABLATIONS = (
    "disable_donor",
    "disable_pointer",
    "disable_relation",
    "disable_recurrence",
    "disable_memory",
    "disable_operator",
)
X7_MECHANISMS = ("donor", "pointer", "relation", "recurrence", "memory", "operator")
X7_MAX_S20_HEAD_OVERHEAD = 0.05
X7_MAX_CONTROL_PARAMETER_DELTA = 0.02


def build_x7_backbone_spec(scale: str = "S20") -> ModelSpec:
    """Build unchanged S20/tiny profiles and a native ~50M S50 transformer."""
    key = str(scale).strip().lower()
    if key in ("s20", "tiny", "canary"):
        return build_x4_backbone_spec("tiny" if key in ("tiny", "canary") else "S20")
    if key != "s50":
        raise ValueError(f"Unsupported X7 scale {scale!r}; expected tiny, S20, or S50")
    # 7 x 768-width blocks plus a 2,304-wide gated FFN and the byte token matrix
    # lands near 50M including the X7 cognitive heads.
    # to 50M; unlike X4 this profile is deliberately explicit and version-local.
    return replace(
        build_x4_backbone_spec("S20"),
        width=768,
        layers=7,
        query_heads=12,
        kv_heads=6,
        head_dimension=64,
        ffn_width=2304,
        context_length=640,
    )


_BASE_MAP = {
    "Base": "Base",
    "P-Ref+": "P-Ref",
    "P-Ref+-Sham": "P-Ref",
    "P-Ref+-DenseCtrl": "P-Ref",
    "C-READ+": "P1-Alpha",
    "C-READ+-Single": "P1-Alpha",
    "C-READ+-Parallel": "P1-ParallelRead",
    "C-READ+-Sequential": "P1-Alpha",
    "C-REL+": "R1-Alpha",
    # Same parameterized relational model with a fixed causal lesion for the
    # no-message control; this preserves exact capacity and parent identity.
    "C-REL+-NoMessage": "R1-Alpha",
    "C-REL+-DenseCtrl": "R1-DenseControl",
    "C-DEPTH+": "U4-Fix",
    "C-OP+": "P1-OpBank",
    "C-OP+-DenseCtrl": "P1-OpBank-DenseCtrl",
    "C-TRANSPORT+": "ANRA-X4-Int",
    "C-CE+": "P1-CE-Reader",
    "C-CE+-Sham": "P1-CE-Reader",
    "C-MEM+": "R1-Alpha",
    "D-GRAFT+": "ANRA-X4-Int",
    "D-GRAFT+-Parent": "ANRA-X4-Int",
    "D-GRAFT+-Sham": "ANRA-X4-Int",
    "D-GRAFT+-DenseCtrl": "ANRA-X4-Int",
}


class X7CognitiveModel(X4CognitiveModel):
    """X7 model preserving X4 forward/generation APIs with normalized mechanism paths."""

    def __init__(
        self,
        architecture: str,
        base_spec: ModelSpec,
        *,
        seed: int = 7,
        num_slots: int = 8,
        edge_hidden: int = 64,
    ) -> None:
        if architecture not in X7_ARCHITECTURES:
            raise ValueError(f"Unknown X7 architecture: {architecture!r}")
        super().__init__(
            _BASE_MAP[architecture],
            base_spec,
            seed=seed,
            num_slots=num_slots,
            edge_hidden=edge_hidden,
        )
        self.x7_architecture = architecture
        self._x7_ablation = "none"
        self._x7_extra = (
            nn.Linear(self.d_model, self.d_model, bias=False)
            if architecture
            in ("P-Ref+-DenseCtrl", "C-REL+-DenseCtrl", "C-OP+-DenseCtrl")
            else None
        )
        self._x7_evidence = (
            nn.Linear(self.d_model, self.d_model, bias=False)
            if architecture in ("P-Ref+", "P-Ref+-Sham")
            else None
        )
        self._x7_evidence_gate = (
            nn.Parameter(torch.tensor(0.1)) if self._x7_evidence is not None else None
        )
        self._x7_donor = (
            nn.Linear(self.d_model, self.d_model, bias=False)
            if architecture in ("D-GRAFT+", "D-GRAFT+-Sham")
            else None
        )
        self._x7_donor_gate = (
            nn.Linear(self.d_model, 1) if self._x7_donor is not None else None
        )
        self._x7_graft_control = (
            nn.Linear(self.d_model, self.d_model, bias=False)
            if architecture == "D-GRAFT+-DenseCtrl"
            else None
        )
        for module in (self._x7_donor, self._x7_donor_gate, self._x7_graft_control):
            if module is not None:
                # New trainable pathways begin as exact function-preserving additions.
                nn.init.zeros_(module.weight)
        self._x7_memory = (
            nn.Linear(self.d_model, self.d_model, bias=False)
            if architecture == "C-MEM+"
            else None
        )
        self._x7_sham = architecture in ("P-Ref+-Sham", "C-CE+-Sham", "D-GRAFT+-Sham")
        if architecture in ("C-READ+", "C-READ+-Sequential"):
            self.x7_reader_query = nn.GRUCell(self.m_dim, self.m_dim)
            self.x7_reader_to_vocab = nn.Linear(self.m_dim, self.d_model, bias=False)
            self.x7_reader_q = nn.Linear(self.m_dim, self.m_dim, bias=False)
            self.x7_reader_k = nn.Linear(self.d_model, self.m_dim, bias=False)
            self.x7_reader_v = nn.Linear(self.d_model, self.m_dim, bias=False)
        if architecture == "C-READ+-Parallel":
            self.x7_reader_queries = nn.Parameter(torch.randn(3, self.m_dim) * 0.02)
            self.x7_reader_to_vocab = nn.Linear(self.m_dim, self.d_model, bias=False)
            self.x7_reader_q = nn.Linear(self.m_dim, self.m_dim, bias=False)
            self.x7_reader_k = nn.Linear(self.d_model, self.m_dim, bias=False)
            self.x7_reader_v = nn.Linear(self.d_model, self.m_dim, bias=False)
        if architecture == "C-OP+":
            # Two composable low-rank operators, routing is re-evaluated after one application.
            rank = max(2, self.d_model // 8)
            self.x7_ops = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(self.d_model, rank, bias=False),
                        nn.Tanh(),
                        nn.Linear(rank, self.d_model, bias=False),
                    )
                    for _ in range(2)
                ]
            )
            self.x7_route = nn.Linear(self.d_model, 2)
        if architecture in ("C-CE+", "C-CE+-Sham"):
            self.x7_evidence_signs = nn.Linear(self.d_model, 2, bias=False)
        if architecture == "C-TRANSPORT+":
            self.x7_transport_encode = nn.Linear(self.d_model, self.m_dim, bias=False)
            self.x7_transport_decode = nn.Linear(self.m_dim, self.d_model, bias=False)
        if architecture in ("C-REL+", "C-REL+-NoMessage"):
            self.x7_relation_scale = nn.Parameter(torch.tensor(0.1))
            self.x7_relation_update = nn.Linear(self.d_model, self.d_model, bias=False)

    @contextmanager
    def ablate_mechanism(self, mode: str = "disable_pointer"):
        aliases = {
            "donor_off": "disable_donor",
            "disable_edge_mlp": "disable_relation",
            "disable_u": "disable_recurrence",
            "disable_opbank": "disable_operator",
        }
        mode = aliases.get(mode, mode)
        valid = {"none", *X7_ABLATIONS}
        if mode not in valid:
            raise ValueError(f"Unsupported X7 ablation mode {mode!r}")
        old = self._x7_ablation
        self._x7_ablation = mode
        base_mode = {
            "disable_relation": "disable_edge_mlp",
            "disable_recurrence": "disable_u",
            "disable_operator": "disable_opbank",
        }.get(mode, "none")
        try:
            with super().ablate_mechanism(
                "disable_pointer" if mode == "disable_pointer" else base_mode
            ):
                yield mode
        finally:
            self._x7_ablation = old

    def graft_from_parent_state_dict(
        self, parent_sd: Mapping[str, torch.Tensor]
    ) -> int:
        """Load only exact-name, exact-shape tensors, preserving all new X7 heads."""
        current = self.state_dict()
        loaded = 0
        allowed_new = {
            "_x7_donor.weight",
            "_x7_donor_gate.weight",
            "_x7_donor_gate.bias",
        }
        if self.x7_architecture == "D-GRAFT+-DenseCtrl":
            allowed_new.add("_x7_graft_control.weight")
        missing_backbone = []
        incompatible = []
        for name, value in parent_sd.items():
            if name in current:
                if current[name].shape != value.shape:
                    incompatible.append(name)
                else:
                    current[name] = (
                        value.detach()
                        .to(device=current[name].device, dtype=current[name].dtype)
                        .clone()
                    )
                    loaded += 1
        # Archived X6 D-GRAFT used this projection name; map its learned donor
        # transform explicitly into the repaired X7 donor pathway.
        if self._x7_donor is not None and "donor_proj.weight" in parent_sd:
            src = parent_sd["donor_proj.weight"]
            if src.shape != current["_x7_donor.weight"].shape:
                incompatible.append("donor_proj.weight -> _x7_donor.weight")
            else:
                current["_x7_donor.weight"] = (
                    src.detach()
                    .to(
                        device=current["_x7_donor.weight"].device,
                        dtype=current["_x7_donor.weight"].dtype,
                    )
                    .clone()
                )
                loaded += 1
        if self._x7_donor_gate is not None:
            for archived, target in (
                ("graft_gate.weight", "_x7_donor_gate.weight"),
                ("graft_gate.bias", "_x7_donor_gate.bias"),
            ):
                if archived in parent_sd:
                    src = parent_sd[archived]
                    if src.shape != current[target].shape:
                        incompatible.append(f"{archived} -> {target}")
                    else:
                        current[target] = (
                            src.detach()
                            .to(
                                device=current[target].device,
                                dtype=current[target].dtype,
                            )
                            .clone()
                        )
                        loaded += 1
        for name in current:
            if name not in parent_sd and name not in allowed_new:
                missing_backbone.append(name)
        if missing_backbone or incompatible:
            raise ValueError(
                f"Incompatible parent checkpoint; missing={missing_backbone[:8]}, shape_mismatch={incompatible[:8]}"
            )
        self.load_state_dict(current, strict=True)
        return loaded

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        prompt_end_positions: torch.Tensor | None = None,
        action_positions: torch.Tensor | None = None,
        persistent_state: torch.Tensor | None = None,
        use_persistent_state: bool = False,
        eval_steps_override: int | None = None,
        debug_leak_future: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        import contextlib

        edge_context = (
            super().ablate_mechanism("disable_edge_mlp")
            if self.x7_architecture == "C-REL+-NoMessage"
            else contextlib.nullcontext()
        )
        with edge_context:
            out = super().forward(
                token_ids,
                positions,
                attention_mask,
                prompt_end_positions=prompt_end_positions,
                action_positions=action_positions,
                persistent_state=persistent_state,
                use_persistent_state=use_persistent_state,
                eval_steps_override=eval_steps_override,
                debug_leak_future=debug_leak_future,
            )
        # Apply mechanism evidence as a likelihood-ratio adjustment to the
        # already unified copy/generate distribution. This preserves copying
        # while ensuring loss and autoregressive decoding see identical probs.
        h = out["decision_hidden"].float()
        bsz, seq_len = token_ids.shape
        end = (
            prompt_end_positions
            if prompt_end_positions is not None
            else action_positions
        )
        if end is None:
            end = (token_ids != UTF8.pad_id).sum(-1).sub(1).clamp_min(0)
        end = end.to(device=token_ids.device, dtype=torch.long)
        disabled = self._x7_ablation
        deltas: dict[str, torch.Tensor] = {}
        if self._x7_donor is not None:
            # The donor sees a prompt-conditioned internal context. The sham
            # preserves norm while permuting that context; it never sees the
            # recipient's aligned context vector.
            idx = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
            valid_context = (token_ids != UTF8.pad_id) & (idx <= end.unsqueeze(1))
            token_repr = self.core.embedding(token_ids).float()
            context = (token_repr * valid_context.unsqueeze(-1)).sum(
                1
            ) / valid_context.sum(1, keepdim=True).clamp_min(1)
            if self._x7_sham:
                donor_context = torch.roll(context, shifts=1, dims=-1)
            else:
                donor_context = context
            deltas["donor"] = self._x7_donor(h + donor_context.to(h.dtype))
        if hasattr(self, "x7_ops") and disabled != "disable_operator":
            state = h
            for _ in range(2):
                route = self.x7_route(state).float().softmax(-1)
                ops = torch.stack([op(state) for op in self.x7_ops], dim=1)
                state = state + (route.unsqueeze(-1) * ops).sum(1)
            deltas["operator"] = state - h
        if hasattr(self, "x7_evidence_signs"):
            emb = self.core.embedding(token_ids)
            grid = torch.arange(seq_len, device=token_ids.device)[None, :]
            visible = (grid <= end[:, None]) & token_ids.ne(UTF8.pad_id)
            signs = (
                self.x7_evidence_signs(emb)
                .float()
                .masked_fill(~visible[:, :, None], -1e9)
                .softmax(1)
            )
            signed = (signs[:, :, 0] - signs[:, :, 1]).unsqueeze(-1)
            values = torch.roll(emb, 1, -1) if self._x7_sham else emb
            deltas["evidence_sign"] = (signed * values).sum(1)
        if hasattr(self, "x7_transport_encode"):
            deltas["transport"] = self.x7_transport_decode(
                self.x7_transport_encode(h).tanh()
            )
        if self._x7_memory is not None:
            deltas["memory"] = self._x7_memory(h)
        if self._x7_evidence is not None and disabled != "disable_relation":
            evidence_in = torch.roll(h, shifts=1, dims=-1) if self._x7_sham else h
            deltas["evidence"] = self._x7_evidence(evidence_in) * self._x7_evidence_gate
        if (
            self.x7_architecture == "C-REL+"
            and hasattr(self, "x7_relation_update")
            and disabled != "disable_relation"
        ):
            deltas["relation"] = self.x7_relation_update(h) * self.x7_relation_scale
        if hasattr(self, "x7_reader_q") and disabled != "disable_recurrence":
            evidence = self.core.embedding(token_ids).float()
            valid = (token_ids != UTF8.pad_id) & (
                torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
                <= end.unsqueeze(1)
            )
            k = self.x7_reader_k(evidence)
            v = self.x7_reader_v(evidence)
            q0 = torch.tanh(self.base_proj(h))
            if hasattr(self, "x7_reader_query"):
                state = q0
                reads = []
                for _ in range(2):
                    score = (self.x7_reader_q(state).unsqueeze(1) * k).sum(-1) / (
                        self.m_dim**0.5
                    )
                    weights = torch.softmax(
                        score.masked_fill(~valid, torch.finfo(score.dtype).min), dim=-1
                    )
                    read = (weights.unsqueeze(-1) * v).sum(1)
                    reads.append(read)
                    state = self.x7_reader_query(state, read)
                reader = (reads[0] + reads[1] + state) / 3
            else:
                q = self.x7_reader_q(q0).unsqueeze(
                    1
                ) + self.x7_reader_queries.unsqueeze(0)
                score = (q.unsqueeze(2) * k.unsqueeze(1)).sum(-1) / (self.m_dim**0.5)
                weights = torch.softmax(
                    score.masked_fill(
                        ~valid.unsqueeze(1), torch.finfo(score.dtype).min
                    ),
                    dim=-1,
                )
                reads = (weights.unsqueeze(-1) * v.unsqueeze(1)).sum(2)
                reader = reads.mean(1)
            deltas["recurrence"] = self.x7_reader_to_vocab(torch.tanh(reader))
        if self._x7_graft_control is not None:
            deltas["ordinary_control"] = self._x7_graft_control(h)
        if self._x7_extra is not None:
            deltas["ordinary_control"] = self._x7_extra(h)
        with torch.amp.autocast(token_ids.device.type, enabled=False):
            delta = torch.zeros(
                (bsz, self.vocab_size), device=token_ids.device, dtype=torch.float32
            )
            for name, feat in deltas.items():
                if disabled == f"disable_{name}" or (
                    name == "ordinary_control"
                    and disabled in ("disable_operator", "disable_donor")
                ):
                    continue
                if name == "donor" and self._x7_donor_gate is not None:
                    gated = (
                        0.08
                        * torch.sigmoid(self._x7_donor_gate(h.float()))
                        * torch.tanh(feat.float())
                    )
                    contribution = F.linear(gated, self.core.embedding.weight.float())
                else:
                    contribution = F.linear(
                        torch.tanh(feat.float()), self.core.embedding.weight.float()
                    )
                    contribution = 0.03 * contribution
                delta = delta + contribution
            if self.x7_architecture == "C-CE+-Sham":
                # Deterministic orthogonal-like coordinate shuffle, preserving norm and module capacity.
                shuffled = torch.roll(h, shifts=1, dims=-1)
                delta = delta + 0.01 * F.linear(
                    shuffled, self.core.embedding.weight.float()
                )
            after_prompt = torch.arange(seq_len, device=token_ids.device).unsqueeze(
                0
            ) >= end.unsqueeze(1)
            log_p = out["log_p_unified"].float() + after_prompt.unsqueeze(
                -1
            ) * delta.unsqueeze(1)
            p = F.softmax(log_p, dim=-1)
            p = p.clamp_min(1e-12)
            p = p / p.sum(-1, keepdim=True)
        out["p_unified"] = p
        out["log_p_unified"] = torch.log(p)
        out["logits"] = out["log_p_unified"]
        out["action_logits"] = F.log_softmax(
            out["log_p_unified"][torch.arange(bsz, device=token_ids.device), end][
                :, self._compat_byte_ids
            ],
            dim=-1,
        )
        if (
            self.x7_architecture == "C-MEM+"
            or kwargs.get("detach_persistent_state", True) is False
        ):
            next_state = torch.tanh(self.base_proj(out["decision_hidden"].float()))
            out["next_persistent_state"] = next_state.detach()
            if kwargs.get("detach_persistent_state", True) is False:
                out["next_persistent_state_grad"] = next_state
        out["telemetry"]["x7_mechanism_deltas"] = tuple(deltas)
        return out

    def activity_certificate(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return inspectable forward/gradient/normalization evidence for a smoke batch."""
        self.zero_grad(set_to_none=True)
        out = self.forward(token_ids, positions, attention_mask, **kwargs)
        probs = out["p_unified"]
        loss = -out["log_p_unified"].mean()
        loss.backward()
        grads = {
            n: float(p.grad.detach().norm().item()) if p.grad is not None else 0.0
            for n, p in self.named_parameters()
            if any(k in n for k in ("x7_", "relation_scale"))
        }
        opt = torch.optim.SGD(self.parameters(), lr=1e-5)
        before = {
            n: p.detach().clone()
            for n, p in self.named_parameters()
            if p.grad is not None
        }
        opt.step()
        optimizer_updated = any(
            not torch.equal(before[n], p.detach())
            for n, p in self.named_parameters()
            if n in before
        )
        return {
            "finite": bool(torch.isfinite(probs).all().item()),
            "normalized": bool(
                torch.allclose(probs.sum(-1), torch.ones_like(probs[..., 0]), atol=1e-5)
            ),
            "mechanism_gradients": grads,
            "optimizer_updated": optimizer_updated,
        }


def build_x7_model(
    architecture: str, scale: str = "S20", *, seed: int = 7
) -> X7CognitiveModel:
    return X7CognitiveModel(architecture, build_x7_backbone_spec(scale), seed=seed)


def parameter_receipt(model: nn.Module) -> dict[str, int | float]:
    """Report total trainable and empirically gradient-active parameter counts."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    observed = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    active = sum(p.numel() for p in observed)
    return {
        "total_trainable": int(total),
        "active_estimate": int(active),
        "activity_observed": bool(observed),
    }


def verify_scale_and_controls(*, tiny: bool = False) -> dict[str, Any]:
    scales = ("tiny",) if tiny else ("S20", "S50")
    result: dict[str, Any] = {"scales": {}, "controls": {}}
    for scale in scales:
        spec = build_x7_backbone_spec(scale)
        result["scales"][scale] = {
            "backbone_parameters": spec.parameter_receipt().total,
            "width": spec.width,
            "layers": spec.layers,
        }
    control_scale = "tiny" if tiny else "S20"
    for a, c in (
        ("P-Ref+", "P-Ref+-Sham"),
        ("C-REL+", "C-REL+-NoMessage"),
        ("C-OP+", "C-OP+-DenseCtrl"),
        ("D-GRAFT+", "D-GRAFT+-Sham"),
        ("D-GRAFT+", "D-GRAFT+-DenseCtrl"),
    ):
        ma, mc = build_x7_model(a, control_scale), build_x7_model(c, control_scale)
        pa, pc = (
            sum(p.numel() for p in ma.parameters()),
            sum(p.numel() for p in mc.parameters()),
        )
        result["controls"][f"{a}/{c}"] = {
            "candidate": pa,
            "control": pc,
            "relative_delta": abs(pa - pc) / max(pa, pc),
        }
    return result


__all__ = [
    "X7_ARCHITECTURES",
    "X7_TOP_THREE",
    "X7_ABLATIONS",
    "X7_MECHANISMS",
    "X7_MAX_S20_HEAD_OVERHEAD",
    "X7_MAX_CONTROL_PARAMETER_DELTA",
    "X7CognitiveModel",
    "build_x7_backbone_spec",
    "build_x7_model",
    "parameter_receipt",
    "verify_scale_and_controls",
]
