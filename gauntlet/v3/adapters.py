"""Source-pinned multi-generation checkpoint adapters (X9A, V9, V9.1 & historical compatibility)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
import zipfile

import torch
import torch.nn as nn

from gauntlet.adapters.models import batched_byte_candidate_scores
from gauntlet.contracts import canonical_sha256

from .custody import compute_canonical_parameter_sha256, safe_load_torch_bytes

ACTIONS: tuple[str, ...] = ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")


_DECISION_ACTION_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("QUERY", "QUERY"),
    ("ABSTAIN", "ABSTAIN:NONE"),
    ("ANSWER:A", "ANSWER:A"),
    ("ANSWER:B", "ANSWER:B"),
)


@dataclass(frozen=True, slots=True)
class ModelQualificationRecord:
    """Typed capability & format qualification record for one historical or modern checkpoint."""

    schema: str
    checkpoint_id: str
    generation: str
    architecture_id: str
    treatment: str
    source_commit: str | None
    scale: str
    seed: int | None
    updates: int | None
    artifact_sha256: str
    parameter_sha256: str | None
    parameter_count: int | None
    adapter_class: str
    qualification_status: str  # QUALIFIED_FULL | QUALIFIED_DECISION | HISTORICAL_EVIDENCE_ONLY | INCOMPATIBLE | BLOCKED
    strict_state_dict_verified: bool
    supported_interfaces: tuple[str, ...]
    unsupported_interfaces: tuple[str, ...]
    load_error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_payload_from_ancestry(record: Mapping[str, Any]) -> Any:
    root = Path(str(record["archive_or_root"]))
    member = str(record["member_path"])
    if root.is_file() and zipfile.is_zipfile(root):
        with zipfile.ZipFile(root) as zf:
            raw = zf.read(member)
    else:
        p = root / member if root.is_dir() else root
        raw = p.read_bytes()
    return safe_load_torch_bytes(raw)


class V91UtilityCheckpointAdapter:
    """Source-pinned adapter hydrating genuine experiments.v91.model.Utility checkpoints."""

    adapter_id = "v91-utility-adapter-v3"

    def __init__(self, record: Mapping[str, Any], payload: Mapping[str, Any] | None = None) -> None:
        self.record = dict(record)
        pl = payload if payload is not None else _load_payload_from_ancestry(self.record)
        spec = dict(pl.get("spec") or self.record.get("raw_spec") or {})
        job = dict(spec.get("job") or {})
        mode = str(job.get("mode", "numeric"))
        scale = str(spec.get("scale") or self.record.get("scale") or "S20")
        seed = int(job.get("seed", self.record.get("seed") or 7))

        from experiments.v91.model import Utility
        from experiments.x9.models import build_x9_model

        base = build_x9_model("X9-Metacog", scale=scale, seed=seed)
        model = Utility(base, mode)
        sd = pl["model"]
        model.load_state_dict(sd, strict=True)
        model.eval()

        self._model = model
        self.mode = mode
        self.scale = scale
        self.seed = seed
        self.parameter_sha256, self.parameter_count = compute_canonical_parameter_sha256(sd)

    def get_torch_module(self) -> nn.Module:
        return self._model

    def supports_numeric_mute(self) -> bool:
        return hasattr(self._model, "numeric")

    def get_price_slopes(self) -> list[float] | None:
        with torch.no_grad():
            s = self._model.slopes()
            return [float(x) for x in s.detach().cpu().tolist()] if s is not None else None

    @torch.no_grad()
    def predict_decision_batch(
        self,
        prompts: Sequence[str],
        *,
        mute_numeric: bool = False,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        was_training = self._model.training
        self._model.eval()
        logits_all: list[torch.Tensor] = []
        try:
            for start in range(0, len(prompts), max(1, int(batch_size))):
                chunk = list(prompts[start : start + batch_size])
                sc = self._model(chunk, mute=bool(mute_numeric))
                logits_all.append(sc.detach().cpu())
        finally:
            self._model.train(was_training)
        logits = torch.cat(logits_all, dim=0) if logits_all else torch.zeros((0, 4))
        probs = logits.softmax(dim=-1)
        idx = logits.argmax(dim=-1).tolist()
        acts = [ACTIONS[int(i)] for i in idx]
        return {
            "actions": acts,
            "probs": probs.tolist(),
            "logits": logits.tolist(),
        }


class V9PriceReadoutCheckpointAdapter:
    """Source-pinned adapter hydrating genuine experiments.v9.readout.PriceReadout checkpoints."""

    adapter_id = "v9-price-readout-adapter-v3"

    def __init__(self, record: Mapping[str, Any], payload: Mapping[str, Any] | None = None) -> None:
        self.record = dict(record)
        pl = payload if payload is not None else _load_payload_from_ancestry(self.record)
        spec = dict(pl.get("spec") or self.record.get("raw_spec") or {})
        job = dict(spec.get("job") or {})
        mode = str(job.get("mode", "full"))
        scale = str(spec.get("scale") or self.record.get("scale") or "S9")
        seed = int(job.get("seed", self.record.get("seed") or 41))

        from experiments.v9.readout import PriceReadout
        from experiments.x9.models import build_x9_model

        base = build_x9_model("X9-Metacog", scale=scale, seed=seed)
        model = PriceReadout.from_x9(base, mode)
        sd = pl["model"]
        model.load_state_dict(sd, strict=True)
        model.eval()

        self._model = model
        self.mode = mode
        self.scale = scale
        self.seed = seed
        self.parameter_sha256, self.parameter_count = compute_canonical_parameter_sha256(sd)

    def get_torch_module(self) -> nn.Module:
        return self._model

    def supports_numeric_mute(self) -> bool:
        return False

    @torch.no_grad()
    def predict_decision_batch(
        self,
        prompts: Sequence[str],
        *,
        mute_numeric: bool = False,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        del mute_numeric
        was_training = self._model.training
        self._model.eval()
        logits_all: list[torch.Tensor] = []
        try:
            for start in range(0, len(prompts), max(1, int(batch_size))):
                chunk = list(prompts[start : start + batch_size])
                logits_all.append(self._model(chunk).detach().cpu())
        finally:
            self._model.train(was_training)
        logits = torch.cat(logits_all, dim=0) if logits_all else torch.zeros((0, 4))
        probs = logits.softmax(dim=-1)
        idx = logits.argmax(dim=-1).tolist()
        return {
            "actions": [ACTIONS[int(i)] for i in idx],
            "probs": probs.tolist(),
            "logits": logits.tolist(),
        }


class X9ByteLMCheckpointAdapter:
    """Source-pinned adapter hydrating genuine X9A / V9-legacy byte-LM checkpoints (full generation + 4-cand VOI)."""

    adapter_id = "x9-byte-lm-adapter-v3"

    def __init__(self, record: Mapping[str, Any], payload: Mapping[str, Any] | None = None) -> None:
        self.record = dict(record)
        pl = payload if payload is not None else _load_payload_from_ancestry(self.record)
        spec = dict(pl.get("spec") or self.record.get("raw_spec") or {})
        job = dict(spec.get("job") or {})
        arch = str(self.record.get("architecture_id") or "X9-S9-Ref")
        if arch in ("Unknown", "X9-Metacog+PriceReadout", "X9-Metacog+Utility"):
            arch = "X9-Metacog"
        scale = str(pl.get("scale") or spec.get("scale") or self.record.get("scale") or "S9")
        seed = int(job.get("seed", self.record.get("seed") or 7))

        from experiments.x9.models import build_x9_model

        model = build_x9_model(arch, scale=scale, seed=seed)
        sd = pl.get("model_state_dict") or pl.get("model") or pl.get("state_dict") or pl
        model.load_state_dict(sd, strict=True)
        model.eval()

        self._model = model
        self.architecture_id = arch
        self.scale = scale
        self.seed = seed
        self.parameter_sha256, self.parameter_count = compute_canonical_parameter_sha256(sd)

    def get_torch_module(self) -> nn.Module:
        return self._model

    def supports_numeric_mute(self) -> bool:
        return False

    @torch.no_grad()
    def predict_decision_batch(
        self,
        prompts: Sequence[str],
        *,
        mute_numeric: bool = False,
        max_length: int = 256,
    ) -> dict[str, Any]:
        del mute_numeric
        was_training = self._model.training
        self._model.eval()
        cands = [text for _, text in _DECISION_ACTION_CANDIDATES]
        acts: list[str] = []
        logits_rows: list[list[float]] = []
        probs_rows: list[list[float]] = []
        try:
            for prompt in prompts:
                sc = batched_byte_candidate_scores(
                    self._model,
                    str(prompt),
                    cands,
                    max_length=max_length,
                    include_eos=True,
                )
                sc_f = sc.detach().cpu().float()
                best_i = int(sc_f.argmax().item())
                acts.append(_DECISION_ACTION_CANDIDATES[best_i][0])
                logits_rows.append(sc_f.tolist())
                probs_rows.append(sc_f.softmax(dim=-1).tolist())
        finally:
            self._model.train(was_training)
        return {"actions": acts, "probs": probs_rows, "logits": logits_rows}

    @torch.no_grad()
    def generate_text_batch(self, prompts: Sequence[str], *, max_new_bytes: int = 32) -> list[str]:
        was_training = self._model.training
        self._model.eval()
        try:
            if hasattr(self._model, "generate_bytes_batch"):
                raw = self._model.generate_bytes_batch(list(prompts), max_new_bytes_list=[max_new_bytes] * len(prompts))
                out: list[str] = []
                for item in raw:
                    if isinstance(item, Mapping):
                        out.append(str(item.get("text", "")))
                    else:
                        out.append(str(item))
                return out
            return ["ABSTAIN:NO_GEN" for _ in prompts]
        finally:
            self._model.train(was_training)


def qualify_and_hydrate_checkpoint(
    record: Mapping[str, Any],
    *,
    hydrate_weights: bool = True,
) -> tuple[ModelQualificationRecord, Any | None]:
    """Classify and optionally hydrate a checkpoint into its exact source-pinned adapter with strict=True checking."""
    cid = str(record["checkpoint_id"])
    gen = str(record.get("generation", "Historical"))
    arch = str(record.get("architecture_id", "Unknown"))
    trt = str(record.get("treatment", "unknown"))

    if not record.get("inference_compatible", False):
        q = ModelQualificationRecord(
            schema="gauntlet-model-qualification-v3",
            checkpoint_id=cid,
            generation=gen,
            architecture_id=arch,
            treatment=trt,
            source_commit=record.get("source_commit"),
            scale=str(record.get("scale", "unknown")),
            seed=record.get("seed"),
            updates=record.get("updates"),
            artifact_sha256=str(record.get("artifact_sha256", "")),
            parameter_sha256=record.get("parameter_sha256"),
            parameter_count=record.get("parameter_count"),
            adapter_class="UnparsedAdapter",
            qualification_status="INCOMPATIBLE",
            strict_state_dict_verified=False,
            supported_interfaces=(),
            unsupported_interfaces=("all",),
            load_error=record.get("load_error") or "Missing/unparseable state_dict",
        )
        return q, None

    if gen == "V9.1":
        supported = ("decision_logits_4cand", "price_slopes", "v3_decision_fresh_v1")
        if any(x in trt for x in (":numeric", ":value", ":sham")):
            supported = supported + ("numeric_mute_intervention",)
        if not hydrate_weights:
            return (
                ModelQualificationRecord(
                    schema="gauntlet-model-qualification-v3",
                    checkpoint_id=cid,
                    generation=gen,
                    architecture_id=arch,
                    treatment=trt,
                    source_commit=record.get("source_commit"),
                    scale=str(record.get("scale", "unknown")),
                    seed=record.get("seed"),
                    updates=record.get("updates"),
                    artifact_sha256=str(record.get("artifact_sha256", "")),
                    parameter_sha256=record.get("parameter_sha256"),
                    parameter_count=record.get("parameter_count"),
                    adapter_class="V91UtilityCheckpointAdapter",
                    qualification_status="QUALIFIED_DECISION",
                    strict_state_dict_verified=False,
                    supported_interfaces=supported,
                    unsupported_interfaces=("open_ended_byte_generation",),
                ),
                None,
            )
        try:
            adp = V91UtilityCheckpointAdapter(record)
            return (
                ModelQualificationRecord(
                    schema="gauntlet-model-qualification-v3",
                    checkpoint_id=cid,
                    generation=gen,
                    architecture_id=arch,
                    treatment=trt,
                    source_commit=record.get("source_commit"),
                    scale=adp.scale,
                    seed=adp.seed,
                    updates=record.get("updates"),
                    artifact_sha256=str(record.get("artifact_sha256", "")),
                    parameter_sha256=adp.parameter_sha256,
                    parameter_count=adp.parameter_count,
                    adapter_class="V91UtilityCheckpointAdapter",
                    qualification_status="QUALIFIED_DECISION",
                    strict_state_dict_verified=True,
                    supported_interfaces=supported,
                    unsupported_interfaces=("open_ended_byte_generation",),
                ),
                adp,
            )
        except Exception as exc:
            st = "BLOCKED" if isinstance(exc, ImportError) else "INCOMPATIBLE"
            return (
                ModelQualificationRecord(
                    schema="gauntlet-model-qualification-v3",
                    checkpoint_id=cid,
                    generation=gen,
                    architecture_id=arch,
                    treatment=trt,
                    source_commit=record.get("source_commit"),
                    scale=str(record.get("scale", "unknown")),
                    seed=record.get("seed"),
                    updates=record.get("updates"),
                    artifact_sha256=str(record.get("artifact_sha256", "")),
                    parameter_sha256=record.get("parameter_sha256"),
                    parameter_count=record.get("parameter_count"),
                    adapter_class="V91UtilityCheckpointAdapter",
                    qualification_status=st,
                    strict_state_dict_verified=False,
                    supported_interfaces=(),
                    unsupported_interfaces=("all",),
                    load_error=f"{type(exc).__name__}: {exc}",
                ),
                None,
            )

    if gen == "V9":
        is_legacy = arch == "X9-Metacog" and any(m in trt for m in ("keep", "remove", "detach"))
        cls_name = "X9ByteLMCheckpointAdapter" if is_legacy else "V9PriceReadoutCheckpointAdapter"
        supported = (
            ("byte_generation", "candidate_logprob_4cand", "v3_decision_fresh_v1", "v3_comp_reuse_ladder_v1")
            if is_legacy
            else ("decision_logits_4cand", "v3_decision_fresh_v1")
        )
        unsup = () if is_legacy else ("open_ended_byte_generation",)
        if not hydrate_weights:
            return (
                ModelQualificationRecord(
                    schema="gauntlet-model-qualification-v3",
                    checkpoint_id=cid,
                    generation=gen,
                    architecture_id=arch,
                    treatment=trt,
                    source_commit=record.get("source_commit"),
                    scale=str(record.get("scale", "unknown")),
                    seed=record.get("seed"),
                    updates=record.get("updates"),
                    artifact_sha256=str(record.get("artifact_sha256", "")),
                    parameter_sha256=record.get("parameter_sha256"),
                    parameter_count=record.get("parameter_count"),
                    adapter_class=cls_name,
                    qualification_status="QUALIFIED_FULL" if is_legacy else "QUALIFIED_DECISION",
                    strict_state_dict_verified=False,
                    supported_interfaces=supported,
                    unsupported_interfaces=unsup,
                ),
                None,
            )
        try:
            adp = X9ByteLMCheckpointAdapter(record) if is_legacy else V9PriceReadoutCheckpointAdapter(record)
            return (
                ModelQualificationRecord(
                    schema="gauntlet-model-qualification-v3",
                    checkpoint_id=cid,
                    generation=gen,
                    architecture_id=arch,
                    treatment=trt,
                    source_commit=record.get("source_commit"),
                    scale=adp.scale,
                    seed=adp.seed,
                    updates=record.get("updates"),
                    artifact_sha256=str(record.get("artifact_sha256", "")),
                    parameter_sha256=adp.parameter_sha256,
                    parameter_count=adp.parameter_count,
                    adapter_class=cls_name,
                    qualification_status="QUALIFIED_FULL" if is_legacy else "QUALIFIED_DECISION",
                    strict_state_dict_verified=True,
                    supported_interfaces=supported,
                    unsupported_interfaces=unsup,
                ),
                adp,
            )
        except Exception as exc:
            st = "BLOCKED" if isinstance(exc, ImportError) else "INCOMPATIBLE"
            return (
                ModelQualificationRecord(
                    schema="gauntlet-model-qualification-v3",
                    checkpoint_id=cid,
                    generation=gen,
                    architecture_id=arch,
                    treatment=trt,
                    source_commit=record.get("source_commit"),
                    scale=str(record.get("scale", "unknown")),
                    seed=record.get("seed"),
                    updates=record.get("updates"),
                    artifact_sha256=str(record.get("artifact_sha256", "")),
                    parameter_sha256=record.get("parameter_sha256"),
                    parameter_count=record.get("parameter_count"),
                    adapter_class=cls_name,
                    qualification_status=st,
                    strict_state_dict_verified=False,
                    supported_interfaces=(),
                    unsupported_interfaces=("all",),
                    load_error=f"{type(exc).__name__}: {exc}",
                ),
                None,
            )

    if gen == "X9A":
        supported = ("byte_generation", "candidate_logprob_4cand", "v3_decision_fresh_v1", "v3_comp_reuse_ladder_v1", "ablate_mechanism")
        if not hydrate_weights:
            return (
                ModelQualificationRecord(
                    schema="gauntlet-model-qualification-v3",
                    checkpoint_id=cid,
                    generation=gen,
                    architecture_id=arch,
                    treatment=trt,
                    source_commit=record.get("source_commit"),
                    scale=str(record.get("scale", "unknown")),
                    seed=record.get("seed"),
                    updates=record.get("updates"),
                    artifact_sha256=str(record.get("artifact_sha256", "")),
                    parameter_sha256=record.get("parameter_sha256"),
                    parameter_count=record.get("parameter_count"),
                    adapter_class="X9ByteLMCheckpointAdapter",
                    qualification_status="QUALIFIED_FULL",
                    strict_state_dict_verified=False,
                    supported_interfaces=supported,
                    unsupported_interfaces=(),
                ),
                None,
            )
        try:
            adp = X9ByteLMCheckpointAdapter(record)
            return (
                ModelQualificationRecord(
                    schema="gauntlet-model-qualification-v3",
                    checkpoint_id=cid,
                    generation=gen,
                    architecture_id=arch,
                    treatment=trt,
                    source_commit=record.get("source_commit"),
                    scale=adp.scale,
                    seed=adp.seed,
                    updates=record.get("updates"),
                    artifact_sha256=str(record.get("artifact_sha256", "")),
                    parameter_sha256=adp.parameter_sha256,
                    parameter_count=adp.parameter_count,
                    adapter_class="X9ByteLMCheckpointAdapter",
                    qualification_status="QUALIFIED_FULL",
                    strict_state_dict_verified=True,
                    supported_interfaces=supported,
                    unsupported_interfaces=(),
                ),
                adp,
            )
        except Exception as exc:
            st = "BLOCKED" if isinstance(exc, ImportError) else "INCOMPATIBLE"
            return (
                ModelQualificationRecord(
                    schema="gauntlet-model-qualification-v3",
                    checkpoint_id=cid,
                    generation=gen,
                    architecture_id=arch,
                    treatment=trt,
                    source_commit=record.get("source_commit"),
                    scale=str(record.get("scale", "unknown")),
                    seed=record.get("seed"),
                    updates=record.get("updates"),
                    artifact_sha256=str(record.get("artifact_sha256", "")),
                    parameter_sha256=record.get("parameter_sha256"),
                    parameter_count=record.get("parameter_count"),
                    adapter_class="X9ByteLMCheckpointAdapter",
                    qualification_status=st,
                    strict_state_dict_verified=False,
                    supported_interfaces=(),
                    unsupported_interfaces=("all",),
                    load_error=f"{type(exc).__name__}: {exc}",
                ),
                None,
            )

    return (
        ModelQualificationRecord(
            schema="gauntlet-model-qualification-v3",
            checkpoint_id=cid,
            generation=gen,
            architecture_id=arch,
            treatment=trt,
            source_commit=record.get("source_commit"),
            scale=str(record.get("scale", "unknown")),
            seed=record.get("seed"),
            updates=record.get("updates"),
            artifact_sha256=str(record.get("artifact_sha256", "")),
            parameter_sha256=record.get("parameter_sha256"),
            parameter_count=record.get("parameter_count"),
            adapter_class="HistoricalEvidenceAdapter",
            qualification_status="HISTORICAL_EVIDENCE_ONLY",
            strict_state_dict_verified=False,
            supported_interfaces=("historical_receipt_audit",),
            unsupported_interfaces=("direct_v3_hydration",),
        ),
        None,
    )
