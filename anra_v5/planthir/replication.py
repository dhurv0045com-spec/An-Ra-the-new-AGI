"""V9 replication accounting, separable scientific lineage identities, and atomic attempt CAS custody."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence

from .archives import win_long_path
from .execution import dump_json_safe, sanitize_for_json, write_json_safe

TREATMENT_IDENTITY_SCHEMA = "anra-planthir-identity-treatment-v1"
STOCHASTIC_ANCESTRY_SCHEMA = "anra-planthir-identity-stochastic-v1"
SAMPLING_IDENTITY_SCHEMA = "anra-planthir-identity-sampling-v1"
EVALUATION_IDENTITY_SCHEMA = "anra-planthir-identity-evaluation-v1"
EXECUTION_IDENTITY_SCHEMA = "anra-planthir-identity-execution-v1"
SELECTION_IDENTITY_SCHEMA = "anra-planthir-identity-selection-v1"
RECEIPT_LINEAGE_SCHEMA = "anra-planthir-receipt-lineage-v1"
REPLICATION_ACCOUNTING_SCHEMA = "anra-planthir-replication-accounting-v1"
REPLICATION_MIGRATION_SIDECAR_SCHEMA = "anra-planthir-replication-migration-sidecar-v1"
RESERVATION_LEDGER_SCHEMA = "anra-planthir-attempt-reservation-ledger-v1"

VOLATILE_SCIENTIFIC_KEYS = frozenset(
    {
        "timestamp",
        "timestamp_utc",
        "updated_utc",
        "created_utc",
        "path",
        "abs_path",
        "checkpoint_path",
        "attempt_id",
        "job_id",
        "worker_id",
        "archive_path",
        "compression",
    }
)


class EstimandKind(str, Enum):
    """Canonical inferential estimands defining how experimental units are grouped or paired."""

    OPTIMIZER_EFFECT = "OPTIMIZER_EFFECT"
    INDEPENDENT_REPLICATION = "INDEPENDENT_REPLICATION"
    NEW_WORLD_TRANSFER = "NEW_WORLD_TRANSFER"
    EXACT_CONTINUATION = "EXACT_CONTINUATION"
    PAIRED_TREATMENT = "PAIRED_TREATMENT"


def _normalize_estimand(estimand: str | EstimandKind) -> str:
    if isinstance(estimand, EstimandKind):
        return estimand.value
    return EstimandKind(str(estimand)).value


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) > 0
    return True


def _strip_volatile(obj: Any) -> Any:
    """Recursively remove volatile execution keys before computing scientific identity digests."""

    if isinstance(obj, Mapping):
        return {
            str(k): _strip_volatile(v)
            for k, v in obj.items()
            if str(k) not in VOLATILE_SCIENTIFIC_KEYS
        }
    if isinstance(obj, (list, tuple)):
        return [_strip_volatile(x) for x in obj]
    return sanitize_for_json(obj)


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    clean = sanitize_for_json(dict(payload))
    encoded = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256(encoded).hexdigest()


def _as_str_tuple(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(str(x) for x in raw)
    return (str(raw),)


def _as_canonical_mapping(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    return dict(_strip_volatile(raw))


@dataclass(frozen=True, slots=True)
class TreatmentIdentity:
    """What algorithmic/architectural/curriculum intervention was executed."""

    architecture: str = ""
    active_param_map: Mapping[str, Any] = field(default_factory=dict)
    loss_terms: Mapping[str, Any] = field(default_factory=dict)
    optimizer_groups: Mapping[str, Any] = field(default_factory=dict)
    recipe: str = ""
    curriculum: Mapping[str, Any] | str = ""
    precision: str = ""
    exposure: Mapping[str, Any] | int | str = field(default_factory=dict)
    source_commit: str = ""
    schema: str = TREATMENT_IDENTITY_SCHEMA

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "architecture": str(self.architecture),
            "active_param_map": _as_canonical_mapping(self.active_param_map),
            "loss_terms": _as_canonical_mapping(self.loss_terms),
            "optimizer_groups": _as_canonical_mapping(self.optimizer_groups),
            "recipe": str(self.recipe),
            "curriculum": (
                str(self.curriculum)
                if isinstance(self.curriculum, str)
                else _as_canonical_mapping(self.curriculum)
            ),
            "precision": str(self.precision),
            "exposure": (
                _as_canonical_mapping(self.exposure)
                if isinstance(self.exposure, Mapping)
                else sanitize_for_json(self.exposure)
            ),
            "source_commit": str(self.source_commit),
        }

    @property
    def digest(self) -> str:
        return _canonical_digest(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        out = self.canonical_payload()
        out["digest"] = self.digest
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TreatmentIdentity":
        return cls(
            architecture=str(raw.get("architecture", "")),
            active_param_map=dict(raw.get("active_param_map", {}) or {}),
            loss_terms=dict(raw.get("loss_terms", {}) or {}),
            optimizer_groups=dict(raw.get("optimizer_groups", {}) or {}),
            recipe=str(raw.get("recipe", "")),
            curriculum=raw.get("curriculum", ""),
            precision=str(raw.get("precision", "")),
            exposure=raw.get("exposure", {}),
            source_commit=str(raw.get("source_commit", "")),
            schema=str(raw.get("schema", TREATMENT_IDENTITY_SCHEMA)),
        )


@dataclass(frozen=True, slots=True)
class StochasticAncestryIdentity:
    """Separate initialization state vs data-order/fork streams vs world draws."""

    initial_param_digest: str = ""
    init_rng_seed: int | str | None = None
    data_order_stream: str = ""
    augmentation_stream: str = ""
    parent_checkpoint_digest: str | None = None
    fork_update: int | None = None
    world_generator_id: str = ""
    draw_ids: tuple[str, ...] = ()
    schema: str = STOCHASTIC_ANCESTRY_SCHEMA

    def init_lineage_payload(self) -> dict[str, Any]:
        return {
            "schema": f"{self.schema}:init",
            "initial_param_digest": str(self.initial_param_digest),
            "parent_checkpoint_digest": (
                str(self.parent_checkpoint_digest) if self.parent_checkpoint_digest is not None else None
            ),
            "fork_update": int(self.fork_update) if self.fork_update is not None else None,
        }

    @property
    def init_lineage_digest(self) -> str:
        """Digest of initial weights/parent state (immune to renaming seed labels on copied weights)."""

        return _canonical_digest(self.init_lineage_payload())

    @property
    def data_stream_digest(self) -> str:
        return _canonical_digest(
            {
                "schema": f"{self.schema}:data",
                "data_order_stream": str(self.data_order_stream),
                "augmentation_stream": str(self.augmentation_stream),
                "world_generator_id": str(self.world_generator_id),
                "draw_ids": list(self.draw_ids),
            }
        )

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "initial_param_digest": str(self.initial_param_digest),
            "init_rng_seed": sanitize_for_json(self.init_rng_seed),
            "data_order_stream": str(self.data_order_stream),
            "augmentation_stream": str(self.augmentation_stream),
            "parent_checkpoint_digest": (
                str(self.parent_checkpoint_digest) if self.parent_checkpoint_digest is not None else None
            ),
            "fork_update": int(self.fork_update) if self.fork_update is not None else None,
            "world_generator_id": str(self.world_generator_id),
            "draw_ids": [str(x) for x in self.draw_ids],
        }

    @property
    def digest(self) -> str:
        return _canonical_digest(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        out = self.canonical_payload()
        out["init_lineage_digest"] = self.init_lineage_digest
        out["data_stream_digest"] = self.data_stream_digest
        out["digest"] = self.digest
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "StochasticAncestryIdentity":
        fork_upd = raw.get("fork_update")
        return cls(
            initial_param_digest=str(raw.get("initial_param_digest", "")),
            init_rng_seed=raw.get("init_rng_seed"),
            data_order_stream=str(raw.get("data_order_stream", "")),
            augmentation_stream=str(raw.get("augmentation_stream", "")),
            parent_checkpoint_digest=(
                str(raw["parent_checkpoint_digest"]) if raw.get("parent_checkpoint_digest") is not None else None
            ),
            fork_update=int(fork_upd) if fork_upd is not None else None,
            world_generator_id=str(raw.get("world_generator_id", "")),
            draw_ids=_as_str_tuple(raw.get("draw_ids")),
            schema=str(raw.get("schema", STOCHASTIC_ANCESTRY_SCHEMA)),
        )


@dataclass(frozen=True, slots=True)
class SamplingIdentity:
    """Latent world, parent, renderer orbit, intervention group, and raw vs transformed input commitments."""

    latent_world_digest: str = ""
    parent_id: str = ""
    renderer_orbit: str = ""
    intervention_group: str = ""
    original_input_digest: str = ""
    transformed_input_digest: str = ""
    schema: str = SAMPLING_IDENTITY_SCHEMA

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "latent_world_digest": str(self.latent_world_digest),
            "parent_id": str(self.parent_id),
            "renderer_orbit": str(self.renderer_orbit),
            "intervention_group": str(self.intervention_group),
            "original_input_digest": str(self.original_input_digest),
            "transformed_input_digest": str(self.transformed_input_digest),
        }

    @property
    def digest(self) -> str:
        return _canonical_digest(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        out = self.canonical_payload()
        out["digest"] = self.digest
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SamplingIdentity":
        return cls(
            latent_world_digest=str(raw.get("latent_world_digest", "")),
            parent_id=str(raw.get("parent_id", "")),
            renderer_orbit=str(raw.get("renderer_orbit", "")),
            intervention_group=str(raw.get("intervention_group", "")),
            original_input_digest=str(raw.get("original_input_digest", "")),
            transformed_input_digest=str(raw.get("transformed_input_digest", "")),
            schema=str(raw.get("schema", SAMPLING_IDENTITY_SCHEMA)),
        )


@dataclass(frozen=True, slots=True)
class EvaluationIdentity:
    """Evaluation prompts, private task commitment, decoder, scorer, and budget."""

    public_prompts_digest: str = ""
    private_task_commitment: str = ""
    decoder_id: str = ""
    scorer_version: str = ""
    eval_budget: Mapping[str, Any] | int | str = field(default_factory=dict)
    schema: str = EVALUATION_IDENTITY_SCHEMA

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "public_prompts_digest": str(self.public_prompts_digest),
            "private_task_commitment": str(self.private_task_commitment),
            "decoder_id": str(self.decoder_id),
            "scorer_version": str(self.scorer_version),
            "eval_budget": (
                _as_canonical_mapping(self.eval_budget)
                if isinstance(self.eval_budget, Mapping)
                else sanitize_for_json(self.eval_budget)
            ),
        }

    @property
    def digest(self) -> str:
        return _canonical_digest(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        out = self.canonical_payload()
        out["digest"] = self.digest
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EvaluationIdentity":
        return cls(
            public_prompts_digest=str(raw.get("public_prompts_digest", "")),
            private_task_commitment=str(raw.get("private_task_commitment", "")),
            decoder_id=str(raw.get("decoder_id", "")),
            scorer_version=str(raw.get("scorer_version", "")),
            eval_budget=raw.get("eval_budget", {}),
            schema=str(raw.get("schema", EVALUATION_IDENTITY_SCHEMA)),
        )


@dataclass(frozen=True, slots=True)
class ExecutionIdentity:
    """Operational execution telemetry (intentionally excluded from scientific identity hashes)."""

    job_id: str = ""
    attempt_id: str = ""
    worker_id: str = ""
    restart_chain: tuple[str, ...] = ()
    hardware: str = ""
    wall_clock_seconds: float = 0.0
    spent_gpu_hours: float = 0.0
    avoided_gpu_hours: float = 0.0
    updates_billed: int = 0
    stream_cursor: Mapping[str, Any] | int | None = None
    accum_position: int | None = None
    rng_state_digest: str | None = None
    schema: str = EXECUTION_IDENTITY_SCHEMA

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "job_id": str(self.job_id),
            "attempt_id": str(self.attempt_id),
            "worker_id": str(self.worker_id),
            "restart_chain": [str(x) for x in self.restart_chain],
            "hardware": str(self.hardware),
            "wall_clock_seconds": float(self.wall_clock_seconds),
            "spent_gpu_hours": float(self.spent_gpu_hours),
            "avoided_gpu_hours": float(self.avoided_gpu_hours),
            "updates_billed": int(self.updates_billed),
            "stream_cursor": sanitize_for_json(self.stream_cursor),
            "accum_position": int(self.accum_position) if self.accum_position is not None else None,
            "rng_state_digest": str(self.rng_state_digest) if self.rng_state_digest is not None else None,
        }

    @property
    def digest(self) -> str:
        return _canonical_digest(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        out = self.canonical_payload()
        out["digest"] = self.digest
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExecutionIdentity":
        acc = raw.get("accum_position")
        return cls(
            job_id=str(raw.get("job_id", "")),
            attempt_id=str(raw.get("attempt_id", "")),
            worker_id=str(raw.get("worker_id", "")),
            restart_chain=_as_str_tuple(raw.get("restart_chain")),
            hardware=str(raw.get("hardware", "")),
            wall_clock_seconds=float(raw.get("wall_clock_seconds", 0.0) or 0.0),
            spent_gpu_hours=float(raw.get("spent_gpu_hours", 0.0) or 0.0),
            avoided_gpu_hours=float(raw.get("avoided_gpu_hours", 0.0) or 0.0),
            updates_billed=int(raw.get("updates_billed", 0) or 0),
            stream_cursor=raw.get("stream_cursor"),
            accum_position=int(acc) if acc is not None else None,
            rng_state_digest=(str(raw["rng_state_digest"]) if raw.get("rng_state_digest") is not None else None),
            schema=str(raw.get("schema", EXECUTION_IDENTITY_SCHEMA)),
        )


@dataclass(frozen=True, slots=True)
class SelectionIdentity:
    """Adaptive decision rule and consulted-panel provenance."""

    decision_rule_id: str = ""
    consulted_panels: tuple[str, ...] = ()
    chooser_digest: str = ""
    nomination_time_utc: str = ""
    schema: str = SELECTION_IDENTITY_SCHEMA

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "decision_rule_id": str(self.decision_rule_id),
            "consulted_panels": [str(x) for x in self.consulted_panels],
            "chooser_digest": str(self.chooser_digest),
            "nomination_time_utc": str(self.nomination_time_utc),
        }

    @property
    def digest(self) -> str:
        return _canonical_digest(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        out = self.canonical_payload()
        out["digest"] = self.digest
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SelectionIdentity":
        return cls(
            decision_rule_id=str(raw.get("decision_rule_id", "")),
            consulted_panels=_as_str_tuple(raw.get("consulted_panels")),
            chooser_digest=str(raw.get("chooser_digest", "")),
            nomination_time_utc=str(raw.get("nomination_time_utc", "")),
            schema=str(raw.get("schema", SELECTION_IDENTITY_SCHEMA)),
        )


@dataclass(frozen=True, slots=True)
class ScientificReceiptLineage:
    """Full 6-identity lineage attached to an exported receipt."""

    treatment: TreatmentIdentity
    stochastic_ancestry: StochasticAncestryIdentity
    sampling: SamplingIdentity
    evaluation: EvaluationIdentity
    execution: ExecutionIdentity = field(default_factory=ExecutionIdentity)
    selection: SelectionIdentity = field(default_factory=SelectionIdentity)
    campaign_id: str = "default"
    final_state_digest: str = ""
    archive_kind: str = "exact_resume"  # "exact_resume" | "weights_only" | "unknown"
    schema: str = RECEIPT_LINEAGE_SCHEMA

    def validate_required_anchors(self, estimand: str | EstimandKind = EstimandKind.INDEPENDENT_REPLICATION) -> dict[str, Any]:
        """Validate required provenance anchors without guessing uniqueness when fields are absent."""

        est = _normalize_estimand(estimand)
        missing: list[str] = []
        if not _nonempty(self.treatment.architecture):
            missing.append("treatment.architecture")
        if not _nonempty(self.treatment.optimizer_groups):
            missing.append("treatment.optimizer_groups")
        if not _nonempty(self.evaluation.public_prompts_digest) and not _nonempty(self.evaluation.private_task_commitment):
            missing.append("evaluation.public_prompts_digest|private_task_commitment")

        if est == EstimandKind.INDEPENDENT_REPLICATION.value:
            if not _nonempty(self.stochastic_ancestry.initial_param_digest):
                missing.append("stochastic_ancestry.initial_param_digest")
            if self.stochastic_ancestry.init_rng_seed is None or str(self.stochastic_ancestry.init_rng_seed).strip() == "":
                missing.append("stochastic_ancestry.init_rng_seed")
            if not _nonempty(self.stochastic_ancestry.data_order_stream):
                missing.append("stochastic_ancestry.data_order_stream")
        elif est in (EstimandKind.OPTIMIZER_EFFECT.value, EstimandKind.PAIRED_TREATMENT.value):
            if not _nonempty(self.stochastic_ancestry.initial_param_digest):
                missing.append("stochastic_ancestry.initial_param_digest")
            if not _nonempty(self.stochastic_ancestry.data_order_stream):
                missing.append("stochastic_ancestry.data_order_stream")
        elif est == EstimandKind.NEW_WORLD_TRANSFER.value:
            if not _nonempty(self.sampling.latent_world_digest) and not _nonempty(self.stochastic_ancestry.world_generator_id):
                missing.append("sampling.latent_world_digest|stochastic_ancestry.world_generator_id")
        elif est == EstimandKind.EXACT_CONTINUATION.value:
            if self.archive_kind == "weights_only":
                missing.append("archive_kind=weights_only_cannot_support_exact_continuation")
            if self.execution.stream_cursor is None:
                missing.append("execution.stream_cursor")
            if self.execution.accum_position is None:
                missing.append("execution.accum_position")
            if not _nonempty(self.execution.rng_state_digest):
                missing.append("execution.rng_state_digest")

        if missing:
            return {
                "ok": False,
                "status": "UNKNOWN_DEPENDENCE",
                "estimand": est,
                "missing_fields": missing,
                "supports_frozen_testing": bool(self.archive_kind in ("exact_resume", "weights_only")),
            }
        return {
            "ok": True,
            "status": "VALID",
            "estimand": est,
            "missing_fields": [],
            "supports_frozen_testing": bool(self.archive_kind in ("exact_resume", "weights_only")),
        }

    def reservation_key(self) -> str:
        """Canonical atomic reservation key: (campaign, treatment, stochastic_ancestry, exposure, evaluation)."""

        return _canonical_digest(
            {
                "schema": "anra-planthir-reservation-key-v1",
                "campaign_id": str(self.campaign_id),
                "treatment_digest": self.treatment.digest,
                "stochastic_ancestry_digest": self.stochastic_ancestry.digest,
                "exposure": (
                    _as_canonical_mapping(self.treatment.exposure)
                    if isinstance(self.treatment.exposure, Mapping)
                    else sanitize_for_json(self.treatment.exposure)
                ),
                "evaluation_digest": self.evaluation.digest,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "campaign_id": str(self.campaign_id),
            "final_state_digest": str(self.final_state_digest),
            "archive_kind": str(self.archive_kind),
            "reservation_key": self.reservation_key(),
            "treatment": self.treatment.to_dict(),
            "stochastic_ancestry": self.stochastic_ancestry.to_dict(),
            "sampling": self.sampling.to_dict(),
            "evaluation": self.evaluation.to_dict(),
            "execution": self.execution.to_dict(),
            "selection": self.selection.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ScientificReceiptLineage":
        src = raw.get("lineage") if isinstance(raw.get("lineage"), Mapping) else raw
        if not isinstance(src, Mapping):
            src = {}
        return cls(
            treatment=TreatmentIdentity.from_dict(dict(src.get("treatment", {}) or {})),
            stochastic_ancestry=StochasticAncestryIdentity.from_dict(dict(src.get("stochastic_ancestry", {}) or {})),
            sampling=SamplingIdentity.from_dict(dict(src.get("sampling", {}) or {})),
            evaluation=EvaluationIdentity.from_dict(dict(src.get("evaluation", {}) or {})),
            execution=ExecutionIdentity.from_dict(dict(src.get("execution", {}) or {})),
            selection=SelectionIdentity.from_dict(dict(src.get("selection", {}) or {})),
            campaign_id=str(src.get("campaign_id", raw.get("campaign_id", "default"))),
            final_state_digest=str(src.get("final_state_digest", raw.get("final_state_digest", ""))),
            archive_kind=str(src.get("archive_kind", raw.get("archive_kind", "exact_resume"))),
            schema=str(src.get("schema", RECEIPT_LINEAGE_SCHEMA)),
        )


def comparison_key_for_estimand(
    lineage: ScientificReceiptLineage,
    estimand: str | EstimandKind = EstimandKind.INDEPENDENT_REPLICATION,
) -> dict[str, Any]:
    """Derive canonical comparison/pairing/inference unit keys for the declared estimand."""

    est = _normalize_estimand(estimand)
    if est in (EstimandKind.OPTIMIZER_EFFECT.value, EstimandKind.PAIRED_TREATMENT.value):
        pair_key = _canonical_digest(
            {
                "estimand": est,
                "initial_param_digest": lineage.stochastic_ancestry.initial_param_digest,
                "init_rng_seed": sanitize_for_json(lineage.stochastic_ancestry.init_rng_seed),
                "data_stream_digest": lineage.stochastic_ancestry.data_stream_digest,
                "evaluation_digest": lineage.evaluation.digest,
            }
        )
        return {
            "estimand": est,
            "mode": "PAIRED_WITHOUT_DEDUP",
            "pair_key": pair_key,
            "treatment_digest": lineage.treatment.digest,
            "inference_unit_key": pair_key,
        }
    if est == EstimandKind.NEW_WORLD_TRANSFER.value:
        world_key = _canonical_digest(
            {
                "estimand": est,
                "latent_world_digest": lineage.sampling.latent_world_digest,
                "world_generator_id": lineage.stochastic_ancestry.world_generator_id,
            }
        )
        return {
            "estimand": est,
            "mode": "DISTINCT_WORLD_ROOTS",
            "world_key": world_key,
            "treatment_digest": lineage.treatment.digest,
            "inference_unit_key": f"{lineage.treatment.digest}:{world_key}",
        }
    # INDEPENDENT_REPLICATION default
    rep_key = _canonical_digest(
        {
            "estimand": est,
            "treatment_digest": lineage.treatment.digest,
            "init_lineage_digest": lineage.stochastic_ancestry.init_lineage_digest,
            "data_stream_digest": lineage.stochastic_ancestry.data_stream_digest,
        }
    )
    return {
        "estimand": est,
        "mode": "INDEPENDENT_REPLICATION_GROUPS",
        "init_lineage_digest": lineage.stochastic_ancestry.init_lineage_digest,
        "data_stream_digest": lineage.stochastic_ancestry.data_stream_digest,
        "treatment_digest": lineage.treatment.digest,
        "inference_unit_key": rep_key,
    }


def validate_exact_continuation_lineage(
    parent_lineage: ScientificReceiptLineage,
    child_lineage: ScientificReceiptLineage,
) -> dict[str, Any]:
    """Enforce exact continuation invariants (optimizer owner, cursor, accum position, RNG state)."""

    defects: list[str] = []
    if parent_lineage.archive_kind == "weights_only" or child_lineage.archive_kind == "weights_only":
        defects.append("WEIGHTS_ONLY_CANNOT_RESUME_EXACTLY")
    if parent_lineage.treatment.optimizer_groups != child_lineage.treatment.optimizer_groups:
        defects.append("EXACT_CONTINUATION_OPTIMIZER_OWNER_CHANGED")
    if parent_lineage.execution.stream_cursor is None or child_lineage.execution.stream_cursor is None:
        defects.append("EXACT_CONTINUATION_MISSING_STREAM_CURSOR")
    elif child_lineage.execution.stream_cursor != parent_lineage.execution.stream_cursor:
        defects.append("EXACT_CONTINUATION_STREAM_CURSOR_MISMATCH")
    if parent_lineage.execution.accum_position is None or child_lineage.execution.accum_position is None:
        defects.append("EXACT_CONTINUATION_MISSING_ACCUM_POSITION")
    elif int(child_lineage.execution.accum_position) != int(parent_lineage.execution.accum_position):
        defects.append("EXACT_CONTINUATION_ACCUM_POSITION_MISMATCH")
    if not _nonempty(parent_lineage.execution.rng_state_digest) or not _nonempty(child_lineage.execution.rng_state_digest):
        defects.append("EXACT_CONTINUATION_MISSING_RNG_STATE")
    elif child_lineage.execution.rng_state_digest != parent_lineage.execution.rng_state_digest:
        defects.append("EXACT_CONTINUATION_RNG_STATE_MISMATCH")

    return {
        "valid": not defects,
        "defects": defects,
        "parent_init_lineage_digest": parent_lineage.stochastic_ancestry.init_lineage_digest,
        "child_init_lineage_digest": child_lineage.stochastic_ancestry.init_lineage_digest,
        "parent_identity_preserved": (
            parent_lineage.stochastic_ancestry.init_lineage_digest
            == child_lineage.stochastic_ancestry.init_lineage_digest
        ),
    }


def compute_correlated_mean_variance(
    *,
    sigma_sq: float,
    n_groups: int,
    m_per_group: int,
    rho: float,
) -> dict[str, Any]:
    """Compute true correlated mean variance sigma^2 * [1 + (m - 1) * rho] / (n * m)."""

    n = int(n_groups)
    m = int(m_per_group)
    if n <= 0 or m <= 0:
        raise ValueError("n_groups and m_per_group must be >= 1")
    r = float(rho)
    s2 = float(sigma_sq)
    if s2 < 0.0:
        raise ValueError("sigma_sq must be non-negative")
    true_var = s2 * (1.0 + (m - 1) * r) / float(n * m)
    naive_var = s2 / float(n * m)
    ratio = (true_var / naive_var) if naive_var > 0 else 1.0
    return {
        "sigma_sq": s2,
        "n_groups": n,
        "m_per_group": m,
        "rho": r,
        "true_mean_variance": true_var,
        "naive_mean_variance": naive_var,
        "true_se": math.sqrt(max(0.0, true_var)),
        "naive_se": math.sqrt(max(0.0, naive_var)),
        "variance_inflation_factor": ratio,
        "naive_se_underestimation_factor": math.sqrt(max(0.0, ratio)),
    }


def count_independent_replication_groups(
    receipts: Sequence[Mapping[str, Any]],
    *,
    estimand: str | EstimandKind = EstimandKind.INDEPENDENT_REPLICATION,
    resolved_hypotheses_count: int | None = None,
    unresolved_hypotheses_count: int | None = None,
) -> dict[str, Any]:
    """Count completed jobs separately from independent replication groups, pairs, and repeatability retries."""

    est = _normalize_estimand(estimand)
    completed_jobs = 0
    unknown_claims: list[dict[str, Any]] = []
    init_lineage_groups: set[str] = set()
    data_stream_groups: set[str] = set()
    evaluation_panels: set[str] = set()
    rep_groups: set[str] = set()
    seen_rep_unit_counts: dict[str, int] = {}
    paired_map: dict[str, set[str]] = {}
    seed_name_to_init_digests: dict[str, set[str]] = {}
    init_digest_to_seed_names: dict[str, set[str]] = {}
    init_digest_to_data_streams: dict[str, set[str]] = {}
    seed_name_to_data_streams: dict[str, set[str]] = {}
    spent_gpu_hours = 0.0
    avoided_gpu_hours = 0.0

    for idx, raw in enumerate(receipts):
        if not isinstance(raw, Mapping):
            continue
        status = str(raw.get("status", "COMPLETED")).upper()
        if status in ("FAILED", "REJECTED", "CANCELLED"):
            continue
        completed_jobs += 1
        lineage = ScientificReceiptLineage.from_dict(raw)
        spent_gpu_hours += float(lineage.execution.spent_gpu_hours or 0.0)
        avoided_gpu_hours += float(lineage.execution.avoided_gpu_hours or 0.0)

        anchor_check = lineage.validate_required_anchors(est)
        claim_id = str(
            lineage.execution.job_id or raw.get("job_id") or raw.get("claim_id") or f"receipt_{idx}"
        )
        if not anchor_check["ok"]:
            unknown_claims.append(
                {
                    "claim_id": claim_id,
                    "status": "UNKNOWN_DEPENDENCE",
                    "missing_fields": anchor_check["missing_fields"],
                    "supports_frozen_testing": anchor_check["supports_frozen_testing"],
                }
            )
            continue

        init_dig = lineage.stochastic_ancestry.init_lineage_digest
        data_dig = lineage.stochastic_ancestry.data_stream_digest
        eval_dig = lineage.evaluation.digest
        seed_label = str(lineage.stochastic_ancestry.init_rng_seed)

        init_lineage_groups.add(init_dig)
        data_stream_groups.add(data_dig)
        evaluation_panels.add(eval_dig)
        seed_name_to_init_digests.setdefault(seed_label, set()).add(init_dig)
        init_digest_to_seed_names.setdefault(init_dig, set()).add(seed_label)
        init_digest_to_data_streams.setdefault(init_dig, set()).add(data_dig)
        seed_name_to_data_streams.setdefault(seed_label, set()).add(data_dig)

        unit = comparison_key_for_estimand(lineage, est)
        u_key = str(unit["inference_unit_key"])
        if u_key not in seen_rep_unit_counts:
            rep_groups.add(u_key)
            seen_rep_unit_counts[u_key] = 1
        else:
            seen_rep_unit_counts[u_key] += 1

        pair_key = comparison_key_for_estimand(lineage, EstimandKind.PAIRED_TREATMENT)["pair_key"]
        paired_map.setdefault(str(pair_key), set()).add(lineage.treatment.digest)

    repeatability_observations = sum(max(0, c - 1) for c in seen_rep_unit_counts.values())
    paired_comparison_groups = sum(1 for tset in paired_map.values() if len(tset) >= 2)
    copied_init_state_with_varied_seed_names = any(
        len(snames) > 1 for snames in init_digest_to_seed_names.values()
    )
    varied_data_order_with_fixed_seed_names = any(
        len(dstreams) > 1 for dstreams in seed_name_to_data_streams.values()
    )
    forked_into_multiple_data_streams = any(
        len(dstreams) > 1 for dstreams in init_digest_to_data_streams.values()
    )
    data_reuse_detected = len(data_stream_groups) < len(init_lineage_groups) or repeatability_observations > 0
    independent_eligible = (
        completed_jobs > 0
        and len(rep_groups) > 0
        and len(unknown_claims) == 0
    )

    resolved_n = int(resolved_hypotheses_count) if resolved_hypotheses_count is not None else len(rep_groups)
    unresolved_n = int(unresolved_hypotheses_count) if unresolved_hypotheses_count is not None else len(unknown_claims)
    rate = (float(resolved_n) / spent_gpu_hours) if spent_gpu_hours > 0.0 else None

    return {
        "schema": REPLICATION_ACCOUNTING_SCHEMA,
        "estimand": est,
        "completed_jobs": completed_jobs,
        "independent_replication_groups": len(rep_groups),
        "init_lineage_groups": len(init_lineage_groups),
        "data_stream_groups": len(data_stream_groups),
        "evaluation_panels": len(evaluation_panels),
        "paired_comparison_groups": paired_comparison_groups,
        "repeatability_observations": repeatability_observations,
        "unknown_dependence_claims": len(unknown_claims),
        "unknown_claims": unknown_claims,
        "independent_replication_eligible": bool(independent_eligible),
        "data_reuse_detected": bool(data_reuse_detected),
        "copied_init_state_with_varied_seed_names": bool(copied_init_state_with_varied_seed_names),
        "varied_data_order_with_fixed_seed_names": bool(varied_data_order_with_fixed_seed_names),
        "forked_into_multiple_data_streams": bool(forked_into_multiple_data_streams),
        "spent_gpu_hours": round(spent_gpu_hours, 6),
        "avoided_gpu_hours": round(avoided_gpu_hours, 6),
        "acquisition_efficiency": {
            "metric": "independently_resolved_hypotheses_per_gpu_hour",
            "informational_only": True,
            "numerator_resolved_hypotheses": resolved_n,
            "denominator_spent_gpu_hours": round(spent_gpu_hours, 6),
            "unresolved_count": unresolved_n,
            "rate": round(rate, 6) if rate is not None else None,
        },
    }


def _load_receipts_from_source(source: Path | str | Sequence[Path | str]) -> list[tuple[Path, dict[str, Any]]]:
    paths: list[Path] = []
    if isinstance(source, (Path, str)):
        root = win_long_path(Path(source))
        if root.is_dir():
            paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".json", ".jsonl"))
        elif root.is_file():
            paths = [root]
    else:
        for p in source:
            pp = win_long_path(Path(p))
            if pp.is_file():
                paths.append(pp)
        paths = sorted(paths)

    loaded: list[tuple[Path, dict[str, Any]]] = []
    for p in paths:
        if p.name == "REPLICATION_MIGRATION_SIDECAR.json" or p.name == "REPLICATION_ACCOUNTING.json":
            continue
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                s = line.strip()
                if s:
                    loaded.append((p, json.loads(s)))
        else:
            doc = json.loads(text)
            if isinstance(doc, Mapping):
                loaded.append((p, dict(doc)))
            elif isinstance(doc, list):
                for item in doc:
                    if isinstance(item, Mapping):
                        loaded.append((p, dict(item)))
    return loaded


def recompute_replication_accounting_from_receipts(
    receipt_source: Path | str | Sequence[Path | str],
    *,
    estimand: str | EstimandKind = EstimandKind.INDEPENDENT_REPLICATION,
    emit_migration_sidecar: Path | str | None = None,
) -> dict[str, Any]:
    """Recompute all replication group counts cleanly from exported receipts on disk."""

    loaded = _load_receipts_from_source(receipt_source)
    receipts = [doc for _, doc in loaded]
    summary = count_independent_replication_groups(receipts, estimand=estimand)
    migration_records: list[dict[str, Any]] = []
    for idx, (src_path, doc) in enumerate(loaded):
        has_v9 = isinstance(doc.get("lineage"), Mapping) or (
            isinstance(doc.get("treatment"), Mapping) and isinstance(doc.get("stochastic_ancestry"), Mapping)
        )
        if not has_v9:
            migration_records.append(
                {
                    "source_file": src_path.name,
                    "index": idx,
                    "job_id": str(doc.get("job_id", f"historical_{idx}")),
                    "migration_status": "UNKNOWN_DEPENDENCE",
                    "historical_reader_preserved": True,
                }
            )
    if emit_migration_sidecar is not None:
        sidecar_path = Path(emit_migration_sidecar)
        sidecar_payload = {
            "schema": REPLICATION_MIGRATION_SIDECAR_SCHEMA,
            "generated_utc": _utc_now(),
            "historical_records_needing_lineage_count": len(migration_records),
            "historical_records": migration_records,
            "summary": summary,
        }
        write_json_safe(sidecar_path, sidecar_payload, indent=2, atomic=True)
        summary["migration_sidecar_path"] = str(sidecar_path)
    summary["historical_records_needing_lineage_count"] = len(migration_records)
    return summary


class AttemptReservationLedger:
    """Atomic file-locked reservation + immutable attempt publish + single compare-and-swap winner selection."""

    def __init__(self, root_dir: Path | str, *, lock_timeout_seconds: float = 10.0) -> None:
        self.root_dir = Path(root_dir)
        win_long_path(self.root_dir).mkdir(parents=True, exist_ok=True)
        self.attempts_dir = self.root_dir / "attempts"
        win_long_path(self.attempts_dir).mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.root_dir / "RESERVATION_LEDGER.json"
        self.lock_path = self.root_dir / ".reservation.lock"
        self.lock_timeout_seconds = float(lock_timeout_seconds)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        lp = win_long_path(self.lock_path)
        deadline = time.monotonic() + self.lock_timeout_seconds
        fd: int | None = None
        while True:
            try:
                fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(fd, f"{os.getpid()}".encode("ascii"))
                break
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"TIMEOUT_ACQUIRING_RESERVATION_LOCK:{self.lock_path}")
                time.sleep(0.01)
        try:
            yield
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                lp.unlink()
            except FileNotFoundError:
                pass

    def _load_unsafe(self) -> dict[str, Any]:
        lp = win_long_path(self.ledger_path)
        if lp.is_file():
            doc = json.loads(lp.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping):
                return dict(doc)
        return {
            "schema": RESERVATION_LEDGER_SCHEMA,
            "updated_utc": _utc_now(),
            "reservations": {},
        }

    def _save_unsafe(self, doc: Mapping[str, Any]) -> None:
        payload = dict(doc)
        payload["schema"] = RESERVATION_LEDGER_SCHEMA
        payload["updated_utc"] = _utc_now()
        write_json_safe(self.ledger_path, payload, indent=2, atomic=True)

    def reserve(
        self,
        campaign_id: str,
        lineage: ScientificReceiptLineage,
        *,
        intent: str = "NEW_INDEPENDENT",
        reserve_seed_queue: list[int] | None = None,
        preregistered_before_results: bool = False,
    ) -> dict[str, Any]:
        """Atomically reserve (campaign, treatment, stochastic_ancestry, exposure, evaluation)."""

        cur_lineage = replace(lineage, campaign_id=str(campaign_id))
        key = cur_lineage.reservation_key()
        with self._locked():
            doc = self._load_unsafe()
            reservations = dict(doc.get("reservations", {}))
            if key not in reservations:
                reservations[key] = {
                    "reservation_key": key,
                    "campaign_id": str(campaign_id),
                    "treatment_digest": cur_lineage.treatment.digest,
                    "stochastic_ancestry_digest": cur_lineage.stochastic_ancestry.digest,
                    "evaluation_digest": cur_lineage.evaluation.digest,
                    "status": "RESERVED",
                    "winning_attempt_id": None,
                    "attempts": [],
                    "repeatability_attempts": [],
                    "created_utc": _utc_now(),
                }
                doc["reservations"] = reservations
                self._save_unsafe(doc)
                return {
                    "reservation_key": key,
                    "acquired": True,
                    "classification": "NEW_RESERVATION",
                    "seed_substituted": False,
                    "assigned_seed": cur_lineage.stochastic_ancestry.init_rng_seed,
                    "reservation": reservations[key],
                }

            # Already held: classify without silently substituting a seed
            if reserve_seed_queue and preregistered_before_results:
                while reserve_seed_queue:
                    nxt_seed = reserve_seed_queue.pop(0)
                    cand_anc = replace(cur_lineage.stochastic_ancestry, init_rng_seed=nxt_seed)
                    cand_lin = replace(cur_lineage, stochastic_ancestry=cand_anc)
                    cand_key = cand_lin.reservation_key()
                    if cand_key not in reservations:
                        reservations[cand_key] = {
                            "reservation_key": cand_key,
                            "campaign_id": str(campaign_id),
                            "treatment_digest": cand_lin.treatment.digest,
                            "stochastic_ancestry_digest": cand_lin.stochastic_ancestry.digest,
                            "evaluation_digest": cand_lin.evaluation.digest,
                            "status": "RESERVED",
                            "winning_attempt_id": None,
                            "attempts": [],
                            "repeatability_attempts": [],
                            "created_utc": _utc_now(),
                        }
                        doc["reservations"] = reservations
                        self._save_unsafe(doc)
                        return {
                            "reservation_key": cand_key,
                            "acquired": True,
                            "classification": "PREREGISTERED_RESERVE_SEED",
                            "seed_substituted": True,
                            "assigned_seed": nxt_seed,
                            "reservation": reservations[cand_key],
                        }

            existing = dict(reservations[key])
            intent_u = str(intent).strip().upper()
            if existing.get("winning_attempt_id") is not None:
                cls_name = (
                    "INTENTIONAL_REPEATABILITY"
                    if intent_u == "INTENTIONAL_REPEATABILITY"
                    else "PREVIOUSLY_EXECUTED_REUSE"
                )
            else:
                cls_name = (
                    "INTENTIONAL_REPEATABILITY"
                    if intent_u == "INTENTIONAL_REPEATABILITY"
                    else "RETRY"
                )
            return {
                "reservation_key": key,
                "acquired": False,
                "classification": cls_name,
                "seed_substituted": False,
                "assigned_seed": cur_lineage.stochastic_ancestry.init_rng_seed,
                "reservation": existing,
            }

    def publish_attempt(self, reservation_key: str, attempt_receipt: Mapping[str, Any]) -> Path:
        """Write an immutable attempt receipt on disk before winner CAS selection."""

        attempt_id = str(attempt_receipt.get("attempt_id", "")).strip()
        if not attempt_id:
            raise ValueError("attempt_receipt requires non-empty attempt_id")
        safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in attempt_id)
        out_path = self.attempts_dir / f"{safe_id}.json"
        payload = {
            **dict(sanitize_for_json(attempt_receipt)),
            "reservation_key": str(reservation_key),
            "published_utc": str(attempt_receipt.get("published_utc") or _utc_now()),
        }
        body_digest = _canonical_digest({k: v for k, v in payload.items() if k != "published_utc"})
        payload["attempt_digest"] = body_digest

        with self._locked():
            lp = win_long_path(out_path)
            if lp.is_file():
                existing = json.loads(lp.read_text(encoding="utf-8"))
                if existing.get("attempt_digest") != body_digest:
                    raise ValueError(f"IMMUTABLE_ATTEMPT_MUTATION_FORBIDDEN:{attempt_id}")
            else:
                write_json_safe(out_path, payload, indent=2, atomic=True)

            doc = self._load_unsafe()
            reservations = dict(doc.get("reservations", {}))
            entry = dict(reservations.get(str(reservation_key), {"reservation_key": str(reservation_key), "attempts": [], "repeatability_attempts": [], "status": "RESERVED", "winning_attempt_id": None}))
            attempts = list(entry.get("attempts", []))
            if attempt_id not in attempts:
                attempts.append(attempt_id)
            entry["attempts"] = attempts
            reservations[str(reservation_key)] = entry
            doc["reservations"] = reservations
            self._save_unsafe(doc)
        return out_path

    def select_winning_attempt(
        self,
        reservation_key: str,
        attempt_id: str,
        *,
        verified_checkpoint_sha256: str,
        verified_export_sha256: str,
    ) -> dict[str, Any]:
        """Single atomic compare-and-swap selecting the winning attempt after custody verification."""

        if not _nonempty(verified_checkpoint_sha256) or not _nonempty(verified_export_sha256):
            raise ValueError("CAS_REQUIRES_VERIFIED_CHECKPOINT_AND_EXPORT_SHA256")
        safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(attempt_id))
        att_path = win_long_path(self.attempts_dir / f"{safe_id}.json")
        if not att_path.is_file():
            raise FileNotFoundError(f"MISSING_PUBLISHED_ATTEMPT:{attempt_id}")
        att_doc = json.loads(att_path.read_text(encoding="utf-8"))

        with self._locked():
            doc = self._load_unsafe()
            reservations = dict(doc.get("reservations", {}))
            if str(reservation_key) not in reservations:
                raise KeyError(f"UNKNOWN_RESERVATION:{reservation_key}")
            entry = dict(reservations[str(reservation_key)])
            winner = entry.get("winning_attempt_id")
            if winner is None:
                entry["winning_attempt_id"] = str(attempt_id)
                entry["status"] = "SELECTED"
                entry["winning_checkpoint_sha256"] = str(verified_checkpoint_sha256)
                entry["winning_export_sha256"] = str(verified_export_sha256)
                entry["winning_final_state_digest"] = str(att_doc.get("final_state_digest", ""))
                entry["billed_updates"] = int(att_doc.get("updates_billed", 0) or 0)
                reservations[str(reservation_key)] = entry
                doc["reservations"] = reservations
                self._save_unsafe(doc)
                return {
                    "reservation_key": str(reservation_key),
                    "attempt_id": str(attempt_id),
                    "won_cas": True,
                    "role": "WINNING_ATTEMPT",
                    "billed_updates": int(entry["billed_updates"]),
                }

            # Winner already exists -> classify as repeatability / retry without double-billing updates
            rep_list = list(entry.get("repeatability_attempts", []))
            if str(attempt_id) not in rep_list and str(attempt_id) != str(winner):
                rep_list.append(str(attempt_id))
            entry["repeatability_attempts"] = rep_list
            divergent = bool(
                att_doc.get("final_state_digest")
                and entry.get("winning_final_state_digest")
                and att_doc.get("final_state_digest") != entry.get("winning_final_state_digest")
            )
            reservations[str(reservation_key)] = entry
            doc["reservations"] = reservations
            self._save_unsafe(doc)
            return {
                "reservation_key": str(reservation_key),
                "attempt_id": str(attempt_id),
                "won_cas": (str(winner) == str(attempt_id)),
                "role": "REPEATABILITY_OBSERVATION",
                "winning_attempt_id": str(winner),
                "divergent_retry_state": divergent,
                "billed_updates": 0,
            }

    def reconcile_interrupted_attempts(self, reservation_key: str | None = None) -> dict[str, Any]:
        """Reconcile validated immutable attempt receipts on restart after crash before CAS."""

        attempt_files = sorted(win_long_path(self.attempts_dir).glob("*.json"))
        by_res: dict[str, list[dict[str, Any]]] = {}
        for p in attempt_files:
            att = json.loads(p.read_text(encoding="utf-8"))
            rk = str(att.get("reservation_key", ""))
            if not rk:
                continue
            if reservation_key is not None and rk != str(reservation_key):
                continue
            by_res.setdefault(rk, []).append(att)

        outcomes: dict[str, dict[str, Any]] = {}
        for rk in sorted(by_res):
            candidates = sorted(
                by_res[rk],
                key=lambda a: (str(a.get("published_utc", "")), str(a.get("attempt_id", ""))),
            )
            reconciled_winner: str | None = None
            repeatability_ids: list[str] = []
            total_raw_gpu_hours = 0.0
            billed_updates = 0
            for att in candidates:
                total_raw_gpu_hours += float(att.get("spent_gpu_hours", 0.0) or 0.0)
                ckpt_sha = str(att.get("verified_checkpoint_sha256", "")).strip()
                exp_sha = str(att.get("verified_export_sha256", "")).strip()
                if not ckpt_sha or not exp_sha:
                    continue
                res = self.select_winning_attempt(
                    rk,
                    str(att["attempt_id"]),
                    verified_checkpoint_sha256=ckpt_sha,
                    verified_export_sha256=exp_sha,
                )
                if res["role"] == "WINNING_ATTEMPT" or reconciled_winner is None:
                    reconciled_winner = str(res.get("winning_attempt_id") or res["attempt_id"])
                if res["role"] == "REPEATABILITY_OBSERVATION":
                    repeatability_ids.append(str(att["attempt_id"]))
                billed_updates += int(res["billed_updates"])

            with self._locked():
                doc = self._load_unsafe()
                entry = dict(doc.get("reservations", {}).get(rk, {}))
                billed_updates = int(entry.get("billed_updates", billed_updates) or 0)
            outcomes[rk] = {
                "winning_attempt_id": reconciled_winner or (entry.get("winning_attempt_id") if entry else None),
                "traceable_attempt_ids": [str(a.get("attempt_id", "")) for a in candidates],
                "repeatability_attempt_ids": sorted(set(repeatability_ids)),
                "billed_updates": billed_updates,
                "raw_spent_gpu_hours": round(total_raw_gpu_hours, 6),
            }
        return {
            "schema": "anra-planthir-reconcile-v1",
            "reconciled_reservations": outcomes,
        }


__all__ = [
    "AttemptReservationLedger",
    "EVALUATION_IDENTITY_SCHEMA",
    "EXECUTION_IDENTITY_SCHEMA",
    "EstimandKind",
    "EvaluationIdentity",
    "ExecutionIdentity",
    "RECEIPT_LINEAGE_SCHEMA",
    "REPLICATION_ACCOUNTING_SCHEMA",
    "REPLICATION_MIGRATION_SIDECAR_SCHEMA",
    "RESERVATION_LEDGER_SCHEMA",
    "SAMPLING_IDENTITY_SCHEMA",
    "SELECTION_IDENTITY_SCHEMA",
    "STOCHASTIC_ANCESTRY_SCHEMA",
    "SamplingIdentity",
    "ScientificReceiptLineage",
    "SelectionIdentity",
    "StochasticAncestryIdentity",
    "TREATMENT_IDENTITY_SCHEMA",
    "TreatmentIdentity",
    "VOLATILE_SCIENTIFIC_KEYS",
    "comparison_key_for_estimand",
    "compute_correlated_mean_variance",
    "count_independent_replication_groups",
    "recompute_replication_accounting_from_receipts",
    "validate_exact_continuation_lineage",
]
