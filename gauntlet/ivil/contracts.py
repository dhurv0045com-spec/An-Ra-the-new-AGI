"""Typed contracts, status taxonomy, and subject interface for GAUNTLET IVIL."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

GAUNTLET_IVIL_VERSION = "3.1.0"
IVIL_SCHEMA_VERSION = "gauntlet-ivil-report-v3.1"
IVIL_CALIBRATION_SCHEMA = "gauntlet-ivil-calibration-v1"
IVIL_CROSS_RUNTIME_SCHEMA = "gauntlet-ivil-cross-runtime-v1"
IVIL_MULTISEED_SCHEMA = "gauntlet-ivil-multiseed-v1"


class IvilStatus(str, Enum):
    """Strict 5-state disposition; UNSUPPORTED and ADAPTER_ERROR never count as PASS."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNSUPPORTED = "UNSUPPORTED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    ADAPTER_ERROR = "ADAPTER_ERROR"


class IvilContractError(RuntimeError):
    """Raised when a subject hook returns malformed, non-finite, or wrong-schema data."""

    def __init__(self, code: str, detail: str, *, probe_id: str = "runtime") -> None:
        super().__init__(f"[{code}@{probe_id}] {detail}")
        self.code = str(code)
        self.detail = str(detail)
        self.probe_id = str(probe_id)


@dataclass(frozen=True, slots=True)
class IvilProbeSpec:
    """Metadata specifying one first-principles GAUNTLET IVIL probe."""

    probe_id: str
    pillar: str  # algorithm | architecture | cognition | infrastructure
    name: str
    first_principle: str
    description: str
    required_capabilities: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["required_capabilities"] = list(self.required_capabilities)
        return d


@dataclass(frozen=True, slots=True)
class IvilProbeResult:
    """Structured result emitted by every GAUNTLET IVIL probe."""

    probe_id: str
    pillar: str
    subject_id: str
    status: IvilStatus
    primary_metric: str
    value: float | None = None
    threshold: str | None = None
    elapsed_ms: float = 0.0
    submetrics: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None
    root_cause: dict[str, Any] | None = None
    agi_infra_signal: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass(frozen=True, slots=True)
class IvilFinding:
    """Evidence-backed cross-model discovery about AGI algorithms or infrastructure."""

    finding_id: str
    category: str
    title: str
    claim: str
    evidence: dict[str, Any]
    subjects_compared: tuple[str, ...]
    confidence: str  # measured | strong | suggestive
    agi_infra_implication: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["subjects_compared"] = list(self.subjects_compared)
        return d


@dataclass(frozen=True, slots=True)
class AgiPrimitiveAssessment:
    """Status of one orthogonal first-principles AGI computational primitive.

    Status is strictly one of VERIFIED | FAILED | PARTIAL | UNMEASURED | ADAPTER_ERROR.
    Missing/unsupported probes are never coerced to 0.0 or FAILED.
    """

    primitive_id: str
    name: str
    status: str
    probes_passed: int
    probes_failed: int
    probes_unsupported: int
    probes_error: int
    measured_probe_ids: tuple[str, ...]
    missing_probe_ids: tuple[str, ...]
    evidence_summary: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["measured_probe_ids"] = list(self.measured_probe_ids)
        d["missing_probe_ids"] = list(self.missing_probe_ids)
        return d


@dataclass(frozen=True, slots=True)
class BottleneckDiagnosis:
    """Earliest causal failure stage and concrete architectural/algorithmic mutations."""

    subject_id: str
    earliest_stage_index: int | None
    earliest_stage_name: str
    failing_probes: tuple[str, ...]
    root_codes: tuple[str, ...]
    competing_hypotheses: tuple[str, ...]
    recommended_mutations: tuple[str, ...]
    evidence_level: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["failing_probes"] = list(self.failing_probes)
        d["root_codes"] = list(self.root_codes)
        d["competing_hypotheses"] = list(self.competing_hypotheses)
        d["recommended_mutations"] = list(self.recommended_mutations)
        return d


@dataclass(frozen=True, slots=True)
class HybridProposal:
    """Evidence-gated donor-to-recipient architectural/algorithmic mechanism transfer."""

    proposal_id: str
    target_primitive: str
    donor_subject_id: str
    recipient_subject_id: str
    donor_mechanism_evidence: tuple[str, ...]
    verification_probes: tuple[str, ...]
    rationale: str
    confidence: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["donor_mechanism_evidence"] = list(self.donor_mechanism_evidence)
        d["verification_probes"] = list(self.verification_probes)
        return d


@dataclass(frozen=True, slots=True)
class Stage0KillGateReport:
    """Mandatory Stage-0 pre-training kill gate preventing wasted GPU runs on defective models."""

    subject_id: str
    passed: bool
    blocked_training: bool
    causal_mask_status: str
    kill_reasons: tuple[str, ...]
    probes: tuple[dict[str, Any], ...]
    max_future_leak: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "passed": self.passed,
            "blocked_training": self.blocked_training,
            "causal_mask_status": self.causal_mask_status,
            "max_future_leak": self.max_future_leak,
            "kill_reasons": list(self.kill_reasons),
            "probes": list(self.probes),
        }


@dataclass
class IvilSubject:
    """Model/backend-agnostic subject wrapper for first-principles IVIL testing.

    Zero top-level imports from `experiments/` or `research/` are required; each
    loader binds only the capabilities the model genuinely supports.
    """

    subject_id: str
    display_name: str
    model_family: str
    backend_kind: str  # pytorch_cpu | pytorch_cuda | cpp20_avx2 | rust_avx2 | fixture
    source_branch: str
    source_commit: str
    device: str
    actual_param_count: int
    capabilities: frozenset[str] = field(default_factory=frozenset)
    module: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Typed optional probe hooks
    native_selftest_fn: Callable[[], Mapping[str, Any]] | None = None
    loss_step_fn: Callable[[], Mapping[str, Any]] | None = None
    continual_probe_fn: Callable[[], Mapping[str, Any]] | None = None
    kv_memory_probe_fn: Callable[[], Mapping[str, Any]] | None = None
    hidden_states_fn: Callable[[], list[Any]] | None = None
    ablation_fn: Callable[[], Mapping[str, Any]] | None = None
    attribution_fn: Callable[[], Mapping[str, Any]] | None = None
    halting_fn: Callable[[], Mapping[str, Any]] | None = None
    score_choices_fn: Callable[[list[str], list[list[str]]], list[dict[str, float]]] | None = None
    v10_stress_fn: Callable[[], Mapping[str, Any]] | None = None
    batch_bench_fn: Callable[[int], Mapping[str, Any]] | None = None
    memory_profile_fn: Callable[[], Mapping[str, Any]] | None = None
    determinism_parity_fn: Callable[[], Mapping[str, Any]] | None = None
    checkpoint_roundtrip_fn: Callable[[], Mapping[str, Any]] | None = None
    # Deep algorithm & architecture hooks (IVIL-ALG06..10, IVIL-ARCH05..09)
    hessian_probe_fn: Callable[[], Mapping[str, Any]] | None = None
    grad_conflict_fn: Callable[[], Mapping[str, Any]] | None = None
    optimizer_audit_fn: Callable[[], Mapping[str, Any]] | None = None
    objective_audit_fn: Callable[[], Mapping[str, Any]] | None = None
    trajectory_probe_fn: Callable[[], Mapping[str, Any]] | None = None
    causal_mask_fn: Callable[[], Mapping[str, Any]] | None = None
    signal_prop_fn: Callable[[], Mapping[str, Any]] | None = None
    noncomm_sep_fn: Callable[[], Mapping[str, Any]] | None = None
    memory_horizon_fn: Callable[[], Mapping[str, Any]] | None = None
    interchange_fn: Callable[[], Mapping[str, Any]] | None = None
    # IVIL v3.0 hooks (IVIL-ALG11, IVIL-ARCH10..13, IVIL-COG06..08)
    plasticity_decay_fn: Callable[[], Mapping[str, Any]] | None = None
    context_scaling_fn: Callable[[], Mapping[str, Any]] | None = None
    isotropy_probe_fn: Callable[[], Mapping[str, Any]] | None = None
    head_specialization_fn: Callable[[], Mapping[str, Any]] | None = None
    ood_calibration_fn: Callable[[], Mapping[str, Any]] | None = None
    interactive_info_fn: Callable[[], Mapping[str, Any]] | None = None
    self_verify_fn: Callable[[], Mapping[str, Any]] | None = None
    subroutine_reuse_fn: Callable[[], Mapping[str, Any]] | None = None
    # IVIL v3.1 hooks (IVIL-ALG12, IVIL-ARCH14, IVIL-COG09..11)
    post_selection_fn: Callable[[], Mapping[str, Any]] | None = None
    high_order_shortcut_fn: Callable[[], Mapping[str, Any]] | None = None
    epistemic_humility_fn: Callable[[], Mapping[str, Any]] | None = None
    continual_interference_fn: Callable[[], Mapping[str, Any]] | None = None
    concept_drift_fn: Callable[[], Mapping[str, Any]] | None = None

    @property
    def runtime_language(self) -> str:
        bk = str(self.backend_kind).lower()
        if bk.startswith("rust"):
            return "rust"
        if bk.startswith("cpp"):
            return "cpp20"
        if bk.startswith(("pytorch", "python")):
            return "python"
        return str(self.metadata.get("runtime_language", "unknown"))

    def identity(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "display_name": self.display_name,
            "model_family": self.model_family,
            "backend_kind": self.backend_kind,
            "runtime_language": self.runtime_language,
            "source_branch": self.source_branch,
            "source_commit": self.source_commit,
            "device": self.device,
            "actual_param_count": int(self.actual_param_count),
            "capabilities": sorted(self.capabilities),
            "metadata": dict(self.metadata),
        }
