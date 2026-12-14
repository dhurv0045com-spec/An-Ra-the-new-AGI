"""Typed contracts, schemas, enums, and JSON custody helpers for Gauntlet."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from hashlib import sha256
import json
from typing import Any, Callable, Mapping, Sequence

from anra_v5.planthir.execution import dump_json_safe, sanitize_for_json

GAUNTLET_VERSION = "2.0.0"
GAUNTLET_ENGINE_VERSION = "3.0.0"
SCHEMA_VERSION = "gauntlet-v2.0"
SCORECARD_VERSION = "2.1.0"
SCORER_VERSION = "gauntlet-scorer-v2.1"


class MeasurementStatus(str, Enum):
    """Explicit 9-state measurement status preventing missing data from collapsing to zero."""

    MEASURED = "MEASURED"
    MEASURED_ZERO = "MEASURED_ZERO"
    UNSUPPORTED = "UNSUPPORTED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NOT_EVALUATED = "NOT_EVALUATED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    INVALID = "INVALID"
    INCOMPATIBLE = "INCOMPATIBLE"
    BLOCKED = "BLOCKED"


class EvidenceLevel(str, Enum):
    """Ordered 8-level scientific evidence hierarchy distinguishing correlation from causal proof."""

    OBSERVED_ASSOCIATION = "OBSERVED_ASSOCIATION"
    REPLICATED_ASSOCIATION = "REPLICATED_ASSOCIATION"
    CONTROLLED_TREATMENT_DIFF = "CONTROLLED_TREATMENT_DIFF"
    MECHANISTIC_SENSITIVITY = "MECHANISTIC_SENSITIVITY"
    DIRECTIONAL_CAUSAL_INTERVENTION = "DIRECTIONAL_CAUSAL_INTERVENTION"
    FUNCTIONAL_RECOVERY = "FUNCTIONAL_RECOVERY"
    INDEPENDENT_CAUSAL_REPLICATION = "INDEPENDENT_CAUSAL_REPLICATION"
    GENERALIZED_MECHANISM_CONTRIBUTION = "GENERALIZED_MECHANISM_CONTRIBUTION"


class FailureClass(str, Enum):
    """Explicit 4-way + unresolved failure attribution separating engineering vs science."""

    ENGINEERING_FAILURE = "ENGINEERING_FAILURE"
    EXPERIMENTAL_DESIGN_FAILURE = "EXPERIMENTAL_DESIGN_FAILURE"
    LEARNING_FAILURE = "LEARNING_FAILURE"
    HYPOTHESIS_FAILURE = "HYPOTHESIS_FAILURE"
    UNRESOLVED = "UNRESOLVED"


class ClaimState(str, Enum):
    """Lifecycle promotion and revocation state for scientific claims."""

    EXPLORATORY = "EXPLORATORY"
    ENGINEERING_QUALIFIED = "ENGINEERING_QUALIFIED"
    BEHAVIORALLY_SUPPORTED = "BEHAVIORALLY_SUPPORTED"
    MECHANISTICALLY_SUPPORTED = "MECHANISTICALLY_SUPPORTED"
    INDEPENDENTLY_CONFIRMED = "INDEPENDENTLY_CONFIRMED"
    INCONCLUSIVE = "INCONCLUSIVE"
    REFUTED = "REFUTED"
    INVALIDATED = "INVALIDATED"
    REVOKED = "REVOKED"
    BLOCKED = "BLOCKED"


class TestTier(str, Enum):
    """Execution cost and mutability tier."""
    __test__ = False

    T0 = "T0"  # Static / receipt / manifest / data audit (no model execution)
    T1 = "T1"  # Exact engineering / analytic / disposable tiny tensors
    T2 = "T2"  # Frozen checkpoint evaluation & interventions (weights immutable)
    T3 = "T3"  # Bounded diagnostic adaptation on isolated clone (never mixed with T2)
    T4 = "T4"  # Matched scientific training (preregistered proposal / owner-authorized)

    @property
    def rank(self) -> int:
        return {"T0": 0, "T1": 1, "T2": 2, "T3": 3, "T4": 4}[self.value]

    def __le__(self, other: object) -> bool:
        if isinstance(other, TestTier):
            return self.rank <= other.rank
        return NotImplemented

    def __lt__(self, other: object) -> bool:
        if isinstance(other, TestTier):
            return self.rank < other.rank
        return NotImplemented


class TestStatus(str, Enum):
    """Explicit outcome disposition for every executed or skipped test."""
    __test__ = False

    PASS = "PASS"
    FAIL = "FAIL"
    OBSERVED = "OBSERVED"
    UNQUALIFIED = "UNQUALIFIED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    BLOCKED_MISSING_ARTIFACT = "BLOCKED_MISSING_ARTIFACT"
    NOT_RUN_BUDGET = "NOT_RUN_BUDGET"
    NOT_RUN_UNSUPPORTED = "NOT_RUN_UNSUPPORTED"
    NOT_RUN_TIER_CAP = "NOT_RUN_TIER_CAP"
    INVALID_INSTRUMENT = "INVALID_INSTRUMENT"
    ERROR = "ERROR"
    PENDING_CONFIRMATION = "PENDING_CONFIRMATION"
    SEALED_REPEATED_ACCESS = "SEALED_REPEATED_ACCESS"


class EpistemicStatus(str, Enum):
    """Strict epistemic classification separating confirmed defects from unresolved causes."""

    CONFIRMED_DEFECT = "CONFIRMED_DEFECT"
    LOCALIZED_MECHANISM_BOTTLENECK = "LOCALIZED_MECHANISM_BOTTLENECK"
    OBSERVED_LIMITATION_CAUSE_UNKNOWN = "OBSERVED_LIMITATION_CAUSE_UNKNOWN"
    UNMEASURED_OR_BLOCKED = "UNMEASURED_OR_BLOCKED"
    QUALIFIED_PASS = "QUALIFIED_PASS"


def canonical_sha256(obj: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over any JSON-sanitizable structure."""
    text = json.dumps(
        sanitize_for_json(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return sha256(text.encode("utf-8")).hexdigest()


def serialize_json(obj: Any, *, indent: int | None = 2) -> str:
    """Serialize any dataclass or mapping safely via Palantiri's dump_json_safe."""
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        payload = obj.to_dict()
    else:
        payload = obj
    return dump_json_safe(payload, indent=indent)


def _to_plain(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    if isinstance(obj, Mapping):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return sanitize_for_json(obj)


@dataclass(frozen=True, slots=True)
class AdapterCapabilities:
    """Declared white-box/black-box capabilities of a loaded subject adapter."""

    can_generate: bool = False
    can_logprob_score: bool = False
    can_forward_logits: bool = False
    can_backward: bool = False
    can_step_depth: bool = False
    can_ablate_mechanisms: bool = False
    can_swap_hidden: bool = False
    can_reset_memory: bool = False
    can_clone_for_t3: bool = False
    supports_fp16: bool = False
    supported_mechanisms: tuple[str, ...] = ()
    is_trainable_module: bool = False
    has_optimizer: bool = False
    has_dataset: bool = False
    has_objective: bool = False
    has_archive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True, slots=True)
class SubjectManifest:
    """Immutable provenance and identity manifest for any evaluated subject."""

    subject_id: str
    subject_kind: str  # data|algorithm|architecture|checkpoint|model|recipe|archive|branch|fixture
    branch: str | None = None
    commit: str | None = None
    component_paths: tuple[str, ...] = ()
    intended_claim: str = ""
    model_id: str | None = None
    architecture_id: str | None = None
    algorithm_id: str | None = None
    data_id: str | None = None
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    tokenizer_id: str | None = None
    training_exposure: dict[str, Any] | None = None
    unknown_reasons: dict[str, str] = field(default_factory=dict)
    adapter_id: str = "unknown"
    adapter_version: str = "1.0.0"
    capabilities: AdapterCapabilities = field(default_factory=AdapterCapabilities)
    environment: dict[str, Any] = field(default_factory=dict)
    is_fixture: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["capabilities"] = self.capabilities.to_dict()
        return _to_plain(d)

    def digest(self) -> str:
        return canonical_sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class BudgetSpec:
    """Hard configurable resource and tier limits."""

    profile: str = "standard"  # quick | standard | deep | research
    max_tier: TestTier = TestTier.T2
    max_wall_seconds: float = 120.0
    per_test_timeout_seconds: float = 30.0
    max_cpu_threads: int = 4
    max_gpu_memory_mb: int = 0
    max_storage_mb: int = 256
    max_inference_tokens: int = 100_000
    max_examples: int = 2_000
    max_backward_passes: int = 64
    max_updates: int = 10
    max_workers: int = 1
    batch_size: int = 16
    allow_t4_execution: bool = False
    rankable: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["max_tier"] = self.max_tier.value
        return _to_plain(d)


@dataclass(frozen=True, slots=True)
class TestContract:
    """Immutable specification of a single Gauntlet tester."""

    test_id: str
    version: str
    name: str
    category: str  # integrity|data|architecture|algorithm|cognition|integration|efficiency
    tier: TestTier
    scientific_claim: str
    applicable_subjects: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    primary_metric: str
    metric_unit: str
    direction: str  # higher_is_better|lower_is_better|invariant|diagnostic
    score_mapping_bounds: tuple[float, float] | None
    thresholds: dict[str, Any]
    dependencies: tuple[str, ...]
    estimated_cost_ms: int
    profiles: tuple[str, ...]
    description: str
    runner_fn: Callable[..., "TestResult"] = field(repr=False, compare=False)
    known_controls: tuple[str, ...] = ()

    def metadata_dict(self) -> dict[str, Any]:
        return _to_plain(
            {
                "test_id": self.test_id,
                "version": self.version,
                "name": self.name,
                "category": self.category,
                "tier": self.tier.value,
                "scientific_claim": self.scientific_claim,
                "applicable_subjects": list(self.applicable_subjects),
                "required_capabilities": list(self.required_capabilities),
                "primary_metric": self.primary_metric,
                "metric_unit": self.metric_unit,
                "direction": self.direction,
                "score_mapping_bounds": list(self.score_mapping_bounds)
                if self.score_mapping_bounds is not None
                else None,
                "thresholds": self.thresholds,
                "dependencies": list(self.dependencies),
                "estimated_cost_ms": self.estimated_cost_ms,
                "profiles": list(self.profiles),
                "description": self.description,
                "known_controls": list(self.known_controls),
            }
        )

    def make_result(
        self,
        *,
        status: TestStatus,
        primary_value: float | None,
        score_0_100: float | None = None,
        numerator: int | None = None,
        denominator: int | None = None,
        uncertainty: Mapping[str, Any] | None = None,
        submetrics: Mapping[str, Any] | None = None,
        evidence_count: int = 0,
        evidence_digest: str | None = None,
        resources: Mapping[str, Any] | None = None,
        failure_reason: str | None = None,
        diagnostics_hints: Sequence[str] = (),
        next_tests: Sequence[str] = (),
        is_fixture: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> "TestResult":
        """Build a standardized TestResult bound to this contract's immutable metadata."""
        return TestResult(
            test_id=self.test_id,
            version=self.version,
            category=self.category,
            tier=self.tier,
            status=status,
            primary_metric_name=self.primary_metric,
            primary_value=primary_value,
            unit=self.metric_unit,
            direction=self.direction,
            score_0_100=score_0_100,
            numerator=numerator,
            denominator=denominator,
            panel_denominator=denominator,
            uncertainty=dict(uncertainty or {}),
            submetrics=dict(submetrics or {}),
            evidence_count=evidence_count,
            evidence_digest=evidence_digest,
            resources=dict(resources or {}),
            failure_reason=failure_reason,
            diagnostics_hints=tuple(diagnostics_hints),
            next_tests=tuple(next_tests),
            is_fixture=is_fixture,
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True, slots=True)
class ExclusionRecord:
    """Explicit justification for why a registered test was not scheduled."""

    test_id: str
    version: str
    reason_code: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True, slots=True)
class T4ExperimentProposal:
    """Preregistered matched-training proposal emitted instead of auto-launching T4."""

    proposal_id: str
    reason: str
    hypothesis: str
    required_arms: tuple[str, ...]
    estimated_gpu_hours: float
    palantiri_spec_template: dict[str, Any]
    owner_authorization_required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Frozen execution plan generated before any runner invocation."""

    plan_id: str
    gauntlet_version: str
    subject: SubjectManifest
    budget: BudgetSpec
    panel_id: str
    panel_digest: str
    selected_tests: tuple[str, ...]
    excluded_tests: tuple[ExclusionRecord, ...]
    estimated_total_ms: int
    diff_summary: dict[str, Any] = field(default_factory=dict)
    t4_proposals: tuple[T4ExperimentProposal, ...] = ()
    plan_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(
            {
                "plan_id": self.plan_id,
                "gauntlet_version": self.gauntlet_version,
                "subject": self.subject.to_dict(),
                "budget": self.budget.to_dict(),
                "panel_id": self.panel_id,
                "panel_digest": self.panel_digest,
                "selected_tests": list(self.selected_tests),
                "excluded_tests": [e.to_dict() for e in self.excluded_tests],
                "estimated_total_ms": self.estimated_total_ms,
                "diff_summary": self.diff_summary,
                "t4_proposals": [p.to_dict() for p in self.t4_proposals],
                "plan_digest": self.plan_digest,
            }
        )


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    """Per-case immutable prediction and verification record (safe for cold rescore)."""

    case_id: str
    parent_id: str
    family: str
    view_id: str
    renderer: str
    is_edited: bool
    edit_relevance: str  # base | relevant | irrelevant | rename
    ladder_level: str  # L0 | L1 | L2 | L3 | L4 | L5
    prompt_sha256: str
    raw_prediction: str
    parsed_op: str | None
    parsed_payload: str
    expected_op: str
    expected_payload: str
    action_correct: bool
    payload_correct: bool
    exact_correct: bool
    supported_terminal: bool
    terminated_by_eos: bool
    confidence: float | None = None
    cost: float = 0.0
    value_kind: str = "exact"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True, slots=True)
class TestResult:
    """Structured outcome from a single Gauntlet tester."""

    test_id: str
    version: str
    category: str
    tier: TestTier
    status: TestStatus
    primary_metric_name: str
    primary_value: float | None
    unit: str
    direction: str
    score_0_100: float | None = None
    numerator: int | None = None
    denominator: int | None = None
    panel_denominator: int | None = None
    uncertainty: dict[str, Any] = field(default_factory=dict)
    submetrics: dict[str, Any] = field(default_factory=dict)
    evidence_count: int = 0
    evidence_digest: str | None = None
    elapsed_ms: float = 0.0
    resources: dict[str, Any] = field(default_factory=dict)
    failure_reason: str | None = None
    diagnostics_hints: tuple[str, ...] = ()
    next_tests: tuple[str, ...] = ()
    from_cache: bool = False
    is_fixture: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tier"] = self.tier.value
        d["status"] = self.status.value
        return _to_plain(d)


@dataclass(frozen=True, slots=True)
class Scorecard:
    """Multi-axis capability and integrity scorecard (no single deceptive AGI scalar)."""

    schema: str
    gauntlet_version: str
    scorer_version: str
    profile: str
    rankable: bool
    panel_id: str
    panel_digest: str
    integrity_gate_passed: bool
    integrity_failures: tuple[str, ...]
    coverage: dict[str, Any]
    axes: dict[str, dict[str, Any]]
    family_vector: dict[str, dict[str, Any]]
    ladder_profile: dict[str, dict[str, Any]]
    strongest_capabilities: tuple[dict[str, Any], ...]
    weakest_capabilities: tuple[dict[str, Any], ...]
    caveats: tuple[str, ...]
    published_overall_score: float | None = None
    rating_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True, slots=True)
class DiagnosticFinding:
    """Evidence-backed diagnostic report entry with anti-fabrication guarantees."""

    finding_id: str
    severity: str  # critical | high | medium | info
    epistemic_status: EpistemicStatus
    symptom: str
    evidence_ids: tuple[str, ...]
    affected_locations: tuple[str, ...]
    competing_hypotheses: tuple[str, ...]
    discriminating_next_tests: tuple[dict[str, Any], ...]
    suggested_remedy: str
    priority_score: float
    confidence_note: str
    target_layer: str = "unknown"  # data | algorithm | architecture | training | instrument | custody | unknown
    blocking: bool = False
    action_code: str = "INVESTIGATE"
    numerical_evidence: dict[str, Any] = field(default_factory=dict)
    estimated_cost_s: float = 0.0
    confidence: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["epistemic_status"] = self.epistemic_status.value
        return _to_plain(d)


@dataclass(frozen=True, slots=True)
class QualificationVerdict:
    """Typed machine-readable pre-training or checkpoint verdict for Palantiri consumption."""

    verdict: str  # QUALIFIED | REJECTED | INVALID_INSTRUMENT | PENDING_CONFIRMATION | SEALED_REPEATED_ACCESS
    subject_id: str
    subject_kind: str
    profile: str
    integrity_gate_passed: bool
    blocking_failures: tuple[str, ...]
    rating_profiles: dict[str, dict[str, Any]]
    findings: tuple[dict[str, Any], ...]
    verified: bool
    manifest_sha256: str
    schema: str = "gauntlet-qualification-verdict-v2"

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    """Paired statistical comparison across compatible Gauntlet runs."""

    schema: str
    compatible: bool
    incompatibility_reasons: tuple[str, ...]
    baseline_run_id: str
    candidate_run_ids: tuple[str, ...]
    protocol_fingerprint: dict[str, Any]
    paired_tests: dict[str, Any]
    per_test_deltas: list[dict[str, Any]]
    caveats: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True, slots=True)
class VerificationReceipt:
    """Independent cold-rescore and custody verification receipt."""

    schema: str
    run_id: str
    verified: bool
    rescore_matches: bool
    manifest_digest_valid: bool
    checkpoint_non_mutated: bool | None
    denominator_mismatches: tuple[str, ...]
    score_mismatches: tuple[str, ...]
    missing_artifacts: tuple[str, ...]
    warnings: tuple[str, ...]
    verified_utc: str

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(asdict(self))


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Immutable run identity and provenance receipt."""

    schema: str
    run_id: str
    gauntlet_version: str
    scorer_version: str
    created_utc: str
    subject: SubjectManifest
    plan: ExecutionPlan
    environment: dict[str, Any]
    pre_checkpoint_sha256: str | None
    post_checkpoint_sha256: str | None
    weights_mutated: bool
    artifacts: dict[str, str]
    rescore_mode: str = "fresh_execution"

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(
            {
                "schema": self.schema,
                "run_id": self.run_id,
                "gauntlet_version": self.gauntlet_version,
                "scorer_version": self.scorer_version,
                "created_utc": self.created_utc,
                "subject": self.subject.to_dict(),
                "plan": self.plan.to_dict(),
                "environment": self.environment,
                "pre_checkpoint_sha256": self.pre_checkpoint_sha256,
                "post_checkpoint_sha256": self.post_checkpoint_sha256,
                "weights_mutated": self.weights_mutated,
                "artifacts": self.artifacts,
                "rescore_mode": self.rescore_mode,
            }
        )
