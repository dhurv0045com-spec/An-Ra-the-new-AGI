"""Canonical schemas, tracks, input privileges, limits, and expected-case manifest for GAUNTLET V9.5."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from gauntlet.contracts import canonical_sha256

V95_BENCHMARK_VERSION = "gauntlet-v95-1.0.0"
V95_SCHEMA_VERSION = "gauntlet-v95-case-v1"
V95_PROTOCOL_VERSION = "gauntlet-v95-protocol-v1"

HIDDEN_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "world_id",
        "family",
        "semantic_program",
        "changed_variable",
        "expected_relation",
        "gold_answer",
        "gold_trace",
        "allowed_answers",
        "split",
        "depth",
    }
)


class EvalTrack(str, Enum):
    """Distinct evaluation tracks; scores across different tracks are never averaged."""

    PARSED_STATE_UPDATE = "parsed_state_update"
    RAW_TOKENS = "raw_tokens"
    REMAPPED_SYMBOLS_SUFFICIENT = "remapped_symbols_sufficient"
    AMBIGUOUS_DEMOS = "ambiguous_demos"
    REGISTER_EXECUTION = "register_execution"
    GRAPH_EXECUTION = "graph_execution"
    DECISION_UTILITY = "decision_utility"
    ADAPTIVE_INFERENCE = "adaptive_inference"


class InputPrivilege(str, Enum):
    """Explicit privilege tier; TOOL_FREE_FROZEN is primary."""

    TOOL_FREE_FROZEN = "tool_free_frozen"
    SUPPLIED_CANDIDATES = "supplied_candidates"
    GOLD_PREFIX = "gold_prefix"
    TRAINING_ONLY_TARGET = "training_only_target"
    DIAGNOSTIC_STATE_RESTORATION = "diagnostic_state_restoration"


class CaseStatus(str, Enum):
    """Strict 5-state disposition; UNSUPPORTED and ADAPTER_ERROR never count as PASS."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNSUPPORTED = "UNSUPPORTED"
    ADAPTER_ERROR = "ADAPTER_ERROR"


@dataclass(frozen=True, slots=True)
class PredeclaredLimits:
    """Frozen pre-selection thresholds including the historical 2-cent per-seed decision guard."""

    max_old_decision_regret_increase_cents: float = 2.0
    min_complete_family_acc: float = 0.80
    min_exact_trace_acc: float = 0.75
    min_conditional_transition_acc: float = 0.85
    max_brier_score: float = 0.25
    max_ece: float = 0.15
    alpha: float = 0.05
    min_independent_seeds_for_ci: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_no_hidden_keys(obj: Any, path: str = "public_input") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks in HIDDEN_FIELD_NAMES:
                raise ValueError(f"Hidden field {ks!r} leaked into {path}")
            _check_no_hidden_keys(v, f"{path}.{ks}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _check_no_hidden_keys(item, f"{path}[{idx}]")


@dataclass(frozen=True)
class CanonicalCase:
    """Single canonical evaluation case keeping hidden fields strictly outside model inputs."""

    case_id: str
    parent_id: str
    variant_id: str
    world_id: str
    family: str
    track: EvalTrack
    input_privilege: InputPrivilege
    rendering: str
    public_input: Mapping[str, Any]
    semantic_program: Mapping[str, Any]
    changed_variable: str | None
    expected_relation: str  # base | invariant | must_change | unidentifiable
    gold_answer: str
    gold_trace: tuple[str, ...]
    depth: int
    split: str  # public_dev | fresh_eval | sealed_confirm | regression
    allowed_answers: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.expected_relation not in ("base", "invariant", "must_change", "unidentifiable"):
            raise ValueError(f"Invalid expected_relation: {self.expected_relation!r}")
        if self.split not in ("public_dev", "fresh_eval", "sealed_confirm", "regression"):
            raise ValueError(f"Invalid split: {self.split!r}")
        if not self.case_id or not self.parent_id or not self.world_id:
            raise ValueError("case_id, parent_id, and world_id must be non-empty")
        _check_no_hidden_keys(self.public_input)

    def model_view(self) -> dict[str, Any]:
        """Return strictly public model-facing input with zero hidden fields."""
        return {
            "case_id": self.case_id,
            "track": self.track.value,
            "input_privilege": self.input_privilege.value,
            "rendering": self.rendering,
            "public_input": dict(self.public_input),
        }

    def exact_input_fingerprint(self) -> str:
        return canonical_sha256(
            {
                "track": self.track.value,
                "rendering": self.rendering,
                "public_input": dict(self.public_input),
            }
        )

    def semantic_fingerprint(self) -> str:
        return canonical_sha256(
            {
                "track": self.track.value,
                "semantic_program": dict(self.semantic_program),
                "expected_relation": self.expected_relation,
                "gold_answer": self.gold_answer,
            }
        )

    def public_record(self) -> dict[str, Any]:
        """Serializable record for custody (excludes hidden fields if sealed)."""
        return {
            "case_id": self.case_id,
            "parent_id": self.parent_id,
            "variant_id": self.variant_id,
            "track": self.track.value,
            "input_privilege": self.input_privilege.value,
            "rendering": self.rendering,
            "split": self.split,
            "input_digest": self.exact_input_fingerprint(),
        }


@dataclass(frozen=True)
class ExpectedCaseManifest:
    """Independent expected-case manifest enforcing exact coverage before scoring."""

    manifest_id: str
    benchmark_version: str
    case_ids: tuple[str, ...]
    parent_ids_by_case: Mapping[str, str]
    families_by_case: Mapping[str, str]
    tracks_by_case: Mapping[str, str]
    splits_by_case: Mapping[str, str]
    digest: str

    @classmethod
    def from_cases(cls, manifest_id: str, cases: Sequence[CanonicalCase]) -> ExpectedCaseManifest:
        cids = tuple(c.case_id for c in cases)
        if len(set(cids)) != len(cids):
            raise ValueError("Duplicate case_id in ExpectedCaseManifest")
        p_map = {c.case_id: c.parent_id for c in cases}
        f_map = {c.case_id: c.family for c in cases}
        t_map = {c.case_id: c.track.value for c in cases}
        s_map = {c.case_id: c.split for c in cases}
        dig = canonical_sha256(
            {
                "manifest_id": manifest_id,
                "benchmark_version": V95_BENCHMARK_VERSION,
                "cases": [
                    {
                        "case_id": c.case_id,
                        "parent_id": c.parent_id,
                        "family": c.family,
                        "track": c.track.value,
                        "split": c.split,
                        "input_digest": c.exact_input_fingerprint(),
                    }
                    for c in cases
                ],
            }
        )
        return cls(
            manifest_id=manifest_id,
            benchmark_version=V95_BENCHMARK_VERSION,
            case_ids=cids,
            parent_ids_by_case=p_map,
            families_by_case=f_map,
            tracks_by_case=t_map,
            splits_by_case=s_map,
            digest=dig,
        )

    def check_coverage(self, observed_ids: Sequence[str]) -> dict[str, Any]:
        exp_set = set(self.case_ids)
        seen: set[str] = set()
        dups: list[str] = []
        for oid in observed_ids:
            if oid in seen:
                dups.append(oid)
            seen.add(oid)
        missing = sorted(exp_set - seen)
        extra = sorted(seen - exp_set)
        return {
            "ok": not missing and not extra and not dups,
            "expected": len(self.case_ids),
            "observed": len(observed_ids),
            "missing": missing,
            "extra": extra,
            "duplicates": dups,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "benchmark_version": self.benchmark_version,
            "case_count": len(self.case_ids),
            "digest": self.digest,
            "case_ids": list(self.case_ids),
        }
