"""Shared typed contracts for ANRQ · Optimus-3 (`PrometheusMind`) modules.

Locked up front so all four Optimus-3 faculties (Wake-Sleep Program Invention,
Epistemic Noise/Drift Active Learning, Executable Python Code-Mind, and
Unified PrometheusMind + GAUNTLET-OP3) interoperate cleanly without circular imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FacultyEvalSummary:
    """Standardized, JSON-serializable verification receipt for any Optimus-3 faculty."""

    faculty_id: str
    protocol_id: str
    seeds: list[int]
    metrics: dict[str, Any]
    controls: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class PersistentSkillRecord:
    """A verified, persisted skill acquired by PrometheusMind across sessions."""

    skill_id: str
    domain: str  # "latent_dag" | "python_code" | "epistemic_policy"
    expression: str
    parents: list[str] = field(default_factory=list)
    depth: int = 1
    verified_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "FacultyEvalSummary",
    "PersistentSkillRecord",
]
