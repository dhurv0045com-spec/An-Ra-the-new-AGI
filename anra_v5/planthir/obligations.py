"""Level-8 persistent scientific obligation ledger & cross-campaign crosswalk custody."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .archives import win_long_path
from .execution import write_json_safe

OBLIGATION_LEDGER_SCHEMA = "anra-planthir-obligation-ledger-v1"


class ObligationStatus(str, Enum):
    """Lifecycle disposition of a registered scientific obligation."""

    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    REPLACED = "REPLACED"
    FALSIFIED = "FALSIFIED"
    BLOCKED = "BLOCKED"


class ObligationKind(str, Enum):
    """Canonical scientific obligation classes across X-series campaigns."""

    PRIMARY_HYPOTHESIS = "PRIMARY_HYPOTHESIS"
    CONTROL_ARM = "CONTROL_ARM"
    SHAM_CONTROL = "SHAM_CONTROL"
    CAUSAL_INTERVENTION = "CAUSAL_INTERVENTION"
    EXPOSURE_MATCHED_COMPARISON = "EXPOSURE_MATCHED_COMPARISON"
    CONFIRMATION_EVALUATION = "CONFIRMATION_EVALUATION"
    CORRECTIVE_EXPERIMENT = "CORRECTIVE_EXPERIMENT"
    CARRIED_FORWARD = "CARRIED_FORWARD"
    MECHANISM_AUDIT = "MECHANISM_AUDIT"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True, slots=True)
class ScientificObligation:
    """Single preregistered scientific obligation that survives across X-series campaigns."""

    obligation_id: str
    program: str
    title: str
    kind: str = ObligationKind.PRIMARY_HYPOTHESIS.value
    status: str = ObligationStatus.PENDING.value
    required_job_ids: tuple[str, ...] = ()
    required_evidence_keys: tuple[str, ...] = ()
    parent_obligation_id: str | None = None
    origin_program: str | None = None
    replacement_obligation_id: str | None = None
    replacement_justification: str | None = None
    resolution_evidence_sha256: str | None = None
    resolution_note: str = ""
    blocking_reason: str | None = None
    updated_utc: str = ""
    is_optional: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not str(self.obligation_id).strip():
            raise ValueError("obligation_id must be non-empty")
        if not str(self.program).strip():
            raise ValueError("program must be non-empty")
        if not str(self.title).strip():
            raise ValueError("title must be non-empty")
        st = str(self.status).strip().upper()
        valid_statuses = {s.value for s in ObligationStatus}
        if st not in valid_statuses:
            raise ValueError(f"invalid obligation status {self.status!r}; expected {sorted(valid_statuses)}")
        if st == ObligationStatus.REPLACED.value:
            if not (self.replacement_obligation_id and str(self.replacement_obligation_id).strip()):
                raise ValueError("REPLACED obligation requires replacement_obligation_id")
            if not (self.replacement_justification and str(self.replacement_justification).strip()):
                raise ValueError("REPLACED obligation requires non-empty replacement_justification")
        if st == ObligationStatus.BLOCKED.value:
            if not (self.blocking_reason and str(self.blocking_reason).strip()):
                raise ValueError("BLOCKED obligation requires non-empty blocking_reason")
        if st in (ObligationStatus.COMPLETED.value, ObligationStatus.FALSIFIED.value):
            has_ev = bool(self.resolution_evidence_sha256 and str(self.resolution_evidence_sha256).strip())
            has_note = bool(self.resolution_note and str(self.resolution_note).strip())
            if not (has_ev or has_note):
                raise ValueError(f"{st} obligation requires resolution_evidence_sha256 or resolution_note")

    def to_dict(self) -> dict[str, Any]:
        return {
            "obligation_id": str(self.obligation_id),
            "program": str(self.program),
            "title": str(self.title),
            "kind": str(self.kind),
            "status": str(self.status),
            "required_job_ids": list(self.required_job_ids),
            "required_evidence_keys": list(self.required_evidence_keys),
            "parent_obligation_id": self.parent_obligation_id,
            "origin_program": self.origin_program,
            "replacement_obligation_id": self.replacement_obligation_id,
            "replacement_justification": self.replacement_justification,
            "resolution_evidence_sha256": self.resolution_evidence_sha256,
            "resolution_note": str(self.resolution_note),
            "blocking_reason": self.blocking_reason,
            "updated_utc": str(self.updated_utc),
            "is_optional": bool(self.is_optional),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ScientificObligation":
        return cls(
            obligation_id=str(raw["obligation_id"]),
            program=str(raw["program"]),
            title=str(raw["title"]),
            kind=str(raw.get("kind", ObligationKind.PRIMARY_HYPOTHESIS.value)),
            status=str(raw.get("status", ObligationStatus.PENDING.value)),
            required_job_ids=tuple(str(x) for x in raw.get("required_job_ids", ())),
            required_evidence_keys=tuple(str(x) for x in raw.get("required_evidence_keys", ())),
            parent_obligation_id=(str(raw["parent_obligation_id"]) if raw.get("parent_obligation_id") else None),
            origin_program=(str(raw["origin_program"]) if raw.get("origin_program") else None),
            replacement_obligation_id=(
                str(raw["replacement_obligation_id"]) if raw.get("replacement_obligation_id") else None
            ),
            replacement_justification=(
                str(raw["replacement_justification"]) if raw.get("replacement_justification") else None
            ),
            resolution_evidence_sha256=(
                str(raw["resolution_evidence_sha256"]) if raw.get("resolution_evidence_sha256") else None
            ),
            resolution_note=str(raw.get("resolution_note", "")),
            blocking_reason=(str(raw["blocking_reason"]) if raw.get("blocking_reason") else None),
            updated_utc=str(raw.get("updated_utc", "")),
            is_optional=bool(raw.get("is_optional", False)),
        )


class ScientificObligationLedger:
    """Persistent cross-campaign scientific obligation ledger & completion gatekeeper."""

    def __init__(
        self,
        ledger_path: Path | str,
        *,
        program: str = "AN-RA",
        source_commit: str | None = None,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.program = str(program)
        self.source_commit = str(source_commit) if source_commit is not None else None
        self.obligations: dict[str, ScientificObligation] = {}
        self.history: list[dict[str, Any]] = []

        lp = win_long_path(self.ledger_path)
        if lp.is_file():
            doc = json.loads(lp.read_text(encoding="utf-8"))
            self.program = str(doc.get("program", self.program))
            if doc.get("source_commit") is not None and self.source_commit is None:
                self.source_commit = str(doc["source_commit"])
            for raw in doc.get("obligations", []):
                ob = ScientificObligation.from_dict(raw)
                self.obligations[ob.obligation_id] = ob
            self.history = [dict(x) for x in doc.get("history", [])]

    def _save(self) -> None:
        payload = {
            "schema": OBLIGATION_LEDGER_SCHEMA,
            "program": self.program,
            "source_commit": self.source_commit,
            "updated_utc": _utc_now(),
            "obligations": [self.obligations[k].to_dict() for k in sorted(self.obligations)],
            "history": list(self.history),
        }
        write_json_safe(self.ledger_path, payload, indent=2, atomic=True)

    def register(self, obligation: ScientificObligation) -> dict[str, Any]:
        """Register a preregistered scientific obligation atomically (fails closed on silent mutation)."""

        obligation.validate()
        ts = obligation.updated_utc or _utc_now()
        stamped = replace(obligation, updated_utc=ts)
        existing = self.obligations.get(stamped.obligation_id)
        if existing is not None:
            ex_cmp = {k: v for k, v in existing.to_dict().items() if k != "updated_utc"}
            nw_cmp = {k: v for k, v in stamped.to_dict().items() if k != "updated_utc"}
            if ex_cmp != nw_cmp:
                raise ValueError(
                    f"OBLIGATION_SPEC_CONFLICT: {stamped.obligation_id!r} already registered with differing fields"
                )
            return existing.to_dict()

        self.obligations[stamped.obligation_id] = stamped
        self.history.append(
            {
                "timestamp_utc": ts,
                "action": "REGISTER",
                "obligation_id": stamped.obligation_id,
                "status": stamped.status,
                "program": stamped.program,
            }
        )
        self._save()
        return stamped.to_dict()

    def register_many(self, obligations: Sequence[ScientificObligation]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ob in obligations:
            out.append(self.register(ob))
        return out

    def transition(
        self,
        obligation_id: str,
        new_status: str | ObligationStatus,
        *,
        justification: str | None = None,
        replacement_id: str | None = None,
        evidence_sha256: str | None = None,
        note: str = "",
        blocking_reason: str | None = None,
    ) -> ScientificObligation:
        """Transition an obligation to a new validated disposition and persist history."""

        oid = str(obligation_id)
        if oid not in self.obligations:
            raise KeyError(f"UNKNOWN_OBLIGATION:{oid}")
        cur = self.obligations[oid]
        st = new_status.value if isinstance(new_status, ObligationStatus) else str(new_status).strip().upper()
        ts = _utc_now()
        nxt = replace(
            cur,
            status=st,
            replacement_obligation_id=(replacement_id if replacement_id is not None else cur.replacement_obligation_id),
            replacement_justification=(justification if justification is not None else cur.replacement_justification),
            resolution_evidence_sha256=(evidence_sha256 if evidence_sha256 is not None else cur.resolution_evidence_sha256),
            resolution_note=(note if note else cur.resolution_note),
            blocking_reason=(blocking_reason if blocking_reason is not None else cur.blocking_reason),
            updated_utc=ts,
        )
        nxt.validate()
        self.obligations[oid] = nxt
        self.history.append(
            {
                "timestamp_utc": ts,
                "action": "TRANSITION",
                "obligation_id": oid,
                "from_status": cur.status,
                "to_status": st,
                "replacement_id": nxt.replacement_obligation_id,
                "evidence_sha256": nxt.resolution_evidence_sha256,
                "blocking_reason": nxt.blocking_reason,
                "note": nxt.resolution_note,
            }
        )
        self._save()
        return nxt

    def carry_forward_from(
        self,
        prior_ledger: Path | str | "ScientificObligationLedger",
        *,
        new_program: str,
        crosswalk: Mapping[str, Mapping[str, Any]] | None = None,
        fail_on_unmapped: bool = True,
    ) -> dict[str, Any]:
        """Carry forward unresolved prior obligations or verify explicit crosswalk dispositions."""

        src = (
            prior_ledger
            if isinstance(prior_ledger, ScientificObligationLedger)
            else ScientificObligationLedger(prior_ledger)
        )
        cw = dict(crosswalk or {})
        unresolved_src = [
            ob
            for ob in src.obligations.values()
            if ob.status in (ObligationStatus.PENDING.value, ObligationStatus.BLOCKED.value)
        ]
        if crosswalk is not None and fail_on_unmapped:
            unmapped = sorted(ob.obligation_id for ob in unresolved_src if ob.obligation_id not in cw)
            if unmapped:
                raise ValueError(f"UNMAPPED_PRIOR_OBLIGATIONS: {unmapped}")

        carried_ids: list[str] = []
        dispositioned_ids: list[str] = []
        ts = _utc_now()
        for ob in sorted(unresolved_src, key=lambda o: o.obligation_id):
            spec = cw.get(ob.obligation_id)
            if spec is None:
                carried = replace(
                    ob,
                    program=str(new_program),
                    origin_program=ob.origin_program or ob.program,
                    parent_obligation_id=ob.parent_obligation_id or ob.obligation_id,
                    status=ObligationStatus.PENDING.value if ob.status == ObligationStatus.PENDING.value else ob.status,
                    updated_utc=ts,
                )
                self.obligations[carried.obligation_id] = carried
                carried_ids.append(carried.obligation_id)
            else:
                st = str(spec.get("status", ob.status)).strip().upper()
                updated = replace(
                    ob,
                    program=str(new_program),
                    origin_program=ob.origin_program or ob.program,
                    parent_obligation_id=ob.parent_obligation_id or ob.obligation_id,
                    status=st,
                    replacement_obligation_id=spec.get("replacement_obligation_id"),
                    replacement_justification=spec.get("replacement_justification"),
                    resolution_evidence_sha256=spec.get("resolution_evidence_sha256"),
                    resolution_note=str(spec.get("resolution_note", "")),
                    blocking_reason=spec.get("blocking_reason"),
                    required_job_ids=tuple(str(x) for x in spec.get("required_job_ids", ob.required_job_ids)),
                    updated_utc=ts,
                )
                updated.validate()
                self.obligations[updated.obligation_id] = updated
                dispositioned_ids.append(updated.obligation_id)

        self.history.append(
            {
                "timestamp_utc": ts,
                "action": "CARRY_FORWARD",
                "from_program": src.program,
                "to_program": str(new_program),
                "carried_count": len(carried_ids),
                "dispositioned_count": len(dispositioned_ids),
            }
        )
        self._save()
        return {
            "schema": OBLIGATION_LEDGER_SCHEMA,
            "from_program": src.program,
            "to_program": str(new_program),
            "prior_unresolved_count": len(unresolved_src),
            "carried_ids": carried_ids,
            "dispositioned_ids": dispositioned_ids,
        }

    def evaluate_completion(
        self,
        *,
        completed_job_ids: Sequence[str] = (),
        total_registered_jobs: int | None = None,
        confirmed_job_ids: Sequence[str] = (),
        confirmation_executed: bool = False,
        verified_evidence: Mapping[str, Any] | None = None,
        delivery_verified: bool | None = None,
        replication_receipts: Sequence[Mapping[str, Any]] | None = None,
        replication_estimand: str = "INDEPENDENT_REPLICATION",
        min_independent_groups: int | None = None,
        cause_status: str = "UNSPECIFIED",
        promotion_eligible: bool | None = None,
    ) -> dict[str, Any]:
        """Strictly separate core/optional coverage, delivery, cause status, promotion & replication."""

        done_set = {str(x) for x in completed_job_ids if str(x).strip()}
        confirm_set = {str(x) for x in confirmed_job_ids if str(x).strip()}
        ev_map = dict(verified_evidence or {})

        all_req_jobs: set[str] = set()
        counts = {s.value: 0 for s in ObligationStatus}
        unresolved: list[str] = []
        optional_unresolved: list[str] = []
        missing_confirm: list[str] = []
        defects: list[str] = []
        req_total = 0
        req_done = 0
        opt_total = 0
        opt_done = 0

        for oid in sorted(self.obligations):
            ob = self.obligations[oid]
            counts[ob.status] = counts.get(ob.status, 0) + 1
            if ob.is_optional:
                opt_total += 1
            else:
                req_total += 1
                all_req_jobs.update(ob.required_job_ids)

            if ob.status in (ObligationStatus.PENDING.value, ObligationStatus.BLOCKED.value):
                if ob.is_optional:
                    optional_unresolved.append(oid)
                else:
                    unresolved.append(oid)
            elif ob.status == ObligationStatus.COMPLETED.value:
                ob_defect = False
                missing_jobs = sorted(set(ob.required_job_ids) - done_set)
                if missing_jobs:
                    defects.append(f"OBLIGATION_MISSING_COMPLETED_JOBS:{oid}:{missing_jobs}")
                    ob_defect = True
                if ob.kind == ObligationKind.CONFIRMATION_EVALUATION.value:
                    missing_c = sorted(set(ob.required_job_ids) - confirm_set)
                    if not confirmation_executed or missing_c:
                        missing_confirm.append(oid)
                        defects.append(f"OBLIGATION_UNEXECUTED_CONFIRMATION:{oid}")
                        ob_defect = True
                missing_ev = [k for k in ob.required_evidence_keys if not ev_map.get(k)]
                if missing_ev:
                    defects.append(f"OBLIGATION_MISSING_EVIDENCE:{oid}:{missing_ev}")
                    ob_defect = True
                if ob_defect:
                    if ob.is_optional:
                        optional_unresolved.append(oid)
                    else:
                        unresolved.append(oid)
                else:
                    if ob.is_optional:
                        opt_done += 1
                    else:
                        req_done += 1
            elif ob.status in (ObligationStatus.REPLACED.value, ObligationStatus.FALSIFIED.value):
                if ob.is_optional:
                    opt_done += 1
                else:
                    req_done += 1

        if total_registered_jobs is not None:
            training_complete = len(done_set) >= int(total_registered_jobs) and all_req_jobs.issubset(done_set)
        else:
            training_complete = bool(all_req_jobs) and all_req_jobs.issubset(done_set)

        unresolved = sorted(set(unresolved))
        optional_unresolved = sorted(set(optional_unresolved))
        missing_confirm = sorted(set(missing_confirm))
        core_complete = (
            req_total > 0
            and not unresolved
            and not missing_confirm
            and not defects
        )
        scientific_obligations_resolved = core_complete
        resolved_delivery = (
            bool(delivery_verified)
            if delivery_verified is not None
            else bool(ev_map.get("delivery_verified", False))
        )

        rep_summary: dict[str, Any] | None = None
        if replication_receipts is not None:
            from .replication import count_independent_replication_groups

            rep_summary = count_independent_replication_groups(
                replication_receipts,
                estimand=replication_estimand,
            )
            independent_eligible = bool(rep_summary.get("independent_replication_eligible", False))
            if min_independent_groups is not None:
                independent_eligible = independent_eligible and (
                    int(rep_summary.get("independent_replication_groups", 0)) >= int(min_independent_groups)
                )
        else:
            independent_eligible = False  # Confirmation does not establish independent training lineages.

        out: dict[str, Any] = {
            "schema": OBLIGATION_LEDGER_SCHEMA,
            "program": self.program,
            "total_obligations": len(self.obligations),
            "counts_by_status": counts,
            "required_coverage": {"completed": req_done, "total": req_total},
            "optional_coverage": {"completed": opt_done, "total": opt_total},
            "core_complete": bool(core_complete),
            "training_complete": bool(training_complete),
            "delivery_verified": bool(resolved_delivery),
            "scientific_obligations_resolved": bool(scientific_obligations_resolved),
            "independent_replication_eligible": bool(independent_eligible),
            "scientifically_complete": bool(scientific_obligations_resolved),
            "cause_status": str(cause_status),
            "promotion_eligible": bool(
                promotion_eligible is True and core_complete and resolved_delivery
                and confirmation_executed and independent_eligible
                and any(not ob.is_optional and ob.kind == ObligationKind.CONFIRMATION_EVALUATION.value
                        and ob.status == ObligationStatus.COMPLETED.value for ob in self.obligations.values())
                and all(ob.is_optional or ob.status == ObligationStatus.COMPLETED.value
                        for ob in self.obligations.values())
            ),
            "unresolved_obligation_ids": unresolved,
            "optional_unresolved_obligation_ids": optional_unresolved,
            "missing_confirmation_obligations": missing_confirm,
            "defects": defects,
            "obligations": [self.obligations[k].to_dict() for k in sorted(self.obligations)],
        }
        if rep_summary is not None:
            out["replication_accounting"] = rep_summary
        return out


__all__ = [
    "OBLIGATION_LEDGER_SCHEMA",
    "ObligationKind",
    "ObligationStatus",
    "ScientificObligation",
    "ScientificObligationLedger",
]
