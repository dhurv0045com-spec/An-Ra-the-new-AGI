"""Fail-closed, replayable handoff from Gauntlet to the X8 scheduler."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from typing import Any, Callable, Mapping, Sequence

from experiments.x8.plan import X8JobSpec

EVIDENCE_SCHEMA = "x8-common-answer-paired-ablation-v1"
DECISION_SCHEMA = "x8-palantiri-gauntlet-decision-v1"


def fingerprint(payload: Any) -> str:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def required_evidence(registry: Sequence[X8JobSpec]) -> tuple[str, ...]:
    return tuple(sorted(job.job_id for job in registry if job.stage in {"H-FACT", "H-INT"}))


def build_feedback_gate(
    registry: Sequence[X8JobSpec],
    receipts: Mapping[str, Mapping[str, Any]],
    recommend: Callable[[Sequence[Mapping[str, Any]]], Mapping[str, Any]],
) -> dict[str, Any]:
    expected = required_evidence(registry)
    missing = [jid for jid in expected if jid not in receipts]
    by_id = {job.job_id: job for job in registry}
    invalid = [
        jid for jid in expected if jid in receipts and (
            receipts[jid].get("gauntlet_evidence_schema") != EVIDENCE_SCHEMA
            or receipts[jid].get("status") != "COMPLETED"
            or receipts[jid].get("spec") != by_id[jid].to_dict()
            or receipts[jid].get("executed_scale") != by_id[jid].scale
            or receipts[jid].get("executed_updates") != by_id[jid].updates
            or not isinstance(receipts[jid].get("flags"), list)
            or not isinstance(receipts[jid].get("checkpoint_sha256"), str)
            or len(receipts[jid]["checkpoint_sha256"]) != 64
        )
    ]
    gate = {"schema": DECISION_SCHEMA, "missing_job_ids": missing, "unqualified_job_ids": invalid}
    if not expected or missing or invalid:
        return {**gate, "status": "DEFERRED_EVIDENCE"}
    rows = [receipts[jid] for jid in expected]
    evidence = [
        {"job_id": jid, "checkpoint_sha256": rec["checkpoint_sha256"],
         "source_commit": rec.get("source_commit"), "receipt_sha256": fingerprint(rec)}
        for jid, rec in zip(expected, rows)
    ]
    verdict = dict(recommend(rows))
    gate.update(status="READY", evidence=evidence, gauntlet_verdict=verdict)
    gate["decision_sha256"] = fingerprint(gate)
    return gate


def resolve_feedback_job(job: X8JobSpec, gate: Mapping[str, Any]) -> X8JobSpec:
    if not job.dynamic_gauntlet_routed or gate.get("status") != "READY":
        raise ValueError("Gauntlet feedback requires a ready evidence gate")
    decision = gate["gauntlet_verdict"]["decision"]
    return replace(
        job, architecture=decision["architecture"], objective=decision["objective"],
        recipe=decision["recipe"],
        continual_mode="dsr_n09" if decision["recipe"] == "continual_stream" else "",
    )


def feedback_receipt_matches(
    receipt: Mapping[str, Any], job: X8JobSpec, gate: Mapping[str, Any], spec_sha256: str,
) -> bool:
    return (
        gate.get("status") == "READY"
        and receipt.get("status") == "COMPLETED"
        and receipt.get("gauntlet_decision_sha256") == gate["decision_sha256"]
        and receipt.get("spec") == job.to_dict()
        and receipt.get("spec_sha256") == spec_sha256
    )


def duplicate_training_job(resolved: X8JobSpec, registry: Sequence[X8JobSpec]) -> str | None:
    fields = ("architecture", "objective", "recipe", "scale", "seed", "updates", "continual_mode")
    return next((
        job.job_id for job in registry if not job.dynamic_gauntlet_routed
        and all(getattr(job, field) == getattr(resolved, field) for field in fields)
    ), None)
