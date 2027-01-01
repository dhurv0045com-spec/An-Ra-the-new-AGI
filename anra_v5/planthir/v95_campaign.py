"""Reusable Level-8 multi-session execution, recovery, warm-parent & bundle runner for ELENDIL V9.5.

Provides content-addressed immutable IDs, strict pre-dispatch input/source/budget validation,
pilot-driven resource forecasting, dispatch-multiset verification, DAG-aware LPT dual-T4
scheduling, atomic ``os.link`` warm-parent sharing with full training-state parity checks,
Gauntlet v4/v95 stage gating with separated failure taxonomy, cold-confirmation custody checks,
and verified resume + lightweight analysis bundle export/reconstruction.
"""

from __future__ import annotations

import json
import os
import platform
import random
import tempfile
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import Enum
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from torch import nn

from .archives import (
    _SAFE_ARCHIVE_MEMBER_MAX_BYTES,
    DEFAULT_CHECKPOINT_CHUNK_BYTES,
    _stream_file_sha256,
    reassemble_chunked_member,
    safe_extract_planthir_archive,
    win_long_path,
    write_chunked_member_manifest,
)
from .execution import (
    _atomic_replace,
    sanitize_for_json,
    write_json_safe,
)

V95_MANIFEST_SCHEMA = "anra-planthir-v95-manifest-v1"
V95_LAUNCHER_SCHEMA = "anra-planthir-v95-launcher-v1"
V95_WARM_PARENT_SCHEMA = "anra-planthir-warm-parent-v1"
V95_EXACT_STATE_SCHEMA = "anra-planthir-v95-exact-state-v1"
V95_RESUME_BUNDLE_SCHEMA = "anra-planthir-v95-resume-bundle-v1"
V95_ANALYSIS_BUNDLE_SCHEMA = "anra-planthir-v95-analysis-bundle-v1"
V95_SELECTION_RECEIPT_SCHEMA = "anra-planthir-selection-receipt-v1"
V95_ANALYSIS_MAX_BYTES = 5 * 1024 * 1024
V95_DEFAULT_EXPORT_RESERVE_MINUTES = 25.0
V95_DEFAULT_MAX_SESSION_MINUTES = 600.0
V95_DEFAULT_CHUNK_BYTES = DEFAULT_CHECKPOINT_CHUNK_BYTES

ENTITY_PREFIXES: dict[str, str] = {
    "hypothesis": "hyp",
    "configuration": "cfg",
    "fit": "fit",
    "parent_checkpoint": "par",
    "evaluation": "evl",
    "correction": "cor",
    "confirmation": "cfm",
}


class LifecycleState(str, Enum):
    """Strict separation between attempted fit, completed fit, failure states, and scientific resolution."""

    PENDING = "PENDING"
    ATTEMPTED = "ATTEMPTED"
    COMPLETED_UNTESTED = "COMPLETED_UNTESTED"
    EVALUATED = "EVALUATED"
    SCIENTIFICALLY_RESOLVED = "SCIENTIFICALLY_RESOLVED"
    FAILED_MODEL = "FAILED_MODEL"
    FAILED_ADAPTER = "FAILED_ADAPTER"
    FAILED_INFRA = "FAILED_INFRA"
    BLOCKED_MISSING_INPUT = "BLOCKED_MISSING_INPUT"
    INCOMPLETE_EVIDENCE = "INCOMPLETE_EVIDENCE"
    UNSUPPORTED = "UNSUPPORTED"


class OutcomeCategory(str, Enum):
    """Non-collapsible outcome states for Gauntlet v4/v95 and infrastructure checks."""

    PASS = "PASS"
    MODEL_FAIL = "MODEL_FAIL"
    ADAPTER_ERROR = "ADAPTER_ERROR"
    INFRASTRUCTURE_ERROR = "INFRASTRUCTURE_ERROR"
    MISSING_INPUT = "MISSING_INPUT"
    INCOMPLETE_EVIDENCE = "INCOMPLETE_EVIDENCE"
    UNSUPPORTED = "UNSUPPORTED"


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(obj: Any) -> str:
    return json.dumps(sanitize_for_json(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)


def compute_immutable_id(kind: str, payload: Mapping[str, Any]) -> str:
    """Compute a deterministic content-addressed immutable ID for any V9.5 entity."""

    if kind not in ENTITY_PREFIXES:
        raise ValueError(f"Unknown entity kind {kind!r}; expected one of {sorted(ENTITY_PREFIXES)}")
    prefix = ENTITY_PREFIXES[kind]
    digest = sha256(f"{kind}:{_canonical_json(payload)}".encode()).hexdigest()[:16]
    return f"{prefix}-{digest}"


@dataclass(frozen=True)
class EntityIdSet:
    """Immutable identifiers linked to one campaign fit or evaluation unit."""

    hypothesis_id: str
    configuration_id: str
    fit_id: str
    parent_checkpoint_id: str | None = None
    evaluation_id: str | None = None
    correction_id: str | None = None
    confirmation_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def exact_dedup_key(job: Mapping[str, Any]) -> str:
    """Return an exact-match deduplication key (refuses fuzzy matching on partial specs)."""

    required = (
        "volume",
        "track",
        "arm",
        "scale",
        "seed",
        "updates",
        "effective_batch_size",
        "source_commit",
        "protocol_sha256",
    )
    missing = [k for k in required if k not in job or job[k] is None]
    if missing:
        raise ValueError(f"Cannot compute exact dedup key; missing required fields: {missing}")
    return compute_immutable_id(
        "configuration",
        {
            **{k: job[k] for k in required},
            "parent_checkpoint_id": job.get("parent_checkpoint_id"),
            "optimizer": job.get("optimizer", "adamw"),
            "objective": job.get("objective", "default"),
        },
    )


def deduplicate_exact_jobs(jobs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Deduplicate strictly exact matches only; preserve distinct configs even if names look similar."""

    kept: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    for raw in jobs:
        job = dict(raw)
        key = exact_dedup_key(job)
        jid = str(job["job_id"])
        if key in seen:
            duplicates.append({"job_id": jid, "duplicate_of": seen[key], "exact_key": key})
        else:
            seen[key] = jid
            job["exact_dedup_key"] = key
            kept.append(job)
    return {"kept": kept, "duplicates": duplicates, "exact_unique_count": len(kept)}


# ---------------------------------------------------------------------------
# Selection receipts (PF-4) & authoritative V9.5 manifest builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectionReceipt:
    """Verified open-qualification selection receipt for dynamically populating gated waves."""

    status: str
    protocol_sha256: str
    source_commit: str
    selected_candidates: tuple[dict[str, Any], ...]
    schema: str = V95_SELECTION_RECEIPT_SCHEMA
    receipt_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_selection_receipt(
    receipt: SelectionReceipt | Mapping[str, Any],
    *,
    expected_protocol_sha256: str,
    expected_source_commit: str,
) -> dict[str, Any]:
    """Fail closed unless a SelectionReceipt is qualified, non-empty, and SHA-matched."""

    doc = receipt.to_dict() if isinstance(receipt, SelectionReceipt) else dict(receipt)
    errors: list[str] = []
    if doc.get("schema") != V95_SELECTION_RECEIPT_SCHEMA:
        errors.append(f"Unexpected selection receipt schema: {doc.get('schema')!r}")
    if doc.get("status") != "CANDIDATES_QUALIFIED":
        errors.append(f"Selection receipt status must be 'CANDIDATES_QUALIFIED', got {doc.get('status')!r}")
    if str(doc.get("protocol_sha256") or "") != str(expected_protocol_sha256):
        errors.append(
            f"Protocol SHA mismatch: receipt={doc.get('protocol_sha256')!r} != expected={expected_protocol_sha256!r}"
        )
    if str(doc.get("source_commit") or "") != str(expected_source_commit):
        errors.append(
            f"Source commit mismatch: receipt={doc.get('source_commit')!r} != expected={expected_source_commit!r}"
        )
    raw_cands = list(doc.get("selected_candidates") or ())
    if not raw_cands:
        errors.append("Selection receipt has no selected_candidates.")
    else:
        for i, cand in enumerate(raw_cands):
            if not isinstance(cand, Mapping) or not cand.get("arm"):
                errors.append(f"selected_candidates[{i}] must be a mapping with a non-empty 'arm'.")
    declared_sha = doc.get("receipt_sha256")
    if declared_sha is not None:
        unsigned = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        actual_sha = sha256(_canonical_json(unsigned).encode("utf-8")).hexdigest()
        if str(declared_sha).lower() != actual_sha.lower():
            errors.append(f"Selection receipt SHA mismatch: declared={declared_sha} != actual={actual_sha}")
    return {
        "valid": not errors,
        "errors": errors,
        "selected_count": len(raw_cands),
        "selected_candidates": [dict(c) for c in raw_cands if isinstance(c, Mapping)],
    }


def build_v95_campaign_manifest(
    *,
    source_commit: str,
    protocol_sha256: str,
    s9_count: int = 72,
    s20_count: int = 60,
    s50_count: int = 12,
    include_frozen_audits: bool = True,
    include_controls: bool = True,
    include_cold_confirmation: bool = True,
    planning_numbers_only: bool = True,
    legacy_s50_retraining: bool = False,
    optional_parent_ids: Sequence[str] = ("legacy_v94_billion_parent",),
    pilot_job_ids: Sequence[str] | None = None,
    selection_receipt: SelectionReceipt | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an authoritative V9.5 conditional DAG manifest.

    Default counts illustrate ``72 S9 + 60 S20 + up to 12 original S50`` fits plus frozen audits,
    matched controls, and cold confirmation. ``legacy_s50_retraining`` is strictly forbidden.
    """

    if legacy_s50_retraining:
        raise ValueError("LEGACY_S50_RETRAINING_FORBIDDEN: reuse frozen V9.4 BILLION weights instead.")

    jobs: list[dict[str, Any]] = []
    hypotheses: dict[str, str] = {}

    def _hyp(name: str, statement: str) -> str:
        hid = compute_immutable_id("hypothesis", {"name": name, "statement": statement, "protocol": protocol_sha256})
        hypotheses[name] = hid
        return hid

    h_frozen = _hyp("frozen_length_audit", "V9.4 BILLION off-length collapse occurs from position/length mismatch.")
    h_induct = _hyp("addressed_induction", "Demo-centered pointer bank generalizes across renamed symbols and lengths.")
    h_retain = _hyp("retention_tradeoff", "Replay/consolidation preserves old decision accuracy while learning new ops.")
    h_scale = _hyp("s50_scale", "Original S50 scaling improves addressed induction without degrading controls.")

    opt_parents = {
        pid: {"parent_id": pid, "optional": True, "present": False}
        for pid in optional_parent_ids
    }

    # 1. Frozen audits (zero retraining)
    audit_ids: list[str] = []
    if include_frozen_audits:
        for aid, opt_par in (
            ("audit_v94_billion_length", optional_parent_ids[0] if optional_parent_ids else None),
            ("audit_v93_byte_value_baseline", None),
        ):
            cfg_id = compute_immutable_id(
                "configuration",
                {"job_id": aid, "track": "frozen_audit", "source_commit": source_commit, "protocol": protocol_sha256},
            )
            fit_id = compute_immutable_id("fit", {"cfg": cfg_id, "seed": 701})
            audit_ids.append(aid)
            jobs.append(
                {
                    "job_id": aid,
                    "volume": "frozen_audits",
                    "track": "frozen_audit",
                    "arm": aid,
                    "scale": "frozen",
                    "seed": 701,
                    "updates": 0,
                    "effective_batch_size": 0,
                    "optimizer": "none",
                    "is_control": False,
                    "is_evaluation_only": True,
                    "requires_training": False,
                    "depends_on": [],
                    "optional_depends_on": [opt_par] if opt_par else [],
                    "parent_checkpoint_id": opt_par,
                    "optional_parent": bool(opt_par),
                    "estimated_seconds": 30.0,
                    "source_commit": source_commit,
                    "protocol_sha256": protocol_sha256,
                    "ids": EntityIdSet(
                        hypothesis_id=h_frozen,
                        configuration_id=cfg_id,
                        fit_id=fit_id,
                        parent_checkpoint_id=opt_par,
                    ).to_dict(),
                }
            )

    # 2. S9 fits (e.g., 72 total = discovery + donor controls)
    s9_ids: list[str] = []
    s9_seeds = (701, 727, 751)
    for idx in range(int(s9_count)):
        seed = s9_seeds[idx % len(s9_seeds)]
        is_ctrl = include_controls and (idx % 4 == 3)
        arm = f"s9_ctrl_{idx:02d}" if is_ctrl else f"s9_arm_{idx:02d}"
        vol = "discovery" if idx < max(1, int(s9_count) - 9) else "donors"
        jid = f"{vol}-{arm}-{seed}"
        cfg_id = compute_immutable_id(
            "configuration",
            {"job_id": jid, "scale": "S9", "seed": seed, "updates": 2048, "source_commit": source_commit, "protocol": protocol_sha256},
        )
        fit_id = compute_immutable_id("fit", {"cfg": cfg_id, "seed": seed})
        s9_ids.append(jid)
        jobs.append(
            {
                "job_id": jid,
                "volume": vol,
                "track": "program" if vol == "discovery" else "donor",
                "arm": arm,
                "scale": "S9",
                "seed": seed,
                "updates": 2048 if vol == "discovery" else 384,
                "effective_batch_size": 16 if vol == "discovery" else 8,
                "optimizer": "adamw" if idx % 2 == 0 else "muon_v3",
                "is_control": is_ctrl,
                "is_evaluation_only": False,
                "requires_training": True,
                "depends_on": [],
                "optional_depends_on": list(audit_ids[:1]) if idx == 0 and audit_ids else [],
                "parent_checkpoint_id": None,
                "optional_parent": False,
                "estimated_seconds": 180.0 if vol == "discovery" else 90.0,
                "source_commit": source_commit,
                "protocol_sha256": protocol_sha256,
                "ids": EntityIdSet(hypothesis_id=h_induct, configuration_id=cfg_id, fit_id=fit_id).to_dict(),
            }
        )

    # 3. S20 fits (conditional on discovery S9 gate when discovery exists)
    s20_gate_deps = s9_ids[: min(3, len(s9_ids))]
    s20_ids: list[str] = []
    s20_seeds = (601, 617, 643, 701, 727)
    for idx in range(int(s20_count)):
        seed = s20_seeds[idx % len(s20_seeds)]
        is_ctrl = include_controls and (idx % 5 == 4)
        vol = "retention" if idx < max(1, int(s20_count) // 3) else "replication"
        arm = f"s20_ctrl_{idx:02d}" if is_ctrl else f"s20_arm_{idx:02d}"
        jid = f"{vol}-{arm}-{seed}"
        cfg_id = compute_immutable_id(
            "configuration",
            {"job_id": jid, "scale": "S20", "seed": seed, "updates": 2048, "source_commit": source_commit, "protocol": protocol_sha256},
        )
        fit_id = compute_immutable_id("fit", {"cfg": cfg_id, "seed": seed})
        s20_ids.append(jid)
        jobs.append(
            {
                "job_id": jid,
                "volume": vol,
                "track": "retention" if vol == "retention" else "program",
                "arm": arm,
                "scale": "S20",
                "seed": seed,
                "updates": 2048,
                "effective_batch_size": 8 if vol == "retention" else 16,
                "optimizer": "adamw" if idx % 2 == 0 else "muon_v3",
                "is_control": is_ctrl,
                "is_evaluation_only": False,
                "requires_training": True,
                "depends_on": list(s20_gate_deps),
                "optional_depends_on": [],
                "parent_checkpoint_id": optional_parent_ids[0] if (vol == "retention" and optional_parent_ids) else None,
                "optional_parent": bool(vol == "retention" and optional_parent_ids),
                "estimated_seconds": 600.0,
                "source_commit": source_commit,
                "protocol_sha256": protocol_sha256,
                "ids": EntityIdSet(
                    hypothesis_id=h_retain if vol == "retention" else h_induct,
                    configuration_id=cfg_id,
                    fit_id=fit_id,
                    parent_checkpoint_id=optional_parent_ids[0] if (vol == "retention" and optional_parent_ids) else None,
                ).to_dict(),
            }
        )

    # 4. Up to 12 original S50 fits (strictly conditional on S20 replication gate; zero legacy S50 retraining)
    s50_gate_deps = s20_ids[: min(5, len(s20_ids))]
    s50_ids: list[str] = []
    for idx in range(int(s50_count)):
        seed = (701, 727, 751)[idx % 3]
        is_ctrl = include_controls and (idx % 4 == 3)
        arm = f"s50_orig_ctrl_{idx:02d}" if is_ctrl else f"s50_orig_arm_{idx:02d}"
        jid = f"scale-{arm}-{seed}"
        cfg_id = compute_immutable_id(
            "configuration",
            {"job_id": jid, "scale": "S50", "seed": seed, "updates": 2048, "source_commit": source_commit, "protocol": protocol_sha256},
        )
        fit_id = compute_immutable_id("fit", {"cfg": cfg_id, "seed": seed})
        s50_ids.append(jid)
        jobs.append(
            {
                "job_id": jid,
                "volume": "scale",
                "track": "program",
                "arm": arm,
                "scale": "S50",
                "seed": seed,
                "updates": 2048,
                "effective_batch_size": 16,
                "optimizer": "adamw" if idx % 2 == 0 else "muon_v3",
                "is_control": is_ctrl,
                "is_evaluation_only": False,
                "requires_training": True,
                "depends_on": list(s50_gate_deps),
                "optional_depends_on": [],
                "parent_checkpoint_id": None,
                "optional_parent": False,
                "estimated_seconds": 1800.0,
                "source_commit": source_commit,
                "protocol_sha256": protocol_sha256,
                "ids": EntityIdSet(hypothesis_id=h_scale, configuration_id=cfg_id, fit_id=fit_id).to_dict(),
            }
        )

    # 4b. Dynamically hydrated selected_wave jobs from a verified SelectionReceipt (PF-4)
    selected_ids: list[str] = []
    selection_meta: dict[str, Any] | None = None
    if selection_receipt is not None:
        sel_check = verify_selection_receipt(
            selection_receipt,
            expected_protocol_sha256=protocol_sha256,
            expected_source_commit=source_commit,
        )
        if not sel_check["valid"]:
            raise ValueError(f"INVALID_SELECTION_RECEIPT: {sel_check['errors']}")
        sel_deps = list(s50_ids or s20_ids or s9_ids)
        for idx, cand in enumerate(sel_check["selected_candidates"]):
            arm = str(cand["arm"])
            seed = int(cand.get("seed", (701, 727, 751)[idx % 3]))
            scale = str(cand.get("scale", "S20"))
            updates = int(cand.get("updates", 2048))
            eff_bs = int(cand.get("effective_batch_size", 16))
            jid = str(cand.get("job_id") or f"selected_wave-{arm}-{seed}")
            cfg_id = compute_immutable_id(
                "configuration",
                {
                    "job_id": jid,
                    "arm": arm,
                    "scale": scale,
                    "seed": seed,
                    "updates": updates,
                    "source_commit": source_commit,
                    "protocol": protocol_sha256,
                },
            )
            fit_id = compute_immutable_id("fit", {"cfg": cfg_id, "seed": seed})
            selected_ids.append(jid)
            jobs.append(
                {
                    "job_id": jid,
                    "volume": "selected_wave",
                    "track": str(cand.get("track", "selected")),
                    "arm": arm,
                    "scale": scale,
                    "seed": seed,
                    "updates": updates,
                    "effective_batch_size": eff_bs,
                    "optimizer": str(cand.get("optimizer", "adamw")),
                    "is_control": bool(cand.get("is_control", False)),
                    "is_evaluation_only": False,
                    "requires_training": True,
                    "depends_on": list(cand.get("depends_on", sel_deps)),
                    "optional_depends_on": [],
                    "parent_checkpoint_id": cand.get("parent_checkpoint_id"),
                    "optional_parent": False,
                    "estimated_seconds": float(cand.get("estimated_seconds", 600.0)),
                    "source_commit": source_commit,
                    "protocol_sha256": protocol_sha256,
                    "ids": EntityIdSet(
                        hypothesis_id=h_scale,
                        configuration_id=cfg_id,
                        fit_id=fit_id,
                        parent_checkpoint_id=cand.get("parent_checkpoint_id"),
                    ).to_dict(),
                }
            )
        selection_meta = {
            "status": "CANDIDATES_QUALIFIED",
            "selected_count": len(selected_ids),
            "selected_job_ids": list(selected_ids),
        }

    # 5. Cold independent confirmation (strictly separate from training!)
    confirm_id = None
    if include_cold_confirmation:
        confirm_targets = selected_ids or s50_ids or s20_ids or s9_ids
        confirm_id = compute_immutable_id(
            "confirmation",
            {"protocol": protocol_sha256, "source_commit": source_commit, "targets": confirm_targets},
        )
        jobs.append(
            {
                "job_id": "cold_confirmation_v95",
                "volume": "confirmation",
                "track": "cold_confirmation",
                "arm": "sealed_confirm",
                "scale": "frozen",
                "seed": 900001,
                "updates": 0,
                "effective_batch_size": 0,
                "optimizer": "none",
                "is_control": False,
                "is_evaluation_only": True,
                "requires_training": False,
                "depends_on": list(confirm_targets),
                "optional_depends_on": [],
                "parent_checkpoint_id": None,
                "optional_parent": False,
                "estimated_seconds": 240.0,
                "source_commit": source_commit,
                "protocol_sha256": protocol_sha256,
                "ids": EntityIdSet(
                    hypothesis_id=h_scale,
                    configuration_id=compute_immutable_id("configuration", {"job_id": "cold_confirmation_v95", "protocol": protocol_sha256}),
                    fit_id=compute_immutable_id("fit", {"job_id": "cold_confirmation_v95", "protocol": protocol_sha256}),
                    confirmation_id=confirm_id,
                ).to_dict(),
            }
        )

    if pilot_job_ids is not None:
        all_ids = {j["job_id"] for j in jobs}
        unknown = [p for p in pilot_job_ids if p not in all_ids]
        if unknown:
            raise ValueError(f"pilot_job_ids not present in authoritative registry: {unknown}")

    dag_check = validate_dependency_graph(jobs)
    if not dag_check["valid"]:
        raise ValueError(f"Invalid V9.5 dependency graph: {dag_check['errors']}")

    return {
        "schema": V95_MANIFEST_SCHEMA,
        "generated_at": _utc_now(),
        "source_commit": source_commit,
        "protocol_sha256": protocol_sha256,
        "planning_numbers_only": bool(planning_numbers_only),
        "legacy_s50_retraining": False,
        "authoritative_graph": True,
        "hypotheses": hypotheses,
        "optional_parents": opt_parents,
        "confirmation_id": confirm_id,
        "selection_receipt": selection_meta,
        "pilot_job_ids": list(pilot_job_ids) if pilot_job_ids is not None else None,
        "summary_counts": {
            "total_registered_jobs": len(jobs),
            "s9_fits": len(s9_ids),
            "s20_fits": len(s20_ids),
            "s50_original_fits": len(s50_ids),
            "selected_wave_fits": len(selected_ids),
            "frozen_audits": len(audit_ids),
            "controls": sum(1 for j in jobs if j.get("is_control")),
            "cold_confirmation_jobs": 1 if include_cold_confirmation else 0,
        },
        "jobs": jobs,
    }


def validate_dependency_graph(jobs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify DAG uniqueness, dependency existence, and acyclicity (Kahn topological sort)."""

    errors: list[str] = []
    by_id: dict[str, Mapping[str, Any]] = {}
    for j in jobs:
        jid = str(j.get("job_id") or "")
        if not jid:
            errors.append("Job missing job_id")
            continue
        if jid in by_id:
            errors.append(f"Duplicate job_id: {jid}")
        by_id[jid] = j

    indeg: dict[str, int] = {jid: 0 for jid in by_id}
    adj: dict[str, list[str]] = {jid: [] for jid in by_id}
    for jid, j in by_id.items():
        for dep in j.get("depends_on") or ():
            if dep not in by_id:
                errors.append(f"Job {jid} depends on unknown job {dep}")
            else:
                adj[str(dep)].append(jid)
                indeg[jid] += 1

    queue = sorted(jid for jid, d in indeg.items() if d == 0)
    topo: list[str] = []
    while queue:
        cur = queue.pop(0)
        topo.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if len(topo) != len(by_id):
        errors.append("Dependency graph contains a cycle.")

    return {"valid": not errors, "errors": errors, "topological_order": topo, "node_count": len(by_id)}


def plan_dry_run_map(
    manifest: Mapping[str, Any],
    *,
    available_optional_parents: Sequence[str] = (),
    completed_job_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Produce a dry-run dependency map showing waves, optional absences, and runnable jobs."""

    jobs = list(manifest.get("jobs") or ())
    present_opt = set(available_optional_parents)
    done = set(completed_job_ids)
    by_id = {j["job_id"]: j for j in jobs}
    pilot_filter = set(manifest["pilot_job_ids"]) if manifest.get("pilot_job_ids") is not None else None

    optional_absent: list[dict[str, str]] = []
    runnable: list[str] = []
    blocked: dict[str, list[str]] = {}
    depths: dict[str, int] = {}

    def _depth(jid: str) -> int:
        if jid in depths:
            return depths[jid]
        deps = by_id[jid].get("depends_on") or []
        val = 0 if not deps else 1 + max(_depth(d) for d in deps)
        depths[jid] = val
        return val

    waves: dict[int, list[str]] = {}
    for j in jobs:
        jid = j["job_id"]
        d = _depth(jid)
        waves.setdefault(d, []).append(jid)
        if j.get("optional_parent") and j.get("parent_checkpoint_id") and j["parent_checkpoint_id"] not in present_opt:
            optional_absent.append({"job_id": jid, "optional_parent_id": str(j["parent_checkpoint_id"]), "status": "OPTIONAL_PARENT_ABSENT"})
        if jid in done:
            continue
        if pilot_filter is not None and jid not in pilot_filter:
            continue
        missing = [dep for dep in (j.get("depends_on") or ()) if dep not in done]
        if missing:
            blocked[jid] = missing
        else:
            runnable.append(jid)

    return {
        "schema": "anra-planthir-v95-dry-run-map-v1",
        "authoritative_total_jobs": len(jobs),
        "pilot_subset_active": pilot_filter is not None,
        "pilot_subset_count": len(pilot_filter) if pilot_filter is not None else None,
        "runnable_now": runnable,
        "blocked": blocked,
        "optional_parents_absent": optional_absent,
        "waves": [{"wave": w, "count": len(ids), "sample_ids": ids[:5], "job_ids": ids} for w, ids in sorted(waves.items())],
    }


# ---------------------------------------------------------------------------
# Strict pre-dispatch validator & stable launcher manifest
# ---------------------------------------------------------------------------


def build_stable_launcher_manifest(
    *,
    launcher_id: str,
    source_commit: str,
    branch: str,
    protocol_sha256: str,
    input_mounts: Mapping[str, Mapping[str, Any]],
    framework_pins: Mapping[str, str],
    session_minutes: float = 600.0,
    export_reserve_minutes: float = V95_DEFAULT_EXPORT_RESERVE_MINUTES,
    min_session_minutes: float = 60.0,
) -> dict[str, Any]:
    """Build an explicit version manifest preserving stable launcher input paths across updates."""

    return {
        "schema": V95_LAUNCHER_SCHEMA,
        "launcher_id": str(launcher_id),
        "source_commit": str(source_commit),
        "branch": str(branch),
        "protocol_sha256": str(protocol_sha256),
        "stable_input_mounts": dict(sanitize_for_json(input_mounts)),
        "framework_pins": {str(k): str(v) for k, v in framework_pins.items()},
        "session_minutes": float(session_minutes),
        "export_reserve_minutes": float(export_reserve_minutes),
        "min_session_minutes": float(min_session_minutes),
        "created_at": _utc_now(),
    }


def verify_launcher_compatibility(
    launcher_manifest: Mapping[str, Any],
    *,
    actual_source_commit: str,
    actual_branch: str,
    actual_protocol_sha256: str,
    actual_session_minutes: float | None = None,
) -> dict[str, Any]:
    """Reject silent source, branch, protocol, or launch-budget drift before dispatch."""

    defects: list[dict[str, str]] = []
    if str(launcher_manifest.get("source_commit")) != str(actual_source_commit):
        defects.append(
            {
                "code": "SILENT_SOURCE_DRIFT",
                "detail": f"Expected source {launcher_manifest.get('source_commit')}, got {actual_source_commit}.",
                "remediation": f"Rebuild/pin launcher to commit {actual_source_commit} or checkout {launcher_manifest.get('source_commit')}.",
            }
        )
    if str(launcher_manifest.get("branch")) != str(actual_branch):
        defects.append(
            {
                "code": "BRANCH_PIN_MISMATCH",
                "detail": f"Expected branch {launcher_manifest.get('branch')}, got {actual_branch}.",
                "remediation": f"Switch to branch {launcher_manifest.get('branch')} or re-pin launcher manifest explicitly.",
            }
        )
    if str(launcher_manifest.get("protocol_sha256")) != str(actual_protocol_sha256):
        defects.append(
            {
                "code": "PROTOCOL_DRIFT",
                "detail": f"Expected protocol {launcher_manifest.get('protocol_sha256')}, got {actual_protocol_sha256}.",
                "remediation": "Re-register protocol and export a new launcher version manifest; never mix protocol hashes.",
            }
        )
    if actual_session_minutes is not None:
        floor = float(launcher_manifest.get("min_session_minutes", 60.0))
        if float(actual_session_minutes) < floor:
            defects.append(
                {
                    "code": "SESSION_BUDGET_BELOW_FLOOR",
                    "detail": f"Effective session_minutes={actual_session_minutes} < min_session_minutes={floor}.",
                    "remediation": f"Pass --session-minutes >= {floor} (including setup and export reserve) before launch.",
                }
            )
    return {"passed": not defects, "defects": defects}


def validate_preflight_inputs(
    *,
    required_inputs: Sequence[Mapping[str, Any]],
    source_files: Mapping[str, str] = (),  # type: ignore[assignment]
    expected_branch: str | None = None,
    actual_branch: str | None = None,
    expected_commit: str | None = None,
    actual_commit: str | None = None,
    expected_framework: Mapping[str, str] | None = None,
    actual_framework: Mapping[str, str] | None = None,
    adapter_capabilities: Mapping[str, Any] | None = None,
    required_io_contract: str | None = None,
    free_disk_bytes: int | None = None,
    estimated_work_bytes: int = 0,
    estimated_export_bytes: int = 0,
    disk_reserve_bytes: int = 2 * 1024 * 1024 * 1024,
    available_vram_bytes: int | None = None,
    estimated_peak_vram_bytes: int = 0,
    effective_session_minutes: float | None = None,
    export_reserve_minutes: float = V95_DEFAULT_EXPORT_RESERVE_MINUTES,
    min_usable_minutes: float = 15.0,
    max_session_minutes: float | None = None,
    min_export_reserve_minutes: float | None = None,
    selection_receipt: SelectionReceipt | Mapping[str, Any] | None = None,
    expected_protocol_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate inputs, hashes, archive membership, pins, framework, adapter, disk, VRAM & launch budget.

    Every failure includes a machine-readable ``code``, ``asset``, ``detail``, and precise ``remediation``.
    """

    issues: list[dict[str, str]] = []

    def _err(code: str, asset: str, detail: str, remediation: str, *, optional: bool = False) -> None:
        issues.append(
            {
                "code": code,
                "severity": "WARNING" if optional else "ERROR",
                "asset": asset,
                "detail": detail,
                "remediation": remediation,
            }
        )

    # 1. Input filenames, SHA-256 hashes & archive membership
    for spec in required_inputs:
        name = str(spec.get("name") or spec.get("path") or "unknown")
        path = Path(str(spec["path"]))
        optional = bool(spec.get("optional", False))
        expected_sha = spec.get("sha256")
        expected_members = list(spec.get("required_members") or ())
        remed = str(spec.get("remediation") or f"Attach exact input file {path.name!r} at {path} and verify SHA-256.")

        if not win_long_path(path).is_file():
            _err("MISSING_INPUT_FILE", name, f"File not found: {path}", remed, optional=optional)
            continue
        if expected_sha:
            actual_sha = _stream_file_sha256(path)
            if actual_sha.lower() != str(expected_sha).lower():
                _err(
                    "INPUT_SHA256_MISMATCH",
                    name,
                    f"SHA-256 mismatch for {path.name}: actual={actual_sha}, expected={expected_sha}",
                    f"Replace {path} with the exact asset matching SHA-256 {expected_sha}.",
                    optional=optional,
                )
        if expected_members:
            try:
                with zipfile.ZipFile(win_long_path(path), "r") as zf:
                    names = set(zf.namelist())
                    for info in zf.infolist():
                        if info.file_size > _SAFE_ARCHIVE_MEMBER_MAX_BYTES:
                            _err(
                                "ARCHIVE_MEMBER_OVERSIZE",
                                name,
                                f"Member {info.filename!r} ({info.file_size} B) exceeds 512 MiB ceiling.",
                                "Repack oversized active state with write_chunked_member_manifest (256 MiB chunks).",
                                optional=optional,
                            )
                missing_m = [m for m in expected_members if m not in names]
                if missing_m:
                    _err(
                        "MISSING_ARCHIVE_MEMBER",
                        name,
                        f"Archive {path.name} missing required member(s): {missing_m}",
                        f"Supply the complete archive containing {missing_m}; do not attach ANALYSIS zip where FULL/RESUME is required.",
                        optional=optional,
                    )
            except zipfile.BadZipFile as exc:
                _err(
                    "CORRUPT_ARCHIVE_INPUT",
                    name,
                    f"Invalid zip file {path.name}: {exc}",
                    f"Re-download {path.name} and verify its .sha256 sidecar before retry.",
                    optional=optional,
                )

    # 2. Source contents (reject silent source drift)
    if isinstance(source_files, Mapping):
        for rel, exp_sha in source_files.items():
            sp = Path(str(rel))
            if not win_long_path(sp).is_file():
                _err("SOURCE_FILE_MISSING", str(rel), f"Pinned source file missing: {rel}", f"Restore {rel} from commit {expected_commit or 'HEAD'}.")
            elif _stream_file_sha256(sp).lower() != str(exp_sha).lower():
                _err(
                    "SOURCE_CONTENT_DRIFT",
                    str(rel),
                    f"File content hash drifted from pinned digest for {rel}.",
                    f"Restore unmodified {rel} or cut a new commit SHA and update the launcher manifest.",
                )

    # 3. Branch & commit pins
    if expected_branch and actual_branch and expected_branch != actual_branch:
        _err(
            "BRANCH_PIN_MISMATCH",
            "git_branch",
            f"Active branch {actual_branch!r} != pinned branch {expected_branch!r}.",
            f"Run: git checkout {expected_branch}",
        )
    if expected_commit and actual_commit and expected_commit != actual_commit:
        _err(
            "COMMIT_PIN_MISMATCH",
            "git_commit",
            f"Active commit {actual_commit!r} != pinned commit {expected_commit!r}.",
            f"Run: git checkout {expected_commit}",
        )

    # 4. Framework compatibility
    if expected_framework and actual_framework:
        for pkg, exp_ver in expected_framework.items():
            act_ver = actual_framework.get(pkg)
            if act_ver is None:
                _err(
                    "FRAMEWORK_MISSING",
                    pkg,
                    f"Missing framework version metadata for {pkg}.",
                    f"Install or expose {pkg} compatible with {exp_ver!r}.",
                )
            elif not str(act_ver).startswith(str(exp_ver)):
                _err(
                    "FRAMEWORK_VERSION_INCOMPATIBLE",
                    pkg,
                    f"{pkg} version {act_ver!r} incompatible with pinned prefix {exp_ver!r}.",
                    f"Use environment with {pkg}=={exp_ver}* (cold replay across minor Python/PyTorch versions can drift).",
                )

    # 5. Adapter support
    if required_io_contract and adapter_capabilities is not None:
        supported = set(adapter_capabilities.get("supported_io_contracts") or ())
        if required_io_contract not in supported:
            _err(
                "ADAPTER_CONTRACT_UNSUPPORTED",
                required_io_contract,
                f"Adapter does not support io_contract {required_io_contract!r}; supported={sorted(supported)}.",
                f"Provide a typed adapter implementing {required_io_contract!r} or route unsupported tracks explicitly as UNSUPPORTED.",
            )

    # 6. Disk & export budget
    if free_disk_bytes is not None:
        needed = int(estimated_work_bytes) + int(estimated_export_bytes) + int(disk_reserve_bytes)
        if int(free_disk_bytes) < needed:
            _err(
                "DISK_EXPORT_BUDGET_INSUFFICIENT",
                "disk",
                f"Free disk {free_disk_bytes} B < required {needed} B (work={estimated_work_bytes} + export={estimated_export_bytes} + reserve={disk_reserve_bytes}).",
                "Prune completed optimizer states after verification, move XLA cache to /tmp, or split the volume into smaller waves.",
            )

    # 7. VRAM budget
    if (
        available_vram_bytes is not None
        and estimated_peak_vram_bytes > 0
        and int(estimated_peak_vram_bytes) > int(available_vram_bytes)
    ):
        _err(
            "VRAM_BUDGET_EXCEEDED",
            "vram",
            f"Estimated peak VRAM {estimated_peak_vram_bytes} B > available {available_vram_bytes} B.",
            "Reduce microbatch size with matched gradient accumulation, enable checkpointing, or switch to a larger accelerator.",
        )

    # 8. Effective launch budget (floor, upper cap, and export reserve — PF-5)
    if min_export_reserve_minutes is not None and float(export_reserve_minutes) < float(min_export_reserve_minutes):
        _err(
            "EXPORT_RESERVE_TOO_SMALL",
            "export_reserve_minutes",
            f"Export reserve {export_reserve_minutes:.1f} min < required minimum {min_export_reserve_minutes:.1f} min.",
            f"Set export_reserve_minutes >= {min_export_reserve_minutes:.0f} min so durable exports cannot be clipped.",
        )
    if effective_session_minutes is not None:
        if max_session_minutes is not None and float(effective_session_minutes) > float(max_session_minutes):
            _err(
                "SESSION_BUDGET_EXCEEDS_CAP",
                "session_minutes",
                f"Effective session_minutes={effective_session_minutes:.1f} exceeds hard cap max_session_minutes={max_session_minutes:.1f}.",
                f"Cap session_minutes <= {max_session_minutes:.0f} min and resume across sessions with _RESUME.zip.",
            )
        usable = float(effective_session_minutes) - float(export_reserve_minutes)
        if usable < float(min_usable_minutes):
            _err(
                "LAUNCH_BUDGET_TOO_SHORT",
                "session_minutes",
                f"Usable time {usable:.1f} min (session={effective_session_minutes} - reserve={export_reserve_minutes}) < {min_usable_minutes} min.",
                f"Increase session_minutes above {float(export_reserve_minutes) + float(min_usable_minutes):.0f} min before dispatching workers.",
            )

    # 9. Selection receipt verification (PF-4)
    if selection_receipt is not None:
        sel_res = verify_selection_receipt(
            selection_receipt,
            expected_protocol_sha256=str(expected_protocol_sha256 or ""),
            expected_source_commit=str(expected_commit or ""),
        )
        if not sel_res["valid"]:
            _err(
                "INVALID_SELECTION_RECEIPT",
                "selection_receipt",
                "; ".join(sel_res["errors"]),
                "Supply a verified CANDIDATES_QUALIFIED SelectionReceipt matching expected protocol_sha256 and source_commit.",
            )

    errors = [i for i in issues if i["severity"] == "ERROR"]
    warnings = [i for i in issues if i["severity"] == "WARNING"]
    return {
        "passed": not errors,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Pilot-driven resource forecaster & DAG-aware LPT dual-T4 scheduler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PilotProfile:
    """Measured pilot timings/resources for one job family on a specific target device."""

    scale: str
    device_name: str
    measured_on_accelerator: bool
    ms_per_update: float
    scoring_seconds: float
    peak_vram_bytes: int
    export_bytes_per_job: int
    updates_measured: int


def forecast_volume_resources(
    manifest: Mapping[str, Any],
    pilots: Mapping[str, PilotProfile],
    *,
    completed_job_ids: Sequence[str] = (),
    parallel_gpus: int = 2,
    session_minutes: float = 540.0,
    export_reserve_minutes: float = V95_DEFAULT_EXPORT_RESERVE_MINUTES,
) -> dict[str, Any]:
    """Forecast GPU-hours, wall time, peak VRAM, storage, and remaining work per volume from pilots."""

    done = set(completed_job_ids)
    by_volume: dict[str, dict[str, Any]] = {}
    total_gpu_sec = 0.0
    total_export_bytes = 0
    max_vram_bytes = 0
    unmeasured_scales: set[str] = set()

    for j in manifest.get("jobs") or ():
        vol = str(j["volume"])
        scale = str(j["scale"])
        rec = by_volume.setdefault(
            vol,
            {
                "volume": vol,
                "total_jobs": 0,
                "completed_jobs": 0,
                "remaining_jobs": 0,
                "remaining_gpu_seconds": 0.0,
                "remaining_export_bytes": 0,
                "peak_vram_bytes": 0,
            },
        )
        rec["total_jobs"] += 1
        if j["job_id"] in done:
            rec["completed_jobs"] += 1
            continue
        rec["remaining_jobs"] += 1

        pilot = pilots.get(scale)
        if pilot is not None:
            if not pilot.measured_on_accelerator:
                unmeasured_scales.add(scale)
            job_sec = (int(j.get("updates", 0)) * pilot.ms_per_update / 1000.0) + pilot.scoring_seconds
            exp_b = pilot.export_bytes_per_job
            vram_b = pilot.peak_vram_bytes
        else:
            unmeasured_scales.add(scale)
            job_sec = float(j.get("estimated_seconds", 60.0))
            exp_b = 0
            vram_b = 0

        rec["remaining_gpu_seconds"] += job_sec
        rec["remaining_export_bytes"] += exp_b
        rec["peak_vram_bytes"] = max(rec["peak_vram_bytes"], vram_b)
        total_gpu_sec += job_sec
        total_export_bytes += exp_b
        max_vram_bytes = max(max_vram_bytes, vram_b)

    lanes = max(1, int(parallel_gpus))
    usable_min = max(1.0, float(session_minutes) - float(export_reserve_minutes))
    wall_min = (total_gpu_sec / 60.0) / lanes
    return {
        "schema": "anra-planthir-v95-forecast-v1",
        "honesty_tag": (
            "GPU_RUNTIME_UNMEASURED_ON_CPU_HOST" if unmeasured_scales else "MEASURED_TARGET_PILOT"
        ),
        "unmeasured_scales": sorted(unmeasured_scales),
        "parallel_gpus": lanes,
        "remaining_gpu_hours": round(total_gpu_sec / 3600.0, 4),
        "estimated_wall_minutes": round(wall_min, 2),
        "estimated_sessions_needed": int(max(1, np.ceil(wall_min / usable_min))) if total_gpu_sec > 0 else 0,
        "peak_vram_bytes": max_vram_bytes,
        "estimated_export_bytes": total_export_bytes,
        "export_reserve_minutes": float(export_reserve_minutes),
        "by_volume": list(by_volume.values()),
    }


def verify_dispatch_multiset(
    pending_job_ids: Sequence[str],
    formatted_worker_commands: Sequence[tuple[str, Sequence[str]]],
    *,
    job_id_flag: str = "--job-id",
) -> dict[str, Any]:
    """Verify final formatted worker command multiset equals pending IDs (catches duplicate+drop bugs)."""

    dispatched: list[str] = []
    for worker_id, cmd in formatted_worker_commands:
        tokens = list(cmd)
        found: str | None = None
        for idx, tok in enumerate(tokens):
            if tok == job_id_flag and idx + 1 < len(tokens):
                found = str(tokens[idx + 1])
                break
            if tok.startswith(job_id_flag + "="):
                found = tok.split("=", 1)[1]
                break
        if found is None:
            raise ValueError(f"Worker command for {worker_id} missing {job_id_flag}: {tokens}")
        dispatched.append(found)

    c_pend = Counter(str(x) for x in pending_job_ids)
    c_disp = Counter(dispatched)
    missing = sorted((c_pend - c_disp).elements())
    extra_or_dup = sorted((c_disp - c_pend).elements())
    if missing or extra_or_dup:
        raise ValueError(
            f"DISPATCH_MULTISET_MISMATCH: missing={missing}, duplicated_or_extra={extra_or_dup}"
        )
    return {
        "verified": True,
        "pending_count": len(pending_job_ids),
        "dispatched_count": len(dispatched),
        "missing": [],
        "duplicated_or_extra": [],
    }


def schedule_dual_t4_waves(
    jobs: Sequence[Mapping[str, Any]],
    *,
    durations_by_job: Mapping[str, float] | None = None,
    num_workers: int = 2,
    strategy: str = "lpt",
    deadline_seconds: float | None = None,
    export_reserve_seconds: float = 0.0,
    target_accelerator: str = "cuda",
    tpu_preflight_passed: bool = False,
) -> dict[str, Any]:
    """Assign independent runnable jobs across dual-T4 (or N) workers using LPT or FIFO.

    ``strategy="lpt"`` (Longest Processing Time first) minimizes tail straggler idle time on
    uneven S9/S20/S50 jobs without dropping any job or control. Refuses TPU unless preflight passed.
    """

    if str(target_accelerator).lower().startswith("tpu") and not tpu_preflight_passed:
        raise RuntimeError(
            "TPU_PREFLIGHT_REQUIRED: run_tpu_u0000_preflight_gate and tpu-preflight --strict-hygiene must pass before TPU dispatch."
        )

    n_w = max(1, int(num_workers))
    est = {
        str(j["job_id"]): float((durations_by_job or {}).get(str(j["job_id"]), j.get("estimated_seconds", 60.0)))
        for j in jobs
    }
    ordered = list(jobs)
    if strategy == "lpt":
        ordered.sort(key=lambda j: (-est[str(j["job_id"])], str(j["job_id"])))
    elif strategy != "fifo":
        raise ValueError(f"Unknown scheduling strategy {strategy!r}; expected 'lpt' or 'fifo'.")

    worker_load = [0.0] * n_w
    worker_queues: list[list[str]] = [[] for _ in range(n_w)]
    deferred: list[str] = []
    usable = (
        max(0.0, float(deadline_seconds) - float(export_reserve_seconds))
        if deadline_seconds is not None
        else None
    )

    for j in ordered:
        jid = str(j["job_id"])
        dur = est[jid]
        best = min(range(n_w), key=lambda w: (worker_load[w], w))
        if usable is not None and worker_load[best] + dur > usable:
            deferred.append(jid)
            continue
        worker_queues[best].append(jid)
        worker_load[best] += dur

    makespan = max(worker_load) if worker_load else 0.0
    total_work = sum(worker_load)
    util = (total_work / (makespan * n_w)) if makespan > 0 else 0.0
    return {
        "strategy": strategy,
        "num_workers": n_w,
        "worker_queues": worker_queues,
        "worker_loads_seconds": [round(x, 3) for x in worker_load],
        "makespan_seconds": round(makespan, 3),
        "utilization_fraction": round(util, 4),
        "deferred_for_reserve": deferred,
        "scheduled_count": sum(len(q) for q in worker_queues),
    }


# ---------------------------------------------------------------------------
# Atomic warm-parent sharing & full exact-resume state verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WarmParentIdentity:
    """Immutable identity guarding shared warm-parent creation across competing workers."""

    parent_id: str
    seed: int
    warm_updates: int
    scale: str
    effective_batch_size: int
    planned_total_updates: int
    dataset_digest: str
    param_names: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tensor_tree_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, Mapping):
        return {k: _tensor_tree_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_tensor_tree_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_tensor_tree_to_cpu(v) for v in obj)
    return obj


def _capture_rng_state() -> dict[str, Any]:
    cuda_states: list[torch.Tensor] = []
    if torch.cuda.is_available():
        try:
            cuda_states = [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
        except RuntimeError:
            cuda_states = []
    np_st = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (np_st[0], np_st[1].tolist(), int(np_st[2]), int(np_st[3]), float(np_st[4])),
        "torch_cpu": torch.get_rng_state().cpu().clone(),
        "torch_cuda": cuda_states,
    }


def _restore_rng_state(rng_state: Mapping[str, Any]) -> None:
    random.setstate(rng_state["python"])
    ns = rng_state["numpy"]
    np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), int(ns[2]), int(ns[3]), float(ns[4])))
    torch.set_rng_state(rng_state["torch_cpu"].clone())
    cuda_states = rng_state.get("torch_cuda") or []
    if cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.clone() for s in cuda_states])


def _param_digest(module: nn.Module) -> str:
    h = sha256()
    for name, p in module.named_parameters():
        h.update(name.encode("utf-8"))
        t = p.detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def publish_or_load_warm_parent(
    parent_path: Path | str,
    *,
    identity: WarmParentIdentity,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    sampler_state: Mapping[str, Any] | None = None,
    cursor: Mapping[str, Any] | None = None,
    partial_accumulation: Mapping[str, Any] | None = None,
    data_ownership: Mapping[str, Any] | None = None,
    allow_publish: bool = True,
) -> dict[str, Any]:
    """Atomically publish ONE winning warm parent using ``os.link`` across competing workers.

    Never overwrites the winning file. Loads and validates exact identity, model, optimizer,
    scheduler, scaler, RNG, sampler, cursor, partial accumulation, and data ownership into caller.
    """

    target = win_long_path(parent_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    actual_names = tuple(name for name, _ in model.named_parameters())
    if actual_names != identity.param_names:
        raise ValueError(f"WARM_PARENT_PARAM_ORDER_MISMATCH: {actual_names} != {identity.param_names}")

    won_race = False
    if not target.exists() and allow_publish:
        payload = {
            "schema": V95_WARM_PARENT_SCHEMA,
            "identity": identity.to_dict(),
            "model": _tensor_tree_to_cpu(model.state_dict()),
            "optimizer": _tensor_tree_to_cpu(optimizer.state_dict()),
            "scheduler": _tensor_tree_to_cpu(scheduler.state_dict()) if scheduler is not None else None,
            "scaler": _tensor_tree_to_cpu(scaler.state_dict()) if scaler is not None else None,
            "rng": _capture_rng_state(),
            "sampler_state": dict(sampler_state or {}),
            "cursor": dict(cursor or {"update_index": identity.warm_updates, "microbatch_index": 0}),
            "partial_accumulation": _tensor_tree_to_cpu(dict(partial_accumulation or {"accum_step": 0, "accum_target": 1, "pending_grads": {}})),
            "data_ownership": dict(data_ownership or {}),
            "interpreter": {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
            },
        }
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".warm-tmp-", suffix=".pt")
        os.close(fd)
        tmp_path = win_long_path(tmp_name)
        try:
            torch.save(payload, str(tmp_path))
            try:
                os.link(str(tmp_path), str(target))
                won_race = True
            except FileExistsError:
                won_race = False
        finally:
            tmp_path.unlink(missing_ok=True)

    if not target.is_file():
        raise FileNotFoundError(f"WARM_PARENT_MISSING: {parent_path}")

    loaded = torch.load(str(target), map_location="cpu", weights_only=False)
    if loaded.get("schema") != V95_WARM_PARENT_SCHEMA:
        raise ValueError(f"WARM_PARENT_SCHEMA_MISMATCH: {loaded.get('schema')!r}")

    saved_id = dict(loaded.get("identity") or {})
    if isinstance(saved_id.get("param_names"), list):
        saved_id["param_names"] = tuple(saved_id["param_names"])
    expected_id = identity.to_dict()
    if saved_id != expected_id:
        raise ValueError(f"WARM_PARENT_IDENTITY_MISMATCH: saved={saved_id} != expected={expected_id}")

    model.load_state_dict(loaded["model"], strict=True)
    optimizer.load_state_dict(loaded["optimizer"])
    if scheduler is not None and loaded.get("scheduler") is not None:
        scheduler.load_state_dict(loaded["scheduler"])
    if scaler is not None and loaded.get("scaler") is not None:
        scaler.load_state_dict(loaded["scaler"])
    _restore_rng_state(loaded["rng"])

    # Restore partial accumulation gradients if present
    pa = loaded.get("partial_accumulation") or {}
    pending_grads = pa.get("pending_grads") or {}
    if pending_grads:
        for name, p in model.named_parameters():
            if name in pending_grads:
                p.grad = pending_grads[name].to(device=p.device, dtype=p.dtype).clone()

    file_sha = _stream_file_sha256(target)
    return {
        "schema": V95_WARM_PARENT_SCHEMA,
        "parent_path": str(parent_path),
        "parent_file_sha256": file_sha,
        "model_param_digest": _param_digest(model),
        "won_publish_race": won_race,
        "identity": expected_id,
        "sampler_state": dict(loaded.get("sampler_state") or {}),
        "cursor": dict(loaded.get("cursor") or {}),
        "partial_accumulation": {
            "accum_step": int(pa.get("accum_step", 0)),
            "accum_target": int(pa.get("accum_target", 1)),
            "has_pending_grads": bool(pending_grads),
        },
        "data_ownership": dict(loaded.get("data_ownership") or {}),
        "reproducibility_limits": {
            "cpu_deterministic_exact": True,
            "cuda_non_deterministic_limit": "CUDA atomics/cuDNN may differ at 1e-6..1e-5 unless deterministic algorithms are enforced.",
            "interpreter": loaded.get("interpreter"),
        },
    }


def save_exact_training_snapshot(
    ckpt_path: Path | str,
    *,
    parent_id: str,
    parent_sha256: str | None,
    planned_updates: int,
    effective_batch_size: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cursor: Mapping[str, Any],
    scheduler: Any | None = None,
    scaler: Any | None = None,
    sampler_state: Mapping[str, Any] | None = None,
    partial_accumulation: Mapping[str, Any] | None = None,
    data_ownership: Mapping[str, Any] | None = None,
    chunk_bytes: int | None = None,
) -> dict[str, Any]:
    """Save a full exact-resume snapshot covering model, opt, sched, scaler, RNG, sampler, cursor, accum & ownership."""

    if not isinstance(cursor, Mapping) or "update_index" not in cursor:
        raise ValueError("INVALID_CURSOR: cursor['update_index'] must be a non-negative int.")
    upd_idx = cursor["update_index"]
    if isinstance(upd_idx, bool) or not isinstance(upd_idx, int) or upd_idx < 0:
        raise ValueError("INVALID_CURSOR: cursor['update_index'] must be a non-negative int.")

    pending_grads = {
        name: p.grad.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    pa = dict(partial_accumulation or {})
    pa.setdefault("accum_step", 0)
    pa.setdefault("accum_target", 1)
    pa["pending_grads"] = pending_grads

    payload = {
        "schema": V95_EXACT_STATE_SCHEMA,
        "checkpoint_type": "exact_resume",
        "parent_id": str(parent_id),
        "parent_sha256": parent_sha256,
        "planned_updates": int(planned_updates),
        "effective_batch_size": int(effective_batch_size),
        "model": _tensor_tree_to_cpu(model.state_dict()),
        "optimizer": _tensor_tree_to_cpu(optimizer.state_dict()),
        "scheduler": _tensor_tree_to_cpu(scheduler.state_dict()) if scheduler is not None else None,
        "scaler": _tensor_tree_to_cpu(scaler.state_dict()) if scaler is not None else None,
        "rng": _capture_rng_state(),
        "sampler_state": dict(sampler_state or {}),
        "cursor": dict(cursor),
        "partial_accumulation": pa,
        "data_ownership": dict(data_ownership or {}),
        "interpreter": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
        "saved_at": _utc_now(),
    }

    target = Path(ckpt_path)
    win_long_path(target).parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(win_long_path(target).parent), prefix=".snap-tmp-", suffix=".pt")
    os.close(fd)
    tmp_p = win_long_path(tmp_name)
    try:
        torch.save(payload, str(tmp_p))
        _atomic_replace(tmp_p, win_long_path(target))
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise

    file_sha = _stream_file_sha256(target)
    chunk_info = None
    if chunk_bytes is not None and win_long_path(target).stat().st_size > int(chunk_bytes):
        chunk_info = write_chunked_member_manifest(
            target,
            target.parent,
            member_name=target.name,
            chunk_bytes=int(chunk_bytes),
        )
    return {
        "schema": V95_EXACT_STATE_SCHEMA,
        "checkpoint_type": "exact_resume",
        "path": str(target),
        "file_sha256": file_sha,
        "cursor": dict(cursor),
        "model_param_digest": _param_digest(model),
        "chunk_manifest": chunk_info,
    }


def restore_exact_training_snapshot(
    ckpt_path: Path | str,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_parent_id: str,
    expected_parent_sha256: str | None = None,
    expected_planned_updates: int,
    expected_effective_batch_size: int,
    min_committed_cursor_update: int = 0,
    scheduler: Any | None = None,
    scaler: Any | None = None,
) -> dict[str, Any]:
    """Restore an exact-resume snapshot; reject weights-only, stale cursors, wrong parents & mismatched budgets."""

    p = win_long_path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Exact resume snapshot missing: {ckpt_path}")
    loaded = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(loaded, Mapping) or loaded.get("schema") != V95_EXACT_STATE_SCHEMA:
        raise ValueError("WEIGHTS_ONLY_OR_INVALID_EXACT_RESUME: snapshot lacks V9.5 exact-resume schema.")
    if loaded.get("checkpoint_type") != "exact_resume":
        raise ValueError(f"CHECKPOINT_TYPE_NOT_EXACT_RESUME: got {loaded.get('checkpoint_type')!r}")
    if str(loaded.get("parent_id")) != str(expected_parent_id):
        raise ValueError(f"WRONG_PARENT_ID: saved={loaded.get('parent_id')!r} != expected={expected_parent_id!r}")
    if expected_parent_sha256 is not None and loaded.get("parent_sha256") != expected_parent_sha256:
        raise ValueError(f"WRONG_PARENT_SHA256: saved={loaded.get('parent_sha256')!r} != expected={expected_parent_sha256!r}")
    if int(loaded.get("planned_updates", -1)) != int(expected_planned_updates):
        raise ValueError(
            f"MISMATCHED_UPDATE_BUDGET: saved={loaded.get('planned_updates')} != expected={expected_planned_updates}"
        )
    if int(loaded.get("effective_batch_size", -1)) != int(expected_effective_batch_size):
        raise ValueError(
            f"MISMATCHED_EFFECTIVE_BATCH: saved={loaded.get('effective_batch_size')} != expected={expected_effective_batch_size}"
        )
    cursor = dict(loaded.get("cursor") or {})
    cur_upd = int(cursor.get("update_index", -1))
    if cur_upd < int(min_committed_cursor_update):
        raise ValueError(
            f"STALE_CURSOR_REJECTED: snapshot update_index={cur_upd} < committed={min_committed_cursor_update}"
        )

    model.load_state_dict(loaded["model"], strict=True)
    optimizer.load_state_dict(loaded["optimizer"])
    if scheduler is not None and loaded.get("scheduler") is not None:
        scheduler.load_state_dict(loaded["scheduler"])
    if scaler is not None and loaded.get("scaler") is not None:
        scaler.load_state_dict(loaded["scaler"])
    _restore_rng_state(loaded["rng"])

    pa = loaded.get("partial_accumulation") or {}
    pending_grads = pa.get("pending_grads") or {}
    for name, param in model.named_parameters():
        if name in pending_grads:
            param.grad = pending_grads[name].to(device=param.device, dtype=param.dtype).clone()
        else:
            param.grad = None

    return {
        "restored": True,
        "cursor": cursor,
        "sampler_state": dict(loaded.get("sampler_state") or {}),
        "partial_accumulation": {
            "accum_step": int(pa.get("accum_step", 0)),
            "accum_target": int(pa.get("accum_target", 1)),
            "restored_grad_tensors": len(pending_grads),
        },
        "data_ownership": dict(loaded.get("data_ownership") or {}),
        "model_param_digest": _param_digest(model),
    }


# ---------------------------------------------------------------------------
# Gauntlet v4 / v95 stage classification, coverage & confirmation guard
# ---------------------------------------------------------------------------


def classify_stage_outcome(
    *,
    report: Mapping[str, Any] | None = None,
    infra_error: str | None = None,
    missing_input: str | None = None,
    expected_tester_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Classify outcomes into non-collapsible categories and record expected vs actual coverage."""

    if missing_input:
        return {
            "category": OutcomeCategory.MISSING_INPUT.value,
            "reason": str(missing_input),
            "blocks_training": True,
            "expected_testers": list(expected_tester_ids),
            "actual_testers": [],
            "coverage_fraction": 0.0 if expected_tester_ids else None,
        }
    if infra_error:
        return {
            "category": OutcomeCategory.INFRASTRUCTURE_ERROR.value,
            "reason": str(infra_error),
            "blocks_training": True,
            "expected_testers": list(expected_tester_ids),
            "actual_testers": [],
            "coverage_fraction": 0.0 if expected_tester_ids else None,
        }
    if report is None:
        return {
            "category": OutcomeCategory.INCOMPLETE_EVIDENCE.value,
            "reason": "Evaluation report is absent.",
            "blocks_training": True,
            "expected_testers": list(expected_tester_ids),
            "actual_testers": [],
            "coverage_fraction": 0.0 if expected_tester_ids else None,
        }

    verdicts = list(report.get("verdicts") or ())
    actual_ids = [str(v.get("test_id")) for v in verdicts if v.get("test_id")]
    counts = Counter(str(v.get("status", "")) for v in verdicts)
    exp_set = set(expected_tester_ids)
    missing_testers = sorted(exp_set - set(actual_ids))
    cov_frac = (len(exp_set & set(actual_ids)) / len(exp_set)) if exp_set else None

    if counts.get("ADAPTER_ERROR", 0) > 0 or bool(report.get("has_adapter_error")):
        cat = OutcomeCategory.ADAPTER_ERROR
        blocks = True
    elif counts.get("FAIL", 0) > 0:
        cat = OutcomeCategory.MODEL_FAIL
        blocks = True
    elif missing_testers:
        cat = OutcomeCategory.INCOMPLETE_EVIDENCE
        blocks = True
    elif counts.get("PASS", 0) == 0 and (counts.get("UNSUPPORTED", 0) > 0 or counts.get("NOT_APPLICABLE", 0) > 0):
        cat = OutcomeCategory.UNSUPPORTED
        blocks = False
    else:
        cat = OutcomeCategory.PASS
        blocks = False

    return {
        "category": cat.value,
        "blocks_training": blocks,
        "counts": dict(counts),
        "expected_testers": list(expected_tester_ids),
        "actual_testers": actual_ids,
        "missing_testers": missing_testers,
        "coverage_fraction": round(cov_frac, 4) if cov_frac is not None else None,
    }


def check_cold_confirmation_status(
    *,
    lock_released: bool,
    cold_evidence_path: Path | str | None,
    expected_evidence_sha256: str | None = None,
    pending_confirm_jobs: Sequence[str] = (),
) -> dict[str, Any]:
    """Never treat a released ConfirmLock as completed cold confirmation."""

    if pending_confirm_jobs:
        return {
            "confirmed": False,
            "state": "PENDING_CONFIRMATION",
            "reason": f"{len(pending_confirm_jobs)} confirmation job(s) still pending.",
        }
    if cold_evidence_path is None or not win_long_path(cold_evidence_path).is_file():
        return {
            "confirmed": False,
            "state": "LOCK_RELEASED_WITHOUT_COLD_EVIDENCE" if lock_released else "CONFIRMATION_NOT_EXECUTED",
            "reason": "ConfirmLock status alone is not confirmation evidence; cold-rescored evidence file is missing.",
        }
    actual_sha = _stream_file_sha256(cold_evidence_path)
    if expected_evidence_sha256 and actual_sha.lower() != str(expected_evidence_sha256).lower():
        return {
            "confirmed": False,
            "state": "CONFIRMATION_EVIDENCE_DIGEST_MISMATCH",
            "reason": f"Digest mismatch: actual={actual_sha} != expected={expected_evidence_sha256}",
        }
    return {
        "confirmed": True,
        "state": "COLD_CONFIRMATION_VERIFIED",
        "evidence_sha256": actual_sha,
    }


# ---------------------------------------------------------------------------
# Campaign status, owner view, bundles & clean-extraction reconstruction
# ---------------------------------------------------------------------------


def evaluate_campaign_completion(
    manifest: Mapping[str, Any],
    job_states: Mapping[str, Mapping[str, Any]],
    *,
    confirmation_status: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact training vs evaluation vs scientific completion (never falsely complete!)."""

    state_counts = Counter()
    pending_training: list[str] = []
    pending_eval: list[str] = []
    unresolved_scientific: list[str] = []
    failures: list[dict[str, Any]] = []

    for j in manifest.get("jobs") or ():
        jid = j["job_id"]
        rec = job_states.get(jid) or {}
        st = str(rec.get("state") or LifecycleState.PENDING.value)
        state_counts[st] += 1
        if j.get("requires_training"):
            if st in (LifecycleState.PENDING.value, LifecycleState.ATTEMPTED.value):
                pending_training.append(jid)
            if st == LifecycleState.COMPLETED_UNTESTED.value:
                pending_eval.append(jid)
        if st != LifecycleState.SCIENTIFICALLY_RESOLVED.value:
            unresolved_scientific.append(jid)
        if st in (
            LifecycleState.FAILED_MODEL.value,
            LifecycleState.FAILED_ADAPTER.value,
            LifecycleState.FAILED_INFRA.value,
            LifecycleState.BLOCKED_MISSING_INPUT.value,
            LifecycleState.INCOMPLETE_EVIDENCE.value,
        ):
            failures.append({"job_id": jid, "state": st, "reason": rec.get("reason", "")})

    training_complete = len(pending_training) == 0 and not any(
        f["state"] in (LifecycleState.FAILED_INFRA.value, LifecycleState.BLOCKED_MISSING_INPUT.value) for f in failures
    )
    eval_complete = len(pending_eval) == 0 and len(pending_training) == 0
    confirmed = bool((confirmation_status or {}).get("confirmed", False))
    scientifically_complete = training_complete and eval_complete and not unresolved_scientific and confirmed

    status_label = (
        "SCIENTIFICALLY_COMPLETE"
        if scientifically_complete
        else "TRAINING_COMPLETE_EVAL_INCOMPLETE"
        if (training_complete and pending_eval)
        else "INCOMPLETE"
    )
    return {
        "status": status_label,
        "training_complete": training_complete,
        "evaluation_complete": eval_complete,
        "scientifically_complete": scientifically_complete,
        "cold_confirmation_verified": confirmed,
        "state_counts": dict(state_counts),
        "pending_training_jobs": pending_training,
        "pending_evaluation_jobs": pending_eval,
        "unresolved_scientific_jobs": unresolved_scientific,
        "failures": failures,
    }


def export_v95_bundles(
    out_dir: Path | str,
    *,
    prefix: str,
    manifest: Mapping[str, Any],
    job_states: Mapping[str, Mapping[str, Any]],
    logs: Sequence[str] = (),
    utilization: Mapping[str, Any] | None = None,
    forecast: Mapping[str, Any] | None = None,
    coverage: Mapping[str, Any] | None = None,
    obligations: Sequence[Mapping[str, Any]] = (),
    confirmation_status: Mapping[str, Any] | None = None,
    next_command: str,
    checkpoint_files: Mapping[str, Path | str] = (),  # type: ignore[assignment]
    chunk_bytes: int = V95_DEFAULT_CHUNK_BYTES,
    analysis_max_bytes: int = V95_ANALYSIS_MAX_BYTES,
) -> dict[str, Any]:
    """Export verified RESUME bundle (with chunked oversized states) and lightweight ANALYSIS bundle."""

    out_root = Path(out_dir)
    win_long_path(out_root).mkdir(parents=True, exist_ok=True)
    completion = evaluate_campaign_completion(manifest, job_states, confirmation_status=confirmation_status)
    timestamps = {"exported_at": _utc_now()}

    summary_payload = {
        "schema": V95_ANALYSIS_BUNDLE_SCHEMA,
        "prefix": prefix,
        "source_commit": manifest.get("source_commit"),
        "protocol_sha256": manifest.get("protocol_sha256"),
        "timestamps": timestamps,
        "completion": completion,
        "utilization": dict(utilization or {}),
        "forecast": dict(forecast or {}),
        "coverage": dict(coverage or {}),
        "obligations": list(obligations),
        "confirmation_status": dict(confirmation_status or {}),
        "next_command": str(next_command),
        "private_artifacts_excluded": True,
        "per_job_progress": {
            jid: {
                "state": rec.get("state", LifecycleState.PENDING.value),
                "updates_completed": int(rec.get("updates_completed", 0)),
                "updates_remaining": int(rec.get("updates_remaining", 0)),
                "reason": rec.get("reason", ""),
                "partial_scores": rec.get("partial_scores"),
            }
            for jid, rec in sorted(job_states.items())
        },
        "failure_reasons": completion["failures"],
    }

    with tempfile.TemporaryDirectory(prefix="v95_bundle_") as td:
        stage = Path(td)
        write_json_safe(stage / "manifest.json", manifest, indent=2, atomic=True)
        write_json_safe(stage / "job_states.json", job_states, indent=2, atomic=True)
        write_json_safe(stage / "summary.json", summary_payload, indent=2, atomic=True)
        (stage / "logs.txt").write_text("\n".join(str(line) for line in logs) + "\n", encoding="utf-8")

        analysis_members: dict[str, Path] = {
            "manifest.json": stage / "manifest.json",
            "summary.json": stage / "summary.json",
            "logs.txt": stage / "logs.txt",
        }
        analysis_inv = {n: {"size": p.stat().st_size, "sha256": _stream_file_sha256(p)} for n, p in sorted(analysis_members.items())}
        write_json_safe(stage / "ANALYSIS_INVENTORY.json", analysis_inv, indent=2, atomic=True)
        analysis_members["ANALYSIS_INVENTORY.json"] = stage / "ANALYSIS_INVENTORY.json"

        analysis_zip = out_root / f"{prefix}_ANALYSIS.zip"
        with zipfile.ZipFile(win_long_path(analysis_zip), "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arcname, fp in sorted(analysis_members.items()):
                zf.write(win_long_path(fp), arcname=arcname)
        if win_long_path(analysis_zip).stat().st_size > int(analysis_max_bytes):
            raise ValueError(f"ANALYSIS bundle exceeds max size {analysis_max_bytes} B.")
        analysis_sha = _stream_file_sha256(analysis_zip)
        win_long_path(Path(f"{analysis_zip}.sha256")).write_text(f"{analysis_sha}  {analysis_zip.name}\n", encoding="utf-8")

        # Full RESUME bundle (streams/chunks oversized checkpoint files below 512 MiB member ceiling)
        resume_members: dict[str, Path] = {
            "manifest.json": stage / "manifest.json",
            "job_states.json": stage / "job_states.json",
            "summary.json": stage / "summary.json",
            "logs.txt": stage / "logs.txt",
        }
        chunk_manifests: list[str] = []
        chunk_dir = stage / "chunks"
        for rel_name, src_fp in sorted((checkpoint_files or {}).items()):
            sp = win_long_path(src_fp)
            if not sp.is_file():
                raise FileNotFoundError(f"Resume checkpoint file missing: {src_fp}")
            if sp.stat().st_size > int(chunk_bytes):
                info = write_chunked_member_manifest(sp, chunk_dir, member_name=rel_name, chunk_bytes=int(chunk_bytes))
                mp = Path(info["manifest_path"])
                manifest_rel = PurePosixPath(*mp.relative_to(chunk_dir).parts).as_posix()
                resume_members[manifest_rel] = mp
                chunk_manifests.append(manifest_rel)
                for ch in info["manifest"]["chunks"]:
                    resume_members[ch["filename"]] = chunk_dir / ch["filename"]
            else:
                resume_members[PurePosixPath(str(rel_name)).as_posix()] = sp

        resume_inv = {
            n: {"size": win_long_path(p).stat().st_size, "sha256": _stream_file_sha256(p)}
            for n, p in sorted(resume_members.items())
        }
        resume_meta = {
            "schema": V95_RESUME_BUNDLE_SCHEMA,
            "prefix": prefix,
            "timestamps": timestamps,
            "chunk_manifests": sorted(chunk_manifests),
            "inventory": resume_inv,
            "next_command": str(next_command),
        }
        write_json_safe(stage / "RESUME_INVENTORY.json", resume_meta, indent=2, atomic=True)
        resume_members["RESUME_INVENTORY.json"] = stage / "RESUME_INVENTORY.json"

        resume_zip = out_root / f"{prefix}_RESUME.zip"
        with zipfile.ZipFile(win_long_path(resume_zip), "w", compression=zipfile.ZIP_STORED) as zf:
            for arcname, fp in sorted(resume_members.items()):
                if win_long_path(fp).stat().st_size > _SAFE_ARCHIVE_MEMBER_MAX_BYTES:
                    raise ValueError(f"Resume archive member exceeds 512 MiB safety ceiling: {arcname!r}")
                zf.write(win_long_path(fp), arcname=arcname)
        resume_sha = _stream_file_sha256(resume_zip)
        win_long_path(Path(f"{resume_zip}.sha256")).write_text(f"{resume_sha}  {resume_zip.name}\n", encoding="utf-8")

    return {
        "resume_zip": str(resume_zip),
        "resume_sha256": resume_sha,
        "analysis_zip": str(analysis_zip),
        "analysis_sha256": analysis_sha,
        "analysis_bytes": win_long_path(analysis_zip).stat().st_size,
        "resume_bytes": win_long_path(resume_zip).stat().st_size,
        "chunk_manifests": sorted(chunk_manifests),
        "completion": completion,
    }


def reconstruct_campaign_from_exports(
    resume_zip: Path | str,
    *,
    analysis_zip: Path | str | None = None,
    extract_dir: Path | str | None = None,
    expected_resume_sha256: str | None = None,
    expected_analysis_sha256: str | None = None,
) -> dict[str, Any]:
    """Reconstruct and authenticate the full campaign purely from exported ZIP archives."""

    rp = win_long_path(resume_zip)
    if not rp.is_file():
        raise FileNotFoundError(f"Resume bundle missing: {resume_zip}")
    actual_r_sha = _stream_file_sha256(rp)
    if expected_resume_sha256 and actual_r_sha.lower() != str(expected_resume_sha256).lower():
        raise ValueError(f"RESUME_ZIP_SHA_MISMATCH: actual={actual_r_sha} != expected={expected_resume_sha256}")

    own_tmp = extract_dir is None
    tmp_ctx = tempfile.TemporaryDirectory(prefix="v95_reconstruct_") if own_tmp else None
    try:
        dest = Path(tmp_ctx.name) if tmp_ctx is not None else Path(extract_dir)  # type: ignore[arg-type]
        extracted = safe_extract_planthir_archive(rp, dest / "resume")
        inv_path = dest / "resume" / "RESUME_INVENTORY.json"
        if not win_long_path(inv_path).is_file():
            raise ValueError("MISSING_RESUME_INVENTORY: RESUME_INVENTORY.json absent.")
        inv_doc = json.loads(win_long_path(inv_path).read_text(encoding="utf-8"))
        if inv_doc.get("schema") != V95_RESUME_BUNDLE_SCHEMA:
            raise ValueError(f"INVALID_RESUME_SCHEMA: {inv_doc.get('schema')!r}")

        inv = inv_doc.get("inventory") or {}
        for rel, meta in inv.items():
            fp = dest / "resume" / rel
            if not win_long_path(fp).is_file():
                raise ValueError(f"MISSING_INVENTORY_MEMBER: {rel}")
            if win_long_path(fp).stat().st_size != int(meta["size"]):
                raise ValueError(f"SIZE_MISMATCH: {rel}")
            if _stream_file_sha256(fp) != str(meta["sha256"]):
                raise ValueError(f"CORRUPT_MEMBER_SHA256: {rel}")

        reassembled: list[dict[str, Any]] = []
        for cm_rel in inv_doc.get("chunk_manifests") or ():
            cm_path = dest / "resume" / cm_rel
            cm_doc = json.loads(win_long_path(cm_path).read_text(encoding="utf-8"))
            out_file = dest / "reassembled" / cm_doc["member_name"]
            res = reassemble_chunked_member(cm_path, out_file, chunks_root=dest / "resume")
            reassembled.append(res)

        summary = json.loads(win_long_path(dest / "resume" / "summary.json").read_text(encoding="utf-8"))
        manifest = json.loads(win_long_path(dest / "resume" / "manifest.json").read_text(encoding="utf-8"))
        job_states = json.loads(win_long_path(dest / "resume" / "job_states.json").read_text(encoding="utf-8"))

        analysis_verified = None
        if analysis_zip is not None:
            ap = win_long_path(analysis_zip)
            act_a_sha = _stream_file_sha256(ap)
            if expected_analysis_sha256 and act_a_sha.lower() != str(expected_analysis_sha256).lower():
                raise ValueError(f"ANALYSIS_ZIP_SHA_MISMATCH: actual={act_a_sha} != expected={expected_analysis_sha256}")
            safe_extract_planthir_archive(ap, dest / "analysis")
            a_inv = json.loads(win_long_path(dest / "analysis" / "ANALYSIS_INVENTORY.json").read_text(encoding="utf-8"))
            for rel, meta in a_inv.items():
                fp = dest / "analysis" / rel
                if not win_long_path(fp).is_file():
                    raise ValueError(f"MISSING_ANALYSIS_MEMBER: {rel}")
                if _stream_file_sha256(fp) != str(meta["sha256"]):
                    raise ValueError(f"CORRUPT_ANALYSIS_MEMBER_SHA256: {rel}")
            a_sum = json.loads(win_long_path(dest / "analysis" / "summary.json").read_text(encoding="utf-8"))
            if a_sum.get("completion") != summary.get("completion"):
                raise ValueError("ANALYSIS_VS_RESUME_COMPLETION_MISMATCH")
            analysis_verified = True

        return {
            "verified": True,
            "extracted_member_count": len(extracted),
            "reassembled_members": reassembled,
            "analysis_verified": analysis_verified,
            "resume_sha256": actual_r_sha,
            "source_commit": manifest.get("source_commit"),
            "protocol_sha256": manifest.get("protocol_sha256"),
            "completion": summary.get("completion"),
            "next_command": summary.get("next_command"),
            "job_count": len(manifest.get("jobs") or ()),
            "recorded_states_count": len(job_states),
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def load_resume_state(
    resume_source: Path | str,
    extract_dir: Path | str,
    *,
    expected_resume_sha256: str | None = None,
    expected_curriculum_version: str | None = None,
    expected_protocol_sha256: str | None = None,
) -> dict[str, Any]:
    """Extract/load a `.zip` archive OR auto-unzipped Kaggle dataset directory (`jobs/*/DONE.json`), enforcing version checks."""

    src = Path(resume_source)
    lp_src = win_long_path(src)
    dest = Path(extract_dir)

    if lp_src.is_dir():
        manifest_p = lp_src / "manifest.json"
        if not manifest_p.is_file() and (lp_src / "resume" / "manifest.json").is_file():
            resume_dir = src / "resume"
        else:
            resume_dir = src
        lp_rdir = win_long_path(resume_dir)
        manifest = (
            json.loads(win_long_path(resume_dir / "manifest.json").read_text(encoding="utf-8"))
            if win_long_path(resume_dir / "manifest.json").is_file()
            else {}
        )
        job_states: dict[str, dict[str, Any]] = {}
        if win_long_path(resume_dir / "job_states.json").is_file():
            job_states = json.loads(
                win_long_path(resume_dir / "job_states.json").read_text(encoding="utf-8")
            )
        # Also ingest Kaggle auto-unzipped `jobs/*/DONE.json` markers
        jobs_root = lp_rdir / "jobs"
        if jobs_root.is_dir():
            for done_f in sorted(jobs_root.glob("*/DONE.json")):
                jid = done_f.parent.name
                try:
                    done_doc = json.loads(done_f.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    done_doc = {}
                if expected_curriculum_version is not None:
                    d_cv = done_doc.get("curriculum_version") or manifest.get("curriculum_version")
                    if d_cv is None or str(d_cv) != str(expected_curriculum_version):
                        raise ValueError(
                            f"RESUME_VERSION_MISMATCH: job {jid!r} curriculum_version={d_cv!r} != {expected_curriculum_version!r}"
                        )
                if expected_protocol_sha256 is not None:
                    d_ps = done_doc.get("protocol_sha256") or manifest.get("protocol_sha256")
                    if d_ps is None or str(d_ps) != str(expected_protocol_sha256):
                        raise ValueError(
                            f"RESUME_VERSION_MISMATCH: job {jid!r} protocol_sha256={d_ps!r} != {expected_protocol_sha256!r}"
                        )
                job_states.setdefault(
                    jid,
                    {
                        **dict(done_doc),
                        "state": str(done_doc.get("state") or LifecycleState.EVALUATED.value),
                    },
                )
        summary = (
            json.loads(win_long_path(resume_dir / "summary.json").read_text(encoding="utf-8"))
            if win_long_path(resume_dir / "summary.json").is_file()
            else {}
        )
        checkpoint_paths = {
            str(p.relative_to(lp_rdir)).replace("\\", "/"): p
            for p in sorted(lp_rdir.rglob("*"))
            if p.is_file() and p.suffix.lower() in (".pt", ".bin", ".xirs", ".x12s", ".xmsk")
        }
        if expected_curriculum_version is not None:
            m_cv = manifest.get("curriculum_version")
            if m_cv is None or str(m_cv) != str(expected_curriculum_version):
                raise ValueError(
                    f"RESUME_VERSION_MISMATCH: manifest curriculum_version={m_cv!r} != {expected_curriculum_version!r}"
                )
        if expected_protocol_sha256 is not None:
            m_ps = manifest.get("protocol_sha256")
            if m_ps is None or str(m_ps) != str(expected_protocol_sha256):
                raise ValueError(
                    f"RESUME_VERSION_MISMATCH: manifest protocol_sha256={m_ps!r} != {expected_protocol_sha256!r}"
                )
        return {
            "verified": True,
            "source_kind": "unzipped_dir",
            "resume_sha256": None,
            "resume_dir": str(resume_dir),
            "manifest": manifest,
            "job_states": job_states,
            "summary": summary,
            "checkpoint_paths": checkpoint_paths,
            "reassembled_paths": {},
            "next_command": None,
        }

    info = reconstruct_campaign_from_exports(
        src,
        extract_dir=dest,
        expected_resume_sha256=expected_resume_sha256,
    )
    resume_dir = dest / "resume"
    manifest = json.loads(win_long_path(resume_dir / "manifest.json").read_text(encoding="utf-8"))
    if expected_curriculum_version is not None:
        m_cv = manifest.get("curriculum_version")
        if m_cv is None or str(m_cv) != str(expected_curriculum_version):
            raise ValueError(
                f"RESUME_VERSION_MISMATCH: manifest curriculum_version={m_cv!r} != {expected_curriculum_version!r}"
            )
    if expected_protocol_sha256 is not None:
        m_ps = manifest.get("protocol_sha256")
        if m_ps is None or str(m_ps) != str(expected_protocol_sha256):
            raise ValueError(
                f"RESUME_VERSION_MISMATCH: manifest protocol_sha256={m_ps!r} != {expected_protocol_sha256!r}"
            )
    job_states = json.loads(win_long_path(resume_dir / "job_states.json").read_text(encoding="utf-8"))
    summary = json.loads(win_long_path(resume_dir / "summary.json").read_text(encoding="utf-8"))

    checkpoint_paths = {}
    inv_doc = json.loads(win_long_path(resume_dir / "RESUME_INVENTORY.json").read_text(encoding="utf-8"))
    reserved = {"manifest.json", "job_states.json", "summary.json", "logs.txt", "RESUME_INVENTORY.json"}
    chunk_meta_set = set(inv_doc.get("chunk_manifests") or ())
    for rel in sorted((inv_doc.get("inventory") or {}).keys()):
        if rel in reserved or rel in chunk_meta_set or ".part" in PurePosixPath(rel).name:
            continue
        fp = resume_dir / rel
        if win_long_path(fp).is_file():
            checkpoint_paths[rel] = fp

    reassembled_paths: dict[str, Path] = {
        str(rec["member_name"]): Path(str(rec["dest_path"]))
        for rec in (info.get("reassembled_members") or ())
    }
    return {
        "verified": True,
        "source_kind": "zip",
        "resume_sha256": info["resume_sha256"],
        "resume_dir": str(resume_dir),
        "manifest": manifest,
        "job_states": job_states,
        "summary": summary,
        "checkpoint_paths": checkpoint_paths,
        "reassembled_paths": reassembled_paths,
        "next_command": info.get("next_command"),
    }


def discover_resume_archive(
    search_roots: Sequence[Path | str],
    *,
    prefix: str,
    filename_suffix: str = "_RESUME.zip",
    allow_unzipped_dir: bool = True,
) -> Path | None:
    """Deterministically discover the latest matching resume archive OR auto-unzipped Kaggle dataset directory."""

    target_name = f"{prefix}{filename_suffix}"
    matches: list[Path] = []
    for root in search_roots:
        rp = win_long_path(root)
        if not rp.is_dir():
            continue
        direct = rp / target_name
        if direct.is_file():
            matches.append(direct)
        for found in sorted(rp.rglob(target_name)):
            if found.is_file() and found not in matches:
                matches.append(found)
    if matches:
        matches.sort(key=lambda p: (p.stat().st_mtime, str(p)))
        return matches[-1]

    if not allow_unzipped_dir:
        return None

    # Fallback: Kaggle auto-unzips uploaded *_RESUME.zip datasets into directories with jobs/*/DONE.json
    dir_matches: list[Path] = []
    for root in search_roots:
        rp = win_long_path(root)
        if not rp.is_dir():
            continue
        candidates = [rp, *[p for p in sorted(rp.rglob("*")) if p.is_dir()]]
        for cand in candidates:
            has_done = any((cand / "jobs").glob("*/DONE.json")) if (cand / "jobs").is_dir() else False
            has_inv = (cand / "RESUME_INVENTORY.json").is_file() or (cand / "manifest.json").is_file()
            if has_done or (has_inv and (cand / "job_states.json").is_file()):
                if cand not in dir_matches:
                    dir_matches.append(cand)
    if not dir_matches:
        return None
    dir_matches.sort(key=lambda p: (p.stat().st_mtime, str(p)))
    return dir_matches[-1]


def run_dual_gpu_campaign(
    manifest: Mapping[str, Any],
    *,
    run_job_fn: Callable[[Mapping[str, Any], str], Mapping[str, Any] | None],
    durations_by_job: Mapping[str, float] | None = None,
    num_workers: int = 2,
    strategy: str = "lpt",
    pilot_only: bool = False,
    pilot_limit: int = 2,
    export_only: bool = False,
    session_minutes: float = 480.0,
    export_reserve_minutes: float = V95_DEFAULT_EXPORT_RESERVE_MINUTES,
    max_session_minutes: float = V95_DEFAULT_MAX_SESSION_MINUTES,
    completed_job_ids: Sequence[str] = (),
    device_ids: Sequence[str] | None = None,
    partial_export_dir: Path | str | None = None,
    mirror_working_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Reusable dual-GPU LPT campaign executor with crash-safe finally partial persistence & mirroring."""

    budget_check = validate_preflight_inputs(
        required_inputs=[],
        effective_session_minutes=float(session_minutes),
        export_reserve_minutes=float(export_reserve_minutes),
        min_usable_minutes=15.0,
        max_session_minutes=float(max_session_minutes),
        min_export_reserve_minutes=V95_DEFAULT_EXPORT_RESERVE_MINUTES,
    )
    if not budget_check["passed"]:
        raise ValueError(f"INVALID_SESSION_BUDGET: {budget_check['errors']}")

    done = set(completed_job_ids)
    jobs = list(manifest.get("jobs") or ())
    by_id = {str(j["job_id"]): j for j in jobs}
    job_states: dict[str, dict[str, Any]] = {
        jid: {
            "state": LifecycleState.EVALUATED.value,
            "updates_completed": int(by_id[jid].get("updates", 0)),
            "updates_remaining": 0,
        }
        for jid in done
        if jid in by_id
    }

    if export_only:
        return {
            "mode": "export_only",
            "executed_job_ids": [],
            "deferred_job_ids": [],
            "failures": [],
            "schedule": None,
            "job_states": job_states,
        }

    runnable = [
        j
        for j in jobs
        if str(j["job_id"]) not in done
        and all(dep in done for dep in (j.get("depends_on") or ()))
    ]
    if pilot_only:
        runnable = runnable[: max(0, int(pilot_limit))]

    n_w = max(1, int(num_workers))
    devs = list(device_ids) if device_ids is not None else [f"cuda:{i}" for i in range(n_w)]
    while len(devs) < n_w:
        devs.append(devs[-1])

    schedule = schedule_dual_t4_waves(
        runnable,
        durations_by_job=durations_by_job,
        num_workers=n_w,
        strategy=strategy,
        deadline_seconds=float(session_minutes) * 60.0,
        export_reserve_seconds=float(export_reserve_minutes) * 60.0,
    )

    executed: list[str] = []
    failures: list[dict[str, Any]] = []

    def _run_lane(lane_idx: int, q_ids: Sequence[str]) -> tuple[list[str], dict[str, dict[str, Any]], list[dict[str, Any]]]:
        dev = devs[lane_idx]
        lane_exec: list[str] = []
        lane_states: dict[str, dict[str, Any]] = {}
        lane_fails: list[dict[str, Any]] = []
        for jid in q_ids:
            job = by_id[jid]
            try:
                res = dict(run_job_fn(job, dev) or {})
                st = str(res.get("state") or LifecycleState.COMPLETED_UNTESTED.value)
                upd_done = int(res.get("updates_completed", job.get("updates", 0)))
                upd_total = int(job.get("updates", 0))
                lane_states[jid] = {
                    **res,
                    "state": st,
                    "device": dev,
                    "updates_completed": upd_done,
                    "updates_remaining": int(res.get("updates_remaining", max(0, upd_total - upd_done))),
                }
                if st in (
                    LifecycleState.FAILED_MODEL.value,
                    LifecycleState.FAILED_ADAPTER.value,
                    LifecycleState.FAILED_INFRA.value,
                ):
                    lane_fails.append({"job_id": jid, "state": st, "device": dev, "reason": str(res.get("reason", ""))})
            except Exception as exc:  # noqa: BLE001 - isolate per-job worker failures so sibling lane survives
                err_name = type(exc).__name__
                fail_state = (
                    LifecycleState.FAILED_ADAPTER.value
                    if "Adapter" in err_name
                    else LifecycleState.FAILED_INFRA.value
                )
                msg = f"{err_name}: {exc}"
                lane_states[jid] = {
                    "state": fail_state,
                    "device": dev,
                    "updates_completed": 0,
                    "updates_remaining": int(job.get("updates", 0)),
                    "reason": msg,
                }
                lane_fails.append({"job_id": jid, "state": fail_state, "device": dev, "reason": msg})
            lane_exec.append(jid)
        return lane_exec, lane_states, lane_fails

    partial_saved_path: str | None = None
    try:
        with ThreadPoolExecutor(max_workers=n_w) as pool:
            futs = [pool.submit(_run_lane, i, q) for i, q in enumerate(schedule["worker_queues"]) if q]
            for fut in as_completed(futs):
                lx, ls, lf = fut.result()
                executed.extend(lx)
                job_states.update(ls)
                failures.extend(lf)
    finally:
        if partial_export_dir is not None:
            pe_dir = Path(partial_export_dir)
            win_long_path(pe_dir).mkdir(parents=True, exist_ok=True)
            partial_p = pe_dir / "PARTIAL_JOB_STATES.json"
            win_long_path(partial_p).write_text(
                json.dumps(
                    {
                        "executed_job_ids": sorted(executed),
                        "failures": failures,
                        "job_states": job_states,
                        "strategy": strategy,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            partial_saved_path = str(partial_p)
            if mirror_working_dir is not None:
                from .archives import mirror_to_working_dir

                mirror_to_working_dir([partial_p], mirror_working_dir)

    return {
        "mode": "pilot_only" if pilot_only else "full",
        "strategy": strategy,
        "executed_job_ids": sorted(executed),
        "deferred_job_ids": list(schedule["deferred_for_reserve"]),
        "failures": failures,
        "schedule": schedule,
        "job_states": job_states,
        "partial_state_path": partial_saved_path,
    }


def format_owner_status(summary: Mapping[str, Any]) -> str:
    """Render a concise owner-facing status report from a V9.5 bundle summary."""

    comp = summary.get("completion") or {}
    sc = comp.get("state_counts") or {}
    fc = summary.get("forecast") or {}
    cov = summary.get("coverage") or {}
    conf = summary.get("confirmation_status") or {}
    lines = [
        f"ELENDIL V9.5 Status: {comp.get('status', 'UNKNOWN')}",
        f"- Source: {summary.get('source_commit')} | Protocol: {str(summary.get('protocol_sha256'))[:12]}",
        f"- Training complete: {comp.get('training_complete')} | Eval complete: {comp.get('evaluation_complete')} | Scientifically complete: {comp.get('scientifically_complete')}",
        f"- States: {dict(sorted(sc.items()))}",
        f"- Pending training: {len(comp.get('pending_training_jobs') or ())} | Pending eval: {len(comp.get('pending_evaluation_jobs') or ())} | Failures: {len(comp.get('failures') or ())}",
        f"- Forecast: {fc.get('remaining_gpu_hours', '?')} GPU-h | ~{fc.get('estimated_wall_minutes', '?')} wall min | {fc.get('honesty_tag', 'UNMEASURED')}",
        f"- Gauntlet coverage: expected={len(cov.get('expected_testers') or ())} actual={len(cov.get('actual_testers') or ())} category={cov.get('category', 'UNMEASURED')}",
        f"- Cold confirmation: {conf.get('state', 'UNKNOWN')} (confirmed={conf.get('confirmed', False)})",
        f"- Next command: {summary.get('next_command', '')}",
    ]
    return "\n".join(lines)


__all__ = [
    "ENTITY_PREFIXES",
    "V95_ANALYSIS_BUNDLE_SCHEMA",
    "V95_ANALYSIS_MAX_BYTES",
    "V95_DEFAULT_CHUNK_BYTES",
    "V95_DEFAULT_EXPORT_RESERVE_MINUTES",
    "V95_DEFAULT_MAX_SESSION_MINUTES",
    "V95_EXACT_STATE_SCHEMA",
    "V95_LAUNCHER_SCHEMA",
    "V95_MANIFEST_SCHEMA",
    "V95_RESUME_BUNDLE_SCHEMA",
    "V95_SELECTION_RECEIPT_SCHEMA",
    "V95_WARM_PARENT_SCHEMA",
    "EntityIdSet",
    "LifecycleState",
    "OutcomeCategory",
    "PilotProfile",
    "SelectionReceipt",
    "WarmParentIdentity",
    "build_stable_launcher_manifest",
    "build_v95_campaign_manifest",
    "check_cold_confirmation_status",
    "classify_stage_outcome",
    "compute_immutable_id",
    "deduplicate_exact_jobs",
    "discover_resume_archive",
    "evaluate_campaign_completion",
    "exact_dedup_key",
    "export_v95_bundles",
    "forecast_volume_resources",
    "format_owner_status",
    "load_resume_state",
    "plan_dry_run_map",
    "publish_or_load_warm_parent",
    "reconstruct_campaign_from_exports",
    "restore_exact_training_snapshot",
    "run_dual_gpu_campaign",
    "save_exact_training_snapshot",
    "schedule_dual_t4_waves",
    "validate_dependency_graph",
    "validate_preflight_inputs",
    "verify_dispatch_multiset",
    "verify_launcher_compatibility",
    "verify_selection_receipt",
]
