"""Level-9 multi-language native runtime custody, post-V10/Y11 integrity audits, and IVIL hybrid planner."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .archives import win_long_path

NATIVE_RUNTIME_SPEC_SCHEMA = "anra-planthir-native-runtime-spec-v1"
NATIVE_BINARY_CUSTODY_SCHEMA = "anra-planthir-native-binary-custody-v1"
NATIVE_PROFILE_RECEIPT_SCHEMA = "anra-planthir-native-profile-receipt-v1"
HARDWARE_PRECISION_AUDIT_SCHEMA = "anra-planthir-hardware-precision-audit-v1"
RESUME_BIT_EXACTNESS_SCHEMA = "anra-planthir-resume-bit-exactness-v1"
OPTIMIZER_BINDING_AUDIT_SCHEMA = "anra-planthir-optimizer-binding-audit-v1"
DUAL_GPU_SAFETY_AUDIT_SCHEMA = "anra-planthir-dual-gpu-safety-v1"
PROXY_PARAM_AUDIT_SCHEMA = "anra-planthir-proxy-param-audit-v1"
ABLATION_RESTORATION_AUDIT_SCHEMA = "anra-planthir-ablation-restoration-audit-v1"
SERIAL_BATCH_PARITY_SCHEMA = "anra-planthir-serial-batch-parity-v1"
RETRY_EXPOSURE_AUDIT_SCHEMA = "anra-planthir-retry-exposure-audit-v1"
HYBRID_PLAN_SCHEMA = "anra-planthir-ivil-hybrid-plan-v1"

SUPPORTED_NATIVE_LANGUAGES = ("python", "cpp20", "rust", "c17", "cuda_nvrtc")
TRACKED_NATIVE_BINARY_EXTENSIONS = (
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".pyd",
    ".a",
    ".lib",
    ".xirs",
    ".x12s",
    ".xmsk",
)
MECHANISTIC_PROOF_PROBES = ("IVIL-ARCH02", "IVIL-ARCH09", "IVIL-ALG04", "IVIL-ALG05")


@dataclass(frozen=True)
class NativeRuntimeSpec:
    """Declarative specification for a Python, C++20, or Rust runtime backend."""

    subject_id: str
    runtime_language: str
    backend_kind: str
    actual_param_count: int
    checkpoint_format: str = ".pt"
    binary_path: str | None = None
    source_commit: str | None = None
    compiler_version: str | None = None
    simd_flags: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.subject_id, str) or not self.subject_id.strip():
            raise ValueError("subject_id must be a non-empty string")
        if self.runtime_language not in SUPPORTED_NATIVE_LANGUAGES:
            raise ValueError(
                f"unsupported runtime_language {self.runtime_language!r}; "
                f"expected one of {SUPPORTED_NATIVE_LANGUAGES}"
            )
        if not isinstance(self.backend_kind, str) or not self.backend_kind.strip():
            raise ValueError("backend_kind must be a non-empty string")
        if isinstance(self.actual_param_count, bool) or int(self.actual_param_count) < 1:
            raise ValueError("actual_param_count must be an integer >= 1")
        object.__setattr__(self, "actual_param_count", int(self.actual_param_count))
        object.__setattr__(self, "simd_flags", tuple(str(f) for f in self.simd_flags))
        object.__setattr__(self, "extra", dict(self.extra))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": NATIVE_RUNTIME_SPEC_SCHEMA,
            "subject_id": self.subject_id,
            "runtime_language": self.runtime_language,
            "backend_kind": self.backend_kind,
            "actual_param_count": self.actual_param_count,
            "checkpoint_format": self.checkpoint_format,
            "binary_path": self.binary_path,
            "source_commit": self.source_commit,
            "compiler_version": self.compiler_version,
            "simd_flags": list(self.simd_flags),
            "extra": dict(self.extra),
        }


def audit_true_parameter_count(
    declared_actual_params: int,
    *,
    reported_param_count: int | None = None,
    proxy_module: torch.nn.Module | None = None,
    tolerance_ratio: float = 1.01,
) -> dict[str, Any]:
    """Verify reported/proxy parameter counts match the true native parameter count."""

    if isinstance(declared_actual_params, bool) or int(declared_actual_params) < 1:
        raise ValueError("declared_actual_params must be an integer >= 1")
    declared = int(declared_actual_params)
    tol = float(tolerance_ratio)
    if not math.isfinite(tol) or tol < 1.0:
        raise ValueError("tolerance_ratio must be a finite float >= 1.0")

    proxy_param_count: int | None = None
    if proxy_module is not None:
        proxy_param_count = int(sum(int(p.numel()) for p in proxy_module.parameters()))

    defects: list[dict[str, Any]] = []
    max_ratio = 1.0

    def _check_one(label: str, val: int | None) -> None:
        nonlocal max_ratio
        if val is None:
            return
        ival = int(val)
        if ival <= 0:
            max_ratio = float("inf")
            defects.append(
                {
                    "code": "PROXY_PARAMETER_HIDING_DETECTED",
                    "source": label,
                    "declared_actual_params": declared,
                    "observed_params": ival,
                    "ratio": None,
                    "detail": f"{label}={ival} is non-positive compared to declared={declared}",
                }
            )
            return
        ratio = float(max(ival, declared)) / float(min(ival, declared))
        max_ratio = max(max_ratio, ratio)
        if ratio > tol:
            defects.append(
                {
                    "code": "PROXY_PARAMETER_HIDING_DETECTED",
                    "source": label,
                    "declared_actual_params": declared,
                    "observed_params": ival,
                    "ratio": round(ratio, 6),
                    "detail": (
                        f"{label}={ival} deviates from declared_actual_params={declared} "
                        f"by ratio {ratio:.4f} > tolerance {tol:.4f}"
                    ),
                }
            )

    _check_one("reported_param_count", reported_param_count)
    _check_one("proxy_module", proxy_param_count)

    passed = len(defects) == 0
    return {
        "schema": PROXY_PARAM_AUDIT_SCHEMA,
        "passed": passed,
        "status": "PARAM_COUNT_VERIFIED" if passed else "PROXY_PARAMETER_HIDING_DETECTED",
        "declared_actual_params": declared,
        "effective_param_count": declared,
        "reported_param_count": int(reported_param_count) if reported_param_count is not None else None,
        "proxy_param_count": proxy_param_count,
        "tolerance_ratio": tol,
        "max_ratio": round(max_ratio, 6) if math.isfinite(max_ratio) else None,
        "defects": defects,
    }


def verify_native_binary_custody(
    spec: NativeRuntimeSpec,
    *,
    expected_sha256: str | None = None,
    require_binary_for_compiled: bool = True,
) -> dict[str, Any]:
    """Verify compiled native runtime binary existence and streaming SHA-256 custody."""

    defects: list[dict[str, Any]] = []
    exists = False
    size_bytes: int | None = None
    actual_sha: str | None = None
    norm_expected = expected_sha256.strip().lower() if isinstance(expected_sha256, str) and expected_sha256.strip() else None

    if spec.binary_path is None:
        if spec.runtime_language in ("cpp20", "rust", "c17", "cuda_nvrtc") and require_binary_for_compiled:
            defects.append(
                {
                    "code": "NATIVE_BINARY_PATH_MISSING",
                    "detail": (
                        f"runtime_language={spec.runtime_language!r} requires binary_path "
                        "for custody verification"
                    ),
                }
            )
    else:
        bp = win_long_path(Path(spec.binary_path))
        if not bp.exists() or not bp.is_file():
            defects.append(
                {
                    "code": "NATIVE_BINARY_MISSING",
                    "detail": f"native binary not found or not a regular file: {spec.binary_path}",
                }
            )
        else:
            exists = True
            h = hashlib.sha256()
            total = 0
            with bp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
                    total += len(chunk)
            size_bytes = total
            actual_sha = h.hexdigest()
            if norm_expected is not None and actual_sha.lower() != norm_expected:
                defects.append(
                    {
                        "code": "NATIVE_BINARY_SHA256_MISMATCH",
                        "expected_sha256": norm_expected,
                        "actual_sha256": actual_sha,
                        "detail": (
                            f"binary SHA-256 mismatch: expected {norm_expected}, got {actual_sha}"
                        ),
                    }
                )

    passed = len(defects) == 0
    return {
        "schema": NATIVE_BINARY_CUSTODY_SCHEMA,
        "passed": passed,
        "status": "CUSTODY_VERIFIED" if passed else defects[0]["code"],
        "subject_id": spec.subject_id,
        "runtime_language": spec.runtime_language,
        "binary_path": spec.binary_path,
        "exists": exists,
        "size_bytes": size_bytes,
        "sha256": actual_sha,
        "expected_sha256": norm_expected,
        "defects": defects,
    }


def audit_no_tracked_native_binaries(paths: Sequence[str | Path]) -> dict[str, Any]:
    """Fail if any candidate tracked file uses a compiled native binary or raw checkpoint extension."""

    violations: list[dict[str, str]] = []
    ext_set = set(TRACKED_NATIVE_BINARY_EXTENSIONS)
    for raw in paths:
        p_str = str(raw)
        suffix = Path(p_str).suffix.lower()
        if suffix in ext_set:
            violations.append(
                {
                    "path": p_str,
                    "extension": suffix,
                    "code": "TRACKED_NATIVE_BINARY_FORBIDDEN",
                }
            )
    passed = len(violations) == 0
    return {
        "schema": "anra-planthir-git-binary-hygiene-v1",
        "passed": passed,
        "status": "CLEAN" if passed else "TRACKED_NATIVE_BINARY_FORBIDDEN",
        "checked_count": len(paths),
        "violation_count": len(violations),
        "violations": violations,
    }


def compute_module_weight_digest(module: torch.nn.Module) -> str:
    """Compute a deterministic SHA-256 digest of a module's state_dict (bfloat16-safe)."""

    h = hashlib.sha256()
    state = module.state_dict()
    for key in sorted(state.keys()):
        tensor = state[key]
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        t = tensor.detach().cpu().contiguous()
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(t.dtype).encode("utf-8"))
        h.update(b"\x00")
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().tobytes()
        else:
            raw = t.numpy().tobytes()
        h.update(raw)
        h.update(b"\x01")
    return h.hexdigest()


def verify_ablation_weight_restoration(
    before: str | torch.nn.Module,
    after: str | torch.nn.Module,
) -> dict[str, Any]:
    """Confirm model weights before and after a causal ablation match identically."""

    before_sha = (
        compute_module_weight_digest(before)
        if isinstance(before, torch.nn.Module)
        else str(before).strip().lower()
    )
    after_sha = (
        compute_module_weight_digest(after)
        if isinstance(after, torch.nn.Module)
        else str(after).strip().lower()
    )
    passed = bool(before_sha) and before_sha == after_sha
    return {
        "schema": ABLATION_RESTORATION_AUDIT_SCHEMA,
        "passed": passed,
        "status": "WEIGHTS_RESTORED" if passed else "ABLATION_WEIGHT_MUTATION_LEAK",
        "before_sha256": before_sha,
        "after_sha256": after_sha,
    }


def _extract_numeric_vector(value: Any) -> list[float] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu().float().reshape(-1)
        return [float(v) for v in t.tolist()]
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for elem in value:
            if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                return None
            out.append(float(elem))
        return out
    return None


def audit_serial_vs_batched_parity(
    serial_outputs: Sequence[Any],
    batched_outputs: Sequence[Any],
    *,
    atol: float = 1e-5,
    min_exact_match_rate: float = 1.0,
) -> dict[str, Any]:
    """Hard gate enforcing serial vs batched inference parity prior to cognitive scoring."""

    tol = float(atol)
    min_rate = float(min_exact_match_rate)
    if len(serial_outputs) == 0 and len(batched_outputs) == 0:
        return {
            "schema": SERIAL_BATCH_PARITY_SCHEMA,
            "passed": False,
            "status": "SERIAL_BATCH_PARITY_FAILED",
            "total_cases": 0,
            "matched_cases": 0,
            "exact_match_rate": 0.0,
            "max_abs_diff": None,
            "atol": tol,
            "mismatch_indices": [],
            "defects": [{"code": "EMPTY_INPUTS", "detail": "serial and batched outputs are empty"}],
        }
    if len(serial_outputs) != len(batched_outputs):
        return {
            "schema": SERIAL_BATCH_PARITY_SCHEMA,
            "passed": False,
            "status": "SERIAL_BATCH_PARITY_FAILED",
            "total_cases": max(len(serial_outputs), len(batched_outputs)),
            "matched_cases": 0,
            "exact_match_rate": 0.0,
            "max_abs_diff": None,
            "atol": tol,
            "mismatch_indices": [],
            "defects": [
                {
                    "code": "LENGTH_MISMATCH",
                    "detail": (
                        f"serial length {len(serial_outputs)} != batched length {len(batched_outputs)}"
                    ),
                }
            ],
        }

    total = len(serial_outputs)
    matched = 0
    max_abs_diff: float | None = None
    mismatch_indices: list[int] = []
    defects: list[dict[str, Any]] = []
    saw_nonfinite = False

    for idx, (s_val, b_val) in enumerate(zip(serial_outputs, batched_outputs)):
        s_vec = _extract_numeric_vector(s_val)
        b_vec = _extract_numeric_vector(b_val)
        if s_vec is not None and b_vec is not None:
            if len(s_vec) != len(b_vec):
                mismatch_indices.append(idx)
                continue
            case_ok = True
            for sv, bv in zip(s_vec, b_vec):
                if not (math.isfinite(sv) and math.isfinite(bv)):
                    saw_nonfinite = True
                    case_ok = False
                    break
                diff = abs(sv - bv)
                if max_abs_diff is None or diff > max_abs_diff:
                    max_abs_diff = diff
                if diff > tol:
                    case_ok = False
            if case_ok:
                matched += 1
            else:
                mismatch_indices.append(idx)
        else:
            if s_val == b_val:
                matched += 1
            else:
                mismatch_indices.append(idx)

    exact_match_rate = float(matched) / float(total)
    if saw_nonfinite:
        defects.append(
            {
                "code": "NONFINITE_OUTPUT",
                "detail": "encountered NaN or Inf in serial/batched numeric outputs",
            }
        )
    if exact_match_rate < min_rate:
        defects.append(
            {
                "code": "EXACT_MATCH_BELOW_THRESHOLD",
                "exact_match_rate": round(exact_match_rate, 6),
                "min_exact_match_rate": min_rate,
                "detail": (
                    f"exact_match_rate {exact_match_rate:.4f} < min_exact_match_rate {min_rate:.4f}"
                ),
            }
        )
    if max_abs_diff is not None and max_abs_diff > tol and not any(
        d["code"] == "EXACT_MATCH_BELOW_THRESHOLD" for d in defects
    ):
        defects.append(
            {
                "code": "NUMERIC_DRIFT_EXCEEDS_ATOL",
                "max_abs_diff": max_abs_diff,
                "atol": tol,
                "detail": f"max_abs_diff {max_abs_diff:.6g} > atol {tol:.6g}",
            }
        )

    passed = len(defects) == 0
    return {
        "schema": SERIAL_BATCH_PARITY_SCHEMA,
        "passed": passed,
        "status": "PARITY_VERIFIED" if passed else "SERIAL_BATCH_PARITY_FAILED",
        "total_cases": total,
        "matched_cases": matched,
        "exact_match_rate": round(exact_match_rate, 6),
        "max_abs_diff": max_abs_diff,
        "atol": tol,
        "mismatch_indices": mismatch_indices[:20],
        "defects": defects,
    }


def audit_attempted_vs_successful_retries(
    arm_exposures: Sequence[Mapping[str, Any]],
    *,
    max_retry_fraction: float = 0.05,
    require_exact_successful_match: bool = True,
) -> dict[str, Any]:
    """Audit attempted vs successful optimizer updates and catch overflow retry skew across arms."""

    max_frac = float(max_retry_fraction)
    per_arm: list[dict[str, Any]] = []
    defects: list[dict[str, Any]] = []
    successful_counts: dict[str, int] = {}

    for idx, row in enumerate(arm_exposures):
        arm_id = str(row.get("arm_id") or f"arm_{idx}")
        attempted = int(row.get("attempted_updates", 0))
        successful = int(row.get("successful_updates", 0))
        retry_count = attempted - successful
        retry_fraction = float(retry_count) / float(max(1, attempted))
        per_arm.append(
            {
                "arm_id": arm_id,
                "attempted_updates": attempted,
                "successful_updates": successful,
                "retry_count": retry_count,
                "retry_fraction": round(retry_fraction, 6),
            }
        )
        successful_counts[arm_id] = successful
        if successful > attempted:
            defects.append(
                {
                    "code": "NEGATIVE_RETRY_COUNT",
                    "arm_id": arm_id,
                    "attempted_updates": attempted,
                    "successful_updates": successful,
                    "detail": (
                        f"arm {arm_id!r} reported successful_updates={successful} > "
                        f"attempted_updates={attempted}"
                    ),
                }
            )
        elif retry_fraction > max_frac:
            defects.append(
                {
                    "code": "EXCESSIVE_GRAD_OVERFLOW_RETRIES",
                    "arm_id": arm_id,
                    "retry_count": retry_count,
                    "retry_fraction": round(retry_fraction, 6),
                    "max_retry_fraction": max_frac,
                    "detail": (
                        f"arm {arm_id!r} retry_fraction={retry_fraction:.4f} > "
                        f"max_retry_fraction={max_frac:.4f}"
                    ),
                }
            )

    if require_exact_successful_match and len(set(successful_counts.values())) > 1:
        defects.append(
            {
                "code": "RETRY_EXPOSURE_SKEW",
                "successful_updates_by_arm": dict(successful_counts),
                "detail": (
                    f"arms do not share matched successful_updates: {dict(successful_counts)}"
                ),
            }
        )

    passed = len(defects) == 0
    return {
        "schema": RETRY_EXPOSURE_AUDIT_SCHEMA,
        "passed": passed,
        "status": "RETRY_EXPOSURE_CLEAN" if passed else "RETRY_EXPOSURE_DEFECT",
        "arm_count": len(per_arm),
        "max_retry_fraction": max_frac,
        "per_arm": per_arm,
        "defects": defects,
    }


@dataclass(frozen=True)
class HybridExperimentSpec:
    """Preregistered, evidence-gated Level-9 hybridization plan compiled from IVIL v2.0."""

    plan_id: str
    proposal_id: str
    target_primitive: str
    donor_subject_id: str
    recipient_subject_id: str
    required_arms: tuple[str, str, str, str]
    donor_mechanism_evidence: tuple[str, ...]
    verification_probes: tuple[str, ...]
    earliest_recipient_bottleneck: Mapping[str, Any] | None
    source_commit: str
    protocol_sha256: str
    confidence: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "proposal_id": self.proposal_id,
            "target_primitive": self.target_primitive,
            "donor_subject_id": self.donor_subject_id,
            "recipient_subject_id": self.recipient_subject_id,
            "required_arms": list(self.required_arms),
            "donor_mechanism_evidence": list(self.donor_mechanism_evidence),
            "verification_probes": list(self.verification_probes),
            "earliest_recipient_bottleneck": (
                dict(self.earliest_recipient_bottleneck)
                if self.earliest_recipient_bottleneck is not None
                else None
            ),
            "source_commit": self.source_commit,
            "protocol_sha256": self.protocol_sha256,
            "confidence": self.confidence,
        }


def compile_ivil_hybrid_plan(
    ivil_report: Mapping[str, Any],
    *,
    source_commit: str,
    protocol_sha256: str,
    require_mechanistic_proof: bool = True,
    reject_on_adapter_error: bool = True,
) -> dict[str, Any]:
    """Compile evidence-gated donor hybrid proposals from a GAUNTLET IVIL v2.0 report."""

    routing = dict(ivil_report.get("routing_summary") or {})
    agi = dict(ivil_report.get("agi_discovery") or {})
    subjects = list(ivil_report.get("subjects") or ())
    bottlenecks = dict(agi.get("bottlenecks") or routing.get("bottlenecks_by_subject") or {})
    shared_blind_spots = dict(
        agi.get("shared_frontier_blind_spots") or routing.get("shared_frontier_blind_spots") or {}
    )
    raw_proposals = list(
        agi.get("donor_hybrid_proposals") or routing.get("donor_hybrid_proposals") or ()
    )

    # Collect ADAPTER_ERROR records from both routing_summary and raw subjects
    adapter_errors: list[dict[str, Any]] = [
        dict(e) for e in (routing.get("adapter_errors") or ()) if isinstance(e, Mapping)
    ]
    seen_ae = {
        (str(e.get("subject_id") or ""), str(e.get("probe_id") or "")) for e in adapter_errors
    }
    subject_probe_status: dict[str, dict[str, str]] = {}
    for sr in subjects:
        if not isinstance(sr, Mapping):
            continue
        sid = str((sr.get("identity") or {}).get("subject_id") or "")
        p_map: dict[str, str] = {}
        for pr in sr.get("probes") or ():
            if not isinstance(pr, Mapping):
                continue
            pid = str(pr.get("probe_id") or "")
            st = str(pr.get("status") or "")
            if pid:
                p_map[pid] = st
            if st == "ADAPTER_ERROR" and (sid, pid) not in seen_ae:
                rc = dict(pr.get("root_cause") or {})
                adapter_errors.append(
                    {
                        "subject_id": sid,
                        "probe_id": pid,
                        "error_class": str(rc.get("error_class") or "RUNTIME_EXECUTION_FAILURE"),
                        "code": str(rc.get("code") or "ADAPTER_ERROR"),
                        "detail": str(rc.get("detail") or pr.get("reason") or ""),
                    }
                )
                seen_ae.add((sid, pid))
        if sid:
            subject_probe_status[sid] = p_map

    if reject_on_adapter_error and adapter_errors:
        return {
            "schema": HYBRID_PLAN_SCHEMA,
            "passed": False,
            "status": "BLOCKED_ADAPTER_ERROR",
            "source_commit": str(source_commit),
            "protocol_sha256": str(protocol_sha256),
            "adapter_error_count": len(adapter_errors),
            "adapter_errors": adapter_errors,
            "accepted_count": 0,
            "rejected_count": len(raw_proposals),
            "accepted_hybrids": [],
            "rejected_proposals": [
                {
                    "proposal_id": str(p.get("proposal_id") or f"prop_{i}"),
                    "reason": "BLOCKED_ADAPTER_ERROR",
                }
                for i, p in enumerate(raw_proposals)
                if isinstance(p, Mapping)
            ],
            "shared_frontier_blind_spots": shared_blind_spots,
            "bottlenecks_by_subject": {str(k): dict(v) for k, v in bottlenecks.items() if isinstance(v, Mapping)},
        }

    primitive_profiles = dict(agi.get("primitive_profiles") or {})
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, prop in enumerate(raw_proposals):
        if not isinstance(prop, Mapping):
            rejected.append({"proposal_id": f"prop_{idx}", "reason": "INVALID_PROPOSAL_TYPE"})
            continue
        proposal_id = str(prop.get("proposal_id") or f"prop_{idx}")
        donor = str(prop.get("donor_subject_id") or "").strip()
        recipient = str(prop.get("recipient_subject_id") or "").strip()
        target_prim = str(prop.get("target_primitive") or "").strip()
        if not donor or not recipient or not target_prim or donor == recipient:
            rejected.append(
                {
                    "proposal_id": proposal_id,
                    "donor_subject_id": donor,
                    "recipient_subject_id": recipient,
                    "target_primitive": target_prim,
                    "reason": "INVALID_DONOR_RECIPIENT_OR_PRIMITIVE",
                }
            )
            continue

        evidence_raw = prop.get("donor_mechanism_evidence") or ()
        if isinstance(evidence_raw, str):
            evidence = (evidence_raw,)
        elif isinstance(evidence_raw, Mapping):
            evidence = tuple(str(k) for k in evidence_raw)
        else:
            evidence = tuple(str(x) for x in evidence_raw)

        if require_mechanistic_proof:
            proof_cited = [p for p in evidence if p in MECHANISTIC_PROOF_PROBES]
            if not proof_cited:
                rejected.append(
                    {
                        "proposal_id": proposal_id,
                        "donor_subject_id": donor,
                        "recipient_subject_id": recipient,
                        "target_primitive": target_prim,
                        "reason": "MISSING_MECHANISTIC_PROOF_CITATION",
                        "required_any_of": list(MECHANISTIC_PROOF_PROBES),
                    }
                )
                continue

            if donor in subject_probe_status:
                d_probes = subject_probe_status[donor]
                if not any(d_probes.get(p) == "PASS" for p in proof_cited):
                    rejected.append(
                        {
                            "proposal_id": proposal_id,
                            "donor_subject_id": donor,
                            "recipient_subject_id": recipient,
                            "target_primitive": target_prim,
                            "reason": "DONOR_MECHANISTIC_PROOF_NOT_PASSED",
                            "cited_probes": {p: d_probes.get(p) for p in proof_cited},
                        }
                    )
                    continue

            if donor in primitive_profiles:
                prim_entry = (
                    (primitive_profiles[donor].get("primitives") or {}).get(target_prim) or {}
                )
                prim_status = str(prim_entry.get("status") or "")
                if prim_status and prim_status != "VERIFIED":
                    rejected.append(
                        {
                            "proposal_id": proposal_id,
                            "donor_subject_id": donor,
                            "recipient_subject_id": recipient,
                            "target_primitive": target_prim,
                            "reason": "DONOR_PRIMITIVE_NOT_VERIFIED",
                            "observed_status": prim_status,
                        }
                    )
                    continue

        v_probes_raw = prop.get("verification_probes") or evidence or MECHANISTIC_PROOF_PROBES
        v_probes = tuple(str(x) for x in v_probes_raw)
        rec_bn = bottlenecks.get(recipient)
        plan_seed = json.dumps(
            {
                "proposal_id": proposal_id,
                "donor": donor,
                "recipient": recipient,
                "target_primitive": target_prim,
                "source_commit": str(source_commit),
                "protocol_sha256": str(protocol_sha256),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        plan_id = "hyb_" + hashlib.sha256(plan_seed).hexdigest()[:12]
        spec = HybridExperimentSpec(
            plan_id=plan_id,
            proposal_id=proposal_id,
            target_primitive=target_prim,
            donor_subject_id=donor,
            recipient_subject_id=recipient,
            required_arms=(
                f"{recipient}_baseline",
                f"{donor}_reference",
                f"{recipient}_x_{donor}_{target_prim}_hybrid",
                f"{recipient}_norm_matched_sham",
            ),
            donor_mechanism_evidence=evidence,
            verification_probes=v_probes,
            earliest_recipient_bottleneck=dict(rec_bn) if isinstance(rec_bn, Mapping) else None,
            source_commit=str(source_commit),
            protocol_sha256=str(protocol_sha256),
            confidence=str(prop.get("confidence")) if prop.get("confidence") is not None else None,
        )
        accepted.append(spec.to_dict())

    passed = len(accepted) > 0
    return {
        "schema": HYBRID_PLAN_SCHEMA,
        "passed": passed,
        "status": "HYBRID_PLAN_COMPILED" if passed else "NO_ELIGIBLE_HYBRIDS",
        "source_commit": str(source_commit),
        "protocol_sha256": str(protocol_sha256),
        "adapter_error_count": len(adapter_errors),
        "adapter_errors": adapter_errors,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted_hybrids": accepted,
        "rejected_proposals": rejected,
        "shared_frontier_blind_spots": shared_blind_spots,
        "bottlenecks_by_subject": {
            str(k): dict(v) for k, v in bottlenecks.items() if isinstance(v, Mapping)
        },
    }


@dataclass(frozen=True)
class HardwareAttestation:
    """Verified GPU/CPU hardware capability declaration for precision honesty audits."""

    device_name: str
    sm: int | None = None
    fp16_tc: bool = False
    bf16: bool = False
    fp8: bool = False
    fp4: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_name": self.device_name,
            "sm": self.sm,
            "fp16_tc": bool(self.fp16_tc),
            "bf16": bool(self.bf16),
            "fp8": bool(self.fp8),
            "fp4": bool(self.fp4),
        }


@dataclass(frozen=True)
class NativeProfileReceipt:
    """Standard per-op profiling receipt for Python/C17/C++20/Rust/CUDA-NVRTC engines."""

    subject_id: str
    runtime_language: str
    gemm_ms: float = 0.0
    attn_ms: float = 0.0
    deltakv_ms: float = 0.0
    norm_ms: float = 0.0
    swiglu_ms: float = 0.0
    h2d_ms: float = 0.0
    d2h_ms: float = 0.0
    arena_peak_bytes: int = 0
    sanitizer_status: str = "UNRUN"
    hardware: HardwareAttestation | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.runtime_language not in SUPPORTED_NATIVE_LANGUAGES:
            raise ValueError(
                f"unsupported runtime_language {self.runtime_language!r}; "
                f"expected one of {SUPPORTED_NATIVE_LANGUAGES}"
            )
        object.__setattr__(self, "extra", dict(self.extra))

    def to_dict(self) -> dict[str, Any]:
        ops = {
            "gemm_ms": float(self.gemm_ms),
            "attn_ms": float(self.attn_ms),
            "deltakv_ms": float(self.deltakv_ms),
            "norm_ms": float(self.norm_ms),
            "swiglu_ms": float(self.swiglu_ms),
            "h2d_ms": float(self.h2d_ms),
            "d2h_ms": float(self.d2h_ms),
        }
        total_ms = sum(ops.values())
        hotspot_op = max(ops, key=lambda k: ops[k]) if total_ms > 0.0 else None
        hotspot_frac = round(ops[hotspot_op] / total_ms, 6) if hotspot_op is not None and total_ms > 0.0 else 0.0
        return {
            "schema": NATIVE_PROFILE_RECEIPT_SCHEMA,
            "subject_id": self.subject_id,
            "runtime_language": self.runtime_language,
            **ops,
            "total_profiled_ms": round(total_ms, 6),
            "hotspot_op": hotspot_op,
            "hotspot_fraction": hotspot_frac,
            "arena_peak_bytes": int(self.arena_peak_bytes),
            "sanitizer_status": self.sanitizer_status,
            "hardware": self.hardware.to_dict() if self.hardware is not None else None,
            "extra": dict(self.extra),
        }


_SM_PRECISION_FLOORS: dict[str, int] = {
    "fp16_tc": 70,
    "bf16": 80,
    "fp8": 89,
    "fp4": 100,
}


def audit_hardware_precision_honesty(
    hardware: HardwareAttestation | Mapping[str, Any],
    claimed_precisions: Sequence[str],
) -> dict[str, Any]:
    """Reject unsupported precision acceleration claims (e.g., BF16/FP4 on sm_75 T4)."""

    hw = hardware.to_dict() if isinstance(hardware, HardwareAttestation) else dict(hardware)
    sm = int(hw["sm"]) if hw.get("sm") is not None else None
    defects: list[dict[str, Any]] = []

    for raw_p in claimed_precisions:
        prec = str(raw_p).strip().lower()
        if prec not in _SM_PRECISION_FLOORS:
            continue
        floor_sm = _SM_PRECISION_FLOORS[prec]
        flag_ok = bool(hw.get(prec, False))
        sm_ok = (sm is None) or (sm >= floor_sm)
        if not flag_ok or not sm_ok:
            reasons: list[str] = []
            if not sm_ok:
                reasons.append(f"sm_{sm} < required sm_{floor_sm}")
            if not flag_ok:
                reasons.append(f"hardware attestation {prec}=False")
            defects.append(
                {
                    "code": "UNSUPPORTED_HARDWARE_PRECISION_CLAIM",
                    "precision": prec,
                    "device_name": str(hw.get("device_name") or "unknown"),
                    "sm": sm,
                    "required_sm": floor_sm,
                    "detail": f"claimed {prec} rejected on {hw.get('device_name')!r}: {'; '.join(reasons)}",
                }
            )

    passed = len(defects) == 0
    return {
        "schema": HARDWARE_PRECISION_AUDIT_SCHEMA,
        "passed": passed,
        "status": "PRECISION_ATTESTED" if passed else "UNSUPPORTED_HARDWARE_PRECISION_CLAIM",
        "device_name": str(hw.get("device_name") or "unknown"),
        "sm": sm,
        "claimed_precisions": [str(p).strip().lower() for p in claimed_precisions],
        "defects": defects,
    }


def _default_resume_step_runner(*, total_steps: int, resume_at_step: int | None) -> dict[str, Any]:
    torch.manual_seed(17)
    x_data = torch.randn(total_steps, 4, 8)
    y_data = torch.randn(total_steps, 4, 2)
    model = torch.nn.Linear(8, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    cursor = 0
    opt_step = 0
    last_loss = 0.0

    def _run_step(m: torch.nn.Module, o: torch.optim.Optimizer, s: Any, idx: int) -> float:
        o.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(m(x_data[idx]), y_data[idx])
        loss.backward()
        o.step()
        s.step()
        return float(loss.detach().item())

    stop_first = total_steps if resume_at_step is None else int(resume_at_step)
    for _ in range(stop_first):
        last_loss = _run_step(model, opt, sched, cursor)
        cursor += 1
        opt_step += 1

    if resume_at_step is not None:
        snap_m = {k: v.detach().clone() for k, v in model.state_dict().items()}
        snap_o = opt.state_dict()
        snap_s = sched.state_dict()
        snap_cursor = cursor
        snap_step = opt_step

        model = torch.nn.Linear(8, 2)
        model.load_state_dict(snap_m)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        opt.load_state_dict(snap_o)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
        sched.load_state_dict(snap_s)
        cursor = snap_cursor
        opt_step = snap_step

        for _ in range(total_steps - stop_first):
            last_loss = _run_step(model, opt, sched, cursor)
            cursor += 1
            opt_step += 1

    return {
        "weight_hash": compute_module_weight_digest(model),
        "opt_step": opt_step,
        "data_cursor": cursor,
        "last_loss": last_loss,
        "last_lr": float(opt.param_groups[0]["lr"]),
    }


@contextmanager
def deterministic_kernel_context(*, warn_only: bool = False) -> Iterator[None]:
    """Enforce deterministic CuBLAS, CuDNN, and Math SDPA kernels (prevents T4 SDPA backward nondeterminism)."""

    prev_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    prev_cudnn_det = getattr(torch.backends.cudnn, "deterministic", None)
    prev_cudnn_bench = getattr(torch.backends.cudnn, "benchmark", None)
    prev_det_algo = torch.are_deterministic_algorithms_enabled()
    prev_flash = prev_mem = prev_math = None
    has_sdp = hasattr(torch.backends.cuda, "flash_sdp_enabled") and hasattr(
        torch.backends.cuda, "enable_flash_sdp"
    )
    if has_sdp:
        prev_flash = torch.backends.cuda.flash_sdp_enabled()
        prev_mem = torch.backends.cuda.mem_efficient_sdp_enabled()
        prev_math = torch.backends.cuda.math_sdp_enabled()

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if prev_cudnn_det is not None:
        torch.backends.cudnn.deterministic = True
    if prev_cudnn_bench is not None:
        torch.backends.cudnn.benchmark = False
    if has_sdp:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=bool(warn_only))
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det_algo)
        if has_sdp and prev_flash is not None and prev_mem is not None and prev_math is not None:
            torch.backends.cuda.enable_flash_sdp(prev_flash)
            torch.backends.cuda.enable_mem_efficient_sdp(prev_mem)
            torch.backends.cuda.enable_math_sdp(prev_math)
        if prev_cudnn_det is not None:
            torch.backends.cudnn.deterministic = prev_cudnn_det
        if prev_cudnn_bench is not None:
            torch.backends.cudnn.benchmark = prev_cudnn_bench
        if prev_cublas is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = prev_cublas


def audit_optimizer_param_binding(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    allow_frozen_excluded: bool = True,
) -> dict[str, Any]:
    """Catch stale/orphaned optimizer parameters and unbound trainable model parameters on resume."""

    model_params = {id(p): name for name, p in model.named_parameters()}
    expected_ids = {
        id(p): name
        for name, p in model.named_parameters()
        if (p.requires_grad if allow_frozen_excluded else True)
    }
    opt_ids: set[int] = set()
    for group in optimizer.param_groups:
        for p in group.get("params", ()):
            opt_ids.add(id(p))

    unbound = sorted(name for pid, name in expected_ids.items() if pid not in opt_ids)
    orphaned_count = sum(1 for pid in opt_ids if pid not in model_params)
    defects: list[dict[str, Any]] = []
    if unbound:
        defects.append(
            {
                "code": "UNBOUND_MODEL_PARAMETERS",
                "count": len(unbound),
                "sample": unbound[:20],
                "detail": f"{len(unbound)} model parameters are not bound in optimizer.param_groups",
            }
        )
    if orphaned_count > 0:
        defects.append(
            {
                "code": "ORPHANED_OPTIMIZER_PARAMETERS",
                "count": orphaned_count,
                "detail": (
                    f"{orphaned_count} optimizer parameters do not belong to the active model "
                    "(classic bug: model reloaded AFTER constructing optimizer)"
                ),
            }
        )
    passed = len(defects) == 0
    return {
        "schema": OPTIMIZER_BINDING_AUDIT_SCHEMA,
        "passed": passed,
        "status": "BINDING_VERIFIED" if passed else defects[0]["code"],
        "expected_param_count": len(expected_ids),
        "optimizer_param_count": len(opt_ids),
        "unbound_parameters": unbound[:20],
        "orphaned_param_count": orphaned_count,
        "defects": defects,
    }


def audit_dual_gpu_worker_safety(source_or_path: str | Path) -> dict[str, Any]:
    """Static AST guard catching ThreadPoolExecutor + CUDA races and global RNG races in parallel workers."""

    src_label = "<source>"
    if isinstance(source_or_path, Path) or (
        isinstance(source_or_path, str)
        and "\n" not in source_or_path
        and Path(source_or_path).is_file()
    ):
        p = Path(source_or_path)
        src_label = str(p)
        source_text = p.read_text(encoding="utf-8")
    else:
        source_text = str(source_or_path)

    tree = ast.parse(source_text)
    uses_threadpool = False
    cuda_tokens_found: list[str] = []
    global_rng_calls: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "ThreadPoolExecutor":
            uses_threadpool = True
        elif isinstance(node, ast.Attribute) and node.attr == "ThreadPoolExecutor":
            uses_threadpool = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            if "cuda" in low or "cuda_visible_devices" in node.value:
                cuda_tokens_found.append(node.value[:40])
        elif isinstance(node, ast.Attribute) and node.attr == "cuda":
            cuda_tokens_found.append(".cuda")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("seed", "manual_seed"):
                base = ast.unparse(node.func) if hasattr(ast, "unparse") else node.func.attr
                if base in ("random.seed", "torch.manual_seed", "np.random.seed"):
                    global_rng_calls.append({"call": base, "lineno": getattr(node, "lineno", 0)})

    defects: list[dict[str, Any]] = []
    if uses_threadpool and cuda_tokens_found:
        defects.append(
            {
                "code": "UNSAFE_CUDA_THREADPOOL_RACE",
                "detail": (
                    "ThreadPoolExecutor detected alongside CUDA usage; use OS subprocess isolation "
                    "with CUDA_VISIBLE_DEVICES={gpu_idx} instead of threads."
                ),
                "evidence": sorted(set(cuda_tokens_found))[:6],
            }
        )
    if uses_threadpool and global_rng_calls:
        defects.append(
            {
                "code": "GLOBAL_RNG_RACE_IN_THREADPOOL",
                "detail": (
                    "Global RNG seeding detected inside a ThreadPoolExecutor module; "
                    "use local random.Random(seed) and torch.Generator instead."
                ),
                "calls": global_rng_calls[:10],
            }
        )
    passed = len(defects) == 0
    return {
        "schema": DUAL_GPU_SAFETY_AUDIT_SCHEMA,
        "passed": passed,
        "status": "DUAL_GPU_SAFE" if passed else defects[0]["code"],
        "source": src_label,
        "uses_threadpool": uses_threadpool,
        "defects": defects,
    }


def verify_interrupt_resume_bit_exactness(
    step_runner_factory: Any = None,
    *,
    total_steps: int = 8,
    resume_at_step: int = 4,
    loss_atol: float = 1e-6,
    lr_atol: float = 1e-12,
    enforce_deterministic: bool = True,
) -> dict[str, Any]:
    """L10-RESUME shield verifying N uninterrupted steps match N/2 -> save -> reload -> N/2."""

    runner = step_runner_factory if step_runner_factory is not None else _default_resume_step_runner
    if enforce_deterministic:
        with deterministic_kernel_context(warn_only=True):
            uninterrupted = dict(runner(total_steps=int(total_steps), resume_at_step=None))
            resumed = dict(runner(total_steps=int(total_steps), resume_at_step=int(resume_at_step)))
    else:
        uninterrupted = dict(runner(total_steps=int(total_steps), resume_at_step=None))
        resumed = dict(runner(total_steps=int(total_steps), resume_at_step=int(resume_at_step)))

    defects: list[dict[str, Any]] = []
    if str(uninterrupted.get("weight_hash")) != str(resumed.get("weight_hash")):
        defects.append(
            {
                "code": "WEIGHT_HASH_DRIFT",
                "uninterrupted": uninterrupted.get("weight_hash"),
                "resumed": resumed.get("weight_hash"),
            }
        )
    if int(uninterrupted.get("opt_step", -1)) != int(resumed.get("opt_step", -2)):
        defects.append(
            {
                "code": "OPT_STEP_MISMATCH",
                "uninterrupted": uninterrupted.get("opt_step"),
                "resumed": resumed.get("opt_step"),
            }
        )
    if int(uninterrupted.get("data_cursor", -1)) != int(resumed.get("data_cursor", -2)):
        defects.append(
            {
                "code": "DATA_CURSOR_MISMATCH",
                "uninterrupted": uninterrupted.get("data_cursor"),
                "resumed": resumed.get("data_cursor"),
            }
        )
    loss_diff = abs(float(uninterrupted.get("last_loss", 0.0)) - float(resumed.get("last_loss", 0.0)))
    if not math.isfinite(loss_diff) or loss_diff > float(loss_atol):
        defects.append(
            {
                "code": "LOSS_DRIFT_ON_RESUME",
                "loss_diff": loss_diff,
                "loss_atol": float(loss_atol),
            }
        )
    if "last_lr" in uninterrupted or "last_lr" in resumed:
        lr_diff = abs(float(uninterrupted.get("last_lr", 0.0)) - float(resumed.get("last_lr", 0.0)))
        if not math.isfinite(lr_diff) or lr_diff > float(lr_atol):
            defects.append(
                {
                    "code": "LR_SCHEDULE_RESET_OR_DRIFT",
                    "uninterrupted_lr": uninterrupted.get("last_lr"),
                    "resumed_lr": resumed.get("last_lr"),
                    "lr_diff": lr_diff,
                    "lr_atol": float(lr_atol),
                }
            )

    passed = len(defects) == 0
    return {
        "schema": RESUME_BIT_EXACTNESS_SCHEMA,
        "passed": passed,
        "status": "RESUME_BIT_EXACT" if passed else "RESUME_DRIFT_DETECTED",
        "total_steps": int(total_steps),
        "resume_at_step": int(resume_at_step),
        "deterministic_kernels_enforced": bool(enforce_deterministic),
        "loss_diff": loss_diff,
        "uninterrupted": uninterrupted,
        "resumed": resumed,
        "defects": defects,
    }


__all__ = [
    "ABLATION_RESTORATION_AUDIT_SCHEMA",
    "DUAL_GPU_SAFETY_AUDIT_SCHEMA",
    "HARDWARE_PRECISION_AUDIT_SCHEMA",
    "HYBRID_PLAN_SCHEMA",
    "MECHANISTIC_PROOF_PROBES",
    "NATIVE_BINARY_CUSTODY_SCHEMA",
    "NATIVE_PROFILE_RECEIPT_SCHEMA",
    "NATIVE_RUNTIME_SPEC_SCHEMA",
    "OPTIMIZER_BINDING_AUDIT_SCHEMA",
    "PROXY_PARAM_AUDIT_SCHEMA",
    "RESUME_BIT_EXACTNESS_SCHEMA",
    "RETRY_EXPOSURE_AUDIT_SCHEMA",
    "SERIAL_BATCH_PARITY_SCHEMA",
    "SUPPORTED_NATIVE_LANGUAGES",
    "TRACKED_NATIVE_BINARY_EXTENSIONS",
    "HardwareAttestation",
    "HybridExperimentSpec",
    "NativeProfileReceipt",
    "NativeRuntimeSpec",
    "audit_attempted_vs_successful_retries",
    "audit_dual_gpu_worker_safety",
    "audit_hardware_precision_honesty",
    "audit_no_tracked_native_binaries",
    "audit_optimizer_param_binding",
    "audit_serial_vs_batched_parity",
    "audit_true_parameter_count",
    "compile_ivil_hybrid_plan",
    "compute_module_weight_digest",
    "deterministic_kernel_context",
    "verify_ablation_weight_restoration",
    "verify_interrupt_resume_bit_exactness",
    "verify_native_binary_custody",
]
