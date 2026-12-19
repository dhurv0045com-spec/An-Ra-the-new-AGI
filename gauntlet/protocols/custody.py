"""Profile budgets, promotion rules, and sealed confirmation panel custody."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from anra_v5.planthir.custody import ConfirmLock
from anra_v5.planthir.execution import dump_json_safe

from gauntlet.contracts import BudgetSpec, TestTier, canonical_sha256

PROTOCOL_VERSION = "gauntlet-protocol-v2.0"

PROFILE_CONFIGS: dict[str, dict[str, Any]] = {
    "smoke": {
        "max_tier": TestTier.T2,
        "max_wall_seconds": 15.0,
        "per_test_timeout_seconds": 8.0,
        "max_examples": 48,
        "max_inference_tokens": 6_000,
        "max_backward_passes": 8,
        "max_updates": 2,
        "parents_per_family": 1,
        "rankable": False,
        "panel_id": "smoke_canary_v1",
        "description": "Sub-10s CPU CI / preflight verification subset; NOT rankable on comparability leaderboards.",
    },
    "canary": {
        "max_tier": TestTier.T2,
        "max_wall_seconds": 15.0,
        "per_test_timeout_seconds": 8.0,
        "max_examples": 48,
        "max_inference_tokens": 6_000,
        "max_backward_passes": 8,
        "max_updates": 2,
        "parents_per_family": 1,
        "rankable": False,
        "panel_id": "smoke_canary_v1",
        "description": "Sub-10s CPU CI / canary alias of smoke profile; NOT rankable on comparability leaderboards.",
    },
    "quick": {
        "max_tier": TestTier.T2,
        "max_wall_seconds": 30.0,
        "per_test_timeout_seconds": 10.0,
        "max_examples": 256,
        "max_inference_tokens": 25_000,
        "max_backward_passes": 16,
        "max_updates": 4,
        "parents_per_family": 1,
        "rankable": False,
        "description": "Fast developer triage; NOT rankable on comparability leaderboards.",
    },
    "standard": {
        "max_tier": TestTier.T2,
        "max_wall_seconds": 180.0,
        "per_test_timeout_seconds": 30.0,
        "max_examples": 1_024,
        "max_inference_tokens": 120_000,
        "max_backward_passes": 48,
        "max_updates": 8,
        "parents_per_family": 2,
        "rankable": True,
        "description": "Stable comparable anchor suite across compatible checkpoints.",
    },
    "deep": {
        "max_tier": TestTier.T2,
        "max_wall_seconds": 600.0,
        "per_test_timeout_seconds": 60.0,
        "max_examples": 4_096,
        "max_inference_tokens": 400_000,
        "max_backward_passes": 128,
        "max_updates": 10,
        "parents_per_family": 4,
        "rankable": True,
        "description": "Full diagnostics, interventions, challenge probes, and opt-in T3 probes.",
    },
    "research": {
        "max_tier": TestTier.T2,
        "max_wall_seconds": 1_800.0,
        "per_test_timeout_seconds": 120.0,
        "max_examples": 8_192,
        "max_inference_tokens": 1_000_000,
        "max_backward_passes": 256,
        "max_updates": 16,
        "parents_per_family": 4,
        "rankable": True,
        "description": "Research profile supporting T4 preregistered proposal generation or owner-authorized runs.",
    },
}


def build_budget_spec(
    profile: str = "standard",
    *,
    max_tier: TestTier | str | None = None,
    max_wall_seconds: float | None = None,
    per_test_timeout_seconds: float | None = None,
    max_cpu_threads: int = 4,
    max_gpu_memory_mb: int = 0,
    max_storage_mb: int = 256,
    max_inference_tokens: int | None = None,
    max_examples: int | None = None,
    max_backward_passes: int | None = None,
    max_updates: int | None = None,
    max_workers: int = 1,
    batch_size: int = 16,
    allow_t4_execution: bool = False,
) -> BudgetSpec:
    """Construct a hard-enforced BudgetSpec from a named profile and optional overrides."""
    for limit in (max_wall_seconds,per_test_timeout_seconds,max_examples,max_inference_tokens,max_backward_passes,max_updates):
        if limit is not None and (not math.isfinite(limit) or limit<0):
            raise ValueError("Resource limits must be finite and nonnegative")
    key = str(profile).strip().lower()
    if key not in PROFILE_CONFIGS:
        raise ValueError(f"Unknown Gauntlet profile {profile!r}; expected {tuple(PROFILE_CONFIGS)}")
    cfg = PROFILE_CONFIGS[key]
    tier = cfg["max_tier"]
    if max_tier is not None:
        tier = max_tier if isinstance(max_tier, TestTier) else TestTier(str(max_tier).strip().upper())
    return BudgetSpec(
        profile=key,
        max_tier=tier,
        max_wall_seconds=float(max_wall_seconds if max_wall_seconds is not None else cfg["max_wall_seconds"]),
        per_test_timeout_seconds=float(
            per_test_timeout_seconds if per_test_timeout_seconds is not None else cfg["per_test_timeout_seconds"]
        ),
        max_cpu_threads=max(1, int(max_cpu_threads)),
        max_gpu_memory_mb=max(0, int(max_gpu_memory_mb)),
        max_storage_mb=max(16, int(max_storage_mb)),
        max_inference_tokens=int(
            max_inference_tokens if max_inference_tokens is not None else cfg["max_inference_tokens"]
        ),
        max_examples=int(max_examples if max_examples is not None else cfg["max_examples"]),
        max_backward_passes=int(
            max_backward_passes if max_backward_passes is not None else cfg["max_backward_passes"]
        ),
        max_updates=int(max_updates if max_updates is not None else cfg["max_updates"]),
        max_workers=max(1, int(max_workers)),
        batch_size=max(1, int(batch_size)),
        allow_t4_execution=bool(allow_t4_execution),
        rankable=bool(cfg["rankable"]),
    )


class SealedPanelCustody:
    """Enforces complete-cohort locking and repeated-access auditing for sealed confirmation panels."""

    def __init__(self, custody_dir: Path | str) -> None:
        self.custody_dir = Path(custody_dir)
        self.lock_path = self.custody_dir / "SEALED_CONFIRM_LOCK.json"
        self.access_log_path = self.custody_dir / "SEALED_ACCESS_LOG.jsonl"
        self._lock = ConfirmLock(self.lock_path)

    def seal(
        self,
        required_job_ids: Sequence[str],
        *,
        panel_digest: str,
        source_commit: str | None = None,
    ) -> dict[str, Any]:
        self.custody_dir.mkdir(parents=True, exist_ok=True)
        return self._lock.seal(
            required_job_ids,
            protocol_sha256=panel_digest,
            source_commit=source_commit,
            metadata={"protocol_version": PROTOCOL_VERSION},
        )

    def inspect(self, completed_job_ids: Sequence[str] = ()) -> dict[str, Any]:
        return self._lock.inspect(completed_job_ids)

    def request_access(
        self,
        *,
        accessor_id: str,
        cohort_id: str,
        completed_job_ids: Sequence[str],
        allow_repeated_access: bool = False,
    ) -> dict[str, Any]:
        """Grant sealed panel access only when complete cohort is unlocked and not previously accessed."""
        rep = self._lock.unlock_if_ready(completed_job_ids)
        prior_accesses = self._read_access_log()
        cohort_hits = [
            entry
            for entry in prior_accesses
            if entry.get("cohort_id") == cohort_id and entry.get("allowed") is True
        ]

        if not rep.get("unlocked", False):
            status = "PENDING_CONFIRMATION"
            allowed = False
            reason = f"ConfirmLock not unlocked: {rep.get('custody_status')}"
        elif cohort_hits and not allow_repeated_access:
            status = "SEALED_REPEATED_ACCESS"
            allowed = False
            reason = f"Sealed panel already accessed {len(cohort_hits)} time(s) for cohort {cohort_id!r}."
        else:
            status = "GRANTED"
            allowed = True
            reason = "Complete cohort verified and sealed panel access granted."

        event = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "accessor_id": str(accessor_id),
            "cohort_id": str(cohort_id),
            "status": status,
            "allowed": allowed,
            "prior_cohort_hits": len(cohort_hits),
            "lock_sha256": rep.get("lock_sha256"),
        }
        if hasattr(self._lock, "log_access"):
            self._lock.log_access(
                accessor_id=str(accessor_id),
                cohort_id=str(cohort_id),
                status=status,
                allowed=allowed,
                details={"reason": reason, "prior_cohort_hits": len(cohort_hits)},
            )
        self.custody_dir.mkdir(parents=True, exist_ok=True)
        with self.access_log_path.open("a", encoding="utf-8") as fh:
            fh.write(dump_json_safe(event, indent=None))
        return {
            "status": status,
            "allowed": allowed,
            "reason": reason,
            "event": event,
            "lock_inspection": rep,
        }

    def record_execution(
        self,
        *,
        cohort_id: str,
        completed_job_ids: Sequence[str],
        evidence_sha256: str,
        evaluated_checkpoints: Mapping[str, str],
        cold_rescore_verified: bool,
        panel_id: str = "sealed_confirm_v1",
        report_sha256: str | None = None,
        accessor_id: str = "gauntlet_runner",
    ) -> dict[str, Any]:
        """Record verifiable confirmation execution evidence so unlock alone cannot mark confirmation complete."""
        if not cold_rescore_verified or not evidence_sha256:
            raise ValueError("Confirmation execution cannot be recorded without verified cold rescore and evidence SHA-256")
        if hasattr(self._lock, "record_confirmation_execution"):
            return dict(
                self._lock.record_confirmation_execution(
                    completed_job_ids=list(completed_job_ids),
                    confirmation_evidence_sha256=evidence_sha256,
                    evaluated_checkpoints=dict(evaluated_checkpoints),
                    cold_rescore_verified=bool(cold_rescore_verified),
                    panel_id=str(panel_id),
                    report_sha256=report_sha256,
                    accessor_id=str(accessor_id),
                    cohort_id=str(cohort_id),
                )
            )
        receipt = {
            "schema": "gauntlet-confirmation-execution-v2",
            "cohort_id": str(cohort_id),
            "completed_job_ids": sorted(str(x) for x in completed_job_ids),
            "confirmation_evidence_sha256": str(evidence_sha256),
            "evaluated_checkpoints": dict(evaluated_checkpoints),
            "cold_rescore_verified": bool(cold_rescore_verified),
            "panel_id": str(panel_id),
            "report_sha256": report_sha256,
        }
        (self.custody_dir / f"CONFIRM_EXECUTION_{cohort_id}.json").write_text(
            dump_json_safe(receipt, indent=2), encoding="utf-8"
        )
        return receipt

    def _read_access_log(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if hasattr(self._lock, "read_access_log"):
            try:
                rows.extend(dict(r) for r in self._lock.read_access_log())
            except Exception:
                pass
        if self.access_log_path.is_file():
            for line in self.access_log_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows


def check_run_comparability(manifests: Sequence[Mapping[str, Any]]) -> tuple[bool, tuple[str, ...], dict[str, Any]]:
    """Verify whether multiple run manifests share an identical scientific instrument."""
    if len(manifests) < 2:
        return True, (), {}
    reasons: list[str] = []
    ref = manifests[0]
    ref_plan = ref.get("plan", {})
    ref_budget = ref_plan.get("budget", {})
    fp = {
        "gauntlet_version": ref.get("gauntlet_version"),
        "scorer_version": ref.get("scorer_version"),
        "profile": ref_budget.get("profile"),
        "panel_id": ref_plan.get("panel_id"),
        "panel_digest": ref_plan.get("panel_digest"),
        "rankable": ref_budget.get("rankable"),
    }
    if not fp["rankable"]:
        reasons.append(f"profile {fp['profile']!r} is marked non-rankable (triage only)")
    for idx, m in enumerate(manifests[1:], start=1):
        mp = m.get("plan", {})
        mb = mp.get("budget", {})
        rid = str(m.get("run_id", f"run-{idx}"))
        if m.get("gauntlet_version") != fp["gauntlet_version"]:
            reasons.append(f"{rid}: gauntlet_version {m.get('gauntlet_version')!r} != {fp['gauntlet_version']!r}")
        if m.get("scorer_version") != fp["scorer_version"]:
            reasons.append(f"{rid}: scorer_version {m.get('scorer_version')!r} != {fp['scorer_version']!r}")
        if mb.get("profile") != fp["profile"]:
            reasons.append(f"{rid}: profile {mb.get('profile')!r} != {fp['profile']!r}")
        if mp.get("panel_id") != fp["panel_id"] or mp.get("panel_digest") != fp["panel_digest"]:
            reasons.append(
                f"{rid}: panel ({mp.get('panel_id')}, {mp.get('panel_digest')}) != ({fp['panel_id']}, {fp['panel_digest']})"
            )
        if not mb.get("rankable", True):
            reasons.append(f"{rid}: profile {mb.get('profile')!r} is non-rankable")
    return len(reasons) == 0, tuple(reasons), fp
