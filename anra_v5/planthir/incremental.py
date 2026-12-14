"""Incremental invalidation graphs, measured remaining-update wave planning, and next-step recovery parity."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

INCREMENTAL_INVALIDATION_SCHEMA = "anra-planthir-incremental-invalidation-v1"
WAVE_ADMISSION_SCHEMA = "anra-planthir-remaining-wave-plan-v1"
RECOVERY_PARITY_SCHEMA = "anra-planthir-recovery-next-step-parity-v1"
STATE_PROVIDER_REGISTRY_SCHEMA = "anra-planthir-state-provider-bundle-v1"

_FACTOR_KEYS: tuple[str, ...] = (
    "report_wording_digest",
    "exploratory_slice_digest",
    "scorer_version",
    "prompt_or_decoder_digest",
    "architecture_or_loss_digest",
    "training_data_digest",
    "unseen_world_split_digest",
    "exposure_boundary",
)


def compute_incremental_invalidation(
    prev_manifest: Mapping[str, Any],
    next_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Determine exact reusable vs invalidated artifacts across immutable factor digests."""

    changed = [
        k for k in _FACTOR_KEYS if prev_manifest.get(k) != next_manifest.get(k)
    ]

    invalidated: set[str] = set()
    reusable: set[str] = {"raw_predictions", "frozen_weights", "slice_summaries", "scores", "rendered_report", "optimizer_trajectory"}
    cache_reuse_forbidden = False
    trajectory_resume_allowed = True

    if "exposure_boundary" in changed or "unseen_world_split_digest" in changed:
        cache_reuse_forbidden = True
        invalidated.update({"raw_predictions", "scores", "slice_summaries", "rendered_report"})

    if "architecture_or_loss_digest" in changed or "training_data_digest" in changed:
        trajectory_resume_allowed = False
        invalidated.update(
            {
                "optimizer_trajectory",
                "frozen_weights",
                "raw_predictions",
                "scores",
                "slice_summaries",
                "rendered_report",
            }
        )

    if "prompt_or_decoder_digest" in changed:
        invalidated.update({"raw_predictions", "scores", "slice_summaries", "rendered_report"})

    if "scorer_version" in changed:
        invalidated.update({"scores", "slice_summaries", "rendered_report"})

    if "exploratory_slice_digest" in changed:
        invalidated.update({"slice_summaries", "rendered_report"})

    if "report_wording_digest" in changed:
        invalidated.add("rendered_report")

    reusable -= invalidated
    return {
        "schema": INCREMENTAL_INVALIDATION_SCHEMA,
        "changed_factors": changed,
        "invalidated_stages": sorted(invalidated),
        "reusable_artifacts": sorted(reusable),
        "cache_reuse_forbidden": cache_reuse_forbidden,
        "trajectory_resume_allowed": trajectory_resume_allowed,
        "unchanged_comparators_reusable": (not cache_reuse_forbidden)
        and ("training_data_digest" not in changed)
        and ("scorer_version" not in changed)
        and ("prompt_or_decoder_digest" not in changed),
    }


def plan_remaining_updates_wave(
    jobs: Sequence[Mapping[str, Any]],
    *,
    observed_sec_per_update: float,
    remaining_wall_seconds: float,
    free_disk_bytes: int,
    working_reserve_bytes: int,
    export_reserve_bytes: int,
    num_lanes: int = 2,
    per_job_disk_bytes: int = 0,
    min_resumable_slice_updates: int = 1,
) -> dict[str, Any]:
    """Admit full or final resumable remaining-update slices from measured throughput and two disk reserves."""

    sec_upd = float(observed_sec_per_update)
    if sec_upd <= 0.0:
        raise ValueError("observed_sec_per_update must be > 0")
    lanes = max(1, int(num_lanes))
    wall_budget_per_lane = max(0.0, float(remaining_wall_seconds))
    total_reserve = max(0, int(working_reserve_bytes)) + max(0, int(export_reserve_bytes))
    available_disk = max(0, int(free_disk_bytes) - total_reserve)

    admitted: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    lane_loads = [0.0 for _ in range(lanes)]
    disk_used = 0

    for idx, j in enumerate(jobs):
        jid = str(j.get("job_id", f"job_{idx}"))
        target = int(j.get("target_updates", 0))
        completed = int(j.get("completed_updates", 0))
        remaining = max(0, target - completed)
        if remaining == 0:
            admitted.append(
                {
                    "job_id": jid,
                    "status": "ALREADY_COMPLETE",
                    "lane": None,
                    "admitted_updates": 0,
                    "remaining_after_wave": 0,
                    "registered_target_updates": target,
                }
            )
            continue

        job_disk = int(j.get("disk_bytes", per_job_disk_bytes) or 0)
        if disk_used + job_disk > available_disk:
            deferred.append(
                {
                    "job_id": jid,
                    "reason": "DISK_RESERVE_EXHAUSTED",
                    "remaining_updates": remaining,
                    "registered_target_updates": target,
                }
            )
            continue

        lane_idx = min(range(lanes), key=lambda i: lane_loads[i])
        lane_free_s = max(0.0, wall_budget_per_lane - lane_loads[lane_idx])
        max_upd = int(math.floor(lane_free_s / sec_upd))
        if max_upd < int(min_resumable_slice_updates):
            deferred.append(
                {
                    "job_id": jid,
                    "reason": "WALL_BUDGET_EXHAUSTED",
                    "remaining_updates": remaining,
                    "registered_target_updates": target,
                }
            )
            continue

        slice_upd = min(remaining, max_upd)
        est_s = float(slice_upd) * sec_upd
        lane_loads[lane_idx] += est_s
        disk_used += job_disk
        admitted.append(
            {
                "job_id": jid,
                "status": "ADMITTED_FULL" if slice_upd == remaining else "ADMITTED_RESUMABLE_SLICE",
                "lane": lane_idx,
                "admitted_updates": slice_upd,
                "remaining_after_wave": remaining - slice_upd,
                "estimated_seconds": round(est_s, 3),
                "registered_target_updates": target,  # never mutated!
            }
        )

    return {
        "schema": WAVE_ADMISSION_SCHEMA,
        "observed_sec_per_update": sec_upd,
        "num_lanes": lanes,
        "available_disk_after_reserves_bytes": available_disk,
        "working_reserve_bytes": int(working_reserve_bytes),
        "export_reserve_bytes": int(export_reserve_bytes),
        "lane_estimated_seconds": [round(x, 3) for x in lane_loads],
        "admitted_jobs": admitted,
        "deferred_jobs": deferred,
    }


def verify_recovery_next_step_parity(
    build_state_fn: Callable[[], Any],
    step_fn: Callable[[Any], Mapping[str, Any]],
    save_fn: Callable[[Any, Path], Any],
    load_fn: Callable[[Path], Any],
    work_dir: Path | str,
    *,
    loss_atol: float = 1e-6,
) -> dict[str, Any]:
    """Prove checkpoint recovery repeats the next optimizer step cleanly (weights, loss, cursor, scaler, RNG, optimizer)."""

    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = root / "recovery_probe_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save exact state at step t BEFORE stepping reference t -> t+1
    state_ref = build_state_fn()
    save_fn(state_ref, ckpt_dir)

    ref_step = dict(step_fn(state_ref))
    restored_state = load_fn(ckpt_dir)
    res_step = dict(step_fn(restored_state))

    mismatches: list[str] = []
    if ref_step.get("weight_sha256") != res_step.get("weight_sha256"):
        mismatches.append("WEIGHT_SHA256_MISMATCH")
    if abs(float(ref_step.get("loss", 0.0)) - float(res_step.get("loss", 0.0))) > float(loss_atol):
        mismatches.append("NEXT_STEP_LOSS_MISMATCH")
    for field_name, code in (
        ("stream_cursor", "STREAM_CURSOR_MISMATCH"),
        ("scaler_state_digest", "SCALER_STATE_MISMATCH"),
        ("rng_state_digest", "RNG_STATE_MISMATCH"),
        ("optimizer_state_digest", "OPTIMIZER_STATE_MISMATCH"),
    ):
        if ref_step.get(field_name) != res_step.get(field_name):
            mismatches.append(code)

    return {
        "schema": RECOVERY_PARITY_SCHEMA,
        "passed": len(mismatches) == 0,
        "mismatches": mismatches,
        "reference_step": {k: ref_step.get(k) for k in ("weight_sha256", "loss", "stream_cursor", "scaler_state_digest", "rng_state_digest", "optimizer_state_digest")},
        "restored_step": {k: res_step.get(k) for k in ("weight_sha256", "loss", "stream_cursor", "scaler_state_digest", "rng_state_digest", "optimizer_state_digest")},
    }


class StateProviderRegistry:
    """Extensible registry allowing experiments to persist and restore custom state (e.g. episodic memory, cursors) natively."""

    def __init__(self) -> None:
        self._providers: dict[str, tuple[Callable[[Any], Any], Callable[[Any, Any], None]]] = {}

    def register(
        self,
        name: str,
        capture_fn: Callable[[Any], Any],
        restore_fn: Callable[[Any, Any], None],
    ) -> None:
        key = str(name).strip()
        if not key:
            raise ValueError("State provider name must be non-empty")
        self._providers[key] = (capture_fn, restore_fn)

    def registered_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._providers))

    def capture_all(self, subject: Any) -> dict[str, Any]:
        return {name: cap(subject) for name, (cap, _) in sorted(self._providers.items())}

    def restore_all(self, subject: Any, payload: Mapping[str, Any]) -> None:
        for name, (_, res) in sorted(self._providers.items()):
            if name not in payload:
                raise KeyError(f"MISSING_REGISTERED_STATE_PROVIDER:{name}")
            res(subject, payload[name])


def save_checkpoint_with_providers(
    ckpt_dir: Path | str,
    model_state: Mapping[str, Any],
    *,
    subject: Any = None,
    providers: StateProviderRegistry | None = None,
) -> Path:
    """Save core model/trainer state alongside all named registered provider states into ckpt_dir/state_bundle.json."""

    d = Path(ckpt_dir)
    d.mkdir(parents=True, exist_ok=True)
    bundle = {
        "schema": STATE_PROVIDER_REGISTRY_SCHEMA,
        "core_state": dict(model_state),
        "provider_states": providers.capture_all(subject) if providers is not None else {},
    }
    target = d / "state_bundle.json"
    target.write_text(json.dumps(bundle, sort_keys=True, indent=2), encoding="utf-8")
    return target


def restore_checkpoint_with_providers(
    ckpt_dir: Path | str,
    *,
    subject: Any = None,
    providers: StateProviderRegistry | None = None,
) -> dict[str, Any]:
    """Load state_bundle.json and restore all named registered providers onto subject."""

    d = Path(ckpt_dir)
    bundle = json.loads((d / "state_bundle.json").read_text(encoding="utf-8"))
    if providers is not None:
        providers.restore_all(subject, bundle.get("provider_states", {}))
    return dict(bundle.get("core_state", {}))


__all__ = [
    "INCREMENTAL_INVALIDATION_SCHEMA",
    "RECOVERY_PARITY_SCHEMA",
    "STATE_PROVIDER_REGISTRY_SCHEMA",
    "StateProviderRegistry",
    "WAVE_ADMISSION_SCHEMA",
    "compute_incremental_invalidation",
    "plan_remaining_updates_wave",
    "restore_checkpoint_with_providers",
    "save_checkpoint_with_providers",
    "verify_recovery_next_step_parity",
]
