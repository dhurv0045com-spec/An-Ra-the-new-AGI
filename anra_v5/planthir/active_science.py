"""Active-experimentation, continual-episode, post-selection, LaptopGuard, and deterministic-audit helpers."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Self

import torch

ACTIVE_CHUNK_PARITY_SCHEMA = "anra-planthir-active-chunk-parity-v1"
DISJOINT_ACTIVE_SPLITS_SCHEMA = "anra-planthir-disjoint-active-splits-v1"
POST_SELECTION_AUDIT_SCHEMA = "anra-planthir-post-selection-audit-v1"
LAPTOP_GUARD_SCHEMA = "anra-planthir-laptop-guard-v1"
DETERMINISTIC_AUDIT_SCHEMA = "anra-planthir-deterministic-audit-v1"


class ContinualEpisodeLedger:
    """Record continual-learning episodes with chunk schedules, memory recall, and matched-schedule parity."""

    def __init__(self, campaign_id: str) -> None:
        self.campaign_id = str(campaign_id)
        self.episodes: list[dict[str, Any]] = []

    def record_episode(
        self,
        episode_id: str,
        *,
        arm_id: str,
        chunk_sizes: Sequence[int],
        recalled_memory: bool = False,
        score: float | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        sizes = [int(c) for c in chunk_sizes]
        if not sizes or any(c <= 0 for c in sizes):
            raise ValueError(f"chunk_sizes must be non-empty positive integers; got {sizes!r}")
        rec = {
            "episode_id": str(episode_id),
            "arm_id": str(arm_id),
            "chunk_sizes": sizes,
            "total_queries": sum(sizes),
            "recalled_memory": bool(recalled_memory),
            "score": float(score) if score is not None else None,
            "extra": dict(extra or {}),
        }
        self.episodes.append(rec)
        return rec

    def audit_schedule_parity(self) -> dict[str, Any]:
        by_arm: dict[str, list[tuple[int, ...]]] = {}
        for ep in self.episodes:
            by_arm.setdefault(ep["arm_id"], []).append(tuple(ep["chunk_sizes"]))
        canonical: dict[str, Sequence[int]] = {}
        defects: list[dict[str, Any]] = []
        for aid, scheds in sorted(by_arm.items()):
            uniq = sorted(set(scheds))
            if len(uniq) > 1:
                defects.append(
                    {
                        "code": "INTRA_ARM_CHUNK_SCHEDULE_DRIFT",
                        "arm_id": aid,
                        "schedules": [list(u) for u in uniq],
                    }
                )
            canonical[aid] = list(uniq[0])
        cross = audit_active_chunk_schedule_parity(canonical)
        defects.extend(cross["defects"])
        passed = len(defects) == 0
        return {
            "schema": ACTIVE_CHUNK_PARITY_SCHEMA,
            "passed": passed,
            "status": "CHUNK_SCHEDULE_MATCHED" if passed else "CHUNK_SCHEDULE_MISMATCH",
            "campaign_id": self.campaign_id,
            "episode_count": len(self.episodes),
            "memory_recall_count": sum(1 for ep in self.episodes if ep["recalled_memory"]),
            "arm_schedules": {k: list(v) for k, v in canonical.items()},
            "defects": defects,
        }


def audit_active_chunk_schedule_parity(
    arm_schedules: Mapping[str, Sequence[int]],
) -> dict[str, Any]:
    """Fail closed when matched active/continual arms use different chunk schedules (e.g. (16, 16) vs (32,))."""

    norm = {str(k): tuple(int(x) for x in v) for k, v in arm_schedules.items()}
    distinct = sorted(set(norm.values()))
    defects: list[dict[str, Any]] = []
    if len(distinct) > 1:
        defects.append(
            {
                "code": "CHUNK_SCHEDULE_MISMATCH",
                "arm_schedules": {k: list(v) for k, v in norm.items()},
                "detail": (
                    "matched active/continual arms differ in query chunk schedule; "
                    f"observed { {k: list(v) for k, v in norm.items()} }"
                ),
            }
        )
    passed = len(defects) == 0
    return {
        "schema": ACTIVE_CHUNK_PARITY_SCHEMA,
        "passed": passed,
        "status": "CHUNK_SCHEDULE_MATCHED" if passed else "CHUNK_SCHEDULE_MISMATCH",
        "arm_schedules": {k: list(v) for k, v in norm.items()},
        "defects": defects,
    }


def audit_disjoint_active_splits(
    train_ids: Sequence[Any],
    active_query_ids: Sequence[Any],
    eval_ids: Sequence[Any],
) -> dict[str, Any]:
    """DisjointSplitCustody: assert train ∩ active_queries ∩ eval == ∅."""

    s_train = {str(x) for x in train_ids}
    s_query = {str(x) for x in active_query_ids}
    s_eval = {str(x) for x in eval_ids}

    pairs = (
        ("train_vs_active_queries", sorted(s_train & s_query)),
        ("train_vs_eval", sorted(s_train & s_eval)),
        ("active_queries_vs_eval", sorted(s_query & s_eval)),
    )
    overlaps: dict[str, dict[str, Any]] = {}
    defects: list[dict[str, Any]] = []
    for label, shared in pairs:
        overlaps[label] = {"count": len(shared), "sample": shared[:20]}
        if shared:
            defects.append(
                {
                    "code": "ACTIVE_SPLIT_OVERLAP",
                    "pair": label,
                    "overlap_count": len(shared),
                    "sample": shared[:20],
                    "detail": f"split overlap detected for {label}: {len(shared)} shared IDs",
                }
            )
    passed = len(defects) == 0
    return {
        "schema": DISJOINT_ACTIVE_SPLITS_SCHEMA,
        "passed": passed,
        "status": "SPLITS_DISJOINT" if passed else "ACTIVE_SPLIT_OVERLAP",
        "counts": {
            "train": len(s_train),
            "active_queries": len(s_query),
            "eval": len(s_eval),
        },
        "overlaps": overlaps,
        "defects": defects,
    }


def audit_post_selection_double_dipping(
    selection_ids: Sequence[Any],
    inference_ids: Sequence[Any],
    *,
    total_candidates: int | None = None,
    selected_count: int | None = None,
    empirical_null_weight: float | None = None,
    min_null_weight: float = 0.50,
) -> dict[str, Any]:
    """PostSelectionAudit: catch selection/inference overlap and null-calibration collapse (DIA-78)."""

    s_sel = {str(x) for x in selection_ids}
    s_inf = {str(x) for x in inference_ids}
    overlap = sorted(s_sel & s_inf)

    multiplicity_factor: float | None = None
    if total_candidates is not None and selected_count is not None and int(selected_count) > 0:
        multiplicity_factor = round(float(total_candidates) / float(selected_count), 4)

    defects: list[dict[str, Any]] = []
    warnings_list: list[str] = []
    if overlap:
        defects.append(
            {
                "code": "POST_SELECTION_DOUBLE_DIPPING",
                "overlap_count": len(overlap),
                "sample": overlap[:20],
                "detail": (
                    f"{len(overlap)} IDs appear in both feature-selection and downstream inference sets; "
                    "use split-sample confirmation to avoid double-dipping bias"
                ),
            }
        )
    if empirical_null_weight is not None and float(empirical_null_weight) < float(min_null_weight):
        defects.append(
            {
                "code": "NULL_CALIBRATION_COLLAPSE",
                "empirical_null_weight": float(empirical_null_weight),
                "min_null_weight": float(min_null_weight),
                "detail": (
                    f"empirical null calibration weight {float(empirical_null_weight):.4f} < "
                    f"min_null_weight {float(min_null_weight):.4f}"
                ),
            }
        )
    if multiplicity_factor is not None and multiplicity_factor >= 2.0:
        warnings_list.append(
            f"HIGH_SELECTION_MULTIPLICITY: factor={multiplicity_factor}x; apply width-adjusted prior or held-out confirmation."
        )

    passed = len(defects) == 0
    return {
        "schema": POST_SELECTION_AUDIT_SCHEMA,
        "passed": passed,
        "status": "POST_SELECTION_CLEAN" if passed else "POST_SELECTION_BIAS_DETECTED",
        "selection_count": len(s_sel),
        "inference_count": len(s_inf),
        "overlap_count": len(overlap),
        "multiplicity_factor": multiplicity_factor,
        "empirical_null_weight": float(empirical_null_weight) if empirical_null_weight is not None else None,
        "min_null_weight": float(min_null_weight),
        "warnings": warnings_list,
        "defects": defects,
    }


def _query_nvidia_smi() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"gpu_available": False, "gpus": []}
        gpus: list[dict[str, Any]] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append(
                    {
                        "name": parts[0],
                        "temp_c": float(parts[1]),
                        "mem_used_mb": float(parts[2]),
                        "mem_total_mb": float(parts[3]),
                    }
                )
        return {"gpu_available": bool(gpus), "gpus": gpus}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"gpu_available": False, "gpus": []}


class LaptopGuard:
    """Bounded local laptop guard capping CPU threads, VRAM fraction, and GPU thermal ceiling."""

    def __init__(
        self,
        *,
        cpu_threads: int = 1,
        max_temp_c: float = 82.0,
        vram_fraction: float | None = None,
        gpu_query_fn: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        self.cpu_threads = max(1, int(cpu_threads))
        self.max_temp_c = float(max_temp_c)
        self.vram_fraction = float(vram_fraction) if vram_fraction is not None else None
        self._gpu_query_fn = gpu_query_fn or _query_nvidia_smi
        self._prev_env: dict[str, str | None] = {}
        self.gpu_before: dict[str, Any] = {}
        self.gpu_after: dict[str, Any] = {}
        self.peak_vram_mb: float | None = None
        self.thermal_aborted: bool = False

    def _check_thermal(self, snap: Mapping[str, Any]) -> None:
        for gpu in snap.get("gpus") or ():
            temp = float(gpu.get("temp_c", 0.0))
            if temp > self.max_temp_c:
                self.thermal_aborted = True
                raise RuntimeError(
                    f"LAPTOP_THERMAL_ABORT: GPU {gpu.get('name')!r} at {temp:.1f}C > limit {self.max_temp_c:.1f}C"
                )

    def __enter__(self) -> Self:
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            self._prev_env[key] = os.environ.get(key)
            os.environ[key] = str(self.cpu_threads)
        self.gpu_before = dict(self._gpu_query_fn())
        self._check_thermal(self.gpu_before)
        if torch.cuda.is_available():
            with suppress(RuntimeError):
                torch.cuda.reset_peak_memory_stats()
                if self.vram_fraction is not None:
                    torch.cuda.set_per_process_memory_fraction(self.vram_fraction)
        return self

    def check_thermal_now(self) -> dict[str, Any]:
        snap = dict(self._gpu_query_fn())
        self._check_thermal(snap)
        return snap

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if torch.cuda.is_available():
            with suppress(RuntimeError):
                self.peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 3)
        self.gpu_after = dict(self._gpu_query_fn())
        if self.peak_vram_mb is None and self.gpu_after.get("gpus"):
            self.peak_vram_mb = max(float(g.get("mem_used_mb", 0.0)) for g in self.gpu_after["gpus"])
        for key, prev in self._prev_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev

    def telemetry(self) -> dict[str, Any]:
        return {
            "schema": LAPTOP_GUARD_SCHEMA,
            "cpu_threads": self.cpu_threads,
            "max_temp_c": self.max_temp_c,
            "vram_fraction": self.vram_fraction,
            "gpu_before": self.gpu_before,
            "gpu_after": self.gpu_after,
            "peak_vram_mb": self.peak_vram_mb,
            "thermal_aborted": self.thermal_aborted,
        }


def _canonical_bytes(obj: Any) -> bytes:
    if isinstance(obj, bytes):
        return obj
    if isinstance(obj, str):
        return obj.encode("utf-8")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def verify_deterministic_audit(
    audit_fn_or_cmd: Callable[[], Any] | Sequence[str],
    *,
    output_path: Path | str | None = None,
    cwd: Path | str | None = None,
) -> dict[str, Any]:
    """Run an audit callable or CLI command twice and assert byte-identical SHA-256 output."""

    digests: list[str] = []
    sizes: list[int] = []
    for _ in range(2):
        if callable(audit_fn_or_cmd):
            raw = audit_fn_or_cmd()
            payload = (
                Path(output_path).read_bytes()
                if output_path is not None and raw is None
                else _canonical_bytes(raw)
            )
        else:
            cmd = [str(x) for x in audit_fn_or_cmd]
            proc = subprocess.run(
                cmd,
                cwd=str(cwd) if cwd is not None else None,
                capture_output=True,
                check=True,
            )
            if output_path is not None:
                payload = Path(output_path).read_bytes()
            else:
                payload = proc.stdout
        digests.append(hashlib.sha256(payload).hexdigest())
        sizes.append(len(payload))

    passed = digests[0] == digests[1]
    return {
        "schema": DETERMINISTIC_AUDIT_SCHEMA,
        "passed": passed,
        "status": "DETERMINISTIC_VERIFIED" if passed else "NONDETERMINISTIC_AUDIT_OUTPUT",
        "sha256_run1": digests[0],
        "sha256_run2": digests[1],
        "size_bytes_run1": sizes[0],
        "size_bytes_run2": sizes[1],
        "defects": (
            []
            if passed
            else [
                {
                    "code": "NONDETERMINISTIC_AUDIT_OUTPUT",
                    "sha256_run1": digests[0],
                    "sha256_run2": digests[1],
                }
            ]
        ),
    }


__all__ = [
    "ACTIVE_CHUNK_PARITY_SCHEMA",
    "DETERMINISTIC_AUDIT_SCHEMA",
    "DISJOINT_ACTIVE_SPLITS_SCHEMA",
    "LAPTOP_GUARD_SCHEMA",
    "POST_SELECTION_AUDIT_SCHEMA",
    "ContinualEpisodeLedger",
    "LaptopGuard",
    "audit_active_chunk_schedule_parity",
    "audit_disjoint_active_splits",
    "audit_post_selection_double_dipping",
    "verify_deterministic_audit",
]
