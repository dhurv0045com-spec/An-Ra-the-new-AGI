"""Token-starvation / iso-token compute ledger and immutable live-calibrated budget lock."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .archives import win_long_path

TOKEN_COMPUTE_LEDGER_SCHEMA = "anra-planthir-token-compute-ledger-v1"
CALIBRATED_BUDGET_LOCK_SCHEMA = "anra-planthir-calibrated-budget-lock-v1"

HARDWARE_PEAK_TFLOPS: dict[str, float] = {
    "t4_fp16": 65.0,
    "t4_fp32": 8.1,
    "rtx4050_fp16": 36.0,
    "rtx4050_bf16": 36.0,
    "a100_bf16": 312.0,
    "tpu_v5e_chip_bf16": 197.0,
    "tpu_v5e_8_bf16": 1576.0,
}


def audit_token_starvation_and_compute_ledger(
    *,
    param_count: int,
    real_nonpad_tokens: int,
    padding_tokens: int = 0,
    supervised_tokens: int | None = None,
    wall_seconds: float | None = None,
    hardware_profile: str = "t4_fp16",
    arm_token_counts: Mapping[str, int] | None = None,
    min_tokens_per_param: float = 0.5,
    max_padding_waste: float = 0.25,
    min_supervision_density: float = 0.10,
    iso_token_tolerance: float = 0.05,
) -> dict[str, Any]:
    """Audit real non-pad tokens, padding waste, supervision density, 6ND FLOPs, MFU, and iso-token balance."""

    if isinstance(param_count, bool) or int(param_count) < 1:
        raise ValueError("param_count must be an integer >= 1")
    if isinstance(real_nonpad_tokens, bool) or int(real_nonpad_tokens) < 0:
        raise ValueError("real_nonpad_tokens must be an integer >= 0")
    if isinstance(padding_tokens, bool) or int(padding_tokens) < 0:
        raise ValueError("padding_tokens must be an integer >= 0")

    n_params = int(param_count)
    real_tok = int(real_nonpad_tokens)
    pad_tok = int(padding_tokens)
    total_tok = real_tok + pad_tok
    pad_waste = float(pad_tok) / float(max(1, total_tok))

    sup_tok = int(supervised_tokens) if supervised_tokens is not None else None
    if sup_tok is not None and sup_tok < 0:
        raise ValueError("supervised_tokens must be >= 0")
    sup_density = float(sup_tok) / float(max(1, real_tok)) if sup_tok is not None else None

    tok_per_param = float(real_tok) / float(n_params)
    chinchilla_ratio = float(real_tok) / (20.0 * float(n_params))
    flops_6nd = 6.0 * float(n_params) * float(real_tok)

    hw_key = str(hardware_profile).strip().lower()
    peak_tflops = HARDWARE_PEAK_TFLOPS.get(hw_key)
    eff_tok_s: float | None = None
    achieved_tflops: float | None = None
    mfu_pct: float | None = None
    if wall_seconds is not None and float(wall_seconds) > 0.0:
        ws = float(wall_seconds)
        eff_tok_s = float(real_tok) / ws
        achieved_tflops = (flops_6nd / ws) / 1e12
        if peak_tflops is not None and peak_tflops > 0.0:
            mfu_pct = 100.0 * (achieved_tflops / peak_tflops)

    defects: list[dict[str, Any]] = []
    if tok_per_param < float(min_tokens_per_param):
        defects.append(
            {
                "code": "TOKEN_STARVATION_SEVERE",
                "tokens_per_param": round(tok_per_param, 6),
                "min_tokens_per_param": float(min_tokens_per_param),
                "chinchilla_ratio": round(chinchilla_ratio, 6),
                "detail": (
                    f"tokens_per_param={tok_per_param:.4f} < min_tokens_per_param={min_tokens_per_param:.4f} "
                    f"(chinchilla_ratio={chinchilla_ratio:.5f})"
                ),
            }
        )
    if pad_waste > float(max_padding_waste):
        defects.append(
            {
                "code": "EXCESSIVE_PADDING_WASTE",
                "padding_waste_frac": round(pad_waste, 6),
                "max_padding_waste": float(max_padding_waste),
                "detail": (
                    f"padding_waste_frac={pad_waste:.4f} > max_padding_waste={max_padding_waste:.4f}; "
                    "pack sequences instead of padding"
                ),
            }
        )
    if sup_density is not None and sup_density < float(min_supervision_density):
        defects.append(
            {
                "code": "LOW_SUPERVISION_DENSITY",
                "supervised_density": round(sup_density, 6),
                "min_supervision_density": float(min_supervision_density),
                "detail": (
                    f"supervised_density={sup_density:.4f} < min_supervision_density={min_supervision_density:.4f}"
                ),
            }
        )
    if arm_token_counts is not None and len(arm_token_counts) >= 2:
        vals = {str(k): int(v) for k, v in arm_token_counts.items()}
        max_v = max(vals.values())
        min_v = min(vals.values())
        skew = float(max_v - min_v) / float(max(1, max_v))
        if skew > float(iso_token_tolerance):
            defects.append(
                {
                    "code": "ISO_TOKEN_SKEW",
                    "arm_token_counts": vals,
                    "skew_frac": round(skew, 6),
                    "iso_token_tolerance": float(iso_token_tolerance),
                    "detail": (
                        f"arm token skew={skew:.4f} > tolerance={iso_token_tolerance:.4f}: {vals}"
                    ),
                }
            )

    passed = len(defects) == 0
    return {
        "schema": TOKEN_COMPUTE_LEDGER_SCHEMA,
        "passed": passed,
        "status": "COMPUTE_LEDGER_HEALTHY" if passed else "TOKEN_STARVATION_OR_WASTE_DETECTED",
        "param_count": n_params,
        "real_nonpad_tokens": real_tok,
        "padding_tokens": pad_tok,
        "total_tokens": total_tok,
        "padding_waste_frac": round(pad_waste, 6),
        "supervised_tokens": sup_tok,
        "supervised_density": round(sup_density, 6) if sup_density is not None else None,
        "tokens_per_param": round(tok_per_param, 6),
        "chinchilla_ratio": round(chinchilla_ratio, 8),
        "estimated_flops_6nd": flops_6nd,
        "wall_seconds": round(float(wall_seconds), 6) if wall_seconds is not None else None,
        "effective_tok_per_sec": round(eff_tok_s, 3) if eff_tok_s is not None else None,
        "hardware_profile": hw_key,
        "achieved_tflops": round(achieved_tflops, 4) if achieved_tflops is not None else None,
        "mfu_pct": round(mfu_pct, 4) if mfu_pct is not None else None,
        "defects": defects,
    }


def _canonical_lock_digest(payload_without_sha: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload_without_sha, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def calibrate_and_lock_budget(
    lock_path: Path | str,
    *,
    measure_step_fn: Callable[[int], float] | None = None,
    n_jobs: int,
    n_workers: int = 2,
    target_minutes: float = 150.0,
    hard_limit_minutes: float = 175.0,
    reserve_minutes: float = 20.0,
    stage_weights: Mapping[str, float] | None = None,
    initial_microbatch: int = 16,
    min_microbatch: int = 1,
    min_steps_per_stage: int = 1,
    max_total_steps_per_job: int | None = None,
) -> dict[str, Any]:
    """Calibrate throughput once with OOM microbatch halving and lock immutable stage_steps across resumes."""

    weights = dict(stage_weights) if stage_weights is not None else {"stage0": 1.0}
    if not weights:
        raise ValueError("stage_weights must be non-empty")
    norm_weights = {str(k): float(v) for k, v in weights.items()}
    if any(w <= 0.0 or not math.isfinite(w) for w in norm_weights.values()):
        raise ValueError("all stage_weights must be finite positive floats")
    if isinstance(n_jobs, bool) or int(n_jobs) < 1:
        raise ValueError("n_jobs must be >= 1")
    if isinstance(n_workers, bool) or int(n_workers) < 1:
        raise ValueError("n_workers must be >= 1")

    target_path = Path(lock_path)
    lp = win_long_path(target_path)

    # Resumed runs NEVER recalibrate the locked update budget.
    if lp.is_file():
        saved = json.loads(lp.read_text(encoding="utf-8"))
        recorded_sha = str(saved.get("lock_sha256") or "")
        body = {k: v for k, v in saved.items() if k != "lock_sha256"}
        expected_sha = _canonical_lock_digest(body)
        if not recorded_sha or recorded_sha != expected_sha:
            raise ValueError(
                f"BUDGET_LOCK_TAMPERED: lock_sha256 mismatch in {target_path} "
                f"(recorded={recorded_sha!r}, expected={expected_sha!r})"
            )
        if int(saved.get("n_jobs", -1)) != int(n_jobs) or sorted(
            (saved.get("stage_steps") or {}).keys()
        ) != sorted(norm_weights.keys()):
            raise ValueError(
                f"BUDGET_LOCK_MISMATCH: lock n_jobs/stages ({saved.get('n_jobs')}, "
                f"{sorted((saved.get('stage_steps') or {}).keys())}) != requested "
                f"({int(n_jobs)}, {sorted(norm_weights.keys())})"
            )
        return {**saved, "locked_reused": True, "lock_path": str(target_path)}

    if measure_step_fn is None:
        raise ValueError("measure_step_fn is required when creating a new budget lock")

    cur_micro = int(initial_microbatch)
    min_micro = max(1, int(min_microbatch))
    oom_halvings = 0
    sec_per_step: float | None = None
    while True:
        try:
            measured = float(measure_step_fn(cur_micro))
            if not math.isfinite(measured) or measured <= 0.0:
                raise ValueError(f"measure_step_fn({cur_micro}) returned invalid sec_per_step={measured!r}")
            sec_per_step = measured
            break
        except MemoryError as exc:
            if cur_micro <= min_micro:
                raise RuntimeError(f"OOM_AT_MIN_MICROBATCH: failed at microbatch={cur_micro}") from exc
            cur_micro = max(min_micro, cur_micro // 2)
            oom_halvings += 1
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if cur_micro <= min_micro:
                raise RuntimeError(f"OOM_AT_MIN_MICROBATCH: failed at microbatch={cur_micro}") from exc
            cur_micro = max(min_micro, cur_micro // 2)
            oom_halvings += 1

    assert sec_per_step is not None
    cells_per_worker = math.ceil(int(n_jobs) / max(1, int(n_workers)))
    usable_s = max(60.0, (float(target_minutes) - float(reserve_minutes)) * 60.0)
    raw_max_steps = int(usable_s / max(1e-9, float(cells_per_worker) * sec_per_step))
    floor_total = int(min_steps_per_stage) * len(norm_weights)
    total_steps = max(floor_total, raw_max_steps)
    if max_total_steps_per_job is not None:
        total_steps = max(floor_total, min(total_steps, int(max_total_steps_per_job)))

    weight_sum = sum(norm_weights.values())
    stage_steps: dict[str, int] = {}
    remaining = total_steps
    ordered_keys = list(norm_weights.keys())
    for idx, k in enumerate(ordered_keys):
        if idx == len(ordered_keys) - 1:
            stage_steps[k] = max(int(min_steps_per_stage), remaining)
        else:
            share = round(total_steps * (norm_weights[k] / weight_sum))
            min_rem = int(min_steps_per_stage) * (len(ordered_keys) - idx - 1)
            clamped = max(int(min_steps_per_stage), min(share, remaining - min_rem))
            stage_steps[k] = clamped
            remaining -= clamped

    actual_total_steps = sum(stage_steps.values())
    projected_minutes = (float(actual_total_steps) * float(cells_per_worker) * sec_per_step) / 60.0

    body = {
        "schema": CALIBRATED_BUDGET_LOCK_SCHEMA,
        "n_jobs": int(n_jobs),
        "n_workers": int(n_workers),
        "cells_per_worker": cells_per_worker,
        "target_minutes": float(target_minutes),
        "hard_limit_minutes": float(hard_limit_minutes),
        "reserve_minutes": float(reserve_minutes),
        "calibrated_microbatch": cur_micro,
        "initial_microbatch": int(initial_microbatch),
        "oom_halvings": oom_halvings,
        "seconds_per_step": round(sec_per_step, 8),
        "stage_weights": norm_weights,
        "stage_steps": stage_steps,
        "total_steps_per_job": actual_total_steps,
        "projected_minutes": round(projected_minutes, 4),
        "within_hard_limit": projected_minutes <= float(hard_limit_minutes),
    }
    lock_sha = _canonical_lock_digest(body)
    payload = {**body, "lock_sha256": lock_sha}

    lp.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = win_long_path(target_path.with_suffix(target_path.suffix + ".tmp"))
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(lp)

    return {**payload, "locked_reused": False, "lock_path": str(target_path)}


__all__ = [
    "CALIBRATED_BUDGET_LOCK_SCHEMA",
    "HARDWARE_PEAK_TFLOPS",
    "TOKEN_COMPUTE_LEDGER_SCHEMA",
    "audit_token_starvation_and_compute_ledger",
    "calibrate_and_lock_budget",
]
