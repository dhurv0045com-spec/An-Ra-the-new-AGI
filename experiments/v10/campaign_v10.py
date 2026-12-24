"""Resumable dual-T4 campaign orchestrator for ELENDIL V10 · Briareus V4."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

from anra_v5.palantiri import (
    LifecycleState,
    V95_DEFAULT_CHUNK_BYTES,
    evaluate_campaign_completion,
    export_v95_bundles,
    reconstruct_campaign_from_exports,
    schedule_dual_t4_waves,
    verify_dispatch_multiset,
)
from experiments.v10 import V10_PROTOCOL_ID
from experiments.v10.registry_v10 import V10_WAVES, build_v10_wave_jobs
from experiments.v10.worker_v10 import run_v10_job

DEFAULT_SESSION_MINUTES = 480.0
MAX_ALLOWED_SESSION_MINUTES = 600.0
MIN_EXPORT_RESERVE_MINUTES = 25.0


def _wave_manifest(wave: str, source_commit: str, jobs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    proto_sha = hashlib.sha256(
        json.dumps({"wave": wave, "jobs": sorted(jobs)}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "schema": "anra-planthir-v95-manifest-v1",
        "protocol_id": V10_PROTOCOL_ID,
        "protocol_sha256": proto_sha,
        "source_commit": source_commit,
        "wave": wave,
        "jobs": [
            {
                "job_id": jid,
                "stage": wave,
                "wave": wave,
                "scale": spec["scale"],
                "seed": spec["seed"],
                "recipe_id": spec["recipe_id"],
                "requires_training": True,
                "estimated_seconds": float(spec["estimated_minutes_t4"]) * 60.0,
            }
            for jid, spec in sorted(jobs.items())
        ],
        "job_ids": sorted(jobs),
        "total_jobs": len(jobs),
        "legacy_s50_retraining": False,
    }


def _resolve_devices(device: str) -> list[str]:
    if device == "auto":
        if torch.cuda.is_available():
            return [f"cuda:{i}" for i in range(max(1, min(2, torch.cuda.device_count())))]
        return ["cpu"]
    if device == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        return ["cuda:0", "cuda:1"]
    return [device]


def _is_done_state(st: dict[str, Any]) -> bool:
    return (
        st.get("state") == LifecycleState.SCIENTIFICALLY_RESOLVED.value
        or (st.get("status") == "COMPLETE" and bool(st.get("cold_rescore_verified", False)))
    )


def _locate_resume_archive(wave: str, kaggle_input_root: str | Path | None, out_dir: Path) -> Path | None:
    expected_name = f"ELENDRIL_V10_{wave.upper()}_RESUME.zip"
    explicit = os.environ.get("V10_RESUME_INPUT", "").strip()
    if explicit:
        p = Path(explicit)
        if not p.is_file() or p.name != expected_name:
            raise ValueError(f"V10_RESUME_INPUT must point to existing {expected_name}, got {explicit!r}")
        return p
    local = out_dir / expected_name
    if local.is_file():
        return local
    if kaggle_input_root is not None:
        root = Path(kaggle_input_root)
        if root.exists():
            matches = sorted(root.rglob(expected_name))
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(f"Multiple {expected_name} files under {root}; set V10_RESUME_INPUT")
    return None


def _job_state_entry(res: dict[str, Any]) -> dict[str, Any]:
    if res["status"] == "COMPLETE" and res.get("cold_rescore_verified", False):
        state = LifecycleState.SCIENTIFICALLY_RESOLVED.value
        status = "COMPLETE"
    elif res["status"] == "COMPLETE":
        state = LifecycleState.COMPLETED_UNTESTED.value
        status = "TRAINING_COMPLETE_EVAL_INCOMPLETE"
    else:
        state = LifecycleState.ATTEMPTED.value
        status = "RUNNING_RESUMABLE"
    return {
        "state": state,
        "status": status,
        "updates_done": res["updates_done"],
        "planned_updates": res["planned_updates"],
        "param_count": res.get("param_count"),
        "width": res.get("width"),
        "cold_rescore_verified": bool(res.get("cold_rescore_verified", False)),
        "final_loss": res.get("final_loss"),
        "param_sha256": res.get("param_sha256"),
        "native_eval": res.get("native_eval"),
        "retention_probes": res.get("retention_probes"),
        "elapsed_seconds": res.get("elapsed_seconds"),
    }


def export_v10_bundles(
    *,
    out_dir: Path,
    wave: str,
    manifest: dict[str, Any],
    job_states: dict[str, dict[str, Any]],
    checkpoint_files: dict[str, Path],
) -> dict[str, Any]:
    prefix = f"ELENDRIL_V10_{wave.upper()}"
    completion = evaluate_campaign_completion(manifest, job_states)
    bundle = export_v95_bundles(
        out_dir,
        prefix=prefix,
        manifest=manifest,
        job_states=job_states,
        next_command=f"python -m experiments.v10.campaign_v10 --wave {wave}",
        checkpoint_files=checkpoint_files,
        chunk_bytes=V95_DEFAULT_CHUNK_BYTES,
    )
    final_status = {
        "schema": "elendil-v10-final-status-v1",
        "protocol_id": V10_PROTOCOL_ID,
        "wave": wave,
        "prefix": prefix,
        "completion": completion,
        "bundle": bundle,
    }
    (out_dir / "FINAL_STATUS.json").write_text(json.dumps(final_status, indent=2, default=str), encoding="utf-8")
    return final_status


def run_v10_wave(
    *,
    wave: str,
    source_commit: str,
    out_dir: str | Path,
    device: str = "auto",
    tiny: bool = False,
    pilot: bool = False,
    export_only: bool = False,
    session_minutes: float = DEFAULT_SESSION_MINUTES,
    export_reserve_minutes: float = MIN_EXPORT_RESERVE_MINUTES,
    kaggle_input_root: str | Path | None = None,
) -> dict[str, Any]:
    if wave not in V10_WAVES:
        raise ValueError(f"Unknown V10 wave: {wave!r}")
    if not (0 < session_minutes <= MAX_ALLOWED_SESSION_MINUTES):
        raise ValueError(f"session_minutes must be in (0, {MAX_ALLOWED_SESSION_MINUTES}]")
    if export_reserve_minutes < MIN_EXPORT_RESERVE_MINUTES:
        raise ValueError(f"export_reserve_minutes must be >= {MIN_EXPORT_RESERVE_MINUTES}")

    usable_minutes = session_minutes - export_reserve_minutes
    if usable_minutes <= 0:
        raise ValueError("No usable training time after export reserve")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    jobs = build_v10_wave_jobs(wave, tiny=tiny)
    if pilot:
        jobs = dict(list(sorted(jobs.items()))[:2])
    manifest = _wave_manifest(wave, source_commit, jobs)

    job_states: dict[str, dict[str, Any]] = {}
    resume_map: dict[str, str] = {}
    ckpt_files: dict[str, Path] = {}

    resume_zip = _locate_resume_archive(wave, kaggle_input_root, out_path)
    if resume_zip is not None:
        with tempfile.TemporaryDirectory(prefix="v10-recon-") as td:
            recon = reconstruct_campaign_from_exports(resume_zip, extract_dir=Path(td))
            if not recon.get("verified", False):
                raise ValueError(f"Resume archive failed verification: {resume_zip}")
            states_file = Path(td) / "resume" / "job_states.json"
            if states_file.is_file():
                saved = json.loads(states_file.read_text(encoding="utf-8"))
                for jid, st in saved.items():
                    if _is_done_state(st):
                        job_states[jid] = dict(st)
                    else:
                        ck_src = Path(td) / "resume" / "checkpoints" / jid / "exact_resume.pt"
                        if ck_src.is_file():
                            ck_dst = out_path / "jobs" / jid / "exact_resume.pt"
                            ck_dst.parent.mkdir(parents=True, exist_ok=True)
                            ck_dst.write_bytes(ck_src.read_bytes())
                            resume_map[jid] = str(ck_dst)

    if export_only:
        return export_v10_bundles(
            out_dir=out_path, wave=wave, manifest=manifest, job_states=job_states, checkpoint_files=ckpt_files
        )

    pending_ids = [jid for jid in sorted(jobs) if jid not in job_states]
    schedule_jobs = [j for j in manifest["jobs"] if j["job_id"] in pending_ids]
    devices = _resolve_devices(device)
    formatted_cmds = [
        (jid, ["python", "-B", "-m", "experiments.v10.worker_v10", "--job-id", jid])
        for jid in pending_ids
    ]
    dispatch_check = verify_dispatch_multiset(pending_ids, formatted_cmds)
    if not dispatch_check.get("matched", True):
        raise RuntimeError(f"Dispatch multiset mismatch: {dispatch_check}")
    plan = schedule_dual_t4_waves(
        schedule_jobs,
        num_workers=max(1, len(devices)) if devices != ["cpu"] else 2,
        strategy="lpt",
        deadline_seconds=session_minutes * 60.0,
        export_reserve_seconds=export_reserve_minutes * 60.0,
        target_accelerator="cuda" if any(d.startswith("cuda") for d in devices) else "cpu",
    )
    deadline = time.time() + usable_minutes * 60.0

    def _run_lane(dev_name: str, q_ids: list[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for jid in q_ids:
            res = run_v10_job(
                jobs[jid],
                out_path,
                device=dev_name,
                source_commit=source_commit,
                deadline_epoch=deadline,
                resume_from=resume_map.get(jid),
                run_gauntlet_eval=True,
            )
            results.append(res)
            if res["status"] == "INTERRUPTED_RESUMABLE":
                break
        return results

    all_results: list[dict[str, Any]] = []
    worker_queues = plan.get("worker_queues") or [pending_ids]
    if len(devices) >= 2 and len(worker_queues) >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(_run_lane, devices[idx], list(worker_queues[idx]))
                for idx in range(min(2, len(worker_queues)))
            ]
            for fut in futs:
                all_results.extend(fut.result())
    else:
        all_results.extend(_run_lane(devices[0], pending_ids))

    for res in all_results:
        jid = res["job_id"]
        job_states[jid] = _job_state_entry(res)
        if res["status"] == "INTERRUPTED_RESUMABLE" and res.get("checkpoint_path"):
            ckpt_files[jid] = Path(res["checkpoint_path"])

    return export_v10_bundles(
        out_dir=out_path, wave=wave, manifest=manifest, job_states=job_states, checkpoint_files=ckpt_files
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Run an ELENDIL V10 · Briareus V4 wave")
    p.add_argument("--wave", required=True, choices=V10_WAVES)
    p.add_argument("--source", default="dev")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--kaggle-input-root", default=None)
    p.add_argument("--export-reserve-minutes", type=float, default=MIN_EXPORT_RESERVE_MINUTES)
    args = p.parse_args()

    pilot = os.environ.get("V10_PILOT", "0") == "1"
    export_only = os.environ.get("V10_EXPORT_ONLY", "0") == "1"
    session_min = float(os.environ.get("V10_SESSION_MINUTES", str(DEFAULT_SESSION_MINUTES)))
    res = run_v10_wave(
        wave=args.wave,
        source_commit=args.source,
        out_dir=args.out,
        device=args.device,
        tiny=args.tiny,
        pilot=pilot,
        export_only=export_only,
        session_minutes=session_min,
        export_reserve_minutes=args.export_reserve_minutes,
        kaggle_input_root=args.kaggle_input_root,
    )
    print(json.dumps(res["completion"], indent=2))


if __name__ == "__main__":
    main()
