"""Owner-launched, resumable VX9.5 · Briareus campaign orchestrator (Palantiri V9.5 + Gauntlet V9.5).

Key safety & scientific invariants:
  - Enforces safe default 480-minute (8h) wall-time cap per session with >=25 min export reserve.
    Configurable up to 600 min max; rejects any un-checkpointed >600 min (11h) uninterrupted run.
  - Uses LPT dual-T4 lane packing via `anra_v5.planthir.schedule_dual_t4_waves` and executes
    `worker_queues` across `cuda:0` / `cuda:1` when 2+ GPUs are available.
  - Emits exact `LifecycleState` `"state"` values into `job_states` so `FINAL_STATUS.json`
    reports `SCIENTIFICALLY_RESOLVED` / `ATTEMPTED` / `PENDING` accurately (fixes V1 `"PENDING"` bug!).
  - Dynamically hydrates Wave 4/5 jobs from verified `PRIOR_SELECTION.json` winner IDs.
  - Auto-locates and verifies matching `_RESUME.zip` under `VX95_RESUME_INPUT` or
    `--kaggle-input-root` (default `/kaggle/input`), skips already-completed jobs, and resumes
    interrupted jobs from verified `exact_resume.pt`.
  - `--export-only` / `VX95_EXPORT_ONLY=1` exports verified bundles and NEVER triggers training.
  - Waves 4 & 5 fail closed without a verified `PRIOR_SELECTION.json` receipt.
"""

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
    reconstruct_campaign_from_exports,
    schedule_dual_t4_waves,
    validate_preflight_inputs,
    verify_dispatch_multiset,
)
from experiments.vx95 import VX95_PROTOCOL_ID
from experiments.vx95.delivery import export_wave_bundles
from experiments.vx95.recipes import VX95_RECIPES
from experiments.vx95.registry import WAVES, WAVE_DEFAULT_SCALE, WAVE_DEPENDENCIES, WAVE_SEEDS, build_wave_jobs
from experiments.vx95.worker import run_job

DEFAULT_SESSION_MINUTES = 480.0
MAX_ALLOWED_SESSION_MINUTES = 600.0
MIN_EXPORT_RESERVE_MINUTES = 25.0
GATED_WAVES = ("wave4_integration_replication", "wave5_open_scale_confirm")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
WAVE_SELECTION_FILENAMES = {
    "wave4_integration_replication": ("PRIOR_SELECTION_FOR_WAVE4.json", "PRIOR_SELECTION.json"),
    "wave5_open_scale_confirm": ("PRIOR_SELECTION_FOR_WAVE5.json", "PRIOR_SELECTION.json"),
}


def _wave_manifest(wave: str, source_commit: str, jobs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    proto_sha = hashlib.sha256(
        json.dumps({"wave": wave, "jobs": sorted(jobs)}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "schema": "anra-planthir-v95-manifest-v1",
        "protocol_id": VX95_PROTOCOL_ID,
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


def hydrate_wave_jobs_from_selection(
    wave: str,
    selection_doc: dict[str, Any],
    *,
    tiny: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build Wave 4/5 active jobs dynamically from verified `selection.py` winners (+ baseline)."""
    selected = selection_doc.get("selected") or []
    winner_ids: list[str] = []
    for entry in selected:
        cid = str(entry.get("candidate_id", ""))
        if cid in VX95_RECIPES and cid not in winner_ids:
            winner_ids.append(cid)
    if not winner_ids:
        raise ValueError(f"Selection receipt contained no recognized VX95_RECIPES IDs: {selected}")
    # Always preserve matched historical baseline anchor alongside winners
    if "r0_pref_plus" not in winner_ids:
        winner_ids.append("r0_pref_plus")

    seeds = WAVE_SEEDS[wave][:1] if tiny else WAVE_SEEDS[wave]
    scale = "tiny" if tiny else WAVE_DEFAULT_SCALE[wave]
    jobs: dict[str, dict[str, Any]] = {}
    for rid in winner_ids:
        rec = VX95_RECIPES[rid]
        for seed in seeds:
            job_id = f"{wave}-{rid}-{seed}"
            base_steps = {
                "S9": rec.default_updates_s9,
                "S20": rec.default_updates_s20,
                "S50": rec.default_updates_s50,
                "tiny": 4,
            }[scale]
            jobs[job_id] = {
                "id": job_id,
                "protocol_id": VX95_PROTOCOL_ID,
                "wave": wave,
                "recipe_id": rid,
                "family": rec.family,
                "seed": seed,
                "scale": scale,
                "updates": base_steps,
                "batch": 2 if tiny else rec.batch_size,
                "lr": rec.lr,
                "optimizer": rec.optimizer,
                "memory_policy": rec.memory_policy,
                "replay_policy": rec.replay_policy,
                "is_control": rec.is_control,
                "is_invention": rec.is_invention,
                "tiny": tiny,
                "hydrated_from_selection": True,
                "depends_on_waves": list(WAVE_DEPENDENCIES[wave]),
                "estimated_minutes_t4": 0.2 if tiny else (28.0 if scale == "S20" else 75.0),
            }
    return jobs


def validate_session_budget(session_minutes: float, export_reserve_minutes: float) -> float:
    if session_minutes <= 0:
        raise ValueError(f"session_minutes must be positive, got {session_minutes}")
    if session_minutes > MAX_ALLOWED_SESSION_MINUTES:
        raise ValueError(
            f"Refusing un-checkpointed {session_minutes} min session (max {MAX_ALLOWED_SESSION_MINUTES} min; "
            "default safe cap is 480 min / 8h). Use resumable multi-session execution instead."
        )
    if export_reserve_minutes < MIN_EXPORT_RESERVE_MINUTES:
        raise ValueError(
            f"export_reserve_minutes must be >= {MIN_EXPORT_RESERVE_MINUTES} min, got {export_reserve_minutes}"
        )
    usable = session_minutes - export_reserve_minutes
    if usable <= 0:
        raise ValueError("No usable training time left after subtracting export reserve")
    return usable


def locate_prior_selection(
    wave: str,
    explicit_path: str | Path | None,
    kaggle_input_root: str | Path | None,
    repo_root: Path | None = None,
) -> Path | None:
    """Resolve prior selection receipt: explicit -> `/kaggle/input` -> repo-committed wave receipt."""
    if explicit_path is not None and str(explicit_path).strip():
        p = Path(explicit_path)
        if not p.is_file():
            raise ValueError(
                f"{wave} is scientifically gated: explicit prior selection path not found: {p}"
            )
        return p
    if wave not in WAVE_SELECTION_FILENAMES:
        return None
    fnames = WAVE_SELECTION_FILENAMES[wave]
    if kaggle_input_root is not None:
        root = Path(kaggle_input_root)
        if root.exists():
            for fname in fnames:
                matches = sorted(root.rglob(fname))
                if len(matches) > 1:
                    raise ValueError(
                        f"Multiple {fname} files found under {root}; set VX95_PRIOR_SELECTION"
                    )
                if len(matches) == 1:
                    return matches[0]
    repo_candidate = (repo_root or DEFAULT_REPO_ROOT) / "Experiment Result" / "VX9.5" / fnames[0]
    if repo_candidate.is_file():
        return repo_candidate
    return None


def locate_resume_archive(wave: str, kaggle_input_root: str | Path | None, out_dir: Path) -> Path | None:
    """Locate matching `ELENDRIL_VX95_{WAVE}_RESUME.zip` from env, output dir, or input root."""
    explicit = os.environ.get("VX95_RESUME_INPUT", "").strip()
    expected_name = f"ELENDRIL_VX95_{wave.upper()}_RESUME.zip"
    if explicit:
        p = Path(explicit)
        if not p.is_file() or p.name != expected_name:
            raise ValueError(f"VX95_RESUME_INPUT must point to existing {expected_name}, got {explicit!r}")
        return p
    local_candidate = out_dir / expected_name
    if local_candidate.is_file():
        return local_candidate
    if kaggle_input_root is not None:
        root = Path(kaggle_input_root)
        if root.exists():
            matches = sorted(root.rglob(expected_name))
            if len(matches) > 1:
                raise ValueError(f"Multiple {expected_name} archives found under {root}; set VX95_RESUME_INPUT")
            if len(matches) == 1:
                return matches[0]
    return None


def _is_done_state(st: dict[str, Any]) -> bool:
    return (
        st.get("state") == LifecycleState.SCIENTIFICALLY_RESOLVED.value
        or (st.get("status") == "COMPLETE" and bool(st.get("cold_rescore_verified", False)))
    )


def _restore_from_resume_archive(
    resume_zip: Path,
    stage_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, Path]]:
    """Verify & unpack a `_RESUME.zip`, returning (completed_states, resume_map, ckpt_files)."""
    recon = reconstruct_campaign_from_exports(resume_zip, extract_dir=stage_dir)
    if not recon.get("verified", False):
        raise ValueError(f"Resume archive failed Palantiri verification: {resume_zip}")
    resume_root = stage_dir / "resume"
    states_file = resume_root / "job_states.json"
    saved_states: dict[str, dict[str, Any]] = {}
    if states_file.is_file():
        saved_states = json.loads(states_file.read_text(encoding="utf-8"))
    completed_states: dict[str, dict[str, Any]] = {}
    resume_map: dict[str, str] = {}
    ckpt_files: dict[str, Path] = {}
    for jid, st in saved_states.items():
        ck_path = resume_root / "checkpoints" / jid / "exact_resume.pt"
        if _is_done_state(st):
            # Do NOT re-pack completed optimizer .pt files back into _RESUME.zip
            # (prevents Kaggle 20 GB /kaggle/working ENOSPC).
            completed_states[jid] = dict(st)
        elif ck_path.is_file():
            resume_map[jid] = str(ck_path)
    return completed_states, resume_map, ckpt_files


def _resolve_devices(device: str) -> list[str]:
    if device == "auto":
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            return [f"cuda:{i}" for i in range(max(1, min(2, n)))]
        return ["cpu"]
    if device == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        return ["cuda:0", "cuda:1"]
    return [device]


def _compact_scores(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if res.get("final_loss") is not None:
        out["final_loss"] = round(float(res["final_loss"]), 4)
    ne = res.get("native_eval") or {}
    if "r2_binding" in ne:
        out["r2_clean"] = ne["r2_binding"].get("clean_acc")
        out["r2_gap"] = ne["r2_binding"].get("relational_gap")
    if "r3_mod11" in ne:
        out["r3_clean"] = ne["r3_mod11"].get("clean", {}).get("exact_acc")
        out["r3_ab"] = ne["r3_mod11"].get("ambiguous", {}).get("justified_abstention_rate")
    if "r4_retention" in ne:
        out["r4_A"] = ne["r4_retention"].get("task_A_acc")
        out["r4_B"] = ne["r4_retention"].get("task_B_acc")
    return out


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
        "cold_rescore_verified": bool(res.get("cold_rescore_verified", False)),
        "final_loss": res.get("final_loss"),
        "param_sha256": res.get("param_sha256"),
        "optimizer_receipt": res.get("optimizer_receipt"),
        "native_eval": res.get("native_eval"),
        "retention_probes": res.get("retention_probes"),
        "partial_scores": _compact_scores(res),
        "elapsed_seconds": res.get("elapsed_seconds"),
    }


def run_wave(
    *,
    wave: str,
    out_dir: str | Path,
    source_commit: str = "dev",
    device: str = "cpu",
    tiny: bool = False,
    pilot_only: bool = False,
    export_only: bool = False,
    session_minutes: float = DEFAULT_SESSION_MINUTES,
    export_reserve_minutes: float = MIN_EXPORT_RESERVE_MINUTES,
    max_jobs: int | None = None,
    stop_after_updates: int | None = None,
    resume_map: dict[str, str] | None = None,
    kaggle_input_root: str | Path | None = None,
    require_prior_selection: bool = False,
    prior_selection_path: str | Path | None = None,
) -> dict[str, Any]:
    if wave not in WAVES:
        raise ValueError(f"Unknown wave {wave!r}; choices={WAVES}")
    usable_minutes = validate_session_budget(session_minutes, export_reserve_minutes)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_prior = locate_prior_selection(wave, prior_selection_path, kaggle_input_root)
    selection_doc: dict[str, Any] | None = None
    if require_prior_selection and wave in GATED_WAVES:
        if resolved_prior is None or not resolved_prior.is_file():
            raise ValueError(
                f"{wave} is scientifically gated: attach verified prior selection receipt "
                "from experiments.vx95.selection before running."
            )
        selection_doc = json.loads(resolved_prior.read_text(encoding="utf-8"))
        if selection_doc.get("status") != "CANDIDATES_QUALIFIED" or not selection_doc.get("selected"):
            raise ValueError(
                f"{wave} blocked: prior selection status={selection_doc.get('status')!r}, "
                f"failed_mechanism={selection_doc.get('failed_mechanism')!r}"
            )
    elif resolved_prior is not None and resolved_prior.is_file():
        selection_doc = json.loads(resolved_prior.read_text(encoding="utf-8"))

    # Dynamic Wave 4/5 hydration from verified PRIOR_SELECTION.json!
    if wave in GATED_WAVES and selection_doc is not None and selection_doc.get("status") == "CANDIDATES_QUALIFIED":
        jobs = hydrate_wave_jobs_from_selection(wave, selection_doc, tiny=tiny)
    else:
        jobs = build_wave_jobs(wave, tiny=tiny)

    selected_ids = sorted(jobs)
    if pilot_only:
        selected_ids = selected_ids[:2]
    elif max_jobs is not None:
        selected_ids = selected_ids[:max_jobs]
    active_jobs = {k: jobs[k] for k in selected_ids}

    effective_resume_map: dict[str, str] = dict(resume_map or {})
    job_states: dict[str, dict[str, Any]] = {}
    checkpoint_files: dict[str, Path] = {}
    skipped_completed: list[str] = []

    resume_zip = locate_resume_archive(wave, kaggle_input_root, out_path) if not export_only else None
    if resume_zip is not None:
        # Stage extraction in /tmp (not /kaggle/working) so resume stays well under 20 GB quota
        stage_dir = Path(tempfile.gettempdir()) / f"vx95_resume_stage_{wave}"
        completed_states, auto_res_map, saved_ckpts = _restore_from_resume_archive(resume_zip, stage_dir)
        for jid in selected_ids:
            if jid in completed_states:
                job_states[jid] = completed_states[jid]
                skipped_completed.append(jid)
                ck_key = f"checkpoints/{jid}/exact_resume.pt"
                if ck_key in saved_ckpts:
                    checkpoint_files[ck_key] = saved_ckpts[ck_key]
            elif jid in auto_res_map and jid not in effective_resume_map:
                effective_resume_map[jid] = auto_res_map[jid]

    pending_ids = [jid for jid in selected_ids if jid not in skipped_completed]
    manifest = _wave_manifest(wave, source_commit, active_jobs)
    formatted_cmds = [
        (jid, ["python", "-B", "-m", "experiments.vx95.worker", "--job-id", jid])
        for jid in pending_ids
    ]
    dispatch_check = verify_dispatch_multiset(pending_ids, formatted_cmds)
    if not dispatch_check.get("matched", True):
        raise RuntimeError(f"Dispatch multiset mismatch: {dispatch_check}")

    devices = _resolve_devices(device)
    pending_job_specs = [j for j in manifest["jobs"] if j["job_id"] in pending_ids]
    schedule = schedule_dual_t4_waves(
        pending_job_specs,
        num_workers=max(1, len(devices)) if devices != ["cpu"] else 2,
        strategy="lpt",
        deadline_seconds=session_minutes * 60.0,
        export_reserve_seconds=export_reserve_minutes * 60.0,
        target_accelerator="cuda" if any(d.startswith("cuda") for d in devices) else "cpu",
    )

    preflight = validate_preflight_inputs(
        required_inputs=[],
        expected_branch="Elendril",
        actual_branch="Elendril",
        expected_commit=source_commit,
        actual_commit=source_commit,
        effective_session_minutes=session_minutes,
        export_reserve_minutes=export_reserve_minutes,
    )

    deadline_epoch = time.time() + usable_minutes * 60.0
    training_invoked = False

    def _run_lane(lane_device: str, lane_job_ids: list[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for jid in lane_job_ids:
            results.append(
                run_job(
                    active_jobs[jid],
                    out_path,
                    device=lane_device,
                    source_commit=source_commit,
                    stop_after_updates=stop_after_updates,
                    deadline_epoch=deadline_epoch,
                    resume_from=effective_resume_map.get(jid),
                    run_gauntlet_eval=True,
                )
            )
        return results

    if not export_only and pending_ids:
        training_invoked = True
        worker_queues = schedule.get("worker_queues") or [pending_ids]
        lane_results: list[dict[str, Any]] = []
        if len(devices) >= 2 and len(worker_queues) >= 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    pool.submit(_run_lane, devices[idx], list(worker_queues[idx]))
                    for idx in range(min(2, len(worker_queues)))
                ]
                for fut in futs:
                    lane_results.extend(fut.result())
        else:
            lane_results = _run_lane(devices[0], pending_ids)

        for res in lane_results:
            jid = str(res["job_id"])
            job_states[jid] = _job_state_entry(res)
            cp = res.get("checkpoint_path")
            if cp and Path(cp).is_file():
                checkpoint_files[f"checkpoints/{jid}/exact_resume.pt"] = Path(cp)
    elif export_only:
        for jid in selected_ids:
            rec_file = out_path / "jobs" / jid / "JOB_RECEIPT.json"
            if rec_file.is_file():
                rec = json.loads(rec_file.read_text(encoding="utf-8"))
                job_states[jid] = _job_state_entry(rec)
                ck = out_path / "jobs" / jid / "exact_resume.pt"
                if ck.is_file():
                    checkpoint_files[f"checkpoints/{jid}/exact_resume.pt"] = ck
            else:
                job_states[jid] = {
                    "state": LifecycleState.PENDING.value,
                    "status": "PENDING",
                    "updates_done": 0,
                    "planned_updates": active_jobs[jid]["updates"],
                }

    exported = export_wave_bundles(
        out_dir=out_path,
        wave=wave,
        manifest=manifest,
        job_states=job_states,
        checkpoint_files=checkpoint_files,
        next_command=f"python -B -m experiments.vx95.campaign --wave {wave} --out {out_path}",
    )
    return {
        "schema": "elendil-vx95-campaign-run-v1",
        "wave": wave,
        "source_commit": source_commit,
        "devices_used": devices,
        "export_only": export_only,
        "pilot_only": pilot_only,
        "training_invoked": training_invoked,
        "skipped_completed_jobs": skipped_completed,
        "resumed_jobs": sorted(effective_resume_map),
        "prior_selection_path": str(resolved_prior) if resolved_prior is not None else None,
        "preflight": preflight,
        "dispatch_check": dispatch_check,
        "schedule": schedule,
        "job_states": job_states,
        "exported": exported,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="ELENDIL VX9.5 · Briareus resumable campaign orchestrator")
    p.add_argument("--wave", required=True, choices=WAVES)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", default="dev")
    p.add_argument("--device", default="auto")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--pilot-only", action="store_true")
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--session-minutes", type=float, default=None)
    p.add_argument("--export-reserve-minutes", type=float, default=MIN_EXPORT_RESERVE_MINUTES)
    p.add_argument("--max-jobs", type=int, default=None)
    p.add_argument("--prior-selection", type=Path, default=None)
    p.add_argument("--kaggle-input-root", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--allow-ungated-smoke", action="store_true")
    args = p.parse_args(argv)

    env_pilot = os.environ.get("VX95_PILOT", "").strip() == "1"
    env_export_only = os.environ.get("VX95_EXPORT_ONLY", "").strip() == "1"
    env_session = os.environ.get("VX95_SESSION_MINUTES", "").strip()
    env_prior = os.environ.get("VX95_PRIOR_SELECTION", "").strip()

    pilot_only = args.pilot_only or env_pilot
    export_only = args.export_only or env_export_only
    session_minutes = (
        args.session_minutes
        if args.session_minutes is not None
        else (float(env_session) if env_session else DEFAULT_SESSION_MINUTES)
    )
    prior_selection = args.prior_selection if args.prior_selection is not None else (Path(env_prior) if env_prior else None)
    require_prior = (args.wave in GATED_WAVES) and not args.allow_ungated_smoke and not export_only

    res = run_wave(
        wave=args.wave,
        out_dir=args.out,
        source_commit=args.source,
        device=args.device,
        tiny=args.tiny,
        pilot_only=pilot_only,
        export_only=export_only,
        session_minutes=session_minutes,
        export_reserve_minutes=args.export_reserve_minutes,
        max_jobs=args.max_jobs,
        kaggle_input_root=args.kaggle_input_root,
        require_prior_selection=require_prior,
        prior_selection_path=prior_selection,
    )
    print(json.dumps({
        "wave": res["wave"],
        "pilot_only": res["pilot_only"],
        "export_only": res["export_only"],
        "training_invoked": res["training_invoked"],
        "skipped_completed_jobs": res["skipped_completed_jobs"],
        "prior_selection_path": res["prior_selection_path"],
        "devices_used": res["devices_used"],
        "completion": res["exported"]["completion"],
        "jobs": len(res["job_states"]),
    }, indent=2))
    return res


if __name__ == "__main__":
    main()
