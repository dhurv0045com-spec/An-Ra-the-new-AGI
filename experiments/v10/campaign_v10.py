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
from experiments.v10.judge_v10 import build_v10_stage2_comparison
from experiments.v10.registry_v10 import V10_WAVES, build_v10_wave_jobs
from experiments.v10.worker_v10 import run_v10_job

DEFAULT_SESSION_MINUTES = 540.0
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
        "gauntlet_v10_stress": res.get("gauntlet_v10_stress"),
        "component_audit": res.get("component_audit"),
        "retention_probes": res.get("retention_probes"),
        "elapsed_seconds": res.get("elapsed_seconds"),
    }


def _build_gauntlet_v10_scorecard(
    wave: str,
    jobs: dict[str, dict[str, Any]],
    job_states: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate anti-shortcut T1-T5 metrics and component audit deltas per arm."""
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for jid, st in sorted(job_states.items()):
        if st.get("status") != "COMPLETE" or jid not in jobs:
            continue
        rid = str(jobs[jid]["recipe_id"])
        by_arm.setdefault(rid, []).append(st)

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    arms: dict[str, Any] = {}
    for rid, items in sorted(by_arm.items()):
        t1_aw, t1_pair, t1_gap = [], [], []
        t2_l4, t2_l32, t2_p16_agr, t2_dist_agr = [], [], [], []
        t3_clean, t3_pair, t3_margin, t3_ab_k2, t3_ab_k3, t3_comp = [], [], [], [], [], []
        t4_ab_u, t4_cross = [], []
        t5_aw, t5_bp, t5_comm, t5_l8 = [], [], [], []
        sealed_t1, sealed_t3, sealed_t4, sealed_t5 = [], [], [], []
        all_finite = True
        all_restored = True

        for it in items:
            s = it.get("gauntlet_v10_stress") or {}
            ca = it.get("component_audit") or {}
            if not ca.get("all_finite", True):
                all_finite = False
            if not ca.get("weights_restored_exactly", True):
                all_restored = False
            if "T1_binding_counterfactual" in s:
                t1 = s["T1_binding_counterfactual"]
                t1_aw.append(t1["all_written_acc"])
                t1_pair.append(t1["paired_both_correct"])
                t1_gap.append(t1["relational_gap"])
            if "T2_raw_invariance" in s:
                t2 = s["T2_raw_invariance"]
                t2_l4.append(t2["clean_by_length"].get("4", 0.0))
                top_k = str(max(int(k) for k in t2["clean_by_length"]))
                t2_l32.append(t2["clean_by_length"][top_k])
                t2_p16_agr.append(t2["pad16_agreement_rate"])
                t2_dist_agr.append(t2["distractor_agreement_rate"])
            if "T3_induction_integrity" in s:
                t3 = s["T3_induction_integrity"]
                t3_clean.append(t3["unseen_query_acc"])
                t3_pair.append(t3["paired_both_correct"])
                t3_margin.append(t3["clean_minus_unpaired_margin"])
                t3_ab_k2.append(t3["ab_just_k2"])
                t3_ab_k3.append(t3["ab_just_k3"])
                t3_comp.append(t3["r3_in_r2_unseen_src_acc"])
            if "T4_continual_integrity" in s:
                t4 = s["T4_continual_integrity"]
                t4_ab_u.append(t4["mean_AB_unique"])
                t4_cross.append(t4["cross_task_composed_acc"])
            if "T5_code_trace_integrity" in s:
                t5 = s["T5_code_trace_integrity"]
                t5_aw.append(t5["all_written_clean_L4"])
                t5_bp.append(t5["branch_paired_both_correct"])
                t5_comm.append(t5["comment_distractor_agreement"])
                t5_l8.append(t5["extrap_L8_acc"])
            sc = s.get("sealed_confirm") or {}
            if "T1_binding_counterfactual" in sc:
                sealed_t1.append(sc["T1_binding_counterfactual"]["paired_both_correct"])
            if "T3_induction_integrity" in sc:
                sealed_t3.append(sc["T3_induction_integrity"]["unseen_query_acc"])
            if "T4_continual_integrity" in sc:
                sealed_t4.append(sc["T4_continual_integrity"]["mean_AB_unique"])
            if "T5_code_trace_integrity" in sc:
                sealed_t5.append(sc["T5_code_trace_integrity"]["branch_paired_both_correct"])

        arms[rid] = {
            "n_completed_seeds": len(items),
            "all_finite": all_finite,
            "weights_restored_exactly": all_restored,
            "T1_binding": {"all_written_acc": _mean(t1_aw), "paired_both_correct": _mean(t1_pair), "relational_gap": _mean(t1_gap)},
            "T2_raw": {"L4": _mean(t2_l4), "L_max": _mean(t2_l32), "pad16_agree": _mean(t2_p16_agr), "distractor_agree": _mean(t2_dist_agr)},
            "T3_induction": {"unseen_acc": _mean(t3_clean), "paired_both": _mean(t3_pair), "clean_vs_unpaired": _mean(t3_margin), "ab_k2": _mean(t3_ab_k2), "ab_k3": _mean(t3_ab_k3), "r3_in_r2_unseen_src": _mean(t3_comp)},
            "T4_continual": {"mean_AB_unique": _mean(t4_ab_u), "cross_task_composed": _mean(t4_cross)},
            "T5_code": {"all_written_L4": _mean(t5_aw), "branch_paired_both": _mean(t5_bp), "comment_agree": _mean(t5_comm), "extrap_L8": _mean(t5_l8)},
            "sealed_confirm": {
                "T1_paired_both": _mean(sealed_t1),
                "T3_unseen_acc": _mean(sealed_t3),
                "T4_mean_AB_unique": _mean(sealed_t4),
                "T5_branch_paired_both": _mean(sealed_t5),
            } if any((sealed_t1, sealed_t3, sealed_t4, sealed_t5)) else None,
        }
    return {
        "schema": "elendil-v10-gauntlet-scorecard-v1",
        "wave": wave,
        "arms": arms,
    }


def export_v10_bundles(
    *,
    out_dir: Path,
    wave: str,
    manifest: dict[str, Any],
    job_states: dict[str, dict[str, Any]],
    checkpoint_files: dict[str, Path],
    scorecard: dict[str, Any] | None = None,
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
        "schema": "elendil-v10-final-status-v2",
        "protocol_id": V10_PROTOCOL_ID,
        "wave": wave,
        "prefix": prefix,
        "completion": completion,
        "gauntlet_v10_scorecard": scorecard,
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

    stage1_results: list[dict[str, Any]] = []
    for res in all_results:
        jid = res["job_id"]
        job_states[jid] = _job_state_entry(res)
        if res["status"] == "INTERRUPTED_RESUMABLE" and res.get("checkpoint_path"):
            ckpt_files[jid] = Path(res["checkpoint_path"])
        if res.get("_gauntlet_stage1") is not None:
            stage1_results.append(res["_gauntlet_stage1"])

    scorecard = _build_gauntlet_v10_scorecard(wave, jobs, job_states)
    (out_path / "GAUNTLET_V10_SCORECARD.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    if len(stage1_results) >= 2:
        try:
            s2_dir = out_path / "gauntlet_stage2"
            s2 = build_v10_stage2_comparison(stage1_results, out_dir=s2_dir)
            (out_path / "GAUNTLET_STAGE2_REPORT.json").write_text(json.dumps(s2, indent=2, default=str), encoding="utf-8")
        except Exception as exc:
            (out_path / "GAUNTLET_STAGE2_ERROR.json").write_text(
                json.dumps({"error": repr(exc)}, indent=2), encoding="utf-8"
            )

    return export_v10_bundles(
        out_dir=out_path,
        wave=wave,
        manifest=manifest,
        job_states=job_states,
        checkpoint_files=ckpt_files,
        scorecard=scorecard,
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
