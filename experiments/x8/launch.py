"""X8 production campaign launcher integrating Palantiri Level 7, HEXCORE, and GAUNTLET."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import random
from pathlib import Path
import subprocess
import time
from typing import Any

import torch

from anra_v5.palantiri import (
    CampaignOrchestrator,
    ConfirmLock,
    SessionJob,
    dump_json_safe,
    export_session_archives,
    sanitize_for_json,
)
from experiments.x8.data import build_x8_split_catalog, make_voi_case
from experiments.x8.feedback import (
    EVIDENCE_SCHEMA, build_feedback_gate, duplicate_training_job, feedback_receipt_matches,
    required_evidence, resolve_feedback_job,
)
from experiments.x8.gauntlet import (
    evaluate_complete_model,
    qualify_pretrain,
    recommend_corrective_action,
    run_negative_discovery_suite,
)
from experiments.x8.models import build_x8_model
from experiments.x8.plan import X8JobSpec, build_x8_registry, registry_digest
from experiments.x8.worker import _spec_sha, run_x8_job


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(dump_json_safe(payload) + "\n", encoding="utf-8")
    temporary.replace(path)


def current_source_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "0" * 40


# Commits with identical model/objective/data/worker semantics whose verified checkpoints are reusable
COMPATIBLE_SOURCE_COMMITS: frozenset[str] = frozenset(
    {
        "15234f6eca9fcf874f527e25c9aff34c628396ff",
        "7b8c3f48f3e90c758d593ea437b8f9cff3b0b10f",
    }
)


def discover_prior_receipts(
    roots: list[Path],
    jobs: list[X8JobSpec],
    source_commit: str,
    *,
    checkpoint_paths: dict[str, Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """Recover verified completed receipts from current output and attached prior Kaggle volumes."""
    valid_ids = {j.job_id for j in jobs}
    allowed_commits = {source_commit, *COMPATIBLE_SOURCE_COMMITS}
    found: dict[str, dict[str, Any]] = {}
    for root in roots:
        if not root.exists():
            continue
        for receipt_path in root.rglob("receipt.json"):
            try:
                rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            jid = rec.get("job_id")
            if jid not in valid_ids or rec.get("status") != "COMPLETED":
                continue
            if rec.get("source_commit") not in allowed_commits:
                continue
            ckpt = receipt_path.parent / str(rec.get("checkpoint_path", "leaf_model.pt"))
            if not ckpt.is_file():
                continue
            if hashlib.sha256(ckpt.read_bytes()).hexdigest() != rec.get("checkpoint_sha256"):
                continue
            found[jid] = rec
            if checkpoint_paths is not None:
                checkpoint_paths[jid] = ckpt
    return found


def run_preflight(
    partition: str,
    output_dir: str | Path,
    *,
    scale: str = "tiny",
    device: str = "cpu",
) -> dict[str, Any]:
    """Run GAUNTLET negative-discovery suite + pre-train qualification across all distinct configs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    neg = run_negative_discovery_suite()
    jobs = build_x8_registry(partition)
    unique_sigs = sorted({(j.architecture, j.objective, j.recipe) for j in jobs})
    quals = []
    for arch, obj, rec in unique_sigs:
        q = qualify_pretrain(arch, obj, rec, scale=scale, device=device, seed=7)
        quals.append(q)
    all_ok = bool(neg["all_passed"] and all(q["passed"] for q in quals))
    payload = sanitize_for_json(
        {
            "partition": partition,
            "all_passed": all_ok,
            "negative_discovery_suite": neg,
            "pretrain_qualifications": quals,
            "unique_configurations": len(unique_sigs),
            "registered_jobs": len(jobs),
            "registry_digest": registry_digest(partition),
        }
    )
    _write_json(out / "GAUNTLET_PREFLIGHT.json", payload)
    if not all_ok:
        failed = [q for q in quals if not q["passed"]]
        raise RuntimeError(f"GAUNTLET preflight failed: neg_ok={neg['all_passed']}, failed_configs={len(failed)}")
    return payload


def run_cpu_micro_campaign(
    output_dir: str | Path,
    *,
    updates: int = 8,
    seed: int = 7,
) -> dict[str, Any]:
    """Execute a genuine micro-scale CPU campaign across H0..H7, R0..R3, and GAUNTLET G-FEEDBACK."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = current_source_commit()

    neg_suite = run_negative_discovery_suite()
    all_jobs = build_x8_registry("ALL")
    # Pick seed-7 representative for every distinct cohort (15 core arms + 1 GAUNTLET corrective arm)
    chosen: list[X8JobSpec] = []
    seen_cohorts: set[tuple[str, str]] = set()
    for j in all_jobs:
        if j.seed != seed or j.scale == "S50" or j.dynamic_gauntlet_routed:
            continue
        key = (j.stage, j.cohort)
        if key not in seen_cohorts:
            seen_cohorts.add(key)
            chosen.append(j)

    receipts: dict[str, dict[str, Any]] = {}
    for job in chosen:
        rec = run_x8_job(
            job,
            output_dir=out,
            source_commit=source,
            device="cpu",
            scale_override="tiny",
            updates_override=updates,
            batch_size=4,
            lr=3e-4,
        )
        receipts[job.job_id] = rec

    # Run GAUNTLET feedback decision engine on completed Stage H records
    h_records = [r for jid, r in receipts.items() if "HFACT" in jid or "HINT" in jid]
    decision = recommend_corrective_action(h_records)
    _write_json(out / "GAUNTLET_DECISION.json", decision)

    # Execute the GAUNTLET-routed corrective arm!
    dspec = decision["decision"]
    g_job = X8JobSpec(
        job_id=f"X8_GFEEDBACK_{dspec['corrective_arm']}_tiny_{seed}",
        partition="X8B",
        stage="G-FEEDBACK",
        cohort=dspec["corrective_arm"],
        architecture=dspec["architecture"],
        scale="tiny",
        objective=dspec["objective"],
        recipe=dspec["recipe"],
        seed=seed,
        updates=updates,
        continual_mode="dsr_n09" if dspec["recipe"] == "continual_stream" else "",
        dynamic_gauntlet_routed=True,
    )
    g_rec = run_x8_job(
        g_job,
        output_dir=out,
        source_commit=source,
        device="cpu",
        scale_override="tiny",
        updates_override=updates,
        batch_size=4,
        lr=3e-4,
    )
    receipts[g_job.job_id] = g_rec

    summary = sanitize_for_json(
        {
            "campaign": "X8_CPU_MICRO_EVIDENCE",
            "honest_scope": "CPU_TINY_MICRO_CAMPAIGN_NOT_GPU_S20_S50",
            "source_commit": source,
            "updates_per_arm": updates,
            "negative_discovery_suite": neg_suite,
            "gauntlet_decision": decision,
            "completed_arms": len(receipts),
            "receipts": receipts,
        }
    )
    _write_json(out / "CPU_MICRO_CAMPAIGN.json", summary)
    return summary


def launch_full_campaign(
    *,
    partition: str,
    output_dir: str | Path,
    input_dir: str | Path,
    minutes: float = 600.0,
    reserve_minutes: float = 30.0,
    source_commit: str | None = None,
) -> dict[str, Any]:
    """Production dual-GPU Palantiri + GAUNTLET campaign runner for Kaggle 2xT4 (X8A / X8B / ALL)."""
    t_start = time.time()
    deadline = t_start + float(minutes) * 60.0
    reserve_sec = float(reserve_minutes) * 60.0
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = source_commit or current_source_commit()

    all_jobs = build_x8_registry("ALL")
    part_jobs = build_x8_registry(partition)

    # 1. Palantiri CampaignOrchestrator inventory custody record
    orch_jobs = [
        SessionJob(j.job_id, j.architecture, j.seed, j.seed, j.updates, session=j.stage)
        for j in part_jobs
    ]
    CampaignOrchestrator(
        campaign_id=f"X8_{partition}",
        source_commit=source,
        work_dir=out / "palantiri_inventory",
        max_minutes=minutes,
        reserve_minutes=reserve_minutes,
    ).run_registered_plan(
        orch_jobs,
        devices=("cuda:0", "cuda:1"),
        inventory_only=True,
        measured_seconds_per_update=0.45,
        per_job_disk_bytes=350 * 1024**2,
    )

    # 2. Run GAUNTLET negative-discovery suite before dispatching any GPU jobs
    neg = run_negative_discovery_suite()
    _write_json(out / "GAUNTLET_NEGATIVE_DISCOVERY.json", neg)
    if not neg["all_passed"]:
        raise RuntimeError("GAUNTLET negative-discovery suite failed; halting GPU launch")

    # 3. Discover verified prior receipts from /kaggle/input and current output
    search_roots = [out]
    inp = Path(input_dir)
    if inp.exists():
        search_roots.append(inp)
    receipts = discover_prior_receipts(search_roots, all_jobs, source)

    # 4. Determine available lanes
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        lanes = ["cuda:0", "cuda:1"]
    elif torch.cuda.is_available():
        lanes = ["cuda:0"]
    else:
        lanes = ["cpu"]

    corrective_ids = {job.job_id for job in all_jobs if job.dynamic_gauntlet_routed}
    imported_corrective = {jid: receipts.pop(jid) for jid in sorted(corrective_ids & receipts.keys())}
    pending = [j for j in part_jobs if j.job_id not in receipts]
    errors: dict[str, str] = {}
    deferred: list[str] = []
    gauntlet_decision: dict[str, Any] | None = None

    feedback_gate: dict[str, Any] | None = None
    feedback_blockers: dict[str, str] = {}

    def _run_on_lane(job: X8JobSpec, lane: str, decision_sha: str | None) -> dict[str, Any]:
        if lane.startswith("cuda:"):
            torch.cuda.set_device(torch.device(lane))
        return run_x8_job(
            job,
            output_dir=out,
            source_commit=source,
            device=lane,
            batch_size=8 if job.scale == "S20" else 4,
            lr=1e-4,
            strip_leaf_optimizer=True,
            gauntlet_decision_sha256=decision_sha,
        )

    # 5. Dynamic dual-lane execution with dependency + GAUNTLET routing + wall-clock preemption
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        active: dict[Any, tuple[X8JobSpec, str]] = {}
        free_lanes = list(lanes)

        while pending or active:
            # Resolve GAUNTLET corrective arm routing once dependencies are satisfied
            dispatched_now = False
            remaining_pending: list[X8JobSpec] = []
            for job in pending:
                if not free_lanes or (deadline - time.time()) <= reserve_sec:
                    remaining_pending.append(job)
                    continue
                if any(dep not in receipts for dep in job.depends_on):
                    remaining_pending.append(job)
                    continue
                actual_job = job
                decision_sha = None
                if job.dynamic_gauntlet_routed:
                    if feedback_gate is None:
                        feedback_gate = build_feedback_gate(all_jobs, receipts, recommend_corrective_action)
                        _write_json(out / "GAUNTLET_HANDOFF.json", feedback_gate)
                    if feedback_gate["status"] != "READY":
                        feedback_blockers[job.job_id] = "GAUNTLET_EVIDENCE_NOT_QUALIFIED"
                        remaining_pending.append(job)
                        continue
                    gauntlet_decision = feedback_gate["gauntlet_verdict"]
                    _write_json(out / "GAUNTLET_DECISION.json", gauntlet_decision)
                    actual_job = resolve_feedback_job(job, feedback_gate)
                    decision_sha = feedback_gate["decision_sha256"]
                    imported = imported_corrective.get(job.job_id)
                    if imported is not None:
                        imported_source = imported["source_commit"]
                        if feedback_receipt_matches(imported, actual_job, feedback_gate, _spec_sha(actual_job, imported_source)):
                            receipts[job.job_id] = imported
                            continue
                        feedback_blockers[job.job_id] = "LEGACY_OR_DIFFERENT_DECISION_PRESERVED"
                        remaining_pending.append(job)
                        continue
                    duplicate = duplicate_training_job(actual_job, all_jobs)
                    if duplicate is not None:
                        feedback_blockers[job.job_id] = f"CORRECTIVE_DUPLICATES:{duplicate}"
                        remaining_pending.append(job)
                        continue
                lane = free_lanes.pop(0)
                fut = pool.submit(_run_on_lane, actual_job, lane, decision_sha)
                active[fut] = (actual_job, lane)
                dispatched_now = True
            pending = remaining_pending

            if not active:
                deferred = [j.job_id for j in pending]
                break

            done_futs, _ = wait(list(active.keys()), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                job, lane = active.pop(fut)
                free_lanes.append(lane)
                try:
                    rec = fut.result()
                    if rec.get("status") == "COMPLETED":
                        receipts[job.job_id] = rec
                    else:
                        errors[job.job_id] = str(rec.get("status", "UNKNOWN_FAILURE"))
                except Exception as exc:
                    errors[job.job_id] = f"{type(exc).__name__}: {exc}"

            # Persist partial progress after every completed wave/job
            _write_json(
                out / "PENDING_QUEUE.json",
                {
                    "partition": partition,
                    "source_commit": source,
                    "completed": sorted(receipts.keys()),
                    "deferred": [j.job_id for j in pending],
                    "errors": errors,
                    "remaining_seconds_to_deadline": max(0.0, deadline - time.time()),
                },
            )
            if (deadline - time.time()) <= reserve_sec and not active:
                deferred = [j.job_id for j in pending]
                break

    if any(job.dynamic_gauntlet_routed for job in part_jobs) and feedback_gate is None:
        feedback_gate = build_feedback_gate(all_jobs, receipts, recommend_corrective_action)
        _write_json(out / "GAUNTLET_HANDOFF.json", feedback_gate)

    # 6. Complete-Cohort Sealed Confirmation Lock (NEVER open on PARTIAL!)
    all_required_ids = [j.job_id for j in all_jobs]
    pending_confirm = [jid for jid in all_required_ids if jid not in receipts]
    confirm_lock = ConfirmLock(out / "CONFIRM_LOCK.json")
    confirm_lock.seal(
        all_required_ids,
        protocol_sha256=registry_digest("ALL"),
        source_commit=source,
    )
    confirm_opened = False
    confirm_results: dict[str, Any] = {}
    if not pending_confirm and not errors:
        lock_state = confirm_lock.unlock_if_ready(
            sorted(receipts.keys()),
            reason="ALL_69_X8_JOBS_VERIFIED",
        )
        confirm_opened = bool(lock_state.get("unlocked", False))
        # Sealed confirmation evaluation on held-out confirm split
        confirm_splits = build_x8_split_catalog(per_split=32, seed=80801)
        confirm_results["confirm_split_count"] = len(confirm_splits["confirm"])
        confirm_results["lock_state"] = lock_state
        confirm_results["status"] = "CONFIRM_UNLOCKED_PENDING_SCORING" if confirm_opened else "CONFIRM_LOCK_DEFECT"
    else:
        confirm_results = {
            "status": "CONFIRM_SEALED_PARTIAL_COHORT",
            "pending_confirm_jobs_count": len(pending_confirm),
            "lock_state": confirm_lock.inspect(sorted(receipts.keys())),
        }
    _write_json(out / "CONFIRM_STATUS.json", confirm_results)

    part_completed = [j.job_id for j in part_jobs if j.job_id in receipts]
    status = "COMPLETE" if (len(part_completed) == len(part_jobs) and not errors) else "PARTIAL"
    final = sanitize_for_json(
        {
            "campaign": f"V8-X8-{partition}",
            "partition": partition,
            "status": status,
            "source_commit": source,
            "registry_digest": registry_digest(partition),
            "registered_partition_jobs": len(part_jobs),
            "completed_partition_jobs": len(part_completed),
            "completed_total_jobs": len(receipts),
            "deferred": deferred,
            "errors": errors,
            "confirm_opened": confirm_opened,
            "gauntlet_decision": gauntlet_decision,
            "gauntlet_feedback_blockers": feedback_blockers,
            "elapsed_seconds": time.time() - t_start,
        }
    )
    _write_json(out / "FINAL_STATUS.json", final)
    _write_json(out / "SESSION_STATUS.json", final)

    # 7. Export verified Palantiri v6 session archives (ANALYSIS / EVIDENCE / FULL / SUMMARY)
    export_session_archives(
        out,
        out,
        prefix=f"ELENDRIL_V8_{partition}",
        status=status,
        source_commit=source,
        strict_summary_cap=False,
        write_full_zip=True,
    )
    return final


def audit_saved_feedback(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Re-score extracted historical evidence without updating weights or granting launch authority."""
    if not input_dir.is_dir():
        raise ValueError("Feedback audit requires an extracted input directory, not a ZIP.")
    if output_dir.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError("Write feedback audit results outside the historical input directory.")
    jobs = build_x8_registry("ALL")
    expected = set(required_evidence(jobs))
    panel_jobs = [j for j in jobs if j.job_id in expected]
    paths: dict[str, Path] = {}
    receipts = discover_prior_receipts(
        [input_dir], panel_jobs, current_source_commit(), checkpoint_paths=paths,
    )
    splits = build_x8_split_catalog(per_split=32, seed=80801, trajectory_supervision=False)
    rng = random.Random(90901)
    voi = [make_voi_case(rng, index=i) for i in range(24)]
    scores = {}
    rescored = {}
    errors = {}
    for job in panel_jobs:
        if job.job_id not in receipts:
            continue
        receipt = receipts[job.job_id]
        try:
            if receipt.get("spec") != job.to_dict():
                raise ValueError("receipt job spec does not match the registered evidence job")
            checkpoint = torch.load(paths[job.job_id], weights_only=True, map_location="cpu")
            if (
                checkpoint.get("spec") != job.to_dict()
                or checkpoint.get("job_id") != job.job_id
                or checkpoint.get("source_commit") != receipt["source_commit"]
                or checkpoint.get("scale") != job.scale
                or checkpoint.get("updates") != job.updates
            ):
                raise ValueError("checkpoint does not match its registered job and receipt")
            model = build_x8_model(job.architecture, scale=job.scale, seed=job.seed)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            audit = evaluate_complete_model(
                model, dev_cases=splits["dev"], transfer_cases=splits["transfer"], voi_cases=voi,
                include_predictions=True,
            )
            scores[job.job_id] = audit
            rescored[job.job_id] = {
                **receipt, "gauntlet_evidence_schema": EVIDENCE_SCHEMA, "flags": audit["flags"],
                "replay_metrics": audit,
            }
        except Exception as exc:
            errors[job.job_id] = f"{type(exc).__name__}: {exc}"
    summary = {
        "status": "AUDIT_ONLY_NO_TRAINING",
        "original_receipts_modified": False,
        "held_out_confirmation_scored": False,
        "scientific_limit": "Historical development exposure is not corrected by rescoring.",
        "gate": build_feedback_gate(jobs, rescored, recommend_corrective_action),
        "scores": scores,
        "errors": errors,
    }
    _write_json(output_dir / "GAUNTLET_FROZEN_REPLAY.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="V8-X8 HEXCORE + GAUNTLET Palantiri Campaign Launcher")
    parser.add_argument("--partition", default="ALL", choices=("X8A", "X8B", "ALL"))
    parser.add_argument("--output", type=Path, default=Path("work/x8-volume"))
    parser.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--minutes", type=float, default=600.0)
    parser.add_argument("--reserve-minutes", type=float, default=30.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true")
    mode.add_argument("--preflight-only", action="store_true")
    mode.add_argument("--cpu-micro-campaign", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--feedback-audit", action="store_true")
    parser.add_argument("--micro-updates", type=int, default=8)
    args = parser.parse_args()

    if args.inventory:
        jobs = build_x8_registry(args.partition)
        print(
            json.dumps(
                {
                    "partition": args.partition,
                    "registered_jobs": len(jobs),
                    "registry_digest": registry_digest(args.partition),
                    "stages": sorted({j.stage for j in jobs}),
                    "job_ids": [j.job_id for j in jobs],
                },
                indent=2,
            )
        )
        return
    if args.preflight_only:
        res = run_preflight(args.partition, args.output, scale="tiny", device="cpu")
        print(json.dumps({"status": "GAUNTLET_PREFLIGHT_PASS", "unique_configs": res["unique_configurations"]}))
        return
    if args.cpu_micro_campaign:
        res = run_cpu_micro_campaign(args.output, updates=args.micro_updates)
        print(json.dumps({"status": "CPU_MICRO_CAMPAIGN_DONE", "completed_arms": res["completed_arms"]}))
        return
    if args.feedback_audit:
        res = audit_saved_feedback(args.input, args.output)
        print(json.dumps({"status": res["status"], "scored": len(res["scores"]), "gate": res["gate"]["status"], "errors": res["errors"]}))
        return
    if args.full:
        res = launch_full_campaign(
            partition=args.partition,
            output_dir=args.output,
            input_dir=args.input,
            minutes=args.minutes,
            reserve_minutes=args.reserve_minutes,
        )
        print(json.dumps(res, indent=2))
        return
    parser.print_help()


if __name__ == "__main__":
    main()
