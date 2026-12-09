"""X9A production & canary launcher: Palantiri L8, GAUNTLET v2.0.0 routing, free-lane dual-T4 & FULL.zip custody."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Mapping, Sequence
import zipfile

import torch

from anra_v5.palantiri import (
    GauntletBridge,
    audit_matched_exposure,
    decode_generated_bytes,
    dump_json_safe,
    export_session_archives,
    sanitize_for_json,
    verify_session_archive,
    write_json_safe,
)
from experiments.x9.data import audit_x9_split_custody, x9_training_batch
from experiments.x9.donors import run_donor_tier1_verification
from experiments.x9.historical import (
    discover_and_inventory_historical_inputs,
    screen_compatible_x8_checkpoints,
)
from experiments.x9.hx_pack import run_hx01_hx13_suite, run_x8_defect_regression_suite
from experiments.x9.models import X9_ALL_ARCHITECTURES, build_x9_model, x9_parameter_parity_report
from experiments.x9.objectives import compute_x9_loss
from experiments.x9.plan import (
    X9JobSpec,
    X9_PREREGISTERED_CORRECTIVE_RULES,
    build_x9_registry,
    initialize_x9_obligation_ledger,
    registry_digest,
)
from experiments.x9.worker import run_x9_job


def current_source_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "0" * 40


def _smoke_all_architectures_u0000_fp16_0xb5(device_str: str = "cpu") -> dict[str, Any]:
    """Verify u0000 init, 1-step forward/backward, autocast safety, and 0xB5 lossy decode across all 18 X9 archs."""
    dev = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    use_amp = dev.type == "cuda"
    sample_cases = x9_training_batch(7, 0, recipe="curator_v2", batch_size=2)
    b5 = decode_generated_bytes([0xB5])
    if not b5.get("text"):
        return {"passed": False, "error": "0xB5 lossy decode empty", "results": []}

    results: list[dict[str, Any]] = []
    all_ok = True
    for arch in X9_ALL_ARCHITECTURES:
        try:
            m = build_x9_model(arch, scale="tiny", seed=7).to(dev)
            m.train()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss, _ = compute_x9_loss(m, sample_cases, objective="pure-ce")
            loss.backward()
            m.eval()
            gen = m.generate_bytes_batch([str(sample_cases[0]["prompt"])], max_new_bytes_list=[12])
            ok = bool(torch.isfinite(loss)) and isinstance(gen, list) and len(gen) == 1 and isinstance(gen[0], str)
            results.append({"architecture": arch, "passed": ok, "loss": float(loss.detach().item())})
            if not ok:
                all_ok = False
        except Exception as exc:
            all_ok = False
            results.append({"architecture": arch, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
    return {"passed": all_ok, "device": str(dev), "checked_architectures": len(results), "results": results}


def run_preflight(
    output_dir: str | Path,
    *,
    kaggle_input_root: str | Path = "/kaggle/input",
) -> dict[str, Any]:
    """Run X9A Tier-1 donor, HX01-HX13, REG_X8_01..14, parity, split custody & 18-arch smoke checks."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    donors = run_donor_tier1_verification()
    hx = run_hx01_hx13_suite()
    reg = run_x8_defect_regression_suite()
    parity = x9_parameter_parity_report("S9")
    splits = audit_x9_split_custody()
    arch_smoke = _smoke_all_architectures_u0000_fp16_0xb5("cuda:0" if torch.cuda.is_available() else "cpu")
    hist_inv = discover_and_inventory_historical_inputs(kaggle_input_root)
    write_json_safe(out / "HISTORICAL_INVENTORY.json", hist_inv, indent=2, atomic=True)

    passed = bool(
        donors.get("all_passed", False)
        and hx.get("all_passed", False)
        and reg.get("all_passed", False)
        and parity.get("all_passed", False)
        and splits.get("passed", False)
        and arch_smoke.get("passed", False)
    )
    report = sanitize_for_json(
        {
            "schema": "anra-x9a-preflight-v1",
            "passed": passed,
            "source_commit": current_source_commit(),
            "registry_digest_x9a": registry_digest("X9A"),
            "donor_verification": donors,
            "hx01_hx13": hx,
            "x8_defect_regressions": reg,
            "s9_param_parity": parity,
            "split_custody": splits,
            "arch_smoke": arch_smoke,
            "historical_inventory_summary": {
                "input_root": hist_inv.get("input_root"),
                "root_exists": hist_inv.get("exists", False),
                "total_archives": len(hist_inv.get("archives", [])),
                "weight_bearing_checkpoints": len(hist_inv.get("unique_weight_files", [])),
            },
        }
    )
    write_json_safe(out / "PREFLIGHT_REPORT.json", report, indent=2, atomic=True)
    return report


def _recover_verified_receipts(
    output_dir: Path,
    resume_inputs: Sequence[str | Path],
    valid_job_ids: set[str],
    source_commit: str,
) -> dict[str, dict[str, Any]]:
    """Recover verified completed receipts + binary checkpoints from output_dir or --resume-input paths."""
    recovered: dict[str, dict[str, Any]] = {}

    def _try_ingest_dir(candidate_root: Path) -> None:
        if not candidate_root.exists():
            return
        for rec_path in sorted(candidate_root.rglob("receipt.json")):
            try:
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            jid = str(rec.get("job_id", ""))
            if jid not in valid_job_ids or rec.get("status") != "COMPLETED":
                continue
            if str(rec.get("source_commit", "")) != source_commit:
                continue
            src_ckpt = rec_path.parent / str(rec.get("checkpoint_path", "checkpoint.pt"))
            if not src_ckpt.is_file():
                continue
            sha = hashlib.sha256(src_ckpt.read_bytes()).hexdigest()
            if sha != str(rec.get("checkpoint_sha256", "")):
                continue

            # Materialize into output_dir/jobs/<jid> so ELENDRIL_V8_X9A_FULL.zip includes all resumed weights
            dst_dir = output_dir / "jobs" / jid
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_ckpt = dst_dir / "checkpoint.pt"
            if src_ckpt.resolve() != dst_ckpt.resolve():
                shutil.copy2(src_ckpt, dst_ckpt)
            rec["checkpoint_abs_path"] = str(dst_ckpt)
            write_json_safe(dst_dir / "receipt.json", rec, indent=2, atomic=True)
            recovered[jid] = rec

    _try_ingest_dir(output_dir)
    staging = output_dir / "_resume_staging"
    for idx, raw in enumerate(resume_inputs):
        p = Path(raw)
        if p.is_file() and p.suffix.lower() == ".zip":
            try:
                verify_session_archive(p, require_sidecar_sha256=False, require_v6_manifest=False)
            except Exception:
                continue
            ext = staging / f"z{idx:03d}"
            shutil.rmtree(ext, ignore_errors=True)
            ext.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(ext)
            _try_ingest_dir(ext)
        elif p.is_dir():
            _try_ingest_dir(p)
    return recovered


def _resolve_dynamic_gauntlet_job(
    job: X9JobSpec,
    completed_receipts: Mapping[str, Mapping[str, Any]],
    source_commit: str,
) -> tuple[X9JobSpec, dict[str, Any]]:
    """Route dynamic G-CORR slots using GauntletBridge.build_job_resolver(X9_PREREGISTERED_CORRECTIVE_RULES)."""
    resolver = GauntletBridge.build_job_resolver(X9_PREREGISTERED_CORRECTIVE_RULES)
    sjob = job.to_session_job(source_commit=source_commit)
    patched = resolver(sjob, completed_receipts)
    pe = dict(patched.extra)
    rule_id = pe.get("corrective_rule_id")
    action_id = pe.get("corrective_action_id")
    src_job = pe.get("corrective_source_job")
    new_job = replace(
        job,
        architecture=str(patched.architecture),
        updates=int(patched.updates),
        objective=str(pe.get("objective", job.objective)),
        optimizer=str(pe.get("optimizer", job.optimizer)),
        recipe=str(pe.get("recipe", job.recipe)),
        continual_mode=str(pe.get("continual_mode", job.continual_mode)),
    )
    log_entry = {
        "job_id": job.job_id,
        "routed": bool(rule_id is not None),
        "rule_id": rule_id,
        "action_id": action_id,
        "source_job": src_job,
        "resolved_architecture": new_job.architecture,
        "resolved_objective": new_job.objective,
        "resolved_optimizer": new_job.optimizer,
        "resolved_recipe": new_job.recipe,
    }
    return new_job, log_entry


def _build_handoff_manifest(receipts: Mapping[str, Mapping[str, Any]], source_commit: str) -> dict[str, Any]:
    """Select X9B promotion candidates strictly from dev metrics (zero sealed confirm leakage)."""
    rows = list(receipts.values())

    def _score(r: Mapping[str, Any]) -> tuple[float, float, float]:
        return (
            float(r.get("dev_comp_accuracy", 0.0)),
            float(r.get("transfer_length_accuracy", 0.0)),
            float(r.get("c4_01_causal_drop", 0.0)),
        )

    arch_best: dict[str, float] = {}
    algo_best: dict[str, float] = {}
    data_best: dict[str, float] = {}
    mem_rows: list[tuple[float, str]] = []
    metacog_rows: list[tuple[float, str]] = []
    triplet_rows: list[tuple[tuple[float, float, float], dict[str, Any]]] = []

    for r in rows:
        arch = str(r.get("architecture", ""))
        obj = str(r.get("objective", ""))
        opt = str(r.get("optimizer", "adamw"))
        rec = str(r.get("recipe", ""))
        dev_acc = float(r.get("dev_comp_accuracy", 0.0))
        arch_best[arch] = max(arch_best.get(arch, -1.0), dev_acc)
        algo_key = f"{obj}+{opt}"
        algo_best[algo_key] = max(algo_best.get(algo_key, -1.0), dev_acc)
        data_best[rec] = max(data_best.get(rec, -1.0), dev_acc)
        if arch in ("X9-PDTAM", "X9-RecencySink", "C-MEM+", "X9-CSB-GSNP"):
            mem_rows.append((float(r.get("dynamic_memory_accuracy", 0.0)), arch))
        if arch in ("X9-Metacog", "X9-AdaptiveDepth", "X9-ELMOL"):
            m_acc = float(r.get("eval", {}).get("metacog_voi", {}).get("accuracy", 0.0))
            metacog_rows.append((m_acc, arch))
        if arch in ("X9-Triplet", "X9-ELMOL"):
            triplet_rows.append((_score(r), {"job_id": r.get("job_id"), "architecture": arch, "objective": obj, "optimizer": opt, "recipe": rec, "dev_comp_accuracy": dev_acc}))

    top_archs = [k for k, _ in sorted(arch_best.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    top_algos = [k for k, _ in sorted(algo_best.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
    top_data = [k for k, _ in sorted(data_best.items(), key=lambda kv: (-kv[1], kv[0]))[:2]]
    top_mem = sorted(mem_rows, key=lambda x: (-x[0], x[1]))[0][1] if mem_rows else "X9-PDTAM"
    top_metacog = sorted(metacog_rows, key=lambda x: (-x[0], x[1]))[0][1] if metacog_rows else "X9-Metacog"
    top_triplets = [item for _, item in sorted(triplet_rows, key=lambda kv: kv[0], reverse=True)[:2]]

    return sanitize_for_json(
        {
            "schema": "anra-x9a-to-x9b-handoff-v1",
            "source_commit": source_commit,
            "promotion_policy": "DEV_PANEL_ONLY_ZERO_CONFIRM_LEAKAGE",
            "confirm_panel_used": False,
            "completed_job_count": len(rows),
            "selected_architectures": top_archs,
            "selected_algorithms": top_algos,
            "selected_data_strategies": top_data,
            "selected_memory_candidate": top_mem,
            "selected_metacog_candidate": top_metacog,
            "selected_triplets": top_triplets,
        }
    )


def _audit_full_zip_binaries(
    full_zip_path: Path,
    receipts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Re-open ELENDRIL_V8_X9A_FULL.zip and verify every completed job's .pt checkpoint exists & matches SHA-256."""
    if not full_zip_path.is_file():
        return {"passed": False, "error": f"missing full zip: {full_zip_path}", "verified_checkpoints": 0}
    verified_count = 0
    missing: list[str] = []
    sha_mismatches: list[str] = []
    with zipfile.ZipFile(full_zip_path, "r") as zf:
        names = set(zf.namelist())
        for jid, rec in sorted(receipts.items()):
            member = f"jobs/{jid}/checkpoint.pt"
            if member not in names:
                missing.append(member)
                continue
            actual_sha = hashlib.sha256(zf.read(member)).hexdigest()
            expected_sha = str(rec.get("checkpoint_sha256", ""))
            if actual_sha != expected_sha:
                sha_mismatches.append(f"{member}: expected {expected_sha}, got {actual_sha}")
            else:
                verified_count += 1
    return {
        "schema": "anra-x9a-full-zip-binary-audit-v1",
        "full_zip_path": str(full_zip_path),
        "expected_checkpoints": len(receipts),
        "verified_checkpoints": verified_count,
        "missing_members": missing,
        "sha_mismatches": sha_mismatches,
        "passed": (verified_count == len(receipts)) and not missing and not sha_mismatches,
    }


def run_campaign(
    *,
    output_dir: str | Path,
    mode: str = "full",
    resume_inputs: Sequence[str | Path] = (),
    max_minutes: float = 540.0,
    reserve_minutes: float = 45.0,
    devices: Sequence[str] | None = None,
    scale_override: str | None = None,
    updates_override: int | None = None,
    max_jobs: int | None = None,
    eval_per_panel: int = 12,
    kaggle_input_root: str | Path = "/kaggle/input",
) -> dict[str, Any]:
    """Execute X9A campaign (full or cpu_canary) with free-lane scheduling & certified custody."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    src_commit = current_source_commit()

    all_jobs = build_x9_registry("X9A")
    if mode == "cpu_canary":
        # Pick 4 representative jobs exercising Ref, Triplet, Invented ELMOL, and G-CORR-1 routing
        canary_ids = (
            "X9A_DISC_A01_S9_7",
            "X9A_DISC_A15-AdamW_S9_7",
            "X9A_DISC_A18_S9_7",
            "X9A_GCORR_1_S9_7",
        )
        selected_jobs = [j for j in all_jobs if j.job_id in canary_ids]
        scale_override = scale_override or "tiny"
        updates_override = int(updates_override if updates_override is not None else 2)
        eval_per_panel = min(int(eval_per_panel), 4)
        run_gauntlet_qual = False
        run_gauntlet_eval = True
    else:
        selected_jobs = list(all_jobs)
        run_gauntlet_qual = True
        run_gauntlet_eval = True

    if max_jobs is not None and int(max_jobs) > 0:
        selected_jobs = selected_jobs[: int(max_jobs)]

    valid_ids = {j.job_id for j in selected_jobs}
    receipts = _recover_verified_receipts(out, resume_inputs, valid_ids, src_commit)

    # Historical inventory & non-blocking T2 screening
    hist_inv = discover_and_inventory_historical_inputs(kaggle_input_root)
    write_json_safe(out / "HISTORICAL_INVENTORY.json", hist_inv, indent=2, atomic=True)
    screen_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    hist_screen = screen_compatible_x8_checkpoints(hist_inv, max_to_screen=8, device=screen_dev)
    write_json_safe(out / "HISTORICAL_SCREENING.json", hist_screen, indent=2, atomic=True)

    # Resolve devices
    if devices:
        dev_lanes = list(devices)
    elif torch.cuda.is_available():
        dev_lanes = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    else:
        dev_lanes = ["cpu"]

    deadline = time.monotonic() + max(1.0, float(max_minutes) - float(reserve_minutes)) * 60.0
    pending: dict[str, X9JobSpec] = {j.job_id: j for j in selected_jobs if j.job_id not in receipts}
    routing_log: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    preempted = False

    def _deps_satisfied(job: X9JobSpec) -> bool:
        for dep in job.depends_on:
            if dep in valid_ids and dep not in receipts:
                return False
        return True

    in_flight: dict[Future[dict[str, Any]], tuple[str, str]] = {}
    free_lanes = list(dev_lanes)

    with ThreadPoolExecutor(max_workers=len(dev_lanes)) as pool:
        while pending or in_flight:
            if time.monotonic() >= deadline and not in_flight:
                preempted = bool(pending)
                break

            if time.monotonic() < deadline:
                ready_ids = [jid for jid, job in pending.items() if _deps_satisfied(job)]
                while free_lanes and ready_ids:
                    jid = ready_ids.pop(0)
                    job = pending.pop(jid)
                    if job.dynamic_gauntlet_routed:
                        job, r_entry = _resolve_dynamic_gauntlet_job(job, receipts, src_commit)
                        routing_log.append(r_entry)
                    lane = free_lanes.pop(0)
                    fut = pool.submit(
                        run_x9_job,
                        job,
                        out,
                        lane,
                        source_commit=src_commit,
                        scale_override=scale_override,
                        updates_override=updates_override,
                        eval_per_panel=eval_per_panel,
                        run_gauntlet_qual=run_gauntlet_qual,
                        run_gauntlet_eval=run_gauntlet_eval,
                    )
                    in_flight[fut] = (jid, lane)

            if not in_flight:
                if pending:
                    # Deadlock protection if remaining dependencies failed
                    failures.append({"error": "UNSATISFIED_DEPENDENCIES", "remaining": sorted(pending.keys())})
                break

            done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fut in done:
                jid, lane = in_flight.pop(fut)
                free_lanes.append(lane)
                try:
                    rec = fut.result()
                    receipts[jid] = rec
                except Exception as exc:
                    failures.append({"job_id": jid, "lane": lane, "error": f"{type(exc).__name__}: {exc}"})

    write_json_safe(out / "GAUNTLET_ROUTING_LOG.json", routing_log, indent=2, atomic=True)

    # Audit matched exposure per scale group (S9, S20, or tiny)
    exposure_audits: dict[str, Any] = {}
    scales_present = sorted({str(r.get("scale", "")) for r in receipts.values()})
    for sc in scales_present:
        sc_rows = [r for r in receipts.values() if str(r.get("scale", "")) == sc]
        exposure_audits[sc] = audit_matched_exposure(
            sc_rows,
            arm_key="arm_id",
            require_equal_updates=True,
            require_equal_successful_updates=False,
            require_equal_effective_batch=True,
        )
    write_json_safe(out / "MATCHED_EXPOSURE_AUDIT.json", exposure_audits, indent=2, atomic=True)

    # Handoff manifest (dev metrics only)
    handoff = _build_handoff_manifest(receipts, src_commit)
    handoff_path = out / "X9A_TO_X9B_HANDOFF.json"
    write_json_safe(handoff_path, handoff, indent=2, atomic=True)
    handoff_sha = hashlib.sha256(handoff_path.read_bytes()).hexdigest()

    # Build explicit archive mappings BEFORE export_session_archives
    summary_files: dict[str, Path] = {
        "MATCHED_EXPOSURE_AUDIT.json": out / "MATCHED_EXPOSURE_AUDIT.json",
        "GAUNTLET_ROUTING_LOG.json": out / "GAUNTLET_ROUTING_LOG.json",
        "HISTORICAL_INVENTORY.json": out / "HISTORICAL_INVENTORY.json",
        "HISTORICAL_SCREENING.json": out / "HISTORICAL_SCREENING.json",
        "X9A_TO_X9B_HANDOFF.json": handoff_path,
    }
    if (out / "PREFLIGHT_REPORT.json").is_file():
        summary_files["PREFLIGHT_REPORT.json"] = out / "PREFLIGHT_REPORT.json"

    evidence_files: dict[str, Path] = dict(summary_files)
    full_files: dict[str, Path] = dict(summary_files)
    for jid, rec in sorted(receipts.items()):
        jdir = out / "jobs" / jid
        if (jdir / "receipt.json").is_file():
            summary_files[f"jobs/{jid}/receipt.json"] = jdir / "receipt.json"
            evidence_files[f"jobs/{jid}/receipt.json"] = jdir / "receipt.json"
            full_files[f"jobs/{jid}/receipt.json"] = jdir / "receipt.json"
        if (jdir / "checkpoint.pt").is_file():
            full_files[f"jobs/{jid}/checkpoint.pt"] = jdir / "checkpoint.pt"

    archive_status = "PARTIAL" if (preempted or len(receipts) < len(all_jobs)) else "COMPLETE"
    archives = export_session_archives(
        out,
        out,
        prefix="ELENDRIL_V8_X9A",
        analysis_files=summary_files,
        summary_files=summary_files,
        evidence_files=evidence_files,
        full_files=full_files,
        status=archive_status,
        source_commit=src_commit,
        protocol_sha256=registry_digest("X9A"),
        write_full_zip=True,
    )
    full_zip = out / "ELENDRIL_V8_X9A_FULL.zip"
    full_zip_audit = _audit_full_zip_binaries(full_zip, receipts)
    write_json_safe(out / "FULL_ZIP_BINARY_AUDIT.json", full_zip_audit, indent=2, atomic=True)
    full_audit_sha = hashlib.sha256((out / "FULL_ZIP_BINARY_AUDIT.json").read_bytes()).hexdigest()

    # Reconcile ScientificObligationLedger
    ledger_path = out / "OBLIGATION_LEDGER.json"
    ledger = initialize_x9_obligation_ledger(ledger_path, source_commit=src_commit, include_historical=True)
    if full_zip_audit.get("passed", False) and len(receipts) > 0:
        ledger.transition(
            "CARRY_X8_WEIGHT_CUSTODY",
            "COMPLETED",
            evidence_sha256=full_audit_sha,
            note="Verified binary checkpoint.pt files inside ELENDRIL_V8_X9A_FULL.zip",
        )
    if handoff_path.is_file():
        ledger.transition(
            "CARRY_X7B_CONFIRMATION_HANDOFF",
            "COMPLETED",
            evidence_sha256=handoff_sha,
            note="X9A_TO_X9B_HANDOFF.json generated strictly from dev metrics + historical inventory written",
        )
    # Mark satisfied X9A primary obligations if their required jobs completed
    for ob_id, ob in list(ledger.obligations.items()):
        if ob.status != "PENDING" or not ob.required_job_ids:
            continue
        if all(jid in receipts for jid in ob.required_job_ids):
            ledger.transition(
                ob_id,
                "COMPLETED",
                evidence_sha256=full_audit_sha,
                note=f"All {len(ob.required_job_ids)} required X9A jobs completed and archived.",
            )

    ob_summary = ledger.evaluate_completion(
        completed_job_ids=sorted(receipts.keys()),
        total_registered_jobs=len(all_jobs),
        confirmation_executed=False,
        verified_evidence={"full_zip_binary_audit": full_zip_audit, "handoff_sha256": handoff_sha},
    )

    final_status = sanitize_for_json(
        {
            "schema": "anra-x9a-final-status-v1",
            "mode": mode,
            "status": archive_status if not failures else "FAILED",
            "source_commit": src_commit,
            "registry_digest_x9a": registry_digest("X9A"),
            "registered_jobs": len(all_jobs),
            "selected_jobs": len(selected_jobs),
            "completed_jobs": len(receipts),
            "failures": failures,
            "preempted": preempted,
            "gauntlet_routing_log": routing_log,
            "exposure_audits": {k: bool(v.get("passed", False)) for k, v in exposure_audits.items()},
            "full_zip_binary_audit": full_zip_audit,
            "obligation_completion": ob_summary,
            "archives": archives,
        }
    )
    write_json_safe(out / "FINAL_STATUS.json", final_status, indent=2, atomic=True)
    return final_status


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ELENDRIL V8-X9A Launcher")
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--cpu-canary", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", type=str, default="work/x9a")
    parser.add_argument("--resume-input", action="append", default=[])
    parser.add_argument("--max-minutes", type=float, default=540.0)
    parser.add_argument("--reserve-minutes", type=float, default=45.0)
    parser.add_argument("--devices", type=str, default="")
    parser.add_argument("--scale-override", type=str, default="")
    parser.add_argument("--updates-override", type=int, default=None)
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--eval-per-panel", type=int, default=12)
    parser.add_argument("--kaggle-input-root", type=str, default="/kaggle/input")
    args = parser.parse_args(argv)

    if args.inventory:
        jobs = build_x9_registry("X9A")
        stages: dict[str, int] = {}
        for j in jobs:
            stages[j.stage] = stages.get(j.stage, 0) + 1
        print(
            dump_json_safe(
                {
                    "schema": "anra-x9a-inventory-v1",
                    "partition": "X9A",
                    "total_jobs": len(jobs),
                    "registry_digest": registry_digest("X9A"),
                    "stage_counts": stages,
                    "jobs": [j.to_dict() for j in jobs],
                }
            )
        )
        return 0

    if args.preflight_only:
        rep = run_preflight(args.output, kaggle_input_root=args.kaggle_input_root)
        print(dump_json_safe({"schema": rep["schema"], "passed": rep["passed"], "registry_digest_x9a": rep["registry_digest_x9a"]}))
        return 0 if rep.get("passed", False) else 2

    devs = [d.strip() for d in args.devices.split(",") if d.strip()] if args.devices else None
    mode = "cpu_canary" if args.cpu_canary else "full"
    res = run_campaign(
        output_dir=args.output,
        mode=mode,
        resume_inputs=args.resume_input,
        max_minutes=args.max_minutes,
        reserve_minutes=args.reserve_minutes,
        devices=devs,
        scale_override=(args.scale_override or None),
        updates_override=args.updates_override,
        max_jobs=args.max_jobs,
        eval_per_panel=args.eval_per_panel,
        kaggle_input_root=args.kaggle_input_root,
    )
    print(
        dump_json_safe(
            {
                "status": res["status"],
                "completed_jobs": res["completed_jobs"],
                "selected_jobs": res["selected_jobs"],
                "full_zip_verified": res["full_zip_binary_audit"]["passed"],
            }
        )
    )
    ok = bool(not res["failures"] and res["full_zip_binary_audit"]["passed"])
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
