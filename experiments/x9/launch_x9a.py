"""X9A production & canary launcher: Dual-T4 production preflight, measured admission, GAUNTLET v2 & FULL custody."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
import multiprocessing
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
    CampaignOrchestrator,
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
    screen_historical_checkpoints,
)
from experiments.x9.hx_pack import run_hx01_hx13_suite, run_x8_defect_regression_suite
from experiments.x9.models import X9_ALL_ARCHITECTURES, build_x9_model, x9_parameter_parity_report
from experiments.x9.objectives import build_runtime_optimizer_receipt, build_x9_optimizer, compute_x9_loss
from experiments.x9.plan import (
    X9JobSpec,
    X9_PREREGISTERED_CORRECTIVE_RULES,
    build_x9_registry,
    initialize_x9_obligation_ledger,
    registry_digest,
)
from experiments.x9.worker import run_x9_job


def _run_x9_job_process_entry(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker entrypoint giving each lane isolated OS/CUDA/CPU RNG & context."""
    return run_x9_job(**kwargs)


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
            del m
            if use_amp:
                torch.cuda.empty_cache()
        except Exception as exc:
            all_ok = False
            results.append({"architecture": arch, "passed": False, "error": f"{type(exc).__name__}: {exc}"})
    return {"passed": all_ok, "device": str(dev), "checked_architectures": len(results), "results": results}


def qualify_production_configs(
    jobs: Sequence[X9JobSpec] | None = None,
    *,
    devices: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Qualify every distinct production config (architecture, scale, objective, optimizer, recipe, continual_mode).

    On CUDA, verifies BOTH cuda:0 and cuda:1 (all available GPUs) at actual production S9/S20 scales
    using FP16 autocast + GradScaler. On CPU, verifies all distinct configs at tiny scale plus S9/S20
    construction/parity, explicitly reporting cuda_production_qualified=False (never faking CUDA).
    """
    reg_jobs = list(jobs) if jobs is not None else build_x9_registry("X9A")
    unique_configs: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, str, str, str, str, str]] = set()
    for j in reg_jobs:
        sig = (j.architecture, j.scale, j.objective, j.optimizer, j.recipe, j.continual_mode)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        unique_configs.append(
            {
                "architecture": j.architecture,
                "scale": j.scale,
                "objective": j.objective,
                "optimizer": j.optimizer,
                "recipe": j.recipe,
                "continual_mode": j.continual_mode,
                "microbatch": int(j.microbatch),
            }
        )

    cuda_avail = torch.cuda.is_available() and torch.cuda.device_count() > 0
    if devices is not None:
        target_devices = list(devices)
    elif cuda_avail:
        target_devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    else:
        target_devices = ["cpu"]

    results: list[dict[str, Any]] = []
    all_passed = True

    for dev_str in target_devices:
        dev = torch.device(dev_str)
        use_amp = dev.type == "cuda"
        for cfg in unique_configs:
            run_scale = cfg["scale"] if use_amp else "tiny"
            mb = cfg["microbatch"] if use_amp else min(4, cfg["microbatch"])
            try:
                if use_amp:
                    torch.cuda.reset_peak_memory_stats(dev)
                cases = x9_training_batch(7, 0, recipe=cfg["recipe"], batch_size=mb)
                model = build_x9_model(cfg["architecture"], scale=run_scale, seed=7).to(dev)
                opt = build_x9_optimizer(model, optimizer_name=cfg["optimizer"], lr=1e-4, weight_decay=0.01)
                opt_receipt = build_runtime_optimizer_receipt(opt)
                scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

                model.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss, _ = compute_x9_loss(model, cases, objective=cfg["objective"])
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                model.eval()
                gen = model.generate_bytes_batch([str(cases[0]["prompt"])], max_new_bytes_list=[16])
                mc_ok = True
                if hasattr(model, "execute_metacognitive_inference"):
                    mc = model.execute_metacognitive_inference(
                        str(cases[0]["prompt"]),
                        max_steps=1,
                        max_new_bytes=8,
                    )
                    mc_ok = isinstance(mc, Mapping) and len(mc.get("actions", ())) >= 1
                peak_vram = int(torch.cuda.max_memory_allocated(dev)) if use_amp else 0
                ok = (
                    bool(torch.isfinite(loss))
                    and isinstance(gen, list)
                    and len(gen) == 1
                    and isinstance(gen[0], str)
                    and mc_ok
                )
                results.append(
                    {
                        **cfg,
                        "device": dev_str,
                        "tested_scale": run_scale,
                        "fp16_autocast_tested": use_amp,
                        "passed": ok,
                        "loss": float(loss.detach().item()),
                        "optimizer_class": opt_receipt["optimizer_class"],
                        "peak_vram_bytes": peak_vram,
                    }
                )
                if not ok:
                    all_passed = False
                del model, opt
                if use_amp:
                    torch.cuda.empty_cache()
            except Exception as exc:
                all_passed = False
                results.append(
                    {
                        **cfg,
                        "device": dev_str,
                        "tested_scale": run_scale,
                        "fp16_autocast_tested": use_amp,
                        "passed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    return sanitize_for_json(
        {
            "schema": "anra-x9a-production-config-qualification-v1",
            "passed": all_passed,
            "unique_config_count": len(unique_configs),
            "devices_qualified": target_devices,
            "cuda_production_qualified": bool(all_passed and cuda_avail and all(d.startswith("cuda") for d in target_devices)),
            "dual_gpu_qualified": bool(all_passed and cuda_avail and torch.cuda.device_count() >= 2),
            "pending_dual_t4_preflight": not cuda_avail,
            "results": results,
        }
    )


def run_preflight(
    output_dir: str | Path,
    *,
    kaggle_input_root: str | Path = "/kaggle/input",
    devices: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run Tier-1 donors, HX01-HX13, REG_X8, parity, split custody, 18-arch smoke & all production configs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    donors = run_donor_tier1_verification()
    hx = run_hx01_hx13_suite()
    reg = run_x8_defect_regression_suite()
    parity_s9 = x9_parameter_parity_report("S9")
    parity_s20 = x9_parameter_parity_report("S20")
    splits = audit_x9_split_custody()
    arch_smoke = _smoke_all_architectures_u0000_fp16_0xb5("cuda:0" if torch.cuda.is_available() else "cpu")
    prod_qual = qualify_production_configs(build_x9_registry("X9A"), devices=devices)
    hist_inv = discover_and_inventory_historical_inputs(kaggle_input_root)
    write_json_safe(out / "HISTORICAL_INVENTORY.json", hist_inv, indent=2, atomic=True)

    passed = bool(
        donors.get("all_passed", False)
        and hx.get("all_passed", False)
        and reg.get("all_passed", False)
        and parity_s9.get("all_passed", False)
        and parity_s20.get("all_passed", False)
        and splits.get("passed", False)
        and arch_smoke.get("passed", False)
        and prod_qual.get("passed", False)
    )
    report = sanitize_for_json(
        {
            "schema": "anra-x9a-preflight-v2",
            "passed": passed,
            "source_commit": current_source_commit(),
            "registry_digest_x9a": registry_digest("X9A"),
            "donor_verification": donors,
            "hx01_hx13": hx,
            "x8_defect_regressions": reg,
            "s9_param_parity": parity_s9,
            "s20_param_parity": parity_s20,
            "split_custody": splits,
            "arch_smoke": arch_smoke,
            "production_config_qualification": prod_qual,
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
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Recover verified COMPLETED and INTERRUPTED checkpoints/receipts from output_dir and --resume-input."""
    completed: dict[str, dict[str, Any]] = {}
    interrupted: dict[str, dict[str, Any]] = {}

    def _try_ingest_dir(candidate_root: Path) -> None:
        if not candidate_root.exists():
            return
        for rec_path in sorted(candidate_root.rglob("receipt.json")):
            try:
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            jid = str(rec.get("job_id", ""))
            status = str(rec.get("status", ""))
            if jid not in valid_job_ids or status not in ("COMPLETED", "INTERRUPTED"):
                continue
            if str(rec.get("source_commit", "")) != source_commit:
                continue
            src_ckpt = rec_path.parent / str(rec.get("checkpoint_path", "checkpoint.pt"))
            if not src_ckpt.is_file():
                continue
            sha = hashlib.sha256(src_ckpt.read_bytes()).hexdigest()
            if sha != str(rec.get("checkpoint_sha256", "")):
                continue

            dst_dir = output_dir / "jobs" / jid
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_ckpt = dst_dir / "checkpoint.pt"
            if src_ckpt.resolve() != dst_ckpt.resolve():
                shutil.copy2(src_ckpt, dst_ckpt)
            rec["checkpoint_abs_path"] = str(dst_ckpt)
            write_json_safe(dst_dir / "receipt.json", rec, indent=2, atomic=True)
            if status == "COMPLETED":
                interrupted.pop(jid, None)
                completed[jid] = rec
            elif jid not in completed:
                interrupted[jid] = rec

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
    return completed, interrupted


def profile_scale_latency(
    scales: Sequence[str],
    device_str: str = "cpu",
    *,
    updates: int = 2,
) -> dict[str, float]:
    """Measure real per-update wall seconds per model scale on the target device for runtime admission."""
    dev = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    use_amp = dev.type == "cuda"
    timings: dict[str, float] = {}
    for sc in sorted(set(scales)):
        mb = 4 if sc in ("S20", "S50") else (8 if sc == "S9" else 2)
        cases = x9_training_batch(7, 0, recipe="curator_v2", batch_size=mb)
        model = build_x9_model("X9-S9-Ref", scale=sc, seed=7).to(dev)
        opt = build_x9_optimizer(model, optimizer_name="adamw", lr=1e-4, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        model.train()
        t0 = time.perf_counter()
        n = max(1, int(updates))
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss, _ = compute_x9_loss(model, cases, objective="pure-ce")
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        if use_amp:
            torch.cuda.synchronize(dev)
        dt = max(1e-4, float(time.perf_counter() - t0) / float(n))
        timings[sc] = dt
        del model, opt
        if use_amp:
            torch.cuda.empty_cache()
    return timings


def _admit_with_orchestrator(
    pending_jobs: Sequence[X9JobSpec],
    interrupted_receipts: Mapping[str, Mapping[str, Any]],
    *,
    output_dir: Path,
    source_commit: str,
    max_minutes: float,
    reserve_minutes: float,
    parallel_workers: int,
    measured_spu_by_scale: Mapping[str, float],
    scale_override: str | None = None,
    updates_override: int | None = None,
) -> dict[str, Any]:
    """Use Palantiri CampaignOrchestrator.admit_slice with measured scale timings & remaining updates."""
    if not pending_jobs:
        return {"admitted_job_ids": [], "deferred_job_ids": [], "measured_spu_by_scale": dict(measured_spu_by_scale)}

    orch = CampaignOrchestrator(
        campaign_id="ELENDRIL-V8-X9A",
        source_commit=source_commit,
        work_dir=output_dir,
        max_minutes=max_minutes,
        reserve_minutes=reserve_minutes,
    )
    session_jobs = []
    per_job_spu: dict[str, float] = {}
    disk_by_group: dict[str, int] = {}
    for j in pending_jobs:
        eff_scale = str(scale_override or j.scale)
        tot_u = int(updates_override if updates_override is not None else j.updates)
        done_u = int(interrupted_receipts.get(j.job_id, {}).get("completed_updates", 0))
        rem_u = max(1, tot_u - done_u)
        sj = replace(j.to_session_job(source_commit=source_commit), updates=rem_u)
        session_jobs.append(sj)
        per_job_spu[j.job_id] = float(measured_spu_by_scale.get(eff_scale, next(iter(measured_spu_by_scale.values()))))
        # Exact-resume optimizer state plus a second copy in the FULL export.
        disk_by_group[j.scale] = (512 if eff_scale == "S20" else 256) * 1024 * 1024

    default_spu = float(next(iter(measured_spu_by_scale.values())))
    plan = orch.admit_slice(
        session_jobs,
        measured_seconds_per_update=default_spu,
        per_job_disk_bytes=256 * 1024 * 1024,
        parallel_workers=parallel_workers,
        per_job_seconds_per_update=per_job_spu,
        per_job_disk_bytes_by_group=disk_by_group,
        allow_backfill=True,
    )
    return {
        **dict(plan),
        "measured_spu_by_scale": dict(measured_spu_by_scale),
    }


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
    packaged_receipts: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Re-open ELENDRIL_V8_X9A_FULL.zip and verify every packaged job's .pt checkpoint exists & matches SHA-256."""
    if not full_zip_path.is_file():
        return {"passed": False, "error": f"missing full zip: {full_zip_path}", "verified_checkpoints": 0}
    verified_count = 0
    missing: list[str] = []
    sha_mismatches: list[str] = []
    with zipfile.ZipFile(full_zip_path, "r") as zf:
        names = set(zf.namelist())
        for jid, rec in sorted(packaged_receipts.items()):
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
        "expected_checkpoints": len(packaged_receipts),
        "verified_checkpoints": verified_count,
        "missing_members": missing,
        "sha_mismatches": sha_mismatches,
        "passed": (verified_count == len(packaged_receipts)) and not missing and not sha_mismatches,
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
    hist_budget_seconds: float | None = None,
    interrupt_after_updates: int | None = None,
) -> dict[str, Any]:
    """Execute X9A campaign with measured admission, isolated RNGs, safe interruption & FULL custody."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    src_commit = current_source_commit()
    started_epoch = time.time()
    if mode == "full":
        started_epoch = float(os.environ.get("X9A_SESSION_STARTED_EPOCH", started_epoch))
    campaign_deadline_epoch = started_epoch + max(0.0, float(max_minutes) - float(reserve_minutes)) * 60.0

    all_jobs = build_x9_registry("X9A")
    if mode == "cpu_canary":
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
    receipts, interrupted_receipts = _recover_verified_receipts(out, resume_inputs, valid_ids, src_commit)

    # Historical selective extraction & unbounded budget-aware GAUNTLET v2 screening
    hist_inv = discover_and_inventory_historical_inputs(kaggle_input_root)
    write_json_safe(out / "HISTORICAL_INVENTORY.json", hist_inv, indent=2, atomic=True)
    screen_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    eff_hist_budget = float(
        hist_budget_seconds
        if hist_budget_seconds is not None
        else min(2700.0, max(30.0, float(max_minutes) * 60.0 * 0.12))
    )
    hist_screen = screen_historical_checkpoints(
        hist_inv,
        extract_root=out / "historical_extracted",
        budget_seconds=min(eff_hist_budget, max(0.0, campaign_deadline_epoch - time.time())),
        device=screen_dev,
        eval_out_dir=out / "historical_gauntlet_eval",
        run_full_gauntlet_t2=(mode != "cpu_canary"),
    )
    write_json_safe(out / "HISTORICAL_SCREENING.json", hist_screen, indent=2, atomic=True)

    # Resolve devices
    if devices:
        dev_lanes = list(devices)
    elif torch.cuda.is_available():
        dev_lanes = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    else:
        dev_lanes = ["cpu"]

    # Measured runtime admission using real timing probes per active scale
    pending: dict[str, X9JobSpec] = {j.job_id: j for j in selected_jobs if j.job_id not in receipts}
    scales_to_profile = sorted({str(scale_override or j.scale) for j in pending.values()}) if pending else []
    measured_spu = profile_scale_latency(scales_to_profile, dev_lanes[0]) if scales_to_profile else {"S9": 0.1}
    remaining_minutes = max(0.0, float(max_minutes) - (time.time() - started_epoch) / 60.0)
    admission_plan = _admit_with_orchestrator(
        list(pending.values()) if remaining_minutes > float(reserve_minutes) else [],
        interrupted_receipts,
        output_dir=out,
        source_commit=src_commit,
        max_minutes=max(remaining_minutes, float(reserve_minutes) + 0.05),
        reserve_minutes=reserve_minutes,
        parallel_workers=len(dev_lanes),
        measured_spu_by_scale=measured_spu,
        scale_override=scale_override,
        updates_override=updates_override,
    )
    write_json_safe(out / "RUNTIME_ADMISSION_PLAN.json", admission_plan, indent=2, atomic=True)

    admitted_set = set(admission_plan.get("admitted_job_ids", pending.keys()))
    deferred_ids = [jid for jid in pending if jid not in admitted_set]
    for d_id in deferred_ids:
        pending.pop(d_id, None)

    deadline_epoch = campaign_deadline_epoch
    deadline = time.monotonic() + max(0.0, deadline_epoch - time.time())
    routing_log: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    preempted = bool(deferred_ids)

    def _deps_satisfied(job: X9JobSpec) -> bool:
        for dep in job.depends_on:
            if dep in valid_ids and dep not in receipts:
                return False
        return True

    in_flight: dict[Future[dict[str, Any]], tuple[str, str]] = {}
    free_lanes = list(dev_lanes)
    mp_ctx = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(max_workers=len(dev_lanes), mp_context=mp_ctx) as pool:
        while pending or in_flight:
            if time.monotonic() >= deadline and not in_flight:
                preempted = True
                break

            if time.monotonic() < deadline:
                # Prioritize continuing any interrupted job first, then topological ready jobs
                ready_ids = sorted(
                    [jid for jid, job in pending.items() if _deps_satisfied(job)],
                    key=lambda jid: (0 if jid in interrupted_receipts else 1, jid),
                )
                while free_lanes and ready_ids:
                    jid = ready_ids.pop(0)
                    job = pending.pop(jid)
                    if job.dynamic_gauntlet_routed:
                        job, r_entry = _resolve_dynamic_gauntlet_job(job, receipts, src_commit)
                        routing_log.append(r_entry)
                    lane = free_lanes.pop(0)
                    fut = pool.submit(
                        _run_x9_job_process_entry,
                        {
                            "job": job,
                            "work_dir": out,
                            "device_str": lane,
                            "source_commit": src_commit,
                            "scale_override": scale_override,
                            "updates_override": updates_override,
                            "eval_per_panel": eval_per_panel,
                            "run_gauntlet_qual": run_gauntlet_qual,
                            "run_gauntlet_eval": run_gauntlet_eval,
                            "deadline_epoch": deadline_epoch,
                            "interrupt_after_updates": interrupt_after_updates,
                        },
                    )
                    in_flight[fut] = (jid, lane)

            if not in_flight:
                if pending:
                    failures.append({"error": "UNSATISFIED_DEPENDENCIES", "remaining": sorted(pending.keys())})
                break

            done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fut in done:
                jid, lane = in_flight.pop(fut)
                free_lanes.append(lane)
                try:
                    rec = fut.result()
                    if rec.get("status") == "INTERRUPTED":
                        interrupted_receipts[jid] = rec
                        preempted = True
                    else:
                        interrupted_receipts.pop(jid, None)
                        receipts[jid] = rec
                except Exception as exc:
                    failures.append({"job_id": jid, "lane": lane, "error": f"{type(exc).__name__}: {exc}"})

    write_json_safe(out / "GAUNTLET_ROUTING_LOG.json", routing_log, indent=2, atomic=True)

    # Audit matched exposure per scale group across completed jobs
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

    # Package BOTH completed AND interrupted resumable checkpoints into ELENDRIL_V8_X9A_FULL.zip
    packaged_receipts: dict[str, Mapping[str, Any]] = {**interrupted_receipts, **receipts}

    summary_files: dict[str, Path] = {
        "RUNTIME_ADMISSION_PLAN.json": out / "RUNTIME_ADMISSION_PLAN.json",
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
    for jid in sorted(packaged_receipts.keys()):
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
    full_zip_audit = _audit_full_zip_binaries(full_zip, packaged_receipts)
    write_json_safe(out / "FULL_ZIP_BINARY_AUDIT.json", full_zip_audit, indent=2, atomic=True)
    full_audit_sha = hashlib.sha256((out / "FULL_ZIP_BINARY_AUDIT.json").read_bytes()).hexdigest()

    # Reconcile ScientificObligationLedger
    ledger_path = out / "OBLIGATION_LEDGER.json"
    ledger = initialize_x9_obligation_ledger(ledger_path, source_commit=src_commit, include_historical=True)
    if full_zip_audit.get("passed", False) and len(packaged_receipts) > 0:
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
            note="X9A_TO_X9B_HANDOFF.json generated strictly from dev metrics + historical screening written",
        )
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

    verified_evidence: dict[str, Any] = {
        "historical_inventory": hist_inv,
        "handoff_manifest": handoff,
        "handoff_sha256": handoff_sha,
        "full_zip_binary_audit": full_zip_audit,
        "param_parity": {
            "S9": bool(x9_parameter_parity_report("S9").get("all_passed", False)),
            "S20": bool(x9_parameter_parity_report("S20").get("all_passed", False)),
        },
    }
    if exposure_audits:
        verified_evidence["matched_exposure"] = exposure_audits
    for ev_key in (
        "dev_comp_accuracy",
        "c4_01_causal_drop",
        "dynamic_memory_accuracy",
        "continual_retention_score",
        "optimizer_receipt",
        "step_ms",
    ):
        ev_map = {jid: rec[ev_key] for jid, rec in receipts.items() if ev_key in rec}
        if ev_map:
            verified_evidence[ev_key] = ev_map

    ob_summary = ledger.evaluate_completion(
        completed_job_ids=sorted(receipts.keys()),
        total_registered_jobs=len(all_jobs),
        confirmation_executed=False,
        verified_evidence=verified_evidence,
    )

    final_status = sanitize_for_json(
        {
            "schema": "anra-x9a-final-status-v2",
            "mode": mode,
            "status": archive_status if not failures else "FAILED",
            "source_commit": src_commit,
            "registry_digest_x9a": registry_digest("X9A"),
            "registered_jobs": len(all_jobs),
            "selected_jobs": len(selected_jobs),
            "admitted_jobs": len(admitted_set),
            "deferred_jobs": deferred_ids,
            "completed_jobs": len(receipts),
            "interrupted_jobs": sorted(interrupted_receipts.keys()),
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
    parser.add_argument("--hist-budget-seconds", type=float, default=None)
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

    devs = [d.strip() for d in args.devices.split(",") if d.strip()] if args.devices else None

    if args.full:
        input_root = Path(args.kaggle_input_root)
        if input_root.is_dir():
            args.resume_input.extend(
                str(p) for p in sorted(input_root.rglob("ELENDRIL_V8_X9A_FULL.zip"))
            )
        explicit_resume = os.environ.get("PLANTHIR_RESUME_INPUT")
        if explicit_resume:
            args.resume_input.append(explicit_resume)
        args.resume_input = list(dict.fromkeys(args.resume_input))

    if args.preflight_only:
        rep = run_preflight(args.output, kaggle_input_root=args.kaggle_input_root, devices=devs)
        print(
            dump_json_safe(
                {
                    "schema": rep["schema"],
                    "passed": rep["passed"],
                    "registry_digest_x9a": rep["registry_digest_x9a"],
                    "production_configs_qualified": rep["production_config_qualification"]["unique_config_count"],
                    "dual_gpu_qualified": rep["production_config_qualification"]["dual_gpu_qualified"],
                }
            )
        )
        return 0 if rep.get("passed", False) else 2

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
        hist_budget_seconds=args.hist_budget_seconds,
    )
    print(
        dump_json_safe(
            {
                "status": res["status"],
                "completed_jobs": res["completed_jobs"],
                "interrupted_jobs": len(res.get("interrupted_jobs", ())),
                "selected_jobs": res["selected_jobs"],
                "full_zip_verified": res["full_zip_binary_audit"]["passed"],
            }
        )
    )
    ok = bool(not res["failures"] and res["full_zip_binary_audit"]["passed"])
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
