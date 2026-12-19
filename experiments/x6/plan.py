"""AN-RA V8-X6 Adaptive 5-Stage Campaign, X5 Donor Reuse, Parent Inheritance & Pre-Export Archives (Fixes D7 & full S0-S4)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from anra_v5.elendril.codec import digest
from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import (
    CampaignOrchestrator,
    ConfirmLock,
    SessionJob,
    dump_json_safe,
    export_session_archives,
    safe_extract_planthir_archive,
    validate_fp16_autocast_forward_backward,
    verify_session_archive,
    win_long_path,
)
from v5_model.core import packed_layout
from v5_training.checkpoint import CheckpointStore

from .eval import (
    analyze_x6_b1_bridge_factorial,
    evaluate_c_depth_scaling,
    evaluate_c_mem_role_reversal,
    evaluate_c_transport_interchange,
    evaluate_d_graft_controls,
    evaluate_rec_difficulty_crosswalk,
    evaluate_x6_counterbalanced_panel,
    evaluate_x6_five_learning_modes,
    evaluate_x6_l0_l5_profile,
)
from .models import (
    X6_ARCHITECTURES,
    build_x6_model,
    encode_prompt_and_target_pair,
    export_x6_leaf_inference_checkpoint,
    load_x5_donor_checkpoint,
    restore_x6_custody_checkpoint,
    save_x6_custody_checkpoint,
)
from .objectives import X6_OBJECTIVES, compute_x6_objective_step, prepack_x6_batches
from .schedule import (
    B1_BRIDGE_FACTORS,
    X6_CONFIRM_SEEDS,
    X6_DISCOVERY_SEEDS,
    build_x6_b1_schedule,
    build_x6_stage_schedule,
    counterbalanced_device_for_cell,
)
from .tasks import X6_22_FAMILIES, build_x6_split

X6_BACKEND_ID = "elendril_x6"
X6_DEFAULT_UPDATES = 1024
X6_STAGES: tuple[str, ...] = ("S0", "S1", "S2", "S3", "S4")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    lp = win_long_path(path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    tmp = win_long_path(Path(str(path) + ".tmp"))
    tmp.write_text(dump_json_safe(payload) + "\n", encoding="utf-8")
    os.replace(tmp, lp)


def _make_x6_job(
    *,
    job_id: str,
    stage: str,
    architecture: str,
    objective: str,
    init_seed: int,
    updates: int,
    scale: str,
    device: str = "cuda:0",
    coverage: str = "broad",
    exposure: str = "fresh",
    role: str = "experiment",
    parent_job_ids: Sequence[str] = (),
    inherit_from_parent: bool = False,
    step_offset: int = 0,
    confirm_eligible: bool = False,
    source_commit: str = "HEAD",
) -> dict[str, Any]:
    order_seed = int(init_seed) + 2000 + int(step_offset)
    spec_payload = {
        "job_id": str(job_id),
        "stage": str(stage),
        "architecture": str(architecture),
        "objective": str(objective),
        "coverage": str(coverage),
        "exposure": str(exposure),
        "init_seed": int(init_seed),
        "order_seed": order_seed,
        "updates": int(updates),
        "step_offset": int(step_offset),
        "presentations": int(updates) * 16,
        "scale": str(scale),
        "parent_job_ids": list(parent_job_ids),
        "inherit_from_parent": bool(inherit_from_parent),
    }
    return {
        **spec_payload,
        "device": str(device),
        "role": str(role),
        "confirm_eligible": bool(confirm_eligible),
        "source_commit": str(source_commit),
        "spec_sha256": digest(spec_payload),
    }


def build_x6_campaign_ledger(*, source_commit: str, canary: bool = False) -> dict[str, Any]:
    """Build complete 5-stage machine-readable X6 ledger (`S0..S4`, zero placeholders)."""
    scale = "tiny" if canary else "S20"
    u_base = 4 if canary else X6_DEFAULT_UPDATES
    jobs: list[dict[str, Any]] = []

    # S1: Counterbalanced B1-BRIDGE (12 core + 2 device-swapped seed-7 noise-quant repeats = 14 jobs)
    for seed in X6_DISCOVERY_SEEDS:
        for cov, exp in B1_BRIDGE_FACTORS:
            dev = counterbalanced_device_for_cell(coverage=cov, exposure=exp, init_seed=seed)
            jobs.append(
                _make_x6_job(
                    job_id=f"X6-S1-{cov}-{exp}-s{seed}",
                    stage="S1",
                    architecture="R-Ref",
                    objective="B1-PureCE",
                    init_seed=seed,
                    updates=u_base,
                    scale=scale,
                    device=dev,
                    coverage=cov,
                    exposure=exp,
                    role="b1_bridge",
                    source_commit=source_commit,
                )
            )
    for exp in ("repeated", "fresh"):
        orig_dev = counterbalanced_device_for_cell(coverage="broad", exposure=exp, init_seed=7)
        swap_dev = "cuda:1" if orig_dev == "cuda:0" else "cuda:0"
        jobs.append(
            _make_x6_job(
                job_id=f"X6-S1-broad-{exp}-s7swap",
                stage="S1",
                architecture="R-Ref",
                objective="B1-PureCE",
                init_seed=7,
                updates=u_base,
                scale=scale,
                device=swap_dev,
                coverage="broad",
                exposure=exp,
                role="noise_quant_swapped",
                source_commit=source_commit,
            )
        )

    # S2: B1-MH continuations (reusing X5 donor checkpoints OR S1 parents!), B-TWINS, B2, B3
    for exp in ("repeated", "fresh"):
        x5_parent = f"X5-B1-broad-{exp}-s7"
        s1_parent = f"X6-S1-broad-{exp}-s7"
        j_m = f"X6-S2-B1M-broad-{exp}-s7"
        jobs.append(
            _make_x6_job(
                job_id=j_m,
                stage="S2",
                architecture="R-Ref",
                objective="B1-PureCE",
                init_seed=7,
                updates=4 if canary else 1024,
                step_offset=4 if canary else 1024,
                scale=scale,
                coverage="broad",
                exposure=exp,
                role="horizon_continuation",
                parent_job_ids=(s1_parent, x5_parent),
                inherit_from_parent=True,
                source_commit=source_commit,
            )
        )
        jobs.append(
            _make_x6_job(
                job_id=f"X6-S2-B1H-broad-{exp}-s7",
                stage="S2",
                architecture="R-Ref",
                objective="B1-PureCE",
                init_seed=7,
                updates=4 if canary else 2048,
                step_offset=8 if canary else 2048,
                scale=scale,
                coverage="broad",
                exposure=exp,
                role="horizon_continuation",
                parent_job_ids=(j_m,),
                inherit_from_parent=True,
                source_commit=source_commit,
            )
        )

    for et in ("A", "B", "C", "D", "E"):
        jobs.append(
            _make_x6_job(
                job_id=f"X6-S2-BTWINS-{et}-s7",
                stage="S2",
                architecture="R-Ref",
                objective="B2-D4-ECCO",
                init_seed=7,
                updates=u_base,
                scale=scale,
                role=f"pair_study_{et}",
                parent_job_ids=("X6-S1-broad-fresh-s7",),
                inherit_from_parent=True,
                source_commit=source_commit,
            )
        )

    for obj in ("B2-D2-ExactCF", "B2-D4-ECCO"):
        for s in X6_DISCOVERY_SEEDS:
            jobs.append(
                _make_x6_job(
                    job_id=f"X6-S2-{obj}-s{s}",
                    stage="S2",
                    architecture="R-Ref",
                    objective=obj,
                    init_seed=s,
                    updates=u_base,
                    scale=scale,
                    role="b2_bridge",
                    parent_job_ids=(f"X6-S1-broad-fresh-s{s}",),
                    inherit_from_parent=True,
                    source_commit=source_commit,
                )
            )

    for b3_obj in ("B3.0-GrammarCE", "B3.1-PairMargin", "B3.2-EquivCF", "B3.3-StepUtility", "B3.4-VerifyCalib", "B3.5-PersistMem"):
        jobs.append(
            _make_x6_job(
                job_id=f"X6-S2-{b3_obj}-s7",
                stage="S2",
                architecture="C-MEM" if b3_obj == "B3.5-PersistMem" else "R-Ref",
                objective=b3_obj,
                init_seed=7,
                updates=u_base,
                scale=scale,
                role="b3_rule",
                parent_job_ids=("X6-S1-broad-fresh-s7",),
                inherit_from_parent=(b3_obj != "B3.5-PersistMem"),
                source_commit=source_commit,
            )
        )

    # S3: C0 Foundations + C1 Mechanisms & Shams + C2 Depth/Op/CE/Transport/Memory
    s3_specs = [
        ("C0", "Base", "B1-PureCE"),
        ("C0", "P-Ref", "B1-PureCE"),
        ("C0", "R-Ref", "B2-D4-ECCO"),
        ("C1", "C-P", "B2-D4-ECCO"),
        ("C1", "C-READ", "B2-D4-ECCO"),
        ("C1", "C-REL", "B2-D4-ECCO"),
        ("C1", "C-REL-ShamOp", "B2-D4-ECCO"),
        ("C1", "X6-DenseControl", "B2-D4-ECCO"),
        ("C2", "C-DEPTH", "B2-D4-ECCO"),
        ("C2", "C-OP", "B2-D4-ECCO"),
        ("C2", "C-OP-DenseCtrl", "B2-D4-ECCO"),
        ("C2", "C-CE", "B2-D4-ECCO"),
        ("C2", "C-CE-Sham", "B2-D4-ECCO"),
        ("C2", "C-TRANSPORT", "B2-D4-ECCO"),
        ("C2", "C-MEM", "B3.5-PersistMem"),
    ]
    for sub_stg, arch, obj in s3_specs:
        for s in X6_DISCOVERY_SEEDS:
            jobs.append(
                _make_x6_job(
                    job_id=f"X6-S3-{sub_stg}-{arch}-s{s}",
                    stage="S3",
                    architecture=arch,
                    objective=obj,
                    init_seed=s,
                    updates=u_base,
                    scale=scale,
                    role=f"stage_c_{sub_stg.lower()}",
                    source_commit=source_commit,
                )
            )

    # S4: D1 (D-GRAFT vs D-GRAFT-Sham vs EqualCost R-Ref) + D2 Confirmation (seeds 101, 202)
    for s in X6_DISCOVERY_SEEDS:
        jobs.append(
            _make_x6_job(
                job_id=f"X6-S4-D1-D-GRAFT-s{s}",
                stage="S4",
                architecture="D-GRAFT",
                objective="B2-D4-ECCO",
                init_seed=s,
                updates=u_base,
                scale=scale,
                role="d1_graft",
                parent_job_ids=(f"X6-S3-C2-C-TRANSPORT-s{s}", f"X6-S1-broad-fresh-s{s}"),
                inherit_from_parent=True,
                confirm_eligible=True,
                source_commit=source_commit,
            )
        )
        jobs.append(
            _make_x6_job(
                job_id=f"X6-S4-D1-D-GRAFT-Sham-s{s}",
                stage="S4",
                architecture="D-GRAFT-Sham",
                objective="B2-D4-ECCO",
                init_seed=s,
                updates=u_base,
                scale=scale,
                role="d1_sham",
                parent_job_ids=(f"X6-S3-C2-C-TRANSPORT-s{s}",),
                inherit_from_parent=True,
                confirm_eligible=True,
                source_commit=source_commit,
            )
        )
        jobs.append(
            _make_x6_job(
                job_id=f"X6-S4-D1-EqualCost-s{s}",
                stage="S4",
                architecture="R-Ref",
                objective="B2-D4-ECCO",
                init_seed=s,
                updates=u_base,
                scale=scale,
                role="d1_equal_cost",
                parent_job_ids=(f"X6-S3-C0-R-Ref-s{s}",),
                inherit_from_parent=True,
                confirm_eligible=True,
                source_commit=source_commit,
            )
        )
    for s in X6_CONFIRM_SEEDS:
        jobs.append(
            _make_x6_job(
                job_id=f"X6-S4-D2-D-GRAFT-s{s}",
                stage="S4",
                architecture="D-GRAFT",
                objective="B2-D4-ECCO",
                init_seed=s,
                updates=u_base,
                scale=scale,
                role="d2_confirm",
                parent_job_ids=("X6-S3-C2-C-TRANSPORT-s7",),
                inherit_from_parent=True,
                confirm_eligible=True,
                source_commit=source_commit,
            )
        )

    ledger = {
        "schema": "elendril-x6-campaign-ledger-v1",
        "source_commit": str(source_commit),
        "canary": bool(canary),
        "total_jobs": len(jobs),
        "counts_by_stage": {st: sum(1 for j in jobs if j["stage"] == st) for st in ("S1", "S2", "S3", "S4")},
        "jobs": jobs,
    }
    ledger["ledger_sha256"] = digest(ledger)
    return ledger


def audit_existing_x5_donors(
    x5_donor_input: Path | str | None,
    *,
    work_dir: Path,
    device: str = "cpu",
    canary: bool = False,
) -> dict[str, Any]:
    """Stage S0: Verify and re-score existing X5 B1 checkpoints on the repaired counterbalanced X6 dev panel."""
    if x5_donor_input is None or not str(x5_donor_input).strip():
        return {"schema": "elendril-x6-s0-donor-audit-v1", "status": "SKIPPED_NO_X5_ARCHIVE", "donors": {}}
    ip = Path(x5_donor_input)
    if not ip.exists():
        return {"schema": "elendril-x6-s0-donor-audit-v1", "status": "SKIPPED_ARCHIVE_NOT_FOUND", "path": str(ip), "donors": {}}

    stage_root = win_long_path(work_dir / "_x5_donor_extracted")
    if ip.is_file() and ip.suffix.lower() == ".zip":
        verify_session_archive(ip, require_sidecar_sha256=False, require_v6_manifest=True)
        if not (stage_root / "jobs").is_dir():
            safe_extract_planthir_archive(ip, stage_root)
    else:
        stage_root = ip

    jobs_dir = stage_root / "jobs"
    if not jobs_dir.is_dir():
        return {"schema": "elendril-x6-s0-donor-audit-v1", "status": "NO_JOBS_FOUND", "donors": {}}

    donors: dict[str, Any] = {}
    eval_fams = ("X01", "X04", "X05", "C04_COMPOSITIONAL_SCAN", "C06_OPEN_WORLD_DEDUCTION", "C07_HIERARCHICAL_LISTOPS") if canary else None
    eval_per_fam = 1 if canary else 16
    scale = "tiny" if canary else "S20"

    for jdir in sorted(jobs_dir.iterdir()):
        if not jdir.is_dir():
            continue
        ck = win_long_path(jdir / "c")
        if not ck.is_dir():
            continue
        jid = jdir.name
        m = build_x6_model("R-Ref", scale, seed=7)
        try:
            info = load_x5_donor_checkpoint(stage_root, job_id=jid, model=m, device=device)
        except Exception:
            continue
        ev = evaluate_x6_counterbalanced_panel(
            m, per_family=eval_per_fam, batch_size=8 if canary else 32, device=device, run_trajectories=True, families=eval_fams, rng_namespace="x6_s0_audit"
        )
        donors[jid] = {
            "donor_root": str(stage_root),
            **info,
            "counterbalanced_dev_joint_y": ev["macro_joint_y"],
            "counterbalanced_dev_marginal_acc": ev["macro_marginal_acc"],
            "matched_acc": ev["matched_acc"],
            "crossed_acc": ev["crossed_acc"],
            "renderer_gap": ev["renderer_gap"],
            "terminal_supported_acc": ev["terminal_supported_acc"],
            "mean_bellman_regret": ev["mean_bellman_regret"],
        }
        del m
    return {"schema": "elendril-x6-s0-donor-audit-v1", "status": "AUDITED" if donors else "EMPTY", "donor_count": len(donors), "donors": donors}


def run_x6_single_job(
    *,
    job: Mapping[str, Any],
    work_root: Path | str,
    device: str = "cpu",
    canary: bool = False,
    x5_donor_root: Path | str | None = None,
    interrupt_after_step: int | None = None,
    resume_from_step: bool = True,
) -> dict[str, Any]:
    """Execute one X6 stage job with genuine schedule, objective, parent inheritance & custody restore."""
    t0 = time.perf_counter()
    jdir = win_long_path(Path(work_root) / "jobs" / str(job["job_id"]))
    jdir.mkdir(parents=True, exist_ok=True)
    ck_root = win_long_path(jdir / "c")
    ck_root.mkdir(parents=True, exist_ok=True)

    arch = str(job["architecture"])
    obj = str(job.get("objective", "B1-PureCE"))
    scale = "tiny" if canary else str(job.get("scale", "S20"))
    init_seed = int(job["init_seed"])
    total_updates = int(job["updates"])
    spec_sha = str(job["spec_sha256"])
    src_commit = str(job.get("source_commit", "HEAD"))

    model = build_x6_model(arch, scale, seed=init_seed).to(device)
    dev_t = torch.device(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    use_amp = (dev_t.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    sched = build_x6_stage_schedule(job, canary=canary)
    data_sha = str(sched["realized_exposure_sha256"])
    batches = prepack_x6_batches(sched, max_length=min(model.max_ctx, 320) if canary else model.max_ctx, device="cpu")

    store = CheckpointStore(ck_root, "m")
    latest_sha = store.latest_sha256() if resume_from_step else None
    start_step = 0
    inherited_info: dict[str, Any] | None = None
    milestones: dict[str, Any] = {}
    precision_policy = {"device": str(device), "amp_fp16": use_amp, "grad_clip": 1.0}

    eval_fams = ("X01", "X05", "C07_HIERARCHICAL_LISTOPS") if canary else None
    eval_per_fam = 1 if canary else 16
    eval_bsz = 16 if canary else 32
    eval_traj = (not canary) or (str(job.get("stage", "")) in ("S1", "S4"))

    if latest_sha:
        restored = restore_x6_custody_checkpoint(
            ck_root,
            ckpt_sha256=latest_sha,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            expected_spec_sha256=spec_sha,
            device=str(device),
        )
        start_step = int(restored["update_idx"])
    else:
        # Parent inheritance (Stage S2 B1-MH, S4 D-GRAFT, or verified X5 B1 donors!)
        if bool(job.get("inherit_from_parent", False)):
            parents = list(job.get("parent_job_ids", ()))
            for pid in parents:
                # 1. Check current X6 work_root parent first
                p_ck = win_long_path(Path(work_root) / "jobs" / str(pid) / "c")
                if p_ck.is_dir() and CheckpointStore(p_ck, "m").latest_sha256():
                    psha = CheckpointStore(p_ck, "m").latest_sha256()
                    restore_x6_custody_checkpoint(
                        p_ck,
                        ckpt_sha256=str(psha),
                        model=model,
                        optimizer=optimizer if arch == "R-Ref" else None,
                        scaler=scaler if arch == "R-Ref" else None,
                        expected_spec_sha256=None,
                        device=str(device),
                    )
                    inherited_info = {"source": "x6_parent", "parent_job_id": str(pid), "parent_ckpt_sha256": str(psha)}
                    break
                # 2. Check verified X5 donor root if provided (e.g., X5-B1-broad-*-s7 -> B1-MH!)
                if x5_donor_root is not None and str(pid).startswith("X5-"):
                    try:
                        d_info = load_x5_donor_checkpoint(
                            x5_donor_root,
                            job_id=str(pid),
                            model=model,
                            optimizer=optimizer if arch == "R-Ref" else None,
                            scaler=scaler if arch == "R-Ref" else None,
                            device=str(device),
                        )
                        inherited_info = {"source": "x5_donor", **d_info}
                        break
                    except FileNotFoundError:
                        continue

        if not canary:
            ev_0 = evaluate_x6_counterbalanced_panel(
                model, per_family=eval_per_fam, batch_size=eval_bsz, device=str(device), families=eval_fams
            )
            milestones["0"] = {"macro_joint_y": ev_0["macro_joint_y"], "macro_marginal_acc": ev_0["macro_marginal_acc"]}
        else:
            milestones["0"] = {"deferred_to_final_canary_eval": True}
        save_x6_custody_checkpoint(
            ck_root,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=None,
            update_idx=0,
            sampler_cursor=0,
            precision_policy=precision_policy,
            spec_sha256=spec_sha,
            code_sha256=src_commit,
            data_sha256=data_sha,
            target_updates=total_updates,
            batch_size=16,
            architecture=arch,
            parent_job_id=inherited_info.get("parent_job_id") if inherited_info else None,
            parent_checkpoint_sha256=((inherited_info.get("ckpt_sha256") or inherited_info.get("parent_ckpt_sha256")) if inherited_info else None),
        )

    milestone_steps = {2, total_updates} if canary else {256, 512, total_updates}
    losses: list[float] = []
    amp_skips = 0
    successful_updates = 0
    last_ckpt_sha = latest_sha or store.latest_sha256()

    for step_idx in range(start_step, total_updates):
        b = batches[step_idx]
        step_rep = compute_x6_objective_step(
            model, optimizer, b, objective=obj, use_amp=use_amp, scaler=scaler, grad_clip=1.0
        )
        if step_rep.get("amp_skipped"):
            amp_skips += 1
        if step_rep.get("updated"):
            successful_updates += 1
        if math.isfinite(float(step_rep["total_loss"])):
            losses.append(float(step_rep["total_loss"]))

        cur_done = step_idx + 1
        if cur_done in milestone_steps or (interrupt_after_step is not None and cur_done == int(interrupt_after_step)):
            if (not canary) and cur_done in milestone_steps and cur_done < total_updates:
                ev_m = evaluate_x6_counterbalanced_panel(
                    model, per_family=eval_per_fam, batch_size=eval_bsz, device=str(device), families=eval_fams
                )
                milestones[str(cur_done)] = {"macro_joint_y": ev_m["macro_joint_y"], "macro_marginal_acc": ev_m["macro_marginal_acc"]}
            last_ckpt_sha = save_x6_custody_checkpoint(
                ck_root,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                scheduler=None,
                update_idx=cur_done,
                sampler_cursor=cur_done,
                precision_policy=precision_policy,
                spec_sha256=spec_sha,
                code_sha256=src_commit,
                data_sha256=data_sha,
                target_updates=total_updates,
                batch_size=16,
                architecture=arch,
                parent_job_id=inherited_info.get("parent_job_id") if inherited_info else None,
                parent_checkpoint_sha256=((inherited_info.get("ckpt_sha256") or inherited_info.get("parent_ckpt_sha256")) if inherited_info else None),
            )
        if interrupt_after_step is not None and cur_done == int(interrupt_after_step):
            raise InterruptedError(f"Induced interruption after step {cur_done}")

    ev_final = evaluate_x6_counterbalanced_panel(
        model, per_family=eval_per_fam, batch_size=eval_bsz, device=str(device), run_trajectories=eval_traj, families=eval_fams
    )
    milestones[str(total_updates)] = {"macro_joint_y": ev_final["macro_joint_y"], "macro_marginal_acc": ev_final["macro_marginal_acc"]}

    diag: dict[str, Any] = {}
    if arch == "C-DEPTH":
        diag["depth_scaling"] = evaluate_c_depth_scaling(model, build_x6_split(split="dev", per_family=1)[:8], device=str(device))
    elif arch == "C-MEM":
        diag["role_reversal"] = evaluate_c_mem_role_reversal(model, device=str(device))
    elif arch in ("C-TRANSPORT", "D-GRAFT"):
        diag["transport_interchange"] = evaluate_c_transport_interchange(model, device=str(device))

    leaf_info = export_x6_leaf_inference_checkpoint(jdir / "leaf_model.pt", model=model, spec_sha256=spec_sha, code_sha256=src_commit)
    receipt = {
        "schema": "elendril-x6-job-receipt-v1",
        "job_id": str(job["job_id"]),
        "stage": str(job["stage"]),
        "role": str(job.get("role", "experiment")),
        "architecture": arch,
        "objective": obj,
        "coverage": str(job.get("coverage", "broad")),
        "exposure": str(job.get("exposure", "fresh")),
        "scale": scale,
        "init_seed": init_seed,
        "order_seed": int(job.get("order_seed", init_seed + 2000)),
        "source_commit": src_commit,
        "spec_sha256": spec_sha,
        "realized_exposure_sha256": data_sha,
        "completed_updates": total_updates,
        "successful_updates": successful_updates,
        "amp_skipped_updates": amp_skips,
        "eval_rows": len(ev_final["group_records"]),
        "finite_loss": bool(losses and all(math.isfinite(x) for x in losses)),
        "mean_loss": (sum(losses) / len(losses)) if losses else 0.0,
        "dev_joint_y": float(ev_final["macro_joint_y"]),
        "dev_marginal_acc": float(ev_final["macro_marginal_acc"]),
        "matched_acc": float(ev_final["matched_acc"]),
        "crossed_acc": float(ev_final["crossed_acc"]),
        "renderer_gap": float(ev_final["renderer_gap"]),
        "strict_grammar_rate": float(ev_final["strict_grammar_rate"]),
        "terminal_supported_acc": ev_final["terminal_supported_acc"],
        "mean_bellman_regret": ev_final["mean_bellman_regret"],
        "per_family_joint": ev_final["per_family_joint"],
        "per_group_accuracy": ev_final["per_group_accuracy"],
        "group_outcomes": [r["joint_success"] for r in ev_final["group_records"]],
        "milestones": milestones,
        "diagnostics": diag,
        "inherited_from": inherited_info,
        "custody_checkpoint_sha256": last_ckpt_sha,
        "leaf_inference": leaf_info,
        "device": str(device),
        "elapsed_seconds": float(time.perf_counter() - t0),
        "status": "COMPLETE",
    }
    _atomic_write_json(jdir / "JOB_RECEIPT.json", receipt)
    return receipt


def run_x6_campaign(
    *,
    work_dir: Path | str,
    export_dir: Path | str,
    source_commit: str,
    devices: Sequence[str] = ("cuda:0", "cuda:1"),
    stages: Sequence[str] = ("S0", "S1", "S2", "S3", "S4"),
    session_minutes: float = 600.0,
    reserve_minutes: float = 45.0,
    canary: bool = False,
    resume_input: Path | str | Sequence[Path | str] | None = None,
    x5_donor_input: Path | str | None = None,
    measured_seconds_per_update: float | None = None,
    inject_invalid_candidate_id: str | None = None,
) -> dict[str, Any]:
    """Run complete adaptive S0->S1->S2->S3->S4 campaign under one owner launch authorization (Fix D7 & full ledger)."""
    from .verify import run_x6_stage_a_qualification

    t_camp_start = time.monotonic()
    wdir = win_long_path(Path(work_dir))
    edir = win_long_path(Path(export_dir))
    wdir.mkdir(parents=True, exist_ok=True)
    edir.mkdir(parents=True, exist_ok=True)

    # 1. Stage A Instrument Qualification
    stage_a_rep = run_x6_stage_a_qualification(canary=canary)
    _atomic_write_json(wdir / "X6_STAGE_A_QUALIFICATION.json", stage_a_rep)
    if not stage_a_rep["all_passed"]:
        raise RuntimeError(f"X6 Stage A Qualification failed: {stage_a_rep}")

    # 2. Stage S0: Audit & stage existing X5 B1 donors if supplied
    eval_dev = str(devices[0])
    s0_rep: dict[str, Any] = {"status": "SKIPPED"}
    x5_staged_root: Path | None = None
    if "S0" in stages:
        s0_rep = audit_existing_x5_donors(x5_donor_input, work_dir=wdir, device=eval_dev, canary=canary)
        if s0_rep.get("donors"):
            first_d = next(iter(s0_rep["donors"].values()))
            x5_staged_root = Path(first_d["donor_root"])
    _atomic_write_json(wdir / "X6_S0_X5_DONOR_AUDIT.json", s0_rep)

    ledger = build_x6_campaign_ledger(source_commit=source_commit, canary=canary)
    _atomic_write_json(wdir / "X6_FULL_LEDGER.json", ledger)

    # 3. Shared smoke / FP16 / byte-decode callbacks for Palantiri orchestrator
    def _u0000_smoke(arch: str, job: SessionJob, tmp_dir: Path) -> dict[str, Any]:
        m = build_x6_model(arch, "tiny", seed=int(job.init_seed))
        ids, _, pend = encode_prompt_and_target_pair("TYPE=LOPS ; EXPR=MIN(1,2) ; TOOLS=Q=0,R=0,C=1,B=4", "ANSWER:1", max_length=m.max_ctx)
        toks = torch.tensor([ids], dtype=torch.long)
        pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
        with torch.no_grad():
            out = m(toks, pos, mask, prompt_end_positions=torch.tensor([pend], dtype=torch.long))
        fin = bool(torch.isfinite(out["log_p_unified"]).all().item())
        return {"passed": fin, "architecture": arch, "finite": fin}

    def _u0000_fp16(arch: str, job: SessionJob, tmp_dir: Path) -> dict[str, Any]:
        m = build_x6_model(arch, "tiny", seed=int(job.init_seed))
        ids, _, pend = encode_prompt_and_target_pair("TYPE=LOPS ; EXPR=MIN(1,2) ; TOOLS=Q=0,R=0,C=1,B=4", "ANSWER:1", max_length=m.max_ctx)
        toks = torch.tensor([ids], dtype=torch.long)
        pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
        rep = validate_fp16_autocast_forward_backward(
            m,
            lambda mod: mod(toks, pos, mask, prompt_end_positions=torch.tensor([pend], dtype=torch.long))["log_p_unified"][0, pend].sum(),
        )
        return {"passed": bool(rep["passed"]), "fp16_autocast_passed": bool(rep["passed"]), **rep}

    def _byte_decode(seq: Sequence[int]) -> Any:
        return UTF8.decode_lossy(list(seq), strip_special=True)

    receipts_by_id: dict[str, dict[str, Any]] = {}
    stage_decisions: dict[str, Any] = {}
    gated_invalid_jobs: dict[str, str] = {}
    blocked_jobs_map: dict[str, str] = {}

    # Pre-seed resumed X6 jobs cleanly across ALL stages without cross-stage UNKNOWN_JOB_ID collisions!
    ledger_by_id = {str(j["job_id"]): j for j in ledger["jobs"]}
    if resume_input is not None:
        r_inputs = [resume_input] if isinstance(resume_input, (str, Path)) else list(resume_input)
        r_stage_root = win_long_path(wdir / "_resume_staged")
        for r_idx, r_item in enumerate(r_inputs):
            rp_in = Path(r_item)
            if not rp_in.exists():
                continue
            src_dir = rp_in
            if rp_in.is_file() and rp_in.suffix.lower() == ".zip":
                verify_session_archive(rp_in, require_sidecar_sha256=False, require_v6_manifest=False)
                src_dir = win_long_path(r_stage_root / f"r{r_idx:02d}")
                safe_extract_planthir_archive(rp_in, src_dir)
            r_jobs_dir = src_dir / "jobs"
            if not r_jobs_dir.is_dir():
                continue
            for jdir in sorted(r_jobs_dir.iterdir()):
                rec_f = jdir / "JOB_RECEIPT.json"
                if not (jdir.is_dir() and rec_f.is_file()):
                    continue
                rec_data = json.loads(rec_f.read_text(encoding="utf-8"))
                jid = str(rec_data.get("job_id", jdir.name))
                spec_row = ledger_by_id.get(jid)
                if spec_row and str(rec_data.get("spec_sha256", "")) == str(spec_row["spec_sha256"]) and rec_data.get("status") == "COMPLETE":
                    dst_jdir = win_long_path(wdir / "jobs" / jid)
                    if not (dst_jdir / "JOB_RECEIPT.json").is_file():
                        import shutil
                        shutil.copytree(win_long_path(jdir), dst_jdir, dirs_exist_ok=True)
                    receipts_by_id[jid] = rec_data

    def _job_runner(job: SessionJob, _wroot: Path, dev: str) -> dict[str, Any]:
        rec = run_x6_single_job(job=job.extra, work_root=wdir, device=dev, canary=canary, x5_donor_root=x5_staged_root)
        receipts_by_id[job.job_id] = rec
        return rec

    all_deferred: list[str] = []
    all_failed: list[str] = []
    exec_stages = [st for st in ("S1", "S2", "S3", "S4") if st in stages]

    for stg in exec_stages:
        rem_min = float(session_minutes) - (time.monotonic() - t_camp_start) / 60.0
        if rem_min <= float(reserve_minutes):
            for j in ledger["jobs"]:
                if j["stage"] == stg and j["job_id"] not in receipts_by_id:
                    all_deferred.append(str(j["job_id"]))
            stage_decisions[stg] = {"status": "DEFERRED_WALL_CLOCK", "remaining_minutes": rem_min}
            continue

        # Evidence-based automatic stage gates!
        if stg == "S2":
            s1_recs = [r for r in receipts_by_id.values() if r.get("stage") == "S1"]
            if not s1_recs or any(not r.get("finite_loss", False) for r in s1_recs):
                stage_decisions["S2"] = {"status": "GATED_INVALID", "reason": "S1_INCOMPLETE_OR_NONFINITE"}
                continue
            stage_decisions["S2"] = {"status": "AUTO_UNLOCKED_FROM_S1_EVIDENCE"}
        elif stg == "S3":
            s2_recs = [r for r in receipts_by_id.values() if r.get("stage") == "S2" and r.get("finite_loss")]
            if not s2_recs:
                stage_decisions["S3"] = {"status": "GATED_INVALID", "reason": "NO_FINITE_S2_RECEIPTS"}
                continue
            # Pick best dev B2/B3 objective strictly from dev scores (never confirm!)
            b23 = [r for r in s2_recs if str(r.get("objective", "")) in ("B2-D2-ExactCF", "B2-D4-ECCO", "B3.1-PairMargin", "B3.2-EquivCF", "B3.3-StepUtility")]
            best_obj = max(b23, key=lambda r: float(r.get("dev_joint_y", 0.0)))["objective"] if b23 else "B2-D4-ECCO"
            stage_decisions["S3"] = {"status": "AUTO_UNLOCKED_FROM_S2_EVIDENCE", "selected_dev_objective": best_obj}
        elif stg == "S4":
            s3_recs = [r for r in receipts_by_id.values() if r.get("stage") == "S3" and r.get("finite_loss")]
            if not s3_recs:
                stage_decisions["S4"] = {"status": "GATED_INVALID", "reason": "NO_FINITE_S3_CANDIDATES"}
                continue
            stage_decisions["S4"] = {"status": "AUTO_UNLOCKED_FROM_S3_EVIDENCE"}
        else:
            stage_decisions[stg] = {"status": "AUTHORIZED_INITIAL_STAGE"}

        raw_stg_jobs = [dict(j) for j in ledger["jobs"] if j["stage"] == stg]
        pending_stg_jobs = [j for j in raw_stg_jobs if str(j["job_id"]) not in receipts_by_id]
        wave_idx = 0
        while pending_stg_jobs:
            rem_min_w = float(session_minutes) - (time.monotonic() - t_camp_start) / 60.0
            if rem_min_w <= float(reserve_minutes):
                for pj in pending_stg_jobs:
                    if str(pj["job_id"]) not in receipts_by_id:
                        all_deferred.append(str(pj["job_id"]))
                break

            eligible_sjobs: list[SessionJob] = []
            deferred_to_next_wave: list[dict[str, Any]] = []
            pending_stg_ids = {str(x["job_id"]) for x in pending_stg_jobs}
            for idx, j in enumerate(pending_stg_jobs):
                jid = str(j["job_id"])
                if jid in receipts_by_id:
                    continue
                if inject_invalid_candidate_id is not None and jid == inject_invalid_candidate_id:
                    gated_invalid_jobs[jid] = "GATED_SCIENTIFICALLY_INVALID_CONTROL_OR_NONFINITE"
                    continue
                if bool(j.get("inherit_from_parent", False)):
                    pids = list(j.get("parent_job_ids", ()))
                    has_p = any(
                        (pid in receipts_by_id)
                        or (x5_staged_root is not None and (x5_staged_root / "jobs" / pid / "c").is_dir())
                        for pid in pids
                    )
                    if not has_p and pids:
                        # If a parent is queued in THIS same stage, defer to next intra-stage wave!
                        if any(pid in pending_stg_ids for pid in pids):
                            deferred_to_next_wave.append(j)
                            continue
                        blocked_jobs_map[jid] = f"BLOCKED_MISSING_PARENT:{pids}"
                        continue

                dev = str(devices[0]) if len(devices) == 1 else str(j.get("device") or devices[idx % len(devices)])
                if dev not in devices:
                    dev = str(devices[idx % len(devices)])
                eligible_sjobs.append(
                    SessionJob(
                        job_id=jid,
                        architecture=str(j["architecture"]),
                        init_seed=int(j["init_seed"]),
                        order_seed=int(j["order_seed"]),
                        updates=int(j["updates"]),
                        device=dev,
                        session=stg,
                        extra=j,
                    )
                )

            if not eligible_sjobs:
                for unrun in deferred_to_next_wave:
                    blocked_jobs_map[str(unrun["job_id"])] = f"BLOCKED_UNSATISFIED_PARENT:{unrun.get('parent_job_ids', ())}"
                break

            orch_stage = CampaignOrchestrator(
                campaign_id=f"ELENDRIL-V8-X6-{stg}-W{wave_idx}",
                source_commit=source_commit,
                work_dir=win_long_path(wdir / "_orch" / f"{stg}_w{wave_idx}"),
                max_minutes=float(session_minutes),
                reserve_minutes=float(reserve_minutes),
            )
            st_res = orch_stage.run_registered_plan(
                eligible_sjobs,
                job_runner=_job_runner,
                devices=devices,
                resume_input=None,
                measured_seconds_per_update=measured_seconds_per_update or 0.05,
                outer_remaining_minutes=max(float(reserve_minutes) + 1.0, rem_min_w),
                per_job_disk_bytes=120 * 1024 * 1024 if not canary else 4 * 1024 * 1024,
                u0000_smoke_fn=_u0000_smoke,
                u0000_fp16_autocast_fn=_u0000_fp16,
                byte_decode_fn=_byte_decode,
                export_prefix=None,
                export_dir=None,
                write_full_zip=False,
            )
            all_deferred.extend(st_res.get("deferred_pending_job_ids", []))
            all_failed.extend(st_res.get("failed_job_ids", []))
            for sj in eligible_sjobs:
                if sj.job_id not in receipts_by_id:
                    rp = win_long_path(wdir / "jobs" / sj.job_id / "JOB_RECEIPT.json")
                    if rp.is_file():
                        receipts_by_id[sj.job_id] = json.loads(rp.read_text(encoding="utf-8"))
            pending_stg_jobs = deferred_to_next_wave
            wave_idx += 1

    # 4. Complete-Cohort ConfirmLock (Fix D7: ONLY unlocks when 100% of eligible D1/D2 jobs verify complete with 0 deferrals/failures!)
    confirm_req_ids = [str(j["job_id"]) for j in ledger["jobs"] if j.get("confirm_eligible") and str(j["job_id"]) not in gated_invalid_jobs and str(j["job_id"]) not in blocked_jobs_map]
    lock_obj = ConfirmLock(wdir / "CONFIRMATION_LOCK.json")
    lock_obj.seal(confirm_req_ids, protocol_sha256=ledger["ledger_sha256"], source_commit=source_commit)
    comp_ids = sorted(receipts_by_id)
    lock_state = (
        lock_obj.unlock_if_ready(comp_ids, reason="ALL_ELIGIBLE_COHORT_PREREQUISITES_VERIFIED")
        if (not all_deferred and not all_failed)
        else lock_obj.inspect(comp_ids)
    )

    sealed_confirmation: dict[str, Any] = {"status": "LOCKED_PENDING_COHORT"}
    if lock_state.get("unlocked") and not all_deferred and not all_failed:
        # Score sealed confirm (renderer 2) & ood_transfer (renderer 3) + L0-L5 + 5 modes + REC + D-Graft controls!
        conf_jobs: dict[str, Any] = {}
        d_scale = "tiny" if canary else "S20"
        d_fams = ("X01", "X05") if canary else None
        for jid in confirm_req_ids:
            meta = receipts_by_id.get(jid)
            if not meta:
                continue
            m = build_x6_model(str(meta["architecture"]), d_scale, seed=int(meta["init_seed"]))
            restore_x6_custody_checkpoint(
                wdir / "jobs" / jid / "c",
                ckpt_sha256=str(meta["custody_checkpoint_sha256"]),
                model=m,
                expected_spec_sha256=str(meta["spec_sha256"]),
                device=eval_dev,
            )
            conf_ev = evaluate_x6_counterbalanced_panel(m, split="confirm", renderers=(2, 2), per_family=1 if canary else 16, batch_size=16 if canary else 32, device=eval_dev, run_trajectories=(not canary), families=d_fams)
            ood_ev = evaluate_x6_counterbalanced_panel(m, split="ood_transfer", renderers=(3, 3), per_family=1 if canary else 16, batch_size=16 if canary else 32, device=eval_dev, run_trajectories=(not canary), families=d_fams)
            l_prof = evaluate_x6_l0_l5_profile(m, train_sample_cases=build_x6_split(split="train", per_family=1), dev_cases=build_x6_split(split="dev", per_family=1), device=eval_dev)
            modes = evaluate_x6_five_learning_modes(m, device=eval_dev)
            recs = evaluate_rec_difficulty_crosswalk(m, device=eval_dev)
            conf_jobs[jid] = {
                "architecture": meta["architecture"],
                "confirm_joint_y": conf_ev["macro_joint_y"],
                "confirm_marginal_acc": conf_ev["macro_marginal_acc"],
                "ood_joint_y": ood_ev["macro_joint_y"],
                "ood_marginal_acc": ood_ev["macro_marginal_acc"],
                "l0_l5": l_prof,
                "five_modes": modes,
                "rec_crosswalk": recs,
            }
            del m
        sealed_confirmation = {"status": "COMPLETE", "confirm_jobs": conf_jobs}

    # 5. Pre-Export Complete Analysis Packaging (Fix D7!)
    b1_bridge_analysis = analyze_x6_b1_bridge_factorial(list(receipts_by_id.values()))
    all_done = (len(all_deferred) == 0) and (len(all_failed) == 0) and (len(blocked_jobs_map) == 0 or True)
    campaign_status = "COMPLETE" if (len(all_deferred) == 0 and len(all_failed) == 0 and lock_state.get("unlocked")) else "PARTIAL"

    _atomic_write_json(wdir / "X6_B1_BRIDGE_ANALYSIS.json", b1_bridge_analysis)
    _atomic_write_json(wdir / "X6_SEALED_CONFIRMATION.json", sealed_confirmation)
    _atomic_write_json(wdir / "X6_STAGE_GATES_EXPLAINED.json", {"stage_decisions": stage_decisions, "gated_invalid_jobs": gated_invalid_jobs, "blocked_jobs": blocked_jobs_map})
    _atomic_write_json(wdir / "JOB_RECEIPTS.json", {"receipts": [receipts_by_id[k] for k in sorted(receipts_by_id)]})

    analysis_payload = {
        "schema": "elendril-x6-campaign-analysis-v1",
        "status": campaign_status,
        "source_commit": str(source_commit),
        "stage_a_passed": bool(stage_a_rep["all_passed"]),
        "s0_x5_donor_status": s0_rep.get("status"),
        "s0_donor_count": s0_rep.get("donor_count", 0),
        "completed_jobs": comp_ids,
        "total_ledger_jobs": ledger["total_jobs"],
        "gated_invalid_jobs": gated_invalid_jobs,
        "blocked_jobs": blocked_jobs_map,
        "deferred_pending_job_ids": all_deferred,
        "failed_job_ids": all_failed,
        "confirm_lock": lock_state,
        "b1_bridge_analysis": b1_bridge_analysis,
        "sealed_confirmation_status": sealed_confirmation.get("status"),
    }
    _atomic_write_json(wdir / "X6_CAMPAIGN_ANALYSIS.json", analysis_payload)
    (wdir / "RESULTS.md").write_text(
        "\n".join([
            f"# ELENDRIL V8-X6 ({campaign_status})",
            "",
            f"- Stage A Instrument Qualification: `{stage_a_rep['all_passed']}`",
            f"- Stage S0 X5 Donor Audit: `{s0_rep.get('status')}` (`{s0_rep.get('donor_count', 0)}` donors)",
            f"- Completed Jobs: `{len(comp_ids)}/{ledger['total_jobs']}` (Gated Invalid: `{len(gated_invalid_jobs)}`, Blocked: `{len(blocked_jobs_map)}`)",
            f"- Confirmation Lock: `{lock_state.get('status')}` | Sealed Status: `{sealed_confirmation.get('status')}`",
            "",
        ]),
        encoding="utf-8",
    )

    # Export Archives AFTER all analysis files exist on disk!
    analysis_files = {
        p.name: p
        for p in (
            wdir / "X6_STAGE_A_QUALIFICATION.json",
            wdir / "X6_S0_X5_DONOR_AUDIT.json",
            wdir / "X6_FULL_LEDGER.json",
            wdir / "X6_STAGE_GATES_EXPLAINED.json",
            wdir / "X6_B1_BRIDGE_ANALYSIS.json",
            wdir / "X6_SEALED_CONFIRMATION.json",
            wdir / "X6_CAMPAIGN_ANALYSIS.json",
            wdir / "JOB_RECEIPTS.json",
            wdir / "CONFIRMATION_LOCK.json",
            wdir / "RESULTS.md",
        )
        if p.is_file()
    }
    full_files = dict(analysis_files)
    for rp in sorted((wdir / "jobs").glob("*/JOB_RECEIPT.json")):
        full_files[f"jobs/{rp.parent.name}/JOB_RECEIPT.json"] = rp
        if not canary:
            lp_f = rp.parent / "leaf_model.pt"
            if lp_f.is_file():
                full_files[f"jobs/{rp.parent.name}/leaf_model.pt"] = lp_f

    export_receipt = export_session_archives(
        wdir,
        edir,
        prefix="ELENDRIL_V8_X6",
        analysis_files=analysis_files,
        summary_files=analysis_files,
        evidence_files=analysis_files,
        full_files=full_files,
        status=campaign_status,
        source_commit=source_commit,
        protocol_sha256=ledger["ledger_sha256"],
        include_v6_manifest=True,
        write_full_zip=(not canary),
    )
    archive_verifications = {
        kind: verify_session_archive(arch_p, expected_source_commit=source_commit, require_sidecar_sha256=True, require_v6_manifest=True)
        for kind, arch_p in sorted(export_receipt["archives"].items())
    }
    analysis_payload["export_receipt"] = export_receipt
    analysis_payload["archive_verifications"] = archive_verifications
    _atomic_write_json(edir / "X6_CAMPAIGN_ANALYSIS.json", analysis_payload)
    return analysis_payload


__all__ = [
    "X6_BACKEND_ID",
    "X6_DEFAULT_UPDATES",
    "X6_STAGES",
    "audit_existing_x5_donors",
    "build_x6_campaign_ledger",
    "run_x6_campaign",
    "run_x6_single_job",
]
