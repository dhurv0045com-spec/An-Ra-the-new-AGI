"""AN-RA V8-X5 Staged Campaign Plan, Full Downstream Ledger, Palantiri Orchestration & PALANTIRI_FEEDBACK."""

from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence

import torch

from anra_v5.elendril.codec import digest
from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import (
    CampaignOrchestrator,
    ConfirmLock,
    SessionJob,
    build_custody_receipt,
    dump_json_safe,
    export_session_archives,
    rescore_compact_analysis_archive,
    validate_byte_decoder_resilience,
    validate_fp16_autocast_forward_backward,
    verify_session_archive,
    win_long_path,
)
from v5_model.core import packed_layout
from v5_training.checkpoint import CheckpointStore

from .eval import (
    analyze_b1_factorial_grid,
    compute_b1_joint_endpoint,
    evaluate_rec_difficulty_crosswalk,
    evaluate_x5_five_learning_modes,
    evaluate_x5_l0_l5_profile,
)
from .models import (
    X5_ARCHITECTURES,
    build_x5_model,
    encode_prompt_and_target_pair,
    export_x5_leaf_inference_checkpoint,
    restore_x5_custody_checkpoint,
    save_x5_custody_checkpoint,
)
from .objectives import X5_OBJECTIVES, compute_x5_objective_step, prepack_x5_batches
from .schedule import B1_CELL_FACTORS, B1_DISCOVERY_SEEDS, build_b1_cell_schedule
from .tasks import X5_22_FAMILIES, build_x5_split

X5_BACKEND_ID = "elendril_x5"
X5_B1_DEFAULT_UPDATES = 1024
X5_STAGE_A_TASKS: tuple[str, ...] = ("A0-AUDIT", "A1-ORACLE-SHORTCUT", "A2-TRAJECTORY-DP", "A3-X4-CROSSWALK")
X5_DOWNSTREAM_STAGES: tuple[str, ...] = ("B1-MH", "B-TWINS", "B2", "B3", "C0", "C1", "C2", "D1", "D2")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    lp = win_long_path(path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    tmp = win_long_path(Path(str(path) + ".tmp"))
    tmp.write_text(dump_json_safe(payload) + "\n", encoding="utf-8")
    os.replace(tmp, lp)


def generate_palantiri_feedback_report() -> dict[str, Any]:
    """Document Palantiri Level-7 primitives reused directly and any scientific/platform gaps & overrides."""
    return {
        "schema": "anra-v8-x5-palantiri-feedback-v1",
        "palantiri_level_required": 7,
        "reused_platform_primitives": [
            "ExperimentModule.register + CLI init/validate/run/verify-bundle/replay-bundle",
            "CampaignOrchestrator.run_registered_plan (2-GPU wave dispatch, profiling, admit_slice, PENDING_QUEUE, stage_gates, parent_checker, live wall-clock preemption, u0000 smoke & FP16 gate, byte_decode shield)",
            "CheckpointStore + ConfirmLock (sealed split lock) + verify_full_mode_dispatch",
            "export_session_archives + verify_session_archive + rescore_compact_analysis_archive",
            "exact_mcnemar_test + holm_bonferroni_adjust + bootstrap_paired_families",
            "canonical_ast_hash / canonical_graph_isomorphism_hash / canonical_horn_clause_hash + detect_truth_leaks",
            "build_pinned_kaggle_notebook + serialize_pinned_notebook + verify_pinned_notebook_bytes",
        ],
        "scientific_and_platform_overrides": [
            {
                "id": "X5-OV-01",
                "component": "Closed-loop POMDP trajectory & joint dual-render scoring",
                "reason": "Palantiri's generic StaticPromptKernel & single-turn evaluator score static one-action responses, which cannot verify multi-turn QUERY->ANSWER value vs finite-horizon Bellman DP regret or joint 2-world x 2-render accuracy Y.",
                "override": "Implemented custom X5EnvironmentKernel, solve_bellman_dp (<1e-12), PublicOracleX5Decoder, and compute_b1_joint_endpoint on top of UniversalObservation / UniversalAction contracts.",
                "upstream_recommendation": "Add first-class MultiTurnBellmanKernelEvaluator helper to anra_v5.planthir.scoring.",
            },
            {
                "id": "X5-OV-02",
                "component": "Semantic-group stratified rejection batching & RNG/AMP GradScaler custody",
                "reason": "B1 2x2 crossed schedules require paired views in the same step, exact realized-exposure hashing, <=1% target-byte matching across cells, and full Python/NumPy/Torch CPU+CUDA+GradScaler serialization for bit-identical/AMP resume across Kaggle sessions.",
                "override": "Wrapped step execution inside run_x5_single_job with save_x5_custody_checkpoint / restore_x5_custody_checkpoint storing complete RNG + GradScaler + sampler_cursor in Palantiri CheckpointStore.",
                "upstream_recommendation": "Include torch_cuda_rng_all and GradScaler.state_dict() as optional built-in custody keys in GenericExperimentTrainer.",
            },
            {
                "id": "X5-OV-03",
                "component": "Compact custody key lineage in CheckpointStore on Windows MAX_PATH",
                "reason": "Long nested job directories + long lineage names can trigger MAX_PATH edge cases.",
                "override": "Followed execution_agent.md guidance: used short 'c' store root + lineage_key='m' + win_long_path everywhere.",
                "upstream_recommendation": "Default CheckpointStore internals to win_long_path universally.",
            },
        ],
    }


def _make_job_dict(
    *,
    job_id: str,
    stage: str,
    architecture: str,
    objective: str,
    init_seed: int,
    updates: int,
    presentations: int,
    scale: str,
    coverage: str = "broad",
    exposure: str = "fresh",
    role: str = "factorial",
    stage_eligible: bool = False,
    confirm_eligible: bool = False,
    parent_job_ids: Sequence[str] = (),
    source_commit: str = "HEAD",
) -> dict[str, Any]:
    order_seed = int(init_seed) + 2000
    spec_payload = {
        "job_id": job_id,
        "stage": stage,
        "architecture": architecture,
        "objective": objective,
        "coverage": coverage,
        "exposure": exposure,
        "init_seed": int(init_seed),
        "order_seed": order_seed,
        "updates": int(updates),
        "presentations": int(presentations),
        "scale": scale,
        "parent_job_ids": list(parent_job_ids),
    }
    return {
        **spec_payload,
        "role": role,
        "stage_eligible": bool(stage_eligible),
        "confirm_eligible": bool(confirm_eligible),
        "status": "READY" if stage_eligible else "PENDING_OWNER_GATE",
        "source_commit": str(source_commit),
        "spec_sha256": digest(spec_payload),
    }


def build_x5_campaign_ledger(
    *,
    source_commit: str,
    canary: bool = False,
    include_noise_quant_dups: bool = True,
) -> dict[str, Any]:
    """Build complete X5 staged machine-readable ledger: active Stage B1 + complete B/C/D downstream queue."""
    scale = "tiny" if canary else "S20"
    b1_updates = 4 if canary else X5_B1_DEFAULT_UPDATES
    b1_batch = 16
    b1_pres = b1_updates * b1_batch

    jobs: list[dict[str, Any]] = []
    # Stage B1: 12 core 2x2 x 3-seed factorial fits + 2 seed-7 duplicate noise-quantification fits
    for seed in B1_DISCOVERY_SEEDS:
        for cov, exp in B1_CELL_FACTORS:
            jid = f"X5-B1-{cov}-{exp}-s{seed}"
            jobs.append(
                _make_job_dict(
                    job_id=jid,
                    stage="B1",
                    architecture="R-Ref",
                    objective="B1-PureCE",
                    init_seed=seed,
                    updates=b1_updates,
                    presentations=b1_pres,
                    scale=scale,
                    coverage=cov,
                    exposure=exp,
                    role="factorial",
                    stage_eligible=True,
                    confirm_eligible=True,
                    source_commit=source_commit,
                )
            )
    if include_noise_quant_dups:
        for exp in ("repeated", "fresh"):
            jobs.append(
                _make_job_dict(
                    job_id=f"X5-B1-broad-{exp}-s7dup",
                    stage="B1",
                    architecture="R-Ref",
                    objective="B1-PureCE",
                    init_seed=7,
                    updates=b1_updates,
                    presentations=b1_pres,
                    scale=scale,
                    coverage="broad",
                    exposure=exp,
                    role="noise_quant",
                    stage_eligible=True,
                    confirm_eligible=True,
                    source_commit=source_commit,
                )
            )

    # Complete downstream A->B->C->D ledger retained (gated until owner sign-off on predecessors)
    # B1-M / B1-H continuation parents referencing B1
    for exp in ("repeated", "fresh"):
        for h_tag, h_upd in (("B1-M", 2048), ("B1-H", 4096)):
            jobs.append(
                _make_job_dict(
                    job_id=f"X5-{h_tag}-broad-{exp}-s7",
                    stage="B1-MH",
                    architecture="R-Ref",
                    objective="B1-PureCE",
                    init_seed=7,
                    updates=4 if canary else h_upd,
                    presentations=(4 if canary else h_upd) * 16,
                    scale=scale,
                    coverage="broad",
                    exposure=exp,
                    role="horizon_continuation",
                    stage_eligible=False,
                    parent_job_ids=(f"X5-B1-broad-{exp}-s7",),
                    source_commit=source_commit,
                )
            )
    # B-TWINS
    for et in ("A", "B", "C", "D", "E"):
        jobs.append(
            _make_job_dict(
                job_id=f"X5-BTWINS-{et}-s7",
                stage="B-TWINS",
                architecture="R-Ref",
                objective="B1-PureCE",
                init_seed=7,
                updates=b1_updates,
                presentations=b1_pres,
                scale=scale,
                role=f"pair_study_{et}",
                stage_eligible=False,
                parent_job_ids=("X5-B1-broad-fresh-s7",),
                source_commit=source_commit,
            )
        )
    # B2 (12+6 exposure-matched D2-ExactCF / D4-ECCO bridge)
    for obj in ("B2-D2-ExactCF", "B2-D4-ECCO"):
        for s in B1_DISCOVERY_SEEDS:
            for exp in ("repeated", "fresh"):
                jobs.append(
                    _make_job_dict(
                        job_id=f"X5-B2-{obj}-{exp}-s{s}",
                        stage="B2",
                        architecture="R-Ref",
                        objective=obj,
                        init_seed=s,
                        updates=b1_updates,
                        presentations=b1_pres,
                        scale=scale,
                        exposure=exp,
                        role="b2_bridge",
                        stage_eligible=False,
                        parent_job_ids=(f"X5-B1-broad-{exp}-s{s}",),
                        source_commit=source_commit,
                    )
                )
    # B3.0 .. B3.5
    for b3_obj in ("B3.0-GrammarCE", "B3.1-PairMargin", "B3.2-EquivCF", "B3.3-StepUtility", "B3.4-VerifyCalib", "B3.5-PersistMem"):
        jobs.append(
            _make_job_dict(
                job_id=f"X5-{b3_obj}-s7",
                stage="B3",
                architecture="R-Ref" if b3_obj != "B3.5-PersistMem" else "C-MEM",
                objective=b3_obj,
                init_seed=7,
                updates=b1_updates,
                presentations=b1_pres,
                scale=scale,
                role="b3_learning_rule",
                stage_eligible=False,
                parent_job_ids=("X5-B1-broad-fresh-s7",),
                source_commit=source_commit,
            )
        )
    # Stage C mechanisms, controls, lesions & transport
    c_specs = [
        ("C0", "Base", "B1-PureCE"),
        ("C0", "P-Ref", "B1-PureCE"),
        ("C1", "C-P", "B2-D4-ECCO"),
        ("C1", "C-READ", "B2-D4-ECCO"),
        ("C1", "C-REL", "B2-D4-ECCO"),
        ("C1", "X5-DenseControl", "B2-D4-ECCO"),
        ("C2", "C-DEPTH", "B2-D4-ECCO"),
        ("C2", "C-OP", "B2-D4-ECCO"),
        ("C2", "C-CE", "B2-D4-ECCO"),
        ("C2", "C-TRANSPORT", "B2-D4-ECCO"),
        ("C2", "C-MEM", "B3.5-PersistMem"),
    ]
    for stg, arch, obj in c_specs:
        for s in B1_DISCOVERY_SEEDS:
            jobs.append(
                _make_job_dict(
                    job_id=f"X5-{stg}-{arch}-s{s}",
                    stage=stg,
                    architecture=arch,
                    objective=obj,
                    init_seed=s,
                    updates=b1_updates,
                    presentations=b1_pres,
                    scale=scale,
                    role="mechanism_arm",
                    stage_eligible=False,
                    parent_job_ids=("X5-B1-broad-fresh-s7",),
                    source_commit=source_commit,
                )
            )
    # Stage D1 / D2 Integration & Frozen Confirmation
    for s in (7, 19, 41, 101, 202):
        stg = "D1" if s in (7, 19, 41) else "D2"
        jobs.append(
            _make_job_dict(
                job_id=f"X5-{stg}-D-GRAFT-s{s}",
                stage=stg,
                architecture="D-GRAFT",
                objective="B2-D4-ECCO",
                init_seed=s,
                updates=b1_updates,
                presentations=b1_pres,
                scale=scale,
                role="integration_graft",
                stage_eligible=False,
                parent_job_ids=(f"X5-C2-C-TRANSPORT-s{7 if s not in (19, 41) else s}",),
                source_commit=source_commit,
            )
        )

    ledger = {
        "schema": "elendril-x5-campaign-ledger-v1",
        "source_commit": str(source_commit),
        "canary": bool(canary),
        "stage_a_tasks": list(X5_STAGE_A_TASKS),
        "active_release_stage": "B1",
        "b1_factorial_job_count": sum(1 for j in jobs if j["stage"] == "B1" and j["role"] == "factorial"),
        "b1_total_job_count": sum(1 for j in jobs if j["stage"] == "B1"),
        "total_ledger_jobs": len(jobs),
        "jobs": jobs,
    }
    ledger["ledger_sha256"] = digest(ledger)
    return ledger


def run_x5_single_job(
    *,
    job: Mapping[str, Any],
    work_root: Path | str,
    device: str = "cpu",
    canary: bool = False,
    interrupt_after_step: int | None = None,
    resume_from_step: bool = True,
) -> dict[str, Any]:
    """Execute one resumable X5 job with full RNG/AMP/optimizer custody & milestone evaluations."""
    t0 = time.perf_counter()
    jdir = win_long_path(Path(work_root) / "jobs" / str(job["job_id"]))
    jdir.mkdir(parents=True, exist_ok=True)
    ck_root = win_long_path(jdir / "c")
    ck_root.mkdir(parents=True, exist_ok=True)

    arch = str(job["architecture"])
    scale = "tiny" if canary else str(job.get("scale", "S20"))
    init_seed = int(job["init_seed"])
    total_updates = int(job["updates"])
    spec_sha = str(job["spec_sha256"])
    src_commit = str(job.get("source_commit", "HEAD"))

    # Initialize model, optimizer, AMP GradScaler deterministically
    model = build_x5_model(arch, scale, seed=init_seed)
    model.to(device)
    dev_t = torch.device(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )
    use_amp = (dev_t.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    sched = build_b1_cell_schedule(
        coverage=str(job.get("coverage", "broad")),
        exposure=str(job.get("exposure", "fresh")),
        init_seed=init_seed,
        steps=total_updates,
        batch_size=16,
        repeated_parent_groups=64 if canary else 512,
    )
    data_sha = str(sched["realized_exposure_sha256"])
    batches = prepack_x5_batches(sched, max_length=model.max_ctx, device="cpu")

    start_step = 0
    store = CheckpointStore(ck_root, "m")
    latest_sha = store.latest_sha256() if resume_from_step else None
    milestones: dict[str, Any] = {}
    precision_policy = {"device": str(device), "amp_fp16": use_amp, "grad_clip": 1.0}

    eval_per_fam = 1 if canary else 4
    eval_bsz = 16
    eval_fams = ("X01", "X04", "X05", "C04_COMPOSITIONAL_SCAN", "C06_OPEN_WORLD_DEDUCTION", "C10_LANGUAGE_MATH_TRANSFER") if canary else None

    if latest_sha:
        restored = restore_x5_custody_checkpoint(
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
        # Step-0 initial state custody + initial dev evaluation
        eval_0 = compute_b1_joint_endpoint(model, per_family=eval_per_fam, batch_size=eval_bsz, device=str(device), families=eval_fams)
        milestones["0"] = {
            "macro_joint_y": eval_0["macro_joint_y"],
            "macro_marginal_acc": eval_0["macro_marginal_acc"],
        }
        save_x5_custody_checkpoint(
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
        )

    milestone_steps = {2, 4, total_updates} if canary else {256, 512, total_updates}
    losses: list[float] = []
    amp_skips = 0
    successful_updates = 0
    last_ckpt_sha = latest_sha or store.latest_sha256()

    for step_idx in range(start_step, total_updates):
        b = batches[step_idx]
        step_rep = compute_x5_objective_step(
            model,
            optimizer,
            b,
            objective=str(job.get("objective", "B1-PureCE")),
            use_amp=use_amp,
            scaler=scaler,
            grad_clip=1.0,
        )
        if step_rep.get("amp_skipped"):
            amp_skips += 1
        if step_rep.get("updated"):
            successful_updates += 1
        if math.isfinite(float(step_rep["total_loss"])):
            losses.append(float(step_rep["total_loss"]))

        cur_done = step_idx + 1
        if cur_done in milestone_steps or (interrupt_after_step is not None and cur_done == int(interrupt_after_step)):
            if cur_done in milestone_steps and cur_done < total_updates:
                ev_m = compute_b1_joint_endpoint(model, per_family=eval_per_fam, batch_size=eval_bsz, device=str(device), families=eval_fams)
                milestones[str(cur_done)] = {
                    "macro_joint_y": ev_m["macro_joint_y"],
                    "macro_marginal_acc": ev_m["macro_marginal_acc"],
                }
            last_ckpt_sha = save_x5_custody_checkpoint(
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
            )
        if interrupt_after_step is not None and cur_done == int(interrupt_after_step):
            raise InterruptedError(f"Induced interruption after step {cur_done}")

    # Final evaluation + leaf inference export
    ev_final = compute_b1_joint_endpoint(model, per_family=eval_per_fam, batch_size=eval_bsz, device=str(device), families=eval_fams)
    milestones[str(total_updates)] = {
        "macro_joint_y": ev_final["macro_joint_y"],
        "macro_marginal_acc": ev_final["macro_marginal_acc"],
    }
    leaf_info = export_x5_leaf_inference_checkpoint(
        jdir / "leaf_model.pt",
        model=model,
        spec_sha256=spec_sha,
        code_sha256=src_commit,
    )

    receipt = {
        "schema": "elendril-x5-job-receipt-v1",
        "job_id": str(job["job_id"]),
        "stage": str(job["stage"]),
        "role": str(job.get("role", "factorial")),
        "architecture": arch,
        "objective": str(job.get("objective", "B1-PureCE")),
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
        "presented_worlds": int(sched["total_presentations"]),
        "unique_ast_hashes": int(sched["unique_ast_hashes"]),
        "total_target_bytes": int(sched["total_target_bytes"]),
        "total_prompt_bytes": int(sched["total_prompt_bytes"]),
        "mean_loss": (sum(losses) / len(losses)) if losses else 0.0,
        "dev_joint_y": float(ev_final["macro_joint_y"]),
        "dev_marginal_acc": float(ev_final["macro_marginal_acc"]),
        "per_family_joint": ev_final["per_family_joint"],
        "group_outcomes": [r["joint_success"] for r in ev_final["group_records"]],
        "milestones": milestones,
        "custody_checkpoint_sha256": last_ckpt_sha,
        "leaf_inference": leaf_info,
        "device": str(device),
        "elapsed_seconds": float(time.perf_counter() - t0),
        "status": "COMPLETE",
    }
    _atomic_write_json(jdir / "JOB_RECEIPT.json", receipt)
    return receipt


def run_x5_campaign(
    *,
    work_dir: Path | str,
    export_dir: Path | str,
    source_commit: str,
    devices: Sequence[str] = ("cuda:0", "cuda:1"),
    stages: Sequence[str] = ("B1",),
    session_minutes: float = 300.0,
    reserve_minutes: float = 30.0,
    canary: bool = False,
    resume_input: Path | str | Sequence[Path | str] | None = None,
    measured_seconds_per_update: float | None = None,
    include_downstream_ledger: bool = True,
    owner_unlocked_stages: Sequence[str] = ("B1",),
) -> dict[str, Any]:
    """Run X5 staged campaign cleanly via Palantiri CampaignOrchestrator.run_registered_plan."""
    from .verify import run_x5_stage_a_qualification

    wdir = win_long_path(Path(work_dir))
    edir = win_long_path(Path(export_dir))
    wdir.mkdir(parents=True, exist_ok=True)
    edir.mkdir(parents=True, exist_ok=True)

    # Always execute / verify Stage A instrument qualification before any training wave
    stage_a_rep = run_x5_stage_a_qualification(canary=canary)
    _atomic_write_json(wdir / "X5_STAGE_A_QUALIFICATION.json", stage_a_rep)
    if not stage_a_rep["all_passed"]:
        raise RuntimeError(f"X5 Stage A Qualification failed: {stage_a_rep}")

    ledger = build_x5_campaign_ledger(source_commit=source_commit, canary=canary)
    _atomic_write_json(wdir / "X5_FULL_LEDGER.json", ledger)
    fb_rep = generate_palantiri_feedback_report()
    _atomic_write_json(wdir / "PALANTIRI_FEEDBACK.json", fb_rep)

    allowed_stages = set(stages)
    if include_downstream_ledger:
        selected_jobs = [j for j in ledger["jobs"] if j["stage"] in allowed_stages or j["stage"] in set(owner_unlocked_stages)]
    else:
        selected_jobs = [j for j in ledger["jobs"] if j["stage"] in allowed_stages]

    # Convert to Palantiri SessionJobs (retain full ledger in JSON while executing requested active stage + gated children cleanly)
    sjobs: list[SessionJob] = []
    for idx, j in enumerate(selected_jobs):
        dev = str(devices[idx % len(devices)])
        extra = dict(j)
        sjobs.append(
            SessionJob(
                job_id=str(j["job_id"]),
                architecture=str(j["architecture"]),
                init_seed=int(j["init_seed"]),
                order_seed=int(j["order_seed"]),
                updates=int(j["updates"]),
                device=dev,
                session=str(j["stage"]),
                extra=extra,
            )
        )

    unlocked = set(owner_unlocked_stages)
    stage_gates = {
        st: (lambda ctx, _st=st: (True, f"OWNER_AUTHORIZED:{_st}") if _st in unlocked else (False, f"AWAITING_OWNER_AUTHORIZATION:{_st}"))
        for st in (*allowed_stages, *X5_DOWNSTREAM_STAGES)
    }

    def _u0000_smoke(arch: str, job: SessionJob, tmp_dir: Path) -> dict[str, Any]:
        m = build_x5_model(arch, "tiny", seed=int(job.init_seed))
        p = "TYPE=LOPS ; EXPR=MIN(1,2) ; TOOLS=Q=0,R=0,C=1,B=4"
        ids, _, pend = encode_prompt_and_target_pair(p, "ANSWER:1", max_length=m.max_ctx)
        toks = torch.tensor([ids], dtype=torch.long)
        pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
        with torch.no_grad():
            out = m(toks, pos, mask, prompt_end_positions=torch.tensor([pend], dtype=torch.long))
        fin = bool(torch.isfinite(out["log_p_unified"]).all().item())
        return {"passed": fin, "architecture": arch, "finite": fin}

    def _u0000_fp16(arch: str, job: SessionJob, tmp_dir: Path) -> dict[str, Any]:
        m = build_x5_model(arch, "tiny", seed=int(job.init_seed))
        p = "TYPE=LOPS ; EXPR=MIN(1,2) ; TOOLS=Q=0,R=0,C=1,B=4"
        ids, elig, pend = encode_prompt_and_target_pair(p, "ANSWER:1", max_length=m.max_ctx)
        toks = torch.tensor([ids], dtype=torch.long)
        pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
        rep = validate_fp16_autocast_forward_backward(
            m,
            lambda model: model(toks, pos, mask, prompt_end_positions=torch.tensor([pend], dtype=torch.long))["log_p_unified"][0, pend].sum(),
        )
        return {"passed": bool(rep["passed"]), "fp16_autocast_passed": bool(rep["passed"]), **rep}

    def _byte_decode(seq: Sequence[int]) -> Any:
        return UTF8.decode_lossy(list(seq), strip_special=True)

    def _job_runner(job: SessionJob, _wroot: Path, dev: str) -> dict[str, Any]:
        return run_x5_single_job(job=job.extra, work_root=wdir, device=dev, canary=canary)

    def _profile_fn(job: SessionJob, pdir: Path) -> float:
        m = build_x5_model(job.architecture, "tiny" if canary else "S20", seed=int(job.init_seed))
        d0 = str(devices[0])
        m.to(d0)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        sched = build_b1_cell_schedule(coverage="narrow", exposure="repeated", init_seed=7, steps=2, batch_size=16, repeated_parent_groups=16)
        b0 = prepack_x5_batches(sched, max_length=m.max_ctx, device=d0)[0]
        if str(d0).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        ts = time.perf_counter()
        compute_x5_objective_step(m, opt, b0, objective="B1-PureCE", use_amp=str(d0).startswith("cuda"))
        if str(d0).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = max(0.005, float(time.perf_counter() - ts))
        del m, opt
        return dt

    orch = CampaignOrchestrator(
        campaign_id="ELENDRIL-V8-X5",
        source_commit=source_commit,
        work_dir=wdir,
        max_minutes=float(session_minutes),
        reserve_minutes=float(reserve_minutes),
    )

    req_confirm_ids = [j.job_id for j in sjobs if j.extra.get("confirm_eligible", False)]
    plan_res = orch.run_registered_plan(
        sjobs,
        job_runner=_job_runner,
        devices=devices,
        resume_input=resume_input,
        measured_seconds_per_update=measured_seconds_per_update,
        profile_fn=None if measured_seconds_per_update is not None else _profile_fn,
        per_job_disk_bytes=120 * 1024 * 1024 if not canary else 4 * 1024 * 1024,
        stage_gates=stage_gates,
        u0000_smoke_fn=_u0000_smoke,
        u0000_fp16_autocast_fn=_u0000_fp16,
        byte_decode_fn=_byte_decode,
        confirm_lock_path=wdir / "CONFIRMATION_LOCK.json",
        confirm_required_job_ids=req_confirm_ids,
        export_prefix="ELENDRIL_V8_X5",
        export_dir=edir,
        extra_analysis_files={
            "X5_STAGE_A_QUALIFICATION.json": wdir / "X5_STAGE_A_QUALIFICATION.json",
            "X5_FULL_LEDGER.json": wdir / "X5_FULL_LEDGER.json",
            "PALANTIRI_FEEDBACK.json": wdir / "PALANTIRI_FEEDBACK.json",
        },
        write_full_zip=(not canary),
        run_rescore=True,
    )

    # Analyze completed B1 receipts
    jr_file = win_long_path(wdir / "JOB_RECEIPTS.json")
    loaded_receipts = json.loads(jr_file.read_text(encoding="utf-8")).get("receipts", []) if jr_file.is_file() else []
    b1_analysis = analyze_b1_factorial_grid(loaded_receipts)
    _atomic_write_json(wdir / "X5_B1_FACTORIAL_ANALYSIS.json", b1_analysis)

    conf_lock_doc = plan_res.get("confirm_lock") or ConfirmLock(wdir / "CONFIRMATION_LOCK.json").inspect(plan_res["completed_jobs"])
    # Sealed confirm NEVER opens on PARTIAL campaigns
    all_done = (
        len(plan_res.get("deferred_pending_job_ids", [])) == 0
        and len(plan_res.get("failed_job_ids", [])) == 0
        and len(plan_res.get("completed_jobs", [])) == len(req_confirm_ids)
    )
    status = "COMPLETE" if all_done else "PARTIAL"
    summary = {
        "schema": "elendril-x5-campaign-summary-v1",
        "status": status,
        "source_commit": str(source_commit),
        "stage_a_passed": bool(stage_a_rep["all_passed"]),
        "completed_jobs": plan_res.get("completed_jobs", []),
        "total_selected_jobs": len(sjobs),
        "total_full_ledger_jobs": ledger["total_ledger_jobs"],
        "deferred_pending_job_ids": plan_res.get("deferred_pending_job_ids", []),
        "failed_job_ids": plan_res.get("failed_job_ids", []),
        "confirm_lock": conf_lock_doc,
        "b1_factorial_analysis": b1_analysis,
        "export_receipt": plan_res.get("export_receipt"),
        "archive_verifications": plan_res.get("archive_verifications"),
        "rescore_receipt": plan_res.get("rescore_receipt"),
    }
    _atomic_write_json(wdir / "X5_CAMPAIGN_SUMMARY.json", summary)
    _atomic_write_json(edir / "X5_CAMPAIGN_SUMMARY.json", summary)
    (wdir / "RESULTS.md").write_text(
        "\n".join([
            f"# ELENDRIL V8-X5 ({status})",
            "",
            f"- Stage A Instrument Qualification: `{stage_a_rep['all_passed']}`",
            f"- Active Stage B1 Completed: `{len(plan_res.get('completed_jobs', []))}/{len(sjobs)}` (Full Ledger Retained: `{ledger['total_ledger_jobs']}` jobs)",
            f"- Confirmation Lock: `{conf_lock_doc.get('status')}`",
            "",
        ]),
        encoding="utf-8",
    )
    return summary


__all__ = [
    "X5_B1_DEFAULT_UPDATES",
    "X5_BACKEND_ID",
    "X5_DOWNSTREAM_STAGES",
    "X5_STAGE_A_TASKS",
    "build_x5_campaign_ledger",
    "generate_palantiri_feedback_report",
    "run_x5_campaign",
    "run_x5_single_job",
]
