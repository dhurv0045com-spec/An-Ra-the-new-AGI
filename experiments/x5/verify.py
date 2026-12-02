"""AN-RA V8-X5 Instrument Qualification, Fault Injection, Custody Restore & Canary Suite."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil
from typing import Any

import torch

from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import (
    ConfirmLock,
    dump_json_safe,
    validate_byte_decoder_resilience,
    validate_fp16_autocast_forward_backward,
    validate_model_and_gradients,
)
from v5_model.core import packed_layout
from v5_training.checkpoint import CheckpointStore

from .eval import (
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
from .objectives import (
    X5_OBJECTIVES,
    compute_x5_objective_losses,
    compute_x5_objective_step,
    prepack_x5_batches,
    verify_b3_grammar_normalization_fixture,
)
from .oracle import (
    PublicOracleX5Decoder,
    X5_DEFAULT_KERNEL,
    build_frozen_query_answer_toy_fixture,
    evaluate_x5_trajectory_case,
    run_stage_a_negative_fixtures,
    run_stage_a_shortcut_audit,
    run_x4_replay_crosswalk,
    solve_bellman_dp,
)
from .plan import build_x5_campaign_ledger, run_x5_campaign, run_x5_single_job
from .schedule import build_b1_all_cell_schedules
from .tasks import (
    X5_22_FAMILIES,
    X5_SEMANTIC_EDIT_TYPES,
    build_semantic_group,
    build_x5_split,
    make_case,
    verify_x5_split_disjointness,
)


def run_x5_stage_a_qualification(*, canary: bool = False) -> dict[str, Any]:
    """Run complete Stage A0-A3 instrument, shortcut, DP, exposure, normalization & FP16 gate."""
    per_fam_split = 4 if canary else 16
    splits = {
        "train": build_x5_split(split="train", per_family=per_fam_split, rng_namespace="qual"),
        "dev": build_x5_split(split="dev", per_family=per_fam_split, rng_namespace="qual"),
        "confirm": build_x5_split(split="confirm", per_family=per_fam_split, rng_namespace="qual"),
        "ood_transfer": build_x5_split(split="ood_transfer", per_family=per_fam_split, rng_namespace="qual"),
    }
    disj = verify_x5_split_disjointness(splits)
    neg = run_stage_a_negative_fixtures()
    a1 = run_stage_a_shortcut_audit(train_per_family=4, dev_per_family=4)
    toy_dp = build_frozen_query_answer_toy_fixture()
    x4_cw = run_x4_replay_crosswalk()
    b30 = verify_b3_grammar_normalization_fixture()

    # B1 schedule realized-exposure parity audit (exact balanced multiples of 22 families)
    b1_sched = build_b1_all_cell_schedules(
        seeds=(7,) if canary else (7, 19, 41),
        steps=44 if canary else 176,
        batch_size=16,
        repeated_parent_groups=44 if canary else 88,
    )

    # Check all 5 semantic edits on representative families
    edits_ok = True
    for fam in ("X01", "X04", "X05", "C06_OPEN_WORLD_DEDUCTION", "C10_LANGUAGE_MATH_TRANSFER"):
        for et in X5_SEMANTIC_EDIT_TYPES:
            ca, cb = build_semantic_group(fam, motif_id=0, instance_index=10, split="dev", edit_type=et)
            if et == "B":
                if ca["private_gold"]["resolved_answer"] == cb["private_gold"]["resolved_answer"]:
                    edits_ok = False
            elif et == "C":
                if ca["private_gold"]["typed_target"] != cb["private_gold"]["typed_target"]:
                    edits_ok = False

    # Architecture live gradient & FP16 autocast gate across representative tiny models
    arch_checks: dict[str, Any] = {}
    p_sample = "TYPE=LOPS ; EXPR=MIN(1,2) ; TOOLS=Q=0,R=0,C=1,B=4"
    ids, _, pend = encode_prompt_and_target_pair(p_sample, "ANSWER:1", max_length=640)
    toks = torch.tensor([ids], dtype=torch.long)
    pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
    for arch in ("R-Ref", "Base", "C-P", "C-MEM", "D-GRAFT"):
        m = build_x5_model(arch, "tiny", seed=7)
        fp_rep = validate_fp16_autocast_forward_backward(
            m,
            lambda mod: mod(toks, pos, mask, prompt_end_positions=torch.tensor([pend], dtype=torch.long))["log_p_unified"][0, pend].sum(),
        )
        g_rep = validate_model_and_gradients(
            m,
            lambda mod: mod(toks, pos, mask, prompt_end_positions=torch.tensor([pend], dtype=torch.long))["log_p_unified"][0, pend].sum(),
        )
        arch_checks[arch] = {
            "fp16_passed": bool(fp_rep["passed"]),
            "grad_passed": bool(g_rep["passed"]),
        }

    byte_shield = validate_byte_decoder_resilience(lambda s: UTF8.decode_lossy(list(s), strip_special=True))

    all_ok = (
        bool(disj["passed"])
        and bool(neg["passed"])
        and bool(a1["passed"])
        and bool(toy_dp["passed"])
        and bool(x4_cw["passed"])
        and bool(b30["passed"])
        and bool(b1_sched["all_audits_passed"])
        and edits_ok
        and bool(byte_shield["passed"])
        and all(v["fp16_passed"] and v["grad_passed"] for v in arch_checks.values())
    )
    return {
        "schema": "elendril-x5-stage-a-qualification-v1",
        "all_passed": bool(all_ok),
        "split_disjointness": disj,
        "negative_fixtures": neg,
        "shortcut_audit": a1,
        "frozen_query_answer_dp": toy_dp,
        "x4_crosswalk": x4_cw,
        "b30_grammar_norm": b30,
        "b1_exposure_audits": b1_sched["audits_by_seed"],
        "semantic_edits_verified": edits_ok,
        "arch_fp16_and_grad": arch_checks,
        "byte_decoder_shield": byte_shield,
    }


def run_x5_resume_and_fault_suite(tmp_dir: Path | str) -> dict[str, Any]:
    """Verify 0xB5, bad hash, swapped spec, leaf resume ban, mid-step resume exactness & partial lock."""
    root = Path(tmp_dir)
    root.mkdir(parents=True, exist_ok=True)
    results: dict[str, bool] = {}

    # 1. Interrupted training vs uninterrupted trajectory comparison at first subsequent update
    job = {
        "job_id": "X5-FAULT-RESUME-TEST",
        "stage": "B1",
        "architecture": "R-Ref",
        "objective": "B1-PureCE",
        "coverage": "narrow",
        "exposure": "repeated",
        "init_seed": 7,
        "order_seed": 2007,
        "updates": 4,
        "scale": "tiny",
        "source_commit": "0" * 40,
        "spec_sha256": "abc123",
    }
    clean_dir = root / "clean"
    rec_clean = run_x5_single_job(job=job, work_root=clean_dir, device="cpu", canary=True)

    res_dir = root / "interrupted"
    interrupted = False
    try:
        run_x5_single_job(job=job, work_root=res_dir, device="cpu", canary=True, interrupt_after_step=2)
    except InterruptedError:
        interrupted = True
    rec_resumed = run_x5_single_job(job=job, work_root=res_dir, device="cpu", canary=True, resume_from_step=True)
    results["mid_step_resume_exact_parity"] = (
        interrupted
        and abs(float(rec_clean["dev_marginal_acc"]) - float(rec_resumed["dev_marginal_acc"])) < 1e-6
        and rec_clean["custody_checkpoint_sha256"] == rec_resumed["custody_checkpoint_sha256"]
    )

    # 2. Swapped spec_sha256 rejected on restore
    ck_root = res_dir / "jobs" / str(job["job_id"]) / "c"
    m_tmp = build_x5_model("R-Ref", "tiny", seed=7)
    swapped_rejected = False
    try:
        restore_x5_custody_checkpoint(
            ck_root,
            ckpt_sha256=rec_resumed["custody_checkpoint_sha256"],
            model=m_tmp,
            expected_spec_sha256="WRONG_SPEC_SHA",
        )
    except ValueError:
        swapped_rejected = True
    results["swapped_spec_rejected"] = swapped_rejected

    # 3. Corrupted checkpoint hash rejected by CheckpointStore
    bad_hash_rejected = False
    try:
        CheckpointStore(ck_root, "m").restore("f" * 64)
    except Exception:
        bad_hash_rejected = True
    results["bad_checkpoint_hash_rejected"] = bad_hash_rejected

    # 4. Leaf inference export tagged unusable for optimizer continuation
    leaf = export_x5_leaf_inference_checkpoint(root / "leaf.pt", model=m_tmp, spec_sha256="abc123", code_sha256="0" * 40)
    results["leaf_marked_non_resumable"] = (leaf["resumable"] is False) and (leaf["optimizer_stripped"] is True)

    # 5. Partial ConfirmLock remains locked
    lock = ConfirmLock(root / "LOCK.json")
    lock.seal(["A", "B"])
    insp = lock.inspect(["A"])
    results["partial_confirm_stays_locked"] = (insp["unlocked"] is False) and (insp["status"] != "UNLOCKED")

    return {"schema": "elendril-x5-fault-suite-v1", "all_passed": all(results.values()), "checks": results}


def run_x5_end_to_end_canary(tmp_dir: Path | str, *, source_commit: str | None = None) -> dict[str, Any]:
    """Run Stage A + active Stage B1 CPU canary via Palantiri CampaignOrchestrator + archives verify & rescore."""
    from anra_v5.palantiri import safe_extract_planthir_archive
    from .eval import analyze_b1_factorial_grid

    root = Path(tmp_dir)
    sha = source_commit or ("a" * 40)
    res = run_x5_campaign(
        work_dir=root / "work",
        export_dir=root / "export",
        source_commit=sha,
        devices=("cpu",),
        stages=("B1",),
        session_minutes=60.0,
        reserve_minutes=5.0,
        canary=True,
        measured_seconds_per_update=0.05,
        include_downstream_ledger=False,
        owner_unlocked_stages=("B1",),
    )
    an_zip = ((res.get("export_receipt") or {}).get("archives") or {}).get("analysis")
    an_ver = bool(((res.get("archive_verifications") or {}).get("analysis") or {}).get("verified", False))
    rescored_ok = False
    if an_zip and Path(an_zip).is_file():
        ex_dir = root / "rescored_analysis"
        safe_extract_planthir_archive(an_zip, ex_dir)
        jr = json.loads((ex_dir / "JOB_RECEIPTS.json").read_text(encoding="utf-8")).get("receipts", [])
        re_b1 = analyze_b1_factorial_grid(jr)
        rescored_ok = re_b1["complete_seeds"] == [7, 19, 41] and len(re_b1["noise_quant_runs"]) == 2
    ok = (
        res["status"] == "COMPLETE"
        and bool(res["stage_a_passed"])
        and len(res["completed_jobs"]) == 14
        and an_ver
        and rescored_ok
    )
    return {"passed": ok, "summary": res, "analysis_rescored_from_zip": rescored_ok}


__all__ = [
    "run_x5_end_to_end_canary",
    "run_x5_resume_and_fault_suite",
    "run_x5_stage_a_qualification",
]
