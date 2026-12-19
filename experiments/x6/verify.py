"""AN-RA V8-X6 Instrument Qualification, Donor Reuse, Adaptive Escalation & Fault Suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import (
    ConfirmLock,
    safe_extract_planthir_archive,
    validate_byte_decoder_resilience,
    validate_fp16_autocast_forward_backward,
    validate_model_and_gradients,
)
from v5_model.core import packed_layout
from v5_training.checkpoint import CheckpointStore

from .eval import analyze_x6_b1_bridge_factorial
from .models import (
    X6_ARCHITECTURES,
    build_x6_model,
    encode_prompt_and_target_pair,
    export_x6_leaf_inference_checkpoint,
    restore_x6_custody_checkpoint,
)
from .objectives import verify_b3_grammar_normalization_fixture
from .oracle import (
    build_frozen_query_answer_toy_fixture,
    run_x6_negative_fixtures,
    run_x6_stage_a_shortcut_audit,
)
from .plan import build_x6_campaign_ledger, run_x6_campaign, run_x6_single_job
from .schedule import build_x6_b1_all_schedules
from .tasks import (
    X6_SEMANTIC_EDIT_TYPES,
    build_semantic_group,
    build_x6_split,
    verify_x6_split_and_prompt_disjointness,
)


def run_x6_stage_a_qualification(*, canary: bool = False) -> dict[str, Any]:
    """Verify ZERO split/prompt overlaps, ZERO oracle conflicts, 8 shortcuts blocked, B1 exposure, and ALL 17 archs FP16+grad."""
    per_fam_split = 4 if canary else 16
    splits = {
        "train": build_x6_split(split="train", per_family=per_fam_split, rng_namespace="qual"),
        "dev": build_x6_split(split="dev", per_family=per_fam_split, rng_namespace="qual"),
        "confirm": build_x6_split(split="confirm", per_family=per_fam_split, rng_namespace="qual"),
        "ood_transfer": build_x6_split(split="ood_transfer", per_family=per_fam_split, rng_namespace="qual"),
    }
    disj = verify_x6_split_and_prompt_disjointness(splits)
    neg = run_x6_negative_fixtures()
    a1 = run_x6_stage_a_shortcut_audit(train_per_family=4 if canary else 8, dev_per_family=4 if canary else 8)
    toy_dp = build_frozen_query_answer_toy_fixture()
    b30 = verify_b3_grammar_normalization_fixture()

    b1_sched = build_x6_b1_all_schedules(
        seeds=(7,) if canary else (7, 19, 41),
        steps=88 if canary else 176,
        batch_size=16,
        repeated_parent_groups=88,
    )

    edits_ok = True
    for fam in ("X01", "X04", "X05", "X10", "C04_COMPOSITIONAL_SCAN", "C06_OPEN_WORLD_DEDUCTION", "C07_HIERARCHICAL_LISTOPS", "C10_LANGUAGE_MATH_TRANSFER"):
        for et in X6_SEMANTIC_EDIT_TYPES:
            ca, cb = build_semantic_group(fam, motif_id=0, instance_index=10, split="dev", edit_type=et)
            if et == "B":
                if ca["private_gold"]["resolved_answer"] == cb["private_gold"]["resolved_answer"] and ca["private_gold"]["typed_target"] == cb["private_gold"]["typed_target"]:
                    edits_ok = False
            elif et == "C":
                if ca["private_gold"]["typed_target"] != cb["private_gold"]["typed_target"]:
                    edits_ok = False

    # Check EVERY SINGLE ONE of the 17 architectures on CPU FP16 autocast + live gradient flow!
    arch_checks: dict[str, Any] = {}
    p_sample = "TYPE=LOPS ; EXPR=MIN(1,2) ; TOOLS=Q=0,R=0,C=1,B=4"
    ids, _, pend = encode_prompt_and_target_pair(p_sample, "ANSWER:1", max_length=640)
    toks = torch.tensor([ids], dtype=torch.long)
    pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
    archs_to_check = ("R-Ref", "Base", "C-REL-ShamOp", "C-MEM", "D-GRAFT", "D-GRAFT-Sham") if canary else X6_ARCHITECTURES
    for arch in archs_to_check:
        m = build_x6_model(arch, "tiny", seed=7)
        fp_rep = validate_fp16_autocast_forward_backward(
            m,
            lambda mod: mod(toks, pos, mask, prompt_end_positions=torch.tensor([pend], dtype=torch.long))["log_p_unified"][0, pend].sum(),
        )
        g_rep = validate_model_and_gradients(
            m,
            lambda mod: mod(toks, pos, mask, prompt_end_positions=torch.tensor([pend], dtype=torch.long))["log_p_unified"][0, pend].sum(),
        )
        arch_checks[arch] = {"fp16_passed": bool(fp_rep["passed"]), "grad_passed": bool(g_rep["passed"])}

    byte_shield = validate_byte_decoder_resilience(lambda s: UTF8.decode_lossy(list(s), strip_special=True))
    all_ok = (
        bool(disj["passed"])
        and bool(neg["passed"])
        and bool(a1["passed"])
        and bool(toy_dp["passed"])
        and bool(b30["passed"])
        and bool(b1_sched["all_audits_passed"])
        and edits_ok
        and bool(byte_shield["passed"])
        and all(v["fp16_passed"] and v["grad_passed"] for v in arch_checks.values())
    )
    return {
        "schema": "elendril-x6-stage-a-qualification-v1",
        "all_passed": bool(all_ok),
        "split_disjointness": disj,
        "negative_fixtures": neg,
        "shortcut_audit": a1,
        "frozen_query_answer_dp": toy_dp,
        "b30_grammar_norm": b30,
        "b1_exposure_audits": b1_sched["audits_by_seed"],
        "semantic_edits_verified": edits_ok,
        "arch_fp16_and_grad": arch_checks,
        "byte_decoder_shield": byte_shield,
    }


def run_x6_resume_and_fault_suite(tmp_dir: Path | str) -> dict[str, Any]:
    root = Path(tmp_dir)
    root.mkdir(parents=True, exist_ok=True)
    results: dict[str, bool] = {}

    job = {
        "job_id": "X6-FAULT-RESUME-TEST",
        "stage": "S1",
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
    rec_clean = run_x6_single_job(job=job, work_root=root / "clean", device="cpu", canary=True)
    res_dir = root / "interrupted"
    interrupted = False
    try:
        run_x6_single_job(job=job, work_root=res_dir, device="cpu", canary=True, interrupt_after_step=2)
    except InterruptedError:
        interrupted = True
    rec_resumed = run_x6_single_job(job=job, work_root=res_dir, device="cpu", canary=True, resume_from_step=True)
    results["mid_step_resume_exact_parity"] = (
        interrupted
        and abs(float(rec_clean["dev_marginal_acc"]) - float(rec_resumed["dev_marginal_acc"])) < 1e-6
        and rec_clean["custody_checkpoint_sha256"] == rec_resumed["custody_checkpoint_sha256"]
    )

    ck_root = res_dir / "jobs" / str(job["job_id"]) / "c"
    m_tmp = build_x6_model("R-Ref", "tiny", seed=7)
    swapped_rejected = False
    try:
        restore_x6_custody_checkpoint(ck_root, ckpt_sha256=rec_resumed["custody_checkpoint_sha256"], model=m_tmp, expected_spec_sha256="WRONG_SPEC")
    except ValueError:
        swapped_rejected = True
    results["swapped_spec_rejected"] = swapped_rejected

    bad_hash_rejected = False
    try:
        CheckpointStore(ck_root, "m").restore("f" * 64)
    except Exception:
        bad_hash_rejected = True
    results["bad_checkpoint_hash_rejected"] = bad_hash_rejected

    leaf = export_x6_leaf_inference_checkpoint(root / "leaf.pt", model=m_tmp, spec_sha256="abc123", code_sha256="0" * 40)
    results["leaf_marked_non_resumable"] = (leaf["resumable"] is False) and (leaf["optimizer_stripped"] is True)

    lock = ConfirmLock(root / "LOCK.json")
    lock.seal(["A", "B"])
    insp = lock.inspect(["A"])
    results["partial_confirm_stays_locked"] = (insp["unlocked"] is False) and (insp["status"] != "UNLOCKED")

    return {"schema": "elendril-x6-fault-suite-v1", "all_passed": all(results.values()), "checks": results}


def run_x6_end_to_end_canary(tmp_dir: Path | str, *, source_commit: str | None = None, x5_donor_input: Path | str | None = None) -> dict[str, Any]:
    """Run reduced-subset canary covering ALL 5 stages S0->S1->S2->S3->S4 + pre-export ANALYSIS.zip rescore."""
    root = Path(tmp_dir)
    sha = source_commit or ("e" * 40)
    res = run_x6_campaign(
        work_dir=root / "work",
        export_dir=root / "export",
        source_commit=sha,
        devices=("cpu",),
        stages=("S0", "S1", "S2", "S3", "S4"),
        session_minutes=60.0,
        reserve_minutes=5.0,
        canary=True,
        x5_donor_input=x5_donor_input,
        measured_seconds_per_update=0.05,
        inject_invalid_candidate_id="X6-S4-D1-D-GRAFT-Sham-s19",
    )
    an_zip = ((res.get("export_receipt") or {}).get("archives") or {}).get("analysis")
    an_ver = bool(((res.get("archive_verifications") or {}).get("analysis") or {}).get("verified", False))
    rescored_ok = False
    if an_zip and Path(an_zip).is_file():
        ex_dir = root / "rescored_analysis"
        safe_extract_planthir_archive(an_zip, ex_dir)
        jr = json.loads((ex_dir / "JOB_RECEIPTS.json").read_text(encoding="utf-8")).get("receipts", [])
        re_b1 = analyze_x6_b1_bridge_factorial(jr)
        rescored_ok = (re_b1["complete_seeds"] == [7, 19, 41]) and (ex_dir / "X6_CAMPAIGN_ANALYSIS.json").is_file()
    ok = (
        res["status"] == "COMPLETE"
        and bool(res["stage_a_passed"])
        and "X6-S4-D1-D-GRAFT-Sham-s19" in res["gated_invalid_jobs"]
        and an_ver
        and rescored_ok
    )
    return {"passed": ok, "summary": res, "analysis_rescored_from_zip": rescored_ok}


__all__ = [
    "run_x6_end_to_end_canary",
    "run_x6_resume_and_fault_suite",
    "run_x6_stage_a_qualification",
]
