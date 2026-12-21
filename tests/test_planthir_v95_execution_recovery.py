"""Comprehensive CPU verification for Palantiri ELENDIL V9.5 execution, recovery & Gauntlet integration."""

from __future__ import annotations

import hashlib
import json
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
import torch
from torch import nn

from anra_v5.palantiri import (
    LifecycleState,
    OutcomeCategory,
    PilotProfile,
    WarmParentIdentity,
    build_stable_launcher_manifest,
    build_v95_campaign_manifest,
    check_cold_confirmation_status,
    classify_stage_outcome,
    compute_immutable_id,
    deduplicate_exact_jobs,
    evaluate_campaign_completion,
    export_v95_bundles,
    forecast_volume_resources,
    format_owner_status,
    plan_dry_run_map,
    publish_or_load_warm_parent,
    reassemble_chunked_member,
    reconstruct_campaign_from_exports,
    restore_exact_training_snapshot,
    save_exact_training_snapshot,
    schedule_dual_t4_waves,
    validate_preflight_inputs,
    verify_dispatch_multiset,
    verify_launcher_compatibility,
    write_chunked_member_manifest,
)
from anra_v5.planthir.archives import _SAFE_ARCHIVE_MEMBER_MAX_BYTES


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _TinyNet(nn.Module):
    def __init__(self, d_in: int = 4, d_out: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, 8)
        self.fc2 = nn.Linear(8, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def test_immutable_ids_exact_dedup_optional_parent_and_no_legacy_s50() -> None:
    src = "a" * 40
    proto = "b" * 64

    with pytest.raises(ValueError, match="LEGACY_S50_RETRAINING_FORBIDDEN"):
        build_v95_campaign_manifest(source_commit=src, protocol_sha256=proto, legacy_s50_retraining=True)

    manifest = build_v95_campaign_manifest(source_commit=src, protocol_sha256=proto)
    sc = manifest["summary_counts"]
    assert sc["s9_fits"] == 72
    assert sc["s20_fits"] == 60
    assert sc["s50_original_fits"] == 12
    assert sc["frozen_audits"] == 2
    assert sc["cold_confirmation_jobs"] == 1
    assert sc["controls"] > 0

    # Immutable content-addressed ID prefixes
    first_ids = manifest["jobs"][0]["ids"]
    assert first_ids["hypothesis_id"].startswith("hyp-")
    assert first_ids["configuration_id"].startswith("cfg-")
    assert first_ids["fit_id"].startswith("fit-")
    assert manifest["confirmation_id"].startswith("cfm-")
    assert compute_immutable_id("correction", {"code": "G_CORR_1"}) == compute_immutable_id("correction", {"code": "G_CORR_1"})
    assert compute_immutable_id("evaluation", {"case": 1}) != compute_immutable_id("evaluation", {"case": 2})

    # Optional absent legacy parent does not block independent discovery S9 jobs
    dry = plan_dry_run_map(manifest, available_optional_parents=())
    assert dry["optional_parents_absent"]
    assert any(j.startswith("discovery-") for j in dry["runnable_now"])
    assert "audit_v94_billion_length" in dry["runnable_now"]
    assert "cold_confirmation_v95" in dry["blocked"]

    # Pilot subset preserves full authoritative registry
    pilot_m = build_v95_campaign_manifest(
        source_commit=src,
        protocol_sha256=proto,
        pilot_job_ids=[manifest["jobs"][0]["job_id"], manifest["jobs"][2]["job_id"]],
    )
    pilot_dry = plan_dry_run_map(pilot_m)
    assert pilot_dry["authoritative_total_jobs"] == sc["total_registered_jobs"]
    assert pilot_dry["pilot_subset_active"] is True
    assert pilot_dry["pilot_subset_count"] == 2

    # Exact-match-only deduplication
    base_job = {
        "job_id": "j1",
        "volume": "discovery",
        "track": "program",
        "arm": "demo_center",
        "scale": "S9",
        "seed": 701,
        "updates": 2048,
        "effective_batch_size": 16,
        "source_commit": src,
        "protocol_sha256": proto,
    }
    dup_job = {**base_job, "job_id": "j1_copy"}
    diff_seed = {**base_job, "job_id": "j1_s727", "seed": 727}
    dedup = deduplicate_exact_jobs([base_job, dup_job, diff_seed])
    assert dedup["exact_unique_count"] == 2
    assert dedup["duplicates"][0]["duplicate_of"] == "j1"


def test_preflight_validator_and_stable_launcher_remediations(tmp_path: Path) -> None:
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("weights.pt", b"ok")
    bad_zip = tmp_path / "corrupt.zip"
    bad_zip.write_bytes(b"not-a-zip")
    src_file = tmp_path / "mod.py"
    src_file.write_text("x = 1\n", encoding="utf-8")

    res = validate_preflight_inputs(
        required_inputs=[
            {"name": "missing_parent", "path": str(tmp_path / "nope.zip"), "remediation": "Attach ELENDRIL_V94_PARENTS.zip."},
            {"name": "good_wrong_sha", "path": str(good_zip), "sha256": "0" * 64, "required_members": ["weights.pt", "manifest.json"]},
            {"name": "corrupt_input", "path": str(bad_zip), "required_members": ["a"]},
            {"name": "optional_old", "path": str(tmp_path / "old.zip"), "optional": True},
        ],
        source_files={str(src_file): "f" * 64},
        expected_branch="palantiri",
        actual_branch="wrong-branch",
        expected_commit="a" * 40,
        actual_commit="b" * 40,
        expected_framework={"torch": "2.14"},
        actual_framework={"torch": "2.11.0"},
        adapter_capabilities={"supported_io_contracts": ["byte_lm"]},
        required_io_contract="numeric_readout",
        free_disk_bytes=100,
        estimated_work_bytes=500,
        estimated_export_bytes=200,
        disk_reserve_bytes=100,
        available_vram_bytes=1000,
        estimated_peak_vram_bytes=2000,
        effective_session_minutes=30.0,
        export_reserve_minutes=25.0,
        min_usable_minutes=15.0,
    )
    assert res["passed"] is False
    codes = {e["code"] for e in res["errors"]}
    for expected_code in (
        "MISSING_INPUT_FILE",
        "INPUT_SHA256_MISMATCH",
        "MISSING_ARCHIVE_MEMBER",
        "CORRUPT_ARCHIVE_INPUT",
        "SOURCE_CONTENT_DRIFT",
        "BRANCH_PIN_MISMATCH",
        "COMMIT_PIN_MISMATCH",
        "FRAMEWORK_VERSION_INCOMPATIBLE",
        "ADAPTER_CONTRACT_UNSUPPORTED",
        "DISK_EXPORT_BUDGET_INSUFFICIENT",
        "VRAM_BUDGET_EXCEEDED",
        "LAUNCH_BUDGET_TOO_SHORT",
    ):
        assert expected_code in codes, f"Missing {expected_code} in {codes}"
    assert all(e["remediation"] for e in res["errors"])
    assert res["warning_count"] == 1

    # Stable launcher manifest rejects silent source / protocol / budget drift
    lm = build_stable_launcher_manifest(
        launcher_id="v95_discovery",
        source_commit="a" * 40,
        branch="Elendril",
        protocol_sha256="p" * 64,
        input_mounts={"resume": {"mount_path": "/kaggle/input/v95-resume/RESUME.zip"}},
        framework_pins={"python": "3.11", "torch": "2.14"},
        min_session_minutes=60.0,
    )
    bad_lm = verify_launcher_compatibility(
        lm,
        actual_source_commit="z" * 40,
        actual_branch="Elendril",
        actual_protocol_sha256="q" * 64,
        actual_session_minutes=20.0,
    )
    assert bad_lm["passed"] is False
    lm_codes = {d["code"] for d in bad_lm["defects"]}
    assert {"SILENT_SOURCE_DRIFT", "PROTOCOL_DRIFT", "SESSION_BUDGET_BELOW_FLOOR"} <= lm_codes


def test_forecast_multiset_lpt_vs_fifo_and_tpu_gate() -> None:
    manifest = build_v95_campaign_manifest(source_commit="a" * 40, protocol_sha256="b" * 64, s9_count=4, s20_count=2, s50_count=1)
    cpu_pilot = PilotProfile("S9", "cpu", False, 10.0, 2.0, 0, 1024 * 1024, 4)
    fc_cpu = forecast_volume_resources(manifest, {"S9": cpu_pilot}, parallel_gpus=2)
    assert fc_cpu["honesty_tag"] == "GPU_RUNTIME_UNMEASURED_ON_CPU_HOST"
    assert fc_cpu["remaining_gpu_hours"] > 0

    # Multiset check must reject duplicate+dropped even when lengths match!
    pending = ["j1", "j2", "j3"]
    assert verify_dispatch_multiset(
        pending,
        [("w0", ["py", "--job-id", "j1"]), ("w1", ["py", "--job-id=j2"]), ("w0", ["py", "--job-id", "j3"])],
    )["verified"] is True
    with pytest.raises(ValueError, match="DISPATCH_MULTISET_MISMATCH"):
        verify_dispatch_multiset(
            pending,
            [("w0", ["py", "--job-id", "j1"]), ("w1", ["py", "--job-id", "j1"]), ("w0", ["py", "--job-id", "j3"])],
        )

    # Independent time-saving improvement: LPT dual-T4 beats naive FIFO on uneven job durations (zero jobs dropped)
    uneven = [{"job_id": f"j{i}", "estimated_seconds": d} for i, d in enumerate([100, 100, 100, 100, 600])]
    fifo = schedule_dual_t4_waves(uneven, num_workers=2, strategy="fifo")
    lpt = schedule_dual_t4_waves(uneven, num_workers=2, strategy="lpt")
    assert fifo["scheduled_count"] == lpt["scheduled_count"] == len(uneven)
    assert lpt["makespan_seconds"] < fifo["makespan_seconds"]
    assert lpt["utilization_fraction"] > fifo["utilization_fraction"]

    # Export reserve defers overflow jobs rather than clipping save window (usable = 450s)
    bounded = schedule_dual_t4_waves(uneven, num_workers=2, strategy="lpt", deadline_seconds=600, export_reserve_seconds=150)
    assert bounded["deferred_for_reserve"]

    # TPU dispatch strictly blocked without preflight pass
    with pytest.raises(RuntimeError, match="TPU_PREFLIGHT_REQUIRED"):
        schedule_dual_t4_waves(uneven, target_accelerator="tpu_v5e_8", tpu_preflight_passed=False)


def test_atomic_warm_parent_race_two_competing_workers(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(41)
    ref_model = _TinyNet()
    param_names = tuple(n for n, _ in ref_model.named_parameters())
    ident = WarmParentIdentity(
        parent_id="par-x9-s701",
        seed=701,
        warm_updates=1,
        scale="S9",
        effective_batch_size=16,
        planned_total_updates=10,
        dataset_digest="d" * 64,
        param_names=param_names,
    )
    parent_file = tmp_path / "warm_parent_701.pt"
    barrier = Barrier(2)
    next_x = torch.randn(4, 4)

    def _worker(idx: int):
        torch.manual_seed(100 + idx)
        random.seed(100 + idx)
        np.random.seed(100 + idx)
        m = _TinyNet()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
        x = torch.randn(4, 4)
        loss = m(x).pow(2).mean()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            next(m.parameters()).add_(float(idx) * 0.5)
        barrier.wait(timeout=30)
        res = publish_or_load_warm_parent(
            parent_file,
            identity=ident,
            model=m,
            optimizer=opt,
            scheduler=sched,
            sampler_state={"perm_index": 7 + idx},
            cursor={"update_index": 1, "microbatch_index": 0},
            partial_accumulation={"accum_step": 1, "accum_target": 2},
            data_ownership={"worker_id": f"w{idx}", "shard_id": 0},
        )
        # Perform identical next update on shared batch (threads share process-global RNG; Kaggle workers are separate processes)
        opt.zero_grad(set_to_none=True)
        nloss = m(next_x).pow(2).mean()
        nloss.backward()
        opt.step()
        sched.step()
        return res, [p.detach().clone() for p in m.parameters()], float(opt.param_groups[0]["lr"]), float(nloss.item())

    with ThreadPoolExecutor(2) as pool:
        (r0, p0, lr0, l0), (r1, p1, lr1, l1) = list(pool.map(_worker, (0, 1)))

    # Exactly one winner created the file; BOTH workers read the exact same parent & next update!
    assert {r0["won_publish_race"], r1["won_publish_race"]} == {True, False}
    assert r0["parent_file_sha256"] == r1["parent_file_sha256"]
    assert r0["model_param_digest"] == r1["model_param_digest"]
    assert r0["sampler_state"] == r1["sampler_state"]
    assert r0["cursor"] == r1["cursor"]
    assert r0["partial_accumulation"] == r1["partial_accumulation"]
    assert r0["data_ownership"] == r1["data_ownership"]
    assert l0 == pytest.approx(l1, abs=0.0)
    assert lr0 == lr1
    for a, b in zip(p0, p1):
        assert torch.equal(a, b)

    # Wrong identity (mismatched seed/budget) must be rejected
    bad_ident = WarmParentIdentity(
        parent_id="par-x9-s701",
        seed=999,
        warm_updates=1,
        scale="S9",
        effective_batch_size=16,
        planned_total_updates=10,
        dataset_digest="d" * 64,
        param_names=param_names,
    )
    with pytest.raises(ValueError, match="WARM_PARENT_IDENTITY_MISMATCH"):
        m_bad = _TinyNet()
        publish_or_load_warm_parent(
            parent_file,
            identity=bad_ident,
            model=m_bad,
            optimizer=torch.optim.AdamW(m_bad.parameters(), lr=1e-3),
            allow_publish=False,
        )


def test_interruption_matrix_partial_accumulation_parity_and_rejections(tmp_path: Path) -> None:
    # Uninterrupted control with 2-microbatch gradient accumulation
    torch.manual_seed(7)
    random.seed(7)
    np.random.seed(7)
    mb0, mb1 = torch.randn(2, 4), torch.randn(2, 4)

    m_ctrl = _TinyNet()
    opt_ctrl = torch.optim.AdamW(m_ctrl.parameters(), lr=1e-3)
    sch_ctrl = torch.optim.lr_scheduler.StepLR(opt_ctrl, step_size=1, gamma=0.9)
    opt_ctrl.zero_grad(set_to_none=True)
    (m_ctrl(mb0).pow(2).mean() / 2.0).backward()
    # Save mid-update (partial accumulation) right before mb1!
    snap_path = tmp_path / "mid_update.pt"
    saved = save_exact_training_snapshot(
        snap_path,
        parent_id="par-1",
        parent_sha256="p" * 64,
        planned_updates=10,
        effective_batch_size=4,
        model=m_ctrl,
        optimizer=opt_ctrl,
        scheduler=sch_ctrl,
        sampler_state={"idx": 1},
        cursor={"update_index": 0, "microbatch_index": 1},
        partial_accumulation={"accum_step": 1, "accum_target": 2},
        data_ownership={"worker_id": "lane0", "assigned_indices_sha256": "x" * 64},
    )
    # Finish update on uninterrupted control
    (m_ctrl(mb1).pow(2).mean() / 2.0).backward()
    opt_ctrl.step()
    sch_ctrl.step()
    ctrl_params = [p.detach().clone() for p in m_ctrl.parameters()]

    # Resume on fresh model/optimizer/scheduler
    m_res = _TinyNet()
    opt_res = torch.optim.AdamW(m_res.parameters(), lr=1e-3)
    sch_res = torch.optim.lr_scheduler.StepLR(opt_res, step_size=1, gamma=0.9)
    restored = restore_exact_training_snapshot(
        snap_path,
        model=m_res,
        optimizer=opt_res,
        scheduler=sch_res,
        expected_parent_id="par-1",
        expected_parent_sha256="p" * 64,
        expected_planned_updates=10,
        expected_effective_batch_size=4,
        min_committed_cursor_update=0,
    )
    assert restored["partial_accumulation"]["accum_step"] == 1
    assert restored["partial_accumulation"]["restored_grad_tensors"] > 0
    (m_res(mb1).pow(2).mean() / 2.0).backward()
    opt_res.step()
    sch_res.step()
    for a, b in zip(ctrl_params, m_res.parameters()):
        assert torch.equal(a, b)

    # Rejections: stale cursor, wrong parent ID, wrong parent SHA, mismatched budget, weights-only
    with pytest.raises(ValueError, match="STALE_CURSOR_REJECTED"):
        restore_exact_training_snapshot(
            snap_path, model=m_res, optimizer=opt_res, expected_parent_id="par-1",
            expected_planned_updates=10, expected_effective_batch_size=4, min_committed_cursor_update=2,
        )
    with pytest.raises(ValueError, match="WRONG_PARENT_ID"):
        restore_exact_training_snapshot(
            snap_path, model=m_res, optimizer=opt_res, expected_parent_id="par-wrong",
            expected_planned_updates=10, expected_effective_batch_size=4,
        )
    with pytest.raises(ValueError, match="WRONG_PARENT_SHA256"):
        restore_exact_training_snapshot(
            snap_path, model=m_res, optimizer=opt_res, expected_parent_id="par-1",
            expected_parent_sha256="0" * 64, expected_planned_updates=10, expected_effective_batch_size=4,
        )
    with pytest.raises(ValueError, match="MISMATCHED_UPDATE_BUDGET"):
        restore_exact_training_snapshot(
            snap_path, model=m_res, optimizer=opt_res, expected_parent_id="par-1",
            expected_planned_updates=99, expected_effective_batch_size=4,
        )
    weights_only = tmp_path / "weights_only.pt"
    torch.save(m_res.state_dict(), weights_only)
    with pytest.raises(ValueError, match="WEIGHTS_ONLY_OR_INVALID_EXACT_RESUME"):
        restore_exact_training_snapshot(
            weights_only, model=m_res, optimizer=opt_res, expected_parent_id="par-1",
            expected_planned_updates=10, expected_effective_batch_size=4,
        )
    assert saved["checkpoint_type"] == "exact_resume"


def test_chunked_member_manifest_and_tamper_detection(tmp_path: Path) -> None:
    payload = bytes((i * 37) % 256 for i in range(10_500))
    src = tmp_path / "s50_state.bin"
    src.write_bytes(payload)
    out = write_chunked_member_manifest(src, tmp_path / "chunks", member_name="ckpt/s50_state.bin", chunk_bytes=4096)
    mp = Path(out["manifest_path"])
    assert out["manifest"]["chunk_count"] == 3
    assert out["manifest"]["max_member_ceiling_bytes"] == _SAFE_ARCHIVE_MEMBER_MAX_BYTES

    dest = tmp_path / "rebuilt.bin"
    rec = reassemble_chunked_member(mp, dest, expected_total_sha256=_sha256_bytes(payload))
    assert rec["verified"] is True
    assert dest.read_bytes() == payload

    # Reordered index rejection
    bad_order = json.loads(mp.read_text(encoding="utf-8"))
    bad_order["chunks"][0], bad_order["chunks"][1] = bad_order["chunks"][1], bad_order["chunks"][0]
    bad_mp = tmp_path / "chunks" / "ckpt" / "bad_order.chunks.json"
    bad_mp.write_text(json.dumps(bad_order), encoding="utf-8")
    with pytest.raises(ValueError, match="reordered"):
        reassemble_chunked_member(bad_mp, tmp_path / "x.bin", chunks_root=tmp_path / "chunks")

    # Truncated part rejection
    p0 = tmp_path / "chunks" / "ckpt" / "s50_state.bin.part000"
    orig_p0 = p0.read_bytes()
    p0.write_bytes(orig_p0[:-10])
    with pytest.raises(ValueError, match="truncation"):
        reassemble_chunked_member(mp, tmp_path / "y.bin")
    p0.write_bytes(orig_p0)

    # Extra unexpected part rejection
    extra = tmp_path / "chunks" / "ckpt" / "s50_state.bin.part003"
    extra.write_bytes(b"sneaky")
    with pytest.raises(ValueError, match="extra chunk"):
        reassemble_chunked_member(mp, tmp_path / "z.bin")
    extra.unlink()

    # Missing part rejection
    p0.unlink()
    with pytest.raises(FileNotFoundError, match="Missing chunk"):
        reassemble_chunked_member(mp, tmp_path / "m.bin")


def test_gauntlet_v4_numeric_fix_coverage_confirmation_and_eval_absent_rehearsal(tmp_path: Path) -> None:
    from gauntlet.v4 import (
        IOContract,
        IOContractKind,
        LiveModelAdapter,
        run_stage1_checkpoint,
    )
    from gauntlet.v95 import build_v95_benchmark_suite, validate_panel_health

    # 1. Verify upstream 55321e89 numeric_readout fix runs natively with ZERO ADAPTER_ERROR!
    m = _TinyNet(d_in=4, d_out=1)
    adp = LiveModelAdapter(
        model_id="hex_num",
        architecture_id="TinyNum",
        io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        module=m,
        device="cpu",
        predict_numeric_fn=lambda prompts: [0.25 for _ in prompts],
    )
    s1 = run_stage1_checkpoint(adp, batch_size=8)
    assert s1["counts"]["ADAPTER_ERROR"] == 0
    assert any(v["test_id"] == "I02" and v["status"] == "PASS" for v in s1["verdicts"])
    assert any(v["test_id"] == "I03" and v["status"] == "NOT_APPLICABLE" for v in s1["verdicts"])

    # 2. Verify gauntlet.v95 benchmark suite + panel health gate runs cleanly on CPU
    suite = build_v95_benchmark_suite(seed=7)
    cases = next(iter(suite.values())) if isinstance(suite, dict) else list(suite)
    health = validate_panel_health(cases[:8])
    assert "accepted" in health

    # 3. Separated outcome taxonomy & coverage tracking
    c_miss = classify_stage_outcome(missing_input="parent.zip", expected_tester_ids=["H01", "I02"])
    c_infra = classify_stage_outcome(infra_error="CUDA OOM", expected_tester_ids=["H01", "I02"])
    c_incomp = classify_stage_outcome(report=None, expected_tester_ids=["H01", "I02"])
    c_adp = classify_stage_outcome(report={"verdicts": [{"test_id": "H01", "status": "ADAPTER_ERROR"}]}, expected_tester_ids=["H01", "I02"])
    c_mod = classify_stage_outcome(report={"verdicts": [{"test_id": "C01", "status": "FAIL"}]}, expected_tester_ids=["C01"])
    c_unsup = classify_stage_outcome(report={"verdicts": [{"test_id": "C01", "status": "UNSUPPORTED"}]}, expected_tester_ids=["C01"])
    assert c_miss["category"] == OutcomeCategory.MISSING_INPUT.value
    assert c_infra["category"] == OutcomeCategory.INFRASTRUCTURE_ERROR.value
    assert c_incomp["category"] == OutcomeCategory.INCOMPLETE_EVIDENCE.value
    assert c_adp["category"] == OutcomeCategory.ADAPTER_ERROR.value
    assert c_mod["category"] == OutcomeCategory.MODEL_FAIL.value
    assert c_unsup["category"] == OutcomeCategory.UNSUPPORTED.value
    assert c_adp["coverage_fraction"] == 0.5

    # 4. Released ConfirmLock without cold evidence is NEVER confirmed
    conf_bad = check_cold_confirmation_status(lock_released=True, cold_evidence_path=None)
    assert conf_bad["confirmed"] is False
    assert conf_bad["state"] == "LOCK_RELEASED_WITHOUT_COLD_EVIDENCE"

    ev_file = tmp_path / "CONFIRM_EVIDENCE.jsonl"
    ev_file.write_text('{"ok": true}\n', encoding="utf-8")
    conf_ok = check_cold_confirmation_status(
        lock_released=True,
        cold_evidence_path=ev_file,
        expected_evidence_sha256=_sha256_bytes(ev_file.read_bytes()),
    )
    assert conf_ok["confirmed"] is True

    # 5. Rehearsal: training finished, evaluation absent -> campaign MUST stay INCOMPLETE!
    manifest = build_v95_campaign_manifest(
        source_commit="a" * 40, protocol_sha256="b" * 64, s9_count=2, s20_count=0, s50_count=0,
        include_frozen_audits=False, include_cold_confirmation=False,
    )
    job_states = {
        j["job_id"]: {"state": LifecycleState.COMPLETED_UNTESTED.value, "updates_completed": j["updates"], "updates_remaining": 0}
        for j in manifest["jobs"]
    }
    comp = evaluate_campaign_completion(manifest, job_states, confirmation_status=conf_bad)
    assert comp["training_complete"] is True
    assert comp["evaluation_complete"] is False
    assert comp["scientifically_complete"] is False
    assert comp["status"] == "TRAINING_COMPLETE_EVAL_INCOMPLETE"

    # 6. Export verified RESUME + lightweight ANALYSIS bundles & reconstruct cleanly from exports alone
    ckpt = tmp_path / "active_state.bin"
    ckpt.write_bytes(b"Z" * 10_000)
    bundles = export_v95_bundles(
        tmp_path / "exports",
        prefix="ELENDRIL_V95_REHEARSAL",
        manifest=manifest,
        job_states=job_states,
        logs=["pilot complete", "eval pending"],
        utilization={"gpu_util_fraction": 0.0, "measured": False},
        forecast={"remaining_gpu_hours": 0.0, "estimated_wall_minutes": 0.0, "honesty_tag": "GPU_RUNTIME_UNMEASURED_ON_CPU_HOST"},
        coverage=c_adp,
        obligations=[{"id": "OBL-1", "status": "PENDING_EVAL"}],
        confirmation_status=conf_bad,
        next_command="python -m experiments.v95.campaign --evaluate-pending",
        checkpoint_files={"ckpts/active_state.bin": ckpt},
        chunk_bytes=4096,
    )
    assert bundles["chunk_manifests"]
    rebuilt = reconstruct_campaign_from_exports(
        bundles["resume_zip"],
        analysis_zip=bundles["analysis_zip"],
        expected_resume_sha256=bundles["resume_sha256"],
        expected_analysis_sha256=bundles["analysis_sha256"],
    )
    assert rebuilt["verified"] is True
    assert rebuilt["analysis_verified"] is True
    assert rebuilt["completion"]["status"] == "TRAINING_COMPLETE_EVAL_INCOMPLETE"
    assert rebuilt["reassembled_members"][0]["total_size"] == 10_000

    # Owner-facing status text check
    with zipfile.ZipFile(bundles["analysis_zip"], "r") as zf:
        summary_doc = json.loads(zf.read("summary.json"))
    status_txt = format_owner_status(summary_doc)
    assert "TRAINING_COMPLETE_EVAL_INCOMPLETE" in status_txt
    assert "LOCK_RELEASED_WITHOUT_COLD_EVIDENCE" in status_txt

    # Tamper test: corrupt one byte inside RESUME zip and verify rejection!
    bad_resume = tmp_path / "exports" / "TAMPERED_RESUME.zip"
    with zipfile.ZipFile(bundles["resume_zip"], "r") as zin, zipfile.ZipFile(bad_resume, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "summary.json":
                data = data.replace(b"PENDING_EVAL", b"TAMPERED_VAL")
            zout.writestr(info, data)
    with pytest.raises(ValueError, match="CORRUPT_MEMBER_SHA256"):
        reconstruct_campaign_from_exports(bad_resume)


def test_gauntlet_v95_bridge_end_to_end_wrong_device_and_external_panel(tmp_path: Path) -> None:
    from anra_v5.palantiri import GauntletBridge
    from gauntlet.v4 import (
        AdapterContractError,
        IOContract,
        IOContractKind,
        LiveModelAdapter,
        run_stage1_checkpoint,
    )
    from gauntlet.v95 import (
        ExpectedCaseManifest,
        V95PredictionCache,
        build_v95_benchmark_suite,
        build_v95_replay_subjects,
    )

    # 1. Wrong-device probe on Gauntlet v4 must raise AdapterContractError on unavailable CUDA
    #    AND surface ADAPTER_ERROR (never 0% model score) if device mismatches at runtime.
    with pytest.raises(AdapterContractError, match="CUDA_UNAVAILABLE"):
        LiveModelAdapter(
            model_id="wrong_dev",
            architecture_id="TinyNet",
            io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
            module=_TinyNet(d_in=4, d_out=1),
            device="cuda:9",
            predict_numeric_fn=lambda prompts: [0.0 for _ in prompts],
        )
    mismatch_adp = LiveModelAdapter(
        model_id="runtime_mismatch",
        architecture_id="TinyNet",
        io_contract=IOContract(kind=IOContractKind.NUMERIC_READOUT),
        module=_TinyNet(d_in=4, d_out=1),
        device="cpu",
        predict_numeric_fn=lambda prompts: [0.0 for _ in prompts],
    )
    mismatch_adp.expected_device = torch.device("cuda:0")
    bad_res = run_stage1_checkpoint(mismatch_adp, batch_size=4)
    assert bad_res["counts"]["ADAPTER_ERROR"] >= 1

    # 2. Full Palantiri GauntletBridge <-> gauntlet.v95 Stage 0 -> Stage 1 -> cold rescore -> Stage 2
    suite = build_v95_benchmark_suite(seed=11)
    cases = next(iter(suite.values())) if isinstance(suite, dict) else list(suite)
    subjects = build_v95_replay_subjects()
    oracle_adp = subjects["good_oracle"]
    wrong_dev_v95 = subjects["broken_wrong_device"]
    unsup_adp = subjects["unsupported_interventions"]

    # Wrong-device V9.5 subject must classify as ADAPTER_ERROR (never MODEL_FAIL)
    s0_bad_dev = GauntletBridge.run_v95_stage0_gate(wrong_dev_v95, cases, fail_fast=False)
    assert s0_bad_dev["outcome_category"] == "ADAPTER_ERROR"
    assert s0_bad_dev["blocks_training"] is True

    # Good oracle Stage 0 -> Stage 1 -> cold rescore -> Stage 2 comparison
    s0 = GauntletBridge.run_v95_stage0_gate(oracle_adp, cases, fail_fast=False)
    assert "outcome_category" in s0 and "blocks_training" in s0

    exp_manifest = ExpectedCaseManifest.from_cases("v95_ext_24", cases[:24])
    cache = V95PredictionCache()
    s1_base = GauntletBridge.run_v95_stage1_eval(
        unsup_adp, cases[:24], manifest=exp_manifest, cache=cache, out_dir=tmp_path / "v95_s1_base"
    )
    s1_cand = GauntletBridge.run_v95_stage1_eval(
        oracle_adp, cases[:24], manifest=exp_manifest, cache=cache, out_dir=tmp_path / "v95_s1_cand"
    )
    assert s1_base["no_cross_task_average"] is True
    assert s1_cand["no_cross_task_average"] is True

    cold = GauntletBridge.cold_rescore_v95_bundle(
        tmp_path / "v95_s1_cand", cases[:24], expected_manifest=exp_manifest
    )
    assert cold["digest_verified"] is True

    s2 = GauntletBridge.run_v95_stage2_comparison(
        [s1_base, s1_cand],
        baseline_arm_id=unsup_adp.subject_id,
        out_dir=tmp_path / "v95_s2",
    )
    assert (tmp_path / "v95_s2" / "V95_OWNER_REPORT.md").is_file()
    assert (tmp_path / "v95_s2" / "V95_COMPARISON_MATRIX.json").is_file()
    assert (tmp_path / "v95_s2" / "V95_HANDOFF_CONTRACT.json").is_file()
    assert s2["matrix"]["no_cross_task_average"] is True
    assert len(s2["matrix"]["arms"]) == 2


def test_exact_mcnemar_large_discordance_no_overflow() -> None:
    from anra_v5.palantiri import exact_mcnemar_test

    one_sided = exact_mcnemar_test([False] * 1024, [True] * 1024)
    assert one_sided["discordant"] == 1024
    assert one_sided["p_value"] == 2.0**-1023

    balanced = exact_mcnemar_test([True, False] * 4096, [False, True] * 4096)
    assert balanced["discordant"] == 8192
    assert balanced["p_value"] == 1.0


def test_export_session_archives_summary_first_and_enospc_fallback(tmp_path: Path, monkeypatch) -> None:
    import errno
    import zipfile as zf_mod

    from anra_v5.palantiri import estimate_export_disk_bytes, export_session_archives

    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    summary_file = src_dir / "FINAL_STATUS.json"
    summary_file.write_text('{"status": "PARTIAL"}\n', encoding="utf-8")
    weights_file = src_dir / "weights.pt"
    weights_payload = b"W" * 4096
    weights_file.write_bytes(weights_payload)

    f_map = {"FINAL_STATUS.json": summary_file, "jobs/j1/weights.pt": weights_file}
    assert estimate_export_disk_bytes(f_map) == summary_file.stat().st_size + len(weights_payload)

    # Inject ENOSPC only on the first _FULL.zip write attempt (after _SUMMARY.zip succeeds)
    real_zip = zf_mod.ZipFile
    failed_once = {"done": False}

    class _FlakyZip(real_zip):  # type: ignore[misc,valid-type]
        def __init__(self, file, mode="r", *args, **kwargs):
            if mode == "w" and "FULL" in str(file) and not failed_once["done"]:
                failed_once["done"] = True
                raise OSError(errno.ENOSPC, "No space left on device")
            super().__init__(file, mode, *args, **kwargs)

    monkeypatch.setattr("anra_v5.planthir.archives.zipfile.ZipFile", _FlakyZip)
    receipt = export_session_archives(
        src_dir,
        out_dir,
        prefix="ENOSPCTEST",
        full_files=f_map,
        summary_files={"FINAL_STATUS.json": summary_file},
        summary_first=True,
        fallback_on_enospc=True,
        min_free_bytes_headroom=0,
    )
    assert receipt["full_zip_split_for_enospc"] is True
    assert receipt["storage_notice"] is not None
    ext = receipt["storage_notice"]["external_weights"]
    assert "jobs/j1/weights.pt" in ext
    assert ext["jobs/j1/weights.pt"]["sha256"] == _sha256_bytes(weights_payload)
    assert (out_dir / "ENOSPCTEST_SUMMARY.zip").is_file()
    assert (out_dir / "ENOSPCTEST_FULL.zip").is_file()
    with real_zip(out_dir / "ENOSPCTEST_FULL.zip", "r") as z:
        names = set(z.namelist())
        assert "STORAGE.json" in names
        assert "jobs/j1/weights.pt" not in names


def test_pf1_pf2_pf3_pf4_pf5_briareus_feedback_fixes(tmp_path: Path) -> None:
    from anra_v5.palantiri import (
        SelectionReceipt,
        build_pinned_kaggle_notebook,
        discover_resume_archive,
        load_resume_state,
        run_dual_gpu_campaign,
        verify_selection_receipt,
    )

    # PF-1: save_exact_training_snapshot rejects missing, negative, or bool update_index at save time
    m = _TinyNet()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for bad_cursor in ({}, {"update": 5}, {"update_index": -1}, {"update_index": True}):
        with pytest.raises(ValueError, match="INVALID_CURSOR"):
            save_exact_training_snapshot(
                tmp_path / "bad_cur.pt",
                parent_id="p1",
                parent_sha256=None,
                planned_updates=10,
                effective_batch_size=4,
                model=m,
                optimizer=opt,
                cursor=bad_cursor,
            )

    # PF-2: load_resume_state returns verified manifest, job_states, checkpoint_paths, and reassembled_paths
    src = "a" * 40
    proto = "b" * 64
    manifest = build_v95_campaign_manifest(
        source_commit=src,
        protocol_sha256=proto,
        s9_count=4,
        s20_count=0,
        s50_count=0,
        include_frozen_audits=False,
        include_cold_confirmation=False,
    )
    small_ckpt = tmp_path / "small.pt"
    small_ckpt.write_bytes(b"S" * 64)
    big_ckpt = tmp_path / "big.pt"
    big_ckpt.write_bytes(b"B" * 9000)
    bundles = export_v95_bundles(
        tmp_path / "exp",
        prefix="VX95_TEST",
        manifest=manifest,
        job_states={manifest["jobs"][0]["job_id"]: {"state": LifecycleState.EVALUATED.value}},
        next_command="resume",
        checkpoint_files={"ckpts/small.pt": small_ckpt, "ckpts/big.pt": big_ckpt},
        chunk_bytes=4096,
    )
    loaded = load_resume_state(bundles["resume_zip"], tmp_path / "unpacked")
    assert loaded["verified"] is True
    assert loaded["manifest"]["source_commit"] == src
    assert manifest["jobs"][0]["job_id"] in loaded["job_states"]
    assert "ckpts/small.pt" in loaded["checkpoint_paths"]
    assert loaded["checkpoint_paths"]["ckpts/small.pt"].is_file()
    assert "ckpts/big.pt" in loaded["reassembled_paths"]
    assert loaded["reassembled_paths"]["ckpts/big.pt"].read_bytes() == b"B" * 9000

    # PF-3: discover_resume_archive + run_dual_gpu_campaign + notebook env knobs & shallow clone
    nested = tmp_path / "kaggle_input" / "run1"
    nested.mkdir(parents=True)
    target_zip = nested / "VX95_TEST_RESUME.zip"
    target_zip.write_bytes(Path(bundles["resume_zip"]).read_bytes())
    found = discover_resume_archive([tmp_path / "kaggle_input"], prefix="VX95_TEST")
    assert found == target_zip

    exp_only = run_dual_gpu_campaign(manifest, run_job_fn=lambda j, d: {}, export_only=True)
    assert exp_only["mode"] == "export_only" and exp_only["executed_job_ids"] == []

    pilot_run = run_dual_gpu_campaign(
        manifest,
        run_job_fn=lambda j, d: {"state": LifecycleState.COMPLETED_UNTESTED.value, "updates_completed": j["updates"]},
        pilot_only=True,
        pilot_limit=2,
        device_ids=["cpu", "cpu"],
    )
    assert pilot_run["mode"] == "pilot_only" and len(pilot_run["executed_job_ids"]) == 2

    def _flaky_job(job, dev):
        if job["job_id"] == manifest["jobs"][1]["job_id"]:
            raise RuntimeError("boom")
        return {"state": LifecycleState.COMPLETED_UNTESTED.value, "updates_completed": job["updates"]}

    full_run = run_dual_gpu_campaign(
        manifest,
        run_job_fn=_flaky_job,
        num_workers=2,
        strategy="lpt",
        device_ids=["cpu:0", "cpu:1"],
    )
    assert len(full_run["executed_job_ids"]) == 4
    assert len(full_run["failures"]) == 1
    assert full_run["failures"][0]["state"] == LifecycleState.FAILED_INFRA.value

    nb = build_pinned_kaggle_notebook(
        source_commit=src,
        title="VX9.5 Test",
        repo_url="https://example.com/repo.git",
        launch_command=["python", "-m", "experiments.vx95.campaign"],
        branch_name="Elendril",
        pilot_only=True,
        export_only=False,
        prior_selection="/kaggle/input/sel/PRIOR_SELECTION.json",
        resume_input_root="/kaggle/input",
        owner_authorized=False,
    )
    setup_src = "".join(nb["cells"][1]["source"])
    assert "'--depth', '1', '--single-branch', '--branch', 'Elendril'" in setup_src
    assert "PILOT_ONLY = True" in setup_src
    assert "EXPORT_ONLY = False" in setup_src
    assert "PLANTHIR_PRIOR_SELECTION" in setup_src
    assert "PLANTHIR_RESUME_INPUT_ROOT" in setup_src

    # PF-4: SelectionReceipt verification + dynamic selected_wave hydration
    bad_sel = SelectionReceipt(
        status="UNQUALIFIED",
        protocol_sha256=proto,
        source_commit=src,
        selected_candidates=({"arm": "cand_a"},),
    )
    assert verify_selection_receipt(bad_sel, expected_protocol_sha256=proto, expected_source_commit=src)["valid"] is False
    with pytest.raises(ValueError, match="INVALID_SELECTION_RECEIPT"):
        build_v95_campaign_manifest(source_commit=src, protocol_sha256=proto, s9_count=2, s20_count=0, s50_count=0, selection_receipt=bad_sel)

    good_sel = SelectionReceipt(
        status="CANDIDATES_QUALIFIED",
        protocol_sha256=proto,
        source_commit=src,
        selected_candidates=({"arm": "cand_a", "seed": 701, "scale": "S20"}, {"arm": "cand_b", "seed": 727, "scale": "S20"}),
    )
    hyd_m = build_v95_campaign_manifest(
        source_commit=src, protocol_sha256=proto, s9_count=2, s20_count=0, s50_count=0, selection_receipt=good_sel
    )
    assert hyd_m["summary_counts"]["selected_wave_fits"] == 2
    assert any(j["volume"] == "selected_wave" for j in hyd_m["jobs"])

    # PF-5: max_session_minutes hard cap & min_export_reserve_minutes check
    cap_res = validate_preflight_inputs(
        required_inputs=[],
        effective_session_minutes=660.0,
        export_reserve_minutes=10.0,
        max_session_minutes=600.0,
        min_export_reserve_minutes=25.0,
        selection_receipt=bad_sel,
        expected_protocol_sha256=proto,
        expected_commit=src,
    )
    assert cap_res["passed"] is False
    cap_codes = {e["code"] for e in cap_res["errors"]}
    assert {"SESSION_BUDGET_EXCEEDS_CAP", "EXPORT_RESERVE_TOO_SMALL", "INVALID_SELECTION_RECEIPT"} <= cap_codes
