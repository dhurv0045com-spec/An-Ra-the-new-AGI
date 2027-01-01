"""CPU-only verification suite for Palantiri Level-10 production hardening, DIA-72..98/Janus Nova fixes & active-science engine."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

import anra_v5.palantiri as palantiri_ns
import anra_v5.planter as planter_ns
import anra_v5.planthir as planthir_ns
from anra_v5.palantiri import (
    CampaignDesignSpec,
    ContinualEpisodeLedger,
    GauntletBridge,
    HardwareAttestation,
    LaptopGuard,
    Palantiri,
    PalantiriExperimentSession,
    audit_active_chunk_schedule_parity,
    audit_disjoint_active_splits,
    audit_dual_gpu_worker_safety,
    audit_optimizer_param_binding,
    audit_portable_archive_hygiene,
    audit_post_selection_double_dipping,
    audit_token_starvation_and_compute_ledger,
    build_pinned_kaggle_notebook,
    calibrate_and_lock_budget,
    compile_campaign_plan,
    deterministic_kernel_context,
    discover_resume_archive,
    load_resume_state,
    run_dual_gpu_campaign,
    run_production_hardening_shield_suite,
    verify_campaign_bundle_completeness,
    verify_commit_pushed_to_remote,
    verify_deterministic_audit,
    verify_interrupt_resume_bit_exactness,
    verify_pinned_notebook_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "anra_v5.palantiri", *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _make_clean_zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return path


def _make_mock_stage1_report(arm_id: str, *, cognitive_pass: int = 5, total_cog: int = 7) -> dict[str, Any]:
    verdicts = [
        {"test_id": "I01", "status": "PASS", "category": "integrity", "value": 1.0},
        {"test_id": "I02", "status": "PASS", "category": "integrity", "value": 1.0},
        {"test_id": "I03", "status": "PASS", "category": "integrity", "value": 1.0},
        {"test_id": "E01", "status": "PASS", "category": "efficiency", "value": 1.0},
        {"test_id": "A03", "status": "PASS", "category": "architecture", "value": 0.8},
        {"test_id": "A04", "status": "PASS", "category": "architecture", "value": 0.9},
    ]
    for i in range(1, total_cog + 1):
        verdicts.append(
            {
                "test_id": f"C0{i}",
                "status": "PASS" if i <= cognitive_pass else "FAIL",
                "category": "cognition",
                "value": 1.0 if i <= cognitive_pass else 0.0,
            }
        )
    return {
        "schema": "gauntlet-stage1-v4",
        "model_id": arm_id,
        "verdicts": verdicts,
    }


def test_namespace_and_manual_mirror_parity() -> None:
    assert set(planthir_ns.__all__) == set(palantiri_ns.__all__)
    assert set(planthir_ns.__all__) == set(planter_ns.__all__)
    for name in (
        "PalantiriExperimentSession",
        "ContinualEpisodeLedger",
        "LaptopGuard",
        "audit_token_starvation_and_compute_ledger",
        "calibrate_and_lock_budget",
        "audit_portable_archive_hygiene",
        "audit_optimizer_param_binding",
        "audit_dual_gpu_worker_safety",
        "deterministic_kernel_context",
        "verify_commit_pushed_to_remote",
        "run_production_hardening_shield_suite",
        "run_boot_all",
    ):
        assert hasattr(palantiri_ns, name)
        assert hasattr(planter_ns, name)

    for fname in ("PALANTIRI_AGENT.md", "orchestrator_agent.md", "execution_agent.md"):
        root_bytes = (REPO_ROOT / fname).read_bytes()
        assert (REPO_ROOT / "anra_v5" / "planthir" / fname).read_bytes() == root_bytes
        assert (REPO_ROOT / "research" / "planthir" / fname).read_bytes() == root_bytes


def test_production_hardening_shield_suite_passes() -> None:
    res = run_production_hardening_shield_suite()
    assert res["passed"] is True
    assert res["status"] == "PRODUCTION_HARDENING_PASS"
    assert res["passed_shields"] == 5
    assert res["total_shields"] == 5

    facade_res = Palantiri.production_shield()
    assert facade_res["passed"] is True


def test_compute_ledger_starvation_padding_supervision_and_iso_skew() -> None:
    bad = audit_token_starvation_and_compute_ledger(
        param_count=20_000_000,
        real_nonpad_tokens=100_000,
        padding_tokens=400_000,
        supervised_tokens=5_000,
        wall_seconds=10.0,
        hardware_profile="t4_fp16",
        arm_token_counts={"arm_a": 100_000, "arm_b": 150_000},
    )
    assert bad["passed"] is False
    codes = {d["code"] for d in bad["defects"]}
    assert {
        "TOKEN_STARVATION_SEVERE",
        "EXCESSIVE_PADDING_WASTE",
        "LOW_SUPERVISION_DENSITY",
        "ISO_TOKEN_SKEW",
    }.issubset(codes)

    good = audit_token_starvation_and_compute_ledger(
        param_count=20_000_000,
        real_nonpad_tokens=50_000_000,
        padding_tokens=2_000_000,
        supervised_tokens=40_000_000,
        wall_seconds=100.0,
        hardware_profile="t4_fp16",
        arm_token_counts={"arm_a": 50_000_000, "arm_b": 49_500_000},
    )
    assert good["passed"] is True
    assert good["status"] == "COMPUTE_LEDGER_HEALTHY"
    assert good["mfu_pct"] is not None and good["mfu_pct"] > 0.0
    assert good["effective_tok_per_sec"] == 500_000.0


def test_calibrate_and_lock_budget_oom_halving_reuse_tamper_and_mismatch(tmp_path: Path) -> None:
    lock_path = tmp_path / "CALIBRATED_BUDGET_LOCK.json"
    attempts: list[int] = []

    def measure_fn(mb: int) -> float:
        attempts.append(mb)
        if mb > 8:
            raise RuntimeError("CUDA out of memory while allocating tensor")
        return 0.5

    first = calibrate_and_lock_budget(
        lock_path,
        measure_step_fn=measure_fn,
        n_jobs=4,
        n_workers=2,
        target_minutes=120.0,
        reserve_minutes=20.0,
        stage_weights={"s1": 1.0, "s2": 3.0},
        initial_microbatch=32,
        min_microbatch=2,
    )
    assert first["locked_reused"] is False
    assert first["calibrated_microbatch"] == 8
    assert first["oom_halvings"] == 2
    assert attempts == [32, 16, 8]
    assert sum(first["stage_steps"].values()) == first["total_steps_per_job"]

    def never_called(_mb: int) -> float:
        raise AssertionError("measure_step_fn must NOT run when reusing a valid budget lock")

    reused = calibrate_and_lock_budget(
        lock_path,
        measure_step_fn=never_called,
        n_jobs=4,
        n_workers=2,
        stage_weights={"s1": 1.0, "s2": 3.0},
    )
    assert reused["locked_reused"] is True
    assert reused["lock_sha256"] == first["lock_sha256"]
    assert reused["stage_steps"] == first["stage_steps"]

    with pytest.raises(ValueError, match="BUDGET_LOCK_MISMATCH"):
        calibrate_and_lock_budget(lock_path, n_jobs=6, n_workers=2, stage_weights={"s1": 1.0, "s2": 3.0})

    data = json.loads(lock_path.read_text(encoding="utf-8"))
    data["total_steps_per_job"] += 1
    lock_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="BUDGET_LOCK_TAMPERED"):
        calibrate_and_lock_budget(lock_path, n_jobs=4, n_workers=2, stage_weights={"s1": 1.0, "s2": 3.0})


def test_deterministic_context_optimizer_binding_and_dual_gpu_safety() -> None:
    with deterministic_kernel_context(warn_only=True):
        assert torch.are_deterministic_algorithms_enabled() is True

    res_check = verify_interrupt_resume_bit_exactness(enforce_deterministic=True)
    assert res_check["passed"] is True
    assert res_check["deterministic_kernels_enforced"] is True

    m1 = nn.Linear(4, 2)
    opt_good = torch.optim.SGD(m1.parameters(), lr=0.01)
    assert audit_optimizer_param_binding(m1, opt_good)["passed"] is True

    m2 = nn.Linear(4, 2)
    bind_bad = audit_optimizer_param_binding(m2, opt_good)
    assert bind_bad["passed"] is False
    assert {d["code"] for d in bind_bad["defects"]} == {
        "UNBOUND_MODEL_PARAMETERS",
        "ORPHANED_OPTIMIZER_PARAMETERS",
    }

    unsafe_src = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "import torch\n"
        "def run():\n"
        "    torch.manual_seed(7)\n"
        "    with ThreadPoolExecutor(max_workers=2) as pool:\n"
        "        return 'cuda:0'\n"
    )
    unsafe = audit_dual_gpu_worker_safety(unsafe_src)
    assert unsafe["passed"] is False
    assert {d["code"] for d in unsafe["defects"]} == {
        "UNSAFE_CUDA_THREADPOOL_RACE",
        "GLOBAL_RNG_RACE_IN_THREADPOOL",
    }

    safe_src = "import subprocess\ndef run():\n    return subprocess.run(['python', 'w.py'])\n"
    assert audit_dual_gpu_worker_safety(safe_src)["passed"] is True


def test_portable_archive_hygiene_and_completeness_gate(tmp_path: Path) -> None:
    clean_zip = _make_clean_zip(
        tmp_path / "clean.zip",
        {
            "AGI_DISCOVERY_SYNTHESIS.md": b"# synthesis\n",
            "joint_comparison.json": b"{}\n",
            "GAUNTLET_GPU_SCORECARD.json": b"{}\n",
            "SCIENTIFIC_OBLIGATIONS.json": json.dumps({"unresolved_obligation_ids": []}).encode("utf-8"),
            "manifest.json": json.dumps({"file_hashes": {"a/b.json": "abc"}}).encode("utf-8"),
        },
    )
    assert audit_portable_archive_hygiene(clean_zip)["passed"] is True
    assert verify_campaign_bundle_completeness(clean_zip)["passed"] is True

    bad_zip = tmp_path / "backslash.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo("jobs/arm1/DONE.json")
        info.filename = "jobs\\arm1\\DONE.json"
        zf.writestr(info, b"{}")
        zf.writestr("manifest.json", json.dumps({"file_hashes": {"jobs\\arm1\\DONE.json": "abc"}}).encode("utf-8"))
        zf.writestr("../escape.txt", b"bad")
        zf.writestr("AGI_DISCOVERY_SYNTHESIS.md", b"# s\n")
        zf.writestr("joint_comparison.json", b"{}\n")
        zf.writestr("GAUNTLET_GPU_SCORECARD.json", b"{}\n")
        zf.writestr("SCIENTIFIC_OBLIGATIONS.json", json.dumps({"unresolved_obligation_ids": []}).encode("utf-8"))
    bad_zip.write_bytes(buf.getvalue())

    hyg = audit_portable_archive_hygiene(bad_zip)
    assert hyg["passed"] is False
    codes = {v["code"] for v in hyg["violations"]}
    assert {
        "NON_PORTABLE_BACKSLASH_ZIP_MEMBER",
        "NON_PORTABLE_BACKSLASH_MANIFEST_KEY",
        "UNSAFE_ARCHIVE_MEMBER_PATH",
    }.issubset(codes)
    comp = verify_campaign_bundle_completeness(bad_zip)
    assert comp["passed"] is False


def test_unzipped_resume_discovery_protocol_match_and_crash_safe_partial(tmp_path: Path) -> None:
    ds_root = tmp_path / "kaggle_input" / "my_resume_ds"
    done_dir = ds_root / "jobs" / "job_a"
    done_dir.mkdir(parents=True)
    (done_dir / "DONE.json").write_text(json.dumps({"job_id": "job_a", "status": "DONE"}), encoding="utf-8")
    (ds_root / "manifest.json").write_text(
        json.dumps({"curriculum_version": "v2", "protocol_sha256": "abc123"}), encoding="utf-8"
    )

    found = discover_resume_archive([tmp_path / "kaggle_input"], prefix="PREFIX")
    assert found == ds_root

    loaded = load_resume_state(
        ds_root,
        tmp_path / "extract",
        expected_curriculum_version="v2",
        expected_protocol_sha256="abc123",
    )
    assert loaded["verified"] is True
    assert loaded["source_kind"] == "unzipped_dir"
    assert "job_a" in loaded["job_states"]

    with pytest.raises(ValueError, match="RESUME_VERSION_MISMATCH"):
        load_resume_state(ds_root, tmp_path / "extract2", expected_curriculum_version="v3")

    with pytest.raises(ValueError, match="RESUME_VERSION_MISMATCH"):
        load_resume_state(ds_root, tmp_path / "extract3", expected_protocol_sha256="deadbeef")

    legacy_root = tmp_path / "legacy_unversioned"
    legacy_done = legacy_root / "jobs" / "job_old"
    legacy_done.mkdir(parents=True)
    (legacy_done / "DONE.json").write_text(json.dumps({"job_id": "job_old", "status": "DONE"}), encoding="utf-8")
    (legacy_root / "manifest.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="RESUME_VERSION_MISMATCH"):
        load_resume_state(legacy_root, tmp_path / "extract4", expected_curriculum_version="v2")

    partial_dir = tmp_path / "partial"
    mirror_dir = tmp_path / "working"

    def run_job_fn(job: dict[str, Any], _device: str) -> dict[str, Any]:
        if job["job_id"] == "j_fail":
            raise RuntimeError("boom")
        return {"state": "EVALUATED", "updates_completed": int(job.get("updates", 0)), "metric": 1.0}

    res = run_dual_gpu_campaign(
        {
            "jobs": [
                {"job_id": "j_ok", "updates": 10},
                {"job_id": "j_fail", "updates": 20},
            ]
        },
        run_job_fn=run_job_fn,
        durations_by_job={"j_ok": 600.0, "j_fail": 1200.0},
        partial_export_dir=partial_dir,
        mirror_working_dir=mirror_dir,
    )
    assert res["partial_state_path"] is not None
    assert (partial_dir / "PARTIAL_JOB_STATES.json").is_file()
    assert (mirror_dir / "PARTIAL_JOB_STATES.json").is_file()
    assert len(res["failures"]) == 1


def test_notebooks_metadata_stamp_logs_verify_remote_and_arg_order(tmp_path: Path) -> None:
    # Unpushed/fake SHA check (returns checked=True, pushed=False inside git repo)
    fake_sha = "0" * 40
    rem = verify_commit_pushed_to_remote(fake_sha, repo_root=REPO_ROOT)
    assert rem["checked"] is True
    assert rem["pushed"] is False
    assert rem["reason"] == "UNPUSHED_SOURCE_COMMIT"

    with pytest.raises(ValueError, match="UNPUSHED_SOURCE_COMMIT"):
        build_pinned_kaggle_notebook(
            title="Test",
            source_commit=fake_sha,
            repo_url="https://example.com/repo.git",
            launch_command="python -V",
            owner_authorized=True,
            verify_remote=True,
        )

    nb = build_pinned_kaggle_notebook(
        title="Pinned Test",
        source_commit="a" * 40,
        repo_url="https://example.com/repo.git",
        launch_command="python -V",
        owner_authorized=True,
        kaggle_accelerator="nvidiaTeslaT4",
        kaggle_internet=True,
        notebook_stamp="stamp-test-1",
    )
    assert nb["metadata"]["kaggle"]["accelerator"] == "nvidiaTeslaT4"
    assert nb["metadata"]["kaggle"]["isInternetEnabled"] is True
    assert nb["metadata"]["planthir_notebook_stamp"] == "stamp-test-1"
    src_joined = "".join(nb["cells"][1]["source"])
    assert "NOTEBOOK_STAMP" in src_joined
    assert "'*.log'" in src_joined
    assert "CALIBRATED_BUDGET_LOCK.json" in src_joined

    nb_path = tmp_path / "test.ipynb"
    nb_path.write_bytes(palantiri_ns.serialize_pinned_notebook(nb))
    check = verify_pinned_notebook_bytes(nb_path, nb)
    assert check["match"] is True


def test_gauntlet_bridge_probe_context_variants_merge_and_compiler_warnings(tmp_path: Path) -> None:
    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.grad_checkpointing = True
            self.lin = nn.Linear(4, 2)

    dm = DummyModel()
    with GauntletBridge.diagnostic_probe_context(dm):
        assert dm.grad_checkpointing is False
    assert dm.grad_checkpointing is True

    pf = GauntletBridge.preflight_all_variants(
        [
            {"arch": "nova1", "grad_checkpointing": False, "smoke_fn": lambda: {"passed": True}},
            {"arch": "nova1", "grad_checkpointing": False, "smoke_fn": lambda: {"passed": False}},  # deduped
            {"arch": "nova2", "grad_checkpointing": True, "smoke_fn": lambda: {"passed": True}},
        ],
        fail_fast=True,
    )
    assert pf["passed"] is True
    assert pf["unique_variant_count"] == 2

    with pytest.raises(RuntimeError, match="VARIANT_PREFLIGHT_FAILED"):
        GauntletBridge.preflight_all_variants(
            [{"arch": "bad", "grad_checkpointing": True, "smoke_fn": lambda: {"passed": False}}],
            fail_fast=True,
        )

    lb1 = tmp_path / "j1" / "GAUNTLET_LEADERBOARD.jsonl"
    lb2 = tmp_path / "j2" / "GAUNTLET_LEADERBOARD.jsonl"
    lb1.parent.mkdir(parents=True)
    lb2.parent.mkdir(parents=True)
    lb1.write_text('{"model":"a"}\n', encoding="utf-8")
    lb2.write_text('{"model":"b"}\n', encoding="utf-8")
    merged = GauntletBridge.merge_stage1_leaderboards([lb1, lb2], tmp_path / "merged.jsonl")
    assert merged["passed"] is True
    assert merged["merged_count"] == 2
    assert merged["source_file_count"] == 2

    spec = CampaignDesignSpec(
        campaign_id="horizon_warn_test",
        question="test question",
        rival="rival hypothesis",
        falsifier="falsifier condition",
        arms=({"arm_id": "base", "role": "baseline"},),
        seeds=(1,),
        blocks=({"block_id": "b1", "arms": ["base"], "updates": 100},),
        exposure={
            "param_count": 20_000_000,
            "tokens_per_update": 1024,
            "requested_gpu_minutes": 300.0,
            "projected_gpu_minutes": 60.0,
        },
    )
    compiled = compile_campaign_plan(spec)
    hw_codes = {w["code"] for w in compiled["horizon_warnings"]}
    assert hw_codes == {"LOW_TOKENS_PER_PARAM", "UNDERUTILIZED_GPU_BUDGET"}


def test_active_science_helpers(tmp_path: Path) -> None:
    ledger = ContinualEpisodeLedger("dia78_test")
    ledger.record_episode("e1", arm_id="a", chunk_sizes=(16, 16), recalled_memory=False, score=0.9)
    ledger.record_episode("e2", arm_id="b", chunk_sizes=(16, 16), recalled_memory=True, score=0.9)
    assert ledger.audit_schedule_parity()["passed"] is True

    mismatch = audit_active_chunk_schedule_parity({"a": (16, 16), "b": (32,)})
    assert mismatch["passed"] is False
    assert mismatch["defects"][0]["code"] == "CHUNK_SCHEDULE_MISMATCH"

    assert audit_disjoint_active_splits([1, 2], [3, 4], [5, 6])["passed"] is True
    bad_split = audit_disjoint_active_splits([1, 2], [2, 3], [3, 4])
    assert bad_split["passed"] is False

    dd_bad = audit_post_selection_double_dipping(
        ["w1", "w2"],
        ["w2", "w3"],
        total_candidates=64,
        selected_count=16,
        empirical_null_weight=0.25,
    )
    assert dd_bad["passed"] is False
    assert {d["code"] for d in dd_bad["defects"]} == {
        "POST_SELECTION_DOUBLE_DIPPING",
        "NULL_CALIBRATION_COLLAPSE",
    }
    assert dd_bad["warnings"]

    with LaptopGuard(
        cpu_threads=1,
        max_temp_c=82.0,
        gpu_query_fn=lambda: {"gpu_available": True, "gpus": [{"name": "RTX 4050", "temp_c": 60.0, "mem_used_mb": 512.0, "mem_total_mb": 6144.0}]},
    ) as lg:
        pass
    tel = lg.telemetry()
    assert tel["thermal_aborted"] is False
    assert tel["peak_vram_mb"] is not None

    with (
        pytest.raises(RuntimeError, match="LAPTOP_THERMAL_ABORT"),
        LaptopGuard(
            max_temp_c=80.0,
            gpu_query_fn=lambda: {
                "gpu_available": True,
                "gpus": [{"name": "RTX 4050", "temp_c": 85.0, "mem_used_mb": 512.0, "mem_total_mb": 6144.0}],
            },
        ),
    ):
        pass

    det = verify_deterministic_audit(lambda: {"a": 1, "b": 2})
    assert det["passed"] is True
    counter = {"n": 0}

    def nondet() -> dict[str, int]:
        counter["n"] += 1
        return {"n": counter["n"]}

    assert verify_deterministic_audit(nondet)["passed"] is False


def test_palantiri_experiment_session_end_to_end(tmp_path: Path) -> None:
    session = PalantiriExperimentSession(
        "session_test",
        tmp_path / "sess",
        source_commit="a" * 40,
        protocol_sha256="b" * 64,
    )
    pf = session.preflight(
        hardware=HardwareAttestation(device_name="T4", sm=75, fp16_tc=True, bf16=False, fp4=False),
        claimed_precisions=("fp16",),
        fail_fast=True,
    )
    assert pf["passed"] is True

    bl = session.lock_budget(
        measure_step_fn=lambda _mb: 0.2,
        n_jobs=2,
        n_workers=2,
        stage_weights={"main": 1.0},
    )
    assert bl["locked_reused"] is False

    m = nn.Linear(4, 2)
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    assert session.verify_resume_binding(m, opt)["passed"] is True

    session.record_arm(
        "base",
        stage1_report=_make_mock_stage1_report("base", cognitive_pass=3),
        token_ledger_kwargs={"param_count": 100_000, "real_nonpad_tokens": 200_000},
        trajectory=[{"step": 10, "wall_seconds": 5.0, "flops": 1e9, "cf_4v": 0.9}],
        shortcut_pair={"standard_acc": 0.85, "counterfactual_acc": 0.50},
    )
    session.record_arm(
        "cand",
        stage1_report=_make_mock_stage1_report("cand", cognitive_pass=6),
        token_ledger_kwargs={"param_count": 100_000, "real_nonpad_tokens": 200_000},
        trajectory=[{"step": 5, "wall_seconds": 2.5, "flops": 5e8, "cf_4v": 0.9}],
        shortcut_pair={"standard_acc": 0.88, "counterfactual_acc": 0.82},
    )

    manifest = session.finalize(
        obligations=[{"obligation_id": "ob1", "status": "completed", "is_optional": False}],
        synthesis_notes="End-to-end session smoke.",
    )
    assert manifest["portable_archive"]["passed"] is True
    assert manifest["bundle_completeness"]["passed"] is True
    assert manifest["scientifically_complete_eligible"] is True
    assert Path(manifest["summary_markdown_path"]).is_file()
    assert Path(manifest["joint_comparison_path"]).is_file()


def test_cli_fixes_new_commands_and_non_git_silence(tmp_path: Path) -> None:
    # 1. native-audit no-arg scans git repo (never vacuous {})
    na = _run_cli("native-audit")
    assert na.returncode == 0
    na_doc = json.loads(na.stdout)
    assert na_doc["passed"] is True
    assert na_doc["checks"]

    # 2. design --capabilities alias
    des = _run_cli("design", "--capabilities", "core", "measurement")
    assert des.returncode == 0
    des_doc = json.loads(des.stdout)
    assert "capabilities_resolution" in des_doc

    # 3. check-ivil-subject unambiguous self-check output
    cis = _run_cli("check-ivil-subject", "--self-check")
    assert cis.returncode == 0
    cis_doc = json.loads(cis.stdout)
    assert cis_doc["self_check_passed"] is True
    assert cis_doc["expected_broken_subject_caught"] is True

    # 4. production-shield
    ps = _run_cli("production-shield")
    assert ps.returncode == 0
    ps_doc = json.loads(ps.stdout)
    assert ps_doc["passed"] is True
    assert ps_doc["passed_shields"] == 5

    # 5. boot-all writes signed BOOT_RECEIPT.json
    boot_dir = tmp_path / "boot_out"
    ba = _run_cli("boot-all", "--out", str(boot_dir))
    assert ba.returncode == 0, ba.stdout + ba.stderr
    ba_doc = json.loads(ba.stdout)
    assert ba_doc["passed"] is True
    assert (boot_dir / "BOOT_RECEIPT.json").is_file()

    # 6. audit-tokens
    at = _run_cli(
        "audit-tokens",
        "--params",
        "1000000",
        "--real-tokens",
        "2000000",
        "--padding-tokens",
        "100000",
    )
    assert at.returncode == 0
    assert json.loads(at.stdout)["passed"] is True

    # 7. audit-zip-portability
    zp = _make_clean_zip(tmp_path / "p.zip", {"a/b.json": b"{}"})
    az = _run_cli("audit-zip-portability", "--archive", str(zp))
    assert az.returncode == 0
    assert json.loads(az.stdout)["passed"] is True

    # 8. verify-deterministic-audit
    det_script = tmp_path / "det_audit.py"
    det_script.write_text('print(\'{"ok":true}\')\n', encoding="utf-8")
    vd = _run_cli(
        "verify-deterministic-audit",
        "--cmd",
        sys.executable,
        str(det_script),
    )
    assert vd.returncode == 0
    assert json.loads(vd.stdout)["passed"] is True

    # 9. brief --focus gauntlet includes hook return-key cheat-sheet
    bg = _run_cli("brief", "--focus", "gauntlet")
    assert bg.returncode == 0
    assert "stopping_diag_fn" in bg.stdout or "ablate_fn" in bg.stdout

    # 10. Non-git dir stderr silence for doctor
    non_git = tmp_path / "not_a_repo"
    non_git.mkdir()
    doc_ng = _run_cli("doctor", cwd=non_git)
    assert "not a git repository" not in doc_ng.stderr.lower()
