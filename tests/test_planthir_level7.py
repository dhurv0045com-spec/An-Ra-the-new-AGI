"""Comprehensive verification suite for Planthir / Palantiri Level-7 zero-late-crash upgrades."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import SpecialToken, UTF8
from anra_v5.elendril.v8.contracts import build_v8_model_spec
from anra_v5.elendril.v8.data import build_d1_training_dataset
from anra_v5.elendril.v8.models import build_v8_model
from anra_v5.palantiri import (
    CampaignOrchestrator,
    CartridgeRunner,
    GenericExperimentTrainer,
    GenericModelSpec,
    GenericTrainRecipe,
    LegacyByteObservablePolicy,
    PLANTHIR_LEVEL,
    Palantiri,
    SessionJob,
    agent_info,
    build_cartridge_from_spec,
    build_paired_seed_observations,
    build_pinned_kaggle_notebook,
    build_x1_spec,
    decode_generated_bytes,
    dump_json_safe,
    export_session_archives,
    init_spec_template,
    level_info,
    planthir_doctor,
    run_fault_injection_suite,
    run_level7_runtime_shield_suite,
    sanitize_for_json,
    serialize_pinned_notebook,
    validate_byte_decoder_resilience,
    validate_end_to_end_lifecycle,
    validate_paired_arm_records_preflight,
    verify_pinned_notebook_bytes,
    verify_session_archive,
)
from anra_v5.elendril.v8x.evaluation import X1S20ObservablePolicy
from anra_v5.elendril.v8x.models import build_x1_s20_model
from anra_v5.planthir.adapters.v8_adapter import V8EnvironmentKernel, V8ObservablePolicy
from v5_model.core import initialize, packed_layout

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "anra_v5.palantiri", *args],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"args={args}\nrc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    return proc


def test_level7_lossy_byte_decoding_0xB5_and_b0_spec() -> None:
    bad_seq = [UTF8.bos_id, 4 + 0xB5, UTF8.eos_id]
    with pytest.raises(ValueError):
        UTF8.decode([4 + 0xB5])
    with pytest.raises(ValueError):
        UTF8.decode(bad_seq)

    lossy_text, valid_bad = UTF8.decode_lossy(bad_seq, strip_special=True)
    assert valid_bad is False
    assert "\ufffd" in lossy_text

    ok_seq = [UTF8.bos_id, *(4 + b for b in b"OK:42"), UTF8.eos_id]
    ok_text, valid_ok = UTF8.decode_lossy(ok_seq, strip_special=True)
    assert valid_ok is True
    assert ok_text == "OK:42"

    assert UTF8.is_ascii_stop_token(4 + ord("\n"), ("\n",)) is True
    assert UTF8.is_ascii_stop_token(4 + 0xB5, ("\n",)) is False

    dec_bad = decode_generated_bytes([UTF8.bos_id, 4 + ord("X"), 4 + 0xB5, UTF8.eos_id])
    assert dec_bad["valid_utf8"] is False
    assert dec_bad["terminated_by_eos"] is True

    dec_stop = decode_generated_bytes([UTF8.bos_id, 4 + ord("4"), 4 + ord("2"), 4 + ord("\n"), 4 + 0xB5, UTF8.eos_id])
    assert dec_stop["text"] == "42"
    assert dec_stop["valid_utf8"] is True
    assert dec_stop["terminated_by_eos"] is True

    base_spec = build_x1_spec("P", cpu_canary=True).base_spec
    core_model = initialize(base_spec, 7, torch_module=torch)
    legacy_pol = LegacyByteObservablePolicy(core_model, base_spec, device="cpu")
    op, arg = legacy_pol._decode_emitted_action([4 + 0xB5, 4 + ord("A")])
    assert (op, arg) == ("ABSTAIN", None)

    b0_spec = build_x1_spec("B0", cpu_canary=True)
    b0_model = build_x1_s20_model(b0_spec, 7, torch_module=torch)
    b0_pol = X1S20ObservablePolicy(b0_model, b0_spec, model_identity="b0-probe")
    assert b0_pol.v8_spec is not None and b0_pol.v8_spec.base_spec == b0_spec.base_spec


def test_level7_json_sanitizer_and_dump_safe() -> None:
    dirty = {
        "nan": float("nan"),
        "inf": float("inf"),
        "ninf": float("-inf"),
        "scalar_t": torch.tensor(1.25),
        "vec_t": torch.tensor([1.0, 2.0]),
        "big_t": torch.zeros(5000),
        "path": Path("a/b/c.bin"),
        "raw": b"\xb5hi",
        "tags": {"b", "a"},
    }
    with pytest.raises((TypeError, ValueError)):
        json.dumps(dirty, allow_nan=False)

    sanitized = sanitize_for_json(dirty)
    assert sanitized["nan"] is None
    assert sanitized["inf"] is None
    assert sanitized["ninf"] is None
    assert abs(float(sanitized["scalar_t"]) - 1.25) < 1e-6
    assert sanitized["vec_t"] == [1.0, 2.0]
    assert sanitized["big_t"]["__tensor__"] is True
    assert isinstance(sanitized["tags"], list)

    dumped = dump_json_safe(dirty)
    reparsed = json.loads(dumped)
    assert reparsed["big_t"]["numel"] == 5000


def test_level7_export_archives_order_before_summary_cap_and_compaction(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    core_f = src / "METRICS.json"
    core_f.write_text('{"acc": 1.0}\n', encoding="utf-8")
    evid_f = src / "JOB_RECEIPT.json"
    evid_f.write_text('{"job_id": "j1"}\n', encoding="utf-8")
    heavy_f = src / "HEAVY_TRACE.bin"
    heavy_f.write_bytes(random.Random(11).randbytes(48 * 1024))

    out_auto = tmp_path / "out_auto"
    receipt = export_session_archives(
        src,
        out_auto,
        prefix="AUTO",
        summary_files={"METRICS.json": core_f, "HEAVY_TRACE.bin": heavy_f},
        evidence_files={"METRICS.json": core_f, "JOB_RECEIPT.json": evid_f},
        analysis_files={"METRICS.json": core_f},
        full_files={"METRICS.json": core_f, "JOB_RECEIPT.json": evid_f, "HEAVY_TRACE.bin": heavy_f},
        status="COMPLETE",
        source_commit="3" * 40,
        summary_max_bytes=10 * 1024,
        strict_summary_cap=False,
    )
    assert receipt["summary_compacted"] is True
    assert "HEAVY_TRACE.bin" in receipt["summary_omitted_for_cap"]
    assert verify_session_archive(receipt["archives"]["full"], expected_source_commit="3" * 40)["verified"]
    assert verify_session_archive(receipt["archives"]["evidence"], expected_source_commit="3" * 40)["verified"]
    assert verify_session_archive(receipt["archives"]["analysis"], expected_source_commit="3" * 40)["verified"]
    assert verify_session_archive(
        receipt["archives"]["summary"],
        max_bytes=10 * 1024,
        expected_source_commit="3" * 40,
    )["verified"]

    out_strict = tmp_path / "out_strict"
    with pytest.raises(ValueError, match="exceeds cap"):
        export_session_archives(
            src,
            out_strict,
            prefix="STRICT",
            summary_files={"METRICS.json": core_f, "HEAVY_TRACE.bin": heavy_f},
            evidence_files={"METRICS.json": core_f, "JOB_RECEIPT.json": evid_f},
            analysis_files={"METRICS.json": core_f},
            full_files={"METRICS.json": core_f, "JOB_RECEIPT.json": evid_f, "HEAVY_TRACE.bin": heavy_f},
            status="COMPLETE",
            source_commit="3" * 40,
            summary_max_bytes=10 * 1024,
            strict_summary_cap=True,
        )
    # FULL, EVIDENCE, and ANALYSIS must already be committed on disk BEFORE SUMMARY fails.
    assert verify_session_archive(out_strict / "STRICT_FULL.zip", expected_source_commit="3" * 40)["verified"]
    assert verify_session_archive(out_strict / "STRICT_EVIDENCE.zip", expected_source_commit="3" * 40)["verified"]
    assert verify_session_archive(out_strict / "STRICT_ANALYSIS.zip", expected_source_commit="3" * 40)["verified"]


def test_level7_notebook_backend_modules_and_try_finally_mirror(tmp_path: Path) -> None:
    nb = build_pinned_kaggle_notebook(
        source_commit="4" * 40,
        title="Level 7 Crash Safe Notebook",
        launch_command="python -m custom_pkg.run --full",
        backend_modules=("custom_pkg.module",),
        mirror_outputs_to_working=True,
        preflight_canary_backend="custom_pkg",
        preflight_commands=("python -m anra_v5.palantiri shield",),
        preflight_cuda_canary=True,
    )
    nb_path = tmp_path / "L7_NB.ipynb"
    nb_path.write_bytes(serialize_pinned_notebook(nb))
    ver = verify_pinned_notebook_bytes(nb_path, nb)
    assert ver["match"] is True

    code_sources = ["".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code"]
    for src_text in code_sources:
        ast.parse(src_text)
    full_code = "\n".join(code_sources)
    assert "PLANTHIR_BACKEND_MODULES" in full_code
    assert "custom_pkg.module" in full_code

    launch_cell = code_sources[-1]
    assert "CRASH_RECEIPT.json" in launch_cell
    tree = ast.parse(launch_cell)
    try_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Try)]
    assert any(t.handlers and t.finalbody for t in try_nodes)


class _TinyAMPMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def test_level7_trainer_native_amp_and_shield_suite(tmp_path: Path) -> None:
    model = _TinyAMPMLP()
    spec = GenericModelSpec("tiny_amp", {"dim": 4}, sum(p.numel() for p in model.parameters()), "demo_amp")
    recipe = GenericTrainRecipe(seed=7, total_updates=2, batch_size=2, micro_batch_size=1, lr=1e-3, precision="amp")
    items = [(torch.ones(4), idx % 2) for idx in range(4)]

    def _loss(m: nn.Module, batch: list[tuple[torch.Tensor, int]], _rec: GenericTrainRecipe) -> torch.Tensor:
        xs = torch.stack([b[0] for b in batch])
        ys = torch.tensor([b[1] for b in batch], dtype=torch.int64)
        return F.cross_entropy(m(xs), ys)

    ckpt_dir = tmp_path / "ckpt"
    trainer = GenericExperimentTrainer(
        backend_id="demo_amp",
        model=model,
        model_spec=spec,
        recipe=recipe,
        loss_fn=_loss,
        items=items,
        data_provenance={"dataset_name": "tiny"},
        order_seed=7,
        source_commit="5" * 40,
        root=ckpt_dir,
        lineage="main",
        device="cpu",
        cpu_canary=True,
    )
    assert trainer.amp_enabled is True
    assert trainer.amp_dtype == torch.float16
    trainer.step()
    trainer.save()

    resumed = GenericExperimentTrainer(
        backend_id="demo_amp",
        model=_TinyAMPMLP(),
        model_spec=spec,
        recipe=recipe,
        loss_fn=_loss,
        items=items,
        data_provenance={"dataset_name": "tiny"},
        order_seed=7,
        source_commit="5" * 40,
        root=ckpt_dir,
        lineage="main",
        device="cpu",
        cpu_canary=True,
        resume=True,
    )
    assert resumed.state.global_update == 1

    shield = run_level7_runtime_shield_suite()
    assert shield["passed"] is True
    assert shield["passed_shields"] == shield["total_shields"] == 5


def test_level7_orchestrator_preflight_blocks_and_crash_partial_custody(tmp_path: Path) -> None:
    jobs = (
        SessionJob("j1", "P", 7, 17, 2, extra={"dataset_counts": {"train": 8}}),
        SessionJob("j2", "P", 19, 29, 2, extra={"depends_on": ["j1"], "dataset_counts": {"train": 8}}),
    )

    orch_bad_dec = CampaignOrchestrator(campaign_id="L7-BDEC", source_commit="6" * 40, work_dir=tmp_path / "bdec")
    with pytest.raises(RuntimeError, match="U0000_BYTE_DECODER_SHIELD_FAILED"):
        orch_bad_dec.run_registered_plan(
            jobs,
            devices=("cuda:0",),
            measured_seconds_per_update=1.0,
            byte_decode_fn=UTF8.decode,
            job_runner=lambda _j, _w, _d: 0,
        )
    smoke_rec = json.loads((tmp_path / "bdec" / "U0000_SMOKE_RECEIPT.json").read_text(encoding="utf-8"))
    assert smoke_rec["passed"] is False
    assert smoke_rec["byte_decoder_shield"]["passed"] is False

    orch_bad_s5 = CampaignOrchestrator(campaign_id="L7-S5P", source_commit="6" * 40, work_dir=tmp_path / "s5p")
    with pytest.raises(RuntimeError, match="STAGE5_PREFLIGHT_FAILED"):
        orch_bad_s5.run_registered_plan(
            jobs,
            devices=("cuda:0",),
            measured_seconds_per_update=1.0,
            stage5_preflight_fn=lambda _d: {"passed": False, "reason": "bad_codec"},
            job_runner=lambda _j, _w, _d: 0,
        )
    s5_rec = json.loads((tmp_path / "s5p" / "STAGE5_PREFLIGHT_RECEIPT.json").read_text(encoding="utf-8"))
    assert s5_rec["passed"] is False and s5_rec["reason"] == "bad_codec"

    crash_dir = tmp_path / "crash_camp"
    orch_crash = CampaignOrchestrator(campaign_id="L7-CRASH", source_commit="6" * 40, work_dir=crash_dir)

    def _crash_on_j2(job: SessionJob, _wroot: Path, _dev: str) -> dict[str, object]:
        if job.job_id == "j2":
            raise RuntimeError("SIMULATED_WAVE2_CRASH")
        return {"exit_code": 0, "completed_updates": job.updates, "val_tensor": torch.tensor(0.95)}

    with pytest.raises(RuntimeError, match="SIMULATED_WAVE2_CRASH"):
        orch_crash.run_registered_plan(
            jobs,
            devices=("cuda:0",),
            measured_seconds_per_update=1.0,
            job_runner=_crash_on_j2,
        )

    comp = json.loads((crash_dir / "COMPLETED_JOBS.json").read_text(encoding="utf-8"))
    pend = json.loads((crash_dir / "PENDING_QUEUE.json").read_text(encoding="utf-8"))
    recs = json.loads((crash_dir / "JOB_RECEIPTS.json").read_text(encoding="utf-8"))
    st = json.loads((crash_dir / "REGISTERED_PLAN_STATUS.json").read_text(encoding="utf-8"))
    assert comp["completed_jobs"] == ["j1"]
    assert pend["pending_job_ids"] == ["j2"]
    assert len(recs["receipts"]) == 1 and abs(recs["receipts"][0]["val_tensor"] - 0.95) < 1e-5
    assert st["status"] == "FAILED" and "SIMULATED_WAVE2_CRASH" in st["error"]

    # Resume executes only j2 cleanly and completes campaign
    resumed_ids: list[str] = []

    def _ok_resume(job: SessionJob, _wroot: Path, _dev: str) -> int:
        resumed_ids.append(job.job_id)
        return 0

    orch_resume = CampaignOrchestrator(campaign_id="L7-CRASH", source_commit="6" * 40, work_dir=crash_dir)
    fin = orch_resume.run_registered_plan(
        jobs,
        devices=("cuda:0",),
        resume_input=(crash_dir,),
        measured_seconds_per_update=1.0,
        job_runner=_ok_resume,
    )
    assert fin["status"] == "COMPLETE"
    assert resumed_ids == ["j2"]


def test_level7_facade_cartridge_doctor_and_shield_cli(tmp_path: Path) -> None:
    assert Palantiri.level == PLANTHIR_LEVEL == 10
    assert "lossy_byte_decoding_shield" in level_info()["capabilities"]
    text_bad, ok_bad = Palantiri.decode_lossy([UTF8.bos_id, 4 + 0xB5, UTF8.eos_id])
    assert "\ufffd" in text_bad and ok_bad is False
    assert Palantiri.decode_generated_bytes([UTF8.bos_id, 4 + 0xB5, UTF8.eos_id])["valid_utf8"] is False
    assert Palantiri.validate_byte_decoder()["passed"] is True
    assert Palantiri.runtime_shield()["passed"] is True
    assert Palantiri.sanitize_json({"x": float("nan")})["x"] is None
    assert json.loads(Palantiri.dump_json_safe({"x": torch.tensor(3)})) == {"x": 3}

    d1 = build_d1_training_dataset(seed=7, quota_per_family=16)
    kernel = V8EnvironmentKernel()
    v8_spec = build_v8_model_spec(
        "F",
        base_spec=build_x1_spec("P", cpu_canary=True, context_length=512, max_sequence_length=512).base_spec,
    )
    v8_mod = build_v8_model(v8_spec, 7, torch_module=torch)
    pol = V8ObservablePolicy(v8_mod, v8_spec, model_identity="l7-probe")
    life = validate_end_to_end_lifecycle(pol, kernel, d1.worlds[:2])
    assert life["passed"] is True and life["rollouts_checked"] == 2
    assert Palantiri.validate_lifecycle(pol, kernel, d1.worlds[:2])["passed"] is True

    spec_doc = init_spec_template(backend_id="v8", canary=True)
    cartridge, run_kwargs = build_cartridge_from_spec(spec_doc, canary_override=True)
    c_out = CartridgeRunner().run(cartridge, work_root=tmp_path / "cart_l7", **run_kwargs)
    assert c_out["gates"]["gate1_instrument_integrity"]["checks"]["byte_decoder_shield"]["passed"] is True

    doc = planthir_doctor()
    assert doc["platform_level"] == 10
    assert doc["green_signal"] is True
    assert doc["checks"]["paired_comparison_preflight"]["passed"] is True
    assert doc["checks"]["paired_comparison_preflight"]["multi_stage_collision_detected"] is True
    assert doc["checks"]["paired_comparison_preflight"]["multi_stage_scoped_disambiguated"] is True
    assert doc["checks"]["level7_runtime_shield"]["passed"] is True
    assert doc["checks"]["level7_runtime_shield"]["passed_shields"] == 5
    assert "shield" in agent_info()["cli"]

    cal = run_fault_injection_suite()
    assert cal["total_faults"] == 6 and cal["detected_faults"] == 6
    assert cal["level7_shield_passed"] is True

    shield_cli = json.loads(_run_cli(["shield"]).stdout)
    assert shield_cli["passed"] is True and shield_cli["passed_shields"] == 5
    lvl_cli = json.loads(_run_cli(["level"]).stdout)
    assert lvl_cli["level"] == 10 and lvl_cli["schema"] == "anra-planthir-level10-v1"


def test_level7_multi_stage_paired_arm_preflight_scoping_dedup_and_orchestrator(tmp_path: Path) -> None:
    assert "multi_stage_paired_arm_preflight" in level_info()["capabilities"]

    seeds = (7, 19, 41)
    # Build a full 57-job multi-stage ledger where S2 and S3 share P-R-Iter_D3-Hybrid_S20
    full_ledger_jobs: list[SessionJob] = []
    # S0 (6), S1 (18), S2 (15), S3 (6 -> includes shared P-R-Iter_D3-Hybrid_S20), S4 (12) = 57 jobs
    stage_specs = (
        ("S0", ("REDGE_BASE", "REDGE_CTRL"), 6),
        ("S1", ("D3_A", "D3_B", "D3_C", "D3_D", "D3_E", "D3_F"), 18),
        ("S2", ("P-R-Iter_D3-Hybrid_S20", "ARCH_B", "ARCH_C", "ARCH_D", "ARCH_E"), 15),
        ("S3", ("P-R-Iter_D3-Hybrid_S20", "INTEG_TRT"), 6),
        ("S4", ("S50_A", "S50_B", "S50_C", "S50_D"), 12),
    )
    job_counter = 0
    for stg, arms, expected_count in stage_specs:
        created = 0
        for arm in arms:
            for s in seeds:
                if created >= expected_count:
                    break
                job_counter += 1
                full_ledger_jobs.append(
                    SessionJob(
                        job_id=f"X3-{stg}-{job_counter:02d}-s{s}",
                        architecture=arm,
                        init_seed=s,
                        order_seed=s,
                        updates=4,
                        session=stg,
                        extra={
                            "stage": stg,
                            "arm_id": arm,
                            "dataset_counts": {"train": 16},
                        },
                    )
                )
                created += 1
        assert created == expected_count
    assert len(full_ledger_jobs) == 57

    arm_records_57: list[dict[str, object]] = []
    for idx, j in enumerate(full_ledger_jobs):
        arm_id = str(j.extra["arm_id"])
        bonus = 0.04 if arm_id in ("ARCH_B", "INTEG_TRT") else 0.0
        if j.session == "S3" and arm_id == "P-R-Iter_D3-Hybrid_S20":
            bonus = 0.01
        arm_records_57.append(
            {
                "job_id": j.job_id,
                "stage": j.session,
                "arm_id": arm_id,
                "init_seed": j.init_seed,
                "order_seed": j.order_seed,
                "value": 0.60 + 0.015 * (idx % 3) + bonus,
            }
        )

    # 1. Preflight flags cross-stage shared arm when require_unique_without_scope=True
    pf_strict = validate_paired_arm_records_preflight(
        arm_records_57,
        arm_key="arm_id",
        require_unique_without_scope=True,
    )
    assert pf_strict["passed"] is False
    assert pf_strict["status"] == "COLLIDING_ARM_SEED_KEYS"
    assert pf_strict["collision_count"] == 3
    assert pf_strict["requires_scope_key"] is True
    assert all(c["arm"] == "P-R-Iter_D3-Hybrid_S20" and c["disambiguated_by_scope"] for c in pf_strict["collisions"])

    with pytest.raises(ValueError, match="COLLIDING_ARM_SEED_KEYS"):
        validate_paired_arm_records_preflight(
            arm_records_57,
            arm_key="arm_id",
            require_unique_without_scope=True,
            fail_on_collision=True,
        )

    # 2. Preflight passes when stage/study disambiguates cross-stage sharing, via facade too
    pf_scoped = Palantiri.validate_paired_arm_records(
        arm_records_57,
        arm_key="arm_id",
        require_unique_without_scope=False,
    )
    assert pf_scoped["passed"] is True
    assert pf_scoped["status"] == "SCOPED_ARM_SEED_KEYS_UNIQUE"
    assert pf_scoped["scoped_collision_count"] == 0

    # 3. Within-stage duplicate fails even with require_unique_without_scope=False
    bad_dup_rows = list(arm_records_57) + [
        {
            "job_id": "X3-S2-DUP-s7",
            "stage": "S2",
            "arm_id": "P-R-Iter_D3-Hybrid_S20",
            "init_seed": 7,
            "order_seed": 7,
            "value": 0.62,
        }
    ]
    pf_within_dup = validate_paired_arm_records_preflight(
        bad_dup_rows,
        arm_key="arm_id",
        require_unique_without_scope=False,
    )
    assert pf_within_dup["passed"] is False
    assert pf_within_dup["status"] == "COLLIDING_SCOPED_ARM_SEED_KEYS"
    assert pf_within_dup["scoped_collision_count"] == 1
    with pytest.raises(ValueError, match="COLLIDING_SCOPED_ARM_SEED_KEYS"):
        validate_paired_arm_records_preflight(
            bad_dup_rows,
            arm_key="arm_id",
            require_unique_without_scope=False,
            fail_on_collision=True,
        )

    # 4. build_paired_seed_observations: default error, scope_key filtering, dedup="first"/"last"
    with pytest.raises(ValueError, match="duplicate record for arm 'P-R-Iter_D3-Hybrid_S20'"):
        build_paired_seed_observations(
            arm_records_57,
            contrast_id="S2_ARCH",
            control_arm="P-R-Iter_D3-Hybrid_S20",
            treatment_arm="ARCH_B",
            arm_key="arm_id",
        )

    with pytest.raises(ValueError, match="scope_value"):
        build_paired_seed_observations(
            arm_records_57,
            contrast_id="S2_ARCH",
            control_arm="P-R-Iter_D3-Hybrid_S20",
            treatment_arm="ARCH_B",
            arm_key="arm_id",
            scope_key="stage",
        )
    with pytest.raises(ValueError, match="deduplicate"):
        build_paired_seed_observations(
            arm_records_57,
            contrast_id="S2_ARCH",
            control_arm="P-R-Iter_D3-Hybrid_S20",
            treatment_arm="ARCH_B",
            arm_key="arm_id",
            deduplicate="invalid",
        )

    s2_scoped = build_paired_seed_observations(
        arm_records_57,
        contrast_id="S2_ARCH",
        control_arm="P-R-Iter_D3-Hybrid_S20",
        treatment_arm="ARCH_B",
        arm_key="arm_id",
        scope_key="stage",
        scope_value="S2",
    )
    assert s2_scoped["status"] == "COMPLETE_PAIRS"
    assert s2_scoped["complete_pair_count"] == 3
    assert s2_scoped["deduplicated_records"] == []
    assert s2_scoped["scope_key"] == "stage" and s2_scoped["scope_value"] == "S2"

    dedup_first = build_paired_seed_observations(
        arm_records_57,
        contrast_id="S3_INTEG_FIRST",
        control_arm="P-R-Iter_D3-Hybrid_S20",
        treatment_arm="INTEG_TRT",
        arm_key="arm_id",
        deduplicate="first",
    )
    dedup_last = build_paired_seed_observations(
        arm_records_57,
        contrast_id="S3_INTEG_LAST",
        control_arm="P-R-Iter_D3-Hybrid_S20",
        treatment_arm="INTEG_TRT",
        arm_key="arm_id",
        deduplicate="last",
    )
    assert dedup_first["status"] == "COMPLETE_PAIRS" and dedup_first["complete_pair_count"] == 3
    assert len(dedup_first["deduplicated_records"]) == 3
    assert all(d["action"] == "skipped_duplicate" and d["record"]["stage"] == "S3" for d in dedup_first["deduplicated_records"])
    assert dedup_last["status"] == "COMPLETE_PAIRS" and dedup_last["complete_pair_count"] == 3
    assert len(dedup_last["deduplicated_records"]) == 3
    assert all(d["action"] == "replaced_earlier" and d["record"]["stage"] == "S2" for d in dedup_last["deduplicated_records"])
    # Last keeps the S3 control value (+0.01 higher than S2 control), so control_value increases by 0.01
    assert abs((dedup_last["observations"][0]["control_value"] - dedup_first["observations"][0]["control_value"]) - 0.01) < 1e-9

    # 5. CampaignOrchestrator.prepare & run_registered_plan integration on full 57-job ledger
    strict_dir = tmp_path / "orch_strict"
    orch_strict = CampaignOrchestrator(campaign_id="X3-STRICT", source_commit="8" * 40, work_dir=strict_dir)
    with pytest.raises(ValueError, match="COLLIDING_ARM_SEED_KEYS"):
        orch_strict.run_registered_plan(
            full_ledger_jobs,
            devices=("cuda:0", "cuda:1"),
            measured_seconds_per_update=1.0,
            inventory_only=True,
            require_unique_arms_without_scope=True,
            fail_on_paired_arm_collision=True,
        )
    strict_manifest = json.loads((strict_dir / "PREPARED_MANIFEST.json").read_text(encoding="utf-8"))
    assert strict_manifest["paired_arm_preflight"]["passed"] is False
    assert strict_manifest["paired_arm_preflight"]["collision_count"] == 3

    # Scoped multi-stage 57-job ledger passes pre-training inventory & prepare checks cleanly
    scoped_dir = tmp_path / "orch_scoped"
    orch_scoped = CampaignOrchestrator(campaign_id="X3-SCOPED", source_commit="8" * 40, work_dir=scoped_dir)
    inv_ok = orch_scoped.run_registered_plan(
        full_ledger_jobs,
        devices=("cuda:0", "cuda:1"),
        measured_seconds_per_update=1.0,
        inventory_only=True,
        require_unique_arms_without_scope=False,
        fail_on_paired_arm_collision=True,
    )
    assert inv_ok["status"] == "INVENTORY_ONLY"
    assert inv_ok["paired_arm_preflight"]["status"] == "SCOPED_ARM_SEED_KEYS_UNIQUE"
    assert inv_ok["paired_arm_preflight"]["passed"] is True
    assert len(inv_ok["prepared"]["jobs"]) == 57

    # Same-stage duplicate fails fail-closed even when scoped check is enabled
    dup_stage_jobs = list(full_ledger_jobs) + [
        SessionJob(
            job_id="X3-S2-DUP-s7",
            architecture="P-R-Iter_D3-Hybrid_S20",
            init_seed=7,
            order_seed=7,
            updates=4,
            session="S2",
            extra={"stage": "S2", "arm_id": "P-R-Iter_D3-Hybrid_S20"},
        )
    ]
    dup_dir = tmp_path / "orch_dup"
    with pytest.raises(ValueError, match="COLLIDING_SCOPED_ARM_SEED_KEYS"):
        CampaignOrchestrator(campaign_id="X3-DUP", source_commit="8" * 40, work_dir=dup_dir).prepare(
            dup_stage_jobs,
            require_unique_without_scope=False,
            fail_on_arm_collision=True,
        )


def test_level7_checkpoint_long_path_and_replay_mismatch_diagnostics(tmp_path: Path) -> None:
    from anra_v5.palantiri import ReplayVerificationError, explain_error_code, independent_replay_bundle
    from anra_v5.planthir.checkpoint_intelligence import CheckpointCatalog
    from anra_v5.planthir.evidence import _collect_checkpoint_lineages, _verify_local_checkpoint_streaming
    from anra_v5.planthir.archives import win_long_path

    # 1. Deep nested Windows path (>275 chars to objects/<sha>/manifest.json) succeeds cleanly
    deep_root = (
        tmp_path
        / ("d_" + "a" * 34)
        / ("d_" + "b" * 34)
        / ("d_" + "c" * 34)
        / ("d_" + "d" * 34)
        / ("d_" + "e" * 34)
        / ("d_" + "f" * 34)
    )
    win_long_path(deep_root).mkdir(parents=True, exist_ok=True)
    model = _TinyAMPMLP()
    spec = GenericModelSpec("tiny_lp", {"dim": 4}, sum(p.numel() for p in model.parameters()), "demo_lp")
    recipe = GenericTrainRecipe(seed=7, total_updates=4, batch_size=2, micro_batch_size=1, lr=1e-3, precision="fp32")
    items = [(torch.ones(4), idx % 2) for idx in range(4)]

    def _loss(m: nn.Module, batch: list[tuple[torch.Tensor, int]], _rec: GenericTrainRecipe) -> torch.Tensor:
        xs = torch.stack([b[0] for b in batch])
        ys = torch.tensor([b[1] for b in batch], dtype=torch.int64)
        return F.cross_entropy(m(xs), ys)

    trainer = GenericExperimentTrainer(
        backend_id="demo_lp",
        model=model,
        model_spec=spec,
        recipe=recipe,
        loss_fn=_loss,
        items=items,
        data_provenance={"dataset_name": "tiny_lp"},
        order_seed=7,
        source_commit="9" * 40,
        root=deep_root,
        lineage="main",
        device="cpu",
        cpu_canary=True,
    )
    trainer.step()
    sha1 = trainer.save()
    trainer.step()
    sha2 = trainer.save()
    manifest_len = len(str(trainer.store.objects / sha2 / "manifest.json"))
    assert manifest_len > 275, f"expected deep manifest path > 275 chars, got {manifest_len}"

    latest_sha = trainer.store.latest_sha256()
    assert latest_sha == sha2
    restored_state, _ = trainer.store.restore(sha2)
    assert restored_state.global_update == 2
    assert _verify_local_checkpoint_streaming(trainer.store, sha2).global_update == 2
    trainer.store.prune(keep=set())
    assert sha1 in set() or trainer.store.latest_sha256() == sha2

    lineages = _collect_checkpoint_lineages(deep_root)
    assert "main" in lineages and lineages["main"]["latest_sha256"] == sha2
    catalog = CheckpointCatalog.discover_checkpoints([deep_root], include_all_generations=True)
    assert any(r.checkpoint_sha256 == sha2 for r in catalog.records)

    # 2. Structured ORIGINAL_PREDICTION_MISMATCH diagnostics in ReplayVerificationError & CLI stdout/stderr
    assert explain_error_code("ORIGINAL_PREDICTION_MISMATCH")["known"] is True
    cli_dir = tmp_path / "replay_diag"
    cli_spec = cli_dir / "spec.json"
    cli_run = cli_dir / "run"
    _run_cli(["init", "--backend", "v8", "--out", str(cli_spec)])
    _run_cli(["run", "--spec", str(cli_spec), "--work-root", str(cli_run), "--canary", "--device", "cpu"])
    bdir = cli_run / "result_bundle"

    cohort = json.loads((bdir / "REPLAY_COHORT.json").read_text(encoding="utf-8"))
    ev_worlds = cohort["worlds"]
    arch_refs = cohort["reference_predictions"]
    lin_0 = sorted(arch_refs)[0]

    tampered_refs = json.loads(json.dumps(arch_refs))
    tampered_refs[lin_0][0]["operation"] = "BOGUS_OP"
    with pytest.raises(ReplayVerificationError) as exc_info:
        independent_replay_bundle(bdir, worlds=ev_worlds, reference_predictions=tampered_refs)
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.mismatch_reasons == ["PREDICTION_MISMATCH"]
    assert exc_info.value.mismatch_counts_by_reason["PREDICTION_MISMATCH"] >= 1
    assert exc_info.value.triage_hints

    alt_idx = next(i for i in range(1, len(ev_worlds)) if ev_worlds[i] != ev_worlds[0])
    bad_worlds = json.loads(json.dumps(ev_worlds))
    bad_worlds[0] = {**ev_worlds[alt_idx], "world_id": ev_worlds[0]["world_id"]}
    bad_worlds_path = cli_dir / "bad_worlds.json"
    bad_worlds_path.write_text(json.dumps(bad_worlds), encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONHASHSEED"] = "0"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "anra_v5.palantiri",
            "replay-bundle",
            "--bundle-dir",
            str(bdir),
            "--worlds-json",
            str(bad_worlds_path),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 1
    cli_err = json.loads(proc.stdout)
    assert cli_err["verified"] is False
    assert cli_err["error"] == "ReplayVerificationError"
    assert "ORIGINAL_PREDICTION_MISMATCH" in cli_err["detail"]
    assert cli_err["mismatch_reasons"] == ["RENDERED_INPUT_HASH_MISMATCH"]
    assert cli_err["mismatch_counts_by_reason"]["RENDERED_INPUT_HASH_MISMATCH"] >= 1
    assert len(cli_err["mismatches"]) >= 1
    assert any("PYTHONHASHSEED" in h for h in cli_err["triage_hints"])
    assert cli_err["pythonhashseed"] == "0"
    assert "ORIGINAL_PREDICTION_MISMATCH" in proc.stderr
    assert "RENDERED_INPUT_HASH_MISMATCH" in proc.stderr
    assert "PYTHONHASHSEED" in proc.stderr


def test_level7_production_quota_split_disjointness_and_orchestrator_gate(tmp_path: Path) -> None:
    from anra_v5.palantiri import (
        explain_error_code,
        verify_full_mode_dispatch,
        verify_production_split_disjointness,
        verify_split_disjointness,
    )

    assert "production_quota_split_disjointness" in level_info()["capabilities"]
    assert explain_error_code("SPLIT_DISJOINTNESS_VIOLATION")["known"] is True
    assert explain_error_code("UNDERQUOTA_SPLIT_DISJOINTNESS_CHECK")["known"] is True

    # Canary quota per_family=2 looks disjoint, but production quota per_family=8 collides across train & dev!
    def _leaky_at_prod_builder(*, per_family: int = 2) -> dict[str, list[dict[str, Any]]]:
        train = [
            {
                "world_id": f"tr_{fam}_{i}",
                "family": fam,
                "public_prompt": f"Solve {fam} instance {i}",
            }
            for fam in ("X01", "X02")
            for i in range(int(per_family))
        ]
        dev = [
            {
                "world_id": f"dv_{fam}_{i}",
                "family": fam,
                # At per_family >= 8, dev item 0 borrows index 6 from train!
                "public_prompt": f"Solve {fam} instance {6 if (per_family >= 8 and i == 0) else 100 + i}",
            }
            for fam in ("X01", "X02")
            for i in range(int(per_family))
        ]
        return {"train": train, "dev": dev}

    def _clean_prod_builder(*, per_family: int = 2) -> dict[str, list[dict[str, Any]]]:
        return {
            "train": [
                {"world_id": f"tr_{fam}_{i}", "family": fam, "public_prompt": f"Solve {fam} train {i}"}
                for fam in ("X01", "X02")
                for i in range(int(per_family))
            ],
            "dev": [
                {"world_id": f"dv_{fam}_{i}", "family": fam, "public_prompt": f"Solve {fam} dev {i}"}
                for fam in ("X01", "X02")
                for i in range(int(per_family))
            ],
        }

    # 1. Under-quota check at per_family=2 passes unguarded, but fails closed when min_per_family=8 is required
    canary_res = verify_split_disjointness(_leaky_at_prod_builder(per_family=2))
    assert canary_res["passed"] is True
    with pytest.raises(ValueError, match="UNDERQUOTA_SPLIT_DISJOINTNESS_CHECK"):
        verify_split_disjointness(_leaky_at_prod_builder(per_family=2), min_per_family=8)

    under_nonfatal = verify_split_disjointness(
        _leaky_at_prod_builder(per_family=2),
        min_per_family=8,
        fail_closed=False,
    )
    assert under_nonfatal["passed"] is False
    assert under_nonfatal["status"] == "UNDERQUOTA_SPLIT_DISJOINTNESS_CHECK"
    assert under_nonfatal["quota_check"]["passed"] is False
    assert len(under_nonfatal["quota_check"]["underquota_families"]) == 4

    # 2. verify_production_split_disjointness catches the per_family=8 leak locally before cloud submission
    with pytest.raises(ValueError, match="SPLIT_DISJOINTNESS_VIOLATION"):
        verify_production_split_disjointness(_leaky_at_prod_builder, production_quota=8)

    with pytest.raises(ValueError, match="SPLIT_DISJOINTNESS_VIOLATION"):
        Palantiri.verify_production_splits(_leaky_at_prod_builder, production_quota=8)

    ok_prod = Palantiri.verify_production_splits(_clean_prod_builder, production_quota=8)
    assert ok_prod["passed"] is True
    assert ok_prod["production_quota"] == 8
    assert ok_prod["quota_check"]["passed"] is True
    assert ok_prod["quota_check"]["per_family_counts"]["train"] == {"X01": 8, "X02": 8}

    # 3. CampaignOrchestrator.run_registered_plan blocks Wave 0 when split_disjointness_fn fails at production quota
    jobs = (
        SessionJob("sp_j1", "P", 7, 7, 2, extra={"dataset_counts": {"train": 16}}),
        SessionJob("sp_j2", "R", 19, 19, 2, extra={"dataset_counts": {"train": 16}}),
    )
    bad_sd_dir = tmp_path / "bad_sd"
    orch_bad = CampaignOrchestrator(campaign_id="L7-SD-BAD", source_commit="9" * 40, work_dir=bad_sd_dir)
    with pytest.raises(RuntimeError, match="SPLIT_DISJOINTNESS_PREFLIGHT_FAILED"):
        orch_bad.run_registered_plan(
            jobs,
            devices=("cuda:0", "cuda:1"),
            measured_seconds_per_update=0.5,
            split_disjointness_fn=lambda _d: verify_production_split_disjointness(
                _leaky_at_prod_builder,
                production_quota=8,
            ),
            job_runner=lambda _j, _w, _d: {"exit_code": 0},
        )
    sd_rec = json.loads((bad_sd_dir / "SPLIT_DISJOINTNESS_RECEIPT.json").read_text(encoding="utf-8"))
    assert sd_rec["passed"] is False and "SPLIT_DISJOINTNESS_VIOLATION" in sd_rec["error"]

    ok_sd_dir = tmp_path / "ok_sd"
    orch_ok = CampaignOrchestrator(campaign_id="L7-SD-OK", source_commit="9" * 40, work_dir=ok_sd_dir)
    res_ok = orch_ok.run_registered_plan(
        jobs,
        devices=("cuda:0", "cuda:1"),
        measured_seconds_per_update=0.5,
        split_disjointness_fn=lambda _d: verify_production_split_disjointness(
            _clean_prod_builder,
            production_quota=8,
        ),
        job_runner=lambda _j, _w, _d: {"exit_code": 0},
    )
    assert res_ok["status"] == "COMPLETE"
    assert res_ok["split_disjointness_receipt"]["passed"] is True

    # 4. verify_full_mode_dispatch enforces production split disjointness when split_disjointness_fn is supplied
    def _mock_dispatch(work_dir: Path, *, session_minutes: float, resume_input: Any = None) -> dict[str, Any]:
        return CampaignOrchestrator(
            campaign_id="L7-DISP",
            source_commit="9" * 40,
            work_dir=work_dir,
            max_minutes=session_minutes,
            reserve_minutes=5.0,
            min_disk_bytes=1024,
        ).run_registered_plan(
            (
                SessionJob("sp_j1", "P", 7, 7, 2, extra={"dataset_counts": {"train": 16}}),
                SessionJob("sp_j2", "R", 19, 19, 2, extra={"dataset_counts": {"train": 16}}),
                SessionJob("sp_j3", "P", 41, 41, 2, extra={"dataset_counts": {"train": 16}}),
            ),
            devices=("cuda:0", "cuda:1"),
            resume_input=resume_input,
            measured_seconds_per_update=2.5,
            per_job_disk_bytes=1024,
            available_disk_bytes=10**8,
            job_runner=lambda _j, _w, _d: {"exit_code": 0},
        )

    bad_disp = verify_full_mode_dispatch(
        _mock_dispatch,
        expected_job_ids=("sp_j1", "sp_j2", "sp_j3"),
        expected_seeds=(7, 19, 41),
        split_disjointness_fn=lambda: verify_production_split_disjointness(_leaky_at_prod_builder, production_quota=8),
        raise_on_failure=False,
    )
    assert bad_disp["passed"] is False
    assert any(d.startswith("PRODUCTION_SPLIT_DISJOINTNESS_FAILED:") for d in bad_disp["defects"])

    ok_disp = verify_full_mode_dispatch(
        _mock_dispatch,
        expected_job_ids=("sp_j1", "sp_j2", "sp_j3"),
        expected_seeds=(7, 19, 41),
        split_disjointness_fn=lambda: verify_production_split_disjointness(_clean_prod_builder, production_quota=8),
        tight_session_minutes=5.1,
        full_session_minutes=60.0,
    )
    assert ok_disp["passed"] is True
    assert ok_disp["split_disjointness"]["passed"] is True


def test_level7_production_preflight_vram_scaling_and_orchestrator_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from anra_v5.palantiri import (
        audit_generator_scaling,
        estimate_production_preflight,
        explain_error_code,
        measure_tensor_container_bytes,
        verify_full_mode_dispatch,
    )
    from anra_v5.planthir.__main__ import main as cli_main

    assert "production_stress_preflight_estimator" in level_info()["capabilities"]
    assert "preflight" in agent_info()["cli"]

    # 1. O(N^2) vs O(N) generator scaling audit at target fixed_40000
    bad_synth = audit_generator_scaling(measured_timings={64: 0.004, 256: 0.064}, target_size=40000)
    assert bad_synth["passed"] is False
    assert bad_synth["scaling_exponent"] >= 1.9
    assert "GENERATOR_SUPERLINEAR_SCALING" in bad_synth["defect_codes"]
    assert "GENERATOR_WALL_BUDGET_EXCEEDED" in bad_synth["defect_codes"]

    quad_clock = [0.0]

    def _fake_clock_quad() -> float:
        return quad_clock[0]

    def _quad_gen(n: int) -> list[int]:
        quad_clock[0] += float(n * n) * 1e-6
        return list(range(min(n, 8)))

    bad_live = audit_generator_scaling(
        _quad_gen,
        sample_sizes=(64, 256),
        target_size=40000,
        clock_fn=_fake_clock_quad,
    )
    assert bad_live["passed"] is False
    assert "GENERATOR_SUPERLINEAR_SCALING" in bad_live["defect_codes"]

    lin_clock = [0.0]

    def _fake_clock_lin() -> float:
        return lin_clock[0]

    def _lin_gen(n: int) -> list[int]:
        lin_clock[0] += float(n) * 1e-4
        return list(range(min(n, 8)))

    ok_lin = audit_generator_scaling(
        _lin_gen,
        sample_sizes=(64, 256),
        target_size=40000,
        clock_fn=_fake_clock_lin,
    )
    assert ok_lin["passed"] is True
    assert 0.9 <= ok_lin["scaling_exponent"] <= 1.1

    # 2. Prepack mask VRAM bloat detection (storage-deduped container + 2.8 GB/worker)
    sample_mask = torch.ones((2800, 1024), dtype=torch.float32)  # ~10.94 MiB for 4 sampled updates -> ~2.8 GiB @ 1024
    payload = {"attn_prepack_mask": sample_mask, "shared_view": sample_mask[:16]}
    footprint = measure_tensor_container_bytes(payload)
    assert footprint["tensor_count"] == 2
    assert footprint["total_bytes"] == sample_mask.element_size() * sample_mask.nelement()
    assert footprint["logical_bytes"] > footprint["total_bytes"]
    assert footprint["largest_tensors"][0]["path"] == "$.attn_prepack_mask"

    bloat_rep = Palantiri.preflight(
        total_updates=1024,
        num_jobs=12,
        parallel_workers=2,
        model_params=20_000_000,
        precision="fp16",
        seconds_per_update=0.25,
        prepacked_payload=payload,
        prepack_sample_updates=4,
        generator_regimes={
            "fixed_40000": {"measured_timings": {64: 0.004, 256: 0.064}, "target_size": 40000},
        },
    )
    assert bloat_rep["passed"] is False
    assert bloat_rep["status"] == "PREFLIGHT_BUDGET_EXCEEDED"
    assert "PREPACK_VRAM_BLOAT" in bloat_rep["defect_codes"]
    assert "GENERATOR_SUPERLINEAR_SCALING" in bloat_rep["defect_codes"]

    direct_bloat = estimate_production_preflight(
        total_updates=1024,
        num_jobs=57,
        parallel_workers=2,
        model_params=20_000_000,
        seconds_per_update=1.5,
        prepack_bytes_per_worker=int(2.8 * 1024**3),
        per_job_disk_bytes=1024**3,
        max_disk_bytes=18 * 1024**3,
    )
    assert direct_bloat["passed"] is False
    assert "PREPACK_VRAM_BLOAT" in direct_bloat["defect_codes"]
    assert "WALL_CLOCK_BUDGET_EXCEEDED" in direct_bloat["defect_codes"]
    assert "DISK_BUDGET_EXCEEDED" in direct_bloat["defect_codes"]
    assert direct_bloat["wall_clock"]["estimated_sessions_required"] >= 2

    with pytest.raises(ValueError, match="PRODUCTION_PREFLIGHT_FAILED"):
        estimate_production_preflight(
            total_updates=1024,
            prepack_bytes_per_worker=int(2.8 * 1024**3),
            fail_closed=True,
        )

    # Compact / lazy mask + O(N) generator passes cleanly
    clean_rep = estimate_production_preflight(
        total_updates=1024,
        num_jobs=12,
        parallel_workers=2,
        model_params=20_000_000,
        batch_size=32,
        seq_len=256,
        precision="fp16",
        step_fn=lambda: torch.zeros(4).sum(),
        step_warmup=1,
        step_repeats=2,
        generator_regimes={
            "fixed_40000": {"measured_timings": {64: 0.0064, 256: 0.0256}, "target_size": 40000},
        },
    )
    assert clean_rep["passed"] is True
    assert clean_rep["wall_clock"]["seconds_per_update_source"] == "measured_step_fn"

    # 3. CampaignOrchestrator & verify_full_mode_dispatch production_preflight_fn gates
    jobs = [
        SessionJob("pf_j1", "A", 7, 107, 4, "S1", "cuda:0"),
        SessionJob("pf_j2", "A", 19, 119, 4, "S1", "cuda:1"),
    ]
    dispatched: list[str] = []

    def _ok_runner(job: SessionJob, work_root: Path, device: str) -> dict[str, Any]:
        dispatched.append(job.job_id)
        return {"exit_code": 0, "completed_updates": job.updates, "eval_rows": 16, "dataset_counts": {"eval": 16}}

    fail_orch = CampaignOrchestrator(
        campaign_id="PF-FAIL",
        source_commit="HEAD",
        work_dir=tmp_path / "orch_fail",
    )
    with pytest.raises(RuntimeError, match="PRODUCTION_PREFLIGHT_FAILED"):
        fail_orch.run_registered_plan(
            jobs,
            job_runner=_ok_runner,
            devices=("cuda:0", "cuda:1"),
            measured_seconds_per_update=0.25,
            production_preflight_fn=lambda _d: bloat_rep,
            live_wall_clock_preemption=False,
        )
    assert dispatched == []
    assert (tmp_path / "orch_fail" / "PRODUCTION_PREFLIGHT_RECEIPT.json").is_file()

    pass_orch = CampaignOrchestrator(
        campaign_id="PF-PASS",
        source_commit="HEAD",
        work_dir=tmp_path / "orch_pass",
    )
    res_pass = pass_orch.run_registered_plan(
        jobs,
        job_runner=_ok_runner,
        devices=("cuda:0", "cuda:1"),
        measured_seconds_per_update=0.25,
        production_preflight_fn=lambda _d: clean_rep,
        export_prefix="PF",
        write_full_zip=False,
        live_wall_clock_preemption=False,
    )
    assert res_pass["status"] == "COMPLETE"
    assert res_pass["production_preflight_receipt"]["passed"] is True
    assert set(dispatched) == {"pf_j1", "pf_j2"}

    def _mock_dispatch(wroot: Path, *, session_minutes: float, resume_input: Path | str | None) -> dict[str, Any]:
        o = CampaignOrchestrator(
            campaign_id="PF-DISP",
            source_commit="HEAD",
            work_dir=wroot,
            max_minutes=session_minutes,
            reserve_minutes=5.0,
        )
        return o.run_registered_plan(
            jobs,
            job_runner=lambda job, _wr, _dev: {
                "exit_code": 0,
                "completed_updates": job.updates,
                "eval_rows": 16,
                "dataset_counts": {"eval": 16},
            },
            devices=("cuda:0", "cuda:1"),
            resume_input=resume_input,
            measured_seconds_per_update=0.25,
            production_preflight_fn=lambda _d: clean_rep,
            live_wall_clock_preemption=False,
        )

    bad_disp = verify_full_mode_dispatch(
        _mock_dispatch,
        expected_job_ids=("pf_j1", "pf_j2"),
        expected_seeds=(7, 19),
        require_multi_session_resume=False,
        production_preflight_fn=lambda: bloat_rep,
        raise_on_failure=False,
    )
    assert bad_disp["passed"] is False
    assert any(d.startswith("PRODUCTION_PREFLIGHT_FAILED:") for d in bad_disp["defects"])

    ok_disp = verify_full_mode_dispatch(
        _mock_dispatch,
        expected_job_ids=("pf_j1", "pf_j2"),
        expected_seeds=(7, 19),
        require_multi_session_resume=False,
        production_preflight_fn=lambda: clean_rep,
    )
    assert ok_disp["passed"] is True
    assert ok_disp["production_preflight"]["passed"] is True

    # 4. CLI `preflight` (spec + direct bloat) and `explain-error`
    spec_doc = init_spec_template(backend_id="x1_rd2", canary=False)
    spec_path = tmp_path / "preflight_spec.json"
    spec_path.write_text(json.dumps(spec_doc), encoding="utf-8")
    out_receipt = tmp_path / "cli_preflight.json"

    capsys.readouterr()
    rc_ok = cli_main(
        [
            "preflight",
            "--spec",
            str(spec_path),
            "--total-updates",
            "1024",
            "--num-jobs",
            "12",
            "--parallel-workers",
            "2",
            "--model-params",
            "20000000",
            "--seconds-per-update",
            "0.25",
            "--output",
            str(out_receipt),
        ]
    )
    ok_cli_payload = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert ok_cli_payload["passed"] is True
    assert out_receipt.is_file()

    rc_bad = cli_main(
        [
            "preflight",
            "--total-updates",
            "1024",
            "--num-jobs",
            "12",
            "--parallel-workers",
            "2",
            "--prepack-mb",
            "2867",
        ]
    )
    bad_cli_payload = json.loads(capsys.readouterr().out)
    assert rc_bad == 1
    assert bad_cli_payload["passed"] is False
    assert "PREPACK_VRAM_BLOAT" in bad_cli_payload["defect_codes"]

    assert explain_error_code("PREPACK_VRAM_BLOAT")["known"] is True
    assert explain_error_code("GENERATOR_SUPERLINEAR_SCALING")["known"] is True


def test_level7_wave_device_sync_compacted_weights_restore_and_decode_bytes_safe(tmp_path: Path) -> None:
    from anra_v5.palantiri import (
        decode_bytes_safe,
        prune_completed_job_artifacts,
        verify_and_load_weights,
    )
    from v5_training.checkpoint import CheckpointStore

    assert "compacted_weights_only_verification" in level_info()["capabilities"]

    # 1. CampaignOrchestrator.run_waves + run_registered_plan sync `job.device` to assigned lane
    #    and pass worker Path as 2nd positional arg to `command_builder(job, wroot)`.
    builder_seen: dict[str, tuple[Path, str]] = {}
    wave_calls: dict[str, tuple[str, Path, str, str, str]] = {}

    def _wave_cmd(job: SessionJob, wroot: Path) -> tuple[str, ...]:
        assert isinstance(wroot, Path)
        builder_seen[job.job_id] = (wroot, job.device)
        return ("worker", job.job_id, "--work-root", str(wroot), "--device", job.device)

    def _wave_runner(wspec, env, cmd):
        wave_calls[wspec.worker_id] = (
            wspec.device,
            Path(wspec.work_root),
            str(env.get("PLANTHIR_ASSIGNED_DEVICE", "")),
            str(env.get("PLANTHIR_VISIBLE_CUDA_DEVICE", "")),
            cmd[-1],
        )
        return 0

    wave_jobs = [
        SessionJob("wj0", "P", 7, 17, 2, device="cuda:0"),
        SessionJob("wj1", "P", 19, 29, 2, device="cuda:0"),
    ]
    orch_w = CampaignOrchestrator(
        campaign_id="WAVE-DEV-SYNC",
        source_commit="7" * 40,
        work_dir=tmp_path / "waves_only",
        in_process_runner=_wave_runner,
    )
    res_w = orch_w.run_waves(wave_jobs, command_builder=_wave_cmd, devices=("cpu", "cuda:1"))
    assert res_w["status"] == "COMPLETE"
    assert builder_seen == {
        "wj0": (tmp_path / "waves_only" / "jobs" / "wj0", "cpu"),
        "wj1": (tmp_path / "waves_only" / "jobs" / "wj1", "cuda:1"),
    }
    assert wave_calls == {
        "wj0": ("cpu", tmp_path / "waves_only" / "jobs" / "wj0", "cpu", "", "cpu"),
        "wj1": ("cuda:1", tmp_path / "waves_only" / "jobs" / "wj1", "cuda:1", "cuda:0", "cuda:0"),
    }

    reg_builder_seen: dict[str, str] = {}
    reg_calls: dict[str, tuple[str, str]] = {}

    def _reg_cmd(job: SessionJob, wroot: Path) -> tuple[str, ...]:
        assert isinstance(wroot, Path)
        reg_builder_seen[job.job_id] = job.device
        return ("worker", job.job_id, "--device", job.device)

    def _reg_runner(wspec, env, cmd):
        reg_calls[wspec.worker_id] = (cmd[-1], str(env.get("PLANTHIR_ASSIGNED_DEVICE", "")))
        jr = Path(wspec.work_root) / "JOB_RECEIPT.json"
        jr.parent.mkdir(parents=True, exist_ok=True)
        jr.write_text(
            dump_json_safe(
                {
                    "job_id": wspec.worker_id,
                    "completed_updates": 2,
                    "eval_rows": 4,
                    "dataset_counts": {"eval": 4},
                }
            ),
            encoding="utf-8",
        )
        return 0

    orch_r = CampaignOrchestrator(
        campaign_id="REG-DEV-SYNC",
        source_commit="7" * 40,
        work_dir=tmp_path / "reg_waves",
        in_process_runner=_reg_runner,
    )
    res_r = orch_r.run_registered_plan(
        wave_jobs,
        command_builder=_reg_cmd,
        devices=("cpu", "cuda:1"),
        measured_seconds_per_update=0.1,
        live_wall_clock_preemption=False,
    )
    assert res_r["status"] == "COMPLETE"
    assert reg_builder_seen == {"wj0": "cpu", "wj1": "cuda:1"}
    assert reg_calls == {"wj0": ("cpu", "cpu"), "wj1": ("cuda:0", "cuda:1")}

    # 2. Compacted leaf checkpoint (`optimizer.bin` stripped + `COMPACTION_RECEIPT.json`)
    #    refuses full training restore but passes strict SHA-256 verification via
    #    `restore(..., allow_compacted_weights_only=True)`, `restore_weights_only()`,
    #    and `verify_and_load_weights(...)`.
    model = nn.Linear(4, 2)
    spec = GenericModelSpec("tiny_lin", {"in_dim": 4, "out_dim": 2}, sum(p.numel() for p in model.parameters()), "tiny_lin")
    recipe = GenericTrainRecipe(seed=7, total_updates=1, batch_size=4, micro_batch_size=4, lr=1e-2, precision="fp32")
    items = [(torch.ones(4) * (1.0 if i % 2 == 0 else -1.0), i % 2) for i in range(4)]

    def _lin_loss(m: nn.Module, batch: list[tuple[torch.Tensor, int]], _rec: GenericTrainRecipe) -> torch.Tensor:
        xs = torch.stack([b[0] for b in batch])
        ys = torch.tensor([b[1] for b in batch], dtype=torch.int64)
        return F.cross_entropy(m(xs), ys)

    job_dir = tmp_path / "leaf_job"
    ckpt_store_root = job_dir / "ckpt"
    trainer = GenericExperimentTrainer(
        backend_id="tiny_lin",
        model=model,
        model_spec=spec,
        recipe=recipe,
        loss_fn=_lin_loss,
        items=items,
        data_provenance={"dataset_name": "tiny"},
        order_seed=7,
        source_commit="8" * 40,
        root=ckpt_store_root,
        lineage="main",
        device="cpu",
        cpu_canary=True,
    )
    trainer.step()
    sha = trainer.save()
    expected_weight = model.weight.detach().clone()

    pr1 = prune_completed_job_artifacts(
        job_dir,
        strip_final_optimizer=True,
        preserve_final_optimizer=False,
        completed_updates=1,
        full_job_updates=1,
    )
    assert pr1["optimizer_stripped"] is True
    assert pr1["already_compacted"] is False
    assert "optimizer_sha256" in pr1["compaction_receipts"][0]

    # Idempotent 2nd prune on already-compacted directory
    pr2 = prune_completed_job_artifacts(
        job_dir,
        strip_final_optimizer=True,
        preserve_final_optimizer=False,
        completed_updates=1,
        full_job_updates=1,
    )
    assert pr2["optimizer_stripped"] is False
    assert pr2["already_compacted"] is True

    store = CheckpointStore(ckpt_store_root, lineage_id="main")
    with pytest.raises(ValueError, match="compacted weights-only"):
        store.restore(sha)

    st_w, payloads_w = store.restore_weights_only(sha)
    assert st_w.global_update == 1
    assert "optimizer.bin" not in payloads_w
    assert "model.bin" in payloads_w

    obj_dir = ckpt_store_root / "main" / "objects" / sha
    for probe_path in (ckpt_store_root, ckpt_store_root / "main", obj_dir):
        loaded = Palantiri.verify_and_load_weights(probe_path)
        assert loaded["verified"] is True
        assert loaded["compacted_weights_only"] is True
        assert loaded["checkpoint_sha256"] == sha
        assert loaded["lineage_id"] == "main"
        assert torch.allclose(loaded["state_dict"]["weight"], expected_weight)
    raw_meta = verify_and_load_weights(obj_dir, deserialize=False)
    assert raw_meta["state_dict"] is None and isinstance(raw_meta["model_bytes"], bytes)

    # Corrupting 1 byte of model.bin must still fail SHA-256 verification cleanly
    mod_file = obj_dir / "model.bin"
    orig_bytes = mod_file.read_bytes()
    mod_file.write_bytes(bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:])
    with pytest.raises(ValueError, match="checkpoint component is corrupt: model.bin"):
        verify_and_load_weights(obj_dir)

    # 3. `UTF8.decode_lossy` returns `(str, bool)` vs `decode_bytes_safe` returning `str`
    seq = [UTF8.bos_id, *(4 + b for b in b"ANS:42"), 4 + 0xB5, UTF8.eos_id]
    text_tuple, clean_flag = UTF8.decode_lossy(seq)
    assert isinstance(text_tuple, str) and clean_flag is False
    assert UTF8.decode_bytes_safe(seq) == text_tuple
    assert decode_bytes_safe(seq) == text_tuple
    assert Palantiri.decode_bytes_safe([4 + b for b in b"OK"]) == "OK"


def test_level7_multiturn_bellman_full_rng_hooks_and_custom_rescore(tmp_path: Path) -> None:
    import numpy as np

    from anra_v5.palantiri import (
        MultiTurnBellmanKernelEvaluator,
        UniversalAction,
        UniversalObservation,
        safe_extract_planthir_archive,
        solve_bellman_dp,
    )

    assert {
        "multiturn_bellman_evaluator",
        "full_rng_amp_sampler_cursor_hooks",
        "custom_analysis_rescore_hook",
    }.issubset(set(level_info()["capabilities"]))

    # 1. Exact finite-horizon Bellman DP (deterministic QUERY + stochastic blind guess)
    states = ("init", "queried", "done_ok", "done_bad")

    def _actions(s: str) -> list[str]:
        if s == "init":
            return ["QUERY", "GUESS"]
        if s == "queried":
            return ["ANSWER_GOLD"]
        return []

    def _trans(s: str, a: str):
        if s == "init" and a == "QUERY":
            return "queried"
        if s == "init" and a == "GUESS":
            return [("done_ok", 0.5), ("done_bad", 0.5)]
        if s == "queried" and a == "ANSWER_GOLD":
            return "done_ok"
        return s

    def _rew(_s: str, a: str, ns: str) -> float:
        if a == "QUERY":
            return -0.1
        return 1.0 if ns == "done_ok" else -1.0

    dp = Palantiri.solve_bellman_dp(
        states,
        _actions,
        _trans,
        _rew,
        terminal_fn=lambda s: s in ("done_ok", "done_bad"),
        horizon=2,
        gamma=1.0,
        initial_state="init",
    )
    assert dp["optimal_first_action"] == "QUERY"
    assert abs(float(dp["optimal_value"]) - 0.9) < 1e-8

    # Multi-turn EnvironmentKernel + 2-world x 2-render joint endpoint evaluation
    class _MultiTurnKernel:
        def __init__(self, *, inject_leak: bool = False) -> None:
            self.inject_leak = inject_leak

        def initial_state(self, world):
            return {"step": 0, "queried": False, "terminal": False, "world": world}

        def observe(self, state):
            w = state["world"]
            meta = {"render_mode": w["render_mode"]}
            if self.inject_leak:
                meta["gold"] = w["gold"]
            return UniversalObservation(
                obs_id=f"{w['world_id']}:s{state['step']}",
                rendered_text=f"world={w['base_world_id']} queried={state['queried']}",
                available_tools={"query": not state["queried"]},
                consumed_tools=frozenset({"query"} if state["queried"] else ()),
                decision_index=int(state["step"]),
                budget_remaining=max(0, 2 - int(state["step"])),
                metadata=meta,
            )

        def step(self, state, op, arg):
            if op == "QUERY":
                return {**state, "step": state["step"] + 1, "queried": True, "terminal": False}
            return {**state, "step": state["step"] + 1, "terminal": True}

        def verify(self, world, actions):
            ok = len(actions) == 2 and actions[0][0] == "QUERY" and actions[1] == ("ANSWER", world["gold"])
            rew = (1.0 - 0.1 * sum(1 for op, _ in actions if op == "QUERY")) if ok else 0.0
            return {"correct": ok, "reward": rew, "optimal_value": 0.9}

    eval_worlds = [
        {"world_id": "w0_rA", "base_world_id": "w0", "joint_group_id": "w0", "render_mode": "rA", "gold": "X"},
        {"world_id": "w0_rB", "base_world_id": "w0", "joint_group_id": "w0", "render_mode": "rB", "gold": "X"},
        {"world_id": "w1_rA", "base_world_id": "w1", "joint_group_id": "w1", "render_mode": "rA", "gold": "Y"},
        {"world_id": "w1_rB", "base_world_id": "w1", "joint_group_id": "w1", "render_mode": "rB", "gold": "Y"},
    ]

    class _Policy:
        def __init__(self, *, fail_render_w0_b: bool = False) -> None:
            self.fail_render_w0_b = fail_render_w0_b
            self.reset_calls = 0

        def reset_episode(self) -> None:
            self.reset_calls += 1

        def propose_with_telemetry(self, obs: UniversalObservation) -> UniversalAction:
            if obs.decision_index == 0:
                return UniversalAction("QUERY", None, 0.0, {"QUERY": 1.0}, "raw", "QUERY", None)
            wid = obs.obs_id.split(":", 1)[0]
            gold = "X" if wid.startswith("w0") else "Y"
            if self.fail_render_w0_b and wid == "w0_rB":
                gold = "WRONG"
            return UniversalAction("ANSWER", gold, 0.0, {"ANSWER": 1.0}, "raw", "ANSWER", gold)

    evaluator = Palantiri.multiturn_evaluator(_MultiTurnKernel(), max_turns=4)
    opt_pol = _Policy()
    res_opt = evaluator.evaluate(opt_pol, eval_worlds, expected_group_size=2)
    assert opt_pol.reset_calls == 4
    assert res_opt["episode_accuracy"] == 1.0
    assert res_opt["joint_endpoint_rate"] == 1.0
    assert res_opt["mean_bellman_regret"] == 0.0
    assert res_opt["zero_regret_rate"] == 1.0
    assert res_opt["mean_turns"] == 2.0
    assert res_opt["distinct_worlds"] == ["w0", "w1"]
    assert res_opt["distinct_renders"] == ["rA", "rB"]

    res_partial = evaluator.evaluate(_Policy(fail_render_w0_b=True), eval_worlds, expected_group_size=2)
    assert res_partial["episode_accuracy"] == 0.75
    assert res_partial["joint_endpoint_rate"] == 0.5
    assert res_partial["mean_bellman_regret"] > 0.0

    res_inc = evaluator.evaluate(opt_pol, eval_worlds, expected_group_size=3)
    assert res_inc["incomplete_groups"] == ["w0", "w1"]
    assert res_inc["joint_endpoint_rate"] == 0.0

    with pytest.raises(ValueError, match="forbidden_metadata_key"):
        MultiTurnBellmanKernelEvaluator(_MultiTurnKernel()).evaluate_episode(opt_pol, eval_worlds[0]) if False else (
            MultiTurnBellmanKernelEvaluator(_MultiTurnKernel(inject_leak=True)).evaluate_episode(opt_pol, eval_worlds[0])
        )

    # 2. Full Python/NumPy/Torch RNG + GradScaler + sampler_cursor + extra RNG persistence on resume
    def _build_trainer_components(seed_val: int):
        torch.manual_seed(seed_val)
        m = nn.Linear(4, 2)
        spec = GenericModelSpec("tiny_rng", {"in": 4}, sum(p.numel() for p in m.parameters()), "tiny_rng")
        rec = GenericTrainRecipe(seed=seed_val, total_updates=2, batch_size=4, micro_batch_size=4, lr=1e-2, precision="fp32")
        items = [(torch.ones(4) * (1.0 if i % 2 == 0 else -1.0), i % 2) for i in range(4)]

        def _loss(mod: nn.Module, batch: list[tuple[torch.Tensor, int]], _r: GenericTrainRecipe) -> torch.Tensor:
            xs = torch.stack([b[0] for b in batch])
            ys = torch.tensor([b[1] for b in batch], dtype=torch.int64)
            return F.cross_entropy(mod(xs), ys)

        return m, spec, rec, items, _loss

    # Uninterrupted reference run (commit at u=1, continue to u=2)
    m_a, spec_a, rec_a, items_a, loss_a = _build_trainer_components(13)
    state_a = {"cursor": 100, "scale": 1024.0, "cuda_mock": 5}
    random.seed(9001)
    np.random.seed(9002)
    torch.manual_seed(9003)
    tr_a = GenericExperimentTrainer(
        backend_id="tiny_rng",
        model=m_a,
        model_spec=spec_a,
        recipe=rec_a,
        loss_fn=loss_a,
        items=items_a,
        data_provenance={"dataset_name": "tiny"},
        order_seed=7,
        source_commit="9" * 40,
        root=tmp_path / "ckpt_a",
        lineage="c",
        device="cpu",
        cpu_canary=True,
        capture_full_rng_state=True,
        scaler_state_fn=lambda _tr: {"scale": state_a["scale"]},
        sampler_cursor_fn=lambda _tr: {"pos": state_a["cursor"]},
        extra_rng_state_fn=lambda _tr: {"cuda_mock": state_a["cuda_mock"]},
    )
    tr_a.step()
    _ = random.random()
    _ = np.random.rand()
    _ = torch.rand(1)
    state_a["cursor"] += 7
    state_a["scale"] = 2048.0
    state_a["cuda_mock"] = 42
    sha_mid = tr_a.save()

    tr_a.step()
    ref_py = random.random()
    ref_np = float(np.random.rand())
    ref_torch = torch.rand(2)
    ref_weight = m_a.weight.detach().clone()

    # Scramble global RNGs completely before resuming from `tr_a`'s checkpoint store
    random.seed(1111)
    np.random.seed(2222)
    torch.manual_seed(3333)
    m_b, spec_b, rec_b, items_b, loss_b = _build_trainer_components(13)
    restored_box: dict[str, Any] = {}
    tr_b = GenericExperimentTrainer(
        backend_id="tiny_rng",
        model=m_b,
        model_spec=spec_b,
        recipe=rec_b,
        loss_fn=loss_b,
        items=items_b,
        data_provenance={"dataset_name": "tiny"},
        order_seed=7,
        source_commit="9" * 40,
        root=tmp_path / "ckpt_a",
        lineage="c",
        device="cpu",
        cpu_canary=True,
        resume=True,
        capture_full_rng_state=True,
        restore_scaler_state_fn=lambda _tr, sc: restored_box.__setitem__("scaler", dict(sc)),
        restore_sampler_cursor_fn=lambda _tr, cur: restored_box.__setitem__("cursor", dict(cur)),
        restore_extra_rng_state_fn=lambda _tr, ex: restored_box.__setitem__("extra", dict(ex)),
    )
    assert tr_b.parent == sha_mid
    assert restored_box["scaler"] == {"scale": 2048.0}
    assert restored_box["cursor"] == {"pos": 107}
    assert restored_box["extra"] == {"cuda_mock": 42}

    tr_b.step()
    assert random.random() == ref_py
    assert float(np.random.rand()) == ref_np
    assert torch.equal(torch.rand(2), ref_torch)
    assert torch.allclose(m_b.weight.detach(), ref_weight, atol=0.0, rtol=0.0)

    # 3. Custom rescore_fn hook on CampaignOrchestrator.run_registered_plan without METRICS.json
    rs_jobs = [
        SessionJob("rs_j1", "P", 7, 17, 2),
        SessionJob("rs_j2", "P", 19, 29, 2),
    ]
    orch_rs = CampaignOrchestrator(
        campaign_id="X5-RESCORE",
        source_commit="a" * 40,
        work_dir=tmp_path / "rescore_run",
    )

    def _custom_rescore(analysis_zip: Path, rescored_dir: Path) -> dict[str, Any]:
        rescored_dir.mkdir(parents=True, exist_ok=True)
        safe_extract_planthir_archive(analysis_zip, rescored_dir / "extracted")
        jr_doc = json.loads((rescored_dir / "extracted" / "JOB_RECEIPTS.json").read_text(encoding="utf-8"))
        out = {
            "schema": "x5-custom-rescore-v1",
            "verified": True,
            "jobs_rescored": len(jr_doc["receipts"]),
            "archive_name": analysis_zip.name,
        }
        (rescored_dir / "RESCORED_CUSTOM.json").write_text(dump_json_safe(out), encoding="utf-8")
        return out

    res_rs = orch_rs.run_registered_plan(
        rs_jobs,
        job_runner=lambda job, _wr, _dev: {
            "exit_code": 0,
            "completed_updates": job.updates,
            "eval_rows": 8,
            "dataset_counts": {"eval": 8},
        },
        devices=("cuda:0", "cuda:1"),
        measured_seconds_per_update=0.1,
        export_prefix="X5",
        write_full_zip=False,
        rescore_fn=_custom_rescore,
        live_wall_clock_preemption=False,
    )
    assert res_rs["rescore_receipt"]["verified"] is True
    assert res_rs["rescore_receipt"]["jobs_rescored"] == 2
    assert (tmp_path / "rescore_run" / "RESCORE_RECEIPT.json").is_file()

    orch_rs_bad = CampaignOrchestrator(
        campaign_id="X5-RESCORE-BAD",
        source_commit="a" * 40,
        work_dir=tmp_path / "rescore_bad",
    )
    with pytest.raises(RuntimeError, match="RESCORE_ARCHIVE_FAILED"):
        orch_rs_bad.run_registered_plan(
            rs_jobs,
            job_runner=lambda job, _wr, _dev: {
                "exit_code": 0,
                "completed_updates": job.updates,
                "eval_rows": 8,
                "dataset_counts": {"eval": 8},
            },
            devices=("cuda:0", "cuda:1"),
            measured_seconds_per_update=0.1,
            export_prefix="X5BAD",
            write_full_zip=False,
            rescore_fn=lambda _az, _rd: {"verified": False, "reason": "bad_receipt"},
            live_wall_clock_preemption=False,
        )


def test_level7_write_json_safe_custom_optimizer_hooks_and_job_resolver(tmp_path: Path) -> None:
    from anra_v5.palantiri import write_json_safe

    assert {
        "write_json_safe_helper",
        "custom_optimizer_and_post_opt_hooks",
        "dynamic_job_resolver_routing",
    }.issubset(set(level_info()["capabilities"]))

    # 1. write_json_safe atomically sanitizes & writes JSON to nested path (and returns Path)
    out_json = tmp_path / "nested" / "sub" / "metrics.json"
    written_p = write_json_safe(
        out_json,
        {"scalar": torch.tensor(2.5), "bad": float("nan"), "path": Path("x/y.bin"), "tags": {"a"}},
    )
    assert written_p == out_json and out_json.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["scalar"] == 2.5 and parsed["bad"] is None and parsed["tags"] == ["a"]

    out_json2 = tmp_path / "nested" / "facade.json"
    assert Palantiri.write_json_safe(out_json2, {"ok": True}) == out_json2
    assert json.loads(out_json2.read_text(encoding="utf-8")) == {"ok": True}

    # 2. Custom optimizer_factory (omitting weight_decay) + pre_optimizer_step_hook + post_optimizer_step_hook
    class _CustomNoDecayOpt(torch.optim.Optimizer):
        def __init__(self, params, lr: float = 1e-2) -> None:
            super().__init__(params, {"lr": lr})

        @torch.no_grad()
        def step(self, closure=None):
            for group in self.param_groups:
                lr_v = float(group["lr"])
                for p in group["params"]:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-lr_v)
            return None

    m = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        m.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
    spec = GenericModelSpec("tiny_muon_mock", {"in": 4}, sum(p.numel() for p in m.parameters()), "tiny_muon_mock")
    rec = GenericTrainRecipe(seed=7, total_updates=2, batch_size=4, micro_batch_size=4, lr=0.1, precision="fp32")
    items = [(torch.tensor([1.0, 2.0, 3.0, 4.0]), i % 2) for i in range(4)]

    def _lin_loss(mod: nn.Module, batch: list[tuple[torch.Tensor, int]], _r: GenericTrainRecipe) -> torch.Tensor:
        xs = torch.stack([b[0] for b in batch])
        ys = torch.tensor([b[1] for b in batch], dtype=torch.int64)
        return F.cross_entropy(mod(xs), ys)

    events: list[str] = []

    def _pre_opt(tr_obj: GenericExperimentTrainer, meta: dict[str, Any]) -> None:
        events.append(f"pre_opt:{meta['update']}")
        for p in tr_obj.model.parameters():
            if p.grad is not None:
                with torch.no_grad():
                    p.grad[:, -1] = 0.0  # pre-step subspace gradient projection

    def _post_opt(tr_obj: GenericExperimentTrainer, meta: dict[str, Any]) -> None:
        events.append(f"post_opt:{meta['update']}")
        with torch.no_grad():
            tr_obj.model.weight[:, -1] = 0.0  # CE-30 post-step invariance projection

    def _post_step(_tr_obj: GenericExperimentTrainer, meta: dict[str, Any]) -> None:
        events.append(f"post_step:{meta['update']}")

    ckpt_root = tmp_path / "custom_opt_ckpt"
    trainer = GenericExperimentTrainer(
        backend_id="tiny_muon_mock",
        model=m,
        model_spec=spec,
        recipe=rec,
        loss_fn=_lin_loss,
        items=items,
        data_provenance={"dataset_name": "tiny"},
        order_seed=7,
        source_commit="c" * 40,
        root=ckpt_root,
        lineage="c",
        device="cpu",
        cpu_canary=True,
        optimizer_factory=lambda mod, r: _CustomNoDecayOpt(mod.parameters(), lr=float(r.lr)),
        pre_optimizer_step_hook=_pre_opt,
        post_optimizer_step_hook=_post_opt,
        post_step_hook=_post_step,
    )
    assert isinstance(trainer.optimizer, _CustomNoDecayOpt)
    loop_res = trainer.train_loop(total_updates=1, save_final=True)
    assert loop_res["updates_completed"] == 1
    assert events == ["pre_opt:1", "post_opt:1", "post_step:1"]
    assert torch.all(trainer.model.weight[:, -1] == 0.0)

    # Resume with custom optimizer_factory and finish update 2
    m2 = nn.Linear(4, 2, bias=False)
    trainer2 = GenericExperimentTrainer(
        backend_id="tiny_muon_mock",
        model=m2,
        model_spec=spec,
        recipe=rec,
        loss_fn=_lin_loss,
        items=items,
        data_provenance={"dataset_name": "tiny"},
        order_seed=7,
        source_commit="c" * 40,
        root=ckpt_root,
        lineage="c",
        device="cpu",
        cpu_canary=True,
        resume=True,
        optimizer_factory=lambda mod, r: _CustomNoDecayOpt(mod.parameters(), lr=float(r.lr)),
        pre_optimizer_step_hook=_pre_opt,
        post_optimizer_step_hook=_post_opt,
        post_step_hook=_post_step,
    )
    trainer2.train_loop(total_updates=2, save_final=True)
    assert events == ["pre_opt:1", "post_opt:1", "post_step:1", "pre_opt:2", "post_opt:2", "post_step:2"]
    assert torch.all(trainer2.model.weight[:, -1] == 0.0)

    # 3. CampaignOrchestrator.run_registered_plan(..., job_resolver=...) dynamic routing
    from dataclasses import replace as dc_replace

    seen_dispatch: dict[str, tuple[str, int, dict[str, Any]]] = {}

    def _dyn_jobs() -> list[SessionJob]:
        return [
            SessionJob("G_DIAG", "ARCH_A", 7, 17, 2, extra={"objective": "ce"}),
            SessionJob("G_FEEDBACK", "ARCH_A", 19, 29, 2, extra={"depends_on": ["G_DIAG"], "objective": "ce"}),
        ]

    def _dyn_runner(job: SessionJob, _wr: Path, _dev: str) -> dict[str, Any]:
        seen_dispatch[job.job_id] = (job.architecture, int(job.updates), dict(job.extra))
        rec_out: dict[str, Any] = {
            "exit_code": 0,
            "completed_updates": int(job.updates),
            "eval_rows": 8,
            "dataset_counts": {"eval": 8},
        }
        if job.job_id == "G_DIAG":
            rec_out["recommended_action"] = "SWITCH_TO_ARCH_B"
            rec_out["recommended_objective"] = "ortho_ce"
            rec_out["recommended_updates"] = 4
        return rec_out

    def _resolve_job(job: SessionJob, completed_receipts: dict[str, Any]) -> SessionJob:
        if job.job_id == "G_FEEDBACK":
            diag = completed_receipts["G_DIAG"]
            return dc_replace(
                job,
                architecture="ARCH_B" if diag["recommended_action"] == "SWITCH_TO_ARCH_B" else job.architecture,
                updates=int(diag["recommended_updates"]),
                extra={**dict(job.extra), "objective": str(diag["recommended_objective"])},
            )
        return job

    orch_dyn = CampaignOrchestrator(
        campaign_id="X8-DYN-ROUTE",
        source_commit="d" * 40,
        work_dir=tmp_path / "dyn_route",
    )
    res_dyn = orch_dyn.run_registered_plan(
        _dyn_jobs(),
        job_runner=_dyn_runner,
        devices=("cuda:0", "cuda:1"),
        measured_seconds_per_update=0.1,
        job_resolver=_resolve_job,
        live_wall_clock_preemption=False,
    )
    assert res_dyn["status"] == "COMPLETE"
    assert seen_dispatch["G_FEEDBACK"] == ("ARCH_B", 4, {"depends_on": ["G_DIAG"], "objective": "ortho_ce"})
    assert res_dyn["resolved_jobs"]["G_FEEDBACK"]["resolved"]["architecture"] == "ARCH_B"
    assert res_dyn["resolved_jobs"]["G_FEEDBACK"]["resolved"]["updates"] == 4
    assert (tmp_path / "dyn_route" / "RESOLVED_JOBS.json").is_file()

    # Mismatched job_id returned by job_resolver must fail closed
    orch_bad = CampaignOrchestrator(
        campaign_id="X8-DYN-BAD",
        source_commit="d" * 40,
        work_dir=tmp_path / "dyn_bad",
    )
    with pytest.raises(ValueError, match="job_resolver must return a SessionJob with matching job_id"):
        orch_bad.run_registered_plan(
            [SessionJob("ONLY_J", "ARCH_A", 7, 17, 2)],
            job_runner=_dyn_runner,
            devices=("cuda:0",),
            measured_seconds_per_update=0.1,
            job_resolver=lambda j, _r: dc_replace(j, job_id="WRONG_ID"),
            live_wall_clock_preemption=False,
        )
