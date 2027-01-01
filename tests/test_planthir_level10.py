"""Qualification suite for Palantiri Level 10 (`PLANTHIR_LEVEL = 10`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest
import torch

import anra_v5.palantiri as pal
import anra_v5.planter as plt_pkg
import anra_v5.planthir as pla
from anra_v5.planthir import (
    CAMPAIGN_BUNDLE_COMPLETENESS_SCHEMA,
    HARDWARE_PRECISION_AUDIT_SCHEMA,
    ISO_QUALITY_LEDGER_SCHEMA,
    NATIVE_PROFILE_RECEIPT_SCHEMA,
    PLANTHIR_LEVEL,
    PLANTHIR_LEVEL_NAME,
    RESUME_BIT_EXACTNESS_SCHEMA,
    SHORTCUT_GAP_SCHEMA,
    THREE_AXIS_SCORECARD_SCHEMA,
    GauntletBridge,
    HardwareAttestation,
    NativeProfileReceipt,
    NativeRuntimeSpec,
    Palantiri,
    agent_info,
    audit_hardware_precision_honesty,
    audit_no_tracked_native_binaries,
    build_three_axis_scorecard,
    compute_iso_quality_cost_to_threshold,
    compute_shortcut_gap,
    level_info,
    planthir_doctor,
    run_level10_scientific_shield_suite,
    verify_campaign_bundle_completeness,
    verify_interrupt_resume_bit_exactness,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(args: list[str], *, expect_rc: int = 0) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "anra_v5.palantiri", *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == expect_rc, (
        f"CLI failed args={args}\nrc={proc.returncode}\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
    return proc


def test_level10_facade_parity_shields_and_doctor() -> None:
    assert PLANTHIR_LEVEL == 10
    assert Palantiri.level == 10
    assert "Level 10" in PLANTHIR_LEVEL_NAME
    assert list(pal.__all__) == list(pla.__all__) == list(plt_pkg.__all__)

    info = level_info()
    assert info["schema"] == "anra-planthir-level10-v1"
    assert info["level"] == 10
    assert "discovery_scorecard" in info["subsystems"]
    assert "level10_twenty_shield_suite" in info["capabilities"]

    sh10 = run_level10_scientific_shield_suite()
    assert sh10["schema"] == "anra-planthir-level10-shield-v1"
    assert sh10["passed"] is True
    assert sh10["status"] == "LEVEL10_SHIELD_PASS"
    assert sh10["total_shields"] == sh10["passed_shields"] == 20
    assert Palantiri.level10_shield()["passed_shields"] == 20

    doc = planthir_doctor()
    assert doc["platform_level"] == 10
    assert doc["green_signal"] is True
    assert doc["checks"]["level7_runtime_shield"]["passed_shields"] == 5
    assert doc["checks"]["level8_scientific_shield"]["passed_shields"] == 10
    assert doc["checks"]["level9_scientific_shield"]["passed_shields"] == 15
    assert doc["checks"]["level10_scientific_shield"]["passed_shields"] == 20
    assert agent_info()["platform_level"] == 10
    for cmd in ("level10-shield", "check-ivil-subject", "verify-campaign-bundle"):
        assert cmd in agent_info()["cli"]


def test_stage0_causal_gate_hook_validator_and_native_param_override() -> None:
    # 1. Native engine without true_param_count must fail closed
    proxy = torch.nn.Linear(3267, 1)  # 3268 params
    with pytest.raises(ValueError, match="NATIVE_ADAPTER_MISSING_TRUE_PARAM_COUNT"):
        GauntletBridge.build_live_adapter(
            model_id="c17_missing",
            architecture_id="xavier_musk_c17",
            io_contract="choice_scorer",
            module=proxy,
            device="cpu",
            is_native_runtime=True,
        )

    adapter = GauntletBridge.build_live_adapter(
        model_id="c17_ok",
        architecture_id="xavier_musk_c17",
        io_contract="choice_scorer",
        module=proxy,
        device="cpu",
        score_choices_fn=lambda prompts, choices: [{c: 0.5 for c in cs} for cs in choices],
        true_param_count=124485,
        is_native_runtime=True,
    )
    assert adapter.training_metadata["actual_param_count"] == 124485
    assert adapter.training_metadata["proxy_param_count"] == 3268

    # 2. Stage-0 causal kill gate catches leaky bidirectional mask before step 1
    with pytest.raises(RuntimeError, match="STAGE0_CAUSAL_LEAKAGE_GATE_FAILED"):
        GauntletBridge.run_v4_stage0_preflight(
            adapter,
            causal_mask_fn=lambda: {"max_future_leak": 0.42},
            fail_fast=True,
        )
    s0_fail = GauntletBridge.run_v4_stage0_preflight(
        adapter,
        causal_mask_fn=lambda: {"max_future_leak": 0.42},
        fail_fast=False,
    )
    assert s0_fail["preflight_passed"] is False
    assert s0_fail["causal_leakage_gate"]["causal_mask_status"] == "FAIL"

    s0_ok = GauntletBridge.run_v4_stage0_preflight(
        adapter,
        causal_mask_fn=lambda: {"max_future_leak": 0.0},
        fail_fast=False,
    )
    assert s0_ok["causal_leakage_gate"]["causal_mask_status"] == "PASS"

    # 3. Stage-1 emits three_axis_scorecard + native_param_audit overriding proxy count
    s1 = GauntletBridge.run_v4_stage1_checkpoint(adapter, batch_size=4)
    assert s1["three_axis_scorecard"]["schema"] == THREE_AXIS_SCORECARD_SCHEMA
    assert s1["native_param_audit"]["true_param_count"] == 124485
    assert s1["native_param_audit"]["proxy_param_count"] == 3268
    assert s1["native_param_audit"]["status"] == "E01_PROXY_PARAM_OVERRIDDEN_BY_TRUE_NATIVE_COUNT"

    # 4. check-ivil-subject catches missing hook keys before training
    from gauntlet.ivil import IvilSubject

    bad_s = IvilSubject(
        subject_id="c17_bad_hooks",
        display_name="C17 Bad Hooks",
        model_family="XavierMuskC17",
        backend_kind="fixture",
        source_branch="palantiri",
        source_commit="0" * 40,
        device="cpu",
        actual_param_count=124485,
        causal_mask_fn=dict,
        checkpoint_roundtrip_fn=dict,
    )
    hv = Palantiri.validate_ivil_subject_hooks(bad_s)
    assert hv["passed"] is False
    assert hv["adapter_error_count"] >= 2
    assert {e["probe_id"] for e in hv["hook_errors"]} >= {"IVIL-ARCH05", "IVIL-INFRA04"}


def test_three_axis_iso_quality_and_shortcut_gap() -> None:
    sc = build_three_axis_scorecard(
        {
            "verdicts": [
                {"test_id": "I01", "status": "PASS"},
                {"test_id": "I02", "status": "PASS"},
                {"test_id": "A03", "status": "FAIL"},
                {"test_id": "C01", "status": "FAIL"},
            ]
        },
        ivil_report={
            "subjects": [
                {
                    "identity": {"subject_id": "s1"},
                    "probes": [
                        {"probe_id": "IVIL-INFRA01", "status": "PASS"},
                        {"probe_id": "IVIL-COG01", "status": "UNSUPPORTED"},
                    ],
                }
            ]
        },
    )
    assert sc["schema"] == THREE_AXIS_SCORECARD_SCHEMA
    assert sc["axes"]["runtime_integrity"]["status"] == "VERIFIED"
    assert sc["axes"]["mechanism_causality"]["status"] == "FAILED"
    assert sc["axes"]["learned_generalization"]["status"] == "FAILED"
    assert "FAST_ENGINE_LOW_COGNITION" in sc["honesty_flags"]
    assert sc["agi_progress_ready"] is False

    iso = compute_iso_quality_cost_to_threshold(
        {
            "arm_a": [
                {"step": 50, "wall_seconds": 5.0, "flops": 5e8, "metrics": {"CF_4V": 0.60}},
                {"step": 100, "wall_seconds": 10.0, "flops": 1e9, "examples_seen": 1600, "metrics": {"CF_4V": 0.88}},
            ],
            "arm_b": [
                {"step": 200, "wall_seconds": 25.0, "flops": 2e9, "examples_seen": 3200, "metrics": {"CF_4V": 0.90}},
            ],
            "arm_c": [
                {"step": 200, "wall_seconds": 30.0, "flops": 3e9, "metrics": {"CF_4V": 0.40}},
            ],
        }
    )
    assert iso["schema"] == ISO_QUALITY_LEDGER_SCHEMA
    m = iso["metrics"]["CF_4V"]
    assert m["fastest_arm_by_wall"] == "arm_a"
    assert m["cheapest_arm_by_flops"] == "arm_a"
    assert m["cost_ratios_vs_best"]["arm_b"]["wall_ratio_vs_best"] == 2.5
    assert m["arms"]["arm_c"]["status"] == "UNREACHED"

    sg = compute_shortcut_gap(
        [
            {"arm_id": "bidir_shortcut", "standard_acc": 0.99, "counterfactual_acc": 0.05},
            {"arm_id": "causal_model", "standard_acc": 0.86, "counterfactual_acc": 0.82},
        ]
    )
    assert sg["schema"] == SHORTCUT_GAP_SCHEMA
    assert sg["flagged_arms"] == ["bidir_shortcut"]
    assert sg["best_genuine_arm"] == "causal_model"


def test_c17_cuda_nvrtc_profile_hardware_honesty_resume_and_bundle(tmp_path: Path) -> None:
    spec_c17 = NativeRuntimeSpec(
        subject_id="xavier_musk_c17",
        runtime_language="c17",
        backend_kind="c17_avx2",
        actual_param_count=124485,
        checkpoint_format=".xmsk",
    )
    assert spec_c17.runtime_language == "c17"
    spec_nvrtc = NativeRuntimeSpec(
        subject_id="xavier_nvrtc",
        runtime_language="cuda_nvrtc",
        backend_kind="cuda_nvrtc_sm75",
        actual_param_count=124485,
    )
    assert spec_nvrtc.runtime_language == "cuda_nvrtc"
    hyg = audit_no_tracked_native_binaries(["src/main.c", "ckpt.xmsk"])
    assert hyg["passed"] is False and hyg["violation_count"] == 1

    t4 = HardwareAttestation(device_name="NVIDIA T4", sm=75, fp16_tc=True, bf16=False, fp8=False, fp4=False)
    prof = NativeProfileReceipt(
        subject_id="xavier_musk_c17",
        runtime_language="c17",
        gemm_ms=2.0,
        attn_ms=7.1,
        deltakv_ms=0.5,
        norm_ms=0.2,
        swiglu_ms=0.2,
        arena_peak_bytes=16384,
        sanitizer_status="UBSAN_ASAN_CLEAN",
        hardware=t4,
    ).to_dict()
    assert prof["schema"] == NATIVE_PROFILE_RECEIPT_SCHEMA
    assert prof["hotspot_op"] == "attn_ms"
    assert abs(float(prof["hotspot_fraction"]) - 0.71) < 1e-6

    hw_bad = audit_hardware_precision_honesty(t4, ["bf16", "fp4"])
    assert hw_bad["schema"] == HARDWARE_PRECISION_AUDIT_SCHEMA
    assert hw_bad["passed"] is False and len(hw_bad["defects"]) == 2
    assert audit_hardware_precision_honesty(t4, ["fp16_tc"])["passed"] is True

    # L10-RESUME default reference harness
    r_ok = verify_interrupt_resume_bit_exactness(total_steps=6, resume_at_step=3)
    assert r_ok["schema"] == RESUME_BIT_EXACTNESS_SCHEMA
    assert r_ok["passed"] is True and r_ok["status"] == "RESUME_BIT_EXACT"

    def _drift_runner(*, total_steps: int, resume_at_step: int | None) -> dict[str, Any]:
        return {
            "weight_hash": "a" * 64 if resume_at_step is None else "b" * 64,
            "opt_step": total_steps,
            "data_cursor": total_steps - (0 if resume_at_step is None else 1),
            "last_loss": 0.1 if resume_at_step is None else 0.5,
            "last_lr": 0.001 if resume_at_step is None else 0.01,
        }

    r_bad = verify_interrupt_resume_bit_exactness(_drift_runner, total_steps=6, resume_at_step=3)
    codes = {d["code"] for d in r_bad["defects"]}
    assert r_bad["passed"] is False
    assert {
        "WEIGHT_HASH_DRIFT",
        "DATA_CURSOR_MISMATCH",
        "LOSS_DRIFT_ON_RESUME",
        "LR_SCHEDULE_RESET_OR_DRIFT",
    }.issubset(codes)

    # Campaign bundle completeness gate
    bad_zip = tmp_path / "missing_synthesis.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("arm_1.json", '{"done": true}')
    cb_bad = verify_campaign_bundle_completeness(bad_zip, required_globs=["joint_*"])
    assert cb_bad["schema"] == CAMPAIGN_BUNDLE_COMPLETENESS_SCHEMA
    assert cb_bad["passed"] is False
    defect_codes = {d["code"] for d in cb_bad["defects"]}
    assert {
        "MISSING_SYNTHESIS_REPORT",
        "MISSING_REQUIRED_GLOB",
        "MISSING_GAUNTLET_SCORECARD",
        "MISSING_OBLIGATION_LEDGER",
    }.issubset(defect_codes)

    good_zip = tmp_path / "complete_campaign.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("AGI_DISCOVERY_SYNTHESIS.md", "# Synthesis\n")
        zf.writestr("joint_summary.csv", "a,b\n1,2\n")
        zf.writestr("GAUNTLET_GPU_SCORECARD.json", '{"ok": true}')
        zf.writestr("SCIENTIFIC_OBLIGATIONS.json", json.dumps({"unresolved_obligation_ids": []}))
        zf.writestr("CONFIRMATION_REPORT.json", '{"confirmed": true}')
    cb_ok = verify_campaign_bundle_completeness(
        good_zip,
        required_globs=["joint_*"],
        require_confirmation_receipt=True,
    )
    assert cb_ok["passed"] is True and cb_ok["scientifically_complete_eligible"] is True


def test_level10_cli_and_manual_mirrors(tmp_path: Path) -> None:
    lvl = json.loads(_run_cli(["level"]).stdout)
    assert lvl["level"] == 10 and lvl["schema"] == "anra-planthir-level10-v1"

    sh10 = json.loads(_run_cli(["level10-shield"]).stdout)
    assert sh10["status"] == "LEVEL10_SHIELD_PASS" and sh10["passed_shields"] == 20

    sh_flag = json.loads(_run_cli(["shield", "--level", "10"]).stdout)
    assert sh_flag["status"] == "LEVEL10_SHIELD_PASS" and sh_flag["passed_shields"] == 20

    cis = json.loads(_run_cli(["check-ivil-subject", "--self-check"]).stdout)
    assert (
        cis["passed"] is True
        and cis["self_check_passed"] is True
        and cis["expected_broken_subject_caught"] is True
        and cis["valid_subject"]["passed"] is True
        and cis["broken_subject_expected_failure"]["passed"] is False
    )

    na_c17 = json.loads(
        _run_cli(
            [
                "native-audit",
                "--language",
                "c17",
                "--declared-params",
                "124485",
                "--reported-params",
                "124485",
                "--path",
                "src/engine.c",
            ]
        ).stdout
    )
    assert na_c17["passed"] is True

    bad_zip = tmp_path / "inc.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("only_one.json", "{}")
    vcb_fail = json.loads(_run_cli(["verify-campaign-bundle", "--bundle", str(bad_zip)], expect_rc=1).stdout)
    assert vcb_fail["passed"] is False

    good_zip = tmp_path / "ok.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("AGI_DISCOVERY_SYNTHESIS.md", "# OK\n")
        zf.writestr("joint_table.json", "{}")
        zf.writestr("IVIL_RESULTS.json", "{}")
        zf.writestr("SCIENTIFIC_OBLIGATIONS.json", json.dumps({"unresolved_obligation_ids": []}))
    vcb_ok = json.loads(
        _run_cli(["verify-campaign-bundle", "--bundle", str(good_zip), "--require-glob", "joint_*"]).stdout
    )
    assert vcb_ok["passed"] is True

    for doc_name in ("PALANTIRI_AGENT.md", "orchestrator_agent.md", "execution_agent.md"):
        rb = (REPO_ROOT / doc_name).read_bytes()
        assert rb == (REPO_ROOT / "anra_v5" / "planthir" / doc_name).read_bytes()
        assert rb == (REPO_ROOT / "research" / "planthir" / doc_name).read_bytes()
        assert "PLANTHIR_LEVEL = 10" in rb.decode("utf-8")

    assert (REPO_ROOT / "research" / "planthir" / "LEVEL10_UPGRADE_SPEC.md").is_file()
    arch_txt = (REPO_ROOT / "research" / "planthir" / "ARCHITECTURE_AND_PHILOSOPHY.md").read_text(encoding="utf-8")
    assert "7f." in arch_txt and "Level-10" in arch_txt
