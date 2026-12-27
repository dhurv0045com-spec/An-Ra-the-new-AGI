"""Qualification suite for Palantiri Level 9 (`PLANTHIR_LEVEL = 9`)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import anra_v5.palantiri as pal
import anra_v5.planter as plt_pkg
import anra_v5.planthir as pla
from anra_v5.planthir import (
    HYBRID_PLAN_SCHEMA,
    NATIVE_RUNTIME_SPEC_SCHEMA,
    PLANTHIR_LEVEL,
    PLANTHIR_LEVEL_NAME,
    NativeRuntimeSpec,
    Palantiri,
    agent_info,
    audit_attempted_vs_successful_retries,
    audit_no_tracked_native_binaries,
    audit_serial_vs_batched_parity,
    audit_true_parameter_count,
    compile_ivil_hybrid_plan,
    compute_module_weight_digest,
    level_info,
    planthir_doctor,
    run_level9_scientific_shield_suite,
    verify_ablation_weight_restoration,
    verify_native_binary_custody,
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


def test_level9_facade_namespace_parity_and_doctor() -> None:
    assert PLANTHIR_LEVEL == 10
    assert Palantiri.level == 10
    assert "Level 10" in PLANTHIR_LEVEL_NAME
    assert list(pal.__all__) == list(pla.__all__) == list(plt_pkg.__all__)

    for sym in (
        "NativeRuntimeSpec",
        "audit_true_parameter_count",
        "verify_native_binary_custody",
        "audit_no_tracked_native_binaries",
        "compute_module_weight_digest",
        "verify_ablation_weight_restoration",
        "audit_serial_vs_batched_parity",
        "audit_attempted_vs_successful_retries",
        "compile_ivil_hybrid_plan",
        "run_level9_scientific_shield_suite",
    ):
        assert hasattr(pal, sym), f"missing {sym} on anra_v5.palantiri"
        assert hasattr(pla, sym), f"missing {sym} on anra_v5.planthir"
        assert hasattr(plt_pkg, sym), f"missing {sym} on anra_v5.planter"

    info = level_info()
    assert info["schema"] == "anra-planthir-level10-v1"
    assert info["level"] == 10
    assert {"native_runtime", "v95_campaign", "tpu", "gauntlet_bridge"}.issubset(
        set(info["subsystems"])
    )
    assert {
        "native_multilang_runtime_custody",
        "proxy_parameter_hiding_guard",
        "ablation_weight_hash_restoration_guard",
        "serial_vs_batched_parity_hard_gate",
        "retry_exposure_overflow_audit",
        "gauntlet_ivil_v2_discovery_and_hybrid_compiler",
        "v95_dual_gpu_recovery_and_enospc_summary_first",
        "kaggle_tpu_v5e8_xla_orchestration",
        "level9_fifteen_shield_suite",
    }.issubset(set(info["capabilities"]))

    sh9 = run_level9_scientific_shield_suite()
    assert sh9["schema"] == "anra-planthir-level9-shield-v1"
    assert sh9["passed"] is True
    assert sh9["status"] == "LEVEL9_SHIELD_PASS"
    assert sh9["total_shields"] == sh9["passed_shields"] == 15
    assert Palantiri.level9_shield()["passed_shields"] == 15

    doc = planthir_doctor()
    assert doc["platform_level"] == 10
    assert doc["green_signal"] is True
    assert doc["checks"]["level9_scientific_shield"]["passed_shields"] == 15
    assert doc["checks"]["level10_scientific_shield"]["passed_shields"] == 20
    assert doc["checks"]["v95_recovery_and_native_custody"]["passed"] is True
    assert agent_info()["platform_level"] == 10
    for cmd in ("level9-shield", "gauntlet-ivil-calibrate", "native-audit"):
        assert cmd in agent_info()["cli"]


def test_native_runtime_custody_proxy_param_guard_and_binary_hygiene(tmp_path: Path) -> None:
    bin_file = tmp_path / "xavier_iron.dll"
    payload = b"NATIVE_RUST_AVX2_MOCK_PAYLOAD"
    bin_file.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    spec = NativeRuntimeSpec(
        subject_id="xavier_iron_rust",
        runtime_language="rust",
        backend_kind="rust_avx2",
        actual_param_count=124491,
        checkpoint_format=".xirs",
        binary_path=str(bin_file),
        simd_flags=("avx2", "fma"),
    )
    assert spec.to_dict()["schema"] == NATIVE_RUNTIME_SPEC_SCHEMA

    with pytest.raises(ValueError, match="unsupported runtime_language"):
        NativeRuntimeSpec(
            subject_id="bad",
            runtime_language="cobol",
            backend_kind="legacy",
            actual_param_count=10,
        )

    cust_ok = verify_native_binary_custody(spec, expected_sha256=expected_sha)
    assert cust_ok["passed"] is True and cust_ok["sha256"] == expected_sha

    cust_bad = verify_native_binary_custody(spec, expected_sha256="0" * 64)
    assert cust_bad["passed"] is False and cust_bad["status"] == "NATIVE_BINARY_SHA256_MISMATCH"

    spec_no_bin = NativeRuntimeSpec(
        subject_id="xavier_cpp",
        runtime_language="cpp20",
        backend_kind="cpp20_avx2",
        actual_param_count=124485,
    )
    missing_res = verify_native_binary_custody(spec_no_bin)
    assert missing_res["passed"] is False and missing_res["status"] == "NATIVE_BINARY_PATH_MISSING"

    # Proxy parameter hiding (E01=3268 vs real 124491)
    proxy_mod = torch.nn.Linear(3267, 1)  # 3268 params
    p_bad = audit_true_parameter_count(124491, reported_param_count=3268, proxy_module=proxy_mod)
    assert p_bad["passed"] is False and p_bad["status"] == "PROXY_PARAMETER_HIDING_DETECTED"
    assert len(p_bad["defects"]) == 2

    p_ok = audit_true_parameter_count(124491, reported_param_count=124491)
    assert p_ok["passed"] is True and p_ok["effective_param_count"] == 124491

    hyg_bad = audit_no_tracked_native_binaries(
        ["src/model.py", "build/a.exe", "bin/b.dll", "lib/c.so", "runs/m.xirs", "runs/m.x12s"]
    )
    assert hyg_bad["passed"] is False and hyg_bad["violation_count"] == 5
    hyg_ok = audit_no_tracked_native_binaries(["src/model.py", "docs/report.md", "summary.json"])
    assert hyg_ok["passed"] is True


def test_ablation_weight_restoration_bfloat16_safe() -> None:
    mod = torch.nn.Linear(4, 3).to(torch.bfloat16)
    d_before = compute_module_weight_digest(mod)
    saved = mod.weight.detach().clone()
    with torch.no_grad():
        mod.weight.zero_()
    leak = verify_ablation_weight_restoration(d_before, mod)
    assert leak["passed"] is False and leak["status"] == "ABLATION_WEIGHT_MUTATION_LEAK"

    with torch.no_grad():
        mod.weight.copy_(saved)
    restored = verify_ablation_weight_restoration(d_before, mod)
    assert restored["passed"] is True and restored["status"] == "WEIGHTS_RESTORED"


def test_serial_vs_batched_parity_and_retry_exposure_audit() -> None:
    p_ok_str = audit_serial_vs_batched_parity(["A", "B", "C", "D"], ["A", "B", "C", "D"])
    assert p_ok_str["passed"] is True and p_ok_str["exact_match_rate"] == 1.0

    p_bad_str = audit_serial_vs_batched_parity(["A", "B", "C", "D"], ["A", "X", "Y", "Z"])
    assert p_bad_str["passed"] is False and p_bad_str["exact_match_rate"] == 0.25
    assert p_bad_str["mismatch_indices"] == [1, 2, 3]

    p_ok_num = audit_serial_vs_batched_parity([[1.0, 2.0]], [[1.0, 2.0 + 1e-7]], atol=1e-5)
    assert p_ok_num["passed"] is True

    p_bad_num = audit_serial_vs_batched_parity([[1.0, 2.0]], [[1.0, 2.1]], atol=1e-5)
    assert p_bad_num["passed"] is False

    p_nan = audit_serial_vs_batched_parity([float("nan")], [0.0])
    assert p_nan["passed"] is False and any(d["code"] == "NONFINITE_OUTPUT" for d in p_nan["defects"])

    p_len = audit_serial_vs_batched_parity(["A"], ["A", "B"])
    assert p_len["passed"] is False and p_len["defects"][0]["code"] == "LENGTH_MISMATCH"

    r_skew = audit_attempted_vs_successful_retries(
        [
            {"arm_id": "arm1", "attempted_updates": 15248, "successful_updates": 15246},
            {"arm_id": "arm2", "attempted_updates": 15248, "successful_updates": 15248},
        ]
    )
    assert r_skew["passed"] is False
    assert any(d["code"] == "RETRY_EXPOSURE_SKEW" for d in r_skew["defects"])

    r_neg = audit_attempted_vs_successful_retries(
        [{"arm_id": "arm1", "attempted_updates": 100, "successful_updates": 105}]
    )
    assert r_neg["passed"] is False
    assert any(d["code"] == "NEGATIVE_RETRY_COUNT" for d in r_neg["defects"])

    r_exc = audit_attempted_vs_successful_retries(
        [{"arm_id": "arm1", "attempted_updates": 100, "successful_updates": 90}],
        max_retry_fraction=0.05,
        require_exact_successful_match=False,
    )
    assert r_exc["passed"] is False
    assert any(d["code"] == "EXCESSIVE_GRAD_OVERFLOW_RETRIES" for d in r_exc["defects"])

    r_clean = audit_attempted_vs_successful_retries(
        [
            {"arm_id": "arm1", "attempted_updates": 1000, "successful_updates": 1000},
            {"arm_id": "arm2", "attempted_updates": 1000, "successful_updates": 1000},
        ]
    )
    assert r_clean["passed"] is True and r_clean["status"] == "RETRY_EXPOSURE_CLEAN"


def test_compile_ivil_hybrid_plan_evidence_gated_and_live_bridge() -> None:
    src = "a" * 40
    proto = "b" * 64

    # 1. Fail closed on ADAPTER_ERROR
    blocked = compile_ivil_hybrid_plan(
        {
            "routing_summary": {
                "adapter_errors": [
                    {
                        "subject_id": "s1",
                        "probe_id": "IVIL-ARCH02",
                        "error_class": "ADAPTER_CONTRACT_FAILURE",
                        "code": "BAD_IO",
                    }
                ]
            },
            "agi_discovery": {"donor_hybrid_proposals": []},
        },
        source_commit=src,
        protocol_sha256=proto,
    )
    assert blocked["schema"] == HYBRID_PLAN_SCHEMA
    assert blocked["passed"] is False and blocked["status"] == "BLOCKED_ADAPTER_ERROR"

    # 2. Mixed valid + unverified donor proposals
    rep = {
        "subjects": [
            {
                "identity": {"subject_id": "donor_rust"},
                "probes": [
                    {"probe_id": "IVIL-ARCH02", "status": "PASS"},
                    {"probe_id": "IVIL-ALG05", "status": "FAIL"},
                ],
            },
            {
                "identity": {"subject_id": "recip_py"},
                "probes": [{"probe_id": "IVIL-ARCH02", "status": "FAIL"}],
            },
        ],
        "agi_discovery": {
            "primitive_profiles": {
                "donor_rust": {
                    "primitives": {
                        "state_persistence_and_overwrite": {"status": "VERIFIED"},
                        "variable_binding_and_mediation": {"status": "PARTIAL"},
                    }
                }
            },
            "bottlenecks": {
                "recip_py": {"earliest_stage_index": 2, "root_codes": ["MEMORY_FAIL"]}
            },
            "donor_hybrid_proposals": [
                {
                    "proposal_id": "ok_hyb",
                    "target_primitive": "state_persistence_and_overwrite",
                    "donor_subject_id": "donor_rust",
                    "recipient_subject_id": "recip_py",
                    "donor_mechanism_evidence": ["IVIL-ARCH02"],
                    "verification_probes": ["IVIL-ARCH02", "IVIL-COG03"],
                    "confidence": "high",
                },
                {
                    "proposal_id": "no_mech_proof",
                    "target_primitive": "state_persistence_and_overwrite",
                    "donor_subject_id": "donor_rust",
                    "recipient_subject_id": "recip_py",
                    "donor_mechanism_evidence": ["IVIL-COG03"],
                },
                {
                    "proposal_id": "failed_proof",
                    "target_primitive": "variable_binding_and_mediation",
                    "donor_subject_id": "donor_rust",
                    "recipient_subject_id": "recip_py",
                    "donor_mechanism_evidence": ["IVIL-ALG05"],
                },
            ],
        },
    }
    compiled = pal.GauntletBridge.compile_ivil_hybrid_plan(
        rep, source_commit=src, protocol_sha256=proto
    )
    assert compiled["passed"] is True
    assert compiled["status"] == "HYBRID_PLAN_COMPILED"
    assert compiled["accepted_count"] == 1
    assert compiled["rejected_count"] == 2
    hyb = compiled["accepted_hybrids"][0]
    assert hyb["required_arms"] == [
        "recip_py_baseline",
        "donor_rust_reference",
        "recip_py_x_donor_rust_state_persistence_and_overwrite_hybrid",
        "recip_py_norm_matched_sham",
    ]
    reasons = {r["proposal_id"]: r["reason"] for r in compiled["rejected_proposals"]}
    assert reasons["no_mech_proof"] == "MISSING_MECHANISTIC_PROOF_CITATION"
    assert reasons["failed_proof"] == "DONOR_MECHANISTIC_PROOF_NOT_PASSED"

    # 3. Live CPU integration with GauntletBridge.run_ivil_discovery
    from gauntlet.ivil import build_ivil_subject_from_torch_module

    class _TinyNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    x_s = torch.randn(4, 4)
    y_s = torch.tensor([0, 1, 0, 1])
    subj = build_ivil_subject_from_torch_module(
        subject_id="tiny_l9",
        model=_TinyNet(),
        model_family="TinyLinear",
        loss_factory=lambda: (
            torch.nn.functional.cross_entropy(torch.zeros(4, 2, requires_grad=True), y_s),
            {},
            lambda m: torch.nn.functional.cross_entropy(m(x_s), y_s),
        ),
        sample_inputs=x_s,
        learning_rate=1e-3,
    )
    ivil_rep = pal.GauntletBridge.run_ivil_discovery(
        [subj],
        probe_ids=("IVIL-INFRA02",),
        run_cross_runtime=False,
    )
    hyb_live = pal.GauntletBridge.compile_ivil_hybrid_plan(
        ivil_rep, source_commit=src, protocol_sha256=proto
    )
    assert hyb_live["schema"] == HYBRID_PLAN_SCHEMA
    assert hyb_live["status"] in ("NO_ELIGIBLE_HYBRIDS", "HYBRID_PLAN_COMPILED", "BLOCKED_ADAPTER_ERROR")


def test_level9_cli_commands_and_manuals_mirror_parity(tmp_path: Path) -> None:
    lvl = json.loads(_run_cli(["level"]).stdout)
    assert lvl["level"] == 10 and lvl["schema"] == "anra-planthir-level10-v1"

    sh9 = json.loads(_run_cli(["level9-shield"]).stdout)
    assert sh9["status"] == "LEVEL9_SHIELD_PASS" and sh9["passed_shields"] == 15

    sh_flag = json.loads(_run_cli(["shield", "--level", "9"]).stdout)
    assert sh_flag["status"] == "LEVEL9_SHIELD_PASS" and sh_flag["passed_shields"] == 15

    cal_ivil = json.loads(_run_cli(["gauntlet-ivil-calibrate"]).stdout)
    assert cal_ivil["passed"] is True

    # native-audit pass + fail exit codes
    bin_f = tmp_path / "dummy.so"
    bin_f.write_bytes(b"ELF_MOCK")
    bin_sha = hashlib.sha256(b"ELF_MOCK").hexdigest()
    na_ok = json.loads(
        _run_cli(
            [
                "native-audit",
                "--path",
                "src/a.py",
                "--declared-params",
                "124491",
                "--reported-params",
                "124491",
                "--binary",
                str(bin_f),
                "--expected-sha256",
                bin_sha,
            ]
        ).stdout
    )
    assert na_ok["passed"] is True

    na_fail = json.loads(
        _run_cli(
            [
                "native-audit",
                "--path",
                "build/evil.dll",
                "--declared-params",
                "124491",
                "--reported-params",
                "3268",
            ],
            expect_rc=1,
        ).stdout
    )
    assert na_fail["passed"] is False

    # 3-way manual mirror parity + LEVEL9_UPGRADE_SPEC.md
    for doc_name in ("PALANTIRI_AGENT.md", "orchestrator_agent.md", "execution_agent.md"):
        rb = (REPO_ROOT / doc_name).read_bytes()
        assert rb == (REPO_ROOT / "anra_v5" / "planthir" / doc_name).read_bytes()
        assert rb == (REPO_ROOT / "research" / "planthir" / doc_name).read_bytes()
        assert "PLANTHIR_LEVEL = 10" in rb.decode("utf-8")

    spec_doc = REPO_ROOT / "research" / "planthir" / "LEVEL9_UPGRADE_SPEC.md"
    assert spec_doc.is_file()
    arch_txt = (REPO_ROOT / "research" / "planthir" / "ARCHITECTURE_AND_PHILOSOPHY.md").read_text(
        encoding="utf-8"
    )
    assert "7e." in arch_txt and "Level-9" in arch_txt
