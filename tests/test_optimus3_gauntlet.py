"""Unit & live platform qualification tests for GAUNTLET-OP3 (`experiments/optimus3/gauntlet_op3.py`)."""

from __future__ import annotations

import copy
from pathlib import Path
import random
from typing import Any

import pytest
import torch

from experiments.optimus3 import (
    OP3_ARCH_NAME,
    OP3_BRANCH,
    OP3_MODEL_NAME,
    OP3_PROTOCOL_ID,
)
from experiments.optimus3.gauntlet_op3 import (
    GAUNTLET_OP3_SCHEMA,
    OP3_GATE_IDS,
    PLATFORM_QUALIFICATION_SCHEMA,
    PREREGISTERED_OP3_GATES,
    run_platform_qualification,
    score_gauntlet_op3,
)


def _valid_op3_payload() -> dict[str, Any]:
    """Return a clean synthetic payload passing all 7 preregistered GAUNTLET-OP3 gates."""
    return {
        "F1_wake_sleep": {
            "gen2_unseen_solve_rate": 0.88,
            "no_sleep_gen2_unseen_solve_rate": 0.30,
            "blind_with_sleep_gen2_unseen_solve_rate": 0.72,
            "max_expand_preservation_diff": 2.5e-6,
            "zero_discrete_tables_verified": True,
            "multilevel_causal_prop_acc": 0.99,
            "multilevel_unrelated_collateral": 0.0,
            "local_override_acc": 0.98,
            "local_override_parent_keep": 1.0,
        },
        "F2_epistemic": {
            "eig_k3_clean_mean": 0.86,
            "random_k3_clean_mean": 0.66,
            "passive_k3_clean_mean": 0.35,
            "unknown_noise_eig_mean": 0.82,
            "unknown_noise_fixed_eps_mean": 0.76,
            "requery_rate_noisy": 0.24,
            "requery_rate_clean": 0.03,
            "adaptive_regen_exact_rate": 0.89,
            "random_regen_exact_rate": 0.71,
            "adaptive_noregen_exact_rate": 0.80,
            "parity_reserved_acc_adaptive": 0.93,
            "parity_reserved_acc_random": 0.94,
            "regime_separation_gap": 0.52,
            "utility_regret": 0.04,
            "always_revise_regret": 0.21,
        },
        "F3_code_mind": {
            "c1_hidden_pass_rate": 0.96,
            "c2_hidden_pass_rate": 0.91,
            "c3_debug_hidden_pass_rate": 0.88,
            "c3_blind_debug_hidden_pass_rate": 0.72,
            "sandbox_security_blocks_verified": True,
            "c4_transfer_with_library_pass_rate": 0.84,
            "c4_no_library_control_pass_rate": 0.45,
            "retention_c1_c2_after_c4": 0.995,
        },
        "F4_unified": {
            "cold_restart_exact_match": True,
            "palantiri_level10_green": True,
            "gauntlet_ivil_v3_calibrated": True,
        },
    }


def test_gauntlet_op3_passes_all_7_gates_and_deterministic_digest() -> None:
    payload = _valid_op3_payload()
    sc1 = score_gauntlet_op3(payload)
    # Reversed section insertion order must produce identical SHA-256
    reordered = {k: dict(reversed(list(v.items()))) for k, v in reversed(list(payload.items()))}
    sc2 = score_gauntlet_op3(reordered)

    assert sc1["schema"] == GAUNTLET_OP3_SCHEMA
    assert sc1["protocol_id"] == OP3_PROTOCOL_ID
    assert sc1["branch"] == OP3_BRANCH
    assert sc1["model_name"] == OP3_MODEL_NAME
    assert sc1["arch_name"] == OP3_ARCH_NAME
    assert sc1["passed_gates"] == 7
    assert sc1["total_gates"] == 7
    assert sc1["all_gates_passed"] is True
    assert sc1["overall_verdict"] == "PROMOTE"
    assert tuple(sc1["gates"].keys()) == OP3_GATE_IDS
    assert set(PREREGISTERED_OP3_GATES.keys()) == set(OP3_GATE_IDS)

    for gid in OP3_GATE_IDS:
        g = sc1["gates"][gid]
        assert g["passed"] is True
        assert g["verdict"] == "PROMOTE"
        assert g["failed_checks"] == []
        assert g["missing_or_invalid_keys"] == []

    digest1 = sc1["gauntlet_op3_sha256"]
    digest2 = sc2["gauntlet_op3_sha256"]
    assert isinstance(digest1, str) and len(digest1) == 64
    assert all(ch in "0123456789abcdef" for ch in digest1)
    assert digest1 == digest2

    # Mutating one gate outcome must change the digest
    mutated = copy.deepcopy(payload)
    mutated["F4_unified"]["cold_restart_exact_match"] = False
    sc3 = score_gauntlet_op3(mutated)
    assert sc3["passed_gates"] == 6
    assert sc3["gauntlet_op3_sha256"] != digest1


SINGLE_CRITERION_MUTATIONS: list[tuple[str, str, str, Any]] = [
    # OP3_G1_wake_sleep_invention (5 criteria)
    ("OP3_G1_wake_sleep_invention", "F1_wake_sleep", "gen2_unseen_solve_rate", 0.74),
    ("OP3_G1_wake_sleep_invention", "F1_wake_sleep", "no_sleep_gen2_unseen_solve_rate", 0.49),
    ("OP3_G1_wake_sleep_invention", "F1_wake_sleep", "blind_with_sleep_gen2_unseen_solve_rate", 0.79),
    ("OP3_G1_wake_sleep_invention", "F1_wake_sleep", "max_expand_preservation_diff", 1e-4),
    ("OP3_G1_wake_sleep_invention", "F1_wake_sleep", "zero_discrete_tables_verified", False),
    # OP3_G2_multilevel_causal_dag (4 criteria)
    ("OP3_G2_multilevel_causal_dag", "F1_wake_sleep", "multilevel_causal_prop_acc", 0.949),
    ("OP3_G2_multilevel_causal_dag", "F1_wake_sleep", "multilevel_unrelated_collateral", 0.011),
    ("OP3_G2_multilevel_causal_dag", "F1_wake_sleep", "local_override_acc", 0.949),
    ("OP3_G2_multilevel_causal_dag", "F1_wake_sleep", "local_override_parent_keep", 0.989),
    # OP3_G3_noisy_unknown_active (4 criteria)
    ("OP3_G3_noisy_unknown_active", "F2_epistemic", "random_k3_clean_mean", 0.72),
    ("OP3_G3_noisy_unknown_active", "F2_epistemic", "passive_k3_clean_mean", 0.62),
    ("OP3_G3_noisy_unknown_active", "F2_epistemic", "unknown_noise_fixed_eps_mean", 0.805),
    ("OP3_G3_noisy_unknown_active", "F2_epistemic", "requery_rate_noisy", 0.03),
    # OP3_G4_dia34b_regen_and_drift (5 criteria)
    ("OP3_G4_dia34b_regen_and_drift", "F2_epistemic", "random_regen_exact_rate", 0.78),
    ("OP3_G4_dia34b_regen_and_drift", "F2_epistemic", "adaptive_noregen_exact_rate", 0.85),
    ("OP3_G4_dia34b_regen_and_drift", "F2_epistemic", "parity_reserved_acc_adaptive", 0.91),
    ("OP3_G4_dia34b_regen_and_drift", "F2_epistemic", "regime_separation_gap", 0.349),
    ("OP3_G4_dia34b_regen_and_drift", "F2_epistemic", "utility_regret", 0.21),
    # OP3_G5_python_code_synthesis_and_debug (5 criteria)
    ("OP3_G5_python_code_synthesis_and_debug", "F3_code_mind", "c1_hidden_pass_rate", 0.899),
    ("OP3_G5_python_code_synthesis_and_debug", "F3_code_mind", "c2_hidden_pass_rate", 0.849),
    ("OP3_G5_python_code_synthesis_and_debug", "F3_code_mind", "c3_debug_hidden_pass_rate", 0.799),
    ("OP3_G5_python_code_synthesis_and_debug", "F3_code_mind", "c3_blind_debug_hidden_pass_rate", 0.79),
    ("OP3_G5_python_code_synthesis_and_debug", "F3_code_mind", "sandbox_security_blocks_verified", False),
    # OP3_G6_python_continual_transfer (3 criteria)
    ("OP3_G6_python_continual_transfer", "F3_code_mind", "c4_transfer_with_library_pass_rate", 0.749),
    ("OP3_G6_python_continual_transfer", "F3_code_mind", "c4_no_library_control_pass_rate", 0.60),
    ("OP3_G6_python_continual_transfer", "F3_code_mind", "retention_c1_c2_after_c4", 0.979),
    # OP3_G7_unified_persistence_and_platform (3 criteria)
    ("OP3_G7_unified_persistence_and_platform", "F4_unified", "cold_restart_exact_match", False),
    ("OP3_G7_unified_persistence_and_platform", "F4_unified", "palantiri_level10_green", False),
    ("OP3_G7_unified_persistence_and_platform", "F4_unified", "gauntlet_ivil_v3_calibrated", False),
]


@pytest.mark.parametrize(
    ("target_gate", "section", "key", "bad_value"),
    SINGLE_CRITERION_MUTATIONS,
    ids=[f"{g}__{k}" for g, _s, k, _v in SINGLE_CRITERION_MUTATIONS],
)
def test_gauntlet_op3_fails_closed_on_every_single_criterion(
    target_gate: str,
    section: str,
    key: str,
    bad_value: Any,
) -> None:
    payload = _valid_op3_payload()
    payload[section][key] = bad_value
    sc = score_gauntlet_op3(payload)

    assert sc["overall_verdict"] == "HOLD_OR_REJECT"
    assert sc["all_gates_passed"] is False
    assert sc["passed_gates"] == 6
    assert sc["gates"][target_gate]["passed"] is False
    assert sc["gates"][target_gate]["verdict"] == "HOLD_OR_REJECT"
    assert len(sc["gates"][target_gate]["failed_checks"]) >= 1

    for gid in OP3_GATE_IDS:
        if gid != target_gate:
            assert sc["gates"][gid]["passed"] is True, f"Unexpected failure in {gid}"


def test_gauntlet_op3_fails_closed_on_missing_nan_inf_and_spoofed_types() -> None:
    # Empty payload fails all 7 gates cleanly
    empty_sc = score_gauntlet_op3({})
    assert empty_sc["passed_gates"] == 0
    assert empty_sc["total_gates"] == 7
    assert empty_sc["overall_verdict"] == "HOLD_OR_REJECT"

    # Missing key fails closed and surfaces key name
    missing = _valid_op3_payload()
    del missing["F2_epistemic"]["regime_separation_gap"]
    sc_miss = score_gauntlet_op3(missing)
    assert sc_miss["gates"]["OP3_G4_dia34b_regen_and_drift"]["passed"] is False
    assert "regime_separation_gap" in sc_miss["gates"]["OP3_G4_dia34b_regen_and_drift"]["missing_or_invalid_keys"]

    # NaN and Inf fail closed
    for bad_float in (float("nan"), float("inf"), float("-inf")):
        p = _valid_op3_payload()
        p["F1_wake_sleep"]["gen2_unseen_solve_rate"] = bad_float
        sc = score_gauntlet_op3(p)
        assert sc["gates"]["OP3_G1_wake_sleep_invention"]["passed"] is False
        assert "gen2_unseen_solve_rate" in sc["gates"]["OP3_G1_wake_sleep_invention"]["missing_or_invalid_keys"]

    # Negative preservation diff & out-of-range rate fail closed
    neg_diff = _valid_op3_payload()
    neg_diff["F1_wake_sleep"]["max_expand_preservation_diff"] = -1e-6
    assert score_gauntlet_op3(neg_diff)["gates"]["OP3_G1_wake_sleep_invention"]["passed"] is False

    bad_rate = _valid_op3_payload()
    bad_rate["F3_code_mind"]["c1_hidden_pass_rate"] = 1.05
    assert score_gauntlet_op3(bad_rate)["gates"]["OP3_G5_python_code_synthesis_and_debug"]["passed"] is False

    # Non-boolean truthy values (1, "true") cannot spoof strict bool checks
    for spoof in (1, "true", [True]):
        p = _valid_op3_payload()
        p["F4_unified"]["cold_restart_exact_match"] = spoof
        sc = score_gauntlet_op3(p)
        assert sc["gates"]["OP3_G7_unified_persistence_and_platform"]["passed"] is False
        assert "cold_restart_exact_match" in sc["gates"]["OP3_G7_unified_persistence_and_platform"]["missing_or_invalid_keys"]

    # Boolean True cannot spoof numeric float metrics
    bool_as_float = _valid_op3_payload()
    bool_as_float["F3_code_mind"]["retention_c1_c2_after_c4"] = True
    sc_bf = score_gauntlet_op3(bool_as_float)
    assert sc_bf["gates"]["OP3_G6_python_continual_transfer"]["passed"] is False
    assert "retention_c1_c2_after_c4" in sc_bf["gates"]["OP3_G6_python_continual_transfer"]["missing_or_invalid_keys"]


def test_gauntlet_op3_exact_rational_inclusive_vs_strict_boundaries() -> None:
    # Exact inclusive boundary values prone to 1-ULP IEEE-754 drift must pass:
    # 0.85 - 0.45 == 0.39999999999999997 in binary float64; 0.65 + 0.10 == 0.7500000000000001
    p = _valid_op3_payload()
    p["F1_wake_sleep"]["gen2_unseen_solve_rate"] = 0.75
    p["F1_wake_sleep"]["no_sleep_gen2_unseen_solve_rate"] = 0.35
    p["F1_wake_sleep"]["blind_with_sleep_gen2_unseen_solve_rate"] = 0.65
    p["F2_epistemic"]["parity_reserved_acc_adaptive"] = 0.90
    p["F2_epistemic"]["parity_reserved_acc_random"] = 0.92
    assert score_gauntlet_op3(p)["passed_gates"] == 7

    p2 = _valid_op3_payload()
    p2["F1_wake_sleep"]["gen2_unseen_solve_rate"] = 0.85
    p2["F1_wake_sleep"]["no_sleep_gen2_unseen_solve_rate"] = 0.45
    assert score_gauntlet_op3(p2)["gates"]["OP3_G1_wake_sleep_invention"]["passed"] is True

    # Strict inequalities (< and >) must fail at equality
    p_eq_diff = _valid_op3_payload()
    p_eq_diff["F1_wake_sleep"]["max_expand_preservation_diff"] = 1e-4
    assert score_gauntlet_op3(p_eq_diff)["gates"]["OP3_G1_wake_sleep_invention"]["passed"] is False

    p_eq_rq = _valid_op3_payload()
    p_eq_rq["F2_epistemic"]["requery_rate_noisy"] = p_eq_rq["F2_epistemic"]["requery_rate_clean"]
    assert score_gauntlet_op3(p_eq_rq)["gates"]["OP3_G3_noisy_unknown_active"]["passed"] is False

    p_eq_reg = _valid_op3_payload()
    p_eq_reg["F2_epistemic"]["utility_regret"] = p_eq_reg["F2_epistemic"]["always_revise_regret"]
    assert score_gauntlet_op3(p_eq_reg)["gates"]["OP3_G4_dia34b_regen_and_drift"]["passed"] is False


def test_run_platform_qualification_live_palantiri_l10_and_gauntlet_ivil_v3() -> None:
    random.seed(12345)
    torch.manual_seed(12345)
    py_before = random.getstate()
    torch_before = torch.random.get_rng_state()

    receipt = run_platform_qualification()

    # Caller RNG states must be preserved verbatim
    assert random.getstate() == py_before
    assert torch.equal(torch.random.get_rng_state(), torch_before)

    assert receipt["schema"] == PLATFORM_QUALIFICATION_SCHEMA
    assert receipt["protocol_id"] == OP3_PROTOCOL_ID
    assert receipt["branch"] == OP3_BRANCH
    assert receipt["model_name"] == OP3_MODEL_NAME
    assert receipt["arch_name"] == OP3_ARCH_NAME
    assert receipt["mutates_files"] is False

    # Live Palantiri Level 10 verification
    assert receipt["palantiri_level10_green"] is True
    assert receipt["platform_level"] >= 10
    assert receipt["level10_shields_passed"] >= 20
    assert receipt["level10_shields_passed"] == receipt["level10_shields_total"]
    assert receipt["palantiri_failed_checks"] == []

    # Live GAUNTLET IVIL v3.0.0 & core GAUNTLET selfcheck verification
    assert receipt["gauntlet_ivil_version"].startswith("3.")
    assert receipt["ivil_probes_count"] >= 36
    assert receipt["ivil_calibrated_count"] == receipt["ivil_probes_count"]
    assert receipt["ivil_calibration_passed"] is True
    assert receipt["gauntlet_selfcheck_passed"] is True
    assert receipt["gauntlet_ivil_v3_calibrated"] is True
    assert receipt["overall_qualified"] is True
    assert isinstance(receipt["qualification_sha256"], str) and len(receipt["qualification_sha256"]) == 64

    # Plug real platform qualification receipt directly into GAUNTLET-OP3 Gate 7
    payload = _valid_op3_payload()
    payload["F4_unified"]["palantiri_level10_green"] = receipt["palantiri_level10_green"]
    payload["F4_unified"]["gauntlet_ivil_v3_calibrated"] = receipt["gauntlet_ivil_v3_calibrated"]
    sc = score_gauntlet_op3(payload)
    assert sc["gates"]["OP3_G7_unified_persistence_and_platform"]["passed"] is True
    assert sc["passed_gates"] == 7


def test_first_principles_manifesto_documents_all_preregistered_gates() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    doc_path = repo_root / "docs" / "PROMETHEUS" / "OPTIMUS3_FIRST_PRINCIPLES.md"
    assert doc_path.is_file()
    text = doc_path.read_text(encoding="utf-8")
    assert OP3_PROTOCOL_ID in text
    assert OP3_ARCH_NAME in text
    assert OP3_MODEL_NAME in text
    for gid in OP3_GATE_IDS:
        assert gid in text, f"Missing preregistered gate {gid} in OPTIMUS3_FIRST_PRINCIPLES.md"
