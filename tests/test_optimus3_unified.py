"""Integration tests for unified `PrometheusMind`, `teach_optimus3`, and RTX 4050 adapter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from experiments.optimus3 import OP3_ARCH_NAME, OP3_MODEL_NAME
from experiments.optimus3.gauntlet_op3 import score_gauntlet_op3
from experiments.optimus3.prometheus_mind import (
    PrometheusMind,
    verify_cold_restart_persistence,
)
from experiments.optimus3.run_optimus3_rtx4050 import build_gauntlet_input


def test_prometheus_mind_cold_restart_exact_match_and_tamper_reject(tmp_path: Path) -> None:
    brain_dir = tmp_path / "brain_ok"
    res = verify_cold_restart_persistence(torch.device("cpu"), brain_dir, seed=701)
    assert res["cold_restart_exact_match"] is True
    assert res["dag_max_diff"] < 1e-6
    assert res["epistemic_q_max_diff"] < 1e-6
    assert res["epistemic_pred_max_diff"] < 1e-6
    assert res["code_policy_max_diff"] < 1e-6
    assert res["python_helper_outputs_match"] is True
    assert res["python_helper_outputs"] == [[4, 25], [], [16]]
    assert res["skill_registry_match"] is True
    assert res["persisted_skills_count"] >= 2

    # Tamper with weights.pt -> load_brain MUST fail closed on SHA-256 mismatch
    weights_path = brain_dir / "weights.pt"
    raw = bytearray(weights_path.read_bytes())
    raw[-1] ^= 0xFF
    weights_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PrometheusMind.load_brain(brain_dir, device="cpu")


def test_prometheus_mind_identity_and_status() -> None:
    mind = PrometheusMind(device="cpu", seed=17)
    assert mind.MODEL_NAME == OP3_MODEL_NAME == "Optimus-3"
    assert mind.ARCH_NAME == OP3_ARCH_NAME == "PrometheusMind"
    st = mind.status()
    assert st["latent_active_slots"] == 8
    assert st["python_helpers_count"] == 0


def test_teach_optimus3_demo_cli(tmp_path: Path) -> None:
    brain_dir = tmp_path / "teach_demo_brain"
    proc = subprocess.run(
        [sys.executable, "-m", "tools.teach_optimus3", "--brain", str(brain_dir), "--demo", "--device", "cpu"],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "demo"
    assert payload["python_synthesis"]["solved_hidden"] is True
    assert payload["python_debug"]["solved_hidden"] is True
    assert payload["reloaded_status"]["python_helpers_count"] >= 1
    assert (brain_dir / "manifest.json").is_file()
    assert (brain_dir / "weights.pt").is_file()


def test_run_optimus3_rtx4050_gauntlet_adapter_contract() -> None:
    f1 = {
        "arms": {
            "prometheus_wake_sleep": {"gen2_unseen_solve_rate": 0.90},
            "ablation_no_sleep_fixed_prims": {"gen2_unseen_solve_rate": 0.10},
            "ablation_blind_with_sleep": {"gen2_unseen_solve_rate": 0.60},
        },
        "max_expand_preservation_diff": 0.0,
        "zero_discrete_tables_verified": True,
        "multilevel_causal_prop_acc": 1.0,
        "multilevel_unrelated_collateral": 0.0,
        "local_override_acc": 1.0,
        "local_override_parent_keep": 1.0,
    }
    f2 = {
        "eig_k3_clean_mean": 0.88,
        "random_k3_clean_mean": 0.65,
        "passive_k3_clean_mean": 0.30,
        "unknown_noise_eig_mean": 0.85,
        "unknown_noise_fixed_eps_mean": 0.78,
        "requery_rate_noisy_vs_clean": {"noisy_25pct": 0.25, "clean_0pct": 0.0},
        "adaptive_regen_exact_rate": 0.92,
        "random_regen_exact_rate": 0.70,
        "adaptive_noregen_exact_rate": 0.80,
        "parity_reserved_acc_adaptive_vs_random": {"adaptive": 0.95, "random": 0.94},
        "regime_separation_gap": 0.60,
        "utility_regret_vs_always_revise": {"policy_regret": 0.02, "always_revise_regret": 0.25},
    }
    f3 = {
        "c1_hidden_pass_rate": 1.0,
        "c2_hidden_pass_rate": 0.92,
        "c3_debug_hidden_pass_rate": 1.0,
        "c3_blind_debug_hidden_pass_rate": 0.44,
        "sandbox_security_blocks_verified": True,
        "c4_transfer_with_library_pass_rate": 0.83,
        "c4_no_library_control_pass_rate": 0.25,
        "retention_c1_c2_after_c4": 1.0,
    }
    cold = {"cold_restart_exact_match": True}
    plat = {"palantiri_level10_green": True, "gauntlet_ivil_v3_calibrated": True}
    sc = score_gauntlet_op3(build_gauntlet_input(f1, f2, f3, cold, plat))
    assert sc["passed_gates"] == 7 and sc["total_gates"] == 7
    assert sc["overall_verdict"] == "PROMOTE"
