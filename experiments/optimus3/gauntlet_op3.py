"""GAUNTLET-OP3 evaluator & Palantiri L10 / GAUNTLET IVIL v3.0.0 qualification bridge.

Implements:
  1. `score_gauntlet_op3(results)` — 7 strict, preregistered, fail-closed gates
     (`OP3_G1` through `OP3_G7`) with deterministic SHA-256 provenance digest
     (`gauntlet_op3_sha256`).
  2. `run_platform_qualification()` — live, read-only, in-process verification of
     Palantiri Level 10 (`planthir_doctor`, 20/20 scientific shields),
     GAUNTLET IVIL v3.0.0 (`discover_ivil_probes` + `calibrate_ivil`, 36/36 probes),
     and core GAUNTLET public instrument `selfcheck()`.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import random
from typing import Any

import torch

from experiments.optimus3 import (
    OP3_ARCH_NAME,
    OP3_BRANCH,
    OP3_MODEL_NAME,
    OP3_PROTOCOL_ID,
)

GAUNTLET_OP3_SCHEMA = "anra-optimus3-gauntlet-op3-v1"
PLATFORM_QUALIFICATION_SCHEMA = "anra-optimus3-platform-qualification-v1"

# Tiny IEEE-754 rounding guard applied ONLY to inclusive thresholds (>= / <=),
# never to strict inequalities (< / >), so exact rational differences like
# 17/20 - 9/20 = 0.40 are never falsely rejected by 1-ULP binary drift.
_FLOAT_EPS = 1e-12

OP3_GATE_IDS: tuple[str, ...] = (
    "OP3_G1_wake_sleep_invention",
    "OP3_G2_multilevel_causal_dag",
    "OP3_G3_noisy_unknown_active",
    "OP3_G4_dia34b_regen_and_drift",
    "OP3_G5_python_code_synthesis_and_debug",
    "OP3_G6_python_continual_transfer",
    "OP3_G7_unified_persistence_and_platform",
)

PREREGISTERED_OP3_GATES: dict[str, dict[str, Any]] = {
    "OP3_G1_wake_sleep_invention": {
        "faculty_section": "F1_wake_sleep",
        "criteria": [
            "gen2_unseen_solve_rate >= 0.75",
            "(gen2_unseen_solve_rate - no_sleep_gen2_unseen_solve_rate) >= 0.40",
            "gen2_unseen_solve_rate >= blind_with_sleep_gen2_unseen_solve_rate + 0.10",
            "0.0 <= max_expand_preservation_diff < 1e-4",
            "zero_discrete_tables_verified == True",
        ],
    },
    "OP3_G2_multilevel_causal_dag": {
        "faculty_section": "F1_wake_sleep",
        "criteria": [
            "multilevel_causal_prop_acc >= 0.95",
            "multilevel_unrelated_collateral <= 0.01",
            "local_override_acc >= 0.95",
            "local_override_parent_keep >= 0.99",
        ],
    },
    "OP3_G3_noisy_unknown_active": {
        "faculty_section": "F2_epistemic",
        "criteria": [
            "(eig_k3_clean_mean - random_k3_clean_mean) >= 0.15",
            "(eig_k3_clean_mean - passive_k3_clean_mean) >= 0.25",
            "unknown_noise_eig_mean >= unknown_noise_fixed_eps_mean + 0.02",
            "requery_rate_noisy > requery_rate_clean",
        ],
    },
    "OP3_G4_dia34b_regen_and_drift": {
        "faculty_section": "F2_epistemic",
        "criteria": [
            "adaptive_regen_exact_rate >= random_regen_exact_rate + 0.12",
            "adaptive_regen_exact_rate >= adaptive_noregen_exact_rate + 0.05",
            "parity_reserved_acc_adaptive >= parity_reserved_acc_random - 0.02",
            "regime_separation_gap >= 0.35",
            "utility_regret < always_revise_regret",
        ],
    },
    "OP3_G5_python_code_synthesis_and_debug": {
        "faculty_section": "F3_code_mind",
        "criteria": [
            "c1_hidden_pass_rate >= 0.90",
            "c2_hidden_pass_rate >= 0.85",
            "c3_debug_hidden_pass_rate >= 0.80",
            "c3_debug_hidden_pass_rate >= c3_blind_debug_hidden_pass_rate + 0.10",
            "sandbox_security_blocks_verified == True",
        ],
    },
    "OP3_G6_python_continual_transfer": {
        "faculty_section": "F3_code_mind",
        "criteria": [
            "c4_transfer_with_library_pass_rate >= 0.75",
            "(c4_transfer_with_library_pass_rate - c4_no_library_control_pass_rate) >= 0.25",
            "retention_c1_c2_after_c4 >= 0.98",
        ],
    },
    "OP3_G7_unified_persistence_and_platform": {
        "faculty_section": "F4_unified",
        "criteria": [
            "cold_restart_exact_match == True",
            "palantiri_level10_green == True",
            "gauntlet_ivil_v3_calibrated == True",
        ],
    },
}


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _section(results: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    if not isinstance(results, Mapping):
        return None
    sec = results.get(key)
    return sec if isinstance(sec, Mapping) else None


def _extract_finite_float(
    sec: Mapping[str, Any] | None,
    key: str,
    invalid: list[str],
) -> float | None:
    if sec is None or key not in sec:
        invalid.append(key)
        return None
    val = sec[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        invalid.append(key)
        return None
    fval = float(val)
    if not math.isfinite(fval):
        invalid.append(key)
        return None
    return fval


def _extract_rate(
    sec: Mapping[str, Any] | None,
    key: str,
    invalid: list[str],
) -> float | None:
    fval = _extract_finite_float(sec, key, invalid)
    if fval is None:
        return None
    if fval < -_FLOAT_EPS or fval > 1.0 + _FLOAT_EPS:
        invalid.append(key)
        return None
    return fval


def _extract_nonneg_float(
    sec: Mapping[str, Any] | None,
    key: str,
    invalid: list[str],
) -> float | None:
    fval = _extract_finite_float(sec, key, invalid)
    if fval is None:
        return None
    if fval < 0.0:
        invalid.append(key)
        return None
    return fval


def _extract_strict_bool(
    sec: Mapping[str, Any] | None,
    key: str,
    invalid: list[str],
) -> bool | None:
    if sec is None or key not in sec:
        invalid.append(key)
        return None
    val = sec[key]
    if not isinstance(val, bool):
        invalid.append(key)
        return None
    return val


def _build_gate_record(
    *,
    faculty_section: str,
    checks: dict[str, bool],
    invalid_keys: list[str],
) -> dict[str, Any]:
    dedup_invalid = sorted(set(invalid_keys))
    passed = bool(checks) and all(checks.values()) and not dedup_invalid
    failed = [k for k, ok in checks.items() if not ok]
    return {
        "verdict": "PROMOTE" if passed else "HOLD_OR_REJECT",
        "passed": passed,
        "faculty_section": faculty_section,
        "checks": checks,
        "failed_checks": failed,
        "missing_or_invalid_keys": dedup_invalid,
    }


def score_gauntlet_op3(results: dict[str, Any]) -> dict[str, Any]:
    """Score Optimus-3 (`PrometheusMind`) against the 7 preregistered GAUNTLET-OP3 gates.

    Fail-closed semantics:
      - Missing sections, missing keys, non-finite floats (NaN/Inf), out-of-range rates,
        or non-boolean verification flags all evaluate to `HOLD_OR_REJECT`.
      - Produces a deterministic SHA-256 provenance digest (`gauntlet_op3_sha256`).
    """
    f1 = _section(results, "F1_wake_sleep")
    f2 = _section(results, "F2_epistemic")
    f3 = _section(results, "F3_code_mind")
    f4 = _section(results, "F4_unified")

    # --- OP3_G1: Wake-Sleep Program Invention ---
    g1_inv: list[str] = []
    gen2 = _extract_rate(f1, "gen2_unseen_solve_rate", g1_inv)
    no_sleep = _extract_rate(f1, "no_sleep_gen2_unseen_solve_rate", g1_inv)
    blind_sleep = _extract_rate(f1, "blind_with_sleep_gen2_unseen_solve_rate", g1_inv)
    pres_diff = _extract_nonneg_float(f1, "max_expand_preservation_diff", g1_inv)
    zero_tables = _extract_strict_bool(f1, "zero_discrete_tables_verified", g1_inv)

    g1_checks = {
        "gen2_unseen_solve_rate_ge_0_75": bool(gen2 is not None and gen2 + _FLOAT_EPS >= 0.75),
        "sleep_advantage_over_no_sleep_ge_0_40": bool(
            gen2 is not None and no_sleep is not None and (gen2 - no_sleep) + _FLOAT_EPS >= 0.40
        ),
        "neural_guide_beats_blind_with_sleep_by_0_10": bool(
            gen2 is not None and blind_sleep is not None and gen2 + _FLOAT_EPS >= blind_sleep + 0.10
        ),
        "max_expand_preservation_diff_lt_1e_4": bool(pres_diff is not None and pres_diff < 1e-4),
        "zero_discrete_tables_verified": bool(zero_tables is True),
    }

    # --- OP3_G2: Multi-Level Live Causal DAG ---
    g2_inv: list[str] = []
    prop_acc = _extract_rate(f1, "multilevel_causal_prop_acc", g2_inv)
    col_rate = _extract_rate(f1, "multilevel_unrelated_collateral", g2_inv)
    loc_acc = _extract_rate(f1, "local_override_acc", g2_inv)
    loc_keep = _extract_rate(f1, "local_override_parent_keep", g2_inv)

    g2_checks = {
        "multilevel_causal_prop_acc_ge_0_95": bool(prop_acc is not None and prop_acc + _FLOAT_EPS >= 0.95),
        "multilevel_unrelated_collateral_le_0_01": bool(col_rate is not None and col_rate <= 0.01 + _FLOAT_EPS),
        "local_override_acc_ge_0_95": bool(loc_acc is not None and loc_acc + _FLOAT_EPS >= 0.95),
        "local_override_parent_keep_ge_0_99": bool(loc_keep is not None and loc_keep + _FLOAT_EPS >= 0.99),
    }

    # --- OP3_G3: Noisy Unknown-Rate Active Teacher (Direct Rematch of Optimus-2 G3) ---
    g3_inv: list[str] = []
    eig_k3 = _extract_rate(f2, "eig_k3_clean_mean", g3_inv)
    rnd_k3 = _extract_rate(f2, "random_k3_clean_mean", g3_inv)
    pas_k3 = _extract_rate(f2, "passive_k3_clean_mean", g3_inv)
    unk_eig = _extract_rate(f2, "unknown_noise_eig_mean", g3_inv)
    unk_fix = _extract_rate(f2, "unknown_noise_fixed_eps_mean", g3_inv)
    rq_noisy = _extract_nonneg_float(f2, "requery_rate_noisy", g3_inv)
    rq_clean = _extract_nonneg_float(f2, "requery_rate_clean", g3_inv)

    g3_checks = {
        "eig_minus_random_k3_ge_0_15": bool(
            eig_k3 is not None and rnd_k3 is not None and (eig_k3 - rnd_k3) + _FLOAT_EPS >= 0.15
        ),
        "eig_minus_passive_k3_ge_0_25": bool(
            eig_k3 is not None and pas_k3 is not None and (eig_k3 - pas_k3) + _FLOAT_EPS >= 0.25
        ),
        "unknown_noise_eig_beats_fixed_eps_by_0_02": bool(
            unk_eig is not None and unk_fix is not None and unk_eig + _FLOAT_EPS >= unk_fix + 0.02
        ),
        "requery_rate_noisy_gt_requery_rate_clean": bool(
            rq_noisy is not None and rq_clean is not None and rq_noisy > rq_clean
        ),
    }

    # --- OP3_G4: DIA-34B Mid-Budget Rival Regeneration & Noise-vs-Drift Separation ---
    g4_inv: list[str] = []
    ad_reg = _extract_rate(f2, "adaptive_regen_exact_rate", g4_inv)
    rn_reg = _extract_rate(f2, "random_regen_exact_rate", g4_inv)
    ad_noreg = _extract_rate(f2, "adaptive_noregen_exact_rate", g4_inv)
    par_ad = _extract_rate(f2, "parity_reserved_acc_adaptive", g4_inv)
    par_rn = _extract_rate(f2, "parity_reserved_acc_random", g4_inv)
    sep_gap = _extract_finite_float(f2, "regime_separation_gap", g4_inv)
    u_regret = _extract_finite_float(f2, "utility_regret", g4_inv)
    rev_regret = _extract_finite_float(f2, "always_revise_regret", g4_inv)

    g4_checks = {
        "adaptive_regen_beats_random_regen_by_0_12": bool(
            ad_reg is not None and rn_reg is not None and ad_reg + _FLOAT_EPS >= rn_reg + 0.12
        ),
        "adaptive_regen_beats_noregen_by_0_05": bool(
            ad_reg is not None and ad_noreg is not None and ad_reg + _FLOAT_EPS >= ad_noreg + 0.05
        ),
        "parity_reserved_guard_within_0_02": bool(
            par_ad is not None and par_rn is not None and par_ad + _FLOAT_EPS >= par_rn - 0.02
        ),
        "regime_separation_gap_ge_0_35": bool(sep_gap is not None and sep_gap + _FLOAT_EPS >= 0.35),
        "utility_regret_lt_always_revise_regret": bool(
            u_regret is not None
            and rev_regret is not None
            and u_regret >= -1e-9
            and rev_regret >= -1e-9
            and u_regret < rev_regret
        ),
    }

    # --- OP3_G5: Executable Python AST Synthesis & Traceback Self-Debugging ---
    g5_inv: list[str] = []
    c1_pass = _extract_rate(f3, "c1_hidden_pass_rate", g5_inv)
    c2_pass = _extract_rate(f3, "c2_hidden_pass_rate", g5_inv)
    c3_pass = _extract_rate(f3, "c3_debug_hidden_pass_rate", g5_inv)
    c3_blind = _extract_rate(f3, "c3_blind_debug_hidden_pass_rate", g5_inv)
    sandbox_ok = _extract_strict_bool(f3, "sandbox_security_blocks_verified", g5_inv)

    g5_checks = {
        "c1_hidden_pass_rate_ge_0_90": bool(c1_pass is not None and c1_pass + _FLOAT_EPS >= 0.90),
        "c2_hidden_pass_rate_ge_0_85": bool(c2_pass is not None and c2_pass + _FLOAT_EPS >= 0.85),
        "c3_debug_hidden_pass_rate_ge_0_80": bool(c3_pass is not None and c3_pass + _FLOAT_EPS >= 0.80),
        "c3_debug_beats_blind_debug_by_0_10": bool(
            c3_pass is not None and c3_blind is not None and c3_pass + _FLOAT_EPS >= c3_blind + 0.10
        ),
        "sandbox_security_blocks_verified": bool(sandbox_ok is True),
    }

    # --- OP3_G6: Python Continual Library Accumulation & Retention ---
    g6_inv: list[str] = []
    c4_lib = _extract_rate(f3, "c4_transfer_with_library_pass_rate", g6_inv)
    c4_ctrl = _extract_rate(f3, "c4_no_library_control_pass_rate", g6_inv)
    ret_c1_c2 = _extract_rate(f3, "retention_c1_c2_after_c4", g6_inv)

    g6_checks = {
        "c4_transfer_with_library_pass_rate_ge_0_75": bool(c4_lib is not None and c4_lib + _FLOAT_EPS >= 0.75),
        "c4_library_advantage_over_control_ge_0_25": bool(
            c4_lib is not None and c4_ctrl is not None and (c4_lib - c4_ctrl) + _FLOAT_EPS >= 0.25
        ),
        "retention_c1_c2_after_c4_ge_0_98": bool(ret_c1_c2 is not None and ret_c1_c2 + _FLOAT_EPS >= 0.98),
    }

    # --- OP3_G7: Unified Cold-Restart Persistence & Platform Qualification ---
    g7_inv: list[str] = []
    cold_ok = _extract_strict_bool(f4, "cold_restart_exact_match", g7_inv)
    pal_ok = _extract_strict_bool(f4, "palantiri_level10_green", g7_inv)
    ivil_ok = _extract_strict_bool(f4, "gauntlet_ivil_v3_calibrated", g7_inv)

    g7_checks = {
        "cold_restart_exact_match": bool(cold_ok is True),
        "palantiri_level10_green": bool(pal_ok is True),
        "gauntlet_ivil_v3_calibrated": bool(ivil_ok is True),
    }

    gates = {
        "OP3_G1_wake_sleep_invention": _build_gate_record(
            faculty_section="F1_wake_sleep", checks=g1_checks, invalid_keys=g1_inv
        ),
        "OP3_G2_multilevel_causal_dag": _build_gate_record(
            faculty_section="F1_wake_sleep", checks=g2_checks, invalid_keys=g2_inv
        ),
        "OP3_G3_noisy_unknown_active": _build_gate_record(
            faculty_section="F2_epistemic", checks=g3_checks, invalid_keys=g3_inv
        ),
        "OP3_G4_dia34b_regen_and_drift": _build_gate_record(
            faculty_section="F2_epistemic", checks=g4_checks, invalid_keys=g4_inv
        ),
        "OP3_G5_python_code_synthesis_and_debug": _build_gate_record(
            faculty_section="F3_code_mind", checks=g5_checks, invalid_keys=g5_inv
        ),
        "OP3_G6_python_continual_transfer": _build_gate_record(
            faculty_section="F3_code_mind", checks=g6_checks, invalid_keys=g6_inv
        ),
        "OP3_G7_unified_persistence_and_platform": _build_gate_record(
            faculty_section="F4_unified", checks=g7_checks, invalid_keys=g7_inv
        ),
    }

    passed_gates = sum(1 for g in gates.values() if g["passed"])
    total_gates = len(gates)
    all_passed = passed_gates == total_gates

    payload: dict[str, Any] = {
        "schema": GAUNTLET_OP3_SCHEMA,
        "protocol_id": OP3_PROTOCOL_ID,
        "branch": OP3_BRANCH,
        "model_name": OP3_MODEL_NAME,
        "arch_name": OP3_ARCH_NAME,
        "passed_gates": passed_gates,
        "total_gates": total_gates,
        "all_gates_passed": all_passed,
        "overall_verdict": "PROMOTE" if all_passed else "HOLD_OR_REJECT",
        "gates": gates,
    }
    payload["gauntlet_op3_sha256"] = _canonical_sha256(payload)
    return payload


def run_platform_qualification() -> dict[str, Any]:
    """Run live, read-only Palantiri Level 10 and GAUNTLET IVIL v3.0.0 qualification in-process.

    Calls:
      - `anra_v5.planthir.agent_tools.planthir_doctor()` (includes consolidated 20-shield Level-10 suite)
      - `anra_v5.planthir.gauntlet_bridge.GauntletBridge.discover_ivil_probes()`
      - `anra_v5.planthir.gauntlet_bridge.GauntletBridge.calibrate_ivil()`
      - `gauntlet.selfcheck.selfcheck()`

    Preserves caller Python `random` and PyTorch CPU RNG states without touching CUDA,
    mutates zero workspace files, and returns a deterministic JSON receipt with SHA-256 digest.
    """
    from anra_v5.planthir.agent_tools import planthir_doctor
    from anra_v5.planthir.gauntlet_bridge import GauntletBridge
    from gauntlet.selfcheck import selfcheck as gauntlet_selfcheck

    py_rng_state = random.getstate()
    torch_rng_state = torch.random.get_rng_state()
    try:
        doctor = planthir_doctor()
        ivil_disc = GauntletBridge.discover_ivil_probes()
        ivil_cal = GauntletBridge.calibrate_ivil()
        sc = gauntlet_selfcheck()
    finally:
        random.setstate(py_rng_state)
        torch.random.set_rng_state(torch_rng_state)

    checks = doctor.get("checks") or {}
    l10_block = checks.get("level10_scientific_shield") or {}
    platform_level = int(doctor.get("platform_level", 0))
    level10_shields_passed = int(l10_block.get("passed_shields", 0))
    level10_shields_total = int(l10_block.get("total_shields", 0))
    palantiri_checks_passed = {
        str(k): bool(isinstance(v, Mapping) and v.get("passed") is True)
        for k, v in sorted(checks.items())
    }
    palantiri_failed_checks = [k for k, ok in palantiri_checks_passed.items() if not ok]
    palantiri_level10_green = bool(
        doctor.get("green_signal") is True
        and platform_level >= 10
        and l10_block.get("passed") is True
        and level10_shields_total >= 20
        and level10_shields_passed == level10_shields_total
    )

    ivil_version = str(ivil_disc.get("gauntlet_ivil_version", ""))
    ivil_probes_count = int(ivil_disc.get("total_probes", 0))
    ivil_calibrated_count = int(ivil_cal.get("calibrated_count", 0))
    ivil_cal_failures = list(ivil_cal.get("failures") or [])
    ivil_calibration_passed = bool(
        ivil_cal.get("passed") is True
        and ivil_probes_count >= 36
        and ivil_calibrated_count == ivil_probes_count
        and ivil_version.startswith("3.")
    )

    sc_failures = [str(x) for x in (sc.get("failures") or [])]
    gauntlet_selfcheck_passed = bool(sc.get("passed") is True and not sc_failures)
    sc_panels_summary: dict[str, dict[str, Any]] = {}
    for pname, pdoc in sorted((sc.get("panels") or {}).items()):
        controls = pdoc.get("controls") or {}
        sc_panels_summary[str(pname)] = {
            "task_sha256": str(pdoc.get("task_sha256", "")),
            "controls_count": len(controls),
            "all_replays_verified": all(bool(c.get("replay") is True) for c in controls.values()),
        }

    gauntlet_ivil_v3_calibrated = bool(ivil_calibration_passed and gauntlet_selfcheck_passed)

    receipt: dict[str, Any] = {
        "schema": PLATFORM_QUALIFICATION_SCHEMA,
        "protocol_id": OP3_PROTOCOL_ID,
        "branch": OP3_BRANCH,
        "model_name": OP3_MODEL_NAME,
        "arch_name": OP3_ARCH_NAME,
        "mutates_files": False,
        "palantiri_level10_green": palantiri_level10_green,
        "platform_level": platform_level,
        "palantiri_doctor_status": str(doctor.get("status", "UNKNOWN")),
        "level10_shields_passed": level10_shields_passed,
        "level10_shields_total": level10_shields_total,
        "palantiri_checks_passed": palantiri_checks_passed,
        "palantiri_failed_checks": palantiri_failed_checks,
        "gauntlet_ivil_version": ivil_version,
        "ivil_probes_count": ivil_probes_count,
        "ivil_calibrated_count": ivil_calibrated_count,
        "ivil_calibration_passed": ivil_calibration_passed,
        "ivil_calibration_failures": ivil_cal_failures,
        "gauntlet_scorer_version": str(sc.get("scorer", "")),
        "gauntlet_selfcheck_passed": gauntlet_selfcheck_passed,
        "gauntlet_selfcheck_failures": sc_failures,
        "gauntlet_selfcheck_panels": sc_panels_summary,
        "gauntlet_ivil_v3_calibrated": gauntlet_ivil_v3_calibrated,
        "overall_qualified": bool(palantiri_level10_green and gauntlet_ivil_v3_calibrated),
    }
    receipt["qualification_sha256"] = _canonical_sha256(receipt)
    return receipt


__all__ = [
    "GAUNTLET_OP3_SCHEMA",
    "OP3_GATE_IDS",
    "PLATFORM_QUALIFICATION_SCHEMA",
    "PREREGISTERED_OP3_GATES",
    "run_platform_qualification",
    "score_gauntlet_op3",
]
