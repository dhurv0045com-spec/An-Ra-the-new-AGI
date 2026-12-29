"""Live RTX 4050 multi-seed proof runner for ANRQ · Optimus-3 (`PrometheusMind`).

Runs all 4 faculties sequentially under a hard 55% VRAM cap on `cuda:0`:
  - `F1_wake_sleep`: 3-seed neural-guided Wake-Sleep program invention + 3-level live Causal DAG
  - `F2_epistemic`:  3-seed unknown-noise EIG rematch (G3), DIA-34B regeneration, & noise-vs-drift
  - `F3_code_mind`:  3-seed sandboxed Python AST synthesis, self-debugging, & library transfer
  - `F4_unified`:    exact cold-restart persistence check + Palantiri L10 & GAUNTLET IVIL v3.0.0

Scores all 7 preregistered fail-closed gates via `score_gauntlet_op3` and writes
`Experiment Result/PROMETHEUS/OPTIMUS3_PROOF.json`.
"""

from __future__ import annotations

import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.optimus3 import (
    OP3_ARCH_NAME,
    OP3_BRANCH,
    OP3_MODEL_NAME,
    OP3_PROTOCOL_ID,
)
from experiments.optimus3.code_mind import evaluate_code_mind_benchmark
from experiments.optimus3.epistemic_agent import evaluate_epistemic_benchmark
from experiments.optimus3.gauntlet_op3 import run_platform_qualification, score_gauntlet_op3
from experiments.optimus3.prometheus_mind import verify_cold_restart_persistence
from experiments.optimus3.wake_sleep_core import evaluate_wake_sleep_benchmark

SEEDS = [701, 727, 751]


def _reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def build_gauntlet_input(
    f1_raw: dict[str, Any],
    f2_raw: dict[str, Any],
    f3_raw: dict[str, Any],
    cold_raw: dict[str, Any],
    plat_raw: dict[str, Any],
) -> dict[str, Any]:
    """Flatten raw faculty benchmark dicts into the exact schema required by `score_gauntlet_op3`."""
    arms = f1_raw["arms"]
    req = f2_raw["requery_rate_noisy_vs_clean"]
    par = f2_raw["parity_reserved_acc_adaptive_vs_random"]
    reg = f2_raw["utility_regret_vs_always_revise"]

    return {
        "F1_wake_sleep": {
            "gen2_unseen_solve_rate": arms["prometheus_wake_sleep"]["gen2_unseen_solve_rate"],
            "no_sleep_gen2_unseen_solve_rate": arms["ablation_no_sleep_fixed_prims"]["gen2_unseen_solve_rate"],
            "blind_with_sleep_gen2_unseen_solve_rate": arms["ablation_blind_with_sleep"]["gen2_unseen_solve_rate"],
            "max_expand_preservation_diff": f1_raw["max_expand_preservation_diff"],
            "zero_discrete_tables_verified": f1_raw["zero_discrete_tables_verified"],
            "multilevel_causal_prop_acc": f1_raw["multilevel_causal_prop_acc"],
            "multilevel_unrelated_collateral": f1_raw["multilevel_unrelated_collateral"],
            "local_override_acc": f1_raw["local_override_acc"],
            "local_override_parent_keep": f1_raw["local_override_parent_keep"],
        },
        "F2_epistemic": {
            "eig_k3_clean_mean": f2_raw["eig_k3_clean_mean"],
            "random_k3_clean_mean": f2_raw["random_k3_clean_mean"],
            "passive_k3_clean_mean": f2_raw["passive_k3_clean_mean"],
            "unknown_noise_eig_mean": f2_raw["unknown_noise_eig_mean"],
            "unknown_noise_fixed_eps_mean": f2_raw["unknown_noise_fixed_eps_mean"],
            "requery_rate_noisy": req["noisy_25pct"],
            "requery_rate_clean": req["clean_0pct"],
            "adaptive_regen_exact_rate": f2_raw["adaptive_regen_exact_rate"],
            "random_regen_exact_rate": f2_raw["random_regen_exact_rate"],
            "adaptive_noregen_exact_rate": f2_raw["adaptive_noregen_exact_rate"],
            "parity_reserved_acc_adaptive": par["adaptive"],
            "parity_reserved_acc_random": par["random"],
            "regime_separation_gap": f2_raw["regime_separation_gap"],
            "utility_regret": reg["policy_regret"],
            "always_revise_regret": reg["always_revise_regret"],
        },
        "F3_code_mind": {
            "c1_hidden_pass_rate": f3_raw["c1_hidden_pass_rate"],
            "c2_hidden_pass_rate": f3_raw["c2_hidden_pass_rate"],
            "c3_debug_hidden_pass_rate": f3_raw["c3_debug_hidden_pass_rate"],
            "c3_blind_debug_hidden_pass_rate": f3_raw["c3_blind_debug_hidden_pass_rate"],
            "sandbox_security_blocks_verified": f3_raw["sandbox_security_blocks_verified"],
            "c4_transfer_with_library_pass_rate": f3_raw["c4_transfer_with_library_pass_rate"],
            "c4_no_library_control_pass_rate": f3_raw["c4_no_library_control_pass_rate"],
            "retention_c1_c2_after_c4": f3_raw["retention_c1_c2_after_c4"],
        },
        "F4_unified": {
            "cold_restart_exact_match": cold_raw["cold_restart_exact_match"],
            "palantiri_level10_green": plat_raw["palantiri_level10_green"],
            "gauntlet_ivil_v3_calibrated": plat_raw["gauntlet_ivil_v3_calibrated"],
        },
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 4050 required for Optimus-3 GPU proof!")
    torch.cuda.set_per_process_memory_fraction(0.55)
    dev = torch.device("cuda:0")
    t0 = time.monotonic()
    peaks: dict[str, float] = {}
    timings: dict[str, float] = {}

    print(
        f"[OPTIMUS-3/PROMETHEUS] Model={OP3_MODEL_NAME} ({OP3_ARCH_NAME}) | "
        f"Device={torch.cuda.get_device_name(0)} | VRAM_cap=55% | torch={torch.__version__}",
        flush=True,
    )

    # F1: Wake-Sleep Compositional Program Invention + 3-Level Live Causal DAG
    print("\n=== F1: Wake-Sleep Program Invention + 3-Level Live Causal DAG ===", flush=True)
    _reset_gpu()
    tf = time.monotonic()
    f1_raw = evaluate_wake_sleep_benchmark(SEEDS, dev, budget=384)
    timings["F1_wake_sleep"] = round(time.monotonic() - tf, 2)
    peaks["F1_wake_sleep"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    print(
        f"  gen2={f1_raw['arms']['prometheus_wake_sleep']['gen2_unseen_solve_rate']:.3f} "
        f"no_sleep={f1_raw['arms']['ablation_no_sleep_fixed_prims']['gen2_unseen_solve_rate']:.3f} "
        f"blind_sleep={f1_raw['arms']['ablation_blind_with_sleep']['gen2_unseen_solve_rate']:.3f} | "
        f"prop={f1_raw['multilevel_causal_prop_acc']:.3f} col={f1_raw['multilevel_unrelated_collateral']:.4f} | "
        f"{timings['F1_wake_sleep']}s {peaks['F1_wake_sleep']}MB",
        flush=True,
    )

    # F2: Epistemic Unknown-Noise EIG + DIA-34B Regen + Noise-vs-Drift Separation
    print("\n=== F2: Epistemic Noise/Drift Active Learning (E1 + E2 + E3) ===", flush=True)
    _reset_gpu()
    tf = time.monotonic()
    f2_raw = evaluate_epistemic_benchmark(SEEDS, dev)
    timings["F2_epistemic"] = round(time.monotonic() - tf, 2)
    peaks["F2_epistemic"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    print(
        f"  E1: eig={f2_raw['eig_k3_clean_mean']:.3f} rnd={f2_raw['random_k3_clean_mean']:.3f} "
        f"pas={f2_raw['passive_k3_clean_mean']:.3f} margin={f2_raw['eig_k3_margin_vs_random']:+.3f} "
        f"unk={f2_raw['unknown_noise_eig_mean']:.3f} vs fix={f2_raw['unknown_noise_fixed_eps_mean']:.3f} | "
        f"req 25%/0%={f2_raw['requery_rate_noisy_vs_clean']['noisy_25pct']:.3f}/{f2_raw['requery_rate_noisy_vs_clean']['clean_0pct']:.3f}",
        flush=True,
    )
    print(
        f"  E2: ad_reg={f2_raw['adaptive_regen_exact_rate']:.3f} rn_reg={f2_raw['random_regen_exact_rate']:.3f} "
        f"noreg={f2_raw['adaptive_noregen_exact_rate']:.3f} "
        f"parity_d={f2_raw['parity_reserved_acc_adaptive_vs_random']['delta_pp']:+.2f}pp | "
        f"E3: sep={f2_raw['regime_separation_gap']:.3f} "
        f"regret={f2_raw['utility_regret_vs_always_revise']['policy_regret']:.4f} "
        f"vs {f2_raw['utility_regret_vs_always_revise']['always_revise_regret']:.4f} | "
        f"{timings['F2_epistemic']}s {peaks['F2_epistemic']}MB",
        flush=True,
    )

    # F3: Real Sandboxed Python AST Synthesis, Traceback Self-Debug & Library Transfer
    print("\n=== F3: Executable Python Code-Mind (C1..C4) ===", flush=True)
    _reset_gpu()
    tf = time.monotonic()
    f3_raw = evaluate_code_mind_benchmark(SEEDS, dev)
    timings["F3_code_mind"] = round(time.monotonic() - tf, 2)
    peaks["F3_code_mind"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    print(
        f"  C1={f3_raw['c1_hidden_pass_rate']:.3f} C2={f3_raw['c2_hidden_pass_rate']:.3f} "
        f"C3={f3_raw['c3_debug_hidden_pass_rate']:.3f}(blind={f3_raw['c3_blind_debug_hidden_pass_rate']:.3f}) "
        f"C4={f3_raw['c4_transfer_with_library_pass_rate']:.3f}(nolib={f3_raw['c4_no_library_control_pass_rate']:.3f}) "
        f"ret={f3_raw['retention_c1_c2_after_c4']:.3f} drift={f3_raw['max_logit_drift_c1_c2']:.2e} | "
        f"{timings['F3_code_mind']}s {peaks['F3_code_mind']}MB",
        flush=True,
    )

    # F4: Cold-Restart Persistence + Palantiri Level 10 & GAUNTLET IVIL v3.0.0 Qualification
    print("\n=== F4: Unified Cold-Restart Persistence & Platform Qualification ===", flush=True)
    _reset_gpu()
    tf = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="op3_cold_restart_") as tmp_dir:
        cold_raw = verify_cold_restart_persistence(dev, tmp_dir, seed=SEEDS[0])
    plat_raw = run_platform_qualification()
    timings["F4_unified"] = round(time.monotonic() - tf, 2)
    peaks["F4_unified"] = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    print(
        f"  cold_exact={cold_raw['cold_restart_exact_match']} "
        f"palantiri_L10={plat_raw['palantiri_level10_green']}({plat_raw['level10_shields_passed']}/{plat_raw['level10_shields_total']}) "
        f"ivil_v3={plat_raw['gauntlet_ivil_v3_calibrated']}({plat_raw['ivil_probes_count']} probes) | "
        f"{timings['F4_unified']}s {peaks['F4_unified']}MB",
        flush=True,
    )

    gauntlet_in = build_gauntlet_input(f1_raw, f2_raw, f3_raw, cold_raw, plat_raw)
    scorecard = score_gauntlet_op3(gauntlet_in)

    out = {
        "protocol_id": OP3_PROTOCOL_ID,
        "model_name": OP3_MODEL_NAME,
        "arch_name": OP3_ARCH_NAME,
        "branch": OP3_BRANCH,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "seeds": SEEDS,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "timings_by_faculty_s": timings,
        "peak_vram_mb": max(peaks.values()),
        "peak_vram_by_faculty_mb": peaks,
        "gauntlet_op3": scorecard,
        "gauntlet_input": gauntlet_in,
        "faculties": {
            "F1_wake_sleep": f1_raw,
            "F2_epistemic": f2_raw,
            "F3_code_mind": f3_raw,
            "F4_unified": {
                "cold_restart": cold_raw,
                "platform_qualification": plat_raw,
            },
        },
    }
    out_path = REPO_ROOT / "Experiment Result" / "PROMETHEUS" / "OPTIMUS3_PROOF.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"\n[OPTIMUS-3/PROMETHEUS] Done in {out['elapsed_s']}s | peak_vram={out['peak_vram_mb']}MB | "
        f"Saved -> {out_path}",
        flush=True,
    )
    print(
        f"[OPTIMUS-3/PROMETHEUS] Passed {scorecard['passed_gates']}/{scorecard['total_gates']} gates: "
        + json.dumps({k: v["verdict"] for k, v in scorecard["gates"].items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
