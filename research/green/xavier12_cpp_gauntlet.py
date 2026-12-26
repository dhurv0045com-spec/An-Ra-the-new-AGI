"""Official GAUNTLET v4.0 Full Suite Runner for Pure C++20 Xavier 12 (`xavier12_cpp.dll`).

Runs:
  1. `python -m gauntlet selfcheck`
  2. `python -m gauntlet calibrate-v4` (28/28 tester calibration)
  3. Suite A — `numeric_readout` (Stage 0 -> Stage 1 before/after -> Stage 2 -> cold bundle)
  4. Suite B — `choice_scorer` (Stage 0 -> Stage 1 all applicable C01-C07, A03, I01-I03, E01-E02 -> Stage 2 -> cold bundle)
Writes a concise curated JSON receipt (keeping raw EVIDENCE.jsonl / .pt / .zip strictly outside Git).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge, run_level8_scientific_shield_suite

from .xavier12_cpp_bridge import (
    NativeConceptNetHandle,
    NativeXavier12Lib,
    Xavier12CppChoiceBridge,
    Xavier12CppSkillBridge,
    build_xavier12_cpp_choice_hooks,
)


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "0" * 40


def _extract_verdicts(res: dict) -> list[dict]:
    items = res.get("verdicts") or res.get("results") or []
    out = []
    for v in items:
        if not isinstance(v, dict):
            continue
        out.append(
            {
                "test_id": v.get("test_id"),
                "name": v.get("name"),
                "status": v.get("status"),
                "metric_name": v.get("metric_name"),
                "metric_value": v.get("metric_value"),
                "failure_code": v.get("failure_code"),
            }
        )
    return out


def _print_table(title: str, res: dict) -> None:
    print(f"\n=== {title} | counts={res.get('counts')} ===", flush=True)
    for row in _extract_verdicts(res):
        mv = row["metric_value"]
        mv_s = f"{mv:.4f}" if isinstance(mv, (int, float)) else str(mv)
        print(f"  {row['test_id']:4s} | {row['status']:14s} | {str(row['metric_name']):22s} = {mv_s}", flush=True)


def run_full_gauntlet(*, build_dir: Path, out_dir: Path) -> dict:
    build_dir = Path(build_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dll = build_dir / "xavier12_cpp.dll"
    if not dll.is_file():
        raise FileNotFoundError(f"Missing native DLL: {dll}")
    src_commit = _git_head()

    # 1. Selfcheck
    sc_proc = subprocess.run([sys.executable, "-B", "-m", "gauntlet", "selfcheck"], capture_output=True, text=True, check=True)
    sc_json = json.loads(sc_proc.stdout)
    assert sc_json.get("passed", False), f"gauntlet selfcheck failed: {sc_json}"
    print(f"[1/4] gauntlet selfcheck: PASS (panels={len(sc_json.get('panels', {}))})", flush=True)

    # 2. Calibrate-v4 (28/28)
    cal_proc = subprocess.run([sys.executable, "-B", "-m", "gauntlet", "calibrate-v4"], capture_output=True, text=True, check=True)
    cal_json = json.loads(cal_proc.stdout)
    assert cal_json.get("passed", False), f"gauntlet calibrate-v4 failed: {cal_json}"
    print(f"[2/4] gauntlet calibrate-v4: PASS ({cal_json.get('total_testers')}/28 calibrated)", flush=True)

    shields = run_level8_scientific_shield_suite()
    lib = NativeXavier12Lib(dll)
    print(f"[Palantiri] L8 shields: {shields['passed_shields']}/{shields['total_shields']} | C++ SIMD: {lib.simd_name}", flush=True)

    # Shared synthetic dataset for Stage 0 data/algorithm testers (D01-D04, L01-L03)
    g = torch.Generator().manual_seed(12901)
    gx_tr = torch.randn(256, 16, generator=g)
    gy_tr = (gx_tr[:, 0] + 0.65 * gx_tr[:, 1] * gx_tr[:, 2] > 0).long()
    gx_ev = torch.randn(128, 16, generator=g)
    gy_ev = (gx_ev[:, 0] + 0.65 * gx_ev[:, 1] * gx_ev[:, 2] > 0).long()
    g_data = {
        "train": [{"facts": v, "parent_id": f"train-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(gx_tr.tolist(), gy_tr.tolist()))],
        "eval": [{"facts": v, "parent_id": f"eval-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(gx_ev.tolist(), gy_ev.tolist()))],
    }

    # 3. Suite A — `numeric_readout` (native sensor contract)
    nat_num = NativeConceptNetHandle.create(lib, in_dim=16, h1=96, h2=48, out_dim=2, use_skip=True, seed=12001)
    num_init = Xavier12CppSkillBridge(nat_num).eval()
    adp_num_init = GauntletBridge.build_live_adapter(
        model_id="x12cpp_num_init", architecture_id="Xavier12CppSkill",
        module=num_init, io_contract="numeric_readout", device="cpu",
        predict_numeric_fn=num_init.numeric,
    )
    a_g0 = GauntletBridge.run_v4_stage0_preflight(
        adp_num_init, fail_fast=True, dataset=g_data, out_dir=out_dir / "numeric/stage0",
        loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
    )
    a_s1_b = GauntletBridge.run_v4_stage1_checkpoint(adp_num_init, out_dir=out_dir / "numeric/s1_before")

    nat_num.train_cls(gx_tr.numpy(), gy_tr.numpy(), steps=80, lr=5e-3, wd=0.015, seed=12001)
    num_trained = Xavier12CppSkillBridge(nat_num).eval()
    a_s1_a = GauntletBridge.run_v4_stage1_checkpoint(
        GauntletBridge.build_live_adapter(
            model_id="x12cpp_num_trained", architecture_id="Xavier12CppSkill",
            module=num_trained, io_contract="numeric_readout", device="cpu",
            predict_numeric_fn=num_trained.numeric,
        ),
        out_dir=out_dir / "numeric/s1_after",
    )
    a_s2 = GauntletBridge.run_v4_stage2_campaign([a_s1_b, a_s1_a], out_dir=out_dir / "numeric/stage2")

    num_ckpt = out_dir / "numeric_head.pt"
    torch.save({"cfg": num_trained.mirror.config(), "state_dict": num_trained.mirror.state_dict()}, num_ckpt)
    num_bundle = out_dir / "x12cpp_numeric_handoff.zip"
    GauntletBridge.export_v4_handoff_bundle(
        out_path=num_bundle, model_id="x12cpp_num_trained", architecture_id="Xavier12CppSkill",
        source_commit_sha=src_commit, checkpoint_path=num_ckpt, io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier12_cpp_bridge:load_xavier12_cpp_head",
        snapshot_files=[Path(__file__).with_name("xavier12_cpp_bridge.py"), Path(__file__).with_name("xavier12_core.py")],
    )
    a_cold = GauntletBridge.evaluate_v4_handoff_bundle(num_bundle, out_dir=out_dir / "numeric/cold", device="cpu")
    _print_table("Suite A (numeric_readout) — Stage 0", a_g0)
    _print_table("Suite A (numeric_readout) — Stage 1 After", a_s1_a)
    _print_table("Suite A (numeric_readout) — Cold Rescore", a_cold)

    # 4. Suite B — `choice_scorer` (full C01-C07 cognitive + A03 causal + I01-I03 + E01-E02!)
    nat_ch = NativeConceptNetHandle.create(lib, in_dim=16, h1=96, h2=48, out_dim=2, use_skip=True, seed=12002)
    nat_ch.train_cls(gx_tr.numpy(), gy_tr.numpy(), steps=80, lr=5e-3, wd=0.015, seed=12002)
    ch_bridge = Xavier12CppChoiceBridge(nat_ch).eval()
    ch_hooks = build_xavier12_cpp_choice_hooks(ch_bridge)
    adp_ch = GauntletBridge.build_live_adapter(
        model_id="x12cpp_choice_trained", architecture_id="Xavier12CppChoice",
        module=ch_hooks["module"], io_contract="choice_scorer", device="cpu",
        score_choices_fn=ch_hooks["score_choices_fn"],
        forward_logits_fn=ch_hooks["forward_logits_fn"],
        ablate_fn=ch_hooks["ablate_fn"],
        stopping_diag_fn=ch_hooks["stopping_diag_fn"],
    )
    b_g0 = GauntletBridge.run_v4_stage0_preflight(
        adp_ch, fail_fast=False, dataset=g_data, out_dir=out_dir / "choice/stage0",
        loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
    )
    b_s1 = GauntletBridge.run_v4_stage1_checkpoint(adp_ch, out_dir=out_dir / "choice/s1_live")
    b_s2 = GauntletBridge.run_v4_stage2_campaign([b_s1], out_dir=out_dir / "choice/stage2")

    ch_ckpt = out_dir / "choice_head.pt"
    torch.save(
        {
            "cfg": ch_bridge.mirror.config(),
            "state_dict": ch_bridge.mirror.state_dict(),
            "dll_path": str(dll),
        },
        ch_ckpt,
    )
    ch_bundle = out_dir / "x12cpp_choice_handoff.zip"
    GauntletBridge.export_v4_handoff_bundle(
        out_path=ch_bundle, model_id="x12cpp_choice_trained", architecture_id="Xavier12CppChoice",
        source_commit_sha=src_commit, checkpoint_path=ch_ckpt, io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier12_cpp_bridge:load_xavier12_cpp_choice_bundle",
        snapshot_files=[Path(__file__).with_name("xavier12_cpp_bridge.py"), Path(__file__).with_name("xavier12_core.py")],
    )
    b_cold = GauntletBridge.evaluate_v4_handoff_bundle(ch_bundle, out_dir=out_dir / "choice/cold", device="cpu")
    _print_table("Suite B (choice_scorer) — Stage 0", b_g0)
    _print_table("Suite B (choice_scorer) — Stage 1 Live", b_s1)
    _print_table("Suite B (choice_scorer) — Cold Rescore", b_cold)

    total_adapter_errors = sum(
        int(r["counts"]["ADAPTER_ERROR"])
        for r in (a_g0, a_s1_b, a_s1_a, a_s2, a_cold, b_g0, b_s1, b_s2, b_cold)
    )
    cold_parity_numeric = a_s1_a["counts"] == a_cold["counts"]
    cold_parity_choice = b_s1["counts"] == b_cold["counts"]

    summary = {
        "schema": "anra-xavier12-cpp-gauntlet-v4-summary",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_commit": src_commit,
        "simd": lib.simd_name,
        "selfcheck_passed": bool(sc_json.get("passed")),
        "calibrate_v4_passed": bool(cal_json.get("passed")),
        "calibrate_v4_total_testers": int(cal_json.get("total_testers", 0)),
        "palantiri_shields": {"passed": shields["passed"], "passed_shields": shields["passed_shields"], "total_shields": shields["total_shields"]},
        "total_adapter_errors": total_adapter_errors,
        "numeric_readout_suite": {
            "stage0_counts": a_g0["counts"],
            "stage1_before_counts": a_s1_b["counts"],
            "stage1_after_counts": a_s1_a["counts"],
            "stage2_counts": a_s2["counts"],
            "cold_eval_counts": a_cold["counts"],
            "cold_eval_exact_parity": cold_parity_numeric,
            "stage0_verdicts": _extract_verdicts(a_g0),
            "stage1_after_verdicts": _extract_verdicts(a_s1_a),
            "cold_eval_verdicts": _extract_verdicts(a_cold),
        },
        "choice_scorer_suite": {
            "stage0_counts": b_g0["counts"],
            "stage1_live_counts": b_s1["counts"],
            "stage2_counts": b_s2["counts"],
            "cold_eval_counts": b_cold["counts"],
            "cold_eval_exact_parity": cold_parity_choice,
            "stage0_verdicts": _extract_verdicts(b_g0),
            "stage1_live_verdicts": _extract_verdicts(b_s1),
            "cold_eval_verdicts": _extract_verdicts(b_cold),
        },
    }
    out_file = out_dir / "xavier12_cpp_gauntlet_v4.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[GAUNTLET DONE] adapter_errors={total_adapter_errors} numeric_cold_parity={cold_parity_numeric} choice_cold_parity={cold_parity_choice} out={out_file}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_full_gauntlet(build_dir=Path(args.build_dir), out_dir=Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
