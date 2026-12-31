"""DIA-90 runner: 7-panel confirmation suite + leave-one-out ablations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.nova.integrated_prototype import (
    eval_p3_subexpr_stream,
    eval_p4_p5,
    eval_p6_p7,
    make_binary_world,
    predict_binary_integrated,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # P1: wide compositional binary (24w)
    print("[DIA-90] P1 wide compositional binary (24w)...", flush=True)
    p1_rows = []
    kinds = ("parity3", "parity4", "xor_and", "cascade")
    for k in range(24):
        seed = 990000000 + k
        w = make_binary_world(kinds[k % len(kinds)], seed, d=24, n_tr=48, n_q=48)
        full = predict_binary_integrated(w["x_tr"], w["y_tr"], w["x_q"], seed=seed, use_gf2=True, use_width_prior=True)
        nogf = predict_binary_integrated(w["x_tr"], w["y_tr"], w["x_q"], seed=seed, use_gf2=False, use_width_prior=True)
        mlp = predict_binary_integrated(w["x_tr"], w["y_tr"], w["x_q"], seed=seed, use_mlp=True)
        p1_rows.append({
            "seed": seed, "kind": w["kind"],
            "full": round(float(np.mean((full["p"] >= 0.5) == w["y_q"])) * 100.0, 3),
            "no_gf2": round(float(np.mean((nogf["p"] >= 0.5) == w["y_q"])) * 100.0, 3),
            "mlp": round(float(np.mean((mlp["p"] >= 0.5) == w["y_q"])) * 100.0, 3),
        })

    # P2: null abstention (16w, D=24)
    print("[DIA-90] P2 null abstention (16w)...", flush=True)
    p2_rows = []
    for k in range(16):
        seed = 990100000 + k
        w = make_binary_world("null", seed, d=24, n_tr=48, n_q=48)
        full = predict_binary_integrated(w["x_tr"], w["y_tr"], w["x_q"], seed=seed, use_width_prior=True)
        nowp = predict_binary_integrated(w["x_tr"], w["y_tr"], w["x_q"], seed=seed, use_width_prior=False)
        mlp = predict_binary_integrated(w["x_tr"], w["y_tr"], w["x_q"], seed=seed, use_mlp=True)
        p2_rows.append({
            "seed": seed,
            "full_abstain": bool(full["abstain"]),
            "no_wp_abstain": bool(nowp["abstain"]),
            "mlp_abstain": bool(mlp["abstain"]),
        })

    # P3: reusable subexpr stream (12 streams)
    print("[DIA-90] P3 reusable subexpr stream (12 streams)...", flush=True)
    p3_rows = []
    for k in range(12):
        seed = 990200000 + k
        p3_rows.append({
            "seed": seed,
            "full": eval_p3_subexpr_stream(seed, use_abs_lib=True)["acc_pct"],
            "no_abs": eval_p3_subexpr_stream(seed, use_abs_lib=False)["acc_pct"],
        })

    # P4 & P5: non-binary continuous (poly+physics_1d) & modular (16w each)
    print("[DIA-90] P4/P5 non-binary continuous & modular (32w)...", flush=True)
    p4_rows = []
    for k in range(16):
        dom = "continuous_poly" if k % 2 == 0 else "physics_1d"
        seed = 990300000 + k
        p4_rows.append({
            "seed": seed, "domain": dom,
            "full": round(eval_p4_p5(dom, seed, arm="full_integrated"), 3),
            "no_basis": round(eval_p4_p5(dom, seed, arm="no_unified_basis"), 3),
            "mlp": round(eval_p4_p5(dom, seed, arm="baseline_mlp"), 3),
        })
    p5_rows = []
    for k in range(16):
        seed = 990400000 + k
        p5_rows.append({
            "seed": seed, "domain": "mod_arithmetic",
            "full": round(eval_p4_p5("mod_arithmetic", seed, arm="full_integrated"), 3),
            "no_basis": round(eval_p4_p5("mod_arithmetic", seed, arm="no_unified_basis"), 3),
            "mlp": round(eval_p4_p5("mod_arithmetic", seed, arm="baseline_mlp"), 3),
        })

    # P6: key-door planning (12w)
    print("[DIA-90] P6 temporal key-door planning (12w)...", flush=True)
    p6_rows = []
    for k in range(12):
        seed = 990500000 + k
        p6_rows.append({
            "seed": seed,
            "full": round(eval_p6_p7("key_door", seed, use_world_model=True), 3),
            "no_wm": round(eval_p6_p7("key_door", seed, use_world_model=False), 3),
        })

    # P7: switching continuous dynamics (12w)
    print("[DIA-90] P7 switching dynamics (12w)...", flush=True)
    p7_rows = []
    for k in range(12):
        seed = 990600000 + k
        p7_rows.append({
            "seed": seed,
            "full_mse": round(eval_p6_p7("switching", seed, use_world_model=True), 5),
            "no_wm_mse": round(eval_p6_p7("switching", seed, use_world_model=False), 5),
        })

    elapsed = round(time.perf_counter() - t0, 2)
    raw = {
        "p1": p1_rows, "p2": p2_rows, "p3": p3_rows,
        "p4": p4_rows, "p5": p5_rows, "p6": p6_rows, "p7": p7_rows,
        "elapsed_s": elapsed,
    }
    (out_dir / "raw_dia90.json").write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[DIA-90] Finished all 7 panels in {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
