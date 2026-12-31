"""DIA-79 study runner: Post-selection uncertainty calibration & independent verification.

Runs:
  - DIA-79A (`D=32`): 72 structured 15%-noisy worlds + 72 fair Bernoulli controls (seeds 931M)
    + label-efficiency curve N in {48, 64, 96} on 24-world subset.
  - DIA-79B (`D=64`): 72 structured 15%-noisy worlds + 7 adversarial null/weak/shift/unidentifiable
    controls (seeds 932M).
  - DIA-79C (Downstream): D=64 lifted active discovery (36w), D=64 WideSkillBank (12 paired streams),
    and D=32 self-distillation retention check (120 structured + 60 fair Bernoulli noise, seeds 933M).

All raw receipts stay outside Git in `<out_dir>`.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np
import torch

from experiments.nova.calibrated_wide import (
    CalibratedWideSkillBank,
    baseline_dia78_predict,
    build_control_world,
    calibrated_wide_active_discover,
    crossfit_verify_predict,
    empirical_null_predict,
    hybrid_width_crossfit_predict,
    learned_null_predict,
    score_prediction,
    sequential_evalue_predict,
    split_verify_predict,
    width_adjusted_meta_bma,
    width_prior_predict,
)
from experiments.nova.continual_hbma import calibrated_meta_bma
from experiments.nova.neuro_bma import (
    HIGHER_WIDE_FAMILIES,
    WIDE_FAMILIES,
    NovaScoutV2,
    WideSkillBank,
    build_wide_world,
    load_scout,
    neuro_bma_active_discover,
    neuro_bma_predict,
    select_top_k,
)

METHODS = (
    "baseline_dia78",
    "width_prior_bma",
    "split_verify_bma",
    "crossfit_bma",
    "hybrid_width_crossfit",
    "empirical_null_cal",
    "sequential_evalue_bma",
    "learned_null_bma",
)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _eval_all_methods(
    scout: NovaScoutV2,
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    t: np.ndarray,
    wires: tuple[int, ...] | None,
    device: str,
    seed: int,
    *,
    run_emp: bool = True,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    arms: dict[str, Any] = {}
    preds_raw: dict[str, list[float]] = {}

    def _run(name: str, fn: Any) -> dict[str, Any]:
        t0 = perf_counter_ns()
        r = fn()
        ms = (perf_counter_ns() - t0) / 1e6
        sc = score_prediction(r["p"], t, r, wires)
        sc["ms"] = round(ms, 2)
        arms[name] = sc
        preds_raw[name] = [round(float(v), 5) for v in r["p"]]
        return r

    b0 = _run("baseline_dia78", lambda: baseline_dia78_predict(scout, x, y, q, device=device))
    wp = _run(
        "width_prior_bma",
        lambda: width_prior_predict(
            scout, x, y, q, device=device, cols=b0["cols"], p_null_neural=b0["p_null_neural"]
        ),
    )
    _run("split_verify_bma", lambda: split_verify_predict(scout, x, y, q, device=device))
    cf = _run(
        "crossfit_bma",
        lambda: crossfit_verify_predict(scout, x, y, q, n_folds=4, device=device, full_pred_cache=wp),
    )
    _run("hybrid_width_crossfit", lambda: hybrid_width_crossfit_predict(wp, cf))
    if run_emp:
        _run(
            "empirical_null_cal",
            lambda: empirical_null_predict(
                scout, x, y, q, n_perm=12, seed=seed, device=device, base_dia78=b0
            ),
        )
    _run(
        "sequential_evalue_bma",
        lambda: sequential_evalue_predict(
            scout, x, y, q, n_start=32, block_size=16, device=device, full_pred_cache=wp
        ),
    )
    _run("learned_null_bma", lambda: learned_null_predict(b0))
    return arms, preds_raw


def run_dia79a(out_dir: Path, scout_g0: NovaScoutV2, device: str) -> None:
    print("[DIA-79A] D=32 structured (72w) + fair Bernoulli (72w) + label efficiency...", flush=True)
    folder = out_dir / "dia79a"
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        idx = 0
        for fi, kind in enumerate(WIDE_FAMILIES):
            for rep in range(12):
                sid = 931000000 + fi * 10000 + rep
                x, y, q, t, _, wires = build_wide_world(sid, kind, 32, 0.15, 96, 64)
                arms, preds = _eval_all_methods(
                    scout_g0, x, y, q, t, wires, device, sid + 79, run_emp=True
                )
                xb, yb, qb, tb, _ = build_control_world(sid + 500000, "bernoulli_fair", 32, 96, 64)
                b_arms, b_preds = _eval_all_methods(
                    scout_g0, xb, yb, qb, tb, None, device, sid + 500079, run_emp=True
                )
                f.write(json.dumps({
                    "sid": sid,
                    "kind": kind,
                    "wires": list(wires),
                    "y_true": [int(v) for v in t],
                    "y_bern": [int(v) for v in tb],
                    "arms": arms,
                    "preds": preds,
                    "bern_arms": b_arms,
                    "bern_preds": b_preds,
                }) + "\n")
                idx += 1
                if idx % 18 == 0:
                    print(f"  DIA-79A: {idx}/72 worlds", flush=True)

    # Label-efficiency curve N in {48, 64, 96} on 24-world subset (6 families x 4 reps)
    with gzip.open(folder / "label_eff.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(WIDE_FAMILIES):
            for rep in range(4):
                sid = 931500000 + fi * 10000 + rep
                x96, y96, q64, t64, _, wires = build_wide_world(sid, kind, 32, 0.15, 96, 64)
                xb, yb, qb, tb, _ = build_control_world(sid + 500000, "bernoulli_fair", 32, 96, 64)
                row: dict[str, Any] = {"sid": sid, "kind": kind, "by_n": {}}
                for n_obs in (48, 64, 96):
                    xn, yn = x96[:n_obs], y96[:n_obs]
                    b0 = baseline_dia78_predict(scout_g0, xn, yn, q64, device=device)
                    wp = width_prior_predict(scout_g0, xn, yn, q64, device=device, cols=b0["cols"], p_null_neural=b0["p_null_neural"])
                    sp = split_verify_predict(scout_g0, xn, yn, q64, device=device)
                    cf = crossfit_verify_predict(scout_g0, xn, yn, q64, n_folds=4, device=device, full_pred_cache=wp)
                    bb0 = baseline_dia78_predict(scout_g0, xb[:n_obs], yb[:n_obs], qb, device=device)
                    bwp = width_prior_predict(scout_g0, xb[:n_obs], yb[:n_obs], qb, device=device, cols=bb0["cols"], p_null_neural=bb0["p_null_neural"])
                    bsp = split_verify_predict(scout_g0, xb[:n_obs], yb[:n_obs], qb, device=device)
                    bcf = crossfit_verify_predict(scout_g0, xb[:n_obs], yb[:n_obs], qb, n_folds=4, device=device, full_pred_cache=bwp)
                    row["by_n"][str(n_obs)] = {
                        "baseline_dia78": score_prediction(b0["p"], t64, b0, wires),
                        "width_prior_bma": score_prediction(wp["p"], t64, wp, wires),
                        "split_verify_bma": score_prediction(sp["p"], t64, sp, wires),
                        "crossfit_bma": score_prediction(cf["p"], t64, cf, wires),
                        "bern_baseline": score_prediction(bb0["p"], tb, bb0, None),
                        "bern_width_prior": score_prediction(bwp["p"], tb, bwp, None),
                        "bern_split_verify": score_prediction(bsp["p"], tb, bsp, None),
                        "bern_crossfit": score_prediction(bcf["p"], tb, bcf, None),
                    }
                f.write(json.dumps(row) + "\n")
    print("[DIA-79A] Done.", flush=True)


def run_dia79b(out_dir: Path, scout_g1: NovaScoutV2, device: str) -> None:
    print("[DIA-79B] D=64 structured (72w) + 7 adversarial/null controls...", flush=True)
    folder = out_dir / "dia79b"
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        idx = 0
        for fi, kind in enumerate(WIDE_FAMILIES):
            for rep in range(12):
                sid = 932000000 + fi * 10000 + rep
                x, y, q, t, _, wires = build_wide_world(sid, kind, 64, 0.15, 96, 64)
                arms, preds = _eval_all_methods(
                    scout_g1, x, y, q, t, wires, device, sid + 79, run_emp=True
                )
                f.write(json.dumps({
                    "sid": sid,
                    "kind": kind,
                    "wires": list(wires),
                    "y_true": [int(v) for v in t],
                    "arms": arms,
                    "preds": preds,
                }) + "\n")
                idx += 1
                if idx % 18 == 0:
                    print(f"  DIA-79B structured: {idx}/72 worlds", flush=True)

    ctrl_specs = (
        ("bernoulli_fair", 72, True),
        ("shuffled_labels", 36, True),
        ("biased_random", 36, True),
        ("weak_signal", 36, False),
        ("correlated_distractors", 36, True),
        ("misleading_corr", 24, False),
        ("unidentifiable", 36, True),
    )
    with gzip.open(folder / "controls.jsonl.gz", "wt", encoding="utf-8") as f:
        for ci, (ct, count, run_emp) in enumerate(ctrl_specs):
            for rep in range(count):
                sid = 932500000 + ci * 100000 + rep
                x, y, q, t, is_null = build_control_world(sid, ct, 64, 96, 64)
                arms, preds = _eval_all_methods(
                    scout_g1, x, y, q, t, None, device, sid + 79, run_emp=run_emp
                )
                f.write(json.dumps({
                    "sid": sid,
                    "ctrl_type": ct,
                    "is_null": bool(is_null),
                    "y_true": [int(v) for v in t],
                    "arms": arms,
                    "preds": preds,
                }) + "\n")
            print(f"  DIA-79B control {ct}: {count} worlds done", flush=True)
    print("[DIA-79B] Done.", flush=True)


def run_dia79c(out_dir: Path, scout_g0: NovaScoutV2, scout_g1: NovaScoutV2, device: str) -> None:
    print("[DIA-79C] Downstream impact (active D=64, WideSkillBank D=64, self-distill D=32 filter)...", flush=True)
    folder = out_dir / "dia79c"
    folder.mkdir(parents=True, exist_ok=True)

    # 1. D=64 lifted active discovery (36 worlds = 6 families x 6 reps)
    with gzip.open(folder / "active64.jsonl.gz", "wt", encoding="utf-8") as f:
        idx = 0
        for fi, kind in enumerate(WIDE_FAMILIES):
            for rep in range(6):
                sid = 933000000 + fi * 10000 + rep
                x96, y96, q64, t64, co, wires = build_wide_world(sid, kind, 64, 0.15, 96, 64)
                x48, y48 = x96[:48], y96[:48]

                def mk_or(_sid=sid, _co=co):
                    lr = np.random.default_rng(_sid * 43 + 5)
                    return lambda row, _lr=lr, _c=_co: int(_c(row) ^ int(_lr.random() < 0.15))

                r_d78 = neuro_bma_active_discover(
                    scout_g1, x48, y48, mk_or(), q64,
                    budget=48, rescout_every=24, k=16, seed=sid + 11, exclude_rows=q64, device=device,
                )
                r_wp = calibrated_wide_active_discover(
                    scout_g1, x48, y48, mk_or(), q64,
                    mode="width_prior", budget=48, rescout_every=24, k=16,
                    seed=sid + 11, exclude_rows=q64, device=device,
                )
                r_sq = calibrated_wide_active_discover(
                    scout_g1, x48, y48, mk_or(), q64,
                    mode="seq_evalue", budget=48, rescout_every=24, k=16,
                    seed=sid + 11, exclude_rows=q64, device=device,
                )
                f.write(json.dumps({
                    "sid": sid,
                    "kind": kind,
                    "dia78_active": {**score_prediction(r_d78["p"], t64, r_d78, wires), "explore_steps": int(r_d78["explore_steps"]), "eig_steps": int(r_d78["eig_steps"])},
                    "width_prior_active": {**score_prediction(r_wp["p"], t64, r_wp, wires), "explore_steps": int(r_wp["explore_steps"]), "eig_steps": int(r_wp["eig_steps"])},
                    "seq_evalue_active": {**score_prediction(r_sq["p"], t64, r_sq, wires), "explore_steps": int(r_sq["explore_steps"]), "eig_steps": int(r_sq["eig_steps"])},
                }) + "\n")
                idx += 1
        print(f"  DIA-79C active64: {idx}/36 worlds", flush=True)

    # 2. D=64 WideSkillBank vs CalibratedWideSkillBank (12 paired streams = 24 runs)
    with gzip.open(folder / "skillbank64.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, fam_a in enumerate(HIGHER_WIDE_FAMILIES):
            fam_b = HIGHER_WIDE_FAMILIES[(fi + 1) % len(HIGHER_WIDE_FAMILIES)]
            fam_c = HIGHER_WIDE_FAMILIES[(fi + 2) % len(HIGHER_WIDE_FAMILIES)]
            for rep in range(3):
                sid = 933500000 + fi * 10000 + rep
                xA, yA, qA, tA, coA, wiresA = build_wide_world(sid, fam_a, 64, 0.15, 96, 64)
                xB, yB, _, _, _, _ = build_wide_world(sid + 100000, fam_b, 64, 0.15, 64, 16)
                xC, yC, qC, tC, coC, wiresC = build_wide_world(sid + 200000, fam_c, 64, 0.15, 32, 64)
                rAa = neuro_bma_predict(scout_g1, xA[:64], yA[:64], None, k=16, device=device)
                rBa = neuro_bma_predict(scout_g1, xB[:64], yB[:64], None, k=16, device=device)

                bank_raw = WideSkillBank(max_slots=4, tau_recall=4.0, max_w_null_pool=0.20, rollback_tau=1.0)
                bank_raw.archive(xA[:64], yA[:64], rAa["cols"], label="A", max_rows=64)
                bank_raw.archive(xB[:64], yB[:64], rBa["cols"], label="B", max_rows=64)

                bank_cal = CalibratedWideSkillBank(max_slots=4, tau_recall=4.0, max_w_null_pool=0.20, rollback_tau=1.0)
                bank_cal.archive(xA[:64], yA[:64], rAa["cols"], label="A", max_rows=64)
                bank_cal.archive(xB[:64], yB[:64], rBa["cols"], label="B", max_rows=64)

                for cond, x_ep, y_ep, q_ep, t_ep, co_ep, wires_ep in (
                    ("returning", xA[64:96], yA[64:96], qA, tA, coA, wiresA),
                    ("novel", xC, yC, qC, tC, coC, wiresC),
                ):
                    off = 11 if cond == "returning" else 23

                    def mk_or(_sid=sid, _off=off, _c=co_ep):
                        lr = np.random.default_rng(_sid * 59 + _off)
                        return lambda row, _lr=lr, _co=_c: int(_co(row) ^ int(_lr.random() < 0.15))

                    er = bank_raw.continual_active_episode(
                        x_ep, y_ep, mk_or(), q_ep, scout=scout_g1, budget=32, chunk_size=16,
                        seed=sid + off, exclude_rows=q_ep, device=device,
                    )
                    ec = bank_cal.continual_active_episode(
                        x_ep, y_ep, mk_or(), q_ep, scout=scout_g1, budget=32, chunk_size=16,
                        seed=sid + off, exclude_rows=q_ep, device=device,
                    )
                    f.write(json.dumps({
                        "sid": sid,
                        "condition": cond,
                        "fam_a": fam_a,
                        "dia78_bank": {
                            **score_prediction(er["final"]["p"], t_ep, er["final"], wires_ep),
                            "recalled": bool(er["final_recalled"]),
                            "rolled_back": bool(er["rolled_back"]),
                        },
                        "cal_bank": {
                            **score_prediction(ec["final"]["p"], t_ep, ec["final"], wires_ep),
                            "recalled": bool(ec["final_recalled"]),
                            "rolled_back": bool(ec["rolled_back"]),
                        },
                    }) + "\n")
        print("  DIA-79C skillbank64: 12 paired streams done", flush=True)

    # 3. D=32 self-distillation retention filter check (120 structured + 60 fair Bernoulli noise)
    raw_struct_kept = 0
    cal_struct_kept = 0
    raw_null_kept = 0
    cal_null_kept = 0
    raw_struct_wn: list[float] = []
    cal_struct_wn: list[float] = []
    raw_null_wn: list[float] = []
    cal_null_wn: list[float] = []

    for fi, kind in enumerate(WIDE_FAMILIES):
        for rep in range(20):
            sid = 933800000 + fi * 10000 + rep
            x, y, _, _, _, _ = build_wide_world(sid, kind, 32, 0.15, 96, 16)
            sc, _ = scout_g0.predict_scores(x, y, device=device)
            cols = select_top_k(sc, k=16)
            wr = float(calibrated_meta_bma(x[:, cols], y, None, use_retrieval=False)["w_null"])
            wc = float(width_adjusted_meta_bma(x[:, cols], y, None, ambient_d=32, use_retrieval=False)["w_null"])
            raw_struct_wn.append(wr)
            cal_struct_wn.append(wc)
            raw_struct_kept += int(wr < 0.25)
            cal_struct_kept += int(wc < 0.25)

    for i in range(60):
        sid = 933900000 + i
        x, y, _, _, _ = build_control_world(sid, "bernoulli_fair", 32, 96, 16)
        sc, _ = scout_g0.predict_scores(x, y, device=device)
        cols = select_top_k(sc, k=16)
        wr = float(calibrated_meta_bma(x[:, cols], y, None, use_retrieval=False)["w_null"])
        wc = float(width_adjusted_meta_bma(x[:, cols], y, None, ambient_d=32, use_retrieval=False)["w_null"])
        raw_null_wn.append(wr)
        cal_null_wn.append(wc)
        raw_null_kept += int(wr > 0.75)
        cal_null_kept += int(wc > 0.75)

    sd_out = {
        "n_struct": 120,
        "n_null": 60,
        "raw_struct_kept": raw_struct_kept,
        "cal_struct_kept": cal_struct_kept,
        "raw_null_kept": raw_null_kept,
        "cal_null_kept": cal_null_kept,
        "raw_null_kept_pct": round(100.0 * raw_null_kept / 60.0, 2),
        "cal_null_kept_pct": round(100.0 * cal_null_kept / 60.0, 2),
        "raw_struct_kept_pct": round(100.0 * raw_struct_kept / 120.0, 2),
        "cal_struct_kept_pct": round(100.0 * cal_struct_kept / 120.0, 2),
        "raw_struct_mean_w_null": round(float(np.mean(raw_struct_wn)), 4),
        "cal_struct_mean_w_null": round(float(np.mean(cal_struct_wn)), 4),
        "raw_null_mean_w_null": round(float(np.mean(raw_null_wn)), 4),
        "cal_null_mean_w_null": round(float(np.mean(cal_null_wn)), 4),
    }
    _save_json(folder / "self_distill_filter.json", sd_out)
    print(f"  DIA-79C self-distill filter: raw null={raw_null_kept}/60, cal null={cal_null_kept}/60", flush=True)
    print("[DIA-79C] Done.", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--nova78-dir", type=Path, default=Path(r"C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\Nova78-20261231"))
    ap.add_argument("--part", choices=("all", "79a", "79b", "79c"), default="all")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdir = args.nova78_dir / "models"
    scout_g0 = load_scout(mdir / "scout_g0.pt", device=device)
    scout_g1 = load_scout(mdir / "scout_g1.pt", device=device)
    t0 = perf_counter_ns()
    if args.part in ("all", "79a"):
        run_dia79a(args.out_dir, scout_g0, device)
    if args.part in ("all", "79b"):
        run_dia79b(args.out_dir, scout_g1, device)
    if args.part in ("all", "79c"):
        run_dia79c(args.out_dir, scout_g0, scout_g1, device)
    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    _save_json(args.out_dir / f"timing_{args.part}.json", {"part": args.part, "wall_s": wall, "device": device})
    print(f"[DIA-79] Finished part={args.part} in {wall:.2f}s (device={device})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
