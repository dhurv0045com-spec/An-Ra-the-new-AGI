"""DIA-78 wide-world CPU/GPU studies:
  - DIA-78A (`78a`, `D=32`): 72 fresh 15%-noisy worlds + 72 fair Bernoulli(0.5) controls
    (`48+48=96` echo-safe labels, seeds `921M`).
  - DIA-78B (`78b`, `D=64` ZERO-SHOT): 72 fresh 15%-noisy worlds + 72 fair Bernoulli(0.5)
    controls (`48+48=96` echo-safe labels, seeds `922M`).
  - DIA-78C (`78c`, `D=64` Continual `WideSkillBank`): 24 paired `A->B->A` returning vs
    `A->B->C` novel streams (48 runs, MATCHED `16+16` chunk schedules, seeds `923M`).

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

from experiments.nova.continual_hbma import calibrated_meta_bma
from experiments.nova.neuro_bma import (
    HIGHER_WIDE_FAMILIES,
    WIDE_FAMILIES,
    NovaScoutV2,
    WideSkillBank,
    build_wide_world,
    load_scout,
    mi16_active_discover,
    mi16_select,
    neuro_bma_active_discover,
    neuro_bma_predict,
)
from tools.study_hbma import _score_row


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _rec(
    res: dict[str, Any],
    t64: np.ndarray,
    wires: tuple[int, ...] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = {
        **_score_row(res["p"], t64),
        "w_null": round(float(res["w_null"]), 5),
        "abstain": bool(res["abstain"]),
        "abstain_at_50": bool(res.get("abstain_at_50", res["w_null"] > 0.50)),
        "eps_hat": round(float(res["eps_hat"]), 5),
    }
    if wires is not None and "cols" in res:
        out["wire_recall"] = round(len(set(res["cols"]) & set(wires)) / max(len(wires), 1), 4)
    if extra:
        out.update(extra)
    return out


def _run_width_eval(
    out_dir: Path,
    part: str,
    width: int,
    seed_base: int,
    scouts: dict[str, NovaScoutV2],
    device: str,
    *,
    is_d64: bool,
) -> None:
    print(f"[DIA-{part.upper()}] D={width} evaluation (72 noisy worlds + 72 Bernoulli controls)...", flush=True)
    folder = out_dir / f"dia{part}"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(WIDE_FAMILIES):
            for rep in range(12):
                sid = seed_base + fi * 10000 + rep
                x96, y96, q64, t64, co, wires = build_wide_world(sid, kind, width, 0.15, 96, 64)
                x48, y48 = x96[:48], y96[:48]
                assert len({r.tobytes() for r in x96} & {r.tobytes() for r in q64}) == 0

                def mk_or(off: int = 3, _sid=sid, _co=co):
                    lr = np.random.default_rng(_sid * 41 + off)
                    return lambda row, _lr=lr, _c=_co: int(_c(row) ^ int(_lr.random() < 0.15))

                # Random-16 subspace control
                rng_r = np.random.default_rng(sid * 13 + 7)
                rcols = tuple(sorted(rng_r.choice(width, size=16, replace=False).tolist()))
                rr = calibrated_meta_bma(x96[:, rcols], y96, q64[:, rcols], use_retrieval=False)
                rr["cols"] = rcols

                # MI-16 baselines
                mcols = mi16_select(x96, y96, k=16)
                rmp = calibrated_meta_bma(x96[:, mcols], y96, q64[:, mcols], use_retrieval=False)
                rmp["cols"] = mcols
                rma = mi16_active_discover(
                    x48, y48, mk_or(3), q64,
                    budget=48, rescout_every=24, k=16, seed=sid + 11, exclude_rows=q64,
                )

                arms: dict[str, Any] = {
                    "random16_bma": _rec(rr, t64, wires),
                    "mi16_passive": _rec(rmp, t64, wires),
                    "mi16_active": _rec(rma, t64, wires),
                }

                if not is_d64:
                    g0, g1 = scouts["g0"], scouts["g1"]
                    rg0p = neuro_bma_predict(g0, x96, y96, q64, k=16, device=device)
                    rg0a = neuro_bma_active_discover(
                        g0, x48, y48, mk_or(3), q64,
                        budget=48, rescout_every=24, k=16, seed=sid + 11, exclude_rows=q64, device=device,
                    )
                    rg1a = neuro_bma_active_discover(
                        g1, x48, y48, mk_or(3), q64,
                        budget=48, rescout_every=24, k=16, seed=sid + 11, exclude_rows=q64, device=device,
                    )
                    arms["neuro_g0_passive"] = _rec(rg0p, t64, wires)
                    arms["neuro_g0_active"] = _rec(rg0a, t64, wires)
                    arms["neuro_g1_active"] = _rec(rg1a, t64, wires)
                    bern_scout = g0
                    bern_key = "bernoulli32_neuro"
                else:
                    g0m, g1 = scouts["g0_matched"], scouts["g1"]
                    rg1p = neuro_bma_predict(g1, x96, y96, q64, k=16, device=device)
                    rg0ma = neuro_bma_active_discover(
                        g0m, x48, y48, mk_or(3), q64,
                        budget=48, rescout_every=24, k=16, seed=sid + 11, exclude_rows=q64, device=device,
                    )
                    rg1a = neuro_bma_active_discover(
                        g1, x48, y48, mk_or(3), q64,
                        budget=48, rescout_every=24, k=16, seed=sid + 11, exclude_rows=q64, device=device,
                    )
                    arms["neuro_g1_passive"] = _rec(rg1p, t64, wires)
                    arms["neuro_g0_matched_active"] = _rec(rg0ma, t64, wires)
                    arms["neuro_g1_active"] = _rec(rg1a, t64, wires)
                    bern_scout = g1
                    bern_key = "bernoulli64_neuro"

                rng_b = np.random.default_rng(sid * 19 + 888)
                y_bern = rng_b.integers(0, 2, size=96, dtype=np.intp)
                t_bern = rng_b.integers(0, 2, size=64, dtype=np.intp)
                rb = neuro_bma_predict(bern_scout, x96, y_bern, q64, k=16, device=device)
                arms[bern_key] = _rec(rb, t_bern, None)

                f.write(json.dumps({
                    "sid": sid,
                    "kind": kind,
                    "width": width,
                    "wires": list(wires),
                    "arms": arms,
                }) + "\n")
                idx += 1
                if idx % 18 == 0:
                    print(f"[DIA-{part.upper()}] Progress {idx}/72 worlds...", flush=True)
    print(f"[DIA-{part.upper()}] Done: {idx} worlds.", flush=True)


def run_dia78c(out_dir: Path, scout_g1: NovaScoutV2, device: str) -> None:
    print("[DIA-78C] D=64 Continual WideSkillBank (24 paired A->B->A vs A->B->C = 48 runs)...", flush=True)
    folder = out_dir / "dia78c"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, fam_a in enumerate(HIGHER_WIDE_FAMILIES):
            fam_b = HIGHER_WIDE_FAMILIES[(fi + 1) % len(HIGHER_WIDE_FAMILIES)]
            fam_c = HIGHER_WIDE_FAMILIES[(fi + 2) % len(HIGHER_WIDE_FAMILIES)]
            for rep in range(6):
                sid = 923000000 + fi * 10000 + rep
                xA, yA, qA, tA, coA, wiresA = build_wide_world(sid, fam_a, 64, 0.15, 96, 64)
                xB, yB, _, _, _, _ = build_wide_world(sid + 100000, fam_b, 64, 0.15, 64, 16)
                xC, yC, qC, tC, coC, wiresC = build_wide_world(sid + 200000, fam_c, 64, 0.15, 32, 64)

                # Discover 16-bit subspaces for A[:64] and B[:64] using Gen-1 Scout (NO oracle wires!)
                rA_arch = neuro_bma_predict(scout_g1, xA[:64], yA[:64], None, k=16, device=device)
                rB_arch = neuro_bma_predict(scout_g1, xB[:64], yB[:64], None, k=16, device=device)

                bank = WideSkillBank(max_slots=4, tau_recall=4.0, max_w_null_pool=0.20, rollback_tau=1.0)
                bank.archive(xA[:64], yA[:64], rA_arch["cols"], label="A", max_rows=64)
                bank.archive(xB[:64], yB[:64], rB_arch["cols"], label="B", max_rows=64)

                bank_naive = WideSkillBank(max_slots=4)
                bank_naive.archive(xA[:64], yA[:64], rA_arch["cols"], label="A", max_rows=64)
                bank_naive.archive(xB[:64], yB[:64], rB_arch["cols"], label="B", max_rows=64)

                cases = (
                    ("returning", fam_a, xA[64:96], yA[64:96], qA, tA, coA, wiresA),
                    ("novel", fam_c, xC, yC, qC, tC, coC, wiresC),
                )
                for cond, fam_cur, x_ep, y_ep, q_ep, t_ep, co_ep, wires_ep in cases:
                    off = 11 if cond == "returning" else 23

                    def mk_or(_sid=sid, _off=off, _c=co_ep):
                        lr = np.random.default_rng(_sid * 59 + _off)
                        return lambda row, _lr=lr, _co=_c: int(_co(row) ^ int(_lr.random() < 0.15))

                    # Fresh passive32
                    r_fp = neuro_bma_predict(scout_g1, x_ep, y_ep, q_ep, k=16, device=device)
                    # Fresh active64 — MATCHED 16+16 chunk schedule!
                    r_fa = neuro_bma_active_discover(
                        scout_g1, x_ep, y_ep, mk_or(), q_ep,
                        budget=32, rescout_every=16, k=16,
                        seed=sid + off, exclude_rows=q_ep, device=device,
                    )
                    # WideSkillBank matched 16+16 schedule
                    ep_ws = bank.continual_active_episode(
                        x_ep, y_ep, mk_or(), q_ep,
                        scout=scout_g1, budget=32, chunk_size=16,
                        seed=sid + off, exclude_rows=q_ep, device=device, naive_pool=False,
                    )
                    # Naive pooling ablation (no w_null guard, no rollback)
                    ep_nv = bank_naive.continual_active_episode(
                        x_ep, y_ep, mk_or(), q_ep,
                        scout=scout_g1, budget=32, chunk_size=16,
                        seed=sid + off, exclude_rows=q_ep, device=device, naive_pool=True, naive_tau=2.0,
                    )

                    f.write(json.dumps({
                        "sid": sid,
                        "fam_a": fam_a,
                        "fam_b": fam_b,
                        "fam_c": fam_c,
                        "fam_cur": fam_cur,
                        "condition": cond,
                        "arms": {
                            "fresh_neuro_passive32": _rec(r_fp, t_ep, wires_ep),
                            "wide_skillbank_passive32": _rec(ep_ws["immediate"], t_ep, wires_ep, {
                                "recalled": bool(ep_ws["initial_recalled"]),
                                "correct_slot": bool(ep_ws["initial_recalled"] and ep_ws["slot_label"] == "A"),
                            }),
                            "fresh_neuro_active64": _rec(r_fa, t_ep, wires_ep),
                            "naive_wide_active64": _rec(ep_nv["final"], t_ep, wires_ep, {
                                "recalled": bool(ep_nv["final_recalled"]),
                                "correct_slot": bool(ep_nv["final_recalled"] and ep_nv["slot_label"] == "A"),
                            }),
                            "wide_skillbank_active64": _rec(ep_ws["final"], t_ep, wires_ep, {
                                "recalled": bool(ep_ws["final_recalled"]),
                                "initial_recalled": bool(ep_ws["initial_recalled"]),
                                "late_recalled": bool(ep_ws["late_recalled"]),
                                "rolled_back": bool(ep_ws["rolled_back"]),
                                "correct_slot": bool(ep_ws["final_recalled"] and ep_ws["slot_label"] == "A"),
                            }),
                        },
                    }) + "\n")
                idx += 1
                if idx % 6 == 0:
                    print(f"[DIA-78C] Progress {idx}/24 paired worlds...", flush=True)
    print(f"[DIA-78C] Done: {idx} paired worlds (48 runs).", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--part", choices=("all", "78a", "78b", "78c"), default="all")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdir = args.out_dir / "models"
    scouts = {
        "g0": load_scout(mdir / "scout_g0.pt", device=device),
        "g0_matched": load_scout(mdir / "scout_g0_matched.pt", device=device),
        "g1": load_scout(mdir / "scout_g1.pt", device=device),
    }
    t0 = perf_counter_ns()
    if args.part in ("all", "78a"):
        _run_width_eval(args.out_dir, "78a", 32, 921000000, scouts, device, is_d64=False)
    if args.part in ("all", "78b"):
        _run_width_eval(args.out_dir, "78b", 64, 922000000, scouts, device, is_d64=True)
    if args.part in ("all", "78c"):
        run_dia78c(args.out_dir, scouts["g1"], device)
    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    _save_json(args.out_dir / f"timing_{args.part}.json", {"part": args.part, "wall_s": wall, "device": device})
    print(f"[DIA-78] Finished part={args.part} in {wall:.2f}s (device={device})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
