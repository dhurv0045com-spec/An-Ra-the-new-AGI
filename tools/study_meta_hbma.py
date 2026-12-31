"""DIA-75 local CPU studies:
  - DIA-75A (`75a`): Noisy 15% zero-correlation metacognitive gating (48 fresh worlds:
    `parity6` x 24 + `xor_gates6` x 24, 48+48=96 echo-safe labels).
  - DIA-75B (`75b`): Core 6-family noisy 15% confirmation & calibration (96 fresh worlds:
    6 families x 16 reps, 48+48=96 echo-safe labels).
  - DIA-75C (`75c`): Higher-order unmarked concept drift & active recovery (48 paired
    stable/switched 15% worlds = 96 runs: `cascade`, `major_pairs`, `unseen_gated6` x 16 pairs;
    96-row stream with switch at t=48 + 32 recovery labels = 128 total).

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

from experiments.nova.hbma_v2 import active_discover_hier_v2
from experiments.nova.meta_hbma import (
    active_discover_meta,
    meta_changepoint_v2,
    meta_hierarchical_bma,
)
from tools.study_hbma import _draw_disjoint_rows, _score_row, build_world
from tools.study_hbma_v2 import ALL_74B, HIGHER_74B, build_zero_corr_world

DRIFT_FAMILIES = ("cascade", "major_pairs", "unseen_gated6")


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _meta_rec(res: dict[str, Any], t64: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {
        **_score_row(res["p"], t64),
        "w_null": round(float(res["w_null"]), 5),
        "abstain": bool(res["abstain"]),
        "eps_hat": round(float(res["eps_hat"]), 5),
        "retrieval_hits": int(res["retrieval_hits"]),
    }
    if extra:
        out.update(extra)
    return out


def run_dia75a(out_dir: Path) -> None:
    print("[DIA-75A] Noisy 15% zero-corr metacognitive gating (48 worlds)...", flush=True)
    folder = out_dir / "dia75a"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(("parity6", "xor_gates6")):
            for rep in range(24):
                sid = 891000000 + fi * 10000 + rep
                x96, y96, q64, t64, co = build_zero_corr_world(sid, kind, 0.15, 96)
                x48, y48 = x96[:48], y96[:48]
                assert len({tuple(r.tolist()) for r in x96} & {tuple(r.tolist()) for r in q64}) == 0

                rp = meta_hierarchical_bma(x96, y96, q64, use_retrieval=True)

                def mk_or(off: int, _sid=sid, _co=co):
                    lr = np.random.default_rng(_sid * 41 + off)
                    return lambda row, _lr=lr, _c=_co: int(_c(row) ^ int(_lr.random() < 0.15))

                au = active_discover_hier_v2(
                    x48, y48, mk_or(3), budget=48, allow_repeat=False, cand_pool_size=96,
                    refresh_every=4, use_retrieval=True, seed=sid + 11, exclude_rows=q64,
                )
                ru = meta_hierarchical_bma(au["final_x"], au["final_y"], q64, use_retrieval=True)

                am = active_discover_meta(
                    x48, y48, mk_or(3), budget=48, allow_repeat=False, cand_pool_size=96,
                    refresh_every=4, use_retrieval=True, seed=sid + 11, exclude_rows=q64,
                )
                rm = meta_hierarchical_bma(am["final_x"], am["final_y"], q64, use_retrieval=True)

                rng_sh = np.random.default_rng(sid * 17 + 499)
                rsh = meta_hierarchical_bma(x96, rng_sh.permutation(y96), q64, use_retrieval=True)

                f.write(json.dumps({
                    "sid": sid,
                    "kind": kind,
                    "arms": {
                        "passive96_meta": _meta_rec(rp, t64),
                        "active96_ungated_v2": _meta_rec(ru, t64),
                        "active96_meta": _meta_rec(rm, t64, {
                            "explore_steps": int(am["explore_steps"]),
                            "eig_steps": int(am["eig_steps"]),
                        }),
                        "shuffled96_meta": _meta_rec(rsh, t64),
                    },
                }) + "\n")
                idx += 1
                if idx % 16 == 0:
                    print(f"[DIA-75A] Progress {idx}/48 worlds...", flush=True)
    print(f"[DIA-75A] Done: {idx} worlds.", flush=True)


def run_dia75b(out_dir: Path) -> None:
    print("[DIA-75B] Core 6-family noisy 15% confirmation (96 worlds)...", flush=True)
    folder = out_dir / "dia75b"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(ALL_74B):
            for rep in range(16):
                sid = 892000000 + fi * 10000 + rep
                x96, y96, q64, t64, co = build_world(sid, kind, 0.15, 96)
                x48, y48 = x96[:48], y96[:48]
                assert len({tuple(r.tolist()) for r in x96} & {tuple(r.tolist()) for r in q64}) == 0

                rp = meta_hierarchical_bma(x96, y96, q64, use_retrieval=True)

                def mk_or(off: int, _sid=sid, _co=co):
                    lr = np.random.default_rng(_sid * 41 + off)
                    return lambda row, _lr=lr, _c=_co: int(_c(row) ^ int(_lr.random() < 0.15))

                au = active_discover_hier_v2(
                    x48, y48, mk_or(3), budget=48, allow_repeat=False, cand_pool_size=96,
                    refresh_every=4, use_retrieval=True, seed=sid + 11, exclude_rows=q64,
                )
                ru = meta_hierarchical_bma(au["final_x"], au["final_y"], q64, use_retrieval=True)

                am = active_discover_meta(
                    x48, y48, mk_or(3), budget=48, allow_repeat=False, cand_pool_size=96,
                    refresh_every=4, use_retrieval=True, seed=sid + 11, exclude_rows=q64,
                )
                rm = meta_hierarchical_bma(am["final_x"], am["final_y"], q64, use_retrieval=True)

                rng_sh = np.random.default_rng(sid * 17 + 599)
                rsh = meta_hierarchical_bma(x96, rng_sh.permutation(y96), q64, use_retrieval=True)

                f.write(json.dumps({
                    "sid": sid,
                    "kind": kind,
                    "is_higher": kind in HIGHER_74B,
                    "arms": {
                        "passive96_meta": _meta_rec(rp, t64),
                        "active96_ungated_v2": _meta_rec(ru, t64),
                        "active96_meta": _meta_rec(rm, t64, {
                            "explore_steps": int(am["explore_steps"]),
                            "eig_steps": int(am["eig_steps"]),
                        }),
                        "shuffled96_meta": _meta_rec(rsh, t64),
                    },
                }) + "\n")
                idx += 1
                if idx % 24 == 0:
                    print(f"[DIA-75B] Progress {idx}/96 worlds...", flush=True)
    print(f"[DIA-75B] Done: {idx} worlds.", flush=True)


def run_dia75c(out_dir: Path) -> None:
    print("[DIA-75C] Higher-order drift & active recovery (48 paired worlds = 96 runs)...", flush=True)
    folder = out_dir / "dia75c"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind_b in enumerate(DRIFT_FAMILIES):
            kind_a = DRIFT_FAMILIES[(fi + 1) % len(DRIFT_FAMILIES)]
            for rep in range(16):
                sid = 893000000 + fi * 10000 + rep
                x96, y_b, q64, t64, co_b = build_world(sid, kind_b, 0.15, 96)
                _, _, _, _, co_a = build_world(sid + 500000, kind_a, 0.15, 96)
                rng_e = np.random.default_rng(sid * 37 + 9)
                excl = {tuple(r.tolist()) for r in x96} | {tuple(r.tolist()) for r in q64}
                x_extra32 = _draw_disjoint_rows(rng_e, 32, excl)
                y_extra32 = np.array(
                    [int(co_b(r) ^ int(rng_e.random() < 0.15)) for r in x_extra32], dtype=np.intp
                )
                lr_a = np.random.default_rng(sid * 47 + 5)
                y_a48 = np.array(
                    [int(co_a(r) ^ int(lr_a.random() < 0.15)) for r in x96[:48]], dtype=np.intp
                )
                y_sw = np.concatenate([y_a48, y_b[48:]])

                for cond, y_init in (("stable", y_b), ("switched", y_sw)):
                    x_full_p = np.vstack([x96, x_extra32])
                    y_full_p = np.concatenate([y_init, y_extra32])
                    r_full = meta_hierarchical_bma(x_full_p, y_full_p, q64, use_retrieval=False)
                    r_rec = meta_hierarchical_bma(
                        np.vstack([x96[48:], x_extra32]),
                        np.concatenate([y_init[48:], y_extra32]),
                        q64,
                        use_retrieval=False,
                    )
                    cp_p = meta_changepoint_v2(x_full_p, y_full_p, q64, use_retrieval=False)

                    # Active recovery: detect changepoint on initial 96-row stream, then spend 32 active labels on suffix
                    cp_0 = meta_changepoint_v2(x96, y_init, None, use_retrieval=False)
                    lr_act = np.random.default_rng(sid * 53 + (0 if cond == "stable" else 1))
                    am = active_discover_meta(
                        cp_0["suffix_x"],
                        cp_0["suffix_y"],
                        lambda row, _lr=lr_act, _c=co_b: int(_c(row) ^ int(_lr.random() < 0.15)),
                        budget=32,
                        allow_repeat=False,
                        cand_pool_size=96,
                        refresh_every=4,
                        use_retrieval=False,
                        seed=sid + 31,
                        exclude_rows=q64,
                    )
                    r_act = meta_hierarchical_bma(am["final_x"], am["final_y"], q64, use_retrieval=False)

                    f.write(json.dumps({
                        "sid": sid,
                        "kind_b": kind_b,
                        "kind_a": kind_a,
                        "condition": cond,
                        "arms": {
                            "full_passive": _meta_rec(r_full, t64),
                            "recent48_passive": _meta_rec(r_rec, t64),
                            "meta_cp_passive": _meta_rec(
                                {
                                    "p": cp_p["p"],
                                    "w_null": cp_p["w_null"],
                                    "abstain": cp_p["abstain"],
                                    "eps_hat": cp_p["eps_hat"],
                                    "retrieval_hits": 0,
                                },
                                t64,
                                {"switched": bool(cp_p["switched"]), "best_split": int(cp_p["best_split"])},
                            ),
                            "meta_cp_active": _meta_rec(r_act, t64, {
                                "switched": bool(cp_0["switched"]),
                                "best_split": int(cp_0["best_split"]),
                                "explore_steps": int(am["explore_steps"]),
                                "eig_steps": int(am["eig_steps"]),
                            }),
                        },
                    }) + "\n")
                idx += 1
                if idx % 12 == 0:
                    print(f"[DIA-75C] Progress {idx}/48 paired worlds...", flush=True)
    print(f"[DIA-75C] Done: {idx} paired worlds (96 runs).", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--part", choices=("all", "75a", "75b", "75c"), default="all")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter_ns()
    if args.part in ("all", "75a"):
        run_dia75a(args.out_dir)
    if args.part in ("all", "75b"):
        run_dia75b(args.out_dir)
    if args.part in ("all", "75c"):
        run_dia75c(args.out_dir)
    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    print(f"[STUDY-META-HBMA] COMPLETE part={args.part} wall_s={wall}", flush=True)
    _save_json(args.out_dir / f"timing_{args.part}.json", {"part": args.part, "wall_s": wall})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
