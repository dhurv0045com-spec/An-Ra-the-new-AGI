"""DIA-74 local CPU studies:
  - DIA-74A (`74a`): Fast Tier-2 parity & speedup (20 `cascade` 15% worlds) + zero-correlation
    6-input circuit recovery (48 fresh `parity6` & `xor_gates6` worlds x {0%, 15%}).
  - DIA-74B (`74b`): High-power noisy active confirmation (144 fresh 15%-flip worlds:
    6 families x 24 reps = 96 higher-order + 48 guard worlds, 48+48=96 echo-safe labels).
  - DIA-74C (`74c`): Higher-order echo confirmation (48 fresh 15%-echo worlds:
    `cascade` + `major_pairs` x 24 reps, 48+48=96 echo-safe labels).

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

from experiments.nova.hbma import (
    _eval_tier2_queries,
    _fit_tier2_gated,
    active_discover_fast,
    active_discover_hier,
    hierarchical_bma,
)
from experiments.nova.hbma_v2 import (
    active_discover_hier_v2,
    eval_tier2_fast,
    fit_tier2_fast,
    hierarchical_bma_v2,
)
from tools.study_hbma import _draw_disjoint_rows, _score_row, build_world

GUARD_74B = ("novel", "fork")
HIGHER_74B = ("cascade", "major_pairs", "unseen_gated6", "unseen_comp6")
ALL_74B = (*GUARD_74B, *HIGHER_74B)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def build_zero_corr_world(
    sid: int, kind: str, noise: float, n_obs: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """Deterministic generator for zero-correlation 6-input `parity6` and `xor_gates6`."""
    rng = np.random.default_rng(sid)
    cols = rng.choice(16, 6, replace=False)

    if kind == "parity6":
        def eval_fn(arr: np.ndarray, _c=cols) -> np.ndarray:
            return (
                arr[:, _c[0]]
                ^ arr[:, _c[1]]
                ^ arr[:, _c[2]]
                ^ arr[:, _c[3]]
                ^ arr[:, _c[4]]
                ^ arr[:, _c[5]]
            ).astype(np.intp)
    elif kind == "xor_gates6":
        def eval_fn(arr: np.ndarray, _c=cols) -> np.ndarray:
            return (
                (arr[:, _c[0]] ^ arr[:, _c[1]])
                ^ (arr[:, _c[2]] & arr[:, _c[3]])
                ^ (arr[:, _c[4]] ^ arr[:, _c[5]])
            ).astype(np.intp)
    else:
        raise ValueError(f"Unknown zero-corr family: {kind!r}")

    all_rows = _draw_disjoint_rows(rng, n_obs + 64, set())
    x_obs = all_rows[:n_obs]
    q64 = all_rows[n_obs:]
    y_clean = eval_fn(x_obs)
    t64 = eval_fn(q64)
    rng_n = np.random.default_rng(sid * 31 + round(noise * 1000))
    y_obs = (
        y_clean ^ (rng_n.random(len(y_clean)) < noise).astype(np.intp)
        if noise > 0.0
        else y_clean.copy()
    )
    return x_obs, y_obs, q64, t64, lambda row, _f=eval_fn: int(_f(row[None, :])[0])


def run_dia74a(out_dir: Path) -> None:
    folder = out_dir / "dia74a"
    folder.mkdir(parents=True, exist_ok=True)
    print("[DIA-74A-1] Fast Tier-2 parity & speedup (20 cascade 15% worlds)...", flush=True)
    # Warm up
    wx, wy, wq, _, wco = build_world(880999999, "cascade", 0.15, 96)
    active_discover_hier_v2(
        wx[:48], wy[:48], wco, budget=4, allow_repeat=False, cand_pool_size=96,
        refresh_every=4, seed=1, exclude_rows=wq,
    )

    with gzip.open(folder / "speed.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in range(20):
            sid = 881000000 + i
            x96, y96, q64, _, co = build_world(sid, "cascade", 0.15, 96)
            x48, y48 = x96[:48], y96[:48]

            st_old = _fit_tier2_gated(x96, y96)
            p_old, q_old = _eval_tier2_queries(st_old, q64)
            st_new = fit_tier2_fast(x96, y96)
            p_new, q_new = eval_tier2_fast(st_new, q64)
            t2_p_diff = float(np.max(np.abs(p_old - p_new)))
            t2_q_diff = float(np.max(np.abs(q_old - q_new)))
            t2_ll_diff = float(abs(st_old["log_marginal"] - st_new["log_marginal"]))

            def mk_or(off: int, _sid=sid, _co=co):
                lr = np.random.default_rng(_sid * 29 + off)
                return lambda row, _lr=lr, _c=_co: int(_c(row) ^ int(_lr.random() < 0.15))

            t0 = perf_counter_ns()
            active_discover_hier(
                x48, y48, mk_or(7), budget=48, allow_repeat=False, cand_pool_size=96,
                refresh_every=4, seed=sid + 13, exclude_rows=q64,
            )
            ms_v1 = (perf_counter_ns() - t0) / 1e6

            t0 = perf_counter_ns()
            active_discover_hier_v2(
                x48, y48, mk_or(7), budget=48, allow_repeat=False, cand_pool_size=96,
                refresh_every=4, use_retrieval=False, seed=sid + 13, exclude_rows=q64,
            )
            ms_v2_noret = (perf_counter_ns() - t0) / 1e6

            t0 = perf_counter_ns()
            active_discover_hier_v2(
                x48, y48, mk_or(7), budget=48, allow_repeat=False, cand_pool_size=96,
                refresh_every=4, use_retrieval=True, seed=sid + 13, exclude_rows=q64,
            )
            ms_v2_ret = (perf_counter_ns() - t0) / 1e6

            f.write(json.dumps({
                "sid": sid,
                "ms_v1": round(ms_v1, 3),
                "ms_v2_noret": round(ms_v2_noret, 3),
                "ms_v2_ret": round(ms_v2_ret, 3),
                "speedup_noret": round(ms_v1 / max(ms_v2_noret, 1e-6), 4),
                "speedup_ret": round(ms_v1 / max(ms_v2_ret, 1e-6), 4),
                "t2_p_diff": t2_p_diff,
                "t2_q_diff": t2_q_diff,
                "t2_ll_diff": t2_ll_diff,
            }) + "\n")
    print("[DIA-74A-1] Done: 20 worlds.", flush=True)

    print("[DIA-74A-2] Zero-correlation 6-input circuits (48 worlds)...", flush=True)
    with gzip.open(folder / "zero_corr.jsonl.gz", "wt", encoding="utf-8") as f:
        idx = 0
        for fi, kind in enumerate(("parity6", "xor_gates6")):
            for ni, noise in enumerate((0.0, 0.15)):
                for rep in range(12):
                    sid = 881500000 + fi * 10000 + ni * 1000 + rep
                    x96, y96, q64, t64, co = build_zero_corr_world(sid, kind, noise, 96)
                    x48, y48 = x96[:48], y96[:48]
                    assert len({tuple(r.tolist()) for r in x96} & {tuple(r.tolist()) for r in q64}) == 0

                    r_flat = hierarchical_bma_v2(x96, y96, q64, tiers=("flat",))
                    r_v1 = hierarchical_bma(x96, y96, q64, tiers=("flat", "gated", "comp"))
                    r_v2 = hierarchical_bma_v2(x96, y96, q64, use_retrieval=True)

                    lr = np.random.default_rng(sid * 37 + 3)
                    ah = active_discover_hier_v2(
                        x48, y48,
                        lambda row, _lr=lr, _c=co, _n=noise: int(_c(row) ^ int(_lr.random() < _n)),
                        budget=48, allow_repeat=False, cand_pool_size=96,
                        refresh_every=4, use_retrieval=True, seed=sid + 11, exclude_rows=q64,
                    )
                    ra = hierarchical_bma_v2(ah["final_x"], ah["final_y"], q64, use_retrieval=True)

                    rng_sh = np.random.default_rng(sid * 17 + 299)
                    r_sh = hierarchical_bma_v2(x96, rng_sh.permutation(y96), q64, use_retrieval=True)

                    f.write(json.dumps({
                        "sid": sid,
                        "kind": kind,
                        "noise": noise,
                        "arms": {
                            "flat_bma": _score_row(r_flat["p"], t64),
                            "hier_v1_corr": _score_row(r_v1["p"], t64),
                            "hier_v2_retrieved": {
                                **_score_row(r_v2["p"], t64),
                                "ret_hits": int(r_v2["retrieval_hits"]),
                                "comp_w": round(r_v2["tier_weights"]["comp"], 4),
                            },
                            "active96_hier_v2": {
                                **_score_row(ra["p"], t64),
                                "ret_hits": int(ra["retrieval_hits"]),
                                "comp_w": round(ra["tier_weights"]["comp"], 4),
                                "repeat_count": int(ah["repeat_count"]),
                            },
                            "shuffled_v2": _score_row(r_sh["p"], t64),
                        },
                    }) + "\n")
                    idx += 1
    print(f"[DIA-74A-2] Done: {idx} worlds.", flush=True)


def run_dia74b(out_dir: Path) -> None:
    print("[DIA-74B] High-power noisy 15% active confirmation (144 worlds)...", flush=True)
    folder = out_dir / "dia74b"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(ALL_74B):
            for rep in range(24):
                sid = 882000000 + fi * 10000 + rep
                x96, y96, q64, t64, co = build_world(sid, kind, 0.15, 96)
                x48, y48 = x96[:48], y96[:48]
                assert len({tuple(r.tolist()) for r in x96} & {tuple(r.tolist()) for r in q64}) == 0

                rp_f = hierarchical_bma_v2(x96, y96, q64, tiers=("flat",))
                rp_h = hierarchical_bma_v2(x96, y96, q64, use_retrieval=True)

                def mk_or(off: int, _sid=sid, _co=co):
                    lr = np.random.default_rng(_sid * 41 + off)
                    return lambda row, _lr=lr, _c=_co: int(_c(row) ^ int(_lr.random() < 0.15))

                t0 = perf_counter_ns()
                af = active_discover_fast(
                    x48, y48, mk_or(3), budget=48, mode="eig_full",
                    allow_repeat=False, cand_pool_size=96, seed=sid + 11, exclude_rows=q64,
                )
                ms_af = (perf_counter_ns() - t0) / 1e6
                pf_a = af["engine"].predict(q64, use_backoff=False)

                t0 = perf_counter_ns()
                ah = active_discover_hier_v2(
                    x48, y48, mk_or(3), budget=48, allow_repeat=False, cand_pool_size=96,
                    refresh_every=4, use_retrieval=True, seed=sid + 11, exclude_rows=q64,
                )
                ms_ah = (perf_counter_ns() - t0) / 1e6
                rh_a = hierarchical_bma_v2(ah["final_x"], ah["final_y"], q64, use_retrieval=True)

                rng_sh = np.random.default_rng(sid * 17 + 399)
                r_sh = hierarchical_bma_v2(x96, rng_sh.permutation(y96), q64, use_retrieval=True)

                f.write(json.dumps({
                    "sid": sid,
                    "kind": kind,
                    "is_higher": kind in HIGHER_74B,
                    "arms": {
                        "passive96_flat": _score_row(rp_f["p"], t64),
                        "passive96_hier_v2": {
                            **_score_row(rp_h["p"], t64),
                            "eps_hat": round(rp_h["eps_hat"], 5),
                            "tier_weights": {k: round(v, 4) for k, v in rp_h["tier_weights"].items()},
                        },
                        "active96_flat_eig": {
                            **_score_row(pf_a, t64),
                            "repeat_count": int(af["repeat_count"]),
                            "ms": round(ms_af, 2),
                        },
                        "active96_hier_v2": {
                            **_score_row(rh_a["p"], t64),
                            "eps_hat": round(rh_a["eps_hat"], 5),
                            "tier_weights": {k: round(v, 4) for k, v in rh_a["tier_weights"].items()},
                            "repeat_count": int(ah["repeat_count"]),
                            "ms": round(ms_ah, 2),
                        },
                        "shuffled_hier_v2": _score_row(r_sh["p"], t64),
                    },
                }) + "\n")
                idx += 1
                if idx % 24 == 0:
                    print(f"[DIA-74B] Progress {idx}/144 worlds...", flush=True)
    print(f"[DIA-74B] Done: {idx} worlds.", flush=True)


def run_dia74c(out_dir: Path) -> None:
    print("[DIA-74C] Higher-order 15% echo confirmation (48 worlds)...", flush=True)
    folder = out_dir / "dia74c"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(("cascade", "major_pairs")):
            for rep in range(24):
                sid = 883000000 + fi * 10000 + rep
                x96, y96, q64, t64, co = build_world(sid, kind, 0.15, 96)
                x48, y48 = x96[:48], y96[:48]
                base_echo = {tuple(r.tolist()): int(lbl) for r, lbl in zip(x48, y48, strict=True)}

                def mk_echo(off: int, _sid=sid, _co=co, _be=base_echo):
                    lr = np.random.default_rng(_sid * 43 + off)
                    memo = dict(_be)

                    def _eo(row, _m=memo, _lr=lr, _c=_co):
                        key = tuple(int(v) for v in row)
                        if key not in _m:
                            _m[key] = int(_c(row) ^ int(_lr.random() < 0.15))
                        return _m[key]

                    return _eo

                or_p = mk_echo(1)
                xp_extra = x96[48:]
                yp_extra = np.array([or_p(r) for r in xp_extra], dtype=np.intp)
                rp = hierarchical_bma_v2(
                    np.vstack([x48, xp_extra]), np.concatenate([y48, yp_extra]), q64, use_retrieval=True
                )

                ah = active_discover_hier_v2(
                    x48, y48, mk_echo(2), budget=48, allow_repeat=False, cand_pool_size=96,
                    refresh_every=4, use_retrieval=True, seed=sid + 17, exclude_rows=q64,
                )
                ra = hierarchical_bma_v2(ah["final_x"], ah["final_y"], q64, use_retrieval=True)

                f.write(json.dumps({
                    "sid": sid,
                    "kind": kind,
                    "arms": {
                        "passive96_hier_v2": {
                            **_score_row(rp["p"], t64),
                            "eps_hat": round(rp["eps_hat"], 5),
                        },
                        "active96_hier_v2": {
                            **_score_row(ra["p"], t64),
                            "eps_hat": round(ra["eps_hat"], 5),
                            "repeat_count": int(ah["repeat_count"]),
                        },
                    },
                }) + "\n")
                idx += 1
                if idx % 16 == 0:
                    print(f"[DIA-74C] Progress {idx}/48 worlds...", flush=True)
    print(f"[DIA-74C] Done: {idx} worlds.", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--part", choices=("all", "74a", "74b", "74c"), default="all")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter_ns()
    if args.part in ("all", "74a"):
        run_dia74a(args.out_dir)
    if args.part in ("all", "74b"):
        run_dia74b(args.out_dir)
    if args.part in ("all", "74c"):
        run_dia74c(args.out_dir)
    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    print(f"[STUDY-HBMA-V2] COMPLETE part={args.part} wall_s={wall}", flush=True)
    _save_json(args.out_dir / f"timing_{args.part}.json", {"part": args.part, "wall_s": wall})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
