"""DIA-73 local CPU studies:
  - DIA-73A (`73a`): Exact parity & wall-clock speedup of `IncrementalBMA` vs DIA-72
    `active_discover_bma` (30 fresh `novel` worlds, 15% flips, 24-step dense `eig_full_distinct`).
  - DIA-73B (`73b`): Hierarchical passive scaling (168 fresh worlds, 7 families x {48, 96} x {0%, 15%}
    x 6 reps) comparing `flat_bma`, `gated_bma`, `comp_bma`, `hier_bma`, and `shuffled_hier`.
  - DIA-73C (`73c`): Echo-safe active vs passive at N=96 (84 main worlds + 24 higher-order echo
    stress worlds) comparing `init48`, `passive96`, `active96_flat_eig`, `active96_hier_eig`, and
    `shuffled_hier96`.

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

from experiments.nova.bma import active_discover_bma, noisy_bool_bma
from experiments.nova.hbma import (
    active_discover_fast,
    active_discover_hier,
    hierarchical_bma,
)
from experiments.nova.routes import exhaustive
from tools.prism_transfer import world
from tools.study_prism import draw, inputs, truth

EXHAUSTIVE = exhaustive()
GUARD_FAMILIES = ("novel", "parity4", "fork")
HIGHER_FAMILIES = ("cascade", "major_pairs", "unseen_gated6", "unseen_comp6")
ALL_FAMILIES = (*GUARD_FAMILIES, *HIGHER_FAMILIES)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _score_row(p: np.ndarray, t: np.ndarray) -> dict[str, Any]:
    pf = np.asarray(p, dtype=np.float64)
    ti = np.asarray(t, dtype=np.intp)
    corr = int(((pf >= 0.5).astype(np.intp) == ti).sum())
    sq = float(((pf - ti) ** 2).sum())
    return {
        "correct": corr,
        "n_q": len(ti),
        "exact": int(corr == len(ti)),
        "squared": round(sq, 8),
    }


def _draw_disjoint_rows(
    rng: np.random.Generator, count: int, exclude: set[tuple[int, ...]]
) -> np.ndarray:
    rows: list[np.ndarray] = []
    seen = set(exclude)
    while len(rows) < count:
        cand = rng.integers(0, 2, size=16, dtype=np.intp)
        key = tuple(cand.tolist())
        if key not in seen:
            seen.add(key)
            rows.append(cand)
    return np.asarray(rows, dtype=np.intp)


def build_world(
    sid: int, kind: str, noise: float, n_obs: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """Deterministic generator returning `(x_obs, y_obs, q64, t64, clean_oracle_fn)`."""
    if kind == "novel":
        x48, q64, ids, tbl, t64, _ys = world(sid)
        sup4 = ids[:4]
        pw = np.array([1, 2, 4, 8], dtype=np.intp)

        def clean_oracle(row: np.ndarray, _s=sup4, _t=tbl, _p=pw) -> int:
            return int(_t[int(row[_s] @ _p)])

        rng_x = np.random.default_rng(sid * 37 + 5)
        if n_obs <= len(x48):
            x_obs = x48[:n_obs].astype(np.intp)
            y_clean = np.array([clean_oracle(r) for r in x_obs], dtype=np.intp)
        else:
            excl = {tuple(r.tolist()) for r in x48.astype(np.intp)} | {
                tuple(r.tolist()) for r in q64.astype(np.intp)
            }
            extra = _draw_disjoint_rows(rng_x, n_obs - len(x48), excl)
            x_obs = np.vstack([x48.astype(np.intp), extra])
            y_clean = np.array([clean_oracle(r) for r in x_obs], dtype=np.intp)
        rng_n = np.random.default_rng(sid * 31 + round(noise * 1000))
        y_obs = (
            y_clean ^ (rng_n.random(len(y_clean)) < noise).astype(np.intp)
            if noise > 0.0
            else y_clean.copy()
        )
        return x_obs, y_obs, q64.astype(np.intp), t64.astype(np.intp), clean_oracle

    if kind in ("parity4", "fork", "cascade", "major_pairs"):
        g, used, ids, x48, _, _ = inputs(sid, kind, 0.0)
        q64 = draw(g, 16, 64, used).astype(np.intp)
        t64 = truth(q64, kind, ids).astype(np.intp)

        def clean_oracle(row: np.ndarray, _k=kind, _i=ids) -> int:
            return int(truth(row[None, :].astype(np.intp), _k, _i)[0])

        rng_x = np.random.default_rng(sid * 37 + 5)
        if n_obs <= len(x48):
            x_obs = x48[:n_obs].astype(np.intp)
        else:
            excl = {tuple(r.tolist()) for r in x48.astype(np.intp)} | {
                tuple(r.tolist()) for r in q64
            }
            extra = _draw_disjoint_rows(rng_x, n_obs - len(x48), excl)
            x_obs = np.vstack([x48.astype(np.intp), extra])
        y_clean = truth(x_obs, kind, ids).astype(np.intp)
        rng_n = np.random.default_rng(sid * 31 + round(noise * 1000))
        y_obs = (
            y_clean ^ (rng_n.random(len(y_clean)) < noise).astype(np.intp)
            if noise > 0.0
            else y_clean.copy()
        )
        return x_obs, y_obs, q64, t64, clean_oracle

    if kind == "unseen_gated6":
        rng = np.random.default_rng(sid)
        cols = rng.choice(16, 7, replace=False)
        gate, s0, s1 = int(cols[0]), cols[1:4], cols[4:7]
        t0 = rng.integers(0, 2, size=8, dtype=np.intp)
        t1 = rng.integers(0, 2, size=8, dtype=np.intp)
        pw = np.array([1, 2, 4], dtype=np.intp)

        def eval_fn(arr: np.ndarray, _g=gate, _s0=s0, _s1=s1, _t0=t0, _t1=t1, _p=pw) -> np.ndarray:
            return np.where(arr[:, _g], _t1[arr[:, _s1] @ _p], _t0[arr[:, _s0] @ _p]).astype(np.intp)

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

    if kind == "unseen_comp6":
        rng = np.random.default_rng(sid)
        cols = rng.choice(16, 6, replace=False)
        tbl3 = rng.integers(0, 2, size=8, dtype=np.intp)
        while tbl3.sum() in (0, 1, 7, 8):
            tbl3 = rng.integers(0, 2, size=8, dtype=np.intp)

        def eval_fn(arr: np.ndarray, _c=cols, _t=tbl3) -> np.ndarray:
            z0 = arr[:, _c[0]] ^ arr[:, _c[1]]
            z1 = arr[:, _c[2]] & arr[:, _c[3]]
            z2 = arr[:, _c[4]] ^ arr[:, _c[5]]
            return _t[z0 + 2 * z1 + 4 * z2].astype(np.intp)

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

    raise ValueError(f"Unknown family: {kind!r}")


def run_dia73a(out_dir: Path) -> None:
    print("[DIA-73A] Exact parity & speedup benchmark (30 novel worlds, 15% flips)...", flush=True)
    folder = out_dir / "dia73a"
    folder.mkdir(parents=True, exist_ok=True)
    # Warm-up once
    wx, wy, wq, _, wco = build_world(870999999, "novel", 0.15, 48)
    active_discover_fast(wx, wy, wco, budget=4, allow_repeat=False, cand_pool_size=96, seed=1, exclude_rows=wq)

    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in range(30):
            sid = 871000000 + i
            x48, y48, q64, _, clean_oracle = build_world(sid, "novel", 0.15, 48)

            def mk_oracle(off: int, _sid=sid, _co=clean_oracle):
                lr = np.random.default_rng(_sid * 29 + off)
                return lambda row, _lr=lr, _c=_co: int(_c(row) ^ int(_lr.random() < 0.15))

            t0 = perf_counter_ns()
            r_ref = active_discover_bma(
                x48, y48, mk_oracle(7), budget=24, mode="eig_full",
                allow_repeat=False, cand_pool_size=96, seed=sid + 13, exclude_rows=q64,
            )
            ms_ref = (perf_counter_ns() - t0) / 1e6

            t0 = perf_counter_ns()
            r_fast = active_discover_fast(
                x48, y48, mk_oracle(7), budget=24, mode="eig_full",
                allow_repeat=False, cand_pool_size=96, seed=sid + 13, exclude_rows=q64,
            )
            ms_fast = (perf_counter_ns() - t0) / 1e6

            p_ref = noisy_bool_bma(r_ref["final_x"], r_ref["final_y"], q64, EXHAUSTIVE, use_backoff=False)["p"]
            p_fast = r_fast["engine"].predict(q64, use_backoff=False)
            max_eig_diff = max(
                abs(a - b) for a, b in zip(r_ref["max_eig_trace"], r_fast["max_eig_trace"], strict=True)
            )
            max_pred_diff = float(np.max(np.abs(p_ref - p_fast)))
            same_rows = bool(np.array_equal(r_ref["final_x"].astype(np.intp), r_fast["final_x"].astype(np.intp)))
            rec = {
                "sid": sid,
                "ms_ref": round(ms_ref, 3),
                "ms_fast": round(ms_fast, 3),
                "speedup": round(ms_ref / max(ms_fast, 1e-6), 4),
                "max_eig_diff": float(max_eig_diff),
                "max_pred_diff": float(max_pred_diff),
                "same_rows": same_rows,
            }
            f.write(json.dumps(rec) + "\n")
    print("[DIA-73A] Done: 30 worlds.", flush=True)


def run_dia73b(out_dir: Path) -> None:
    print("[DIA-73B] Hierarchical passive scaling (168 worlds)...", flush=True)
    folder = out_dir / "dia73b"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(ALL_FAMILIES):
            for ni_obs, n_obs in enumerate((48, 96)):
                for ni_noise, noise in enumerate((0.0, 0.15)):
                    for rep in range(6):
                        sid = 872000000 + fi * 100000 + ni_obs * 10000 + ni_noise * 1000 + rep
                        x_obs, y_obs, q64, t64, _ = build_world(sid, kind, noise, n_obs)
                        arms: dict[str, Any] = {}
                        for name, tiers in (
                            ("flat_bma", ("flat",)),
                            ("gated_bma", ("flat", "gated")),
                            ("comp_bma", ("flat", "comp")),
                            ("hier_bma", ("flat", "gated", "comp")),
                        ):
                            t0 = perf_counter_ns()
                            res = hierarchical_bma(x_obs, y_obs, q64, tiers=tiers)
                            ms = (perf_counter_ns() - t0) / 1e6
                            arms[name] = {
                                **_score_row(res["p"], t64),
                                "eps_hat": round(res["eps_hat"], 5),
                                "tier_weights": {k: round(v, 4) for k, v in res["tier_weights"].items()},
                                "ms": round(ms, 3),
                            }
                        rng_sh = np.random.default_rng(sid * 17 + 99)
                        y_sh = rng_sh.permutation(y_obs)
                        r_sh = hierarchical_bma(x_obs, y_sh, q64, tiers=("flat", "gated", "comp"))
                        arms["shuffled_hier"] = {
                            **_score_row(r_sh["p"], t64),
                            "eps_hat": round(r_sh["eps_hat"], 5),
                            "tier_weights": {k: round(v, 4) for k, v in r_sh["tier_weights"].items()},
                        }
                        assert len({tuple(r.tolist()) for r in x_obs} & {tuple(r.tolist()) for r in q64}) == 0
                        rec = {
                            "sid": sid,
                            "kind": kind,
                            "is_higher": kind in HIGHER_FAMILIES,
                            "n_obs": n_obs,
                            "noise": noise,
                            "arms": arms,
                        }
                        f.write(json.dumps(rec) + "\n")
                        idx += 1
                        if idx % 28 == 0:
                            print(f"[DIA-73B] Progress {idx}/168 worlds...", flush=True)
    print(f"[DIA-73B] Done: {idx} worlds.", flush=True)


def run_dia73c(out_dir: Path) -> None:
    print("[DIA-73C] Echo-safe active vs passive at N=96 (84 main + 24 echo)...", flush=True)
    folder = out_dir / "dia73c"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "main.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(ALL_FAMILIES):
            for ni_noise, noise in enumerate((0.0, 0.15)):
                for rep in range(6):
                    sid = 873000000 + fi * 10000 + ni_noise * 1000 + rep
                    x96_p, y96_p, q64, t64, clean_oracle = build_world(sid, kind, noise, 96)
                    x48, y48 = x96_p[:48], y96_p[:48]
                    q_set = {tuple(r.tolist()) for r in q64}
                    assert len({tuple(r.tolist()) for r in x96_p} & q_set) == 0

                    arms: dict[str, Any] = {}
                    # Initial 48
                    r48_f = hierarchical_bma(x48, y48, q64, tiers=("flat",))
                    arms["init48_flat"] = {**_score_row(r48_f["p"], t64), "eps_hat": round(r48_f["eps_hat"], 5)}
                    r48_h = hierarchical_bma(x48, y48, q64, tiers=("flat", "gated", "comp"))
                    arms["init48_hier"] = {
                        **_score_row(r48_h["p"], t64),
                        "eps_hat": round(r48_h["eps_hat"], 5),
                        "tier_weights": {k: round(v, 4) for k, v in r48_h["tier_weights"].items()},
                    }
                    # Passive 96
                    r96_f = hierarchical_bma(x96_p, y96_p, q64, tiers=("flat",))
                    arms["passive96_flat"] = {**_score_row(r96_f["p"], t64), "eps_hat": round(r96_f["eps_hat"], 5)}
                    r96_h = hierarchical_bma(x96_p, y96_p, q64, tiers=("flat", "gated", "comp"))
                    arms["passive96_hier"] = {
                        **_score_row(r96_h["p"], t64),
                        "eps_hat": round(r96_h["eps_hat"], 5),
                        "tier_weights": {k: round(v, 4) for k, v in r96_h["tier_weights"].items()},
                    }

                    # Active 96 flat (echo-safe distinct, IncrementalBMA!)
                    def mk_oracle(off: int, _sid=sid, _co=clean_oracle, _ns=noise):
                        lr = np.random.default_rng(_sid * 41 + off)
                        return lambda row, _lr=lr, _c=_co, _n=_ns: int(_c(row) ^ int(_lr.random() < _n))

                    t0 = perf_counter_ns()
                    af = active_discover_fast(
                        x48, y48, mk_oracle(3), budget=48, mode="eig_full",
                        allow_repeat=False, cand_pool_size=96, seed=sid + 11, exclude_rows=q64,
                    )
                    ms_af = (perf_counter_ns() - t0) / 1e6
                    pf_a = af["engine"].predict(q64, use_backoff=False)
                    arms["active96_flat_eig"] = {
                        **_score_row(pf_a, t64),
                        "eps_hat": round(af["engine"].posterior()["eps_hat"], 5),
                        "queries_used": int(af["queries_used"]),
                        "repeat_count": int(af["repeat_count"]),
                        "ms": round(ms_af, 2),
                    }

                    # Active 96 hierarchical (echo-safe distinct!)
                    t0 = perf_counter_ns()
                    ah = active_discover_hier(
                        x48, y48, mk_oracle(3), budget=48,
                        allow_repeat=False, cand_pool_size=96, refresh_every=4,
                        seed=sid + 11, exclude_rows=q64,
                    )
                    ms_ah = (perf_counter_ns() - t0) / 1e6
                    rh_a = hierarchical_bma(ah["final_x"], ah["final_y"], q64, tiers=("flat", "gated", "comp"))
                    arms["active96_hier_eig"] = {
                        **_score_row(rh_a["p"], t64),
                        "eps_hat": round(rh_a["eps_hat"], 5),
                        "tier_weights": {k: round(v, 4) for k, v in rh_a["tier_weights"].items()},
                        "queries_used": int(ah["queries_used"]),
                        "repeat_count": int(ah["repeat_count"]),
                        "ms": round(ms_ah, 2),
                    }

                    # Negative control: shuffled labels
                    rng_sh = np.random.default_rng(sid * 17 + 199)
                    r_sh = hierarchical_bma(x96_p, rng_sh.permutation(y96_p), q64, tiers=("flat", "gated", "comp"))
                    arms["shuffled_hier96"] = {**_score_row(r_sh["p"], t64), "eps_hat": round(r_sh["eps_hat"], 5)}

                    rec = {
                        "sid": sid,
                        "kind": kind,
                        "is_higher": kind in HIGHER_FAMILIES,
                        "noise": noise,
                        "arms": arms,
                    }
                    f.write(json.dumps(rec) + "\n")
                    idx += 1
                    if idx % 14 == 0:
                        print(f"[DIA-73C] Main progress {idx}/84 worlds...", flush=True)

    # Echo stressor: 24 fresh higher-order worlds (cascade + major_pairs x 12, 15% echo noise)
    print("[DIA-73C] Running 24 higher-order echo stressor worlds...", flush=True)
    with gzip.open(folder / "echo.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(("cascade", "major_pairs")):
            for rep in range(12):
                sid = 874000000 + fi * 1000 + rep
                x96_p, y96_p, q64, t64, clean_oracle = build_world(sid, kind, 0.15, 96)
                x48, y48 = x96_p[:48], y96_p[:48]
                base_echo = {tuple(r.tolist()): int(lbl) for r, lbl in zip(x48, y48, strict=True)}

                def mk_echo(off: int, _sid=sid, _co=clean_oracle, _be=base_echo):
                    lr = np.random.default_rng(_sid * 43 + off)
                    memo = dict(_be)

                    def _eo(row, _m=memo, _lr=lr, _c=_co):
                        key = tuple(int(v) for v in row)
                        if key not in _m:
                            _m[key] = int(_c(row) ^ int(_lr.random() < 0.15))
                        return _m[key]

                    return _eo

                or_p = mk_echo(1)
                xp_extra = x96_p[48:]
                yp_extra = np.array([or_p(r) for r in xp_extra], dtype=np.intp)
                rp = hierarchical_bma(
                    np.vstack([x48, xp_extra]), np.concatenate([y48, yp_extra]), q64
                )
                ah = active_discover_hier(
                    x48, y48, mk_echo(2), budget=48,
                    allow_repeat=False, cand_pool_size=96, refresh_every=4,
                    seed=sid + 17, exclude_rows=q64,
                )
                ra = hierarchical_bma(ah["final_x"], ah["final_y"], q64)
                rec = {
                    "sid": sid,
                    "kind": kind,
                    "arms": {
                        "passive96_hier": {**_score_row(rp["p"], t64), "eps_hat": round(rp["eps_hat"], 5)},
                        "active96_hier_eig": {
                            **_score_row(ra["p"], t64),
                            "eps_hat": round(ra["eps_hat"], 5),
                            "repeat_count": int(ah["repeat_count"]),
                        },
                    },
                }
                f.write(json.dumps(rec) + "\n")
    print("[DIA-73C] Done: 84 main + 24 echo worlds.", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--part", choices=("all", "73a", "73b", "73c"), default="all")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter_ns()
    if args.part in ("all", "73a"):
        run_dia73a(args.out_dir)
    if args.part in ("all", "73b"):
        run_dia73b(args.out_dir)
    if args.part in ("all", "73c"):
        run_dia73c(args.out_dir)
    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    print(f"[STUDY-HBMA] COMPLETE part={args.part} wall_s={wall}", flush=True)
    _save_json(args.out_dir / f"timing_{args.part}.json", {"part": args.part, "wall_s": wall})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
