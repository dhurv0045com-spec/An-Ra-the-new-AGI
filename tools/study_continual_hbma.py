"""DIA-76 local CPU studies:
  - DIA-76A (`76a`): Decoupled abstention threshold (`null_prior=0.50`, `abstain_thresh=0.75`)
    & core 6-family noisy 15% confirmation (96 fresh worlds + 96 shuffled controls).
  - DIA-76B (`76b`): Online mid-recovery changepoint re-checking (`t=96, 112, 128`) vs one-shot
    (`t=96`) and passive baselines (48 paired stable/switched higher-order 15% streams = 96 runs).
  - DIA-76C (`76c`): Bounded Bayesian `SkillBank` continual memory (`A->B->A` returning vs
    `A->B->C` novel, 48 paired higher-order 15% streams = 96 runs), including causal
    `naive_pool=True` ablation demonstrating null-tier pooling false recalls.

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

from experiments.nova.continual_hbma import (
    DEFAULT_ABSTAIN_THRESH,
    DEFAULT_CP_SPLITS,
    DEFAULT_GATE_THRESH,
    DEFAULT_NULL_PRIOR,
    DEFAULT_SKILL_MAX_W_NULL,
    DEFAULT_SKILL_TAU,
    BayesianSkillBank,
    calibrated_meta_bma,
    online_drift_recover,
)
from experiments.nova.hbma_v2 import active_discover_hier_v2
from experiments.nova.meta_hbma import active_discover_meta, meta_changepoint_v2
from tools.study_hbma import _draw_disjoint_rows, _score_row, build_world
from tools.study_hbma_v2 import ALL_74B, HIGHER_74B
from tools.study_meta_hbma import DRIFT_FAMILIES

SKILL_FAMILIES = ("cascade", "major_pairs", "unseen_gated6", "unseen_comp6")


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _cal_rec(res: dict[str, Any], t64: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {
        **_score_row(res["p"], t64),
        "w_null": round(float(res["w_null"]), 5),
        "abstain": bool(res["abstain"]),
        "abstain_at_50": bool(res.get("abstain_at_50", res["w_null"] > 0.50)),
        "eps_hat": round(float(res["eps_hat"]), 5),
        "retrieval_hits": int(res["retrieval_hits"]),
    }
    if extra:
        out.update(extra)
    return out


def run_dia76a(out_dir: Path) -> None:
    print("[DIA-76A] Decoupled calibration & core 6-family confirmation (96 worlds)...", flush=True)
    folder = out_dir / "dia76a"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(ALL_74B):
            for rep in range(16):
                sid = 901000000 + fi * 10000 + rep
                x96, y96, q64, t64, co = build_world(sid, kind, 0.15, 96)
                x48, y48 = x96[:48], y96[:48]
                assert len({tuple(r.tolist()) for r in x96} & {tuple(r.tolist()) for r in q64}) == 0

                rp = calibrated_meta_bma(
                    x96, y96, q64,
                    null_prior=DEFAULT_NULL_PRIOR,
                    abstain_thresh=DEFAULT_ABSTAIN_THRESH,
                    use_retrieval=True,
                )

                def mk_or(off: int, _sid=sid, _co=co):
                    lr = np.random.default_rng(_sid * 41 + off)
                    return lambda row, _lr=lr, _c=_co: int(_c(row) ^ int(_lr.random() < 0.15))

                au = active_discover_hier_v2(
                    x48, y48, mk_or(3), budget=48, allow_repeat=False, cand_pool_size=96,
                    refresh_every=4, use_retrieval=True, seed=sid + 11, exclude_rows=q64,
                )
                ru = calibrated_meta_bma(
                    au["final_x"], au["final_y"], q64,
                    null_prior=DEFAULT_NULL_PRIOR,
                    abstain_thresh=DEFAULT_ABSTAIN_THRESH,
                    use_retrieval=True,
                )

                am = active_discover_meta(
                    x48, y48, mk_or(3), budget=48, allow_repeat=False, cand_pool_size=96,
                    null_prior=DEFAULT_NULL_PRIOR, gate_thresh=DEFAULT_GATE_THRESH,
                    refresh_every=4, use_retrieval=True, seed=sid + 11, exclude_rows=q64,
                )
                rm = calibrated_meta_bma(
                    am["final_x"], am["final_y"], q64,
                    null_prior=DEFAULT_NULL_PRIOR,
                    abstain_thresh=DEFAULT_ABSTAIN_THRESH,
                    use_retrieval=True,
                )

                rng_sh = np.random.default_rng(sid * 17 + 699)
                rsh = calibrated_meta_bma(
                    x96, rng_sh.permutation(y96), q64,
                    null_prior=DEFAULT_NULL_PRIOR,
                    abstain_thresh=DEFAULT_ABSTAIN_THRESH,
                    use_retrieval=True,
                )

                f.write(json.dumps({
                    "sid": sid,
                    "kind": kind,
                    "is_higher": kind in HIGHER_74B,
                    "arms": {
                        "passive96_meta": _cal_rec(rp, t64),
                        "active96_ungated_v2": _cal_rec(ru, t64),
                        "active96_meta": _cal_rec(rm, t64, {
                            "explore_steps": int(am["explore_steps"]),
                            "eig_steps": int(am["eig_steps"]),
                        }),
                        "shuffled96_meta": _cal_rec(rsh, t64),
                    },
                }) + "\n")
                idx += 1
                if idx % 24 == 0:
                    print(f"[DIA-76A] Progress {idx}/96 worlds...", flush=True)
    print(f"[DIA-76A] Done: {idx} worlds.", flush=True)


def run_dia76b(out_dir: Path) -> None:
    print("[DIA-76B] Online drift recovery vs one-shot (48 paired worlds = 96 runs)...", flush=True)
    folder = out_dir / "dia76b"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind_b in enumerate(DRIFT_FAMILIES):
            kind_a = DRIFT_FAMILIES[(fi + 1) % len(DRIFT_FAMILIES)]
            for rep in range(16):
                sid = 902000000 + fi * 10000 + rep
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
                    r_full = calibrated_meta_bma(x_full_p, y_full_p, q64, use_retrieval=False)
                    r_rec = calibrated_meta_bma(
                        np.vstack([x96[48:], x_extra32]),
                        np.concatenate([y_init[48:], y_extra32]),
                        q64,
                        use_retrieval=False,
                    )
                    cp_p = meta_changepoint_v2(
                        x_full_p, y_full_p, q64,
                        splits=DEFAULT_CP_SPLITS, p_switch=0.25,
                        null_prior=DEFAULT_NULL_PRIOR, use_retrieval=False,
                    )

                    # One-shot DIA-75 baseline: detect only at t=96
                    cp_0 = meta_changepoint_v2(
                        x96, y_init, None,
                        splits=DEFAULT_CP_SPLITS, p_switch=0.25,
                        null_prior=DEFAULT_NULL_PRIOR, use_retrieval=False,
                    )
                    off = 0 if cond == "stable" else 1
                    lr_one = np.random.default_rng(sid * 53 + off)
                    am_one = active_discover_meta(
                        cp_0["suffix_x"],
                        cp_0["suffix_y"],
                        lambda row, _lr=lr_one, _c=co_b: int(_c(row) ^ int(_lr.random() < 0.15)),
                        budget=32,
                        allow_repeat=False,
                        null_prior=DEFAULT_NULL_PRIOR,
                        gate_thresh=DEFAULT_GATE_THRESH,
                        cand_pool_size=96,
                        refresh_every=4,
                        use_retrieval=False,
                        seed=sid + 31,
                        exclude_rows=np.vstack([q64, x96]),
                    )
                    r_one = calibrated_meta_bma(am_one["final_x"], am_one["final_y"], q64, use_retrieval=False)

                    # Online DIA-76: re-check at t=96, 112, 128
                    lr_on = np.random.default_rng(sid * 53 + off)
                    am_on = online_drift_recover(
                        x96,
                        y_init,
                        lambda row, _lr=lr_on, _c=co_b: int(_c(row) ^ int(_lr.random() < 0.15)),
                        budget=32,
                        chunk_size=16,
                        splits=DEFAULT_CP_SPLITS,
                        p_switch=0.25,
                        null_prior=DEFAULT_NULL_PRIOR,
                        abstain_thresh=DEFAULT_ABSTAIN_THRESH,
                        gate_thresh=DEFAULT_GATE_THRESH,
                        cand_pool_size=96,
                        refresh_every=4,
                        use_retrieval=False,
                        seed=sid + 31,
                        exclude_rows=q64,
                    )
                    r_on = calibrated_meta_bma(am_on["final_x"], am_on["final_y"], q64, use_retrieval=False)

                    f.write(json.dumps({
                        "sid": sid,
                        "kind_b": kind_b,
                        "kind_a": kind_a,
                        "condition": cond,
                        "arms": {
                            "full_passive": _cal_rec(r_full, t64),
                            "recent48_passive": _cal_rec(r_rec, t64),
                            "meta_cp_passive": _cal_rec(
                                {
                                    "p": cp_p["p"],
                                    "w_null": cp_p["w_null"],
                                    "abstain": bool(cp_p["w_null"] > DEFAULT_ABSTAIN_THRESH),
                                    "abstain_at_50": bool(cp_p["w_null"] > 0.50),
                                    "eps_hat": cp_p["eps_hat"],
                                    "retrieval_hits": 0,
                                },
                                t64,
                                {"switched": bool(cp_p["switched"]), "best_split": int(cp_p["best_split"])},
                            ),
                            "meta_cp_oneshot_active": _cal_rec(r_one, t64, {
                                "switched": bool(cp_0["switched"]),
                                "best_split": int(cp_0["best_split"]),
                                "detect_at": 96 if cp_0["switched"] else 0,
                                "explore_steps": int(am_one["explore_steps"]),
                                "eig_steps": int(am_one["eig_steps"]),
                            }),
                            "meta_cp_online_active": _cal_rec(r_on, t64, {
                                "switched": bool(am_on["switched"]),
                                "best_split": int(am_on["best_split"]),
                                "detect_at": int(am_on["detect_at"]),
                                "explore_steps": int(am_on["explore_steps"]),
                                "eig_steps": int(am_on["eig_steps"]),
                            }),
                        },
                    }) + "\n")
                idx += 1
                if idx % 12 == 0:
                    print(f"[DIA-76B] Progress {idx}/48 paired worlds...", flush=True)
    print(f"[DIA-76B] Done: {idx} paired worlds (96 runs).", flush=True)


def run_dia76c(out_dir: Path) -> None:
    print("[DIA-76C] Bounded Bayesian SkillBank continual memory (48 paired worlds = 96 runs)...", flush=True)
    folder = out_dir / "dia76c"
    folder.mkdir(parents=True, exist_ok=True)
    idx = 0
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, fam_a in enumerate(SKILL_FAMILIES):
            fam_b = SKILL_FAMILIES[(fi + 1) % len(SKILL_FAMILIES)]
            fam_c = SKILL_FAMILIES[(fi + 2) % len(SKILL_FAMILIES)]
            for rep in range(12):
                sid = 903000000 + fi * 10000 + rep
                xA, yA, qA, tA, coA = build_world(sid, fam_a, 0.15, 96)
                xB, yB, _, _, _ = build_world(sid + 100000, fam_b, 0.15, 64)
                xC, yC, qC, tC, coC = build_world(sid + 200000, fam_c, 0.15, 32)
                assert len({tuple(r.tolist()) for r in xA} & {tuple(r.tolist()) for r in qA}) == 0
                assert len({tuple(r.tolist()) for r in xC} & {tuple(r.tolist()) for r in qC}) == 0

                bank_safe = BayesianSkillBank(
                    max_slots=4,
                    tau_recall=DEFAULT_SKILL_TAU,
                    max_w_null_pool=DEFAULT_SKILL_MAX_W_NULL,
                    null_prior=DEFAULT_NULL_PRIOR,
                    abstain_thresh=DEFAULT_ABSTAIN_THRESH,
                    use_retrieval=False,
                )
                bank_safe.archive(xA[:64], yA[:64], label="A", max_rows=64)
                bank_safe.archive(xB[:64], yB[:64], label="B", max_rows=64)

                bank_naive = BayesianSkillBank(
                    max_slots=4,
                    tau_recall=DEFAULT_SKILL_TAU,
                    max_w_null_pool=DEFAULT_SKILL_MAX_W_NULL,
                    null_prior=DEFAULT_NULL_PRIOR,
                    abstain_thresh=DEFAULT_ABSTAIN_THRESH,
                    use_retrieval=False,
                )
                bank_naive.archive(xA[:64], yA[:64], label="A", max_rows=64)
                bank_naive.archive(xB[:64], yB[:64], label="B", max_rows=64)

                cases = (
                    ("returning", fam_a, xA[64:96], yA[64:96], qA, tA, coA),
                    ("novel", fam_c, xC, yC, qC, tC, coC),
                )
                for cond, fam_cur, x_ep, y_ep, q_ep, t_ep, co_ep in cases:
                    off = 11 if cond == "returning" else 23

                    def mk_or(_sid=sid, _off=off, _c=co_ep):
                        lr = np.random.default_rng(_sid * 59 + _off)
                        return lambda row, _lr=lr, _co=_c: int(_co(row) ^ int(_lr.random() < 0.15))

                    r_fr32 = calibrated_meta_bma(x_ep, y_ep, q_ep, use_retrieval=False)

                    am_fr = active_discover_meta(
                        x_ep, y_ep, mk_or(),
                        budget=32, allow_repeat=False,
                        null_prior=DEFAULT_NULL_PRIOR, gate_thresh=DEFAULT_GATE_THRESH,
                        cand_pool_size=96, refresh_every=4, use_retrieval=False,
                        seed=sid + off, exclude_rows=q_ep,
                    )
                    r_fr64 = calibrated_meta_bma(am_fr["final_x"], am_fr["final_y"], q_ep, use_retrieval=False)

                    ep_naive = bank_naive.continual_active_episode(
                        x_ep, y_ep, mk_or(), q_ep,
                        budget=32, naive_pool=True, naive_tau=2.0,
                        cand_pool_size=96, refresh_every=4,
                        seed=sid + off, exclude_rows=q_ep,
                    )
                    ep_safe = bank_safe.continual_active_episode(
                        x_ep, y_ep, mk_or(), q_ep,
                        budget=32, naive_pool=False,
                        cand_pool_size=96, refresh_every=4,
                        seed=sid + off, exclude_rows=q_ep,
                    )

                    def _bank_meta(ep: dict[str, Any], *, is_final: bool) -> dict[str, Any]:
                        out = {
                            "recalled": bool(ep["recalled"]),
                            "correct_slot": bool(ep["recalled"] and ep["slot_label"] == "A"),
                            "slot_label": str(ep["slot_label"]),
                            "best_bf": round(float(ep["best_bf"]), 5) if np.isfinite(ep["best_bf"]) else -999.0,
                            "pooled_w_null": round(float(ep["pooled_w_null"]), 5),
                        }
                        if is_final:
                            out["explore_steps"] = int(ep["explore_steps"])
                            out["eig_steps"] = int(ep["eig_steps"])
                        return out

                    f.write(json.dumps({
                        "sid": sid,
                        "fam_a": fam_a,
                        "fam_b": fam_b,
                        "fam_c": fam_c,
                        "fam_cur": fam_cur,
                        "condition": cond,
                        "arms": {
                            "fresh_passive32": _cal_rec(r_fr32, t_ep),
                            "naive_bank_passive32": _cal_rec(ep_naive["immediate"], t_ep, _bank_meta(ep_naive, is_final=False)),
                            "skillbank_passive32": _cal_rec(ep_safe["immediate"], t_ep, _bank_meta(ep_safe, is_final=False)),
                            "fresh_active64": _cal_rec(r_fr64, t_ep, {
                                "explore_steps": int(am_fr["explore_steps"]),
                                "eig_steps": int(am_fr["eig_steps"]),
                            }),
                            "naive_bank_active64": _cal_rec(ep_naive["final"], t_ep, _bank_meta(ep_naive, is_final=True)),
                            "skillbank_active64": _cal_rec(ep_safe["final"], t_ep, _bank_meta(ep_safe, is_final=True)),
                        },
                    }) + "\n")
                idx += 1
                if idx % 12 == 0:
                    print(f"[DIA-76C] Progress {idx}/48 paired worlds...", flush=True)
    print(f"[DIA-76C] Done: {idx} paired worlds (96 runs).", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--part", choices=("all", "76a", "76b", "76c"), default="all")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter_ns()
    if args.part in ("all", "76a"):
        run_dia76a(args.out_dir)
    if args.part in ("all", "76b"):
        run_dia76b(args.out_dir)
    if args.part in ("all", "76c"):
        run_dia76c(args.out_dir)
    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    _save_json(args.out_dir / f"timing_{args.part}.json", {"part": args.part, "wall_s": wall})
    print(f"[DIA-76] Finished part={args.part} in {wall:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
