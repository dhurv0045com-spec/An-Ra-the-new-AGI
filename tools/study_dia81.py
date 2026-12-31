"""DIA-81 study runner: Active falsification, rival counterexamples & surprise switch detection.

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

from experiments.nova.active_falsifier import (
    POLICIES,
    WIDE_FAMILIES,
    build_ambiguous_rival_world,
    build_d16_world,
    decoupled_wide_active_discover,
    eval_d16_result,
    group_posterior_weight,
    run_policy_episode,
)
from experiments.nova.calibrated_wide import build_control_world, score_prediction
from experiments.nova.neuro_bma import (
    NovaScoutV2,
    build_wide_world,
    load_scout,
    neuro_bma_active_discover,
)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _fit_learned_policy(out_dir: Path) -> np.ndarray:
    """Fit 5-dim linear query-value weights on 12 disjoint D=16 training worlds (seeds 950M)."""
    cands = [
        np.array([1.0, 0.3, 1.0, 0.1, 0.0], dtype=np.float64),
        np.array([1.5, 0.6, 1.2, 0.2, 0.0], dtype=np.float64),
        np.array([0.8, 0.8, 0.9, 0.3, 0.0], dtype=np.float64),
        np.array([1.0, 0.2, 2.0, 0.1, 0.0], dtype=np.float64),
    ]
    def cost_fn(r: np.ndarray) -> float:
        return 1.0 + 0.25 * float(r[:8].sum())

    best_w = cands[0]
    best_acc = -1.0
    for w in cands:
        accs = []
        for fi, kind in enumerate(WIDE_FAMILIES):
            for rep in range(2):
                sid = 950100000 + fi * 100 + rep
                xi, yi, q, t, co, _ = build_d16_world(sid, kind, 0.15, 24, 32)
                lr = np.random.default_rng(sid * 31 + 1)
                ep = run_policy_episode(
                    "learned_policy", xi, yi,
                    lambda r, _lr=lr, _c=co: int(_c(r) ^ int(_lr.random() < 0.15)),
                    budget_cost=28.0, max_queries=32, cost_fn=cost_fn, seed=sid,
                    exclude_rows=q, learned_weights=w,
                )
                accs.append(eval_d16_result(ep, q, t)["correct"] / 32.0)
        m = float(np.mean(accs))
        if m > best_acc:
            best_acc = m
            best_w = w
    _save_json(out_dir / "learned_policy_weights.json", {"weights": best_w.tolist(), "train_acc": round(best_acc, 4)})
    print(f"  [Learned policy] w={best_w.tolist()} train_acc={100*best_acc:.1f}%", flush=True)
    return best_w


def _run_d16_env(out_dir: Path, name: str, w_pol: np.ndarray) -> None:
    folder = out_dir / "envs"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"[DIA-81] Running {name}...", flush=True)

    with gzip.open(folder / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
        if name == "unequal_cost_d16":
            def cost_fn(r: np.ndarray) -> float:
                return 1.0 + 0.25 * float(r[:8].sum())

            for fi, kind in enumerate(WIDE_FAMILIES):
                for rep in range(8):
                    sid = 951000000 + fi * 10000 + rep
                    xi, yi, q, t, co, _ = build_d16_world(sid, kind, 0.15, 24, 64)
                    arms = {}
                    for pol in POLICIES:
                        lr = np.random.default_rng(sid * 37 + 3)
                        ep = run_policy_episode(
                            pol, xi, yi,
                            lambda r, _lr=lr, _c=co: int(_c(r) ^ int(_lr.random() < 0.15)),
                            budget_cost=48.0, max_queries=64, cost_fn=cost_fn, seed=sid + 11,
                            exclude_rows=q, learned_weights=w_pol,
                            switch_cusum_thresh=999.0,  # static environment
                        )
                        arms[pol] = eval_d16_result(ep, q, t)
                    f.write(json.dumps({"sid": sid, "kind": kind, "arms": arms}) + "\n")

        elif name == "noisy_delayed_d16":
            for fi, kind in enumerate(WIDE_FAMILIES):
                for rep in range(8):
                    sid = 951500000 + fi * 10000 + rep
                    xi, yi, q, t, co, _ = build_d16_world(sid, kind, 0.20, 24, 64)
                    arms = {}
                    for pol in POLICIES:
                        lr = np.random.default_rng(sid * 37 + 5)
                        ep = run_policy_episode(
                            pol, xi, yi,
                            lambda r, _lr=lr, _c=co: int(_c(r) ^ int(_lr.random() < 0.20)),
                            budget_cost=32.0, max_queries=32, batch_size=8, seed=sid + 13,
                            exclude_rows=q, learned_weights=w_pol, switch_cusum_thresh=999.0,
                        )
                        arms[pol] = eval_d16_result(ep, q, t)
                    f.write(json.dumps({"sid": sid, "kind": kind, "arms": arms}) + "\n")

        elif name == "echo_trap_d16":
            for fi, kind in enumerate(WIDE_FAMILIES):
                for rep in range(6):
                    sid = 952000000 + fi * 10000 + rep
                    xi, yi, q, t, co, _ = build_d16_world(sid, kind, 0.20, 24, 64)
                    arms = {}
                    for pol in POLICIES:
                        cache: dict[bytes, int] = {r.astype(np.int8).tobytes(): int(yv) for r, yv in zip(xi, yi, strict=True)}
                        lr = np.random.default_rng(sid * 37 + 7)
                        def echo_or(r: np.ndarray, _ca=cache, _lr=lr, _c=co) -> int:
                            k = r.astype(np.int8).tobytes()
                            if k not in _ca:
                                _ca[k] = int(_c(r) ^ int(_lr.random() < 0.20))
                            return _ca[k]
                        ep = run_policy_episode(
                            pol, xi, yi, echo_or,
                            budget_cost=32.0, max_queries=32, seed=sid + 17,
                            exclude_rows=q, learned_weights=w_pol,
                            allow_repeat_echo_trap=True, switch_cusum_thresh=999.0,
                        )
                        arms[pol] = eval_d16_result(ep, q, t)
                    f.write(json.dumps({"sid": sid, "kind": kind, "arms": arms}) + "\n")

        elif name == "ambiguous_rival_d16":
            for rep in range(48):
                sid = 952500000 + rep
                xi, yi, q, t, co, _true_g, decoy_g = build_ambiguous_rival_world(sid, flip_rate=0.05, n_init=24, n_test=64)
                arms = {}
                for pol in POLICIES:
                    lr = np.random.default_rng(sid * 37 + 9)
                    ep = run_policy_episode(
                        pol, xi, yi,
                        lambda r, _lr=lr, _c=co: int(_c(r) ^ int(_lr.random() < 0.05)),
                        budget_cost=24.0, max_queries=24, seed=sid + 19,
                        exclude_rows=q, learned_weights=w_pol,
                        decoy_probe_fn=lambda eng, _dg=decoy_g: group_posterior_weight(eng, _dg),
                        switch_cusum_thresh=999.0,
                    )
                    arms[pol] = eval_d16_result(ep, q, t)
                f.write(json.dumps({"sid": sid, "kind": "ambiguous_rival", "arms": arms}) + "\n")

        elif name == "switching_mechanism_d16":
            # 48 switched worlds + 24 stable FA controls
            for fi, kind in enumerate(WIDE_FAMILIES):
                for rep in range(8):
                    sid = 953000000 + fi * 10000 + rep
                    kind2 = WIDE_FAMILIES[(fi + 1) % len(WIDE_FAMILIES)]
                    xi, yi, _, _, co1, _ = build_d16_world(sid, kind, 0.15, 24, 16)
                    _, _, q2, t2, co2, _ = build_d16_world(sid + 200000, kind2, 0.15, 16, 64)
                    arms = {}
                    for pol in POLICIES:
                        st = {"n": 0}
                        lr = np.random.default_rng(sid * 41 + 11)
                        def sw_or(r: np.ndarray, _st=st, _lr=lr, _c1=co1, _c2=co2) -> int:
                            _st["n"] += 1
                            base = _c1(r) if _st["n"] <= 24 else _c2(r)
                            return int(base ^ int(_lr.random() < 0.15))
                        ep = run_policy_episode(
                            pol, xi, yi, sw_or,
                            budget_cost=48.0, max_queries=48, seed=sid + 23,
                            exclude_rows=q2, learned_weights=w_pol,
                            switch_cusum_thresh=4.2, switch_drift=0.08, switch_min_obs=4,
                        )
                        arms[pol] = eval_d16_result(ep, q2, t2)
                    f.write(json.dumps({"sid": sid, "kind": kind, "switched": True, "arms": arms}) + "\n")
            for fi, kind in enumerate(WIDE_FAMILIES):
                for rep in range(4):
                    sid = 953200000 + fi * 10000 + rep
                    xi, yi, q1, t1, co1, _ = build_d16_world(sid, kind, 0.15, 24, 64)
                    arms = {}
                    for pol in ("standard_eig", "active_falsifier"):
                        lr = np.random.default_rng(sid * 41 + 13)
                        ep = run_policy_episode(
                            pol, xi, yi,
                            lambda r, _lr=lr, _c1=co1: int(_c1(r) ^ int(_lr.random() < 0.15)),
                            budget_cost=48.0, max_queries=48, seed=sid + 29,
                            exclude_rows=q1, learned_weights=w_pol,
                            switch_cusum_thresh=4.2, switch_drift=0.08, switch_min_obs=4,
                        )
                        arms[pol] = eval_d16_result(ep, q1, t1)
                    f.write(json.dumps({"sid": sid, "kind": kind, "switched": False, "arms": arms}) + "\n")


def _run_wide_d64(out_dir: Path, scout_g1: NovaScoutV2, device: str) -> None:
    print("[DIA-81] Running wide_decoupled_d64 (36 structured + 24 fair Bernoulli)...", flush=True)
    folder = out_dir / "envs"
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / "wide_decoupled_d64.jsonl.gz", "wt", encoding="utf-8") as f:
        for fi, kind in enumerate(WIDE_FAMILIES):
            for rep in range(6):
                sid = 953500000 + fi * 10000 + rep
                x96, y96, q64, t64, co, wires = build_wide_world(sid, kind, 64, 0.15, 96, 64)
                x48, y48 = x96[:48], y96[:48]
                lr1 = np.random.default_rng(sid * 47 + 3)
                r_d78 = neuro_bma_active_discover(
                    scout_g1, x48, y48,
                    lambda r, _lr=lr1, _c=co: int(_c(r) ^ int(_lr.random() < 0.15)),
                    q64, budget=48, rescout_every=24, k=16, seed=sid + 11, exclude_rows=q64, device=device,
                )
                lr2 = np.random.default_rng(sid * 47 + 3)
                r_af = decoupled_wide_active_discover(
                    scout_g1, x48, y48,
                    lambda r, _lr=lr2, _c=co: int(_c(r) ^ int(_lr.random() < 0.15)),
                    q64, budget=48, rescout_every=24, k=16, seed=sid + 11, exclude_rows=q64, device=device,
                )
                f.write(json.dumps({
                    "sid": sid,
                    "kind": kind,
                    "is_null": False,
                    "dia78_active": score_prediction(r_d78["p"], t64, r_d78, wires),
                    "active_falsifier": score_prediction(r_af["p"], t64, r_af, wires),
                }) + "\n")

        for rep in range(24):
            sid = 953800000 + rep
            xb, yb, qb, tb, _ = build_control_world(sid, "bernoulli_fair", 64, 96, 64)
            lr_b = np.random.default_rng(sid * 53 + 1)
            r_d78 = neuro_bma_active_discover(
                scout_g1, xb[:48], yb[:48],
                lambda _r, _lr=lr_b: int(_lr.integers(0, 2)),
                qb, budget=48, rescout_every=24, k=16, seed=sid + 11, exclude_rows=qb, device=device,
            )
            lr_b2 = np.random.default_rng(sid * 53 + 1)
            r_af = decoupled_wide_active_discover(
                scout_g1, xb[:48], yb[:48],
                lambda _r, _lr=lr_b2: int(_lr.integers(0, 2)),
                qb, budget=48, rescout_every=24, k=16, seed=sid + 11, exclude_rows=qb, device=device,
            )
            f.write(json.dumps({
                "sid": sid,
                "kind": "bernoulli_fair",
                "is_null": True,
                "dia78_active": score_prediction(r_d78["p"], tb, r_d78, None),
                "active_falsifier": score_prediction(r_af["p"], tb, r_af, None),
            }) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--nova78-dir", type=Path, default=Path(r"C:\Users\ankit\Downloads\An-Ra-the-new-AGI-1\Nova78-20261231"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scout_g1 = load_scout(args.nova78_dir / "models" / "scout_g1.pt", device=device)
    t0 = perf_counter_ns()
    w_pol = _fit_learned_policy(args.out_dir)
    for ename in ("unequal_cost_d16", "noisy_delayed_d16", "echo_trap_d16", "ambiguous_rival_d16", "switching_mechanism_d16"):
        _run_d16_env(args.out_dir, ename, w_pol)
    _run_wide_d64(args.out_dir, scout_g1, device)
    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    _save_json(args.out_dir / "timing.json", {"wall_s": wall, "device": device})
    print(f"[DIA-81] Finished all 6 envs in {wall:.2f}s (device={device})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
