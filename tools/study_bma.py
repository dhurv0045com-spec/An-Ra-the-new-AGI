"""DIA-72 local CPU studies:
  - DIA-72A (`fixed_readout`): Fixed proposals across Beta-Hamming, Beta-Table-BMA,
    Shared-Noise Table BMA (raw & backoff), plus `oracle_injected` diagnostic.
  - DIA-72B (`active_noise`): Equal 72-label active vs passive across 0%, 15%, 30% flips
    spanning 6 families (`parity3`, `parity4`, `reuse`, `cascade`, `fork`, `novel`).
  - DIA-72C (`stressors`): Echo vs independent noise, EIG early stopping, and unmarked
    96-row context switches (`bma_changepoint` vs `beta_changepoint`).

Writes all raw world receipts outside Git to `<out_dir>`.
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

from experiments.nova.agent import Agent
from experiments.nova.bma import (
    active_discover_bma,
    beta_changepoint,
    beta_table_bma,
    bma_changepoint,
    noisy_bool_bma,
)
from experiments.nova.model import Nova
from experiments.nova.routes import (
    Packed,
    augment,
    exhaustive,
    extend,
    fast_posterior,
    rank,
    retrieve,
)
from tools.prism_transfer import world
from tools.study_prism import KINDS, draw, inputs, truth, wires
from tools.train_scout import SEEDS as SCOUT_SEEDS
from tools.train_scout import restore as restore_scout

EXHAUSTIVE = exhaustive()


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _score_row(p: np.ndarray, t: np.ndarray, inc: np.ndarray | None, support: list[int]) -> dict[str, Any]:
    pred_bin = (np.asarray(p, dtype=np.float64) >= 0.5).astype(np.intp)
    tgt = np.asarray(t, dtype=np.intp)
    correct = int((pred_bin == tgt).sum())
    sq = float(((np.asarray(p, dtype=np.float64) - tgt) ** 2).sum())
    out: dict[str, Any] = {
        "correct": correct,
        "n_q": len(tgt),
        "exact": int(correct == len(tgt)),
        "squared": round(sq, 8),
    }
    if inc is not None:
        top = sorted(np.argsort(-np.asarray(inc, dtype=np.float64), kind="stable")[: len(support)].tolist())
        out["support_hit"] = int(top == sorted(support))
    return out


def _sparse_energy_groups(x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    order = rank("energy", torch.from_numpy(x).float()[None], torch.from_numpy(y).float()[None])
    g = extend(x.astype(np.float32), y.astype(np.intp), order)
    hits, _ = retrieve(x.astype(np.float32), y.astype(np.intp))
    return augment(g, hits)


def _sparse_pair_groups(x: np.ndarray, y: np.ndarray, packed: Packed) -> list[np.ndarray]:
    order = np.argsort(-packed(x.astype(np.float32), y.astype(np.intp)), kind="stable")
    g = extend(x.astype(np.float32), y.astype(np.intp), order)
    hits, _ = retrieve(x.astype(np.float32), y.astype(np.intp))
    return augment(g, hits)


def _inject_true_group(groups: list[np.ndarray], support: list[int]) -> list[np.ndarray]:
    k = len(support)
    if k < 1 or k > 4:
        return groups
    arr = np.asarray(sorted(support), dtype=np.intp)
    cur = groups[k - 1]
    if len(cur) > 0 and bool((cur == arr).all(1).any()):
        return groups
    out = [g.copy() for g in groups]
    out[k - 1] = np.vstack([cur, arr[None, :]]) if len(cur) else arr[None, :]
    return out


def _load_scout_models(repo_parent: Path) -> list[Packed]:
    scout_dir = repo_parent / "Nova71-20261231" / "models"
    if not scout_dir.is_dir():
        return []
    out = []
    for s in SCOUT_SEEDS:
        p = scout_dir / f"pair-{s}"
        if (p / "fit.json").is_file():
            out.append(Packed(restore_scout(p)))
    return out


def _eval_verifiers_on_groups(x: np.ndarray, y: np.ndarray, q: np.ndarray, t: np.ndarray, support: list[int], groups: list[np.ndarray]) -> dict[str, Any]:
    xf = x.astype(np.float32)
    yi = y.astype(np.intp)
    qf = q.astype(np.float32)
    res: dict[str, Any] = {}

    t0 = perf_counter_ns()
    z_old = fast_posterior(xf, yi, groups)
    p_old = Nova.predict(torch.from_numpy(xf)[None], torch.from_numpy(yi.astype(np.float32))[None], torch.from_numpy(qf)[None], z_old)[0].numpy()
    inc_old = torch.sigmoid(z_old[0]).numpy()
    res["beta_hamming"] = {**_score_row(p_old, t, inc_old, support), "ms": round((perf_counter_ns() - t0) / 1e6, 3)}

    t0 = perf_counter_ns()
    rb = beta_table_bma(x, yi, q, groups, use_backoff=True)
    res["beta_table_bma"] = {**_score_row(rb["p"], t, rb["inclusion"], support), "ms": round((perf_counter_ns() - t0) / 1e6, 3)}

    t0 = perf_counter_ns()
    rn_raw = noisy_bool_bma(x, yi, q, groups, use_backoff=False)
    res["noisy_bma_raw"] = {**_score_row(rn_raw["p"], t, rn_raw["inclusion"], support), "eps_hat": round(rn_raw["eps_hat"], 5), "ms": round((perf_counter_ns() - t0) / 1e6, 3)}

    t0 = perf_counter_ns()
    rn = noisy_bool_bma(x, yi, q, groups, use_backoff=True)
    res["noisy_bma"] = {**_score_row(rn["p"], t, rn["inclusion"], support), "eps_hat": round(rn["eps_hat"], 5), "ms": round((perf_counter_ns() - t0) / 1e6, 3)}
    return res


def run_dia72a(out_dir: Path, repo_parent: Path) -> None:
    print("[DIA-72A] Starting fixed-proposal readout study...", flush=True)
    folder = out_dir / "dia72a"
    folder.mkdir(parents=True, exist_ok=True)
    scouts = _load_scout_models(repo_parent)
    print(f"[DIA-72A] Loaded {len(scouts)} frozen DIA-71 Scout pair models.", flush=True)

    # Panel A1: 160 unfamiliar 4-input rules x (0%, 15%) = 320 worlds
    a1_rows = []
    with gzip.open(folder / "panel_a1.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in range(160):
            sid = 851000000 + i
            x, q, ids, _, t, ys = world(sid)
            sup = sorted(int(c) for c in ids[:4])
            for ni, noise in enumerate((0.0, 0.15)):
                y = ys[ni].astype(np.intp)
                g_en = _sparse_energy_groups(x, y)
                g_or = _inject_true_group(g_en, sup)
                prods: dict[str, Any] = {
                    "exhaustive": _eval_verifiers_on_groups(x, y, q, t, sup, EXHAUSTIVE),
                    "adaptive_energy": _eval_verifiers_on_groups(x, y, q, t, sup, g_en),
                    "oracle_injected": _eval_verifiers_on_groups(x, y, q, t, sup, g_or),
                }
                energy_hit = int(any(len(g_en[3]) > 0 and (g_en[3] == np.asarray(sup)).all(1).any() for _ in (0,)))
                if scouts:
                    # Average metrics across the 3 frozen Scout pair seeds cleanly via saved probs
                    acc_by_v = {v: [] for v in ("beta_hamming", "beta_table_bma", "noisy_bma_raw", "noisy_bma")}
                    for sc in scouts:
                        gs = _sparse_pair_groups(x, y, sc)
                        ev = _eval_verifiers_on_groups(x, y, q, t, sup, gs)
                        for v, bucket in acc_by_v.items():
                            bucket.append(ev[v])
                    prods["adaptive_pair"] = {
                        v: {
                            "correct": float(np.mean([d["correct"] for d in ds])),
                            "n_q": len(t),
                            "exact": float(np.mean([d["exact"] for d in ds])),
                            "squared": round(float(np.mean([d["squared"] for d in ds])), 8),
                            "support_hit": float(np.mean([d["support_hit"] for d in ds])),
                            "ms": round(float(np.mean([d["ms"] for d in ds])), 3),
                        }
                        for v, ds in acc_by_v.items()
                    }
                row = {"sid": sid, "base_id": i, "kind": "novel", "noise": noise, "energy_hit": energy_hit, "proposals": prods}
                f.write(json.dumps(row) + "\n")
                a1_rows.append(row)
    print(f"[DIA-72A] Panel A1 done: {len(a1_rows)} worlds.", flush=True)

    # Panel A2: 144 fresh mixed-family worlds (6 DIA-70 families + 2x novel) x (0%, 15%)
    a2_rows = []
    with gzip.open(folder / "panel_a2.jsonl.gz", "wt", encoding="utf-8") as f:
        for j, kind in enumerate((*KINDS, "novel", "novel")):
            for ni, noise in enumerate((0.0, 0.15)):
                for i in range(9):
                    sid = 852000000 + 10000 * j + 1000 * ni + i
                    if kind == "novel":
                        x, q, ids, _, t, ys = world(sid)
                        y = ys[ni].astype(np.intp)
                        sup = sorted(int(c) for c in ids[:4])
                    else:
                        g, used, ids, x, y, _ = inputs(sid, kind, noise)
                        q = draw(g, 16, 64, used)
                        t = truth(q, kind, ids)
                        sup = sorted(int(c) for c in (ids[:4] if kind == "fork" else wires(kind, ids)))
                    g_en = _sparse_energy_groups(x, y)
                    g_or = _inject_true_group(g_en, sup) if len(sup) <= 4 else g_en
                    prods = {
                        "exhaustive": _eval_verifiers_on_groups(x, y, q, t, sup, EXHAUSTIVE),
                        "adaptive_energy": _eval_verifiers_on_groups(x, y, q, t, sup, g_en),
                        "oracle_injected": _eval_verifiers_on_groups(x, y, q, t, sup, g_or),
                    }
                    row = {"sid": sid, "kind": kind, "noise": noise, "support_len": len(sup), "proposals": prods}
                    f.write(json.dumps(row) + "\n")
                    a2_rows.append(row)
    print(f"[DIA-72A] Panel A2 done: {len(a2_rows)} worlds.", flush=True)


def _build_b_world(sid: int, kind: str, noise: float):
    if kind == "novel":
        x48, q64, ids, tbl, t64, ys = world(sid)
        y48 = ys[0].astype(np.intp)
        rng_n = np.random.default_rng(sid * 31 + round(noise * 1000))
        if noise > 0:
            y48 = y48 ^ (rng_n.random(len(y48)) < noise).astype(np.intp)
        sup = sorted(int(c) for c in ids[:4])
        sup4 = ids[:4]

        def clean_oracle(row_1d: np.ndarray) -> int:
            code = int(row_1d[sup4] @ np.array([1, 2, 4, 8], dtype=np.intp))
            return int(tbl[code])

        return x48.astype(np.intp), y48, q64.astype(np.intp), t64.astype(np.intp), sup, clean_oracle

    g, used, ids, x48, _, _ = inputs(sid, kind, 0.0)
    q64 = draw(g, 16, 64, used).astype(np.intp)
    t64 = truth(q64, kind, ids).astype(np.intp)
    y_clean = truth(x48, kind, ids).astype(np.intp)
    rng_n = np.random.default_rng(sid * 31 + round(noise * 1000))
    y48 = y_clean ^ (rng_n.random(len(y_clean)) < noise).astype(np.intp) if noise > 0 else y_clean.copy()
    sup = sorted(int(c) for c in (ids[:4] if kind == "fork" else wires(kind, ids)))

    def clean_oracle(row_1d: np.ndarray) -> int:
        return int(truth(row_1d[None, :].astype(np.intp), kind, ids)[0])

    return x48.astype(np.intp), y48, q64, t64, sup, clean_oracle


def run_dia72b(out_dir: Path) -> None:
    print("[DIA-72B] Starting active-vs-passive noise suite (108 worlds)...", flush=True)
    folder = out_dir / "dia72b"
    folder.mkdir(parents=True, exist_ok=True)
    noises = (0.0, 0.15, 0.30)
    # 6 worlds per cell -> 6 families * 3 noises * 6 = 108 worlds (wait: KINDS has 6 items -> use 5 families + novel = 6!)
    # Match exact plan: ("parity" [3-input], "parity4", "reuse", "cascade", "fork", "novel")
    fams = tuple(k for k in ("parity", "parity4", "reuse", "cascade", "fork") if k in KINDS) + ("novel",)
    assert len(fams) == 6, f"Unexpected KINDS={KINDS}"

    rows = []
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf-8") as f:
        idx = 0
        for kind in fams:
            for ni, noise in enumerate(noises):
                for rep in range(6):
                    sid = 853000000 + 10000 * fams.index(kind) + 1000 * ni + rep
                    x48, y48, q64, t64, sup, clean_oracle = _build_b_world(sid, kind, noise)
                    q_set = {tuple(r.tolist()) for r in q64}
                    init_set = {tuple(r.tolist()) for r in x48}
                    rng_p = np.random.default_rng(sid * 17 + 1)

                    # Draw 24 disjoint passive rows (also supply 12 fresh audit rows for legacy_active72!)
                    extra_rows = []
                    while len(extra_rows) < 48:
                        r = rng_p.integers(0, 2, size=16, dtype=np.intp)
                        rt = tuple(r.tolist())
                        if rt not in q_set:
                            extra_rows.append(r)
                    xp24 = np.asarray(extra_rows[:24], dtype=np.intp)
                    yp24 = np.array([clean_oracle(r) ^ int(rng_p.random() < noise) for r in xp24], dtype=np.intp)
                    x72_p = np.vstack([x48, xp24])
                    y72_p = np.concatenate([y48, yp24])

                    arms: dict[str, Any] = {}

                    # 1) init48_bma
                    t0 = perf_counter_ns()
                    r48 = noisy_bool_bma(x48, y48, q64, EXHAUSTIVE)
                    arms["init48_bma"] = {**_score_row(r48["p"], t64, r48["inclusion"], sup), "eps_hat": round(r48["eps_hat"], 5), "ms": round((perf_counter_ns() - t0) / 1e6, 2)}

                    # 2) passive72_old (Beta + Hamming)
                    t0 = perf_counter_ns()
                    z_old = fast_posterior(x72_p.astype(np.float32), y72_p, EXHAUSTIVE)
                    p_old = Nova.predict(torch.from_numpy(x72_p).float()[None], torch.from_numpy(y72_p).float()[None], torch.from_numpy(q64).float()[None], z_old)[0].numpy()
                    arms["passive72_old"] = {**_score_row(p_old, t64, torch.sigmoid(z_old[0]).numpy(), sup), "ms": round((perf_counter_ns() - t0) / 1e6, 2)}

                    # 3) passive72_bma (Shared-eps Table BMA)
                    t0 = perf_counter_ns()
                    rp = noisy_bool_bma(x72_p, y72_p, q64, EXHAUSTIVE)
                    arms["passive72_bma"] = {**_score_row(rp["p"], t64, rp["inclusion"], sup), "eps_hat": round(rp["eps_hat"], 5), "ms": round((perf_counter_ns() - t0) / 1e6, 2)}

                    # 4) legacy_active72 (actual Agent.discover: 12 counterexample questions + 12 audit labels!)
                    t0 = perf_counter_ns()
                    rng_la = np.random.default_rng(sid * 17 + 2)
                    asked_la: set[tuple[int, ...]] = set(init_set)

                    def ask_cb(row_arr, _asked=asked_la, _co=clean_oracle, _rng=rng_la, _ns=noise):
                        rr = np.asarray(row_arr, dtype=np.intp).reshape(16)
                        _asked.add(tuple(rr.tolist()))
                        return int(_co(rr) ^ int(_rng.random() < _ns))

                    def audit_cb(_q=q_set, _asked=asked_la, _co=clean_oracle, _rng=rng_la, _ns=noise):
                        aud = []
                        while len(aud) < 12:
                            rr = _rng.integers(0, 2, size=16, dtype=np.intp)
                            rt = tuple(rr.tolist())
                            if rt not in _q and rt not in _asked and all(rt != tuple(z.tolist()) for z in aud):
                                aud.append(rr)
                        aud_arr = np.asarray(aud, dtype=np.intp)
                        fb = np.array([_co(rr) ^ int(_rng.random() < _ns) for rr in aud_arr], dtype=np.intp)
                        return aud_arr, fb

                    ag = Agent(model=None, limit=6)
                    ag.discover(x48.astype(np.intp), y48.astype(np.intp), ask_cb, audit_cb, budget=12, seed=sid)
                    p_la = ag.bank[0].run(q64.astype(np.intp))
                    arms["legacy_active72"] = {**_score_row(p_la, t64, None, sup), "ms": round((perf_counter_ns() - t0) / 1e6, 2)}

                    # 5) Active BMA variants (24 adaptive queries each, strictly disjoint from q64!)
                    for aname, g_fn, mode in (
                        ("sparse_eig_full", _sparse_energy_groups, "eig_full"),
                        ("dense_eig_full", None, "eig_full"),
                        ("dense_eig_struct", None, "eig_struct"),
                        ("dense_eig_hybrid", None, "eig_hybrid"),
                    ):
                        t0 = perf_counter_ns()
                        rng_a = np.random.default_rng(sid * 17 + 3)

                        def oracle_cb(rr, _rng=rng_a, _co=clean_oracle, _ns=noise):
                            return int(_co(rr) ^ int(_rng.random() < _ns))

                        ad = active_discover_bma(
                            x48, y48, oracle_cb, budget=24, groups_fn=g_fn, mode=mode,
                            allow_repeat=True, cand_pool_size=96, refresh_every=4, seed=sid + 11, exclude_rows=q64,
                        )
                        rf = noisy_bool_bma(ad["final_x"], ad["final_y"], q64, ad["final_groups"])
                        arms[aname] = {
                            **_score_row(rf["p"], t64, rf["inclusion"], sup),
                            "eps_hat": round(rf["eps_hat"], 5),
                            "repeat_frac": round(ad["repeat_count"] / max(1, ad["queries_used"]), 4),
                            "queries_used": int(ad["queries_used"]),
                            "ms": round((perf_counter_ns() - t0) / 1e6, 2),
                        }

                    # 6) Negative control: shuffled_bma
                    rng_sh = np.random.default_rng(sid * 17 + 99)
                    y_sh = rng_sh.permutation(y72_p)
                    rsh = noisy_bool_bma(x72_p, y_sh, q64, EXHAUSTIVE)
                    arms["shuffled_bma"] = {**_score_row(rsh["p"], t64, rsh["inclusion"], sup), "eps_hat": round(rsh["eps_hat"], 5)}

                    # Verify zero test-row leakage in passive72
                    assert len({tuple(r.tolist()) for r in x72_p} & q_set) == 0

                    rec = {"sid": sid, "kind": kind, "noise": noise, "support": sup, "arms": arms}
                    f.write(json.dumps(rec) + "\n")
                    rows.append(rec)
                    idx += 1
                    if idx % 18 == 0:
                        print(f"[DIA-72B] Progress {idx}/108 worlds...", flush=True)
    print(f"[DIA-72B] Done: {len(rows)} worlds.", flush=True)


def run_dia72c(out_dir: Path) -> None:
    folder = out_dir / "dia72c"
    folder.mkdir(parents=True, exist_ok=True)

    # C1: Echo (correlated) vs Independent noise (60 novel 4-input worlds, 15% flips)
    print("[DIA-72C-1] Echo vs independent noise (60 worlds)...", flush=True)
    c1_rows = []
    with gzip.open(folder / "c1_echo.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in range(60):
            sid = 854000000 + i
            x48, y48, q64, t64, sup, clean_oracle = _build_b_world(sid, "novel", 0.15)
            q_set = {tuple(r.tolist()) for r in q64}
            for regime in ("independent", "echo"):
                echo_map: dict[tuple[int, ...], int] = {tuple(r.tolist()): int(lbl) for r, lbl in zip(x48, y48)}
                rng_e = np.random.default_rng(sid * 23 + (0 if regime == "independent" else 1))

                def make_oracle(seed_off: int, _sid=sid, _em=echo_map, _reg=regime, _co=clean_oracle):
                    lrng = np.random.default_rng(_sid * 29 + seed_off)
                    if _reg == "independent":
                        return lambda row, _lr=lrng, _c=_co: int(_c(row) ^ int(_lr.random() < 0.15))
                    local_em = dict(_em)

                    def _eo(row, _lm=local_em, _lr=lrng, _c=_co):
                        key = tuple(int(v) for v in row)
                        if key not in _lm:
                            _lm[key] = int(_c(row) ^ int(_lr.random() < 0.15))
                        return _lm[key]

                    return _eo

                arms: dict[str, Any] = {}
                # Passive 72 (distinct fresh rows)
                or_p = make_oracle(1)
                xp_list = []
                while len(xp_list) < 24:
                    rr = rng_e.integers(0, 2, size=16, dtype=np.intp)
                    if tuple(rr.tolist()) not in q_set:
                        xp_list.append(rr)
                xp = np.asarray(xp_list, dtype=np.intp)
                yp = np.array([or_p(r) for r in xp], dtype=np.intp)
                rp = noisy_bool_bma(np.vstack([x48, xp]), np.concatenate([y48, yp]), q64, EXHAUSTIVE)
                arms["passive72_bma"] = {**_score_row(rp["p"], t64, rp["inclusion"], sup), "eps_hat": round(rp["eps_hat"], 5)}

                # Repeat allowed
                ad_rep = active_discover_bma(x48, y48, make_oracle(2), budget=24, mode="eig_full", allow_repeat=True, cand_pool_size=96, seed=sid + 101, exclude_rows=q64)
                rrp = noisy_bool_bma(ad_rep["final_x"], ad_rep["final_y"], q64, EXHAUSTIVE)
                arms["eig_full_repeat"] = {**_score_row(rrp["p"], t64, rrp["inclusion"], sup), "repeat_count": int(ad_rep["repeat_count"]), "eps_hat": round(rrp["eps_hat"], 5)}

                # Distinct rows only (echo-safe!)
                ad_dis = active_discover_bma(x48, y48, make_oracle(2), budget=24, mode="eig_full", allow_repeat=False, cand_pool_size=96, seed=sid + 101, exclude_rows=q64)
                rds = noisy_bool_bma(ad_dis["final_x"], ad_dis["final_y"], q64, EXHAUSTIVE)
                arms["eig_full_distinct"] = {**_score_row(rds["p"], t64, rds["inclusion"], sup), "repeat_count": int(ad_dis["repeat_count"]), "eps_hat": round(rds["eps_hat"], 5)}

                rec = {"sid": sid, "regime": regime, "arms": arms}
                f.write(json.dumps(rec) + "\n")
                c1_rows.append(rec)
    print(f"[DIA-72C-1] Done: {len(c1_rows)} runs.", flush=True)

    # C2: EIG early stopping (60 novel 4-input worlds x 0%, 15% flips)
    print("[DIA-72C-2] EIG early stopping (60x2 worlds)...", flush=True)
    c2_rows = []
    with gzip.open(folder / "c2_stop.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in range(60):
            sid = 854500000 + i
            for ni, noise in enumerate((0.0, 0.15)):
                x48, y48, q64, t64, sup, clean_oracle = _build_b_world(sid, "novel", noise)
                arms = {}
                for name, tau in (("full_24", 0.0), ("stop_005", 0.05), ("stop_010", 0.10)):
                    lrng = np.random.default_rng(sid * 37 + ni)
                    or_cb = lambda r, _lr=lrng, _co=clean_oracle, _ns=noise: int(_co(r) ^ int(_lr.random() < _ns))
                    ad = active_discover_bma(x48, y48, or_cb, budget=24, mode="eig_full", allow_repeat=True, stop_eig=tau, cand_pool_size=96, seed=sid + 201, exclude_rows=q64)
                    rf = noisy_bool_bma(ad["final_x"], ad["final_y"], q64, EXHAUSTIVE)
                    arms[name] = {**_score_row(rf["p"], t64, rf["inclusion"], sup), "queries_used": int(ad["queries_used"]), "stopped_early": bool(ad["stopped_early"])}
                rec = {"sid": sid, "noise": noise, "arms": arms}
                f.write(json.dumps(rec) + "\n")
                c2_rows.append(rec)
    print(f"[DIA-72C-2] Done: {len(c2_rows)} runs.", flush=True)

    # C3: Unmarked 96-row context switches (72 paired stable/switched worlds, 15% flips)
    print("[DIA-72C-3] Unmarked context switches (72 paired worlds)...", flush=True)
    c3_rows = []
    with gzip.open(folder / "c3_switch.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in range(72):
            sid = 855000000 + i
            split_true = (24, 40, 56)[i % 3]
            rng = np.random.default_rng(sid)
            x96 = rng.integers(0, 2, size=(96, 16), dtype=np.intp)
            x_set = {tuple(r.tolist()) for r in x96}
            q_list = []
            while len(q_list) < 64:
                r = rng.integers(0, 2, size=16, dtype=np.intp)
                if tuple(r.tolist()) not in x_set:
                    q_list.append(r)
            q64 = np.asarray(q_list, dtype=np.intp)

            # Current rule (novel 4-input Boolean table) + distinct old rule
            ids_new = rng.choice(16, size=4, replace=False)
            ids_old = rng.choice([c for c in range(16) if c not in set(ids_new.tolist())], size=4, replace=False)
            tbl_new = rng.integers(0, 2, size=16, dtype=np.intp)
            while tbl_new.sum() in (0, 16):
                tbl_new = rng.integers(0, 2, size=16, dtype=np.intp)
            tbl_old = rng.integers(0, 2, size=16, dtype=np.intp)
            while tbl_old.sum() in (0, 16):
                tbl_old = rng.integers(0, 2, size=16, dtype=np.intp)
            pw = np.array([1, 2, 4, 8], dtype=np.intp)
            y_new = tbl_new[x96[:, ids_new] @ pw]
            y_old = tbl_old[x96[:, ids_old] @ pw]
            flips = (rng.random(96) < 0.15).astype(np.intp)
            y_stable = y_new ^ flips
            y_switched = np.concatenate([y_old[:split_true], y_new[split_true:]]) ^ flips
            t64 = tbl_new[q64[:, ids_new] @ pw]
            sup = sorted(int(c) for c in ids_new)

            for cond, yy in (("stable", y_stable), ("switched", y_switched)):
                rf = noisy_bool_bma(x96, yy, q64, EXHAUSTIVE)
                rr = noisy_bool_bma(x96[48:], yy[48:], q64, EXHAUSTIVE)
                rbm = bma_changepoint(x96, yy, q64, EXHAUSTIVE)
                rbt = beta_changepoint(x96, yy, q64, EXHAUSTIVE)
                rec = {
                    "sid": sid,
                    "condition": cond,
                    "true_split": split_true if cond == "switched" else None,
                    "arms": {
                        "full_history_bma": _score_row(rf["p"], t64, rf["inclusion"], sup),
                        "recent48_bma": _score_row(rr["p"], t64, rr["inclusion"], sup),
                        "bma_changepoint": {**_score_row(rbm["p"], t64, rbm["inclusion"], sup), "switched": bool(rbm["switched"]), "best_split": rbm["best_split"], "eps_hat": round(rbm["eps_hat"], 5)},
                        "beta_changepoint": {**_score_row(rbt["p"], t64, rbt["inclusion"], sup), "switched": bool(rbt["switched"]), "best_split": rbt["best_split"]},
                    },
                }
                f.write(json.dumps(rec) + "\n")
                c3_rows.append(rec)
    print(f"[DIA-72C-3] Done: {len(c3_rows)} runs.", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--part", choices=("all", "72a", "72b", "72c"), default="all")
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    repo_parent = Path(__file__).resolve().parents[2]
    t0 = perf_counter_ns()
    if args.part in ("all", "72a"):
        run_dia72a(args.out_dir, repo_parent)
    if args.part in ("all", "72b"):
        run_dia72b(args.out_dir)
    if args.part in ("all", "72c"):
        run_dia72c(args.out_dir)
    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    print(f"[STUDY-BMA] COMPLETE part={args.part} wall_s={wall}", flush=True)
    _save_json(args.out_dir / f"timing_{args.part}.json", {"part": args.part, "wall_s": wall})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
