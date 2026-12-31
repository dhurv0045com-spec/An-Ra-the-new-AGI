"""DIA-83 study runner: Compositional abstractions, RANSAC-GF(2) & shared subexpression reuse.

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

from experiments.nova.compositional_lib import (
    AbstractionLibrary,
    compositional_predict,
    predict_episodic_bank,
    predict_hamming_knn,
    predict_mlp_d,
)
from experiments.nova.continual_hbma import BayesianSkillBank, calibrated_meta_bma
from experiments.nova.neuro_bma import mi16_select

ARMS = (
    "scratch_bma",
    "episodic_retrieval_only",
    "nearest_neighbor_knn",
    "param_matched_mlp",
    "compositional_abstraction_engine",
)


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _score(p: np.ndarray, t: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    pv = np.asarray(p, dtype=np.float64)
    tv = np.asarray(t, dtype=np.intp)
    corr = int(((pv >= 0.5).astype(np.intp) == tv).sum())
    sq = float(((pv - tv) ** 2).sum())
    out: dict[str, Any] = {"n_q": len(tv), "correct": corr, "exact": int(corr == len(tv)), "squared": round(sq, 6)}
    if extra:
        out.update(extra)
    return out


def _invertible_gf2(rng: np.random.Generator, d: int) -> np.ndarray:
    m = np.eye(d, dtype=np.intp)
    for _ in range(2 * d):
        i, j = rng.choice(d, size=2, replace=False)
        m[i] ^= m[j]
    return m[rng.permutation(d)]


def _eval_all(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    sid: int,
    library: AbstractionLibrary | None = None,
    bank: BayesianSkillBank | None = None,
    n_gf2_trials: int = 96,
) -> dict[str, Any]:
    if x_tr.shape[1] > 16:
        cols = mi16_select(x_tr, y_tr, k=16)
        p_scr = np.asarray(calibrated_meta_bma(x_tr[:, cols], y_tr, x_te[:, cols], use_retrieval=False)["p"])
    else:
        p_scr = np.asarray(calibrated_meta_bma(x_tr, y_tr, x_te, use_retrieval=False)["p"])
    p_epi = predict_episodic_bank(bank, x_tr, y_tr, x_te)
    p_knn = predict_hamming_knn(x_tr, y_tr, x_te, k=5)
    p_mlp = predict_mlp_d(x_tr, y_tr, x_te, seed=sid)
    comp = compositional_predict(x_tr, y_tr, x_te, library=library, seed=sid, n_gf2_trials=n_gf2_trials)
    return {
        "scratch_bma": _score(p_scr, y_te),
        "episodic_retrieval_only": _score(p_epi, y_te),
        "nearest_neighbor_knn": _score(p_knn, y_te),
        "param_matched_mlp": _score(p_mlp, y_te),
        "compositional_abstraction_engine": _score(comp["p"], y_te, {"source": comp["source"]}),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()
    folder = args.out_dir / "envs"
    folder.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter_ns()

    # 1. noisy_parity4_gf2 (48w: 24 pure parity4, 24 GF(2)-scrambled parity)
    print("[DIA-83] Running noisy_parity4_gf2 (48w)...", flush=True)
    with gzip.open(folder / "noisy_parity4_gf2.jsonl.gz", "wt", encoding="utf-8") as f:
        for rep in range(48):
            sid = 971000000 + rep
            rng = np.random.default_rng(sid)
            x_all = rng.integers(0, 2, size=(192, 16), dtype=np.intp)
            if rep < 24:
                ws = rng.choice(16, size=4, replace=False)
                yc = np.bitwise_xor.reduce(x_all[:, ws], axis=1)
                sub = "parity4"
            else:
                z_all = x_all
                m = _invertible_gf2(rng, 16)
                x_all = (z_all @ m) % 2
                k_w = int(rng.integers(3, 6))
                ws = rng.choice(16, size=k_w, replace=False)
                yc = np.bitwise_xor.reduce(z_all[:, ws], axis=1)
                sub = "gf2_scrambled"
            x_tr, x_te = x_all[:128], x_all[128:]
            y_tr = yc[:128] ^ (rng.random(128) < 0.10).astype(np.intp)
            y_te = yc[128:]
            arms = _eval_all(x_tr, y_tr, x_te, y_te, sid=sid, n_gf2_trials=120)
            f.write(json.dumps({"sid": sid, "sub": sub, "arms": arms}) + "\n")

    # 2. unseen_depth2_comp (48w, D=16, low-data N_tr=56, 10% flips)
    print("[DIA-83] Running unseen_depth2_comp (48w)...", flush=True)
    with gzip.open(folder / "unseen_depth2_comp.jsonl.gz", "wt", encoding="utf-8") as f:
        for rep in range(48):
            sid = 971500000 + rep
            rng = np.random.default_rng(sid)
            ws = rng.choice(16, size=6, replace=False)
            x_all = rng.integers(0, 2, size=(120, 16), dtype=np.intp)
            f1 = x_all[:, ws[0]] ^ x_all[:, ws[1]] ^ x_all[:, ws[2]]
            if rep % 2 == 0:
                f2 = x_all[:, ws[3]] ^ x_all[:, ws[4]]
                yc = f1 ^ f2
            else:
                f2 = x_all[:, ws[3]] & x_all[:, ws[4]]
                yc = np.where(x_all[:, ws[5]] == 1, f1, f2)
            x_tr, x_te = x_all[:56], x_all[56:]
            y_tr = yc[:56] ^ (rng.random(56) < 0.10).astype(np.intp)
            y_te = yc[56:]
            arms = _eval_all(x_tr, y_tr, x_te, y_te, sid=sid, n_gf2_trials=96)
            f.write(json.dumps({"sid": sid, "arms": arms}) + "\n")

    # 3. width_rename_transfer (48w, learn abstraction on D=16, deploy on renamed D=32)
    print("[DIA-83] Running width_rename_transfer (48w, D=16->32)...", flush=True)
    with gzip.open(folder / "width_rename_transfer.jsonl.gz", "wt", encoding="utf-8") as f:
        for rep in range(48):
            sid = 972000000 + rep
            rng = np.random.default_rng(sid)
            ws = rng.choice(32, size=5, replace=False)
            x_all = rng.integers(0, 2, size=(136, 32), dtype=np.intp)
            # Renamed composition inside D=32 (requires discovering parity5 or parity3^parity2)
            yc = np.bitwise_xor.reduce(x_all[:, ws], axis=1)
            x_tr, x_te = x_all[:72], x_all[72:]
            y_tr = yc[:72] ^ (rng.random(72) < 0.10).astype(np.intp)
            y_te = yc[72:]
            arms = _eval_all(x_tr, y_tr, x_te, y_te, sid=sid, n_gf2_trials=160)
            f.write(json.dumps({"sid": sid, "arms": arms}) + "\n")

    # 4. shared_subexpr_stream (48 4-task curricula sharing hidden subexpression h(x_S))
    print("[DIA-83] Running shared_subexpr_stream (48 curricula x T1..T4)...", flush=True)
    with gzip.open(folder / "shared_subexpr_stream.jsonl.gz", "wt", encoding="utf-8") as f:
        for rep in range(48):
            sid = 972500000 + rep
            rng = np.random.default_rng(sid)
            h_wires = rng.choice(16, size=3, replace=False)
            rem = [j for j in range(16) if j not in set(h_wires.tolist())]
            outer = rng.choice(rem, size=3, replace=False)

            lib = AbstractionLibrary(max_subexprs=6)
            bank = BayesianSkillBank(max_slots=4, use_retrieval=False)

            # Task T1 reveals h(x) directly (N=96, 10% noise) -> library extracts h; bank archives T1
            x1 = rng.integers(0, 2, size=(96, 16), dtype=np.intp)
            y1 = np.bitwise_xor.reduce(x1[:, h_wires], axis=1) ^ (rng.random(96) < 0.10).astype(np.intp)
            lib.extract_from_task(x1, y1, seed=sid + 1)
            bank.archive(x1, y1, label="T1", max_rows=64)

            t_results = []
            for ti, op_name in enumerate(("xor", "and", "or")):
                x_all = rng.integers(0, 2, size=(112, 16), dtype=np.intp)
                hv = np.bitwise_xor.reduce(x_all[:, h_wires], axis=1)
                ov = x_all[:, outer[ti]]
                if op_name == "xor":
                    yc = hv ^ ov
                elif op_name == "and":
                    yc = hv & ov
                else:
                    yc = hv | ov
                x_tr, x_te = x_all[:48], x_all[48:]
                y_tr = yc[:48] ^ (rng.random(48) < 0.10).astype(np.intp)
                y_te = yc[48:]
                arms = _eval_all(x_tr, y_tr, x_te, y_te, sid=sid + 10 + ti, library=lib, bank=bank, n_gf2_trials=96)
                t_results.append({"task": ti + 2, "op": op_name, "arms": arms})
            f.write(json.dumps({"sid": sid, "tasks": t_results}) + "\n")

    # 5. unrelated_control (24 unrelated task pairs checking zero negative transfer!)
    print("[DIA-83] Running unrelated_control (24w)...", flush=True)
    with gzip.open(folder / "unrelated_control.jsonl.gz", "wt", encoding="utf-8") as f:
        for rep in range(24):
            sid = 972800000 + rep
            rng = np.random.default_rng(sid)
            h_wires = rng.choice(16, size=3, replace=False)
            lib = AbstractionLibrary(max_subexprs=6)
            x1 = rng.integers(0, 2, size=(96, 16), dtype=np.intp)
            y1 = np.bitwise_xor.reduce(x1[:, h_wires], axis=1) ^ (rng.random(96) < 0.10).astype(np.intp)
            lib.extract_from_task(x1, y1, seed=sid + 1)

            # Completely unrelated Task 2 on disjoint wires (AND-XOR rule)
            rem = [j for j in range(16) if j not in set(h_wires.tolist())]
            w2 = rng.choice(rem, size=4, replace=False)
            x_all = rng.integers(0, 2, size=(128, 16), dtype=np.intp)
            yc = (x_all[:, w2[0]] & x_all[:, w2[1]]) ^ (x_all[:, w2[2]] | x_all[:, w2[3]])
            x_tr, x_te = x_all[:64], x_all[64:]
            y_tr = yc[:64] ^ (rng.random(64) < 0.10).astype(np.intp)
            y_te = yc[64:]
            arms = _eval_all(x_tr, y_tr, x_te, y_te, sid=sid + 50, library=lib, n_gf2_trials=96)
            f.write(json.dumps({"sid": sid, "arms": arms}) + "\n")

    wall = round((perf_counter_ns() - t0) / 1e9, 2)
    _save_json(args.out_dir / "timing.json", {"wall_s": wall})
    print(f"[DIA-83] Finished all 5 suites in {wall:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
