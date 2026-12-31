"""Worked standalone demo: `NovaScoutV2-G1` + `WideSkillBank` in `D=64` (1.84e19 states)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.nova.neuro_bma import (
    WideSkillBank,
    build_wide_world,
    load_scout,
    neuro_bma_active_discover,
    neuro_bma_predict,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_dir", type=Path)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g1 = load_scout(args.raw_dir / "models" / "scout_g1.pt", device=device)

    # 1. Zero-shot D=64 noisy major_pairs (excluded seed 929991)
    xA, yA, qA, tA, coA, wiresA = build_wide_world(929991, "major_pairs", 64, 0.15, 96, 64)
    xB, yB, _, _, _, _ = build_wide_world(929992, "parity3", 64, 0.15, 64, 16)
    xC, yC, qC, tC, coC, wiresC = build_wide_world(929993, "xor_pair_and", 64, 0.15, 32, 64)

    lr_a = np.random.default_rng(929991 * 17)
    lr_c = np.random.default_rng(929993 * 17)
    rA_arch = neuro_bma_predict(g1, xA[:64], yA[:64], None, k=16, device=device)
    rB_arch = neuro_bma_predict(g1, xB[:64], yB[:64], None, k=16, device=device)

    bank = WideSkillBank(max_slots=4, tau_recall=4.0, max_w_null_pool=0.20, rollback_tau=1.0)
    bank.archive(xA[:64], yA[:64], rA_arch["cols"], label="A_major_pairs")
    bank.archive(xB[:64], yB[:64], rB_arch["cols"], label="B_parity3")

    ep_ret = bank.continual_active_episode(
        xA[64:96], yA[64:96], lambda r: int(coA(r) ^ int(lr_a.random() < 0.15)),
        qA, scout=g1, budget=32, chunk_size=16, seed=929991, exclude_rows=qA, device=device,
    )
    ep_nov = bank.continual_active_episode(
        xC, yC, lambda r: int(coC(r) ^ int(lr_c.random() < 0.15)),
        qC, scout=g1, budget=32, chunk_size=16, seed=929993, exclude_rows=qC, device=device,
    )
    # Also standalone D=64 active zero-marginal discovery
    lr_z = np.random.default_rng(929994 * 17)
    xz, yz, qz, tz, coz, wiresz = build_wide_world(929994, "parity3", 64, 0.15, 48, 64)
    rz = neuro_bma_active_discover(
        g1, xz, yz, lambda r: int(coz(r) ^ int(lr_z.random() < 0.15)),
        qz, budget=48, rescout_every=24, k=16, seed=929994, exclude_rows=qz, device=device,
    )

    print(json.dumps({
        "device": device,
        "d64_zeroshot_parity3_929994": {
            "true_wires": list(wiresz),
            "wire_recall_pct": round(100.0 * len(set(rz["cols"]) & set(wiresz)) / len(wiresz), 1),
            "acc_pct": round(100.0 * float(np.mean((rz["p"] >= 0.5) == tz)), 2),
        },
        "d64_skillbank_returning_major_pairs_929991": {
            "true_wires": list(wiresA),
            "recalled": bool(ep_ret["final_recalled"]),
            "slot_label": ep_ret["slot_label"],
            "acc_pct": round(100.0 * float(np.mean((ep_ret["final"]["p"] >= 0.5) == tA)), 2),
        },
        "d64_skillbank_novel_xor_pair_and_929993": {
            "true_wires": list(wiresC),
            "recalled": bool(ep_nov["final_recalled"]),
            "acc_pct": round(100.0 * float(np.mean((ep_nov["final"]["p"] >= 0.5) == tC)), 2),
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
