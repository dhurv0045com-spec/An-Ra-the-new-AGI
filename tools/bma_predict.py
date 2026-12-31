"""Standalone zero-external-checkpoint demo CLI for DIA-72 Shared-Noise BMA + EIG Active Discovery."""

from __future__ import annotations

import json

import numpy as np

from experiments.nova.bma import active_discover_bma, noisy_bool_bma
from experiments.nova.routes import exhaustive


def main() -> int:
    # Worked 16-switch noisy example (excluded from all DIA-72 study panels)
    rng = np.random.default_rng(729999)
    sup = np.array([2, 5, 10, 14], dtype=np.intp)
    noise = 0.15

    def clean_rule(row: np.ndarray) -> int:
        a, b, c, d = (int(row[i]) for i in sup)
        return int((a ^ b) if c else (b & d ^ 1))

    x48 = rng.integers(0, 2, size=(48, 16), dtype=np.intp)
    y48 = np.array([clean_rule(r) ^ int(rng.random() < noise) for r in x48], dtype=np.intp)
    q64 = rng.integers(0, 2, size=(64, 16), dtype=np.intp)
    t64 = np.array([clean_rule(r) for r in q64], dtype=np.intp)
    ex = exhaustive()

    init = noisy_bool_bma(x48, y48, q64, ex)
    init_acc = 100.0 * float(((init["p"] >= 0.5) == t64).mean())

    def noisy_oracle(r: np.ndarray) -> int:
        return int(clean_rule(r) ^ int(rng.random() < noise))

    ad = active_discover_bma(x48, y48, noisy_oracle, budget=24, mode="eig_full", allow_repeat=True, cand_pool_size=96, seed=729999, exclude_rows=q64)
    fin = noisy_bool_bma(ad["final_x"], ad["final_y"], q64, ex)
    fin_acc = 100.0 * float(((fin["p"] >= 0.5) == t64).mean())

    print(json.dumps({
        "demo": "DIA-72 worked noisy 16-switch example (excluded from study panels)",
        "true_support": sup.tolist(),
        "true_noise_rate": noise,
        "init48_acc_pct": round(init_acc, 2),
        "init48_eps_hat": round(init["eps_hat"], 4),
        "init48_top_group": init["top_group"],
        "eig_full_72_acc_pct": round(fin_acc, 2),
        "eig_full_72_eps_hat": round(fin["eps_hat"], 4),
        "eig_full_72_top_group": fin["top_group"],
        "repeat_queries_used": ad["repeat_count"],
        "queries_used": ad["queries_used"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
