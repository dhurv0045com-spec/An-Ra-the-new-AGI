"""Unit tests for DIA-81 `experiments/nova/active_falsifier.py`."""

from __future__ import annotations

import numpy as np
import torch

from experiments.nova.active_falsifier import (
    POLICIES,
    build_ambiguous_rival_world,
    build_d16_world,
    decoupled_wide_active_discover,
    eval_d16_result,
    group_posterior_weight,
    run_policy_episode,
)
from experiments.nova.hbma import IncrementalBMA
from experiments.nova.neuro_bma import NovaScoutV2, build_wide_world


def test_ambiguous_rival_confounded_slice_and_falsification() -> None:
    xi, yi, q, t, co, true_g, decoy_g = build_ambiguous_rival_world(950001, flip_rate=0.0, n_init=24, n_test=32)
    c0, c1 = [w for w in decoy_g if w not in true_g]
    assert not ((xi[:, c0] == 1) & (xi[:, c1] == 1)).any()
    assert ((q[:, c0] == 1) & (q[:, c1] == 1)).sum() >= 16
    assert all(int(co(q[i])) == int(t[i]) for i in range(len(t)))

    eng = IncrementalBMA(xi, yi, max_n=64)
    w_dec = group_posterior_weight(eng, decoy_g)
    assert 0.0 <= w_dec <= 1.0


def test_all_policies_respect_cost_and_delayed_batches() -> None:
    xi, yi, q, t, co, _ = build_d16_world(950002, "parity3", flip_rate=0.0, n_init=24, n_test=16)

    def cost_fn(r: np.ndarray) -> float:
        return 1.0 + 0.25 * float(r[:8].sum())

    for pol in POLICIES:
        ep = run_policy_episode(
            pol, xi, yi, co, budget_cost=12.0, max_queries=20, batch_size=4,
            cost_fn=cost_fn, seed=950002, exclude_rows=q,
        )
        assert ep["spent_cost"] <= 12.0 + 1e-6
        assert ep["queries_used"] >= 1
        sc = eval_d16_result(ep, q, t)
        assert 0 <= sc["correct"] <= 16


def test_switch_detector_triggers_on_inverted_rule() -> None:
    xi, yi, q, _, co, _ = build_d16_world(950003, "parity3", flip_rate=0.0, n_init=24, n_test=16)
    calls = {"n": 0}

    def switching_oracle(r: np.ndarray) -> int:
        calls["n"] += 1
        return int(co(r)) ^ (1 if calls["n"] > 12 else 0)

    ep = run_policy_episode(
        "active_falsifier", xi, yi, switching_oracle,
        budget_cost=32.0, max_queries=32, seed=950003, exclude_rows=q,
    )
    assert ep["switch_detected"] is True
    assert ep["n_resets"] >= 1


def test_decoupled_wide_active_no_leakage() -> None:
    torch.manual_seed(81)
    scout = NovaScoutV2(width=32, depth=2).eval()
    x, y, q, _, co, _ = build_wide_world(950004, "parity3", 64, 0.0, 48, 16)
    res = decoupled_wide_active_discover(scout, x, y, co, q, budget=16, rescout_every=8, seed=950004, exclude_rows=q)
    assert res["ambient_d"] == 64
    assert 0.0 <= res["w_null"] <= 1.0
    assert len({r.tobytes() for r in res["final_x"]} & {r.tobytes() for r in q}) == 0
