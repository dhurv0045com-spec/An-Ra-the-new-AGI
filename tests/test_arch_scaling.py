"""Focused tests for DIA-89 architecture discovery & scaling."""

from __future__ import annotations

from experiments.nova.arch_scaling import ARCH_ARMS, make_arch_world, run_arch


def test_arch_arms_deterministic_and_finite() -> None:
    w = make_arch_world("hard", 989901, d=16, n_tr=48, n_q=32)
    for arm in ARCH_ARMS:
        r1 = run_arch(w, arm)
        r2 = run_arch(w, arm)
        assert abs(r1["acc_pct"] - r2["acc_pct"]) < 1e-6
        assert 0.0 <= r1["acc_pct"] <= 100.0
        assert r1["ms"] >= 0.0


def test_adaptive_router_early_exits_easy_linear() -> None:
    w = make_arch_world("easy", 989902, d=16, n_tr=48, n_q=32)  # seed % 2 == 0 -> lin1
    r = run_arch(w, "adaptive_compute_router")
    assert r["path"] == "route_fast_lin"
    assert not r["escalated"]
    assert r["acc_pct"] >= 90.0
