"""Focused tests for DIA-90 integrated prototype & leave-one-out ablations."""

from __future__ import annotations

from experiments.nova.integrated_prototype import (
    eval_p3_subexpr_stream,
    eval_p4_p5,
    eval_p6_p7,
    make_binary_world,
    predict_binary_integrated,
)


def test_binary_and_null_ablation() -> None:
    w = make_binary_world("parity4", 990901, d=24, n_tr=48, n_q=32)
    r1 = predict_binary_integrated(w["x_tr"], w["y_tr"], w["x_q"], seed=990901)
    r2 = predict_binary_integrated(w["x_tr"], w["y_tr"], w["x_q"], seed=990901)
    assert r1["source"] == r2["source"]
    wn = make_binary_world("null", 990902, d=24, n_tr=48, n_q=32)
    rn = predict_binary_integrated(wn["x_tr"], wn["y_tr"], wn["x_q"], seed=990902)
    assert isinstance(rn["abstain"], bool)


def test_p3_p4_p6_smoke() -> None:
    r_p3 = eval_p3_subexpr_stream(990903, use_abs_lib=True)
    assert 0.0 <= r_p3["acc_pct"] <= 100.0
    sc = eval_p4_p5("mod_arithmetic", 990904, arm="full_integrated")
    assert 0.0 <= sc <= 100.0
    kd = eval_p6_p7("key_door", 990905, use_world_model=True)
    assert 0.0 <= kd <= 100.0
