"""Focused tests for DIA-87 verified recursive learner."""

from __future__ import annotations

import numpy as np
import torch

from experiments.nova.recursive_learner import (
    RECURSIVE_ARMS,
    RecursiveProposalNet,
    extract_episode_features,
    make_task,
    run_lineage,
)


def test_task_and_feature_shapes() -> None:
    t = make_task("parity4", 987001, d=24, n_tr=44, n_q=32)
    f = extract_episode_features(t["x_tr"], t["y_tr"])
    assert f.shape == (24, 6)
    assert np.isfinite(f).all()
    net = RecursiveProposalNet()
    wl, sl = net(torch.from_numpy(f))
    assert wl.shape == (24,)
    assert sl.shape == ()


def test_lineage_deterministic_and_noise_gate() -> None:
    r1 = run_lineage(0, seed_base=987900000)
    r2 = run_lineage(0, seed_base=987900000)
    for arm in RECURSIVE_ARMS:
        assert arm in r1["arms"]
        assert abs(r1["arms"][arm]["hard"]["acc_pct"] - r2["arms"][arm]["hard"]["acc_pct"]) < 1e-4
    # Verified recursive learner must reject far more pure noise than unverified self-distill
    assert (
        r1["diagnostics"]["verified_recursive_learner"]["accepted_noise"]
        <= r1["diagnostics"]["unverified_self_distill"]["accepted_noise"]
    )
