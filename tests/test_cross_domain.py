"""Focused tests for DIA-88 cross-domain transfer."""

from __future__ import annotations

import numpy as np

from experiments.nova.cross_domain import (
    CROSS_ARMS,
    CROSS_DOMAINS,
    CROSS_DOMAINS_SOURCE,
    estimate_shared_prior,
    evaluate_world,
    make_domain_world,
)


def test_all_six_domains_valid() -> None:
    for i, dom in enumerate(CROSS_DOMAINS):
        w = make_domain_world(dom, 988900 + i)
        assert w["x_tr"].shape[0] >= 32
        assert np.isfinite(w["x_tr"]).all()
        assert np.isfinite(w["y_tr"]).all()


def test_shared_prior_and_deterministic_eval() -> None:
    src = [make_domain_world(d, 988910 + i) for i, d in enumerate(CROSS_DOMAINS_SOURCE)]
    prior = estimate_shared_prior(src)
    assert prior.shape == (5,)
    w = make_domain_world("physics_1d", 988950)
    r1 = evaluate_world(w, "janus_shared_core", shared_prior=prior)
    r2 = evaluate_world(w, "janus_shared_core", shared_prior=prior)
    assert abs(r1["score"] - r2["score"]) < 1e-6
    for arm in CROSS_ARMS:
        r = evaluate_world(w, arm, shared_prior=prior)
        assert 0.0 <= r["score"] <= 100.0
