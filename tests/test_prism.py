"""DIA-70 behavior, isolation and cold audit controls."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from experiments.nova.prism import groups, addresses
from experiments.nova.model import loss
from tools.train_prism import ARMS, SECOND, MIRROR, model, histories
from tools.study_prism import active, direct
from tools.audit_prism import verify
from tools.prism_transfer import admissible, bayes, world
from tools.prism_boundary import choose


@pytest.fixture(autouse=True, scope="module")
def thread_limit():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("arm", ARMS + SECOND + MIRROR)
def test_symmetries_and_backward_after_inference(arm):
    m = model(arm, 7001)
    data = histories(7001, 7)
    x, y = data[:2]
    groups.cache_clear()
    addresses.cache_clear()
    with torch.inference_mode():
        z = m(x, y)
        torch.testing.assert_close(z, m(x.flip(1), y.flip(1)), atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(z, m(x.flip(2), y).flip(1), atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(z, m(x, 1 - y), atol=2e-5, rtol=1e-4)
    loss(m, data).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )


def test_largest_view_and_bounds():
    assert sum(groups(16, k)[0].size(1) for k in range(1, 5)) == 2516
    with pytest.raises(ValueError):
        model("mirror4", 7001)(torch.zeros(1, 10, 17), torch.zeros(1, 10))


def test_ablation_matches_birth_and_addresses():
    for a, b in (("mirror", "cells"), ("mirror4", "lattice"), ("prism", "frozen")):
        u, v = model(a, 7001), model(b, 7001)
        for k, t in u.state_dict().items():
            assert torch.equal(t, v.state_dict()[k])
    index, _ = addresses(4, 4)
    assert index[:, 0].tolist() == [1, 2, 4, 8]


def test_paid_query_firewall():
    with torch.no_grad():
        for fn in (direct, active):
            r = fn({"fixture": model("mirror4", 7001)}, 800005001, "fork", 0.15)
            verify(r, fn == active)
            r["q"][0] = r["x"][0]
            with pytest.raises(ValueError):
                verify(r, fn == active)


def test_hidden_support_and_bayes():
    x, q, ids, table, t, labels = world(771000000)
    assert admissible(table)
    assert not admissible(np.zeros(16, dtype=int))
    assert set(map(bytes, q)).isdisjoint(map(bytes, x))
    assert t.tolist() == [
        int(table[sum(int(r[j]) << i for i, j in enumerate(ids[:4]))]) for r in q
    ]
    a = torch.tensor(x, dtype=torch.float32)[None]
    b = torch.tensor(labels[0], dtype=torch.float32)[None]
    torch.testing.assert_close(bayes(a, b), bayes(a, 1 - b), atol=1e-5, rtol=1e-4)


def test_boundary_is_public_only():
    x = np.random.default_rng(12).integers(0, 2, (96, 16))
    y = x[:, 1].copy()
    assert choose(x, y)[0] == 0
    y[40:] = x[40:, 7]
    assert choose(x, y)[0] == 40


def test_all_seeds_preserved():
    report = json.loads(
        (Path(__file__).parents[1] / "Experiment Result/BALAH/DIA70.json").read_text()
    )
    assert len(report["fits"]) == 27 and not report["scientifically_complete"]
    for key in ("test", "mirror"):
        assert report[key]["n"] == 288
        assert report[key]["stage2"]["counts"]["FAIL"] == 1
    assert report["boundary"]["changed"]["detected"] <= 72


def test_prediction_interface():
    from tools.prism_predict import demo, predict

    request, targets = demo()
    net = model("mirror4", 7001).eval()
    result = predict(net, request)
    assert result["used"] == 48 and result["ignored_prefix"] == 0
    assert sorted(result["ranked_columns"]) == list(range(16))
    assert len(result["direct"]) == len(result["program_answers"]) == len(targets)
    with pytest.raises(ValueError):
        predict(net, request, auto=True)
