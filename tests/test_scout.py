"""DIA-71 routing, isolation and accounting contracts."""

import numpy as np
import torch
import pytest

from experiments.nova import routes
from experiments.nova.scout import exclusion
from experiments.nova.scout_batch import predict_batch
from tools.audit_scout import reference
from tools.prism_predict import demo
from tools.prism_transfer import bayes
from tools.scout_predict import predict
from tools.train_scout import construct


@pytest.fixture
def observations():
    g = torch.Generator().manual_seed(7011)
    return tuple(
        torch.randint(2, shape, generator=g).float()
        for shape in [(4, 48, 16), (4, 48), (4, 64, 16)]
    )


def test_boundary_penalty():
    active = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    safe = torch.tensor([[4.0, 2.0, 3.0, 1.0, 0.0, 0.0]], requires_grad=True)
    loss = exclusion(safe, active)
    assert loss < exclusion(safe.detach().flip(1), active)
    loss.backward()
    assert safe.grad[0, 1] < 0 and safe.grad[0, 3] > 0


@torch.no_grad()
def test_packed_matches_model(observations):
    x, y, _ = observations
    model = construct(7001).eval().double()
    z = model(x, y)
    torch.testing.assert_close(z, model(x.flip(2), 1 - y).flip(1))
    packed = routes.Packed(model)
    for i in range(len(x)):
        np.testing.assert_allclose(
            z[i].numpy(), packed(x[i].numpy(), y[i].numpy()), atol=1e-6
        )


def test_index_against_scalar(observations):
    x, y, _ = observations
    for a, b in [(x[0], y[0]), (x[1], 1 - y[1]), (x[0] * 0, y[0] * 0)]:
        expected, count = reference(a.numpy(), b.numpy())
        found, n = routes.retrieve(a.numpy(), b.numpy())
        assert found.tolist() == expected and n == count


@pytest.mark.parametrize(
    "route,limit", [("pair", 326), ("adaptive", 382), ("mixed", 382)]
)
def test_sparse_never_builds_dense_groups(monkeypatch, route, limit):
    old = routes.indices

    def bounded(width, k):
        assert width < 16 or k <= 2
        return old(width, k)

    monkeypatch.setattr(routes, "indices", bounded)
    net = construct(7001).double().eval()
    request, _ = demo()
    result = predict(net, request, route)
    groups = [tuple(g) for part in result["groups"] for g in part]
    assert len(set(groups)) == len(groups) == result["unique_verified"] <= limit
    assert (1, 6, 9, 13) in groups
    request["queries"] = request["queries"][::-1]
    changed = predict(net, request, route)
    assert changed["groups"] == result["groups"]
    assert changed["answers"] == result["answers"][::-1]


@torch.no_grad()
def test_vectorized_isolation_and_replay(observations):
    a, b, c = observations
    net = construct(71).double().eval()
    preds, keys = predict_batch(a, b, c, net)
    for i in range(len(a)):
        request = dict(examples=a[i], labels=b[i], queries=c[i])
        result = predict(net, request)
        wanted = {sum(1 << j for j in g) for group in result["groups"] for g in group}
        assert set(keys[i]) - {0} == wanted
        np.testing.assert_allclose(preds[i], result["probability_one"], atol=1e-5)
    dense, _ = predict_batch(a, b, c, None)
    torch.testing.assert_close(
        dense, net.predict(a, b, c, bayes(a, b)), atol=1e-5, rtol=1e-5
    )
    with pytest.raises(ValueError):
        predict_batch(a, b[:1], c, net)


def test_reject_bad_input():
    request, _ = demo()
    request["labels"][0] = 2
    with pytest.raises(ValueError):
        predict(construct(70), request)
