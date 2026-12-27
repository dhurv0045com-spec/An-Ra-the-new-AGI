import pytest
import torch

from experiments.janus_unified.lessons import PANELS, batch, episode
from experiments.janus_unified.mind import adapter, build
from experiments.janus_unified.screen import MODES, evaluate
from experiments.janus_unified.train import ARMS, objective


@pytest.mark.parametrize("kind", PANELS)
def test_lesson(kind):
    h, pool, answers, q, y = episode(23, 12, kind)
    x = torch.cat([h[:, :5, :8], pool, q], 1)
    assert torch.all((x @ x.transpose(1, 2)).abs().eq(8).sum(-1) == 1)
    assert torch.equal(q.sum(-1), (2 * y - 1).sum(-1))
    assert torch.equal(pool.sum(-1), answers.sum(-1))
    assert (h[:, 10:] == 0).all()
    assert ((h[:, 4:10, 18] > 0).sum(1) <= 1).all()
    for row in h:
        assert len(row[4:10, 8:16].unique(dim=0)) == 6


@pytest.mark.parametrize("arm", ARMS)
def test_numeric_and_grad(arm):
    model = build(arm)
    objective(model, *batch(17, 5, 12)).backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    model.eval()
    tokens = torch.arange(12).view(1, -1)
    probe = adapter(model, "test")._predict_numeric_fn
    for n in (4, 7, 12):
        torch.testing.assert_close(
            model(tokens)[0, n - 1, 0].sigmoid().item(), probe([bytes(range(n))])[0]
        )


def test_controls():
    m = build("unified").eval()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    for rows in evaluate(m, 201, 4, "unified").values():
        assert set(rows) == set(MODES)
        assert rows["always"]["refined"] == 16 and rows["single"]["refined"] == 0
        for row in rows.values():
            assert all(len(set(p)) == 3 for p in zip(*row["choices"], strict=True))
    torch.testing.assert_close(before, m.state_dict(), atol=0, rtol=0)


def test_constraints_by_independent_enumeration():
    from itertools import permutations

    from experiments.janus_unified.constraints import counts
    from experiments.janus_unified.lessons import teach

    orders = torch.tensor(list(permutations(range(8))))
    history, pool, answers, _, _ = episode(123, 8, "switch")
    for turn in range(4):
        base, accepted = counts(history)
        for i, h in enumerate(history):
            valid = (h[10:, :8][:, orders] == h[10:, 8:16][:, None, :]).all(-1).all(0)
            truth = (h[4, :8][orders][None, :, :] == h[4:10, 8:16][:, None, :]).all(-1)
            paid = (truth == (h[4:10, 18] > 0)[:, None]).all(0)
            for selector, expected in ((valid, base[i]), (valid & paid, accepted[i])):
                actual = torch.stack(
                    [torch.bincount(c, minlength=8) for c in orders[selector].T]
                )
                assert torch.equal(actual, expected)
        if turn < 3:
            teach(history, turn, pool[:, turn], answers[:, turn])


def test_contradiction_fallback():
    from experiments.janus_unified.constraints import condition

    h, _, _ = batch(123, 0, 5)
    h[:, 10:] = 1
    h[:, 11, 8:16] = -1
    prior = torch.rand(5, 8, 8).softmax(-1)
    assert torch.equal(condition(h, prior), prior)
