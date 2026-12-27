import pytest
import torch

from experiments.janus_unified.mind import build
from experiments.milestone3 import acquire, generate, judge, learn, plans


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("fanout", [False, True])
def test_teacher_and_timing(stable, fanout):
    model = build("conditioned").eval()
    h, x, y, q, t, r, _ = generate(880001, 8, stable, fanout)
    assert torch.equal(t, torch.stack([v[:, idx] for v, idx in zip(q, r, strict=True)]))
    for row in r:
        assert (len(set(row.tolist())) < 8) == fanout
    words = torch.cat([h[:, :5, :8], x, q], 1)
    assert (words.bmm(words.transpose(1, 2)).abs().eq(8).sum(-1) == 1).all()
    with torch.no_grad():
        p, a = acquire(model, h.clone(), x, y, q)
        y2 = y.clone()
        y2[torch.arange(len(x)), a[1]] *= -1
        v, b = acquire(model, h.clone(), x, y2, q)
    assert a[:2] == b[:2]
    assert torch.equal(p[:, 0], v[:, 0])
    assert all(len(set(row)) == 3 for row in zip(*a, strict=True))


def test_control_known_rule():
    start = torch.ones(1, 8)
    goal = start.clone()
    goal[0, :2] = -1
    identity = torch.arange(8)[None]

    class Oracle:
        def __call__(self, h, q):
            return ((q + 1) / 2,)

    actions = plans(Oracle(), torch.zeros(1, 13, 20), 0, start, goal)
    assert judge(actions["lookahead"], start, goal, identity) == 8


def test_strategy_update():
    p = torch.zeros(100, 2, 4, 8, 8)
    y = torch.ones(100, 8, 8)
    p[:10, :, 0] = 1
    p[10:, :, 2] = 1
    assert learn(p, y) == {"ten": [0, 0], "hundred": [2, 2]}


def test_no_future_readings():
    from experiments.milestone3 import evidence

    h, x, y, *_ = generate(890001, 32, True, True)
    h[:, 10:, :8] = x[:, :3]
    h[:, 10:, 8:16] = y[:, :3]
    first = evidence(h, 1)
    h[:, 11:, 8:16] *= -1
    assert torch.equal(first, evidence(h, 1))
    assert evidence(h, 3).isfinite().all()
