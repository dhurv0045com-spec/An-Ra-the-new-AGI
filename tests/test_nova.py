import itertools
import json

import numpy as np
import pytest
import torch

from experiments.nova.__main__ import demo, solve
from experiments.nova.agent import Agent
from experiments.nova.compose import Plan, compose
from experiments.nova.engine import (
    Explorer,
    Program,
    compile_rule,
    evolve,
    generate,
    induce,
    repair,
)
from experiments.nova.model import Nova, batch, loss
from tools.study_nova import score


def table(n):
    return np.asarray(list(itertools.product([0, 1], repeat=n)))


def test_causal_and_equivariant():
    x, y, *_ = batch(91, 2, 3)
    m = Nova(12, 2, True)
    order = torch.randperm(x.shape[-1])
    torch.testing.assert_close(
        m(x[:, :, order], y), m(x, y)[:, order], atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(m(x.flip(1), y.flip(1)), m(x, y), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(m(x, 1 - y), m(x, y), atol=1e-5, rtol=1e-4)
    z = y[:, :10].clone()
    z[:, 4:] = 1 - z[:, 4:]
    assert torch.equal(
        m.stream(x[:, :10], z)[:, :4], m.stream(x[:, :10], y[:, :10])[:, :4]
    )


def test_expansion_preserves_predictions_and_has_gradients():
    torch.manual_seed(61)
    data = batch(22, 1, 8, enriched=True)
    m = Nova(16, 2)
    child = m.extend(2, True)
    assert torch.equal(m(*data[:2]), child(*data[:2]))
    loss(child, data).backward()
    assert all(
        p.grad is not None and p.grad.abs().sum() > 0 for p in child.parameters()
    )
    same = Nova(16, 2, True, 2)
    same.load_state_dict(child.state_dict())
    assert list(same.state_dict()) == list(child.state_dict())


def test_generate_vector_rules_and_chain():
    x = table(5)
    y = np.stack([x[:, 1], 1 - x[:, 3]], axis=1)
    m = generate(None, x, y)
    assert np.array_equal(m.run(x) >= 0.5, y)
    second = generate(None, y, y[:, 0] ^ y[:, 1])
    assert np.array_equal(m.then(second, x)[:, 0] >= 0.5, y[:, 0] ^ y[:, 1])


def test_repeated_and_constant_serialization():
    x = table(4)
    a, b, c = x[:, :3].T
    y = (a ^ b) & (a | c)
    p = compile_rule(x, y, [0, 1, 2])
    s = Program.restore(json.loads(json.dumps(p.export())))
    assert np.array_equal(s.run(x) >= 0.5, y)
    assert s.source() == p.source()
    assert induce(x, np.ones(16)).wires == ()
    with pytest.raises(ValueError):
        p.run(x[:, :2])


def test_budget_no_repeated_answers():
    x = table(9)
    rng = np.random.default_rng(3)
    rng.shuffle(x)

    def target(z):
        return int(z[1] ^ z[4] ^ z[6])

    support = x[:48]
    y = [target(r) for r in support]
    seen = set(map(tuple, support))

    def ask(z):
        assert tuple(z) not in seen
        seen.add(tuple(z))
        return target(z)

    hard, log = Explorer().research(support, y, ask, budget=12, seed=41)
    assert len(log["purchases"]) == 12
    revised, _, _ = repair(None, support, y, hard, log)
    assert len(seen) == 60
    assert np.mean((revised.run(x) >= 0.5) == [target(r) for r in x]) > 0.95


def test_audit_cannot_be_reused():
    x = table(5)
    with pytest.raises(ValueError, match="fresh"):
        Agent().discover(x, x[:, 0], lambda row: 0, lambda: (x, x[:, 0]), budget=0)
    p = induce(x, x[:, 0])
    q = induce(x, x[:, 1])
    assert evolve(p, q, x, x[:, 0])[0] == p
    assert evolve(p, q, x, x[:, 1])[0] == q


def test_memory_bounded_and_replay():
    a = Agent(capacity=2, window=24)
    x = table(6)
    for i in range(6):
        a.install(induce(x, x[:, i]))
    assert len(a.bank) == 2
    for t in x:
        a.observe(t, t[3])
    b = Agent.restore(None, json.loads(json.dumps(a.state())))
    assert len(b.history) == 24 and len(b.bank) <= 2
    for row in x:
        assert a.observe(row, row[1]) == b.observe(row, row[1])
    assert a.act(x) == b.act(x)


def test_learned_composition_and_shuffled_features():
    r = np.random.default_rng(57)
    x = table(8)
    r.shuffle(x)
    a, b, c, d = x[:, :4].T
    parts = [a ^ b, a | c, d]
    y = (parts[0] & parts[1]) ^ parts[2]
    library = [
        compile_rule(x[:100], v[:100], w)
        for v, w in zip(parts, [(0, 1), (0, 2), (3,)], strict=True)
    ]
    plan, receipt = compose(
        None, library, x[100:152], y[100:152], x[152:200], y[152:200]
    )
    other = Plan.restore(json.loads(json.dumps(plan.state())))
    assert plan.render() == other.render()
    assert receipt["accept"] == bool(plan.library)
    assert np.array_equal(plan.run(x), other.run(x))


def test_cli_and_judge_controls():
    x = table(4)
    result = solve(None, {"examples": x, "labels": x[:, 0], "queries": x})
    assert np.array_equal(np.array(result["predictions"])[:, 0], x[:, 0])
    assert demo(None)["correct_on_128_fresh"] == 128
    with pytest.raises(ValueError):
        score(x[:, 0], np.full(16, np.nan))
    with pytest.raises(ValueError):
        induce(x, x[:, 0] * 2)


def test_safe_expansion_uses_post_fit_data():
    from experiments.nova.admission import challenge

    rows = table(6)
    x = rows[::2]
    hold = rows[1::2]
    with pytest.raises(ValueError):
        challenge(None, None, x, x[:, 1], x, x[:, 1])
    p, receipt = challenge(None, None, x, x[:, 1], hold, hold[:, 1])
    assert not receipt["accept"]
    assert np.array_equal(p.run(hold) >= 0.5, hold[:, 1])


def test_compose_selects_inputs_and_replays_on_new_rows():
    # Teach exactly two independent elementary operations on another input region.
    rows = table(8)
    np.random.default_rng(103).shuffle(rows)
    a, b, c, d = rows[:, :4].T
    u, v = a ^ b, c ^ d
    y = u ^ v
    lib = [
        compile_rule(rows[:80], u[:80], (0, 1)),
        compile_rule(rows[:80], v[:80], (2, 3)),
    ]
    plan, decision = compose(
        None, lib, rows[80:128], y[80:128], rows[128:160], y[128:160], limit=2
    )
    assert decision["accept"] and len(plan.library) == 2
    assert np.array_equal(plan.run(rows[160:]) >= 0.5, y[160:])


def test_newly_added_interaction_weights_are_exercised():
    original = Nova(8, 2)
    new = original.extend(0, True)
    x, y, *_ = batch(8, 0)
    assert torch.equal(new(x, y), original(x, y))
    new(x, y).square().mean().backward()
    assert new.interaction.weight.grad.abs().sum() > 0
