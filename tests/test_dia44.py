"""DIA-44 checks for planning, chronology and exact noise integration."""

import pytest
import torch

from experiments import dia44
from experiments.dia33 import execute
from experiments.dia43 import chains
from tools.audit_dia44 import evaluate, paths


def exhaustive(pool, w, depth, noise):
    if not depth:
        return w.max().item()

    def value(i):
        rest = torch.cat([pool[:i], pool[i + 1 :]])
        return sum(
            exhaustive(
                rest,
                w * (noise + (1 - 2 * noise) * (pool[i] == a).double()),
                depth - 1,
                noise,
            )
            for a in (0, 1)
        )

    return max(map(value, range(len(pool))))


@pytest.mark.parametrize("rate", [0.0, 0.1, 0.25])
def test_exact_tree(rate):
    g = torch.Generator().manual_seed(324)
    q = torch.randint(0, 2, (4, 5, 6), generator=g).bool()
    w = torch.rand(4, 6, dtype=torch.double, generator=g)
    never = torch.zeros(4, 5, dtype=torch.bool)
    _, v = dia44.lookahead(q, w, never, 3, beam=5, noise=rate)
    for j in range(4):
        assert v[j].item() == pytest.approx(exhaustive(q[j], w[j], 3, rate), abs=1e-10)


def test_tree_paths():
    assert len(list(paths([0, 1, 2, 3, 4, 5, 6]))) == 8
    with pytest.raises(ValueError):
        list(paths([0, 0, 1, 2, 3, 4, 5]))


def test_held_out_labels_cannot_enter():
    g = torch.Generator().manual_seed(44)
    table = torch.randint(0, 2, (3, 256, 128), generator=g).float()
    y = torch.randint(0, 2, (3, 32), generator=g).float()
    with pytest.raises(ValueError):
        dia44.build_tree(table, y, "plan")
    for arm in dia44.COMMITTEE:
        batch = dia44.build_tree(table[:, :96], y, arm)
        for j in range(3):
            assert len(list(paths(batch["questions"][j]))) == 8
            one = dia44.build_tree(table[j : j + 1, :96], y[j : j + 1], arm)
            assert all(one[k] == [batch[k][j]] for k in one)


def test_cold_rescore():
    expr = [x for x, _ in list(chains(4))[:128]]
    table = torch.tensor([[execute(e, i) for e in expr] for i in range(256)]).float()
    obs = table[:32, 0]
    trees = {
        a: dia44.build_tree(table[None, :96], obs[None], a) for a in dia44.COMMITTEE
    }
    cases = {a: (b["questions"][0], b["choices"][0]) for a, b in trees.items()}
    _, r = evaluate(expr, list(range(256)), obs.tolist(), dia44_truth(expr[0]), cases)
    assert all(v[0, 0] == 1 for v in r.values())
    cases["hard"][1][0] = (cases["hard"][1][0] + 1) % 128
    with pytest.raises(ValueError):
        evaluate(expr, list(range(256)), obs.tolist(), dia44_truth(expr[0]), cases)


def dia44_truth(expr):
    return sum(execute(expr, x) << x for x in range(256))


def test_posterior_flags_require_public_evidence():
    from tools.diagnose_dia44 import suspicion

    past = torch.zeros(1, 2)
    predicted = torch.tensor([[[[0, 1], [0, 0], [1, 1]]]])
    replies = torch.tensor([[[1, 1, 1]]])
    expected = torch.tensor([[[0.1, 1, 0]]], dtype=torch.double)
    torch.testing.assert_close(suspicion(past, predicted, replies), expected)


def test_impossible_branch_has_finite_scores():
    zero = torch.zeros(2, 3, dtype=torch.double)
    pool = torch.ones(2, 4, 3, dtype=torch.bool)
    assert torch.isfinite(dia44.split_score(pool, zero)).all()
