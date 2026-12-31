"""Invariants for the frozen Janus transfer screen."""

import itertools

import torch

from experiments.janus_unified.lessons import episode, teach
from experiments.united42 import (
    boolean_worlds,
    candidates,
    consistent_suffix,
    credible_change,
    history,
    library,
    preserve_count,
    refresh,
    separate,
    switch_teacher,
)


def test_separation_is_optimal_and_distinct():
    _, pool, *_ = episode(123, 5, "stay")
    for x, idx in zip(pool, separate(pool), strict=True):

        def cost(triple, x=x):
            words = x[torch.as_tensor(triple)].T
            return int((words[None] == words[:, None]).all(-1).sum())

        assert len(set(idx.tolist())) == 3
        assert cost(idx) == min(cost(t) for t in itertools.combinations(range(8), 3))


def test_suffix_never_changes_consistent_evidence():
    h, x, y, *_ = episode(55, 40, "rare")
    for k in range(3):
        teach(h, k, x[:, k], y[:, k])
    same, flags = consistent_suffix(h)
    assert not flags.any()
    assert torch.equal(same, h)
    h[:, 10, 8] *= -1
    saved = h.clone()
    fresh, flags = consistent_suffix(h)
    assert flags.all()
    assert not credible_change(h, flags).any()
    assert not fresh[:, :11].any()
    assert torch.equal(fresh[:, 11:], h[:, 11:])
    assert torch.equal(saved, h)


def test_guard_accepts_permutation_change_but_not_noise():
    x = torch.eye(8)[:3].unsqueeze(0)
    h = history(torch.cat([x, x, x[:, :1]], 1), torch.cat([x, x, x[:, :1]], 1))
    h[:, 12, 8:16] = h[:, 11, 8:16]
    assert credible_change(h, consistent_suffix(h)[1]).all()
    h[:, 12, 8] *= -1
    assert not credible_change(h, consistent_suffix(h)[1]).any()


def test_refresh_charges_only_distinct_new_inputs_and_ignores_unbought_labels():
    h, x, y, *_ = episode(888, 4, "two")
    idx = torch.arange(3).expand(4, 3)
    for k in range(3):
        teach(h, k, x[:, k], y[:, k])
    flags = torch.tensor([True, False, True, False])
    for state in refresh(h, x, y, idx, flags):
        assert torch.equal(state[~flags], h[~flags])
        assert not state[flags, :10].any()
        for i in [0, 2]:
            picks = (state[i, 10:, :8, None] == x[i].T).all(1)
            assert picks.sum() == 3 and picks[0, 2] and not picks[1:, :3].any()
            assert picks.sum(0).max() == 1
            assert torch.equal(state[i, 10:, 8:16], y[i, picks.long().argmax(1)])
    for state in refresh(h, x, -y, idx, torch.zeros_like(flags)):
        assert torch.equal(h, state)
    for a, b in zip(
        refresh(h, x, y, idx, flags), refresh(h, x, -y, idx, flags), strict=True
    ):
        assert torch.equal(a[:, :, :8], b[:, :, :8])


def test_count_decoder_and_switch():
    _, x, y, q, target = episode(141, 24, "third")
    labels, gold = switch_teacher(y, target, 14)
    assert torch.equal(labels.sum(-1), x.sum(-1))
    assert torch.equal(gold.sum(-1), (q > 0).sum(-1))
    for p in (torch.rand_like(q), torch.zeros_like(q)):
        out = preserve_count(p, q)
        assert torch.equal(out.sum(-1), (q > 0).sum(-1))
        assert not (
            (p.masked_fill(out.bool(), -1).amax(-1))
            > p.masked_fill(~out.bool(), 2).amin(-1)
        ).any()


def test_boolean_library_uses_only_public_labels():
    x, y = boolean_worlds(42, 22, 8)
    assert all(len(set(row.tolist())) == 256 for row in x)
    f = candidates(library(), x, y[:, :7])
    z = y.clone()
    z[:, 7:] = 1 - z[:, 7:]
    assert torch.equal(f, candidates(library(), x, z[:, :7]))
    assert torch.equal(f[:, :, :4], 1 - f[:, :, 4:])
    h = history(f[:, :7], f[:, :7])
    assert h.shape == (8, 13, 20)
    assert not h[:, 4:10].any()


def test_independent_postfix_rescore():
    from experiments.dia33 import execute
    from tools.audit_united42 import truth_table

    for expr in ("01^23&|", "65|21^&0|", "012&^"):
        assert truth_table(expr) == sum(execute(expr, i) << i for i in range(256))


def test_program_purchase_ignores_unobserved_labels():
    from experiments.united42_programs import choose

    g = torch.Generator().manual_seed(16)
    table = torch.randint(2, (5, 256, 8), generator=g).float()
    support = torch.randint(2, (5, 32), generator=g).float()
    pool = torch.randint(2, (5, 64), generator=g).float()
    first, picks = choose(None, table, support, pool, "split")
    altered = 1 - pool
    altered.scatter_(1, picks, pool.gather(1, picks))
    final, again = choose(None, table, support, altered, "split")
    assert torch.equal(picks, again)
    assert torch.equal(first, final)
