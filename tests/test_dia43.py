"""Causal and scoring invariants for DIA-43."""

import numpy as np
import pytest
import torch

from experiments import dia33, dia43
from tools.audit_dia43 import check_world, paired


def test_library_and_shortlist(monkeypatch):
    bank = list(dia43.chains(4))
    assert len(bank) == len({t for _, t in bank}) > 128
    for expr, table in bank[::53]:
        assert dia43.evaluate(expr) == table
        assert table == sum(dia33.execute(expr, x) << x for x in range(256))
    raw = b"".join(t.to_bytes(32, "little") for _, t in bank)
    monkeypatch.setattr(
        dia43,
        "library",
        lambda: ([e for e, _ in bank], np.frombuffer(raw, dtype="<u8").reshape(-1, 4)),
    )
    order = list(range(0, 256, 8))
    labels = [dia33.execute(bank[-1][0], k) for k in order]
    initial = [p for p, _ in bank[:8]]
    expr, tables = dia43.expand(order, labels, initial, 16)
    assert expr[:8] == initial and len(set(tables)) == 16
    errors = [
        sum(dia33.execute(p, k) != y for k, y in zip(order, labels, strict=True))
        for p in expr[8:]
    ]
    assert errors == sorted(errors)
    with pytest.raises(ValueError):
        dia43.expand([0] * 32, labels, initial, 16)


class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.25))

    def forward(self, h, q):
        assert len(q) == 32
        return (torch.sigmoid(q * self.scale + h[:, :4, :8].mean(1, keepdim=True)),)


@pytest.mark.parametrize(
    "mode",
    [
        "original",
        "old_janus",
        "fixed",
        "committee",
        "janus",
        "mix",
        "vote4",
        "paired",
        "late",
        "shuffled",
        "soft",
    ],
)
def test_never_uses_unpurchased_labels(mode):
    model = dia43.FixedBatch(Fixture())
    g = torch.Generator().manual_seed(91)
    table, obs, source = [
        torch.randint(2, size, generator=g).float()
        for size in [(4, 96, 128), (4, 32), (4, 64)]
    ]
    selected, picks = dia43.policy(model, table, obs, source, mode)
    assert all(len(set(row)) == 3 for row in picks.tolist())
    altered = 1 - source
    altered.scatter_(1, picks, source.gather(1, picks))
    choice, again = dia43.policy(model, table, obs, altered, mode)
    assert torch.equal(selected, choice) and torch.equal(picks, again)
    _, first = dia43.policy(model, table, obs, 1 - source, mode)
    assert torch.equal(first[:, 0], picks[:, 0])


def test_clean_purchases_take_priority():
    table = torch.zeros(4, 96, 128)
    table[:, :, 1] = 1
    for mode in ("fixed", "committee", "vote4", "late", "shuffled"):
        choice, _ = dia43.policy(
            None, table, torch.zeros(4, 32), torch.ones(4, 64), mode
        )
        assert (choice == 1).all()


def test_audit_rejects_altered_result():
    programs = [p for p, _ in list(dia43.chains(4))[:128]]
    gold = [dia33.execute(programs[0], i) for i in range(256)]
    rec = {"winner": [0], "picks": [[0, 1, 2]], "exact": [True], "heldout": [160]}
    args = (
        programs,
        list(range(256)),
        gold[:32],
        gold,
        {"committee": rec},
        0,
        True,
        True,
    )
    assert check_world(*args) == dia43.evaluate(programs[0])
    rec["exact"] = [False]
    with pytest.raises(ValueError):
        check_world(*args)
    assert paired([1] * 240, [0] * 240)["delta_pp"] == 100
