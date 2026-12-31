"""Checks on evidence, ordering, source state and independently scored receipts."""

import json
import math

import pytest
import torch

from experiments import prime
from experiments import prime_study as ps
from experiments import prime_worlds as worlds
from tools import audit_prime as audit


@pytest.mark.parametrize("program", ["012?", "012&34^?", "01^02|&"])
def test_scalar_agrees_with_parallel(program):
    bits = sum(audit.scalar(program, x) << x for x in range(256))
    assert bits == worlds.evaluate(program)
    assert len(ps.syntax(program)) == 14
    assert ps.syntax(program)[2] == float(sum(c.isdigit() for c in program) == 5)


def test_unobserved_answers_cannot_influence_features():
    rng = torch.Generator().manual_seed(51)
    table = torch.rand(2, 256, 12, generator=rng) > 0.5
    args = (
        table[:, :, 0][:, :32].clone(),
        torch.tensor([[0, 1, 2]] * 2),
        torch.ones(2, 3),
        torch.zeros(2, 12, 14),
        torch.ones(2),
    )
    before = prime.evidence(table, *args)
    table[:, 35:] = ~table[:, 35:]
    after = prime.evidence(table, *args)
    for x, y in zip(before, after, strict=True):
        assert torch.equal(x, y)
    assert after[2].shape == (2, 8, 32)


def test_source_memory_returns_after_gap_and_restart():
    m = ps.Reliability("decay")
    m.update("A", [1, 1, 0])
    trust = m.trust("A")
    assert trust < m.trust("B")
    for _ in range(6):
        m.update("B", [0, 0, 0])
    restored = ps.Reliability("decay", json.loads(json.dumps(m.records)))
    assert restored.trust("A") == trust
    restored.update("A", [0, 0, 0])
    assert restored.trust("A") > trust
    assert m.trust("A") == trust


def test_full_echo_cannot_double_count_a_label():
    pool = torch.tensor([[0, 1], [0, 0], [1, 1]], dtype=torch.bool)
    teacher = ps.Teacher(torch.tensor([1, 0, 0]), 1, "x", 0.0, 1.0)
    picks, _, winner = ps.interview(
        pool, torch.tensor([0.0, 1.5]), math.log(9), teacher, "target"
    )
    assert picks == [0, 1, 0] and winner == 0


def test_rescore_rejects_bad_receipts():
    truth = worlds.evaluate("0")
    data = [{"names": ["0"]}]
    checked = [(truth, [truth], (1 << 160) - 1)]
    receipt = {"ids": [0], "exact": [True], "heldout": [160]}
    assert audit.rescore(data, checked, receipt).tolist() == [1]
    for key, bad in [("exact", [False]), ("heldout", [159]), ("ids", [-1])]:
        with pytest.raises(ValueError):
            audit.rescore(data, checked, {**receipt, key: bad})


def test_family_scores_follow_labels_after_shuffle():
    rows = [{"order": list(range(256)), "panel": 33} for _ in range(240)]
    rows.extend([{"order": list(range(256)), "panel": k} for k in (44, 43)])
    case = {
        "picks": [0, 1, 2],
        "replies": [0, 0, 0],
        "mistakes": [0, 0, 0],
        "winner": 0,
        "hit": True,
    }
    checks = [(0, [0], 0)] * 241 + [(0, [1], 0)]
    results = audit.controls(
        rows, checks, {"cold": [case] * 241 + [{**case, "hit": False}]}
    )["cold"]
    assert results["repeated"] == 1 and results["conditional"] == 0


def test_cyclic_pooling_preserves_choice():
    model = torch.nn.Module()
    model.project = torch.nn.Linear(32, 4)
    model.context = torch.nn.Identity()
    model.mix = torch.nn.Identity()
    model.readout = torch.nn.Linear(4, 1)
    ids = torch.arange(8)[None]
    costs = ids.float() * 10
    features = torch.zeros(1, 8, 32)
    for shift in range(8):
        prepared = tuple(v.roll(shift, 1) for v in (ids, costs, features))
        assert ps.decide(model, prepared).item() == 0


def test_repair_changes_only_edit_slots_and_is_budget_neutral():
    from tools.prime_repair import family, replace_edits

    target = worlds.evaluate("01^02|&")
    names = [p for bits, p in family().items() if bits != target][:160]
    x = list(range(32))
    obs = [(target >> i) & 1 for i in x]
    newer = replace_edits(names, x, obs)
    assert newer[:128] == names[:128] and newer[144:] == names[144:]
    assert len(set(map(worlds.evaluate, newer))) == len(newer) == 160
    assert target in set(map(worlds.evaluate, newer))


def test_paired_counts_preserve_regressions():
    from tools.evaluate_prime_repair import counts

    results = counts([{"panel": 45}] * 3, [True, False, True], [False, True, True])
    assert results["varied"] == {
        "n": 3,
        "before": 2,
        "after": 2,
        "wins": 1,
        "losses": 1,
    }
