"""Provisional votes should be reversible across a cold restart."""

import json

from experiments.dia03.adaptive_groups import AdaptiveGroups, active_groups
from experiments.dia03.provisional_study import report, schedule


def test_withhold_only_when_supported():
    groups = ((0,), (1,))
    assert active_groups(groups, "provisional") == groups
    mixed = ((0, 1), (2,))
    assert active_groups(mixed, "adaptive") == mixed
    assert active_groups(mixed, "provisional") == ((0, 1),)


def test_reactivate_after_resume():
    a = ["srr", "rrs"]
    b = ["srr", "rsr"]
    m = AdaptiveGroups([a, a, b])
    before = m.rank("srr", "provisional")
    assert m.best_count == 2 and m.active_count == 1
    fresh = AdaptiveGroups(json.loads(json.dumps(m.examples)))
    assert fresh.rank("srr", "provisional") == before
    fresh.update("srr", {"": "0", "rsr": "1"})
    # Equal support need not break ties in observation order.
    assert set(fresh.rank("srr", "provisional")[:2]) == {"rrs", "rsr"}
    assert fresh.active_count == 2 and fresh.examples == [a, a, b, b]


def test_paired_histories():
    for seed in range(3501, 3507):
        a = schedule(seed, "once")
        b = schedule(seed, "returns")
        assert [i for i in range(16) if a[i] != b[i]] == [10, 12, 15]
        assert a[5] == b[10] == b[12] == b[15]


def test_misses_are_counted():
    trial = {
        "hit": None,
        "exact": False,
        "wrong": False,
        "labels": 9,
        "symbols": 15,
        "active": None,
    }
    metrics = report([{"trials": {"adaptive": trial, "provisional": trial}}])
    assert metrics["adaptive"]["hit_cost"] == 129
    assert metrics["provisional"]["missing"] == 1


def test_control_replays_logged_ranks():
    from pathlib import Path

    from experiments.dia03.provisional_control import control

    path = (
        Path(__file__).resolve().parents[1]
        / "Experiment Result/BALAH/DIA11_control.json"
    )
    logged = json.loads(path.read_text(encoding="utf8"))
    assert control(count=4)["rows"] == logged["rows"][:4]
