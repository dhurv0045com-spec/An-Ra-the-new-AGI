import pytest

from experiments.dia33 import FULL, PANELS, execute, world, trial, search, summarize
from experiments.dia33_campaign import design


@pytest.mark.parametrize("panel", PANELS)
def test_sparse(panel):
    program, table, mask, labels = world(panel, 93)
    assert mask.bit_count() == 48
    assert (labels ^ (table & mask)).bit_count() == (2 if panel == "noise" else 0)
    assert table == sum(execute(program, i) << i for i in range(256))
    with pytest.raises(ValueError):
        search(mask, labels | (~mask & FULL))
    result = trial(panel, 93)
    assert result == trial(panel, 93)
    assert result["proposals"] == 92 + 16 * (18 + 135 + 15 + 90 + 12)
    for arm in result["arms"].values():
        wrong = int(arm["table"], 16) ^ table
        assert arm["exact"] == int(wrong == 0)
        assert arm["correct"] == 208 - (wrong & ~mask).bit_count()


def test_recovery():
    mask = sum(1 << i for i in range(48))
    labels = sum(execute("01&2|", i) << i for i in range(48))
    winner, fixed, _ = search(mask, labels)
    assert ((winner[2] & mask) ^ labels) == 0
    assert ((fixed[2] & mask) ^ labels) != 0


def test_design():
    groups = []
    for name in ("smoke", "study", "repeat"):
        plan = design("a" * 40, name)
        assert len(plan["jobs"]) == (80 if name == "smoke" else 1280)
        group = set(plan["spec"]["seeds"])
        assert all(group.isdisjoint(g) for g in groups)
        groups.append(group)


def test_aggregation():
    report = summarize([trial(p, 120 + i) for i, p in enumerate(PANELS)])
    assert report["primary"]["n"] == 2
    assert report["primary"]["counts"]["fixed"]["exact"] == 0


def test_probe():
    from experiments.dia33 import probe

    mask = FULL ^ ((1 << 48) - 1)
    indices = [probe(mask, i) for i in range(128)]
    assert min(indices) >= 48 and max(indices) > 240 and len(set(indices)) > 70


@pytest.mark.parametrize("panel", PANELS)
def test_reverse(panel):
    from experiments import dia33b

    record = dia33b.trial(panel, 82)
    assert record["proposals"] <= 6548
    assert design("b" * 40, "study", True)["spec"]["seeds"][0] == 370000
    with pytest.raises(ValueError):
        dia33b.reverse(0, 1, None)


def test_public_interface():
    from tools.discover_dia33 import discover

    examples = [[i, (i & 1) ^ ((i >> 1) & 1)] for i in range(48)]
    a = discover(examples)
    assert a == discover(reversed(examples))
    assert len(a["unseen_predictions"]) == 208
    assert all(
        v == ((x & 1) ^ ((x >> 1) & 1)) for x, v in a["unseen_predictions"].items()
    )
    for invalid in ([], [[256, 0]], [[0, 0], [0, 1]], [[0, 2]]):
        with pytest.raises(ValueError):
            discover(invalid)
