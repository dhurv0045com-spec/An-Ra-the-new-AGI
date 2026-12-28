import numpy as np
import pytest

from experiments.dia19 import Belief, N, effects
from experiments.dia19_campaign import design
from experiments.dia19_study import BLOCKS, simulate, trial, verify, world


@pytest.mark.parametrize("panel", BLOCKS)
def test_world(panel):
    graph, actual, root, _ = world(panel, 196001)
    expected = effects(actual)
    for r in range(N):
        assert simulate(actual, r, None) == 0
        assert simulate(actual, r, None, 1) == 1023
        assert [simulate(actual, r, a) for a in range(N)] == expected[r].tolist()
    model = Belief(graph, True)
    assert any(np.array_equal(rule, expected[root]) for rule in model.table)
    row = trial(panel, 196001)
    verify(row)
    row["arms"]["repair"][2]["correct"] = -1
    with pytest.raises(ValueError, match="score"):
        verify(row)


def test_chain():
    edges = tuple((i, i + 1) for i in range(9))
    model = Belief(edges, False)
    assert model.table[0, 4] == 1008
    assert model.table[9, 4] == 31
    assert model.table[4, 4] == 1023
    w = model.update(model.prior, 4, 31)
    assert w[9] > w[0]
    assert np.isclose(w.sum(), 1)
    assert len(design("a" * 40, True)["jobs"]) == 224


def test_same_first_probe():
    rows = [trial(p, 196000) for p in BLOCKS]
    for m in rows[0]["arms"]:
        assert len({r["arms"][m][0]["action"] for r in rows}) == 1
        assert len({tuple(r["arms"][m][0]["pred"]) for r in rows}) == 1


@pytest.mark.parametrize("panel", BLOCKS)
def test_cross(panel):
    row = trial(panel, 206002, True)
    verify(row, True)
    assert row["arms"]["pair"][0] == row["arms"]["repair"][0]
    assert row["arms"]["repair_reader"][0]["pred"] == row["arms"]["repair"][0]["pred"]
    row["arms"]["value_reader"][1]["action"] = -1
    with pytest.raises(ValueError, match="unmatched"):
        verify(row, True)
