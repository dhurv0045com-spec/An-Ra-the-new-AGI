import numpy as np
import pytest

from experiments import dia17_study, dia18
from experiments.dia14_15_study import panel
from experiments.dia16 import word
from tools.verify_dia16 import check


def test_decisions():
    scores = np.array([[0.7, 0.7], [1, 0.6], [0.76, 0.68]])
    assert dia18.select(scores) == {"floor": 0, "regret": 1, "mean": 1}
    assert set(dia18.select(np.ones((4, 2))).values()) == {0}


def test_missed_reply_groups():
    pred = np.array([[1, 2, 4, 8], [2, 1, 4, 8]], dtype=np.uint8)
    guesses = [word(i) for i in (1, 2, 16, 32, 64, 128)]
    assert dia18.utility(pred, 0, guesses, np.ones(4) / 4) == 0.75


@pytest.mark.parametrize("name", dia18.BLOCKS)
def test_controls(name):
    seed = 182000 + list(dia18.BLOCKS).index(name)
    case = panel(name, seed)
    ref = dia17_study.trial(case)
    row = dia18.trial(case)
    check(row | {"block": name, "seed": seed}, name, seed, dia18)
    for m in ("filter", "value", "trained_active"):
        for key in ("purchase", "first", "confidence"):
            assert ref["arms"][m][key] == row["arms"][m][key]
    for m in dia18.METHODS:
        for c in ("legacy", "trained_active"):
            if row["arms"][m]["purchase"] == row["arms"][c]["purchase"]:
                assert row["arms"][m]["first"] == row["arms"][c]["first"]


@pytest.mark.parametrize("block", ["recurring", "switch"])
def test_counterfactual_timing(block):
    from tools.dia18_changes import changes
    from tools.dia18_twins import twin

    seed = 183001
    row = dia18.trial(panel(block, seed)) | {"seed": seed, "block": block}
    scores = twin(row)
    for m, (stay, switch, distinct, stay_hit, switch_hit) in scores.items():
        assert (stay if block == "recurring" else switch) == row["arms"][m]["correct"]
        assert distinct in (0, 1)
        assert not distinct or stay_hit or switch_hit
    assert changes([row], "floor", "floor") == {"same": 1}
    row["arms"]["floor"]["purchase"] = ["invalid", {}]
    with pytest.raises(ValueError, match="anticipates"):
        twin(row)
