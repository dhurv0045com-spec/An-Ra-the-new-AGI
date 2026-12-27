import numpy as np
import pytest

from experiments.dia13 import TemporaryVotes
from experiments.dia14_15 import condition, predict
from experiments.dia14_15_study import BLOCKS, SWITCH, panel, purchase, trial


@pytest.mark.parametrize("name", list(BLOCKS))
def test_matches_original(name):
    case = panel(name, 150900 + list(BLOCKS).index(name))
    t = trial(case)
    for mode in ("positive", "all", "baseline"):
        original = TemporaryVotes(case.prior, t["transcript"], mode)
        assert t["arms"][mode]["first"] == [original.rank(x)[0] for x in case.test]
        assert t["arms"][mode]["fallback"] == original.fallback
    assert t["arms"]["all"]["examined"] == t["arms"]["positive"]["examined"]
    if name in SWITCH:
        actual = [case.orders[case.words.index(x)] for x, _ in t["transcript"]]
        k = SWITCH[name]
        assert actual == [case.inactive] * k + [case.orders[-1]] * (3 - k)
        assert len(set(actual)) == 2


def test_hidden_label_independence():
    case = panel("switch", 151000)
    transcript = purchase(case)
    result, _ = predict(case.prior, transcript, case.test)
    reverse, _ = predict(case.prior, transcript, case.test[::-1])
    assert all(a["first"] == reverse[m]["first"][::-1] for m, a in result.items())
    transcript[0][1].pop("")
    with pytest.raises(ValueError):
        predict(case.prior, transcript, case.test)


def test_switch_and_reset():
    prior = np.array([0.5, 0.5])
    mask = np.array([[True, False], [True, False], [False, True]])
    weights, length, resets = condition(prior, np.ones_like(mask), mask)
    assert length == 1 and not resets
    assert not weights["all"].any()
    assert list(weights["filter"]) == [0, 1]
    mask[0] = False
    assert condition(prior, np.ones_like(mask), mask)[2] == 1


def test_filter_keeps_soft_evidence():
    prior = np.array([0.5, 0.5])
    mask = np.array([[True, False], [True, True], [True, True]])
    weights, length, _ = condition(prior, mask, mask)
    assert length == 3
    np.testing.assert_allclose(weights["filter"], [0.82, 0.18])


def test_rescore_rejects_changed_reply_label_and_score():
    from copy import deepcopy

    from tools.verify_dia14_15 import validate

    seed = 151011
    row = trial(panel("to_rare", seed)) | {"seed": seed, "block": "to_rare"}
    assert validate(row, "to_rare", seed) == row["arms"]
    wrong = deepcopy(row)
    replies = wrong["transcript"][1][1]
    q = next(k for k in replies if k)
    replies[q] = str(1 - int(replies[q]))
    with pytest.raises(ValueError, match="stale reply"):
        validate(wrong, "to_rare", seed)
    wrong = deepcopy(row)
    wrong["gold"][0] = "?"
    with pytest.raises(ValueError, match="hidden answer mismatch"):
        validate(wrong, "to_rare", seed)
    wrong = deepcopy(row)
    wrong["arms"]["filter"]["correct"] += 1
    with pytest.raises(ValueError, match="wrong score"):
        validate(wrong, "to_rare", seed)
