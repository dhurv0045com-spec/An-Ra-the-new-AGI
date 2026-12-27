"""Transfer from ordered prior procedures. No teacher is needed for forecasting."""

from itertools import product

import pytest

from experiments.dia03.arena import value
from experiments.dia03.induce import Boundary, Scholar, apply_rule, fits, forecast
from experiments.dia03.scholar_study import prefix, world
from experiments.dia03.transfer import suffix


def test_variable_coverage():
    rules = list(fits(["a", "b", "a"], "0110", {}))
    assert rules == [{"a": "0", "b": "11"}]
    assert not list(fits(["a", "a"], "01", {}))
    assert apply_rule({"depth": 0, "reverse": False, "table": {}}, "1") is None
    assert forecast([None, None]) == ([], [])


def test_forecast_across_length_and_order():
    for seed in (1001, 1002):
        old, new = world(seed)
        prior = [w for pair in old for w in pair]
        for x, y in new:
            assert forecast(prior + [x])[0][0] == y


def test_prefix_judge():
    for chars in product("rs", repeat=6):
        word = "".join(chars)
        assert value(prefix("rsr"), word) == str(int(word.startswith("rsr")))


@pytest.mark.parametrize("kind", [prefix, suffix])
def test_purchased_contrasts_resume(kind):
    old, new = world(912)
    x, y = new[0]
    m = Boundary()
    m.mind.bank = [suffix(w) for pair in old for w in pair] + [suffix(x)]
    q = m.start()
    teacher = kind(y)
    for _ in range(32):
        assert q not in m.mind.live["seen"]
        other = Boundary(m.snapshot())
        assert other.question() == q
        reply = value(teacher, q)
        q = m.answer(reply)
        assert other.answer(reply) == q
    assert all(
        c + y in m.mind.live["seen"] and y + c in m.mind.live["seen"] for c in "rs"
    )
    assert m.mind.live["queries"] == len(m.mind.live["seen"])


def test_no_history_does_not_invent_answers():
    student = Scholar()
    student.start()
    for _ in range(32):
        student.answer(0)
    assert student.finish()["status"] == "ambiguous"
    assert not student.mind.bank


def test_variable_budget_preserves_question_prefix():
    from experiments.dia03.loom import Loom
    from experiments.dia03.scholar_study import evaluate

    old, new = world(811, variable=True)
    assert len({len(y) for _, y in old}) > 1
    m = Loom()
    x, y = new[0]
    m.bank = [suffix(w) for pair in old for w in pair] + [suffix(x)]
    a = evaluate(Boundary, m.dump(), prefix(y), 44)
    b = evaluate(Boundary, m.dump(), prefix(y), 44, 2)
    assert a["top"] == b["top"]
    assert a["labels"] <= 128 and b["labels"] <= 256
    assert a["symbols"] <= 1024 and b["symbols"] <= 2048
    if a["first"] is not None:
        assert a["first"] == b["first"]
