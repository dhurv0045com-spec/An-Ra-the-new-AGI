from itertools import permutations
import pytest

from experiments.janus.mind import Janus, digest
from experiments.janus_joint import evaluate, provisional


def test_mass_and_restore():
    old = Janus("Janus")
    xs = list(permutations(range(4)))
    for x in xs:
        old.observe("a", x, int(x[0] > x[1]))
    stable = digest(old.state)
    edited = Janus.restore(old.state)
    edited.observe("a", xs[0], 1)
    with pytest.raises(ValueError):
        provisional(old, old, "a", .2)
    new = provisional(old, edited, "a", .2)
    assert new.predict("a", xs[0]) == pytest.approx(.8)
    for x in xs[1:]:
        new.observe("a", x, int(x[0] > x[1]))
    assert new.predict("a", xs[0]) == 0
    assert digest(old.state) == stable and not new.state["edits"]


def test_identical_first_question_and_budget():
    m = Janus("test")
    a, b = (evaluate(m, 493, 0, kind, 8) for kind in ("glitch", "reverse"))
    assert a["split"] == b["split"]
    for mode, row in a["trials"].items():
        assert len(set(row["queries"])) == 3
        assert row["queries"][0] == b["trials"][mode]["queries"][0]
    assert m.state["clock"] == 0
