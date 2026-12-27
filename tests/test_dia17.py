import json

import numpy as np
import pytest

from experiments.dia14_15_study import panel
from experiments.dia16 import Belief
from experiments.dia16_study import trial as reference
from experiments.dia17 import components, fit, frozen, public
from experiments.dia17_study import BLOCKS, trial


def test_training_interface():
    row = {"prior": [], "prefix": [], "arms": {"filter": {"purchase": ["x", {}]}}}
    assert public(row) == public(
        dict(row, seed=0, gold=["secret"], block="rare", queries=[])
    )
    w = frozen()
    assert len(w) == 10 and min(w) > 0 and abs(sum(w) - 1) < 1e-10
    with pytest.raises(ValueError):
        fit(np.zeros((2, 10)))
    np.testing.assert_allclose(list(fit(np.eye(10))["weights"].values()), 0.1)


@pytest.mark.parametrize("name", list(BLOCKS))
def test_trial(name):
    case = panel(name, 172000 + list(BLOCKS).index(name))
    old = reference(case)
    r = trial(case)
    assert r == json.loads(json.dumps(r))
    for mode in ("filter", "last", "value"):
        assert old["arms"][mode]["first"] == r["arms"][mode]["first"]
    for mode in ("uniform", "trained"):
        assert r["arms"][mode]["purchase"] == r["arms"]["filter"]["purchase"]
    for arm in r["arms"].values():
        x, reply = arm["purchase"]
        assert len(reply) == 7 and sum(map(len, reply)) == 48
        assert all(v == str(int(q == case.answer(x))) for q, v in reply.items())
        assert all(0 <= p <= 1.000001 for p in arm["confidence"] or [])
    evidence = components(Belief(case.prior, r["prefix"]))
    assert evidence.shape[0] == 10 and np.all(evidence >= 0)
    if name != "independent":
        assert evidence.sum() > 0
