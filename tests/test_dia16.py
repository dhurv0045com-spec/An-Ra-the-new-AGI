import json

import pytest

from experiments.dia14_15_study import panel
from experiments.dia14_15_study import trial as old
from experiments.dia16 import Belief
from experiments.dia16_study import BLOCKS, trial


@pytest.mark.parametrize("name", list(BLOCKS))
def test_frozen_parity_and_cost(name):
    case = panel(name, 161000 + list(BLOCKS).index(name))
    reference = old(case)
    result = trial(case)
    assert result == json.loads(json.dumps(result))
    assert result["prefix"] == reference["transcript"][:2]
    for m in ("last", "filter"):
        assert result["arms"][m]["first"] == reference["arms"][m]["first"]
    for m, arm in result["arms"].items():
        x, reply = arm["purchase"]
        assert x in case.pool and x not in {w for w, _ in result["prefix"]}
        assert len(reply) == 7 and sum(map(len, reply)) == 48
        assert all(bit == str(int(q == case.answer(x))) for q, bit in reply.items())
        if m in ("detect", "value", "entropy"):
            selected = next(r for r in result["scores"] if r["choice"][0] == x)
            assert selected[m] >= max(r[m] for r in result["scores"]) - 1e-11
    assert all(
        -1e-10 <= r["detect"] <= 1.000001 and 0 <= r["value"] <= 1.000001
        for r in result["scores"]
    )


def test_choice_needs_no_hidden_answers():
    case = panel("switch", 161123)
    r = trial(case)
    state = Belief(case.prior, r["prefix"])
    pool = [x for x in case.pool if x not in {w for w, _ in r["prefix"]}]
    frozen = r["arms"]["filter"]["purchase"][0]
    a, _ = state.choices(pool, (frozen, []))
    b, _ = state.choices(pool, (pool[-1], ["bad"]))
    for mode in ("value", "detect", "entropy"):
        assert a[mode] == b[mode]


@pytest.mark.parametrize("name", ["rare", "switch", "early", "independent"])
def test_revision(name):
    from experiments.dia16 import encode
    from experiments.dia16b import probes
    from experiments.dia16b import trial as revised

    case = panel(name, 163002)
    public = [x for x, _ in case.prior] + list(case.pool)
    classes = lambda words: {min(encode(x), 255 - encode(x)) for x in words}
    assert len(classes(probes(public))) == 24 and not classes(public) & classes(
        probes(public)
    )
    row = revised(case)
    assert row == json.loads(json.dumps(row))
    assert row["arms"]["tilt"]["purchase"] == row["arms"]["equal"]["purchase"]
    for m in ("joint", "probe"):
        x, reply = row["arms"][m]["purchase"]
        assert len(reply) == 7 and all(
            v == str(int(q == case.answer(x))) for q, v in reply.items()
        )
