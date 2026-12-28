import pytest
from experiments import dia34
from experiments.dia33_campaign import design


@pytest.mark.parametrize("panel", dia34.PANELS)
def test_public(panel):
    _, gold, mask, labels, pool, test = dia34.world(panel, 910)
    assert len(set(pool + test)) == 232
    assert mask.bit_count() == 24 and not mask & dia34.bits(pool + test)
    assert ((gold & mask) ^ labels).bit_count() == (2 if panel == "noise" else 0)
    r = dia34.trial(panel, 910)
    for a in r["arms"].values():
        xs = [h["x"] for h in a["history"]]
        assert len(xs) == len(set(xs)) == 12 and set(xs) <= set(pool)
        assert a["correct"] == sum(
            dia34.execute(a["program"], x) == (gold >> x & 1) for x in test
        )


def test_chronology():
    _, gold, mask, labels, pool, _ = dia34.world("chain", 123)
    original, c = dia34.committee(mask, labels)
    assert original == dia34.fit(mask, labels)
    assert len(set(t for t, _ in c)) == len(c) == 64

    def query(arm, flip):
        seen = []

        def oracle(x):
            seen.append(x)
            return (gold >> x & 1) ^ int(flip and len(seen) >= 4)

        return [h["x"] for h in dia34.acquire(arm, c, pool, oracle)]

    assert query("adaptive", False)[:4] == query("adaptive", True)[:4]
    assert query("planned", True) == query("planned", False)
    assert query("adaptive", False)[0] == query("planned", False)[0]
    assert query("random", True) == pool[:12]


def test_plan():
    spec = design("a" * 40, "study", active=True)
    assert len(spec["jobs"]) == 768
    assert spec["spec"]["seeds"][0] == 430000
    with pytest.raises(ValueError):
        design("a" * 40, "repeat", True, True)


def test_session_only_sees_public_examples():
    from tools.query_dia34 import session

    _, gold, mask, labels, pool, _ = dia34.world("noise", 601)
    examples = [(x, labels >> x & 1) for x in range(256) if mask >> x & 1]
    result = session(examples, lambda x: gold >> x & 1, pool=pool)
    expected = dia34.trial("noise", 601)["arms"]["adaptive"]
    assert result["observations"] == 36
    assert result["queries"] == expected["history"]
    with pytest.raises(ValueError):
        session(examples, lambda x: 0, pool=[examples[0][0]])
