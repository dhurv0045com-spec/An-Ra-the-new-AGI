import pytest

from experiments import dia34, dia34b
from experiments.dia33_campaign import design


@pytest.mark.parametrize("panel", dia34.PANELS)
def test_controls(panel):
    _, gold, mask, labels, pool, test = dia34.world(panel, 612)
    trial = dia34b.trial(panel, 612)
    arms = trial["arms"]
    original = dia34.acquire(
        "adaptive", dia34.committee(mask, labels)[1], pool, lambda x: gold >> x & 1
    )
    assert [
        {k: h[k] for k in ("x", "y", "p")} for h in arms["frozen"]["history"]
    ] == original
    assert arms["refresh"]["history"][:4] == arms["frozen"]["history"][:4]
    assert [h["x"] for h in arms["random"]["history"]] == pool[:12]
    assert bool(trial["clean"]) == (panel == "noise")
    for a in arms.values():
        xs = [h["x"] for h in a["history"]]
        assert len(set(xs)) == 12 and set(xs) <= set(pool)
        assert a["correct"] == sum(
            dia34.execute(a["program"], x) == (gold >> x & 1) for x in test
        )
        assert a["curve"][-1] == a["exact"]


def test_policy():
    assert dia34b.causal_probe()["max_future_leak"] == 0
    assert dia34b.resume_runner(12, None) == dia34b.resume_runner(12, 6)
    assert dia34b.next_query([(0, 0)], [23, 11], "explore", 1)["fallback"]
    assert not dia34b.next_query([(0, 0), (1 << 11, 0)], [23, 11], "explore", 1)[
        "fallback"
    ]
    for mask, labels, pool, prior in [
        (0, 1, [0], []),
        (1, 0, [0], []),
        (0, 0, [1, 1], []),
        (1, 0, [2], [{}]),
    ]:
        with pytest.raises(ValueError):
            dia34b.session(
                mask, labels, pool, "explore", lambda x: 0, prior=prior, stop=1
            )


def test_design():
    study = design("a" * 40, "study", refresh=True)
    assert len(study["jobs"]) == 1024
    assert study["spec"]["seeds"][0] == 510000
    assert design("a" * 40, "repeat", refresh=True)["spec"]["seeds"][0] == 530000
