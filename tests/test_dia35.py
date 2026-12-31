import pytest
from experiments import dia33, dia34, dia35


def test_design_and_targets():
    targets = dia35.targets()
    assert len({nodes[-1][2] for nodes in targets.values()}) == 528
    assert all(
        set(expr) & set(dia33.OPS) == set(dia33.OPS)
        for nodes in targets.values()
        for expr, _, _ in nodes[-1:]
    )
    plan = dia35.design("a" * 40, "study")
    assert len(plan["jobs"]) == 1024
    assert plan["spec"]["seeds"][0] == 610000


@pytest.mark.parametrize("panel", dia35.PANELS)
def test_equivalence(panel):
    seed = dia35.seeds(panel, "smoke")[0]
    _, gold, initial, public, pool, test = dia35.world(panel, seed)
    r = dia35.trial(panel, seed)
    assert len(set(pool + test)) == 232
    assert {q["x"] for q in r["history"]} <= set(pool)
    mask, labels = dia35.transcript(initial, public, r["history"])
    assert mask.bit_count() == 36 and labels == gold & mask
    assert not mask & dia34.bits(test)
    for name, width in [("current", 16), ("wide", 32)]:
        forward, _, n = dia33.search(mask, labels, width=width)
        final, extra = dia35.reverse(mask, labels, forward)
        assert r["arms"][name]["program"] == final[0]
        assert r["arms"][name]["proposals"] == [n, n + extra]
    for name, a in r["arms"].items():
        assert a["correct"] == sum(
            dia33.execute(a["program"], x) == (gold >> x & 1) for x in test
        )
        assert not a["better_target"] or not a["offered"]
        assert all(kept <= offered for _, offered, kept in a["partial"])
    assert r["noise"].keys() == r["arms"].keys()
    nodes = dia35.targets()[panel, seed]
    assert dia35.contradictions(mask, labels, nodes[:-1]) == [0, 0, 0]


def test_pair_packing():
    _, _, mask, labels, _, _ = dia35.world("fork", 621000)
    pairs = [
        (x, y)
        for x in range(256)
        if labels >> x & 1
        for y in range(256)
        if (mask ^ labels) >> y & 1
    ]
    nodes = dia33.PAIRS
    expected = [
        min(
            sum(
                (x ^ y) & rest == 0 and not ((table >> x ^ table >> y) & 1)
                for x, y in pairs
            )
            for rest in dia35.residuals(used)
        )
        for _, used, table in nodes
    ]
    assert max(expected) > 0
    assert dia35.contradictions(mask, labels, nodes) == expected
    assert dia35.contradictions(mask, 0, nodes) == [0] * len(nodes)
    with pytest.raises(ValueError):
        dia35.search(1, 2, "context")
    with pytest.raises(ValueError):
        dia35.transcript(1, 0, [dict(x=0, y=1)])


def test_last_question():
    from tools.last_dia35 import last

    panel = "stress"
    seed = dia35.seeds(panel, "smoke")[0]
    _, gold, mask, labels, pool, _ = dia35.world(panel, seed)
    _, committee = dia34.committee(mask, labels)
    h = dia34.acquire("adaptive", committee, pool, lambda x: gold >> x & 1)
    choices = []
    for y in (0, 1):
        seen = []

        def buy(x):
            seen.append(x)
            return y

        result = last(mask, labels, pool, h[:11], h[11]["x"], buy)
        assert seen == [result["x"]]
        assert result["x"] in set(pool) - {q["x"] for q in h[:11]}
        choices.append(result["x"])
    assert choices[0] == choices[1]


def test_catalog():
    from tools.audit_dia35 import catalog, compatible

    tables, _ = catalog()
    assert len(tables) == 141120
    _, gold, mask, labels, _, _ = dia35.world("chain", 620000)
    assert compatible(mask, labels) == sum(t & mask == labels for t in tables)
    assert compatible(dia33.FULL, gold) == 1


def test_opt_in_refit_reuses_checkpoint(tmp_path):
    from tools.discover_dia33 import discover
    from tools.query_dia34b import interview

    panel = "split"
    seed = dia35.seeds(panel, "smoke")[0]
    _, gold, mask, labels, pool, _ = dia35.world(panel, seed)
    examples = [(x, labels >> x & 1) for x in range(256) if mask >> x & 1]
    path = tmp_path / "interview.json"
    old = interview(examples, lambda x: gold >> x & 1, checkpoint=path, pool=pool)
    new = interview(
        examples,
        lambda x: pytest.fail("teacher called"),
        checkpoint=path,
        pool=pool,
        refit="context",
    )
    assert new["queries"] == old["queries"]
    full = examples + [(h["x"], h["y"]) for h in new["queries"]]
    answer = discover(full, refit="context")
    assert answer["expression"] == new["final"]
    assert answer["postfix"] == dia35.trial(panel, seed)["arms"]["context"]["program"]
    with pytest.raises(ValueError):
        interview(examples, lambda x: pytest.fail("teacher called"), refit="unknown")
