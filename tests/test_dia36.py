import pytest

from experiments import dia33, dia34, dia35, dia36


def test_fresh_functions_and_design():
    targets = dia36.targets()
    previous = {v[-1][2] for v in dia35.targets().values()}
    assert len({v[2] for v in targets.values()} - previous) == 204
    for (panel, _), (expr, support, table) in targets.items():
        assert set(expr) & set(dia33.OPS) == set(dia33.OPS)
        assert support.bit_count() == 4 + dia36.PANELS.index(panel)
        actual = sum(
            1 << i
            for i in range(8)
            if any(((table >> x) ^ (table >> (x ^ (1 << i)))) & 1 for x in range(256))
        )
        assert support == actual
    plan = dia36.design("a" * 40, "study")
    assert len(plan["jobs"]) == 384
    assert plan["spec"]["seeds"][0] == 710000
    assert len(plan["spec"]["contrasts"]) == 3


def test_scores_against_pairs():
    _, _, mask, labels, pool, _ = dia36.world("six", 722000)
    nodes = dia33.PAIRS
    scores = dia36.pair_scorer(mask, labels)(nodes)
    pairs = [
        (x, y)
        for x in range(256)
        if labels >> x & 1
        for y in range(256)
        if (mask ^ labels) >> y & 1
    ]
    for (_, used, t), (five, six, flex) in zip(nodes, scores):
        counts = [
            min(
                sum(
                    not ((x ^ y) & rest) and not ((t >> x ^ t >> y) & 1)
                    for x, y in pairs
                )
                for rest in group
            )
            for group in dia36.complements(used)
        ]
        assert [five, six] == counts[1:]
        assert flex == min(2 * c + n for c, n in zip(counts, dia36.SIZES))
    assert [s[0] for s in scores] == dia35.contradictions(mask, labels, nodes)
    assert dia36.pair_scorer(mask, 0)(nodes) == [(0, 0, 4)] * len(nodes)
    with pytest.raises(ValueError):
        dia36.search(1, 2)
    with pytest.raises(ValueError):
        dia36.choose(mask, labels, pool, pool[-1] + 256)


@pytest.mark.parametrize("panel", dia36.PANELS)
def test_no_leak(panel):
    seed = dia36.seeds(panel, "smoke")[0]
    _, gold, mask, labels, pool, test = dia36.world(panel, seed)
    r = dia36.trial(panel, seed)
    for trace, group, flips in (("clean", "arms", 0), ("corrupt", "noise", 2)):
        a = r[trace]
        start = int(a["initial"], 16)
        assert (start ^ labels).bit_count() == flips
        assert not start & ~mask
        for arm, out in r[group].items():
            h = a["history"] if arm != "last" else a["history"][:11] + [a["last"]]
            assert len({q["x"] for q in h}) == 12
            assert all(q["x"] in pool and (gold >> q["x"] & 1) == q["y"] for q in h)
            assert out["correct"] == sum(
                dia34.execute(out["program"], x) == gold >> x & 1 for x in test
            )
            assert out["exact"] <= out["support_match"] <= out["count_match"]
            assert out["exact"] <= out["offered"]


def test_resume_and_allowance():
    assert dia36.resume_runner(12, None) == dia36.resume_runner(12, 6)
    assert dia36.causal_probe()["max_future_leak"] == 0
    costs = dict.fromkeys(dia36.ARMS, 0.5)
    costs["last"] = 1.0
    assert dia36.timing(costs, 1)["passed"]
    costs["flex"] = 0.51
    assert not dia36.timing(costs, 1)["passed"]


def test_tolerant_question(monkeypatch):
    from tools.tolerant_dia36 import tolerant_choice

    mask = dia34.bits([0, 1])
    pool = list(range(2, 24))
    prefix = [dict(x=x, y=0) for x in pool[:11]]
    # Two tied voters miss one initial label. A third violates a purchase.
    monkeypatch.setattr(
        dia36, "search", lambda *args: (None, 3, {1, 2 | (1 << 19), 1 << 5})
    )
    decision = tolerant_choice(mask, 0, pool, prefix, 13)
    assert (decision["voters"], decision["errors"], decision["x"]) == (2, 1, 19)
    assert tolerant_choice(mask, 1, pool, prefix, 13)["x"] == 13
    with pytest.raises(ValueError):
        tolerant_choice(mask, 1, pool, prefix, 2)


def test_independent_audit():
    from tools.audit_dia36 import rescore

    row = dia36.trial("six", 722000)
    rescore(row)
    row["noise"]["last"]["count_match"] ^= 1
    with pytest.raises(ValueError):
        rescore(row)


def test_saved_interview_flex(tmp_path):
    from tools.discover_dia33 import discover
    from tools.query_dia34b import interview

    _, gold, mask, labels, pool, _ = dia36.world("six", 722001)
    examples = [(x, labels >> x & 1) for x in range(256) if mask >> x & 1]
    path = tmp_path / "saved.json"
    old = interview(examples, lambda x: gold >> x & 1, checkpoint=path, pool=pool)
    new = interview(
        examples,
        lambda x: pytest.fail("unexpected question"),
        checkpoint=path,
        pool=pool,
        refit="flex",
    )
    full = examples + [(q["x"], q["y"]) for q in old["queries"]]
    direct = discover(full, refit="flex")
    assert old["queries"] == new["queries"]
    assert new["final"] == direct["expression"]
    assert new["inputs"] == sorted(int(ch) for ch in direct["postfix"] if ch.isdigit())
    assert direct["postfix"] == dia36.trial("six", 722001)["arms"]["flex"]["program"]
