from collections import Counter
from dataclasses import replace

import pytest

from experiments import dia34, dia35, dia36, dia37, dia38, dia39 as d
from experiments.dia33 import LEAVES


def test_fresh_panels_balanced_errors():
    seen = {nodes[-1][2] for nodes in dia35.targets().values()}
    for study in (dia36, dia37, dia38):
        seen.update(t for _, _, t in study.targets().values())
    assert len({t for _, _, t in d.targets().values()} - seen) == 225
    for cohort in ("study", "repeat", "smoke"):
        for panel in d.PANELS:
            seeds = d.seeds(panel, cohort)
            assert Counter(d.corruption(s)[0] for s in seeds) == {
                i: len(seeds) // 3 for i in range(1, 4)
            }
    plan = d.design("a" * 40, "study")
    assert len(plan["jobs"]) == 648 and len(plan["spec"]["contrasts"]) == 5


def test_switch_gate_and_repeat():
    state = d.Decision(
        "0",
        ((5, 0), (6, 0), (7, 1)),
        tuple((node, 0) for node in LEAVES[:4]),
        0,
        (3, 1, 4, 8),
        0,
        0,
        (),
    )
    assert d.select(state, "split") == 3
    assert d.select(state, "repeat") == 5
    assert d.select(state, "isolate") == 4
    assert d.finish(state, "isolate", lambda x: 1)["program"] == "2"
    assert d.finish(state, "isolate", lambda x: 0)["program"] == "0"
    for y in (0, 1):
        assert d.finish(state, "split", lambda x: y)["program"] == "0"
    d.finish(state, "repeat", lambda x: 1)
    assert state.history[0] == (5, 0)
    only_incumbent = replace(state, remaining=(1, 3))
    assert d.select(only_incumbent, "split") == 3
    for arm in ("hold", "isolate"):
        assert (
            d.finish(only_incumbent, arm, lambda x: pytest.fail("unexpected"))["x"]
            is None
        )
    with pytest.raises(ValueError):
        d.finish(state, "isolate", lambda x: True)
    with pytest.raises(ValueError):
        d.select(state, "other")


def test_weights():
    v = dict(x=3, truth=1, echo=0, good=dict(exact=1), bad=dict(exact=0))
    assert [d.expected(v, r, "exact") for r in d.VERIFIERS] == [1, 0.75, 0]
    v["echo"] = 1
    assert d.expected(v, "echo", "exact") == 1
    v["echo"] = None
    assert d.expected(v, "echo", "exact") == 0.75


def test_guard_reference():
    xs, gold = d.fixture()
    mask = dia34.bits(xs[:32])
    for flip in (0, 1, 3):
        calls = []

        def teacher(x):
            calls.append(x)
            return (gold >> x & 1) ^ int(len(calls) == flip)

        history, points, _ = dia38.session(
            mask, gold & mask, xs[32:160], "guard", teacher
        )
        calls.clear()
        state = d.prepare(mask, gold & mask, xs[32:160], teacher)
        assert state.incumbent == points[3]["reviewed"]
        assert state.flag == points[3]["flag"]
        final = d.finish(state, "guard", teacher)
        assert final["program"] == points[-1]["reviewed"]
        assert calls == [q["x"] for q in history]


def test_replay_and_causality():
    assert d.causal_probe()["max_future_leak"] == 0
    assert (
        d.resume_runner(12, None) == d.resume_runner(12, 6) == d.resume_runner(12, 10)
    )


def test_costs_and_scores():
    rows = [d.trial(p, d.seeds(p, "smoke")[0]) for p in d.PANELS]
    report = d.summarize(rows)
    assert report["logical_fits"] == 9 * 25
    for t in d.CONDITIONS:
        stats = report["primary"][t]
        for reg in d.VERIFIERS:
            scores = stats[reg]
            assert len({scores[a]["labels"] for a in d.MATCHED}) == 1
            assert scores["hold"]["buys"] == 0 and scores["guard"]["buys"] == 3
            for a, v in scores.items():
                assert v["wasted"] >= 0
                assert (
                    v["exact"] - scores["hold"]["exact"] == v["repaired"] - v["damaged"]
                )
                assert v["labels"] <= 108
                if a != "repeat":
                    assert stats["independent"][a] == stats["echo"][a]


def test_corruption_is_separate_from_order():
    import random

    pairs = [(dia35.order(s)[0] // 8, d.corruption(s)[1]) for p, s in d.targets()]
    assert all(
        d.corruption(s)[1] == random.Random(f"DIA39/early/{s}").randrange(32)
        for p, s in d.targets()
    )
    assert sum(a == b for a, b in pairs) < 25


def test_scalar_rescore_detects_drift():
    from tools.audit_dia39 import rescore

    r = d.trial("six", d.seeds("six", "smoke")[0])
    rescore(r)
    r["cases"]["mixed"]["outcomes"]["guard"]["bad"]["correct"] += 1
    with pytest.raises(ValueError, match="score drift"):
        rescore(r)


@pytest.mark.parametrize("policy", ["hold", "repeat", "split", "isolate", "random"])
def test_public_cli_and_resume(policy, tmp_path):
    from tools.interview_dia37 import interview

    seed = 1010000
    xs = dia35.order(seed)
    gold = d.targets()["four", seed][2]
    examples = [[x, gold >> x & 1] for x in xs[:24]]
    calls = []

    def answer(x):
        calls.append(x)
        return (gold >> x & 1) ^ int(len(calls) == 8 + d.corruption(seed)[0])

    def interrupt(x):
        if len(calls) == 10:
            raise KeyboardInterrupt
        return answer(x)

    checkpoint = tmp_path / "test.json"

    def run(teacher, method=policy):
        return interview(
            examples, teacher, pool=xs[24:160], checkpoint=checkpoint, policy=method
        )

    with pytest.raises(KeyboardInterrupt):
        run(interrupt)
    result = run(answer)
    assert result == run(lambda x: pytest.fail("repurchased"))
    assert result["observations"] == 24 + len(calls) in (35, 36)
    ref = d.trial("four", seed)["cases"]["late"]["outcomes"][policy]
    assert result["observations"] == ref["labels"]
    assert result["postfix"] == ref["good"]["program"]
    assert result["stopped_at_35"] == (ref["x"] is None)
    if ref["x"] is not None:
        assert result["rechecked"] == (policy == "repeat")
        assert result["verification"] == {"x": ref["x"], "y": ref["truth"]}
    with pytest.raises(ValueError, match="different interview"):
        run(answer, "guard")
