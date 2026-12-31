import pytest
from collections import Counter

from experiments import dia35, dia36, dia37, dia38, dia39, dia40, dia41 as d


def test_sources_and_forgetting():
    t = d.Tracker([("A", 1), ("B", 0)])
    assert t.choices("B")["pooled"] == "learned"
    assert t.choices("B")["recent"] == "guard"
    t.observe("B", 0)
    assert t.choices("A")["recent"] == "learned"
    assert t.choices("A")["pooled"] == "guard"
    t.observe("A", 0)
    t.observe("A", 0)
    assert t.choices("A")["recent"] == "guard"
    assert t.choices("A")["lifetime"] == "learned"
    with pytest.raises(ValueError):
        t.observe("A", True)


def test_schedule_and_non_overlap():
    seen = {nodes[-1][2] for nodes in dia35.targets().values()}
    for study in (dia36, dia37, dia38, dia39, dia40):
        seen.update(t for _, _, t in study.targets().values())
    assert len({t for _, _, t in d.targets().values()} - seen) == 936
    for cohort in ("smoke", "study", "repeat"):
        for panel in d.PANELS:
            seeds = d.seeds(panel, cohort)
            for i in range(0, len(seeds), 24):
                group = [d.schedule(s) for s in seeds[i : i + 24]]
                assert Counter(v["source"] for v in group) == dict(A=12, B=12)
                assert sum(v["condition"] == "clean" for v in group) == 12
                roles = []
                for j in range(0, 24, 2):
                    pair = group[j : j + 2]
                    assert {q["source"] for q in pair} == {"A", "B"}
                    roles.append(
                        next(q["source"] for q in pair if q["condition"] == "clean")
                    )
                assert [j for j in range(1, 12) if roles[j] != roles[j - 1]] == [
                    group[0]["switch"]
                ]
    plan = d.design("a" * 40, "study")
    assert len(plan["jobs"]) == 2160 and len(plan["spec"]["contrasts"]) == 4


def test_guard_fidelity_and_cost():
    seed = d.seeds("six", "smoke")[0]
    xs = dia35.order(seed)
    c = d.Campaign()
    with pytest.raises(ValueError):
        c.trial("six", seed + 1, {})
    r = c.trial("six", seed, {})
    mask = sum(1 << q for q in xs[:32])
    assert r["routes"]["recent"] == "guard"
    for b in ("good", "bad"):
        h = [dict(x=x, y=y) for x, y in r["history"]]
        h[-1]["y"] ^= int(b == "bad")
        _, points, _ = dia38.session(
            mask, int(r["labels"], 16), xs[32:160], "guard", None, prior=h
        )
        assert points[-1]["reviewed"] == r["branches"][b]["guard"]["program"]
    assert r["miss"] == int(
        r["history"][r["audit"]][1]
        != dia38.execute(r["target"], r["history"][r["audit"]][0])
    )
    with pytest.raises(ValueError):
        c.trial("six", seed + 2, {})


def test_causal_and_resume():
    assert d.causal_probe()["max_future_leak"] == 0
    assert (
        d.resume_runner(12, None) == d.resume_runner(12, 6) == d.resume_runner(12, 10)
    )


def test_bootstrap_units():
    rows = []
    for panel in d.PANELS:
        for seed in d.seeds(panel, "smoke"):
            meta = d.schedule(seed)
            base = dict(
                guard=dict(exact=0, correct=90), learned=dict(exact=1, correct=96)
            )
            rows.append(
                dict(
                    seed=seed,
                    panel=panel,
                    miss=0,
                    **meta,
                    branches=dict(good=base, bad=base),
                    routes={
                        k: "learned" if k in ("recent", "learned") else "guard"
                        for k in d.ARMS + d.REFERENCES
                    },
                )
            )
    result = d.summarize(rows)
    assert result["streams"] == 3 and not result["passes"]
    assert result["paired"]["guard"]["ci95_pp"] == [100.0, 100.0]
    assert result["paired"]["learned"]["ci95_pp"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="partial"):
        d.summarize(rows[:-1])


def test_sensitivity_matches_enumeration():
    from itertools import product
    from math import comb
    from tools.sensitivity_dia41 import selection_probability

    for k in range(4):
        for b in range(4):
            p = comb(2, b) / comb(3, b)
            assert selection_probability(k, b) == pytest.approx(1 - p**k)
            # When checking one reply out of three, enumerate every possible position.
            if b == 1:
                assert selection_probability(k, 1) == pytest.approx(
                    sum(0 in orders for orders in product(range(3), repeat=k)) / 3**k
                )
    with pytest.raises(ValueError):
        selection_probability(1, 4)


def test_targeted_feedback_propagates():
    from itertools import product
    from tools.target_dia41 import pick, evaluate
    from experiments.dia33 import execute

    history = [[1, 0], [2, 0], [4, 0], [6, 0]]
    # Input 1 is the only incorrect reply for target 0. The bad
    # branch redirects the check to input 2 on every interview.
    assert pick("1", "0", history[:3], 2) == 0
    assert pick("0", "1", history[:3], 2) == 1

    def policy(program):
        return dict(
            program=program,
            exact=int(program == "0"),
            correct=96 if program == "0" else 48,
        )

    rows = [
        dict(
            stream=1,
            source=s,
            history=history,
            audit=2,
            target="0",
            routes=dict(
                guard="guard", learned="learned", recent="guard", three_checks="learned"
            ),
            branches=dict(
                good=dict(guard=policy("1"), learned=policy("0")),
                bad=dict(guard=policy("0"), learned=policy("1")),
            ),
        )
        for s in "ABAAA"
    ]
    p = 0.25
    totals = [0.0] * len(rows)
    for flags in product((0, 1), repeat=len(rows)):
        prob = p ** sum(flags) * (1 - p) ** (len(rows) - sum(flags))
        tracker = d.Tracker()
        for i, (row, flag) in enumerate(zip(rows, flags)):
            source = row["source"]
            scores = row["branches"]["bad" if flag else "good"]
            totals[i] += prob * scores[tracker.choices(source)["recent"]]["exact"]
            j = pick(
                scores["guard"]["program"], scores["learned"]["program"], history[:3], 2
            )
            x, y = history[j]
            tracker.observe(source, int(execute("0", x) != y))
    result = evaluate(rows, p)
    assert totals == pytest.approx([r["exact"] for r in result])
    assert result[-1]["probability"] == 0.9375


def test_public_memory_restarts_and_rejects_conflicts(tmp_path):
    from tools.trust_dia41 import predict, audit, read_state

    seed = d.seeds("five", "smoke")[0]
    xs = dia35.order(seed)
    gold = d.targets()["five", seed][2]
    examples = [[x, gold >> x & 1] for x in xs[:32]]
    seen = []

    def answer(x):
        seen.append(x)
        return gold >> x & 1

    def interrupt(x):
        if len(seen) == 2:
            raise KeyboardInterrupt
        return answer(x)

    def run(key, teacher=answer, src="A"):
        return predict(
            tmp_path, key, src, examples, teacher, pool=xs[32:160], mode="targeted"
        )

    with pytest.raises(KeyboardInterrupt):
        run("one", interrupt)
    with pytest.raises(ValueError, match="commit"):
        audit(tmp_path, "one", 1)
    with pytest.raises(ValueError, match="pending"):
        run("two")
    first = run("one")
    assert first["selector"] == "guard" and first["observations"] == 36
    assert first == run("one") and len(seen) == len(set(seen)) == 4
    trusted = (gold >> first["audit_input"] & 1) ^ 1
    assert audit(tmp_path, "one", trusted) == audit(tmp_path, "one", trusted) == 1
    assert len(read_state(tmp_path)["completed"]) == 1 and first == run("one")
    with pytest.raises(ValueError, match="conflicting"):
        audit(tmp_path, "one", 1 - trusted)
    with pytest.raises(ValueError, match="already used"):
        run("one", src="B")
    other = run("two", src="B")
    assert other["selector"] == "guard"
    audit(tmp_path, "two", gold >> other["audit_input"] & 1)
    assert run("three")["selector"] == "learned"


def test_audit_catches_altered_public_decision():
    import json
    from tools.audit_dia41 import rescore

    r = d.Campaign().trial("four", d.seeds("four", "smoke")[0], {})
    model = json.loads(d.dia40.scorer.WEIGHTS.read_bytes())
    rescore(r, model)
    r["branches"]["bad"]["guard"]["correct"] += 1
    with pytest.raises(ValueError, match="score drift"):
        rescore(r, model)


@pytest.mark.parametrize(
    "mode,conflicts,decision",
    [
        ("triage", 0, "quiet"),
        ("triage", 1, "audit"),
        ("triage", 2, "warn"),
        ("selective", 2, "audit"),
        ("targeted", 0, "audit"),
        ("any", 1, "warn"),
        ("both", 1, "quiet"),
    ],
)
def test_cost_modes(mode, conflicts, decision):
    from tools.cost_dia41 import action

    assert action(mode, "0", "1", [0, 1, 3][conflicts], 0) == decision


def test_unverified_signals_survive_restart(tmp_path, monkeypatch):
    import tools.trust_dia41 as cli

    def mock_interview(*args, **kwargs):
        return dict(
            questions=[dict(x=i, y=0) for i in (1, 2, 3, 4)],
            guard_postfix="0",
            postfix="1",
            observations=36,
        )

    monkeypatch.setattr(cli, "interview", mock_interview)

    def run(i, mode="any"):
        return cli.predict(tmp_path, i, "A", [], None, mode=mode)

    v = run("first")
    assert (
        v["unverified_warning"] and not v["requires_audit"] and "audit_input" not in v
    )
    assert "miss" not in cli.read_state(tmp_path)["completed"]["first"]
    assert run("second")["selector"] == "learned"
    assert run("first") == v
    with pytest.raises(ValueError, match="did not request"):
        cli.audit(tmp_path, "first", 0)
    with pytest.raises(ValueError, match="separate memory"):
        run("third", "targeted")
