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
