from collections import Counter
import pytest

from experiments import dia34, dia35, dia36, dia37, dia38
from tools.query_dia37 import interview


def test_worlds():
    seen = {nodes[-1][2] for nodes in dia35.targets().values()}
    for earlier in (dia36, dia37):
        seen.update(t for _, _, t in earlier.targets().values())
    assert len({t for _, _, t in dia38.targets().values()} - seen) == 156
    for panel in dia38.PANELS:
        for cohort in ("study", "repeat", "smoke"):
            seeds = dia38.seeds(panel, cohort)
            assert Counter(dia38.corruption(s)[0] for s in seeds) == {
                i: len(seeds) // 4 for i in range(1, 5)
            }
    design = dia38.design("a" * 40, "study")
    assert len(design["jobs"]) == 360 and len(design["spec"]["contrasts"]) == 5


def test_exact_legacy_and_control():
    seed = 922000
    panel = "six"
    xs = dia35.order(seed)
    _, gold, _, _, _, _ = dia38.world(panel, seed)
    mask = dia34.bits(xs[:32])
    history, active, _ = interview(
        mask, mask & gold, dia34.bits(xs[24:32]), xs[32:160], lambda x: gold >> x & 1
    )
    result = dia38.trial(panel, seed)
    clean = result["cases"]["clean"]["outcomes"]
    assert clean["active"]["history"] == history
    assert clean["active"]["program"] == active[0][0]
    for name, case in result["cases"].items():
        outcomes = case["outcomes"]
        assert outcomes["active"]["history"] == outcomes["review"]["history"]
        assert [v["x"] for v in outcomes["fixed"]["history"]] == xs[32:36]
        assert [v["x"] for v in outcomes["last"]["history"][:3]] == xs[32:35]
        for v in outcomes.values():
            assert v["proposals"] == 27100
            assert v["exact"] == v["curve"][-1]
            assert v["correct"] == sum(
                dia38.execute(v["program"], x) == gold >> x & 1 for x in xs[160:]
            )
            assert v["eligible"] >= v["recovered"]
            assert len({q["x"] for q in v["history"]}) == 4
            for k, q in enumerate(v["history"], 1):
                assert q["x"] in xs[32:160]
                assert q["y"] == ((gold >> q["x"] & 1) ^ int(k == case["flip"]))
        assert bool(case["flip"]) == (name != "clean")


def test_flag_localizes_only_one_bad_reply():
    xs, gold = dia38.fixture()
    mask = dia34.bits(xs[:32])
    node = dia38.targets()["five", 921000]

    def single(m, y):
        return node, ((gold, 0),), (node,)

    def run(flip):
        seen = []

        def answer(x):
            seen.append(x)
            return (gold >> x & 1) ^ int(len(seen) in flip)

        return dia38.session(
            mask, gold & mask, xs[32:160], "guard", answer, search=single
        )[1]

    assert [v["flag"] for v in run({2})] == [0, 0, 2, 2, 2]
    assert [v["flag"] for v in run({1, 3})] == [0, 1, 1, 0, 0]
    assert run({1, 3})[-1]["remaining"] == 0
    with pytest.raises(ValueError):
        dia38.session(mask, gold & mask, xs[31:160], "guard", lambda x: 0)
    with pytest.raises(ValueError):
        dia38.session(
            mask,
            gold & mask,
            xs[32:160],
            "fixed",
            lambda x: 0,
            prior=[dict(x=xs[33], y=0)],
        )


def test_chronology_and_resume():
    assert dia38.causal_probe()["max_future_leak"] == 0
    state = dia38.resume_runner(12, None)
    assert state == dia38.resume_runner(12, 6) == dia38.resume_runner(12, 10)


def test_verification_and_audit():
    from tools.verify_dia38 import verify
    from tools.audit_dia38 import rescore

    a, b = dia34.execute("0", 1), dia34.execute("1", 1)
    assert a != b
    from experiments.dia33 import LEAVES

    for reply in (0, 1):
        calls = []

        def answer(x):
            calls.append(x)
            return reply

        expr, q = verify(LEAVES[:2], [0, 1, 2], "3", "targeted", answer)
        assert q["x"] == 1 and calls == [1]
        assert expr == str(1 - reply)
    assert verify(
        LEAVES[:1], [1], "0", "random", lambda x: pytest.fail("unexpected")
    ) == ("0", None)
    r = dia38.trial("four", 920000)
    rescore(r)
    r["cases"]["late"]["outcomes"]["guard"]["history"][0]["y"] ^= 1
    with pytest.raises(ValueError):
        rescore(r)


def test_public_guard(tmp_path):
    from tools.interview_dia37 import interview as ask

    seed = 922000
    xs = dia35.order(seed)
    _, gold, _, _, pool, _ = dia38.world("six", seed)
    turn, _ = dia38.corruption(seed)
    examples = [[x, gold >> x & 1] for x in xs[:24]]
    checkpoint = tmp_path / "guard.json"
    seen = []

    def teacher(x):
        assert x not in seen
        seen.append(x)
        return (gold >> x & 1) ^ int(len(seen) == 8 + turn)

    def pause(x):
        if len(seen) == 10:
            raise EOFError
        return teacher(x)

    with pytest.raises(EOFError):
        ask(examples, pause, pool=pool, checkpoint=checkpoint, policy="guard")
    result = ask(examples, teacher, pool=pool, checkpoint=checkpoint, policy="guard")
    expected = dia38.trial("six", seed)["arms"]["guard"]
    assert len(seen) == 12 and result["questions"][-4:] == expected["history"]
    assert result["postfix"] == expected["program"]
    assert bool(result["possible_error"]) == bool(expected["flag"])
    if expected["flag"]:
        alert = result["possible_error"]
        assert alert["observed"] != alert["predicted"]
        assert result["questions"][alert["purchase"] - 1] == dict(
            x=alert["x"], y=alert["observed"]
        )
    with pytest.raises(ValueError):
        ask(examples, teacher, pool=pool, checkpoint=checkpoint, policy="review")


def test_optional_verification_resume(tmp_path):
    from tools.interview_dia37 import interview as ask

    seed = 920000
    xs = dia35.order(seed)
    _, gold, _, _, _, _ = dia38.world("four", seed)
    examples = [[x, gold >> x & 1] for x in xs[:32]]
    seen = []

    def answer(x):
        assert x not in seen
        seen.append(x)
        return (gold >> x & 1) ^ int(len(seen) == dia38.corruption(seed)[0])

    def call(verify):
        return ask(
            examples,
            answer,
            pool=xs[32:160],
            checkpoint=tmp_path / "extra.json",
            policy="guard",
            verify_extra=verify,
        )

    first = call(False)
    extended = call(True)
    assert first["questions"] == extended["questions"][:4]
    assert (
        extended["observations"] == 37
        and extended["verification"] == extended["questions"][-1]
    )
    assert extended == call(True)
    with pytest.raises(ValueError):
        ask(examples, answer, policy="active", verify_extra=True)
