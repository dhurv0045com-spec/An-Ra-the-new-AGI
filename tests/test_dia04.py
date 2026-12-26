"""DIA-04 question transfer contracts."""

import itertools

import pytest

from experiments.dia03.analogy import ask_analogy, contrast, extend, prepare
from experiments.dia03.arena import meter, value
from experiments.dia03.loom import Loom, digest, teach
from experiments.dia03.probes import begin, patterns, probe, propose
from experiments.dia03.transfer import LIMITS, lock, suffix, trial


def test_patterns_follow_history_and_cover_roles():
    assert patterns({}, "xy") == []
    assert patterns({"1": 3, "01": 2, "001": 1}, "xy") == [["x", "y"], ["y", "x"]]
    assert patterns({"11": 1, "011": 1}, "xy") == [["x", "yy"], ["y", "xx"]]
    with pytest.raises(ValueError, match="Binary"):
        patterns({"01": 1}, "uvw")


def test_current_replies_change_priority():
    job = {
        "seen": {"y": "0", "xy": "0", "x": "0", "yx": "1"},
        "edits": [["x", "y"], ["y", "x"]],
        "adapt": False,
    }
    assert propose(job) == "xxy"
    job["adapt"] = True
    assert propose(job) == "yyx"


def test_judge_generators():
    for n in range(10):
        for chars in itertools.product("rs", repeat=n):
            word = "".join(chars)
            assert value(suffix("rsrs"), word) == str(int(word.endswith("rsrs")))
    assert value(lock(4, 1), "qqqqp") == "1"
    assert value(lock(4, 1), "q" * 8 + "p") == "0"


def test_analogy_recovers_paths_without_label_semantics():
    bank = [suffix("rss"), suffix("rsss"), suffix("rssss")]
    examples = [contrast(p) for p in bank]
    assert examples == ["011", "0111", "01111"]
    bank[0]["out"] = ["no" if x == "1" else "yes" for x in bank[0]["out"]]
    assert contrast(bank[0]) == "011"
    edits = extend(examples, "uv")
    assert "uvvvvv" in edits and "vuuuuu" in edits
    assert edits == extend(list(reversed(examples)), "uv")
    assert edits == extend(examples + examples, "uv")
    assert extend([], "uv") == []
    assert contrast({"next": [[0, 0]], "out": ["O"]}) is None


@pytest.mark.parametrize("strategy", ["adaptive", "analogy"])
def test_pending_question_restarts_and_no_teacher_peek(strategy):
    m = Loom()
    m.bank = [suffix("rrs"), suffix("rrrs")]
    m.policy.update({"1": 2, "01": 1})
    old = digest(m.bank)
    if strategy == "adaptive":
        begin(m, "rs", 12, strategy)
        ask = probe
    else:
        prepare(m, "rs", 12)
        ask = ask_analogy
    for _ in range(55):
        w = ask(m.live)
        other = Loom.restore(m.dump())
        assert w == ask(other.live)
        assert w not in m.live["seen"]
        answer = str(int(w.endswith("rrrrs")))
        for copy in [m, other]:
            teach(copy.live, answer)
        assert ask(m.live) == ask(other.live)
        assert m.dump() == other.dump()
    assert digest(m.bank) == old


def test_crossover_budget_and_fresh_control():
    m = Loom()
    m.policy.update({"1": 2, "01": 1})
    original = m.dump()
    w = meter(7, 1, "xy", 2)
    warm = trial(original, w, 3100, "adaptive")
    assert warm["exact"][-1] and warm["committed"]
    assert warm["labels"] <= LIMITS[-1][0] and warm["symbols"] <= LIMITS[-1][1]
    assert trial(original, w, 3100, "fresh") == trial(Loom().dump(), w, 3100, "fresh")
    assert original == m.dump()


def test_ambiguous_history_has_two_consistent_explanations():
    from experiments.dia03.apprentice import Apprentice

    student = Apprentice()
    student.start()
    for _ in range(50):
        student.answer(0)
    verdict = student.finish()
    assert verdict["status"] == "ambiguous" and not student.mind.bank
    w = verdict["unseen_suffix"]
    candidate = suffix(w)
    assert all(value(candidate, x) == y for x, y in student.mind.live["seen"].items())
    assert value(candidate, w) == "1"
    copy = Apprentice(student.snapshot())
    assert copy.question() == student.question()
    copy.abandon()
    assert copy.mind.live is None


def test_apprentice_notebook(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from tools.build_apprentice_notebook import build

    monkeypatch.chdir(tmp_path)
    path = Path(__file__).resolve().parents[1] / "notebooks/BALAH_APPRENTICE.ipynb"
    nb = json.loads(path.read_text(encoding="utf8"))
    assert nb == build()
    env = {}
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            exec(compile("".join(c["source"]), c["id"], "exec"), env)  # noqa: S102
    assert not env["owner"].mind.bank and not env["file"].exists()
    teach = next(
        "".join(c["source"])
        for c in nb["cells"]
        if "TEACH = False" in "".join(c["source"])
    )
    env["input"] = lambda _: str(int(env["owner"].question().endswith("rrs")))
    exec(teach.replace("TEACH = False", "TEACH = True"), env)  # noqa: S102
    assert env["file"].exists()
    exec(teach, env)  # noqa: S102
    assert env["owner"].predict("rs" * 10 + "rrs") == 1
    assert env["owner"].predict("ss" * 10) == 0
