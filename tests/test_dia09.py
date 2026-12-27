"""Behavioral contracts for DIA-09."""

import json
from dataclasses import asdict

import pytest

from experiments.dia03.selector import Selector, interleave
from experiments.dia03.selector_study import stream
from experiments.dia03.trust_study import lesson


def test_interleave_keeps_candidates_and_charges_once():
    queues = [["a", "b", "d"], ["c", "d", "e"]]
    assert interleave(queues, [1, 1]) == ["a", "c", "b", "d", "e"]
    assert interleave(queues, [1, 4]) == ["c", "d", "e", "a", "b"]
    with pytest.raises(ValueError):
        interleave(queues, [1])


def test_delayed_feedback_is_private_and_persistent():
    m = Selector(seed=111)
    x = "rrsrssrs"
    proposals = m.rank(x, "select")
    assert len(proposals) == len(set(proposals)) == 448
    assert m.credit == [0, 0] and not m.examples
    old = m.proposals[0][0]
    m.update(x, {"": "1", old: "0"})
    assert m.credit[0] > m.credit[1]
    assert m.examples == [[x, old]] and not m.proposals
    clone = Selector(**json.loads(json.dumps(asdict(m))))
    assert clone.rank(x, "select") == m.rank(x, "select")
    clone.update(x, {"": "1", "rrrrrrr": "0"})
    assert len(clone.examples) == 2 and len(m.examples) == 1


def test_two_arms_receive_same_pool():
    m = Selector(seed=91, credit=[0, 4])
    a = m.rank("rrrssrss", "equal")
    b = m.rank("rrrssrss", "select")
    assert b != a and set(a) == set(b)
    m.update("rrrssrss", {"": "0", b[0]: "0"})
    assert not m.examples


def test_budget_and_order_invariance():
    _, snapshot, teacher = next(stream(2121, "blocks"))
    result = lesson(snapshot, teacher, 33, "select", Selector(seed=33))
    assert result["labels"] <= 128 and result["symbols"] <= 1024
    assert result == lesson(snapshot, teacher, 33, "equal", Selector(seed=33))


def test_coverage_matches_exhaustive_greedy():
    from experiments.dia03.selector import coverage

    queues = [["rrrssssr", "rrrssss", "rrrsss"], ["rrrssss", "rssssrr", "rssssrrs"]]
    mass = {}
    for queue in queues:
        for n, w in enumerate(queue, 1):
            mass[w] = mass.get(w, 0) + 1 / n
    pending = {(w, k) for w in mass for k in (0, 1)}
    for q in coverage(queues, 8):

        def gain(s, pending=pending):
            return {
                (w, k)
                for w, k in pending
                if (s.startswith(w) if k == 0 else s.endswith(w))
            }

        def density(s, gain=gain):
            return sum(mass[w] for w, _ in gain(s)) / len(s)

        assert density(q) == pytest.approx(max(map(density, mass)))
        pending -= gain(q)
    assert not pending


def test_notebook_matches_source_and_runs(tmp_path, monkeypatch):
    from pathlib import Path

    from tools.build_selector_notebook import build

    monkeypatch.chdir(tmp_path)
    path = Path(__file__).resolve().parents[1] / "notebooks/BALAH_SELECTOR.ipynb"
    nb = json.loads(path.read_text(encoding="utf8"))
    assert nb == build()
    env = {}
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            exec(compile("".join(c["source"]), c["id"], "exec"), env)  # noqa: S102
    assert not list(tmp_path.iterdir())
    assert env["result"]["scores"]["all"]["group"]["n"] == 16
    assert env["result"]["condition"] == "mixed"
    evidence = path.parents[1] / "Experiment Result/BALAH/DIA09.json"
    recorded = json.loads(evidence.read_text(encoding="utf8"))["2601"]["scores"]["all"]
    for name, arm in recorded.items():
        assert env["result"]["scores"]["all"][name]["outcomes"] == arm["outcomes"][:16]


def test_column_predictions_match_exhaustive_mapping():
    from itertools import permutations

    from experiments.dia03.grouping import compatible, possibilities

    rows = [("rrssr", "srrrs"), ("srsrs", "ssrsr")]

    def permute(word, order):
        return "".join(word[i] for i in order)

    orders = [
        order
        for order in permutations(range(5))
        if all(permute(x, order) == y for x, y in rows)
    ]
    assert orders and compatible(rows)
    for query in ["srrss", "rsrsr", "rrrrr"]:
        count, words = possibilities(rows, query)
        assert len(orders) == count
        assert set(words) == {permute(query, p) for p in orders}
        assert len(words) == len(set(words))


def test_partition_can_abstain_or_split():
    from experiments.dia03.grouping import Grouping, partitions

    rows = [("rrs", "rsr"), ("rrs", "srr")]
    assert list(partitions(rows)) == [([rows[0]], [rows[1]])]
    rows.append(("rrs", "rrs"))
    assert list(partitions(rows)) == []
    assert Grouping(rows).rank("srr", "group") == Grouping(rows).rank("srr", "single")


def test_learned_split_is_invariant_to_row_order():
    from experiments.dia03.grouping import Grouping

    rows = [("srrr", "rrrs"), ("rsrr", "rrsr"), ("srrr", "rsrr"), ("rsrr", "srrr")]
    a = Grouping(rows)
    b = Grouping(list(reversed(rows)))
    assert a.rank("ssrr", "group") == b.rank("ssrr", "group")
    assert set(a.rank("ssrr", "group")) == set(a.rank("ssrr", "cold"))
