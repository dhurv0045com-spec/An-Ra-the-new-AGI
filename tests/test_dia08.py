"""Counterfactual controls for the length and symbol-count experiment."""

import json
from itertools import product

import pytest

from experiments.dia03.elastic import Elastic
from experiments.dia03.elastic_study import episode
from experiments.dia03.loom import Loom
from experiments.dia03.transfer import suffix


def test_contrast_requires_unique_observation():
    memory = Elastic()
    memory.observe("rsrsrsrs", {"rrrrrr": "1"})
    memory.observe("rsrsrsrs", {"": "0", "rrrrrr": "1", "ssssss": "1"})
    assert not memory.examples
    memory.observe("rsrsrsrs", {"": "1", "rrrrrr": "0", "sssssss": "0"})
    assert memory.examples == [["rsrsrsrs", "rrrrrr"]]


def test_same_search_and_rank_after_restore():
    memory = Elastic(seed=105)

    def transform(x):
        return x[1:6] + ("s" if x[0] == "r" else "r")

    for i in range(8):
        x = "r" * i + "s" + "r" * (7 - i)
        memory.observe(x, {"": "0", transform(x): "1"})
    word = "rssrsrrs"
    pool = {"".join(x) for n in (6, 7, 8) for x in product("rs", repeat=n)}
    before = json.dumps(memory.examples)
    for mode in ("cold", "length", "broken", "learn"):
        seq = memory.rank(word, mode)
        assert len(seq) == len(pool) and set(seq) == pool
        assert Elastic(json.loads(before), 105).rank(word, mode) == seq
    assert memory.rank(word, "learn")[0] == transform(word)
    assert memory.rank(word, "cold") == Elastic(seed=105).rank(word, "learn")
    assert json.dumps(memory.examples) == before
    with pytest.raises(ValueError):
        memory.rank("z", "learn")


def test_no_forecast_no_fabricated_memory():
    m = Elastic()
    result = episode(Loom().dump(), suffix("rsr"), 901, m, "learn", True)
    assert result["exact"] and not result["wrong"]
    assert not m.examples


def test_missing_context_is_not_an_answer():
    from experiments.dia03.elastic import completions, recover

    rule = {
        "phase": 0,
        "score": 10,
        "depth": 1,
        "reverse": False,
        "table": {"0": "10", "01": "11"},
    }
    assert completions([rule], "0111") == [
        "10110000",
        "10110101",
        "10111010",
        "10111111",
    ]
    assert not completions([rule], "100")
    job = {"rules": [rule], "alphabet": "rs", "seen": {"": "0"}}
    assert recover(job, "0111", Elastic())
    assert job["seen"] == {"": "0"} and len(job["analogies"]) == 448


def test_no_history_control_ignores_examples():
    word = "rrrsssrr"
    m = Elastic([[word, "ssssss"]], 42)
    assert m.rank(word, "cold") == Elastic(seed=42).rank(word, "cold")
    assert m.rank(word, "length")[0] != m.rank(word, "learn")[0]
