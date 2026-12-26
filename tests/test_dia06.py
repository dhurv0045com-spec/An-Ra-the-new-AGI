"""Tests for transferring evidence between paid binary lessons."""

import json

from experiments.dia03.loom import Loom
from experiments.dia03.transfer import suffix
from experiments.dia03.trust import Guide, Trust, variants
from experiments.dia03.trust_study import lesson


def test_rank_uses_only_observed_outcomes():
    source = "rrrsrsss"
    options = dict(variants(source))
    memory = Trust()
    best = options["1/3"]
    memory.update(source, {"": "1", source: "1", best: "0"})
    assert memory.rank(source, "rank")[0] == best
    assert memory.counts["0/0"] == [0, 1]
    for key, w in options.items():
        if w not in (source, best):
            assert memory.counts[key] == [0, 0]
    assert memory.rank(source, "fixed")[0] == source
    assert len(memory.rank("rrrr", "fixed")) == 1


def test_recovery_and_snapshot():
    source = "rsrrssrs"
    memory = Trust()
    misses = {"": "0", **{w: "0" for _, w in variants(source)}}
    for _ in range(5):
        memory.update(source, misses)
    assert len(memory.rank(source, "adaptive")) == 1
    assert len(memory.rank(source, "rank")) > 1
    clone = Trust(json.loads(json.dumps(memory.counts)))
    clone.update(source, {"": "0", source: "1"})
    assert len(clone.rank(source, "adaptive")) > 1
    assert clone.rank(source, "adaptive")[0] == source
    assert memory.counts != clone.counts


def test_no_teacher_no_evidence():
    memory = Trust()
    g = Guide()
    assert g.open_lesson("rs", 3, memory, "rank") == ""
    for _ in range(20):
        g.answer(0)
    assert g.close_lesson(memory)["status"] == "ambiguous"
    assert not memory.counts


def test_replay_respects_limits():
    result = lesson(Loom().dump(), suffix("rrs"), 17, "adaptive", Trust())
    assert result["exact"] and not result["wrong"]
    assert result["labels"] <= 128 and result["symbols"] <= 1024
    assert result["proposed"] == 0


def test_pause_requires_complete_negative_evidence_and_reopens():
    w = "rrrsrsss"
    memory = Trust()
    for _ in range(4):
        memory.update(w, {"": "0", w: "0"})
    assert memory.misses == 0
    seen = {"": "0", **{s: "0" for _, s in variants(w)}}
    memory.update(w, seen)
    memory.update(w, seen)
    assert len(memory.rank(w, "pause")) == 1
    memory.update(w, {"": "0", w: "0"})
    memory.update(w, {"": "0", w: "0"})
    assert len(memory.rank(w, "pause")) > 1
    memory.update(w, seen)
    memory.update(w, seen)
    memory.update(w, {"": "0", w: "1"})
    assert memory.paused == 0 and memory.misses == 0


def test_generator_reconstructs_hidden_transformation():
    from experiments.dia03.scholar_study import world

    for seed in (991, 992):
        old, new = world(seed)
        table = dict(old)
        for x, y in new:
            a, b = (x[1:], x[:3]) if seed % 2 else (x[:3], x[1:])
            assert table[a] + table[b][-2:] == y


def test_order_discovery_from_paid_answers():
    from experiments.dia03.positions import Copies

    memory = Copies()
    for word in ("rrss", "rsrs", "rssr"):
        target = word[1] + word[3] + word[0] + word[2]
        memory.update(word, {"": "0", target: "1"})
    q = "rsss"
    assert memory.rank(q, "learn")[0] == "ssrs"
    assert set(memory.rank(q, "learn")) == set(memory.rank(q, "enumerate"))
    assert len(memory.rank("rrrrssss", "enumerate")) == 70


def test_order_abstains_on_ambiguous_or_missing_evidence():
    import pytest

    from experiments.dia03.positions import Copies, arrangements

    m = Copies()
    m.update("rs", {"rs": "1"})
    m.update("rs", {"": "0", "rs": "1", "sr": "1"})
    m.update("rs", {"": "0", "rs": "0", "sr": "0"})
    assert not m.examples
    with pytest.raises(ValueError):
        arrangements("rs" * 20)


def test_switch_reopens_on_paid_hit_and_does_not_expand_pool():
    from experiments.dia03.positions import Switch

    w = "rrrsrsss"
    m = Switch(seed=4)
    for _ in range(2):
        q = m.rank(w, "switch")[0]
        m.update(w, {"": "0", q: "0"})
    assert m.misses == 2
    assert set(m.rank(w, "switch")) == set(m.rank(w, "shuffle"))
    assert m.rank(w, "switch") != m.rank(w, "learn")
    m.update(w, {"": "0", m.rank(w, "switch")[0]: "1"})
    assert m.misses == 0
    assert m.rank(w, "switch") == m.rank(w, "learn")
