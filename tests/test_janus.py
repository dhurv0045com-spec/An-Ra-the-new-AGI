from collections import Counter
from itertools import permutations
import pytest

from experiments.janus.mind import Janus, digest, load, save, signature
from experiments.janus.world import KINDS, answer, audit, lesson, score, trial
from experiments.janus.screen import lifetime, probe
from experiments.janus.teach import session


def test_matched_corpora():
    feeds = [list(lesson(99, 0, k)) for k in KINDS]
    for feed in feeds:
        assert feed[:240] == feeds[0][:240]
        assert Counter((x, y) for _, x, y in feed) == Counter((x, y) for _, x, y in feeds[0])
        assert [(cue, x) for cue, x, _ in feed] == [(cue, x) for cue, x, _ in feeds[0]]
    assert len({digest(f) for f in feeds}) == 4
    assert signature((0, 1), (0, 2)) == signature((8, 6), (8, 7))


def test_update_exact_and_frozen():
    m = Janus("test")
    xs = list(permutations(range(4)))
    assert m.predict("a", xs[0]) == .5
    for x in xs:
        m.observe("a", x, answer((2, 3), x))
    assert len(m.state["contexts"]["a"]["p"]) == 12
    assert score(m, "a", xs, (2, 3))["acc"] == 1
    before = digest(m.state)
    m.observe("a", xs[0], 1, mode="frozen")
    assert digest(m.state) == before
    assert m.observe("a", xs[0], 1) == "conflict"
    for x in xs:
        m.observe("a", x, answer((3, 2), x))
    assert m.state["edits"] == {"0110": 1}
    assert m.predict("a", xs[0]) == 1


def test_bad_inputs_and_custody(tmp_path):
    m = Janus("test", 1)
    with pytest.raises(ValueError):
        m.observe("a", [0, 0, 1, 2], 1)
    with pytest.raises(ValueError):
        audit([(1, 2)], [(1, 2)])
    for c in "ab":
        m.observe(c, [1, 2, 3, 0], 1)
    assert m.state["evictions"] == 1
    path = tmp_path/"m.json"
    save(path, m.state)
    path.write_text(path.read_text().replace("test", "tamper"))
    with pytest.raises(ValueError):
        load(path)


def test_blindness_and_intervention():
    m = Janus("test")
    for cue, x, y in lesson(77, 0, "reverse"):
        m.observe(cue, x, y)
    h = digest(m.state)
    a, b = (trial(43, 7, k, 8) for k in ("glitch", "reverse"))
    assert a[2:] == b[2:] and a[1] != b[1]
    for k, decision in [("reverse", "commit"), ("glitch", "revert")]:
        r = probe(m, 43, 7, k, 8)["results"]
        assert r["verify"]["decision"] == decision
        assert r["verify"]["one"] == r["active"]["one"]
    assert digest(m.state) == h


def test_readout_rejects_mutation():
    class Bad(Janus):
        def predict(self, cue, x):
            self.state["clock"] += 1
            return .5
    with pytest.raises(RuntimeError):
        score(Bad("bad"), "a", [(0, 1, 2, 3)], (2, 3))


def test_restart(tmp_path):
    commands = ["teach a 1 0 3 1 2", "predict a 0 3 1 2"]
    assert list(session(tmp_path, "a", commands))[-1]["p"] == 1
    assert list(session(tmp_path, "a", commands[1:])) == [{"p": 1}]
    with pytest.raises(ValueError):
        list(session(tmp_path, "b", commands))
    kwargs = dict(seed=33, kind="left", repeats=1, widths=(8,), fingerprint="test")
    p = tmp_path/"resume.json"
    lifetime(p, **kwargs, stop=2)
    resumed = lifetime(p, **kwargs)
    direct = lifetime(tmp_path/"whole.json", **kwargs)
    assert resumed["mind"] == direct["mind"]
    assert resumed["stages"] == direct["stages"]
    assert resumed == lifetime(p, **kwargs)
    with pytest.raises(ValueError):
        lifetime(p, **(kwargs | dict(seed=34)))
