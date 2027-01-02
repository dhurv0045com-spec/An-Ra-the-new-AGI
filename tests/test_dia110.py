from dataclasses import replace

import pytest
import torch

from janus_nova_three.dia106 import CAP, audit, memory, panel
from janus_nova_three.dia108 import PersistentTrace, TraceReader, encode, paired_loss
from janus_nova_three.dia109 import JanusAgent, Route, decision, interact, posterior


def test_disjoint_including_variants_and_layouts():
    data = panel(321)
    assert audit(data)["DEV_STRESS"]["max_encoded"] <= CAP
    tr = data["TRAIN"][1][0]
    data["DEV_STRESS"][1].append(tr)
    with pytest.raises(ValueError, match="overlap"):
        audit(data)


def test_rename_preserves_semantics_and_never_truncate():
    def make(k, d):
        return memory([("LINK", k, d), ("WRITE", d, "1")], k, "REF2")

    a, b = make("cat", "dog"), make("pig", "eel")
    assert a.semantic == b.semantic and a.prompt != b.prompt and a.gold == b.gold == "1"
    with pytest.raises(ValueError):
        encode([replace(a, history="x" * CAP)])


@pytest.mark.parametrize("flexible", [True, False])
def test_persistent_random_chunk_boundaries_and_query_before_update(flexible):
    torch.manual_seed(991)
    m = TraceReader(flexible=flexible).eval()
    history = "abc=1;def=2;abc=0;efg>abc;ghi=3;abc-;def=1;abc+"
    for size in (1, 8, 19):
        memory = PersistentTrace(m)
        for start in range(0, len(history), size):
            memory.append(history[start : start + size])
            prefix = history[: start + size]
            if len(prefix) < 4:
                continue
            for mode in ("FIRST", "LATEST", "REF2"):
                ex = make_example(prefix, mode)
                torch.testing.assert_close(
                    memory.query(ex.query, mode),
                    m(*encode([ex]))[0],
                    atol=1e-5,
                    rtol=1e-5,
                )
        with pytest.raises(ValueError):
            memory.append("a" * CAP)


def make_example(text, mode):
    from janus_nova_three.dia106 import Example

    return Example(text, "abc", mode, "0", "dummy")


def test_pair_direction_and_stability():
    y = torch.tensor([0, 1, 1, 1])
    z = torch.tensor([[3.0, 0.0], [0.0, 3.0], [0.0, 3.0], [0.0, 3.0]])
    assert paired_loss(z, y, 0.4) < paired_loss(z.flip(1), y, 0.4)
    z.requires_grad_()
    paired_loss(z, y, 0.4).backward()
    assert torch.isfinite(z.grad).all()


def test_noisy_evidence_and_cost_sensitive_choice():
    rates = [[0.5, 0.5], [0.1, 0.9]]
    assert decision(0.5, rates, 3)[1] == 1
    assert decision(0.999, rates, 1)[1] is None
    assert posterior(0.5, rates[0], 1) == 0.5
    assert posterior(0.5, rates[1], 1) == pytest.approx(0.9)


def test_forecast_does_not_receive_terminal_truth():
    a = JanusAgent()
    p = Route(55, 1, "TRAIN", force=(1,))
    q = Route(55, 1, "TRAIN", force=(0,))
    u, v = interact(a, p, "blind"), interact(a, q, "blind")
    assert u["attempt"] == v["attempt"] and u["correct"] != v["correct"]
    with pytest.raises(RuntimeError):
        p.finish(True)
    with pytest.raises(RuntimeError):
        q.probe(0, 1)


def test_sharp_addressing_has_gradients_and_padding_parity():
    torch.manual_seed(110)
    model = TraceReader(flexible=True)
    rows = [
        make_example("abc=0;def=1", "LATEST"),
        make_example("ghi=3;abc=2;def=1", "LATEST"),
    ]
    z = model(*encode(rows))
    torch.testing.assert_close(z[0], model(*encode(rows[:1]))[0])
    paired_loss(z, torch.tensor([0, 2]), 0.4).backward()
    assert model.project.weight.grad.norm() > 0
    assert model.salience.weight.grad.norm() > 0


def test_temporal_route_unseen_marker_uses_base():
    from tools.dia110_temporal import predict_route

    x = torch.rand(2, 6, 5)
    seen = torch.zeros(256, dtype=torch.bool)
    seen[4] = True
    out = predict_route(torch.zeros(256, 6), seen, torch.tensor([4, 6]), x)
    torch.testing.assert_close(out[0], x[0].mean(0))
    torch.testing.assert_close(out[1], x[1, 0])


def test_live_query_is_independent_of_how_pulses_are_chunked():
    from janus_nova_three.dia109 import Observation

    model = JanusAgent()
    obs = Observation("abc=1;def=0;abc=0;xyz=1", "abc")
    trace = PersistentTrace(model.reader)
    trace.append(obs.text[:8])
    trace.append(obs.text[8:])
    torch.testing.assert_close(
        model.pulse([obs])[0], trace.query(obs.key)[:2].softmax(0)[1]
    )
