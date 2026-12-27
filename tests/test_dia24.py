import pytest
import torch

from experiments.dia24 import PANELS, hypotheses, lifetime, sequence, summarize, track
from experiments.janus_unified.mind import Conditioned


@pytest.mark.parametrize("panel", PANELS)
def test_shift(panel):
    h, x, y, _q, _t, stable, rates = sequence(234, 32, True, panel)
    assert stable[0].item() == (panel != "reversal")
    assert not stable[-1] or panel == "stable"
    assert rates.min() >= 0.02 and rates.max() <= 0.3
    h[:, 10:, :8] = x[:, :3]
    h[:, 10:, 8:16] = y[:, :3]
    z, e, r = hypotheses(h, 3)
    torch.testing.assert_close(e.sum(-1), torch.ones_like(e.sum(-1)))
    assert (z > 0).all() and (r >= 0).all() and (r <= 0.3).all()
    first = hypotheses(h, 1)[0]
    h[:, 11:, 8:16] *= -1
    assert torch.equal(first, hypotheses(h, 1)[0])
    result = track(z)
    assert torch.equal(result[:7], track(z[:7]))
    assert torch.equal(result[7:], track(z[7:], result[6]))
    assert result[-1].isfinite().all()


def test_small():
    model = Conditioned().eval()
    row = lifetime(model, 0, True)
    report = summarize([row])
    assert report["overall"]["n"] == 1024
    for panel in row["panels"].values():
        assert all(len(set(x)) == 3 for x in zip(*panel["choices"], strict=True))
        for steps in panel["scores"].values():
            assert all(sum(s["trajectory"]) == s["correct"] for s in steps)


def test_bias_preserves_outputs():
    from experiments.janus_unified.mind import adapter
    from experiments.milestone3_run import freeze_common_offset

    model = Conditioned().eval()
    h, _, _, q, *_ = sequence(901, 8, True, "stable")
    old = model(h, q)
    live = adapter(model, "test")
    before = live.get_parameter_digest()
    freeze_common_offset(model)
    assert live.get_parameter_digest() == before
    assert "edge.4.bias" in dict(model.named_buffers())
    torch.testing.assert_close(model(h, q), old, rtol=0, atol=0)


def test_periodic():
    from experiments.dia24 import periodic_filter

    z = torch.rand(32, 2, dtype=torch.double)
    p = periodic_filter(z)
    assert torch.equal(p[:12], periodic_filter(z[:12]))
    torch.testing.assert_close(1 - p, periodic_filter(z.flip(-1)))
    assert ((p >= 0) & (p <= 1)).all()


def test_resets():
    row = lifetime(Conditioned().eval(), 0, True, reset=True)
    report = summarize([row], reset=True)
    assert len(report["checks"]) == 4
    assert report["overall"]["n"] == 1280
