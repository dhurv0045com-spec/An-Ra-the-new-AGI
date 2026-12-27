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
