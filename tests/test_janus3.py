import numpy as np
import pytest
import torch

from experiments.janus3 import Janus3
from experiments.janus3_study import PANELS, make, panel_data, score
from experiments.janus3_train import loss


@pytest.mark.parametrize("panel", PANELS)
def test_matched(panel):
    session, gold = make(panel, 555123)
    repeat, other = make(panel, 555123, True)
    assert gold == other
    assert session.history[0] == repeat.history[0]
    assert repeat.history[0][0] == repeat.history[1][0]
    assert session.history[0][0] != session.history[1][0]
    with pytest.raises(ValueError):
        session.ask()
    with pytest.raises(ValueError):
        repeat.observe(1, 2)
    x, w = session.evidence()
    np.testing.assert_allclose(w.sum(1), 1)
    assert x.shape == (4,) and x.max() == 0
    data = panel_data([(session, gold)])
    for residual in (True, False):
        model = Janus3(residual)
        pred = session.predict(model)
        assert (
            sum(a == b for a, b in zip(pred["outcomes"], gold, strict=True))
            == score(data, model)["correct"]
        )
        target = torch.tensor(data[1][0, np.arange(5), :, gold], dtype=torch.float32)
        loss(model, x[None], target[None]).backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )


def test_zero_corrections():
    data = panel_data([make(p, 556002) for p in PANELS])
    for residual, key in [(False, "uniform"), (True, "bayes")]:
        model = Janus3(residual)
        for p in model.parameters():
            p.data.zero_()
        assert score(data, model)["correct"] == score(data)[key]["correct"]
