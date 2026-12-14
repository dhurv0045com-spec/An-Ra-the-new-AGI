import copy

import pytest
import torch

from experiments.v92.decision import ARMS, build, evaluate, loss
from experiments.v92.rescore import replay_decision


def test_v92_build_loss_and_factorized_outputs():
    for arm in ARMS:
        model = build(arm, "tiny", 19)
        value = loss(model, arm, 19, 0, 4)
        assert value.ndim == 0 and torch.isfinite(value)
        value.backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )


def test_v92_evaluate_returns_paired_regret_and_common_composition():
    for arm in ARMS:
        result = evaluate(build(arm, "tiny", 23), arm, 23)
        assert isinstance(result["score"], float)
        assert {
            "validation_seen",
            "validation_fresh",
            "confirm_seen",
            "confirm_fresh",
        } <= set(result["gauntlet"])
        assert result["per_parent"]
        row = next(iter(result["per_parent"].values()))
        assert {
            "purchase_regret_cents",
            "fallback_regret_cents",
            "regret_cents",
        } <= set(row)
        assert "composition" in result
        assert result["decision_batch_size"] == 8
        fresh_accuracy = replay_decision(result)
        assert fresh_accuracy == result["gauntlet"]["confirm_fresh"]["accuracy"]
        altered = copy.deepcopy(result)
        altered["gauntlet"]["confirm_fresh"]["regret_cents"] += 1
        with pytest.raises(ValueError, match="replay mismatch"):
            replay_decision(altered)
